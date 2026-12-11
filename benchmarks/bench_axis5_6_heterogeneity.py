#!/usr/bin/env python3
"""
Axes 5 & 6 + Context-Length Scaling Law gamma(N) Verification Suite
===================================================================
  1. Axis 5 (Empirical Entropy Ceiling):
     Measures exact empirical symbol frequencies {-10, -3, +3, +10} and Shannon entropy H(p)
     of FWHT-rotated V2-Voronoi Values on real Qwen3-4B and Llama-3.1-8B KV caches (4,096 tok),
     validating OPQ.PlatonicLimits.sym4_shannon_entropy_le_two and the ~1.91-bit ceiling.
  2. Axis 6 (Per-Layer Sensitivity Spectrum gamma_l & Heterogeneous Water-Filling):
     Quantizes one layer at a time on Qwen3-4B (36 layers) to measure exact per-layer KL
     sensitivity gamma_l, computes empirical GM(gamma_l)/AM(gamma_l), and benchmarks a
     hardware-aligned two-tier Axis 6 split (top-6 highest-gamma layers at K5/V3, remaining
     30 layers at K4/V2 -> 3.448 avg bpe) vs. uniform K4/V2 (3.313 bpe) and bottom-6 control
     on WikiText-103 (8,192 tok) and GSM8K (100 problems).
  3. Context-Length Scaling Law gamma(N):
     Fits KL(bK, bV; N) = A_K(N)*4^(-bK) + A_V(N)*4^(-bV) across N in {1024, 4096, 8192, 16384}
     on both Qwen3-4B (QK-norm) and Llama-3.1-8B (no QK-norm) to track gamma(N) and bK*(N)-bV*(N).
"""

import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"
OUT_PATH = RESULTS_DIR / "axis5_6_heterogeneity_scaling_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_qwen3_followup as bf


class EntropyProbeQuantizer(bq.KVQuantizer):
    """Records exact symbol counts of V2-Voronoi {-10, -3, +3, +10} while leaving KV exact BF16."""

    def __init__(self, head_dim: int, num_layers: int, device: torch.device):
        super().__init__("bf16", head_dim, num_layers, device)
        self.counts = torch.zeros(4, dtype=torch.int64, device=device)
        self.layer_counts = torch.zeros((num_layers, 4), dtype=torch.int64, device=device)

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int):
        y = v.float() @ self.H
        rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        tau = 0.98159882 * rms
        c0 = (y < -tau).sum()
        c1 = ((y >= -tau) & (y < 0.0)).sum()
        c2 = ((y >= 0.0) & (y < tau)).sum()
        c3 = (y >= tau).sum()
        vec = torch.stack([c0, c1, c2, c3]).to(torch.int64)
        self.counts += vec
        self.layer_counts[layer_idx] += vec
        return k, v


class PerLayerMixQuantizer(bf.ExtendedKVQuantizer):
    """Assigns a per-layer (bK, bV) tuple; (16, 16) means exact BF16 for that layer."""

    def __init__(self, layer_cfg: list[tuple[int, int]], head_dim: int, num_layers: int, device: torch.device):
        super().__init__("opquant", head_dim, num_layers, device)
        self.layer_cfg = layer_cfg

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int):
        bK, bV = self.layer_cfg[layer_idx]
        if bK >= 16 and bV >= 16:
            return k, v
        dt = k.dtype
        kf, vf = k.float(), v.float()
        if bK >= 16:
            kh = kf
        elif bK == 4:
            kh = self._q4_0_blk32(kf @ self.H) @ self.H
        else:
            kh = bf.quant_fwht_lloyd_or_midrise(self, kf, float(bK))

        if bV >= 16:
            vh = vf
        elif bV == 2:
            vh = self._opquant_v2_voronoi(vf @ self.H) @ self.H
        else:
            vh = bf.quant_fwht_lloyd_or_midrise(self, vf, float(bV))
        return kh.to(dt), vh.to(dt)


def shannon_entropy_bits(counts_4: list[int]) -> tuple[list[float], float]:
    tot = sum(counts_4)
    probs = [c / tot for c in counts_4]
    H = -sum(p * math.log2(p) for p in probs if p > 0)
    return [round(p, 6) for p in probs], round(H, 5)


@torch.no_grad()
def run_axis5_entropy(model, tok, num_layers, head_dim, device, n_tokens=4096):
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    ids = tok.encode(wt_text, add_special_tokens=False)[:n_tokens]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    probe = EntropyProbeQuantizer(head_dim, num_layers, device)
    cache = bq.QuantizedDynamicCache(probe, num_layers)
    for st in range(0, n_tokens, 512):
        _ = model(input_ids=inp[:, st:min(st+512, n_tokens)], past_key_values=cache, use_cache=True)

    global_counts = probe.counts.cpu().tolist()
    probs, H_global = shannon_entropy_bits(global_counts)
    layer_H = []
    for l in range(num_layers):
        _, hl = shannon_entropy_bits(probe.layer_counts[l].cpu().tolist())
        layer_H.append(hl)
    del cache, probe
    torch.cuda.empty_cache()
    res = {
        "n_tokens": n_tokens,
        "global_probs_neg10_neg3_pos3_pos10": probs,
        "global_shannon_entropy_bits": H_global,
        "redundancy_bits_vs_2b": round(2.0 - H_global, 5),
        "min_layer_entropy_bits": round(min(layer_H), 5),
        "max_layer_entropy_bits": round(max(layer_H), 5),
        "per_layer_entropy_bits": layer_H,
    }
    print(f"  [Axis 5 Entropy] probs={probs} | H={H_global:.4f} bits (redundancy={2.0-H_global:.4f} bits, layer range=[{min(layer_H):.4f}, {max(layer_H):.4f}])", flush=True)
    return res


@torch.no_grad()
def eval_kl_on_tokens(model, input_ids, ref_lp, quantizer, num_layers, device, chunk_size=512):
    eval_tokens = input_ids.shape[1] - 1
    cache = bq.QuantizedDynamicCache(quantizer, num_layers)
    nll, kl_s, ag_s = 0.0, 0.0, 0
    for idx, st in enumerate(range(0, eval_tokens, chunk_size)):
        en = min(st + chunk_size, eval_tokens)
        out = model(input_ids=input_ids[:, st:en], past_key_values=cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        lr = ref_lp[idx].to(device=device, dtype=torch.float32)
        lh = lp.squeeze(0)
        kl_s += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
        ag_s += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
        del out, lp, lr, lh
    del cache
    return math.exp(nll / eval_tokens), kl_s / eval_tokens, ag_s / eval_tokens


@torch.no_grad()
def run_axis6_layer_spectrum_qwen3(model, tok, num_layers, head_dim, device):
    print("\n=== [AXIS 6] Qwen3-4B Per-Layer Sensitivity Spectrum (36 layers) & Two-Tier Split ===", flush=True)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[:8193]
    ids_4k = torch.tensor([all_ids[:4097]], dtype=torch.long, device=device)
    ids_8k = torch.tensor([all_ids], dtype=torch.long, device=device)

    # BF16 reference on 4K (for fast 36-layer scan) and 8K (for final two-tier test)
    ref_4k, ref_8k = [], []
    c8 = bq.QuantizedDynamicCache(bq.KVQuantizer("bf16", head_dim, num_layers, device), num_layers)
    nll8 = 0.0
    for idx, st in enumerate(range(0, 8192, 512)):
        en = min(st + 512, 8192)
        out = model(input_ids=ids_8k[:, st:en], past_key_values=c8, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll8 += F.nll_loss(lp.reshape(-1, lp.shape[-1]), ids_8k[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        lph = lp.squeeze(0).half().cpu()
        ref_8k.append(lph)
        if st < 4096:
            ref_4k.append(lph)
        del out, lp
    bf16_ppl_8k = math.exp(nll8 / 8192)
    del c8
    torch.cuda.empty_cache()

    # Scan each layer l in 0..35 individually quantized to K4/V2 while others stay BF16
    layer_kl = []
    for l in range(num_layers):
        cfg = [(16, 16)] * num_layers
        cfg[l] = (4, 2)
        q = PerLayerMixQuantizer(cfg, head_dim, num_layers, device)
        _, kl_l, _ = eval_kl_on_tokens(model, ids_4k, ref_4k, q, num_layers, device)
        layer_kl.append(round(kl_l, 6))
        del q
    torch.cuda.empty_cache()

    arr = np.maximum(np.array(layer_kl, dtype=np.float64), 1e-8)
    gm = float(np.exp(np.mean(np.log(arr))))
    am = float(np.mean(arr))
    gm_am_ratio = gm / am
    ranked = sorted(range(num_layers), key=lambda i: layer_kl[i], reverse=True)
    top6 = sorted(ranked[:6])
    bot6 = sorted(ranked[-6:])
    print(f"  [Axis 6 Spectrum] GM/AM = {gm_am_ratio:.4f} (max/min = {arr.max()/arr.min():.1f}x) | Top-6 sensitive layers: {top6}", flush=True)

    # Compare on 8,192-tok WikiText-103:
    #   (a) Uniform K4/V2 (3.313 bpe)
    #   (b) Top-6 K5/V3 + 30 K4/V2 (avg (6*4.125 + 30*3.3125)/36 = 3.448 bpe)
    #   (c) Bottom-6 K5/V3 + 30 K4/V2 (control at identical 3.448 bpe)
    #   (d) Top-6 K5/V3 + Bottom-6 K4(LM)/V2 + 24 K4/V2 (~3.417 bpe)
    tier_specs = [
        ("uniform_k4v2", 3.313, [(4, 2)] * num_layers),
        ("axis6_top6_k5v3", round((6 * 4.125 + 30 * 3.3125) / 36, 3), [(5, 3) if i in top6 else (4, 2) for i in range(num_layers)]),
        ("control_bot6_k5v3", round((6 * 4.125 + 30 * 3.3125) / 36, 3), [(5, 3) if i in bot6 else (4, 2) for i in range(num_layers)]),
    ]

    tier_wt = {}
    for name, bpe, cfg in tier_specs:
        q = PerLayerMixQuantizer(cfg, head_dim, num_layers, device)
        ppl, kl, top1 = eval_kl_on_tokens(model, ids_8k, ref_8k, q, num_layers, device)
        tier_wt[name] = {"avg_bpe": bpe, "ppl": round(ppl, 4), "ppl_delta": round(ppl - bf16_ppl_8k, 4), "mean_kl": round(kl, 6), "top1_agree": round(top1, 5)}
        print(f"  {name:20s} ({bpe:.3f}b) | PPL={ppl:7.4f} (Δ={ppl-bf16_ppl_8k:+7.4f}) | KL={kl:.5f} | Top1={top1*100:6.2f}%", flush=True)
        del q
        torch.cuda.empty_cache()

    # GSM8K (100 problems) for axis6_top6_k5v3 vs control_bot6_k5v3
    rows = pq.read_table(bq.GSM8K_PARQUET).to_pylist()[:100]
    golds = [bq.extract_gsm8k_number(r["answer"]) for r in rows]
    prompts = [
        "<|im_start|>user\nSolve this math problem step by step. Put your final numeric answer after ####.\n\n"
        f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        for r in rows
    ]
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    tier_gsm = {}
    for name, bpe, cfg in tier_specs[1:]:
        correct = 0
        for bs in range(0, 100, 20):
            enc = tok(prompts[bs:bs+20], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            q = PerLayerMixQuantizer(cfg, head_dim, num_layers, device)
            c = bq.QuantizedDynamicCache(q, num_layers)
            out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            for txt, gold in zip(tok.batch_decode(out[:, in_len:], skip_special_tokens=True), golds[bs:bs+20]):
                pred = bq.extract_gsm8k_number(txt)
                if pred is not None and gold is not None:
                    try:
                        correct += int(abs(float(pred) - float(gold)) < 1e-4)
                    except ValueError:
                        correct += int(pred == gold)
            del enc, out, c, q
            torch.cuda.empty_cache()
        tier_gsm[name] = {"avg_bpe": bpe, "correct": correct, "accuracy": round(correct / 100.0, 4)}
        print(f"  [GSM8K] {name:20s} ({bpe:.3f}b) | Acc={correct}% ({correct}/100)", flush=True)
    tok.padding_side = orig_pad
    del ref_4k, ref_8k
    return {
        "per_layer_kl_4k": layer_kl,
        "gm_over_am_ratio": round(gm_am_ratio, 5),
        "max_over_min_ratio": round(float(arr.max() / arr.min()), 2),
        "top6_layers": top6,
        "bottom6_layers": bot6,
        "wikitext_8k_tiers": tier_wt,
        "gsm8k_100_tiers": tier_gsm,
    }


@torch.no_grad()
def run_context_gamma_scaling(model, tok, num_layers, head_dim, device, short_name: str, lengths=(1024, 4096, 8192, 16384)):
    """Fits KL(bK, bV; N) = A_K(N)*4^(-bK) + A_V(N)*4^(-bV) across context lengths N."""
    print(f"\n=== [CONTEXT SCALING gamma(N)] {short_name} over N={lengths} ===", flush=True)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    max_n = max(lengths)
    all_ids = tok.encode(wt_text, add_special_tokens=False)[: max_n + 1]
    full_inp = torch.tensor([all_ids], dtype=torch.long, device=device)

    # Single BF16 forward pass over max_n tokens captures ref logprobs for ALL prefixes N!
    ref_cache = bq.QuantizedDynamicCache(bq.KVQuantizer("bf16", head_dim, num_layers, device), num_layers)
    ref_chunks = []
    for st in range(0, max_n, 512):
        en = min(st + 512, max_n)
        out = model(input_ids=full_inp[:, st:en], past_key_values=ref_cache, use_cache=True)
        ref_chunks.append(F.log_softmax(out.logits.float(), dim=-1).squeeze(0).half().cpu())
        del out
    del ref_cache
    torch.cuda.empty_cache()

    grid_pts = [(3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3), (6, 3), (8, 3)]
    # Evaluate each grid point ONCE up to max_n and record exact token KL per 512-token chunk!
    chunk_kl_by_pt = {}
    for bK, bV in grid_pts:
        m = f"grid_k{bK}_v{bV}" if (bK, bV) not in ((4, 2), (5, 3)) else ("opquant_k4lm_v2" if (bK, bV) == (4, 2) else "opquant_k5v3")
        q = bf.ExtendedKVQuantizer(m, head_dim, num_layers, device)
        c = bq.QuantizedDynamicCache(q, num_layers)
        ckls = []
        for idx, st in enumerate(range(0, max_n, 512)):
            en = min(st + 512, max_n)
            out = model(input_ids=full_inp[:, st:en], past_key_values=c, use_cache=True)
            lh = F.log_softmax(out.logits.float(), dim=-1).squeeze(0)
            lr = ref_chunks[idx].to(device=device, dtype=torch.float32)
            ckls.append(float((lr.exp() * (lr - lh)).sum(dim=-1).mean().item()))
            del out, lh, lr
        chunk_kl_by_pt[(bK, bV)] = ckls
        del c, q
        torch.cuda.empty_cache()
    del ref_chunks

    # Fit gamma(N) on BOTH cumulative prefix [0..N) AND tail window [N/2..N) (pure long-context positions!)
    scaling_out = {}
    for N in lengths:
        n_chunks = N // 512
        half_chunks = max(n_chunks // 2, 1)
        for mode_lbl, sl in [("prefix", slice(0, n_chunks)), ("tail_half", slice(half_chunks, n_chunks))]:
            X = np.array([[4.0 ** (-bK), 4.0 ** (-bV)] for bK, bV in grid_pts], dtype=np.float64)
            y = np.array([float(np.mean(chunk_kl_by_pt[pt][sl])) for pt in grid_pts], dtype=np.float64)
            w = 1.0 / np.maximum(y, 1e-4)
            coef, _, _, _ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
            AK, AV = float(max(coef[0], 1e-9)), float(max(coef[1], 1e-9))
            gam = AK / AV
            gap = 0.5 * math.log2(gam)
            rel_err = float(np.mean(np.abs(X @ np.array([AK, AV]) - y) / np.maximum(y, 1e-6)))
            key = f"N_{N}_{mode_lbl}"
            scaling_out[key] = {
                "N": N, "window": mode_lbl,
                "A_K": round(AK, 4), "A_V": round(AV, 4),
                "gamma": round(gam, 3), "opt_gap_bits": round(gap, 3),
                "rel_err": round(rel_err, 4),
                "grid_kl": {f"k{bK}v{bV}": round(float(yi), 6) for (bK, bV), yi in zip(grid_pts, y)},
            }
            if mode_lbl == "tail_half":
                print(f"  {short_name:10s} N={N:5d} (tail [{N//2:5d}..{N:5d}]) | A_K={AK:7.3f} A_V={AV:6.4f} | gamma={gam:6.2f} -> bK*-bV*={gap:5.2f}b (err={rel_err*100:.1f}%)", flush=True)
    return scaling_out


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== AXES 5 & 6 + GAMMA(N) SCALING SUITE STARTED: {datetime.now()} ===", flush=True)
    payload = {"gpu": torch.cuda.get_device_name(0)}

    # 1. Qwen3-4B-Instruct-2507
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    payload["qwen3_4b_axis5_entropy"] = run_axis5_entropy(model, tok, nl, hd, device, n_tokens=4096)
    payload["qwen3_4b_axis6_layers"] = run_axis6_layer_spectrum_qwen3(model, tok, nl, hd, device)
    payload["qwen3_4b_gamma_vs_N"] = run_context_gamma_scaling(model, tok, nl, hd, device, "qwen3_4b", lengths=(1024, 4096, 8192, 16384))
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Meta-Llama-3.1-8B-Instruct
    tok = AutoTokenizer.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct", dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    payload["llama31_8b_axis5_entropy"] = run_axis5_entropy(model, tok, nl, hd, device, n_tokens=4096)
    payload["llama31_8b_gamma_vs_N"] = run_context_gamma_scaling(model, tok, nl, hd, device, "llama31_8b", lengths=(1024, 4096, 8192, 16384))
    payload["wall_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== AXES 5 & 6 + GAMMA(N) SUITE COMPLETE in {payload['wall_min']} min -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

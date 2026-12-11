#!/usr/bin/env python3
"""
Fairness Check: TurboQuant with Exact Outlier-Channel Splitting (Section 4.3)
=============================================================================
Implements TurboQuant Section 4.3's outlier-channel split strategy on Qwen3-4B-Instruct-2507:
  - Identifies the top-k highest-variance channels per head (before rotation) and applies
    two independent rotated Lloyd-Max instances: higher bit-width on outlier channels,
    lower bit-width on regular channels.
  - Tests:
    * turboquant_outlier_3.5  : 64 outlier ch @ 4-bit + 64 regular ch @ 3-bit (exact 3.50b nominal)
    * turboquant_outlier_2.5  : 64 outlier ch @ 3-bit + 64 regular ch @ 2-bit (exact 2.50b nominal)
    * turboquant_outlier32_3.25: 32 outlier ch @ 4-bit + 96 regular ch @ 3-bit (3.25b nominal)
    * turboquant_outlier32_2.25: 32 outlier ch @ 3-bit + 96 regular ch @ 2-bit (2.25b nominal, paper text formula)
  - Evaluates WikiText-103 (8,192 tok PPL + KL), GSM8K (100 problems), and Clean RULER 32K.
"""

import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"
sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq


class OutlierSplitTurboQuantizer(bq.KVQuantizer):
    """Exact Section 4.3 outlier/regular channel-split TurboQuant_mse."""

    def __init__(self, method: str, head_dim: int, num_layers: int, device: torch.device, seed: int = 2026):
        super().__init__(method, head_dim, num_layers, device, seed=seed)
        # Precompute orthonormal random rotation matrices for split sizes 32, 64, 96
        self.rot_mats = {}
        for sub_d in (32, 64, 96):
            mats = []
            for l in range(num_layers):
                gen = torch.Generator(device=device).manual_seed(seed + l * 131 + sub_d * 17)
                G = torch.randn((sub_d, sub_d), generator=gen, device=device, dtype=torch.float32)
                Q, _ = torch.linalg.qr(G)
                mats.append(Q)
            self.rot_mats[sub_d] = mats

        cfg = {
            "turboquant_outlier_3.5": (64, 4, 3),
            "turboquant_outlier_2.5": (64, 3, 2),
            "turboquant_outlier32_3.25": (32, 4, 3),
            "turboquant_outlier32_2.25": (32, 3, 2),
        }
        self.k_out, self.b_hi, self.b_lo = cfg[method]

    def _quant_tensor(self, x_f: torch.Tensor, layer_idx: int) -> torch.Tensor:
        # x_f: (B, H, T, D)
        D = x_f.shape[-1]
        k_hi = self.k_out
        k_lo = D - k_hi
        # Identify top-k_hi highest-energy channels across batch & sequence per head (oracle channel split, generous to TurboQuant!)
        energy = (x_f * x_f).mean(dim=(0, 2))  # (H, D)
        _, top_idx = torch.topk(energy, k_hi, dim=-1)  # (H, k_hi)
        mask = torch.zeros((x_f.shape[1], D), dtype=torch.bool, device=x_f.device)
        mask.scatter_(1, top_idx, True)

        # Build gather indices for hi and lo channels per head
        B, H, T, _ = x_f.shape
        hi_idx = top_idx.unsqueeze(0).unsqueeze(2).expand(B, H, T, k_hi)
        lo_list = [torch.nonzero(~mask[h], as_tuple=False).squeeze(-1) for h in range(H)]
        lo_idx_h = torch.stack(lo_list, dim=0)  # (H, k_lo)
        lo_idx = lo_idx_h.unsqueeze(0).unsqueeze(2).expand(B, H, T, k_lo)

        x_hi = torch.gather(x_f, -1, hi_idx)
        x_lo = torch.gather(x_f, -1, lo_idx)

        Q_hi = self.rot_mats[k_hi][layer_idx]
        Q_lo = self.rot_mats[k_lo][layer_idx]

        xh_hat = self._lloyd_max(x_hi @ Q_hi.T, self.b_hi) @ Q_hi
        xl_hat = self._lloyd_max(x_lo @ Q_lo.T, self.b_lo) @ Q_lo

        out = torch.empty_like(x_f)
        out.scatter_(-1, hi_idx, xh_hat)
        out.scatter_(-1, lo_idx, xl_hat)
        return out

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        dt = k.dtype
        return self._quant_tensor(k.float(), layer_idx).to(dt), self._quant_tensor(v.float(), layer_idx).to(dt)


SPECS = [
    ("turboquant_outlier_3.5", 3.625),
    ("turboquant_outlier32_3.25", 3.375),
    ("turboquant_outlier_2.5", 2.625),
    ("turboquant_outlier32_2.25", 2.375),
]


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    out_path = RESULTS_DIR / "qwen3_4b_outlier_turboquant_3090.json"

    print("=== Outlier-Channel-Split TurboQuant Fairness Check (Qwen3-4B-Instruct-2507) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bq.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # 1. WikiText-103 (8,192 tok)
    print("\n--- [1] WikiText-103 (8,192 tok) ---", flush=True)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[:8193]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    # BF16 reference logprobs
    ref_cache = bq.QuantizedDynamicCache(bq.KVQuantizer("bf16", head_dim, num_layers, device), num_layers)
    ref_lp = []
    ref_nll = 0.0
    for st in range(0, 8192, 512):
        en = min(st + 512, 8192)
        out = model(input_ids=input_ids[:, st:en], past_key_values=ref_cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        ref_nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        ref_lp.append(lp.squeeze(0).half().cpu())
        del out, lp
    bf16_ppl = math.exp(ref_nll / 8192)
    del ref_cache
    torch.cuda.empty_cache()

    wt_res = {}
    for method, bpe in SPECS:
        t1 = time.time()
        q = OutlierSplitTurboQuantizer(method, head_dim, num_layers, device)
        c = bq.QuantizedDynamicCache(q, num_layers)
        nll, kl_s, ag_s = 0.0, 0.0, 0
        for idx, st in enumerate(range(0, 8192, 512)):
            en = min(st + 512, 8192)
            out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
            lr = ref_lp[idx].to(device=device, dtype=torch.float32)
            lh = lp.squeeze(0)
            kl_s += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
            ag_s += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
            del out, lp, lr, lh
        ppl = math.exp(nll / 8192)
        wt_res[method] = {
            "packed_bpe": bpe,
            "ppl": round(ppl, 4),
            "ppl_delta": round(ppl - bf16_ppl, 4),
            "mean_kl": round(kl_s / 8192, 6),
            "top1_agree": round(ag_s / 8192, 5),
            "wall_s": round(time.time() - t1, 1),
        }
        print(f"  {method:26s} ({bpe:.3f}b) | PPL={ppl:7.4f} (Δ={ppl-bf16_ppl:+7.4f}) | KL={kl_s/8192:.5f} | Top1={ag_s/8192*100:6.2f}%", flush=True)
        del c, q
        gc.collect()
        torch.cuda.empty_cache()
    del ref_lp

    # 2. GSM8K (100 problems)
    print("\n--- [2] GSM8K (100 problems) ---", flush=True)
    rows = pq.read_table(bq.GSM8K_PARQUET).to_pylist()[:100]
    prompts = [
        "<|im_start|>user\nSolve this math problem step by step. Put your final numeric answer after ####.\n\n"
        f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        for r in rows
    ]
    golds = [bq.extract_gsm8k_number(r["answer"]) for r in rows]
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    gsm_res = {}
    for method, bpe in SPECS:
        t1 = time.time()
        correct, tot_tok = 0, 0
        for bs in range(0, 100, 20):
            enc = tok(prompts[bs:bs+20], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            q = OutlierSplitTurboQuantizer(method, head_dim, num_layers, device)
            c = bq.QuantizedDynamicCache(q, num_layers)
            out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            gen_ids = out[:, in_len:]
            for idx, (txt, gold) in enumerate(zip(tok.batch_decode(gen_ids, skip_special_tokens=True), golds[bs:bs+20])):
                pred = bq.extract_gsm8k_number(txt)
                ok = False
                if pred is not None and gold is not None:
                    try:
                        ok = abs(float(pred) - float(gold)) < 1e-4
                    except ValueError:
                        ok = pred == gold
                correct += int(ok)
                tot_tok += int((gen_ids[idx] != tok.pad_token_id).sum().item())
            del enc, out, c, q
            torch.cuda.empty_cache()
        gsm_res[method] = {"packed_bpe": bpe, "correct": correct, "total": 100, "accuracy": round(correct / 100.0, 4), "avg_out_tokens": round(tot_tok / 100.0, 1), "wall_s": round(time.time() - t1, 1)}
        print(f"  {method:26s} ({bpe:.3f}b) | Acc={correct:5.1f}% ({correct}/100) | avg_tok={tot_tok/100:.1f}", flush=True)
    tok.padding_side = orig_pad

    # 3. Clean RULER 32K (2 seeds x 3 tasks) for the two headline outlier-split variants (3.5b & 3.25b)
    print("\n--- [3] Clean RULER 32K (outlier-split 3.5b & 3.25b) ---", flush=True)
    seeds = (101, 202)
    suites = [bq.build_dense_ruler_suite(tok, 32768, s) for s in seeds]
    for s in suites:
        for qu in s["queries"]:
            qu["suffix"] = qu["suffix"].replace("<think></think>", "")
    eos_ids = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)

    ruler_res = {}
    for method, bpe in SPECS[:2]:
        t1 = time.time()
        ts = {"MK-NIAH": [], "VT-5hop": [], "FWE-Top3": []}
        for s_idx, suite in enumerate(suites):
            q = OutlierSplitTurboQuantizer(method, head_dim, num_layers, device, seed=2026 + s_idx * 17)
            pc = bq.QuantizedDynamicCache(q, num_layers)
            pt = torch.tensor([suite["prefix_ids"]], dtype=torch.long, device=device)
            for st in range(0, pt.shape[1], 2048):
                _ = model(input_ids=pt[:, st:min(st+2048, pt.shape[1])], past_key_values=pc, use_cache=True)
            snap = pc.snapshot_cpu()
            del pc
            gc.collect()
            torch.cuda.empty_cache()
            for qu in suite["queries"]:
                qc = bq.QuantizedDynamicCache.from_cpu_snapshot(q, snap)
                suf = torch.tensor([tok.encode(qu["suffix"], add_special_tokens=False)], dtype=torch.long, device=device)
                out = model(input_ids=suf, past_key_values=qc, use_cache=True)
                nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen = [int(nt.item())]
                for _ in range(1023):
                    if gen[-1] in eos_ids:
                        break
                    out = model(input_ids=nt, past_key_values=qc, use_cache=True)
                    nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen.append(int(nt.item()))
                ts[qu["task"]].append(bq.score_ruler_task(qu["task"], tok.decode(gen, skip_special_tokens=True), qu["targets"]))
                del qc, out
                torch.cuda.empty_cache()
            del snap, q
            gc.collect()
            torch.cuda.empty_cache()
        mk, vt, fw = sum(ts["MK-NIAH"])/2, sum(ts["VT-5hop"])/2, sum(ts["FWE-Top3"])/2
        mn = (mk + vt + fw) / 3.0
        ruler_res[method] = {"packed_bpe": bpe, "MK-NIAH": round(mk, 4), "VT-5hop": round(vt, 4), "FWE-Top3": round(fw, 4), "mean": round(mn, 4), "wall_s": round(time.time() - t1, 1)}
        print(f"  {method:26s} ({bpe:.3f}b) | MK={mk*100:5.1f}% | VT={vt*100:5.1f}% | FWE={fw*100:5.1f}% | Mean={mn*100:5.1f}%", flush=True)

    payload = {
        "model": bq.MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "note": "Exact TurboQuant Section 4.3 outlier-channel split (top-energy channels per head get higher bit-width)",
        "wikitext_ppl_kl": wt_res,
        "gsm8k": gsm_res,
        "ruler_32k_clean": ruler_res,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved outlier-split TurboQuant results to {out_path} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

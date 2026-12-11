#!/usr/bin/env python3
"""
Preregistered Multi-Architecture Zero-Shot Predictive Asymmetric KV Allocation Benchmark
========================================================================================
Tests the falsifiable two-probe predictive law across 5-6 diverse LLM architectures:
  1. Calibration (STRICTLY WikiText-103 `validation` split, 2,048 tokens, ZERO test overlap):
       - Probe K: (K = 4-bit FWHT Lloyd-Max per-head, V = BF16)  -> KL_K
       - Probe V: (K = BF16, V = 2-bit FWHT Voronoi per-head)    -> KL_V
       - Zero-shot frozen prediction:
           gamma_hat = 16 * (KL_K / KL_V)
           delta_b_hat = 0.5 * log2(gamma_hat)
       - Predicted optimal integer splits (matched per-head scaling, identical bpe):
           B = 6 (3.125 bpe): argmin over {(2,4), (3,3), (4,2)} of |(bK - bV) - delta_b_hat|
           B = 8 (4.125 bpe): argmin over {(3,5), (4,4), (5,3), (6,2)} of |(bK - bV) - delta_b_hat|
  2. Held-Out Verification (STRICTLY WikiText-103 `test` split, 4,096 tokens, disjoint):
       - Evaluates ALL 3 iso-budget splits at B=6 (3.125 bpe) and ALL 4 at B=8 (4.125 bpe),
         plus block-32 matched check: K4(q4_0)/V2 (3.313 bpe) vs K3(blk32-LM)/V3(blk32-LM) (3.500 bpe).
       - Reports exact Top-1 split hit rate, regret vs. oracle best split (KL_pred / KL_oracle),
         and symmetric penalty (KL_sym / KL_oracle) across every unseen model.
"""

import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "predictive_gamma_multi_model_3090.json"

WT_DIR = Path("/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1")
WT_VAL = WT_DIR / "validation-00000-of-00001.parquet"
WT_TEST = WT_DIR / "test-00000-of-00001.parquet"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq

CANDIDATE_MODELS = [
    ("Qwen3-4B-Instruct", "Qwen/Qwen3-4B-Instruct-2507"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B"),
    ("Llama-3.1-8B-Instruct", "unsloth/Meta-Llama-3.1-8B-Instruct"),
    ("SmolLM2-1.7B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("Phi-3.5-mini-instruct", "microsoft/Phi-3.5-mini-instruct"),
    ("Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
]


def make_block_hadamard(head_dim: int, device: torch.device) -> torch.Tensor:
    """Power-of-2 FWHT matrix; if head_dim is not power-of-2 (e.g. 96), uses largest power-of-2 tile (32)."""
    if (head_dim & (head_dim - 1)) == 0:
        return bq.make_hadamard(head_dim, device)
    # Find largest power of 2 dividing head_dim (e.g. 96 -> 32)
    tile = 1
    while (head_dim % (tile * 2)) == 0:
        tile *= 2
    H_tile = bq.make_hadamard(tile, device)
    n_tiles = head_dim // tile
    H = torch.zeros(head_dim, head_dim, device=device, dtype=torch.float32)
    for t in range(n_tiles):
        H[t * tile:(t + 1) * tile, t * tile:(t + 1) * tile] = H_tile
    return H


class GeneralSplitQuantizer:
    """Clean, architecture-agnostic FWHT KV quantizer supporting any head_dim and any (bK, bV) split."""

    def __init__(self, spec: str, head_dim: int, device: torch.device):
        self.spec = spec
        self.method = spec
        self.head_dim = head_dim
        self.device = device
        self.H = make_block_hadamard(head_dim, device)
        self.lloyd = {b: torch.tensor(c, device=device, dtype=torch.float32) for b, c in bq.LLOYD_CENTROIDS.items()}

    def _lm_head(self, y: torch.Tensor, bits: int) -> torch.Tensor:
        if bits == 2:
            rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
            tau = 0.98159882 * rms
            codes = torch.where(y < 0.0, torch.where(y < -tau, -10.0, -3.0), torch.where(y < tau, 3.0, 10.0))
            return codes * (0.15104176 * rms)
        if bits in self.lloyd:
            rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
            z = y / rms
            c = self.lloyd[bits]
            idx = (z.unsqueeze(-1) - c).abs().argmin(dim=-1)
            return c[idx] * rms
        # High-bit (5, 6, 8) symmetric uniform scalar per-head
        qmax = float((1 << (bits - 1)) - 1)
        qmin = float(-(1 << (bits - 1)))
        sc = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        return torch.round(y / sc).clamp(qmin, qmax) * sc

    def _q4_0_blk32(self, y: torch.Tensor) -> torch.Tensor:
        orig = y.shape
        yb = y.reshape(*orig[:-1], orig[-1] // 32, 32)
        sc = yb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.0
        q = torch.round(yb / sc).clamp(-8.0, 7.0)
        return (q * sc).reshape(orig)

    def _lm_blk32(self, y: torch.Tensor, bits: int) -> torch.Tensor:
        orig = y.shape
        yb = y.reshape(*orig[:-1], orig[-1] // 32, 32)
        rms = torch.sqrt((yb * yb).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        c = self.lloyd[bits]
        idx = ((yb / rms).unsqueeze(-1) - c).abs().argmin(dim=-1)
        return (c[idx] * rms).reshape(orig)

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.spec
        if s == "bf16":
            return k, v
        dt = k.dtype
        kf, vf = k.float(), v.float()
        if s == "probe_K4":
            kh = self._lm_head(kf @ self.H, 4) @ self.H
            return kh.to(dt), v
        if s == "probe_V2":
            vh = self._lm_head(vf @ self.H, 2) @ self.H
            return k, vh.to(dt)
        if s == "probe_V3":
            vh = self._lm_head(vf @ self.H, 3) @ self.H
            return k, vh.to(dt)
        if s == "k4q40_v2":
            kh = self._q4_0_blk32(kf @ self.H) @ self.H
            vh = self._lm_head(vf @ self.H, 2) @ self.H
            return kh.to(dt), vh.to(dt)
        if s == "sym_k3blk32_v3blk32":
            kh = self._lm_blk32(kf @ self.H, 3) @ self.H
            vh = self._lm_blk32(vf @ self.H, 3) @ self.H
            return kh.to(dt), vh.to(dt)
        if s.startswith("split_"):
            _, bk_s, bv_s = s.split("_")
            bk, bv = int(bk_s[1:]), int(bv_s[1:])
            kh = self._lm_head(kf @ self.H, bk) @ self.H
            vh = self._lm_head(vf @ self.H, bv) @ self.H
            return kh.to(dt), vh.to(dt)
        raise ValueError(f"Unknown spec: {s}")


@torch.no_grad()
def eval_kl_ppl(model, input_ids: torch.Tensor, spec: str, hd: int, nl: int, device: torch.device, ref_lp=None, chunk: int = 512):
    seq_len = input_ids.shape[1] - 1
    q = GeneralSplitQuantizer(spec, hd, device)
    c = bq.QuantizedDynamicCache(q, nl)
    nll = 0.0
    clp = []
    for st in range(0, seq_len, chunk):
        en = min(st + chunk, seq_len)
        out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1:en + 1].reshape(-1), reduction="sum").item()
        clp.append(lp.squeeze(0).half().cpu())
        del out, lp
    ppl = math.exp(nll / seq_len)
    if ref_lp is None:
        del c, q
        torch.cuda.empty_cache()
        return ppl, 0.0, 1.0, clp
    ks, ag = 0.0, 0
    for lrh, lhh in zip(ref_lp, clp):
        lr = lrh.to(device=device, dtype=torch.float32)
        lh = lhh.to(device=device, dtype=torch.float32)
        ks += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
        ag += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
        del lr, lh
    del clp, c, q
    torch.cuda.empty_cache()
    return ppl, ks / seq_len, ag / seq_len, None


def predict_best_split(delta_b_hat: float, candidates: list[tuple[int, int]]) -> tuple[int, int]:
    """Zero-shot rule from Theorem 1: pick integer split minimizing |(bK - bV) - delta_b_hat|."""
    return min(candidates, key=lambda kv: abs((kv[0] - kv[1]) - delta_b_hat))


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== PREREGISTERED MULTI-MODEL PREDICTIVE GAMMA-LAW BENCHMARK STARTED: {datetime.now()} ===", flush=True)

    val_rows = pq.read_table(WT_VAL).to_pylist()
    val_text = "\n\n".join(r["text"] for r in val_rows if r["text"].strip())
    test_rows = pq.read_table(WT_TEST).to_pylist()
    test_text = "\n\n".join(r["text"] for r in test_rows if r["text"].strip())

    # Resume support
    payload = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"models": {}, "summary": {}}
    models_out = payload["models"]

    for short_name, repo_id in CANDIDATE_MODELS:
        if short_name in models_out:
            print(f"[SKIP] {short_name} already completed.", flush=True)
            continue
        try:
            tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                repo_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
            )
        except Exception as e:
            print(f"[UNAVAILABLE] {short_name} ({repo_id}): {e}", flush=True)
            continue

        model.eval()
        cfg = model.config
        nl = cfg.num_hidden_layers
        hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        h_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        has_qk_norm = any("q_norm" in n or "k_norm" in n for n, _ in model.named_modules())
        print(f"\n>>> [{short_name}] ({repo_id}) | L={nl}, Hkv={h_kv}, D={hd}, QK-norm={has_qk_norm}", flush=True)

        # 1. CALIBRATION PROBE ON VALIDATION SPLIT (2,048 tokens)
        val_ids = torch.tensor([tok.encode(val_text, add_special_tokens=False)[:2049]], dtype=torch.long, device=device)
        t_cal = time.perf_counter()
        val_ppl_bf16, _, _, val_ref = eval_kl_ppl(model, val_ids, "bf16", hd, nl, device)
        _, kl_k4, _, _ = eval_kl_ppl(model, val_ids, "probe_K4", hd, nl, device, ref_lp=val_ref)
        _, kl_v2, _, _ = eval_kl_ppl(model, val_ids, "probe_V2", hd, nl, device, ref_lp=val_ref)
        _, kl_v3, _, _ = eval_kl_ppl(model, val_ids, "probe_V3", hd, nl, device, ref_lp=val_ref)
        cal_s = time.perf_counter() - t_cal
        del val_ref, val_ids
        torch.cuda.empty_cache()

        gamma_hat_42 = 16.0 * (kl_k4 / max(kl_v2, 1e-9))
        delta_b_hat_42 = 0.5 * math.log2(max(gamma_hat_42, 1e-6))
        gamma_hat_43 = 4.0 * (kl_k4 / max(kl_v3, 1e-9))
        delta_b_hat_43 = 0.5 * math.log2(max(gamma_hat_43, 1e-6))

        b6_cands = [(2, 4), (3, 3), (4, 2)]
        b8_cands = [(3, 5), (4, 4), (5, 3), (6, 2)]
        pred_b6 = predict_best_split(delta_b_hat_42, b6_cands)
        pred_b8 = predict_best_split(delta_b_hat_42, b8_cands)

        print(
            f"  [2-Probe Cal ({cal_s:.1f}s)] KL_K4={kl_k4:.5f}, KL_V2={kl_v2:.5f} -> "
            f"gamma_hat={gamma_hat_42:.2f}, delta_b*={delta_b_hat_42:+.2f}b | "
            f"PRED B=6: K{pred_b6[0]}/V{pred_b6[1]}, PRED B=8: K{pred_b8[0]}/V{pred_b8[1]} "
            f"(V3-check: gamma={gamma_hat_43:.2f}, db={delta_b_hat_43:+.2f}b)",
            flush=True,
        )

        # 2. DISJOINT HELD-OUT VERIFICATION ON TEST SPLIT (4,096 tokens)
        test_ids = torch.tensor([tok.encode(test_text, add_special_tokens=False)[:4097]], dtype=torch.long, device=device)
        test_ppl_bf16, _, _, test_ref = eval_kl_ppl(model, test_ids, "bf16", hd, nl, device)

        held_out = {"bf16": {"ppl": round(test_ppl_bf16, 4), "mean_kl": 0.0, "top1_agree": 1.0}}
        specs = [
            "split_k2_v4", "split_k3_v3", "split_k4_v2",
            "split_k3_v5", "split_k4_v4", "split_k5_v3", "split_k6_v2",
            "k4q40_v2", "sym_k3blk32_v3blk32",
        ]
        for sp in specs:
            ppl, kl, top1, _ = eval_kl_ppl(model, test_ids, sp, hd, nl, device, ref_lp=test_ref)
            held_out[sp] = {"ppl": round(ppl, 4), "mean_kl": round(kl, 6), "top1_agree": round(top1, 5)}
            print(f"    [TEST 4K] {sp:20s} | PPL={ppl:8.4f} | KL={kl:.5f} | Top1={top1*100:6.2f}%", flush=True)

        del test_ref, test_ids, model, tok
        gc.collect()
        torch.cuda.empty_cache()

        # Check exact hit/regret on B=6 and B=8
        b6_map = {kv: held_out[f"split_k{kv[0]}_v{kv[1]}"]["mean_kl"] for kv in b6_cands}
        b8_map = {kv: held_out[f"split_k{kv[0]}_v{kv[1]}"]["mean_kl"] for kv in b8_cands}
        emp_b6 = min(b6_cands, key=lambda kv: b6_map[kv])
        emp_b8 = min(b8_cands, key=lambda kv: b8_map[kv])

        hit_b6 = (pred_b6 == emp_b6)
        hit_b8 = (pred_b8 == emp_b8)
        regret_b6 = b6_map[pred_b6] / max(b6_map[emp_b6], 1e-9)
        regret_b8 = b8_map[pred_b8] / max(b8_map[emp_b8], 1e-9)
        sym_pen_b6 = b6_map[(3, 3)] / max(b6_map[emp_b6], 1e-9)
        sym_pen_b8 = b8_map[(4, 4)] / max(b8_map[emp_b8], 1e-9)

        print(
            f"  [VERDICT {short_name}] B=6: pred K{pred_b6[0]}/V{pred_b6[1]} vs emp K{emp_b6[0]}/V{emp_b6[1]} "
            f"(HIT={hit_b6}, regret={regret_b6:.3f}x, sym_pen={sym_pen_b6:.2f}x) | "
            f"B=8: pred K{pred_b8[0]}/V{pred_b8[1]} vs emp K{emp_b8[0]}/V{emp_b8[1]} "
            f"(HIT={hit_b8}, regret={regret_b8:.3f}x, sym_pen={sym_pen_b8:.2f}x)",
            flush=True,
        )

        models_out[short_name] = {
            "repo_id": repo_id,
            "num_layers": nl,
            "num_kv_heads": h_kv,
            "head_dim": hd,
            "has_qk_norm": has_qk_norm,
            "calibration_val_2k": {
                "bf16_ppl": round(val_ppl_bf16, 4),
                "kl_k4_vbf16": round(kl_k4, 6),
                "kl_kbf16_v2": round(kl_v2, 6),
                "kl_kbf16_v3": round(kl_v3, 6),
                "gamma_hat_42": round(gamma_hat_42, 3),
                "delta_b_hat_42": round(delta_b_hat_42, 3),
                "gamma_hat_43": round(gamma_hat_43, 3),
                "delta_b_hat_43": round(delta_b_hat_43, 3),
                "cal_wall_s": round(cal_s, 2),
                "pred_b6": f"K{pred_b6[0]}/V{pred_b6[1]}",
                "pred_b8": f"K{pred_b8[0]}/V{pred_b8[1]}",
            },
            "held_out_test_4k": held_out,
            "verification": {
                "emp_best_b6": f"K{emp_b6[0]}/V{emp_b6[1]}",
                "hit_b6": hit_b6,
                "regret_b6": round(regret_b6, 4),
                "sym_penalty_b6": round(sym_pen_b6, 4),
                "emp_best_b8": f"K{emp_b8[0]}/V{emp_b8[1]}",
                "hit_b8": hit_b8,
                "regret_b8": round(regret_b8, 4),
                "sym_penalty_b8": round(sym_pen_b8, 4),
            },
        }
        # Save incrementally after every model!
        total_checks = 2 * len(models_out)
        total_hits = sum(int(m["verification"]["hit_b6"]) + int(m["verification"]["hit_b8"]) for m in models_out.values())
        payload["summary"] = {
            "n_models": len(models_out),
            "total_budget_checks": total_checks,
            "exact_top1_hits": total_hits,
            "exact_top1_accuracy": round(total_hits / max(total_checks, 1), 4),
            "max_pred_regret": round(max(max(m["verification"]["regret_b6"], m["verification"]["regret_b8"]) for m in models_out.values()), 4),
            "wall_min": round((time.time() - t0) / 60.0, 2),
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2))

    print(f"\n=== ALL MODELS COMPLETE: {payload['summary']} ===", flush=True)


if __name__ == "__main__":
    main()

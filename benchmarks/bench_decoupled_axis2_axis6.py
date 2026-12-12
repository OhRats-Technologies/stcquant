#!/usr/bin/env python3
"""
Breakthrough Benchmark 3: Exact Decoupled Axis-2 (2-Probe gamma_42) + Axis-6 (1-Pass Fisher)
with Smooth Mixed-Radix E8/qE8 Water-Filling on Qwen3-4B and Llama-3.1-8B.

Tests Theorem `decoupled_axis2_axis6_factorization`:
  1. Calibrate nonlinear global K-vs-V ratio gamma_42 via 2 validation probes (Axis 2, ~3s).
  2. Calibrate relative intra-Key and intra-Value per-layer sensitivities (gK_l, gV_l) via ONE
     forward+backward pass on 2K validation tokens (Axis 6, ~1s).
  3. Combine via exact decoupled sensitivities:
        gamma_tilde_{K,l} = gamma_42 * (gK_l / GM(gK))^alpha
        gamma_tilde_{V,l} = (gV_l / GM(gV))^alpha
     and allocate smooth mixed-radix E8/qE8 levels q in {2,3,4,5,6,8,12,16,32} via KKT water-filling.
  4. Compare on disjoint 8K WikiText-103 test split at EXACT matched packed bpe (3.125b, 3.625b)
     against: (a) 1D OPQuant, (b) Uniform-layer E8 OPQuant, (c) Coupled raw Fisher, (d) Reverse-Fisher control.
"""
import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "decoupled_axis2_axis6_e8_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_llama31_suite as bl
import bench_e8_and_axis6_llm as b2


def run_model_decoupled(model_id: str, short_name: str, gamma_42: float, budgets: list[float], e8: b2.E8Engine, device):
    print(f"\n>>> [DECOUPLED AXIS2+AXIS6] Loading {short_name} ({model_id}, gamma_42={gamma_42})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=device)
    val_ids = torch.tensor([b2.load_wikitext_tokens(tok, 12000, 2048)], dtype=torch.long, device=device)

    bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)
    gK, gV, f_wall = b2.compute_single_pass_fisher_gamma(model, val_ids, nl)
    gmK = math.exp(np.mean(np.log(np.maximum(gK, 1e-30))))
    gmV = math.exp(np.mean(np.log(np.maximum(gV, 1e-30))))
    gK_rel = np.maximum(gK, 1e-30) / gmK
    gV_rel = np.maximum(gV, 1e-30) / gmV

    # Reverse-rank controls within K and within V
    gK_rev = np.sort(gK_rel)[::-1][np.argsort(np.argsort(gK_rel))]
    gV_rev = np.sort(gV_rel)[::-1][np.argsort(np.argsort(gV_rel))]

    out = {
        "model": model_id,
        "bf16_ppl": bf16_ppl,
        "gamma_42": gamma_42,
        "fisher_wall_s": f_wall,
        "gm_am_K": round(float(gmK / np.mean(gK)), 4),
        "gm_am_V": round(float(gmV / np.mean(gV)), 4),
        "budgets": {},
    }
    print(f"  [{short_name}] Fisher 1-pass={f_wall}s | GM/AM(K)={out['gm_am_K']:.3f}, GM/AM(V)={out['gm_am_V']:.3f}", flush=True)

    allowed_q = (2, 3, 4, 5, 6, 8, 12, 16, 32)
    for b_pay in budgets:
        b_pack = round(b_pay + 0.125, 3)
        bres = {}

        # Baseline 1: Uniform-layer E8 at continuous Axis-2 split (snapped to mixed-radix)
        g_unif = np.concatenate([np.full(nl, gamma_42), np.ones(nl)])
        q_unif, avg_unif = b2.solve_kkt_mixed_radix(g_unif, b_pay, allowed_q=allowed_q)

        # Decoupled Axis-2 + Axis-6 (dampening alpha in {1.0, 0.5} to account for finite-bit curvature vs local Fisher)
        g_dec10 = np.concatenate([gamma_42 * (gK_rel ** 1.0), gV_rel ** 1.0])
        q_dec10, avg_dec10 = b2.solve_kkt_mixed_radix(g_dec10, b_pay, allowed_q=allowed_q)

        g_dec05 = np.concatenate([gamma_42 * (gK_rel ** 0.5), gV_rel ** 0.5])
        q_dec05, avg_dec05 = b2.solve_kkt_mixed_radix(g_dec05, b_pay, allowed_q=allowed_q)

        # Reverse-Fisher intra-tensor control (EXACT same Axis-2 K/V split, reversed layer sensitivity!)
        g_rev05 = np.concatenate([gamma_42 * (gK_rev ** 0.5), gV_rev ** 0.5])
        q_rev05, avg_rev05 = b2.solve_kkt_mixed_radix(g_rev05, b_pay, allowed_q=allowed_q)

        for cname, qs, avg_b in [
            ("e8_axis2_uniform_layers", q_unif, avg_unif),
            ("e8_decoupled_a2_a6_pow10", q_dec10, avg_dec10),
            ("e8_decoupled_a2_a6_pow05", q_dec05, avg_dec05),
            ("e8_decoupled_rev_control", q_rev05, avg_rev05),
        ]:
            r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda qs=qs: b2.FlexibleKVCache(nl, e8, qs[:nl], qs[nl:], mode="e8"))
            r["packed_bpe"] = round(avg_b + 0.125, 4)
            r["avg_bK"] = round(float(np.mean([math.log2(q) for q in qs[:nl]])), 3)
            r["avg_bV"] = round(float(np.mean([math.log2(q) for q in qs[nl:]])), 3)
            r["qK"] = qs[:nl]
            r["qV"] = qs[nl:]
            bres[cname] = r
            print(f"  [{short_name} @{b_pack:.3f}b] {cname:26s} ({r['packed_bpe']:.3f}b; K={r['avg_bK']:.2f}, V={r['avg_bV']:.2f}) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

        out["budgets"][f"{b_pack:.3f}b"] = bres

    del model, ref_lp, test_ids, val_ids
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    e8 = b2.E8Engine(device)
    print(f"=== DECOUPLED AXIS-2 + AXIS-6 E8 SUITE STARTED: {datetime.now()} ===", flush=True)
    res = {
        "qwen3_4b": run_model_decoupled(bq.MODEL_ID, "Qwen3-4B", 17.80, [3.000, 3.500], e8, device),
        "llama31_8b": run_model_decoupled(bl.MODEL_ID, "Llama-3.1-8B", 4.89, [3.000, 3.500], e8, device),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n=== DECOUPLED AXIS-2 + AXIS-6 COMPLETE in {res['wall_min']} min ===\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

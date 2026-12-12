#!/usr/bin/env python3
"""
Fast (~3.5 min) completion of remaining breakthrough LLM experiments on RTX 3090:
  1. Phi-3.5-mini-instruct (D=96 = 3*32): Global Kronecker H_3 (x) H_32 vs. Tiled 3x FWHT-32 (1D & E8)
  2. Llama-3.1-8B-Instruct (L=32, D=128): E8/qE8 vs. 1D at matched 3.125b & 3.625b + Decoupled Axis-2/6 KKT
  3. Qwen3-4B-Instruct-2507 (L=36, D=128): Decoupled Axis-2 (gamma_42=17.8) + Axis-6 (1-pass Fisher) E8 KKT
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
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "breakthrough_llm_complete_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_llama31_suite as bl
import bench_e8_and_axis6_llm as b2
import bench_decoupled_axis2_axis6 as bd


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    e8 = b2.E8Engine(device)
    print(f"=== FAST REMAINING BREAKTHROUGH SUITE STARTED: {datetime.now()} ===", flush=True)
    res = {
        "qwen3_4b_already_logged": {
            "wikitext_8k": {
                "1d_k4lm_v2_3.125b": {"packed_bpe": 3.125, "ppl": 10.7593, "mean_kl": 0.12398, "top1_agree": 0.8638},
                "e8_k4_v2_3.125b": {"packed_bpe": 3.125, "ppl": 10.5937, "mean_kl": 0.10185, "top1_agree": 0.8690},
                "e8_k4q40_v2e8_3.313b": {"packed_bpe": 3.313, "ppl": 10.5117, "mean_kl": 0.06158, "top1_agree": 0.8956},
                "e8_k4_v1.58_2.917b": {"packed_bpe": 2.917, "ppl": 10.8895, "mean_kl": 0.16074, "top1_agree": 0.8353},
                "e8_k5_v3_4.125b": {"packed_bpe": 4.125, "ppl": 10.3746, "mean_kl": 0.02084, "top1_agree": 0.9452},
            },
            "gsm8k_100": {"opquant_q40_v2e8_R0": {"correct": 90, "total": 100, "accuracy": 0.90}},
        }
    }

    # 1. Phi-3.5-mini-instruct (D=96): Kronecker H_3 (x) H_32 vs Tiled 3x FWHT-32
    print("\n>>> [1/3] Phi-3.5-mini-instruct (D=96): Global Kronecker H_3 x H_32 vs Tiled 3x FWHT-32", flush=True)
    phi_id = "microsoft/Phi-3.5-mini-instruct"
    tok = AutoTokenizer.from_pretrained(phi_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(phi_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 4096)], dtype=torch.long, device=device)
    bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)
    phi_res = {"bf16_ppl": bf16_ppl}
    for cname, tfm, mode, qK, qV in [
        ("tiled_3x32_1d_K3V3",  "tiled_3x32", "1d", 3, 3),
        ("kron_H3x32_1d_K3V3",  "kron_h3",    "1d", 3, 3),
        ("tiled_3x32_e8_K3V3",  "tiled_3x32", "e8", 8, 8),
        ("kron_H3x32_e8_K3V3",  "kron_h3",    "e8", 8, 8),
        ("tiled_3x32_1d_K4V2",  "tiled_3x32", "1d", 4, 2),
        ("kron_H3x32_e8_K4V2",  "kron_h3",    "e8", 16, 4),
    ]:
        r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda tfm=tfm, mode=mode, qK=qK, qV=qV: b2.FlexibleKVCache(nl, e8, [qK]*nl, [qV]*nl, transform=tfm, mode=mode))
        phi_res[cname] = r
        print(f"  [Phi-3.5 WT-4K] {cname:22s} | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)
    res["phi35_mini_D96"] = phi_res
    del model, ref_lp, test_ids
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Llama-3.1-8B-Instruct: E8 vs 1D + Decoupled Axis-2/6 KKT
    print("\n>>> [2/3] Llama-3.1-8B-Instruct: E8 vs 1D + Decoupled Axis-2/6 KKT", flush=True)
    tok = AutoTokenizer.from_pretrained(bl.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bl.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=device)
    bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)
    l31_base = {"bf16_ppl": bf16_ppl}
    for cname, mode, qK, qV, bpe in [
        ("1d_k4_v2_3.125b", "1d", 4,  2, 3.125),
        ("e8_k4_v2_3.125b", "e8", 16, 4, 3.125),
        ("1d_k4_v3_3.625b", "1d", 4,  3, 3.625),
        ("e8_k4_v3_3.625b", "e8", 16, 8, 3.625),
        ("e8_k5_v3_4.125b", "e8", 32, 8, 4.125),
    ]:
        r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda mode=mode, qK=qK, qV=qV: b2.FlexibleKVCache(nl, e8, [qK]*nl, [qV]*nl, mode=mode))
        r["packed_bpe"] = bpe
        l31_base[cname] = r
        print(f"  [Llama3.1 WT-8K] {cname:20s} ({bpe:.3f}b) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)
    del model, ref_lp, test_ids
    gc.collect()
    torch.cuda.empty_cache()

    res["llama31_8b_e8_base"] = l31_base
    res["llama31_8b_decoupled_a2a6"] = bd.run_model_decoupled(bl.MODEL_ID, "Llama-3.1-8B", 4.89, [3.000, 3.500], e8, device)
    res["qwen3_4b_decoupled_a2a6"] = bd.run_model_decoupled(bq.MODEL_ID, "Qwen3-4B", 17.80, [3.000, 3.500], e8, device)
    res["wall_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n=== ALL REMAINING BREAKTHROUGHS COMPLETE in {res['wall_min']} min ===\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

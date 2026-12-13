#!/usr/bin/env python3
"""Real-KL validation of the shrinkage exponent p* measured by shrinkage_pstar.py.

Reuses the track-3 evaluation machinery (bench_canonical_sstcq) and the
1024-token Fisher estimates (first two chunks of shrinkage_pstar_3090.json,
same seed/protocol as track 3). Arms: scalar p in {0.5, 1.0} (reproduction +
noiseless), per-tensor (pK, pV) from the split-half/Wiener analysis, and for
Llama intermediate/high p. Rates replicate opq.core.solve_waterfilling_rates
with separate K/V powers. The (0.5, 0.5) arm is checked against the canonical
track-3 Fisher rows.

Output: benchmarks/results/shrinkage_pstar_validation_3090.json
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_DIR = Path(__file__).resolve().parent
OPQ_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(OPQ_DIR))

from bench_canonical_sstcq import (  # noqa: E402
    GSM8K_PARQUET,
    LLAMA31_MODEL_ID,
    QWEN3_MODEL_ID,
    SSTCQKVCache,
    SSTCQKVLayer,
    dev,
    eval_wt_kl,
    get_ref_lp,
    load_wikitext_tokens,
)
from stcquant import SSTCQQuantizer, find_kmax_for_rate, make_rht_signs  # noqa: E402


def rates_with_powers(target_avg_bits, gamma_global, gK, gV, pK, pV):
    """solve_waterfilling_rates logic with separate K/V fisher powers."""
    num_layers = len(gK)
    key_g = np.maximum(np.asarray(gK, dtype=np.float64), 1e-30) ** pK
    val_g = np.maximum(np.asarray(gV, dtype=np.float64), 1e-30) ** pV
    key_gm = math.exp(float(np.mean(np.log(key_g))))
    val_gm = math.exp(float(np.mean(np.log(val_g))))
    delta = 0.25 * math.log2(max(gamma_global, 1e-12))
    rK = np.clip(target_avg_bits + delta + 0.5 * np.log2(key_g / key_gm), 0.75, 6.0)
    rV = np.clip(target_avg_bits - delta + 0.5 * np.log2(val_g / val_gm), 0.75, 6.0)
    all_r = np.concatenate([rK, rV])
    for _ in range(16):
        diff = float(np.mean(all_r)) - target_avg_bits
        if abs(diff) < 1e-9:
            break
        all_r = np.clip(all_r - diff, 0.75, 6.0)
    return all_r[:num_layers].tolist(), all_r[num_layers:].tolist()


def main():
    t0 = time.time()
    pstar = json.loads((BENCH_DIR / "results" / "shrinkage_pstar_3090.json").read_text())
    canon = json.loads((BENCH_DIR / "results" / "canonical_sstcq_3090.json").read_text())
    q64 = SSTCQQuantizer(nu=6, device=dev)

    specs = [
        ("Qwen3-4B", QWEN3_MODEL_ID, True,
         [(3.98, 1.96, "3.10b"), (4.24, 2.62, "3.56b"), (5.00, 2.96, "4.11b")],
         [(0.5, 0.5), (1.0, 1.0), (0.15, 0.70)]),
        ("Llama-3.1-8B", LLAMA31_MODEL_ID, False,
         [(3.74, 2.15, "3.07b"), (3.98, 2.96, "3.61b"), (4.56, 3.21, "4.01b")],
         [(0.5, 0.5), (0.8, 0.8), (0.95, 0.95), (1.0, 1.0)]),
    ]
    out = {}
    for mname, mid, use_2rht, rate_pairs, arms in specs:
        print(f"=== {mname} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        nl = model.config.num_hidden_layers
        wt_ids = torch.tensor([load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=dev)
        gsm = pq.read_table(GSM8K_PARQUET).to_pylist()
        gsm_ids = torch.tensor(
            [tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm),
                        add_special_tokens=False)[:4097]], dtype=torch.long, device=dev)
        _, ref_wt = get_ref_lp(model, wt_ids)
        _, ref_gsm = get_ref_lp(model, gsm_ids)
        signs = [make_rht_signs(128, stages=2, seed=2026 + i, device=dev) if use_2rht else None
                 for i in range(nl)]
        # deployed 1024-token Fisher estimates: first two recorded chunks
        gK = np.asarray(pstar["models"][mname]["K"]["per_chunk"][:2]).sum(axis=0)
        gV = np.asarray(pstar["models"][mname]["V"]["per_chunk"][:2]).sum(axis=0)

        m_out = {}
        for pK, pV in arms:
            for rK, rV, tag in rate_pairs:
                gamma_kv = 4.0 ** (rK - rV)
                rK_list, rV_list = rates_with_powers(0.5 * (rK + rV), gamma_kv, gK, gV, pK, pV)
                kK = [find_kmax_for_rate(128, r)[0] for r in rK_list]
                kV = [find_kmax_for_rate(128, r)[0] for r in rV_list]

                def mk(kK=kK, kV=kV):
                    return SSTCQKVCache([SSTCQKVLayer(kK[i], kV[i], q64, signs[i]) for i in range(nl)])

                rw = eval_wt_kl(model, wt_ids, ref_wt, mk)
                rg = eval_wt_kl(model, gsm_ids, ref_gsm, mk)
                key = f"pK{pK}_pV{pV}_{tag}"
                m_out[key] = {"wt8k_kl": rw["mean_kl"], "gsm4k_kl": rg["mean_kl"],
                              "wt8k_ppl": rw["ppl"], "gsm4k_ppl": rg["ppl"]}
                canon_row = canon["track3_dense_llms"][mname]["evals"].get(f"sstcq64_fisher_{tag}", {})
                print(f"{key}: WT KL={rw['mean_kl']:.5f} GSM KL={rg['mean_kl']:.5f} "
                      f"(canon p=0.5 WT={canon_row.get('wt8k_kl')} GSM={canon_row.get('gsm4k_kl')})",
                      flush=True)
        out[mname] = m_out
        del model, wt_ids, gsm_ids, ref_wt, ref_gsm
        gc.collect()
        torch.cuda.empty_cache()

    out["wall_s"] = round(time.time() - t0, 1)
    res_path = BENCH_DIR / "results" / "shrinkage_pstar_validation_3090.json"
    res_path.write_text(json.dumps(out, indent=2))
    print(f"saved {res_path} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 5: extend searched-tap packing curve to nu=9,10; fresh validation;
fallback-encoder throughput at nu=8/10 vs Triton nu=6.

Screening at N=1024 (seed 999, R=3, D=128), finalists re-evaluated at
N=2048 seed 999, then fresh seeds 3000/3001 at N=4096 paired vs deployed nu6.
Output: results/search_trellis_stage5.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import SSTCQQuantizer, find_kmax_for_rate  # noqa: E402
from stcquant.sstcq import UNGERBOECK_POLYS  # noqa: E402
from search_trellis_packing import gap_db, tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any, valid_lfsr_pairs  # noqa: E402

dev = torch.device("cuda:0")


def screen(nu, X, K3, ex3, sample, rng_seed=321):
    pairs = valid_lfsr_pairs(nu)
    rng = np.random.default_rng(rng_seed)
    picks = [pairs[i] for i in rng.choice(len(pairs), size=min(sample, len(pairs)), replace=False)]
    scored = []
    for (a, bm) in picks:
        tab = tables_lfsr(nu, a, bm)
        if tab is None:
            continue
        q = make_q_any(nu, tab)
        g, _ = gap_db(q, X, K3, ex3)
        scored.append((g, a, bm))
    scored.sort()
    return {"n_valid": len(pairs), "n_evaluated": len(scored), "top5": scored[:5]}


def main():
    t0 = time.time()
    out = {}
    K3, ex3 = find_kmax_for_rate(128, 3.0)

    Xs = gauss(999, 1024, 128)
    res = {}
    for nu, sample in ((9, 240), (10, 200)):
        r = screen(nu, Xs, K3, ex3, sample)
        # re-evaluate top5 at N=2048 seed999
        X2 = gauss(999, 2048, 128)
        top = []
        for (_, a, bm) in r["top5"]:
            q = make_q_any(nu, tables_lfsr(nu, a, bm))
            g, _ = gap_db(q, X2, K3, ex3)
            top.append((g, a, bm))
        top.sort()
        res[str(nu)] = {"n_valid": r["n_valid"], "n_evaluated": r["n_evaluated"],
                        "screen_top5": r["top5"], "reeval_top5_N2048": top,
                        "best_gap_N2048": top[0][0], "best_a": top[0][1], "best_b": top[0][2]}
        print(f"nu={nu}: valid={r['n_valid']} best(N2048)={top[0][0]:.4f} (a={top[0][1]}, b={top[0][2]})", flush=True)
    out["nu9_nu10"] = res

    # fresh-seed validation N=4096 seeds 3000/3001
    h0, h1 = UNGERBOECK_POLYS[6]
    finals = {
        "nu6_deployed": (6, tables_lfsr(6, h0 >> 1, h1 >> 1)),
        "nu8_a161_b26": (8, tables_lfsr(8, 161, 26)),
        "nu9_best": (9, tables_lfsr(9, res["9"]["best_a"], res["9"]["best_b"])),
        "nu10_best": (10, tables_lfsr(10, res["10"]["best_a"], res["10"]["best_b"])),
    }
    fresh = {}
    for name, (nu, tab) in finals.items():
        q = make_q_any(nu, tab)
        gaps = []
        for sd in (3000, 3001):
            X = gauss(sd, 4096, 128)
            g, _ = gap_db(q, X, K3, ex3)
            gaps.append(g)
        fresh[name] = {"nu": nu, "gaps": gaps, "mean": float(np.mean(gaps))}
        print(f"fresh {name}: {[round(x,4) for x in gaps]} mean {np.mean(gaps):.4f}", flush=True)
    out["fresh"] = fresh

    # throughput: quantize_rotated wall time at D=128, N=8192, R=3
    Xb = gauss(4242, 8192, 128)
    thr = {}
    q6 = SSTCQQuantizer(nu=6, device=dev)
    torch.cuda.synchronize(); t = time.time()
    q6.quantize_rotated(Xb, K_max=K3, scale_lam=0.0, chunk=8192)
    torch.cuda.synchronize()
    thr["nu6_triton_vec_s"] = 8192 / (time.time() - t)
    for name, nu_, tab in (("nu8_fallback", 8, finals["nu8_a161_b26"][1]),
                            ("nu10_fallback", 10, finals["nu10_best"][1])):
        qq = make_q_any(nu_, tab)
        torch.cuda.synchronize(); t = time.time()
        qq.quantize_rotated(Xb, K_max=K3, scale_lam=0.0, chunk=8192)
        torch.cuda.synchronize()
        thr[name + "_vec_s"] = 8192 / (time.time() - t)
    out["throughput"] = thr
    print("throughput:", {k: round(v) for k, v in thr.items()}, flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "search_trellis_stage5.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

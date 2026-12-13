#!/usr/bin/env python3
"""Stage 2 trellis-packing search: finalist validation + parity variants + nu=6 mini-search.

Reuses stage-1 builders/evaluator (search_trellis_packing.py). Paired
per-vector statistics vs the deployed Ungerboeck trellis on identical
Gaussian samples. Output: results/search_trellis_stage2.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from stcquant.sstcq import UNGERBOECK_POLYS  # noqa: E402
from search_trellis_packing import (  # noqa: E402
    dev,
    gap_db,
    make_quantizer,
    prev_tables,
    tables_bitshift,
    tables_lfsr,
)


def tables_lfsr_parity(nu, a, bmask, parity_fn):
    S = 1 << nu
    next_s = np.zeros((S, 2), dtype=np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        y0 = s & 1
        p = parity_fn(s)
        for b in (0, 1):
            ns = (s >> 1) ^ (a if y0 else 0) ^ (bmask if b else 0)
            next_s[s, b] = ns & (S - 1)
            next_c[s, b] = (b << 1) | p
    return prev_tables(next_s, next_c)


def randperm_tables(nu, seed_i):
    """Rebuild the seed_i-th random-permutation trellis from stage 1 (rng 7, sequence)."""
    rng = np.random.default_rng(7)
    S = 1 << nu
    target = None
    for i in range(seed_i + 1):
        p0 = rng.permutation(S)
        p1 = rng.permutation(S)
        target = (p0, p1)
    p0, p1 = target
    next_s = np.stack([p0, p1], axis=1).astype(np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        next_c[s, 0] = s & 1
        next_c[s, 1] = 2 + (s & 1)
    return prev_tables(next_s, next_c)


def gauss(seed, N, D):
    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.randn(N, D, generator=g, device=dev)
    return X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True))


def eval_paired(name, tables, nu, X, K_max, ex_R, base_per_vec=None):
    q = make_quantizer(nu, tables)
    gap, per_vec = gap_db(q, X, K_max, ex_R)
    out = {"gap_db": gap}
    if base_per_vec is not None:
        d = 10.0 * torch.log10(per_vec.clamp(min=1e-30) / base_per_vec.clamp(min=1e-30))
        out["diff_db_mean"] = float(d.mean().item())
        out["diff_db_sem"] = float(d.std().item() / np.sqrt(d.numel()))
    return out


def main():
    t0 = time.time()
    stage1 = json.loads((BENCH / "results" / "search_trellis_packing.json").read_text())
    best_rand = min((r for r in stage1["results"] if r["name"].startswith("randperm")),
                    key=lambda z: z["gap_db"])
    rand_i = int(best_rand["name"].split("_")[1])
    print(f"best randperm: {best_rand}", flush=True)

    out = {"finalists": {}, "parity": {}, "nu6": {}}

    # ---------- Part A: finalist validation at nu=4 ----------
    nu = 4
    h0, h1 = UNGERBOECK_POLYS[nu]
    cands = {
        "ungerboeck": tables_lfsr(nu, h0 >> 1, h1 >> 1),
        "lfsr_a9_b4": tables_lfsr(nu, 9, 4),
        "lfsr_a11_b7": tables_lfsr(nu, 11, 7),
        "lfsr_a9_b7": tables_lfsr(nu, 9, 7),
        "lfsr_a12_b5": tables_lfsr(nu, 12, 5),
        f"randperm_{rand_i}": randperm_tables(nu, rand_i),
        "bitshift_left": tables_bitshift(nu, "left"),
        "bitshift_right": tables_bitshift(nu, "right"),
    }
    K3, ex3 = find_kmax_for_rate(128, 3.0)
    base_q = make_quantizer(nu, cands["ungerboeck"])
    for name, tab in cands.items():
        rec = {"seeds_R3_D128": {}, "rates_seed999_D128": {}, "D256_R3_seed999": None}
        for seed in (999, 1000, 1001, 1002):
            X = gauss(seed, 4096, 128)
            _, base_pv = gap_db(base_q, X, K3, ex3)
            rec["seeds_R3_D128"][str(seed)] = eval_paired(name, tab, nu, X, K3, ex3, base_pv)
        X = gauss(999, 4096, 128)
        _, base_pv_cache = gap_db(base_q, X, K3, ex3)
        for R in (1.0, 2.0, 4.0, 5.0):
            Km, exR = find_kmax_for_rate(128, R)
            rec["rates_seed999_D128"][str(R)] = eval_paired(name, tab, nu, X, Km, exR, None)
        K256, ex256 = find_kmax_for_rate(256, 3.0)
        X256 = gauss(999, 2048, 256)
        rec["D256_R3_seed999"] = eval_paired(name, tab, nu, X256, K256, ex256, None)
        out["finalists"][name] = rec
        print(f"A {name}: R3seeds(mean diff)="
              f"{np.mean([v['diff_db_mean'] for v in rec['seeds_R3_D128'].values()]):+.4f} dB", flush=True)

    # ---------- Part B: parity variants at nu=4, R=3, seed999, N=2048 ----------
    X = gauss(999, 2048, 128)
    _, base_pv = gap_db(base_q, X, K3, ex3)
    par_results = []
    for w in range(16):
        for tag, (a, bm) in {"base_next": (h0 >> 1, h1 >> 1), "best_next": (9, 4)}.items():
            if w == 0:
                pf = lambda s: 0  # noqa: E731
                pname = "const0"
            else:
                pf = lambda s, w=w: bin(w & s).count("1") & 1  # noqa: E731
                pname = f"lin{w}"
            tab = tables_lfsr_parity(nu, a, bm, pf)
            r = eval_paired(f"{tag}_{pname}", tab, nu, X, K3, ex3, base_pv)
            par_results.append({"name": f"{tag}_{pname}", **r})
    # constant-1 parity
    for tag, (a, bm) in {"base_next": (h0 >> 1, h1 >> 1), "best_next": (9, 4)}.items():
        tab = tables_lfsr_parity(nu, a, bm, lambda s: 1)
        r = eval_paired(f"{tag}_const1", tab, nu, X, K3, ex3, base_pv)
        par_results.append({"name": f"{tag}_const1", **r})
    # random parity + random perm
    rng = np.random.default_rng(99)
    S = 1 << nu
    for i in range(60):
        next_s = np.stack([rng.permutation(S), rng.permutation(S)], axis=1).astype(np.int32)
        par = rng.integers(0, 2, size=S)
        next_c = np.zeros((S, 2), dtype=np.int32)
        next_c[:, 0] = par
        next_c[:, 1] = 2 + par
        tab = prev_tables(next_s, next_c)
        r = eval_paired(f"randperm_randpar_{i}", tab, nu, X, K3, ex3, base_pv)
        par_results.append({"name": f"randperm_randpar_{i}", **r})
    par_results.sort(key=lambda z: z["gap_db"])
    out["parity"] = {"results": par_results}
    print("B top5:", [(r["name"], round(r["gap_db"], 4)) for r in par_results[:5]], flush=True)

    # ---------- Part C: nu=6 mini-search ----------
    nu6 = 6
    S6 = 1 << nu6
    valid = []
    for a in range(S6):
        for bm in range(S6):
            if tables_lfsr(nu6, a, bm) is not None:
                valid.append((a, bm))
    h0_6, h1_6 = UNGERBOECK_POLYS[nu6]
    base6 = (h0_6 >> 1, h1_6 >> 1)
    rng6 = np.random.default_rng(123)
    picks = [base6] + [valid[i] for i in rng6.choice(len(valid), size=239, replace=False)]
    X6 = gauss(999, 2048, 128)
    base6_q = make_quantizer(nu6, tables_lfsr(nu6, *base6))
    _, base6_pv = gap_db(base6_q, X6, K3, ex3)
    base_gap6 = float(10 * np.log10(0)) if False else None
    res6 = []
    for (a, bm) in picks:
        tab = tables_lfsr(nu6, a, bm)
        r = eval_paired(f"lfsr6_a{a}_b{bm}", tab, nu6, X6, K3, ex3, base6_pv)
        res6.append({"name": f"lfsr6_a{a}_b{bm}", "a": a, "b": bm, **r})
    res6.sort(key=lambda z: z["gap_db"])
    base_entry = [r for r in res6 if r["a"] == base6[0] and r["b"] == base6[1]][0]
    out["nu6"] = {"n_valid": len(valid), "baseline": base_entry, "top": res6[:15],
                  "rank_of_baseline": sorted(res6, key=lambda z: z["gap_db"]).index(base_entry) + 1,
                  "n_evaluated": len(res6)}
    print(f"C nu6 baseline {base_entry['gap_db']:.4f} dB rank "
          f"{out['nu6']['rank_of_baseline']}/{len(res6)}; top: "
          f"{[(r['name'], round(r['gap_db'],4)) for r in res6[:5]]}", flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = BENCH / "results" / "search_trellis_stage2.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

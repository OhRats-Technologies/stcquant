#!/usr/bin/env python3
"""Paired KL / Top-1 comparison of RTN int4 vs F2BP-4 Qwen4 trunks at equal total bytes.

Reads artifacts/trunk4_test/per_token.npz from
`run_qwen4_ideal_codec_ceiling.py --trunk-test`. Both paths of each pair are scored
against the same in-run BF16 pass on the matched 2,046 tokens. 95% intervals come from a
64-token block bootstrap with 5,000 resamples. Writes benchmarks/results/qwen4_trunk4_paired.json.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOCK, NBOOT = 64, 5000


def block_ci(d, rng):
    nb = len(d) // BLOCK
    blocks = d[: nb * BLOCK].reshape(nb, BLOCK).mean(1)
    boots = blocks[rng.integers(0, nb, size=(NBOOT, nb))].mean(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    z = np.load(os.path.join(ROOT, "artifacts", "trunk4_test", "per_token.npz"))
    rng = np.random.default_rng(0)
    rows = []
    for g in (4, 6, 8):
        a, b = f"Rescue-{g}G|actual", f"Rescue-{g}G-T4F|actual"
        kl_a, kl_b = z[f"{a}|kl_run"], z[f"{b}|kl_run"]
        t_a, t_b = z[f"{a}|t1_run"].astype(float), z[f"{b}|t1_run"].astype(float)
        dkl, dt1 = kl_b - kl_a, t_b - t_a
        r = {"size_gb": g, "rtn4_kl": float(kl_a.mean()), "f2bp4_kl": float(kl_b.mean()),
             "rtn4_top1": float(t_a.mean()), "f2bp4_top1": float(t_b.mean()),
             "dkl": float(dkl.mean()), "dkl_ci95": block_ci(dkl, rng),
             "dtop1": float(dt1.mean()), "dtop1_ci95": block_ci(dt1, rng),
             "ideal_kl": float(z[f"Rescue-{g}G|ideal|kl_run"].mean())}
        r["share_of_ideal_headroom"] = r["dkl"] / (r["ideal_kl"] - r["rtn4_kl"])
        rows.append(r)
        print(f"{g}G  KL {r['rtn4_kl']:.4f} -> {r['f2bp4_kl']:.4f}  dKL {r['dkl']:+.4f} "
              f"[{r['dkl_ci95'][0]:+.4f},{r['dkl_ci95'][1]:+.4f}]  Top-1 {100*r['rtn4_top1']:.2f} -> "
              f"{100*r['f2bp4_top1']:.2f} ({100*r['dtop1']:+.2f} pp [{100*r['dtop1_ci95'][0]:+.2f},"
              f"{100*r['dtop1_ci95'][1]:+.2f}])  share of all-ideal headroom {100*r['share_of_ideal_headroom']:.0f}%")
    out = os.path.join(ROOT, "benchmarks", "results", "qwen4_trunk4_paired.json")
    json.dump({"protocol": "matched 2,046 tokens, vs in-run BF16, 64-token block bootstrap x5000", "rows": rows},
              open(out, "w"), indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

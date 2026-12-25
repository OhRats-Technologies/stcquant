#!/usr/bin/env python3
"""Measure the slope-parameterized operating curve of nu=8 ECTCQ on N(0, 1).

For each Lagrangian slope `lam` (distortion per bit, unit-variance units) the
step `delta*(lam)` minimizes the measured Lagrangian `D + lam * R`: a uniform scan
of `--scan` points in log delta over a 4-decade bracket, then golden-section
refinement between the scan neighbours of the best point (J is not unimodal in delta). The result is a property of the code on its design source,
used to set `delta` for a requested slope and to predict (R, D) when planning.
Search brackets are checked: an optimum on a bracket edge is an error.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from water.codecs.ectcq import _run_ectcq_emp_gpu  # noqa: E402


def measure(X, delta, lam):
    U, R = _run_ectcq_emp_gpu(X, delta, lam)
    D = float((U - X).double().pow(2).mean().item())
    return R, D, D + lam * R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--points", type=int, required=True)
    ap.add_argument("--lam-max", type=float, required=True)
    ap.add_argument("--lam-min", type=float, required=True)
    ap.add_argument("--scan", type=int, required=True, help="log-delta scan points")
    ap.add_argument("--iters", type=int, required=True, help="golden-section iterations")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "results", "ectcq_slope_calibration.json"))
    a = ap.parse_args()

    g = torch.Generator(device="cuda").manual_seed(a.seed)
    T = 256
    X = torch.randn((a.samples // T, T), device="cuda", generator=g, dtype=torch.float32)
    rows = []
    t0 = time.time()
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for i in range(a.points):
        lam = math.exp(math.log(a.lam_max) + (math.log(a.lam_min) - math.log(a.lam_max)) * i / (a.points - 1))
        # Scan 4 decades of log delta around sqrt(lam), then refine between the best point's neighbours.
        c0 = math.log(math.sqrt(lam))
        grid = [c0 - 2 * math.log(10.0) + 4 * math.log(10.0) * j / (a.scan - 1) for j in range(a.scan)]
        vals = [measure(X, math.exp(x), lam) for x in grid]
        jb = min(range(a.scan), key=lambda j: vals[j][2])
        if jb in (0, a.scan - 1) and vals[jb][0] > 0:
            raise RuntimeError(f"optimum on scan edge at lam={lam}")
        lo, hi = grid[max(jb - 1, 0)], grid[min(jb + 1, a.scan - 1)]
        x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
        f1, f2 = measure(X, math.exp(x1), lam), measure(X, math.exp(x2), lam)
        for _ in range(a.iters):
            if f1[2] <= f2[2]:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - phi * (hi - lo)
                f1 = measure(X, math.exp(x1), lam)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + phi * (hi - lo)
                f2 = measure(X, math.exp(x2), lam)
        xb, fb = (x1, f1) if f1[2] <= f2[2] else (x2, f2)
        if vals[jb][2] < fb[2]:
            xb, fb = grid[jb], vals[jb]
        R, D, J = fb
        rows.append({"lam": lam, "delta": math.exp(xb), "rate_bpw": R, "nmse": D, "J": J,
                     "bracket_log_width": hi - lo})
        print(f"lam={lam:.3e} delta={math.exp(xb):.4e} R={R:.4f} D={D:.4e} "
              f"gap={10*math.log10(max(D,1e-30)/4.0**(-R)) if R > 0 else 0:+.2f} dB  ({time.time()-t0:.0f}s)",
              flush=True)
    json.dump({"source": "N(0,1)", "samples": a.samples, "T": T, "seed": a.seed,
               "rows": rows}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

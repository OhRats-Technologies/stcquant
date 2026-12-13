#!/usr/bin/env python3
"""Stage 3: fresh-seed validation of trellis finalists (selection-bias check).

nu=4: baseline (9,2) vs a9_b7, a9_b4 on seeds 2000-2003.
nu=6: baseline (33,10) vs stage-2 top-5 on seeds 2000-2003, plus rates/D256.
Paired per-vector diffs vs the respective baseline. Output:
results/search_trellis_stage3.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from search_trellis_packing import gap_db, make_quantizer, tables_lfsr  # noqa: E402
from search_trellis_stage2 import eval_paired, gauss  # noqa: E402


def main():
    t0 = time.time()
    out = {}
    K3, ex3 = find_kmax_for_rate(128, 3.0)
    groups = [
        (4, {"base_a9_b2": (9, 2), "a9_b7": (9, 7), "a9_b4": (9, 4)}, "base_a9_b2"),
        (6, {"base_a33_b10": (33, 10), "a61_b31": (61, 31), "a38_b25": (38, 25),
             "a57_b31": (57, 31), "a59_b26": (59, 26), "a46_b30": (46, 30)}, "base_a33_b10"),
    ]
    for nu, cands, base_name in groups:
        tabs = {k: tables_lfsr(nu, a, b) for k, (a, b) in cands.items()}
        base_q = make_quantizer(nu, tabs[base_name])
        g_out = {}
        for name, tab in tabs.items():
            rec = {"seeds_R3": {}, "rates_seed2000": {}, "D256_R3_seed2000": None}
            for seed in (2000, 2001, 2002, 2003):
                X = gauss(seed, 4096, 128)
                _, base_pv = gap_db(base_q, X, K3, ex3)
                rec["seeds_R3"][str(seed)] = eval_paired(name, tab, nu, X, K3, ex3, base_pv)
            X = gauss(2000, 4096, 128)
            for R in (2.0, 4.0, 5.0):
                Km, exR = find_kmax_for_rate(128, R)
                rec["rates_seed2000"][str(R)] = eval_paired(name, tab, nu, X, Km, exR, None)
            K256, ex256 = find_kmax_for_rate(256, 3.0)
            X256 = gauss(2000, 2048, 256)
            rec["D256_R3_seed2000"] = eval_paired(name, tab, nu, X256, K256, ex256, None)
            diffs = [v["diff_db_mean"] for v in rec["seeds_R3"].values()]
            rec["mean_diff_R3_fresh"] = float(np.mean(diffs))
            g_out[name] = rec
            print(f"nu{nu} {name}: fresh mean diff {rec['mean_diff_R3_fresh']:+.4f} dB "
                  f"per-seed {[round(d,4) for d in diffs]}", flush=True)
        out[f"nu{nu}"] = g_out
    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "search_trellis_stage3.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

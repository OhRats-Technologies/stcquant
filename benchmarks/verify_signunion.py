#!/usr/bin/env python3
"""Rate-matched sign-union sweep (standard nu=6 encoder) + iterative-WAVA TB.

Arms per (D,R): base; free antipode (sign bit in stored scale, full Kmax);
paid sign-union b=1..4 (2^b masks, Kmax(D, R-b/D), mask index paid inside
the RD-bit budget). Masks: +1, -1 (antipode), then seeded random +/-1 rows.
TB arm: encode_with(WAVA-iter3) at full Kmax for (128,3),(128,5).
Output: results/verify_signunion.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from search_trellis_packing import tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any  # noqa: E402
from verify_tailbiting2 import DP, encode_with  # noqa: E402

dev = torch.device("cuda:0")


def main():
    t0 = time.time()
    out = {}
    qbase = make_q_any(6, tables_lfsr(6, 33, 10))
    dp = DP(6, 33, 10)

    def encode_masked(X, K_max, mask):
        rec = qbase.quantize_rotated(X * mask, K_max=K_max, scale_lam=0.0, chunk=8192)
        return rec * mask

    for D, R in ((128, 3.0), (128, 5.0), (64, 5.0), (256, 3.0)):
        X = gauss(999, 2048, D)
        rng = np.random.default_rng(11)
        masks = [np.ones(D, dtype=np.float32), -np.ones(D, dtype=np.float32)]
        for _ in range(14):
            masks.append(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=D))
        masks_t = [torch.tensor(m, device=dev) for m in masks]
        res = {}

        def best_over(idxs, K_max):
            best = None
            for i in idxs:
                rec = encode_masked(X, K_max, masks_t[i])
                mse = ((X - rec) ** 2).mean(dim=-1)
                best = mse if best is None else torch.minimum(best, mse)
            return 10 * math.log10(best.mean().item() * 4.0 ** R)

        Kfull, exR = find_kmax_for_rate(D, R)
        res["base"] = best_over([0], Kfull)
        res["free_anti"] = best_over([0, 1], Kfull)
        for b in (1, 2, 3, 4):
            Kb, _ = find_kmax_for_rate(D, R - b / D)
            res[f"paid_b{b}"] = best_over(list(range(2 ** b)), Kb)
        out[f"D{D}_R{R}"] = res
        print(f"D{D} R{R}: " + " ".join(f"{k}={v:+.4f}" for k, v in res.items()), flush=True)

    # TB via iterative WAVA-3 at D128
    for R in (3.0, 5.0):
        K_max, ex_R = find_kmax_for_rate(128, R)
        X = gauss(999, 2048, 128)
        rec = encode_with(X, K_max, lambda z: dp.wava_iter(z, passes=3)[:2])
        g = 10 * math.log10(((X - rec) ** 2).mean().item() * 4.0 ** ex_R)
        out[f"TBwava3_D128_R{R}"] = {"gap": g}
        print(f"TB-wava3 D128 R{R}: {g:+.4f} dB", flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "verify_signunion.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

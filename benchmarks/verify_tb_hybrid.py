#!/usr/bin/env python3
"""Hybrid TB encoder quality + D1536 spot checks.

Hybrid: iterative WAVA (3 passes, per-vector init states) for all rows;
exact cyclic DP only on miss rows. Compared vs base / base+anti / TB-exact
at D128 R3/R5 (N=2048), and D1536 R4 (N=512) base/anti/WAVA-hybrid.
Output: results/verify_tb_hybrid.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from search_trellis_packing import tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any  # noqa: E402
from verify_exact_tb import ExactTB  # noqa: E402
from verify_tailbiting2 import DP, encode_with  # noqa: E402

dev = torch.device("cuda:0")


def wava_hybrid_viterbi(dp, exact, z, passes=3):
    """DP.wava_iter logic but return raw last-pass U + hit; exact on misses."""
    init = None
    U = K = start = end = None
    for _ in range(passes):
        U, K, start, end = dp.run(z, init_states=init)
        init = end
    hit = (end == start)
    if bool((~hit).any()):
        idx = (~hit).nonzero(as_tuple=True)[0]
        U_ex, K_ex = exact.viterbi(z[idx])
        U = U.clone(); K = K.clone()
        U[idx] = U_ex
        K[idx] = K_ex
    return U, K


def gap(X, rec, ex_R):
    return 10 * math.log10(((X - rec) ** 2).mean().item() * 4.0 ** ex_R)


def main():
    t0 = time.time()
    out = {}
    dp = DP(6, 33, 10)
    exact = ExactTB(6, 33, 10)
    qbase = make_q_any(6, tables_lfsr(6, 33, 10))

    for D, R, N in ((128, 3.0, 2048), (128, 5.0, 2048), (1536, 4.0, 512)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, N, D)
        rec_base = qbase.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
        rec_base_neg = qbase.quantize_rotated(-X, K_max=K_max, scale_lam=0.0, chunk=8192)
        mse_b = ((X - rec_base) ** 2).mean(dim=-1)
        mse_bn = ((X - (-rec_base_neg)) ** 2).mean(dim=-1)
        rec_ba = torch.where((mse_bn < mse_b).unsqueeze(-1), -rec_base_neg, rec_base)
        res = {"base": gap(X, rec_base, ex_R), "base_anti": gap(X, rec_ba, ex_R)}
        if D == 128:
            rec_hyb = encode_with(X, K_max, lambda z: wava_hybrid_viterbi(dp, exact, z, 3))
            res["tb_hybrid"] = gap(X, rec_hyb, ex_R)
            rec_hyb_neg = encode_with(-X, K_max, lambda z: wava_hybrid_viterbi(dp, exact, z, 3))
            cand = -rec_hyb_neg
            mse_h = ((X - rec_hyb) ** 2).mean(dim=-1)
            mse_hn = ((X - cand) ** 2).mean(dim=-1)
            rec_hyb_a = torch.where((mse_hn < mse_h).unsqueeze(-1), cand, rec_hyb)
            res["tb_hybrid_anti"] = gap(X, rec_hyb_a, ex_R)
        else:
            # D1536: WAVA-iter3 + pinned fallback (exact too slow to be useful here; hybrid subsets small)
            rec_hyb = encode_with(X, K_max, lambda z: wava_hybrid_viterbi(dp, exact, z, 3))
            res["tb_hybrid"] = gap(X, rec_hyb, ex_R)
        out[f"D{D}_R{R}"] = res
        print(f"D{D} R{R} N{N}: " + " ".join(f"{k}={v:+.4f}" for k, v in res.items()), flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "verify_tb_hybrid.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

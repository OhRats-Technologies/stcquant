#!/usr/bin/env python3
"""Exact tail-biting encoder (batched per-s0 DP) at N=2048-scales:
base vs base+antipode vs TB-exact vs TB-exact+antipode, nu=6.
Also ray-grid on top of TB-exact+antipode at (64,5) and (128,5) coarse grid.
Output: results/verify_exact_tb.json.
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
from verify_tailbiting2 import encode_with  # noqa: E402

dev = torch.device("cuda:0")
OFFSETS = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)


class ExactTB:
    def __init__(self, nu, a, bmask):
        self.S = 1 << nu
        ps, pc = tables_lfsr(nu, a, bmask)
        self.ps = torch.tensor(ps, dtype=torch.long, device=dev)
        self.pc = torch.tensor(pc, dtype=torch.long, device=dev)

    def viterbi(self, z):
        """Exact min over closed paths. Batched over s0 in blocks of 16.
        Returns U [N,D], K [N]."""
        N, D = z.shape
        S = self.S
        ar = torch.arange(N, device=dev)
        u_near = 4.0 * torch.floor((z.unsqueeze(-1) - OFFSETS) * 0.25 + 0.5) + OFFSETS
        d = (z.unsqueeze(-1) - u_near) ** 2
        best_U = torch.empty_like(z)
        best_K = torch.zeros(N, dtype=torch.int64, device=dev)
        best_cost = torch.full((N,), 1e30, device=dev)
        BK = 16
        for s0_lo in range(0, S, BK):
            s0s = torch.arange(s0_lo, min(s0_lo + BK, S), device=dev)
            B = len(s0s)
            cost = torch.full((N, B, S), 1e30, device=dev, dtype=torch.float32)
            cost[ar[:, None], torch.arange(B, device=dev)[None, :], s0s[None, :]] = 0.0
            choices = []
            for t in range(D):
                # trans[n,b,s',k] = cost[n,b,ps[s',k]] + d[n,pc[s',k]]
                trans = cost[:, :, self.ps] + d[:, t][:, None, self.pc]
                newcost, ch = trans.min(dim=3)  # [N,B,S]
                choices.append(ch.to(torch.uint8))
                cost = newcost
            # final cost at closed state s0: cost[n,b,s0s[b]]
            final = cost[ar[:, None], torch.arange(B, device=dev)[None, :], s0s[None, :]]  # [N,B]
            # traceback per (n,b) would be heavy; instead traceback only block winners:
            # per vector, winning b* = argmin final; traceback needs per-(n,b) paths only for winners.
            win_b, win_s0_idx = final.min(dim=1)
            # traceback all b in block comparing dist after reconstruction is costly;
            # simpler: traceback for each b but only keep winners (B small, D*N*B ops in python loop over t)
            for bi in range(B):
                s0v = int(s0s[bi])
                cur = torch.full((N,), s0v, dtype=torch.long, device=dev)
                U = torch.empty_like(z)
                for t in range(D - 1, -1, -1):
                    bidx = choices[t][ar, bi, cur].long()
                    coset = self.pc[cur, bidx]
                    U[:, t] = u_near[ar, t, coset]
                    cur = self.ps[cur, bidx]
                v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
                K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
                take = (win_s0_idx == bi) & (win_b < best_cost)
                best_U = torch.where(take.unsqueeze(-1), U, best_U)
                best_K = torch.where(take, K, best_K)
                best_cost = torch.where(take, win_b, best_cost)
            del choices, cost
        return best_U, best_K


def gap(X, rec, ex_R):
    return 10 * math.log10(((X - rec) ** 2).mean().item() * 4.0 ** ex_R)


def main():
    t0 = time.time()
    out = {}
    tb = ExactTB(6, 33, 10)
    qbase = make_q_any(6, tables_lfsr(6, 33, 10))
    for D, R in ((128, 3.0), (128, 5.0), (64, 5.0), (256, 3.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 2048, D)
        rec_base = qbase.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
        rec_base_neg = qbase.quantize_rotated(-X, K_max=K_max, scale_lam=0.0, chunk=8192)
        mse_b = ((X - rec_base) ** 2).mean(dim=-1)
        mse_bn = ((X - (-rec_base_neg)) ** 2).mean(dim=-1)
        rec_ba = torch.where((mse_bn < mse_b).unsqueeze(-1), -rec_base_neg, rec_base)
        rec_tb = encode_with(X, K_max, lambda z: tb.viterbi(z))
        rec_tb_neg = encode_with(-X, K_max, lambda z: tb.viterbi(z))
        cand = -rec_tb_neg
        mse_tb = ((X - rec_tb) ** 2).mean(dim=-1)
        mse_tbn = ((X - cand) ** 2).mean(dim=-1)
        rec_tba = torch.where((mse_tbn < mse_tb).unsqueeze(-1), cand, rec_tb)
        key = f"D{D}_R{R}"
        out[key] = {"base": gap(X, rec_base, ex_R), "base_anti": gap(X, rec_ba, ex_R),
                    "tb_exact": gap(X, rec_tb, ex_R), "tb_exact_anti": gap(X, rec_tba, ex_R)}
        print(key, {k: round(v, 4) for k, v in out[key].items()}, flush=True)

    # ray grid on top of TB-exact+anti at (64,5),(128,5): coarse 9 radii
    for D, R in ((64, 5.0), (128, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 2048, D)
        E_max = (D + 8.0 * K_max) / 4.0
        Rmax = math.sqrt(E_max)
        ynorm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp(min=1e-12)
        best_mse = None
        # antipode handled by encoding +/-X at each radius and taking min
        for fr in np.linspace(0.8, 1.0, 9):
            for sgn in (1.0, -1.0):
                alpha = (fr * Rmax / ynorm) * sgn
                # encode_with handles alpha internally from R_init; instead direct:
                U, K = tb.viterbi(X * alpha)
                feas = K <= K_max
                if not bool(feas.any()):
                    continue
                s = (X * U).sum(dim=-1, keepdim=True) / (U * U).sum(dim=-1, keepdim=True).clamp(min=1e-30)
                mse = ((X - s * U) ** 2).mean(dim=-1)
                mse = torch.where(feas, mse, torch.full_like(mse, 1e30))
                best_mse = mse if best_mse is None else torch.minimum(best_mse, mse)
        g = 10 * math.log10(best_mse.mean().item() * 4.0 ** ex_R)
        out[f"ray_tbanti_D{D}_R{R}"] = {"gap": g}
        print(f"ray+TB+anti D{D} R{R}: {g:+.4f} dB", flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "verify_exact_tb.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lagrangian exact-encoder test vs the deployed radius+shrink encoder.

For fixed scale alpha (same R_init as SSTCQQuantizer.quantize_rotated
non-fast path), the Lagrangian Viterbi DP minimises sum_t [(z_t-u_t)^2 +
lam*tri(m_t)] exactly over trellis paths (per-step separable costs).
Per-vector bisection on lam hits sum tri(m_t) <= K_max at the boundary.
Final codeword scaled by s_mse (scale_lam=0 equivalent). Compared paired
against SSTCQQuantizer.quantize_rotated at identical (D, R, seed).

Output: results/search_encoder_lagrangian.json. Printed summary only.
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stcquant import SSTCQQuantizer, find_kmax_for_rate  # noqa: E402
from stcquant.sstcq import build_trellis_tables  # noqa: E402

dev = torch.device("cuda:0")


def precompute(z, offsets):
    u_near = 4.0 * torch.floor((z.unsqueeze(-1) - offsets) * 0.25 + 0.5) + offsets
    d = (z.unsqueeze(-1) - u_near) ** 2
    v = torch.floor(2.0 * u_near.abs() + 0.5).long()
    m = (v - 1) // 2
    tri = (m * (m + 1) // 2).float()
    return u_near, d, tri


def dp_lagrangian(u_near, d, tri, lam, ps, pc):
    N, D, _ = u_near.shape
    S = ps.shape[0]
    ar = torch.arange(N, device=dev)
    cost = torch.full((N, S), 1e30, device=dev, dtype=torch.float32)
    cost[:, 0] = 0.0
    choices = []
    for t in range(D):
        ec = d[:, t][:, pc] + lam[:, None, None] * tri[:, t][:, pc]  # [N,S,2]
        trans = cost[:, ps] + ec
        newcost, ch = trans.min(dim=2)
        choices.append(ch)
        cost = newcost
    cur = cost.argmin(dim=-1)
    U = torch.empty_like(u_near[:, :, 0])
    for t in range(D - 1, -1, -1):
        b = choices[t][ar, cur]
        coset = pc[cur, b]
        U[:, t] = u_near[ar, t, coset]
        cur = ps[cur, b]
    v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
    K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
    return U, K


def lagrangian_encode(Y, K_max, ps, pc, offsets):
    N, D = Y.shape
    E_max = (D + 8.0 * K_max) / 4.0
    R_init = math.sqrt(max(E_max - 0.08 * D, 0.25 * D))
    ynorm = torch.linalg.norm(Y, dim=-1, keepdim=True).clamp(min=1e-12)
    alpha = R_init / ynorm
    z = (Y * alpha).contiguous()
    u_near, d, tri = precompute(z, offsets)

    lo = torch.zeros(N, device=dev)
    hi = torch.ones(N, device=dev)
    # expand hi until feasible per vector
    for _ in range(12):
        _, K_hi = dp_lagrangian(u_near, d, tri, hi, ps, pc)
        bad = K_hi > K_max
        if not bool(bad.any()):
            break
        hi = torch.where(bad, hi * 2.0, hi)
    best_u = torch.full_like(z, 0.5)
    best_K = torch.zeros(N, dtype=torch.int64, device=dev)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        U, K = dp_lagrangian(u_near, d, tri, mid, ps, pc)
        ok = K <= K_max
        take = ok & (K >= best_K)
        best_u = torch.where(take.unsqueeze(-1), U, best_u)
        best_K = torch.where(take, K, best_K)
        lo = torch.where(ok, lo, mid)   # infeasible lambda -> raise lower bound
        hi = torch.where(ok, mid, hi)   # feasible lambda -> lower upper bound
    # s_mse scaling (scale_lam=0)
    s = (Y * best_u).sum(dim=-1, keepdim=True) / (best_u * best_u).sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return (s * best_u), best_K


def main():
    t0 = time.time()
    nu = 6
    q = SSTCQQuantizer(nu=nu, device=dev)
    prev_s, prev_c, _, _ = build_trellis_tables(nu)
    ps = torch.tensor(prev_s, dtype=torch.long, device=dev)
    pc = torch.tensor(prev_c, dtype=torch.long, device=dev)
    offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)

    out = {}
    for D, R in ((128, 3.0), (128, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        for seed in (999, 2000):
            g = torch.Generator(device=dev).manual_seed(seed)
            X = torch.randn(2048, D, generator=g, device=dev)
            X = X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True))
            rec_base = q.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
            rec_lag, K_lag = lagrangian_encode(X, K_max, ps, pc, offsets)
            mse_b = ((X - rec_base) ** 2).mean(dim=-1)
            mse_l = ((X - rec_lag) ** 2).mean(dim=-1)
            gap_b = 10 * math.log10(mse_b.mean().item() * 4.0 ** ex_R)
            gap_l = 10 * math.log10(mse_l.mean().item() * 4.0 ** ex_R)
            diff = 10 * torch.log10(mse_l.clamp(min=1e-30) / mse_b.clamp(min=1e-30))
            key = f"D{D}_R{R}_seed{seed}"
            out[key] = {"gap_base": gap_b, "gap_lagrangian": gap_l,
                        "diff_mean_db": float(diff.mean()), "diff_sem_db": float(diff.std() / (diff.numel() ** 0.5)),
                        "frac_better": float((mse_l < mse_b).float().mean()),
                        "K_lag_mean_frac": float((K_lag.float() / K_max).mean())}
            print(f"{key}: base {gap_b:.4f} lag {gap_l:.4f} diff {out[key]['diff_mean_db']:+.4f} "
                  f"+/- {out[key]['diff_sem_db']:.4f} dB, frac_better {out[key]['frac_better']:.3f}, "
                  f"K/Kmax {out[key]['K_lag_mean_frac']:.3f}", flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "search_encoder_lagrangian.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

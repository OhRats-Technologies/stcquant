#!/usr/bin/env python3
"""Stage 4 (breakthrough attempts):
  A) Best-found LFSR packing vs nu in {2,3,4,5,6,7,8} (exhaustive nu<=5,
     sampled nu>=6) at D=128, R=3 — is the nu>=6 saturation real, or tap
     quality confounding?
  B) Time-varying parity trellises at nu=6 (per-step parity masks w_t,
     LFSR next-state fixed): rotating taps, cumulative masks, alternating,
     random masks (upper-bound probe). Custom DP encoder, validated by
     replicating the time-invariant searched candidate.
  C) Fresh-seed validation (seeds 3000/3001) of the best nu=8 and best
     time-varying candidates vs the deployed nu=6 trellis.

Output: results/search_trellis_stage4.json.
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
from stcquant.sstcq import UNGERBOECK_POLYS  # noqa: E402
from search_trellis_packing import gap_db, make_quantizer, tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402

dev = torch.device("cuda:0")


def valid_lfsr_pairs(nu):
    """Vectorised regularity check for LFSR tap pairs (a, bmask)."""
    S = 1 << nu
    ns = np.arange(S)[:, None, None]  # [S,1,1]
    y0 = np.array([0, 1])[None, :, None]
    b = np.array([0, 1])[None, None, :]
    valid = []
    for a in range(S):
        x = ns ^ (y0 * a)  # broadcast [S,2,1]
        for bm in range(S):
            v = x ^ (b * bm)  # [S,2,2]
            top = (v >> (nu - 1)) & 1 if nu > 1 else (v >> 0) & 1
            if bool(((top == 0).sum(axis=(1, 2)) == 2).all()):
                valid.append((a, bm))
    return valid


def make_q_any(nu, tables):
    """SSTCQQuantizer with arbitrary nu (bypass __init__ poly restriction)."""
    from stcquant.sstcq import SSTCQQuantizer
    q = object.__new__(SSTCQQuantizer)
    q.nu = nu
    q.S = 1 << nu
    q.device = dev
    ps, pc = tables
    q.prev_s_i32 = torch.tensor(ps, dtype=torch.int32, device=dev).contiguous()
    q.prev_c_i32 = torch.tensor(pc, dtype=torch.int32, device=dev).contiguous()
    q.prev_s_i64 = q.prev_s_i32.long()
    q.prev_c_i64 = q.prev_c_i32.long()
    q.offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)
    q._triton_kern = None
    return q


def search_nu(nu, X, K_max, ex_R, sample=None, include=(), rng_seed=123):
    pairs = valid_lfsr_pairs(nu)
    rng = np.random.default_rng(rng_seed)
    if sample is not None and len(pairs) > sample:
        picks = [pairs[i] for i in rng.choice(len(pairs), size=sample, replace=False)]
    else:
        picks = pairs
    for p in include:
        if p in pairs and p not in picks:
            picks.append(p)
    best = None
    for (a, bm) in picks:
        tab = tables_lfsr(nu, a, bm)
        if tab is None:
            continue
        q = make_q_any(nu, tab)
        g, _ = gap_db(q, X, K_max, ex_R)
        if best is None or g < best[0]:
            best = (g, a, bm)
    return {"n_valid": len(pairs), "n_evaluated": len(picks), "best_gap": best[0],
            "best_a": best[1], "best_b": best[2]}


# ---------- time-varying parity DP encoder (nu=6) ----------
def build_tv_tables(nu, a, bmask, masks):
    """prev_s (time-invariant) and per-step prev_c[t] for parity masks w_t.

    next_s(s,b) = (s>>1) ^ (y0?a:0) ^ (b?bmask:0), y0=s&1 (LFSR);
    coset on edge (s,b) at step t: c = (b<<1) | parity(w_t & s)."""
    S = 1 << nu
    D = len(masks)
    next_s = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        y0 = s & 1
        for b in (0, 1):
            next_s[s, b] = ((s >> 1) ^ (a if y0 else 0) ^ (bmask if b else 0)) & (S - 1)
    prev_s = np.zeros((S, 2), dtype=np.int32)
    prev_c_t = np.zeros((D, S, 2), dtype=np.int32)
    # predecessor structure (time-invariant)
    preds = [[] for _ in range(S)]
    for s in range(S):
        for b in (0, 1):
            preds[int(next_s[s, b])].append((s, b))
    assert all(len(x) == 2 for x in preds)
    for sp in range(S):
        for k, (s, b) in enumerate(preds[sp]):
            prev_s[sp, k] = s
            for t in range(D):
                p = bin(int(masks[t]) & s).count("1") & 1
                prev_c_t[t, sp, k] = (b << 1) | p
    return prev_s, prev_c_t


def encode_tv(X, K_max, prev_s_np, prev_c_t_np, offsets):
    N, D = X.shape
    S = prev_s_np.shape[0]
    E_max = (D + 8.0 * K_max) / 4.0
    R_init = math.sqrt(max(E_max - 0.08 * D, 0.25 * D))
    ynorm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp(min=1e-12)
    alpha0 = (R_init / ynorm).squeeze(-1)
    ps = torch.tensor(prev_s_np, dtype=torch.long, device=dev)
    pct = torch.tensor(prev_c_t_np, dtype=torch.long, device=dev)  # [D,S,2]
    ar = torch.arange(N, device=dev)

    def viterbi(z):
        u_near = 4.0 * torch.floor((z.unsqueeze(-1) - offsets) * 0.25 + 0.5) + offsets
        d = (z.unsqueeze(-1) - u_near) ** 2
        cost = torch.full((N, S), 1e30, device=dev, dtype=torch.float32)
        cost[:, 0] = 0.0
        choices = []
        for t in range(D):
            ec = d[:, t][:, pct[t]]  # [N,S,2]
            trans = cost[:, ps] + ec
            newcost, ch = trans.min(dim=2)
            choices.append(ch)
            cost = newcost
        cur = cost.argmin(dim=-1)
        U = torch.empty_like(z)
        for t in range(D - 1, -1, -1):
            bidx = choices[t][ar, cur]
            coset = pct[t][cur, bidx]
            U[:, t] = u_near[ar, t, coset]
            cur = ps[cur, bidx]
        v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
        K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        return U, K

    def apply_s(U):
        s = (X * U).sum(dim=-1, keepdim=True) / (U * U).sum(dim=-1, keepdim=True).clamp(min=1e-30)
        return s * U

    U, K = viterbi(X * alpha0.unsqueeze(-1))
    ov = K > K_max
    if bool(ov.any()):
        hi = alpha0.clone()
        lo = alpha0 * 0.5
        best = torch.full_like(X, 0.5)
        # keep per-vector only overalls: rerun bisection on overflow subset via full-batch masks
        idx = ov.nonzero(as_tuple=True)[0]
        best_sub = torch.full((idx.numel(), D), 0.5, device=dev)
        lo_s, hi_s = lo[idx].clone(), hi[idx].clone()
        Xsub = X[idx]
        for _ in range(7):
            mid = 0.5 * (lo_s + hi_s)
            # viterbi on subset: temporarily slice via closure over full tensors is wasteful;
            # simplest correct: run viterbi on Xsub scaled (build sub z through same routine)
            U_m, K_m = viterbi_sub(Xsub, mid, prev_s_np, prev_c_t_np, offsets, ps, pct)
            ok = K_m <= K_max
            best_sub = torch.where(ok.unsqueeze(-1), U_m, best_sub)
            lo_s = torch.where(ok, mid, lo_s)
            hi_s = torch.where(ok, hi_s, mid)
        U = U.clone()
        U[idx] = best_sub
    return apply_s(U)


def viterbi_sub(Xsub, alpha_vec, prev_s_np, prev_c_t_np, offsets, ps, pct):
    N, D = Xsub.shape
    S = prev_s_np.shape[0]
    z = (Xsub * alpha_vec.unsqueeze(-1)).contiguous()
    u_near = 4.0 * torch.floor((z.unsqueeze(-1) - offsets) * 0.25 + 0.5) + offsets
    d = (z.unsqueeze(-1) - u_near) ** 2
    ar = torch.arange(N, device=dev)
    cost = torch.full((N, S), 1e30, device=dev, dtype=torch.float32)
    cost[:, 0] = 0.0
    choices = []
    for t in range(D):
        ec = d[:, t][:, pct[t]]
        trans = cost[:, ps] + ec
        newcost, ch = trans.min(dim=2)
        choices.append(ch)
        cost = newcost
    cur = cost.argmin(dim=-1)
    U = torch.empty_like(z)
    for t in range(D - 1, -1, -1):
        bidx = choices[t][ar, cur]
        coset = pct[t][cur, bidx]
        U[:, t] = u_near[ar, t, coset]
        cur = ps[cur, bidx]
    v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
    K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
    return U, K


def main():
    t0 = time.time()
    out = {}
    K3, ex3 = find_kmax_for_rate(128, 3.0)

    # ---------- Part A: best-found packing vs nu ----------
    X = gauss(999, 2048, 128)
    curves = {}
    plan = {2: (None, ()), 3: (None, ()), 5: (240, ()), 7: (240, ()),
            8: (240, ((UNGERBOECK_POLYS[8][0] >> 1, UNGERBOECK_POLYS[8][1] >> 1),))}
    for nu, (sample, include) in plan.items():
        r = search_nu(nu, X, K3, ex3, sample=sample, include=include)
        curves[str(nu)] = r
        print(f"A nu={nu}: best {r['best_gap']:.4f} dB (a={r['best_a']}, b={r['best_b']}) "
              f"valid={r['n_valid']} eval={r['n_evaluated']}", flush=True)
    # include nu4/nu6 best-found from earlier stages for the curve
    curves["4"] = {"best_gap": 0.3490, "best_a": 9, "best_b": 4, "source": "stage1 exhaustive"}
    curves["6"] = {"best_gap": 0.2689, "best_a": 61, "best_b": 31, "source": "stage2 sample240"}
    out["pack_vs_nu"] = curves
    print("A curve:", {k: round(v["best_gap"], 4) for k, v in curves.items()}, flush=True)

    # ---------- Part B: time-varying parity at nu=6 ----------
    nu = 6
    D = 128
    offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)
    rng = np.random.default_rng(5)
    tv_cands = {
        "const_lsb_replication_a38b25": (38, 25, [1] * D),
        "rotating_tap_a38b25": (38, 25, [1 << (t % 6) for t in range(D)]),
        "cumulative_a38b25": (38, 25, [[1, 3, 7, 15, 31, 63][t % 6] for t in range(D)]),
        "alternating_a38b25": (38, 25, [63 if t % 2 else 1 for t in range(D)]),
        "reverse_rot_a38b25": (38, 25, [1 << (5 - (t % 6)) for t in range(D)]),
        "random_masks_a38b25": (38, 25, [int(x) for x in rng.integers(0, 64, size=D)]),
        "rotating_tap_deployed": (33, 10, [1 << (t % 6) for t in range(D)]),
    }
    tv_res = {}
    for name, (a, bm, masks) in tv_cands.items():
        ps_np, pc_t_np = build_tv_tables(nu, a, bm, masks)
        rec = encode_tv(X, K3, ps_np, pc_t_np, offsets)
        mse = ((X - rec) ** 2).mean().item()
        gap = 10 * math.log10(mse * 4.0 ** ex3)
        tv_res[name] = {"gap_db": gap}
        print(f"B {name}: {gap:.4f} dB", flush=True)
    out["time_varying"] = tv_res
    rep_gap = tv_res["const_lsb_replication_a38b25"]["gap_db"]
    print(f"B replication check vs stage2C a38_b25 (0.2735): {rep_gap:.4f}", flush=True)

    # ---------- Part C: fresh-seed validation of winners ----------
    # best nu8 from Part A
    b8 = curves["8"]
    tab8 = tables_lfsr(8, b8["best_a"], b8["best_b"])
    h0, h1 = UNGERBOECK_POLYS[6]
    tab6_base = tables_lfsr(6, h0 >> 1, h1 >> 1)
    tab6_best = tables_lfsr(6, 38, 25)
    def fresh_eval(nu_, tab, seeds=(3000, 3001)):
        q = make_quantizer(nu_, tab)
        gaps = []
        for sd in seeds:
            Xs = gauss(sd, 4096, 128)
            g_, _ = gap_db(q, Xs, K3, ex3)
            gaps.append(g_)
        return gaps
    out["fresh"] = {
        "nu8_best": {"a": b8["best_a"], "b": b8["best_b"], "gaps": fresh_eval(8, tab8)},
        "nu6_deployed": {"gaps": fresh_eval(6, tab6_base)},
        "nu6_a38b25": {"gaps": fresh_eval(6, tab6_best)},
    }
    print("C fresh:", {k: [round(x, 4) for x in v["gaps"]] for k, v in out["fresh"].items()}, flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "search_trellis_stage4.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

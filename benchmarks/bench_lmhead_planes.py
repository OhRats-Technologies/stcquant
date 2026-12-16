#!/usr/bin/env python3
"""Exact progressive bit-plane lm_head on Qwen4: rows surviving after each plane.

The runner's lm_head is per-row int8: score_i = s_i q_i . x, q in two's complement with
planes b_7 (weight -128) .. b_0. A static set H of C columns (the largest mean |x| channels)
is read at all 8 planes for every row first. The other columns are read most significant
plane first: after p planes the unread part of each such weight is r = q_u & (2^(8-p) - 1),
an integer in [0, R], R = 2^(8-p) - 1, independent of the sign. So, exactly,
  s_i (k_i . x + R * N_L(x)) <= score_i <= s_i (k_i . x + R * P_L(x)),
with k_i the known part, and P_L, N_L the sums of the positive and negative x_j outside H.
A row is dropped once its upper end falls below the k-th largest lower end over live rows.
Only live rows read the next plane. The final top-k is checked against the full int8 scores.
Bytes: V (C + 4) up front, then K_L / 8 per plane per live row.

H is chosen on even positions and evaluated on odd positions (same prompts, so a mild leak).

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_lmhead_planes.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402
from bench_lmhead_cascade import capture  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOPK = (1, 20)
COLS = (0, 8, 16, 32, 64, 128, 256)


@torch.no_grad()
def main():
    dev = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    m = rq.load_model(md, dev, vision=False).eval()
    X = capture(m, dev)                                       # (T, K)
    W = m.lm_head.weight.data
    V, K = W.shape
    ch = 8192
    Q = torch.empty((V, K), dtype=torch.int8, device=dev)
    S8 = torch.empty((V,), dtype=torch.float32, device=dev)
    for r0 in range(0, V, ch):
        w = W[r0:r0 + ch].float()
        s = w.abs().amax(1).clamp_min(1e-12) / 127.0
        Q[r0:r0 + ch] = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
        S8[r0:r0 + ch] = s
    del m, W
    torch.cuda.empty_cache()
    sel_x, X = X[0::2], X[1::2]
    T = X.shape[0]
    mean_abs = sel_x.abs().mean(0)
    order = mean_abs.argsort(descending=True)
    l1 = X.abs().sum(1)
    out = {'positions_eval': T, 'positions_select': int(sel_x.shape[0]), 'vocab': V, 'hidden': K,
           'int8_full_mb': round(V * (K + 4) / 1e6, 1),
           'l1_share_top_cols': {c: round(float((X.abs()[:, order[:c]].sum(1) / l1).mean()), 4)
                                 for c in COLS if c},
           'by_cols': {}}
    s = S8.cpu()
    full = torch.cat([(Q[r0:r0 + ch].float() @ X.T) for r0 in range(0, V, ch)]).cpu()  # (V, T)
    for C in COLS:
        H = order[:C]
        lowmask = torch.ones(K, device=dev)
        lowmask[H] = 0
        XL = X * lowmask                                      # x outside H
        P = XL.clamp_min(0).sum(1).cpu()
        N = XL.clamp_max(0).sum(1).cpu()
        known = torch.empty((8, V, T), dtype=torch.float32)
        for r0 in range(0, V, ch):
            qu = Q[r0:r0 + ch].to(torch.int16) & 0xFF
            for p in range(1, 9):
                r = (qu & ((1 << (8 - p)) - 1)).float()
                known[p - 1, r0:r0 + ch] = full[r0:r0 + ch] - (r @ XL.T).cpu()
        plane_bytes = (K - C) / 8
        res = {}
        for k in TOPK:
            exact_ok, mbs, alive_hist = True, [], []
            for t in range(T):
                exact = full[:, t] * s
                alive = torch.ones(V, dtype=torch.bool)
                nbytes, hist = V * (C + 4), []
                for p in range(1, 9):
                    nbytes += int(alive.sum()) * plane_bytes
                    R = (1 << (8 - p)) - 1
                    lo = s * (known[p - 1, :, t] + R * float(N[t]))
                    hi = s * (known[p - 1, :, t] + R * float(P[t]))
                    thr = lo[alive].topk(k).values[-1]
                    alive &= hi >= thr
                    hist.append(int(alive.sum()))
                got = torch.nonzero(alive).squeeze(1)
                got = set(got[exact[got].topk(k).indices].tolist())
                exact_ok &= got == set(exact.topk(k).indices.tolist())
                mbs.append(nbytes / 1e6)
                alive_hist.append(hist)
            a = torch.tensor(alive_hist, dtype=torch.float64)
            mb = torch.tensor(mbs, dtype=torch.float64)
            res[k] = {'exact_matches_int8': bool(exact_ok),
                      'alive_after_plane_median': [round(float(v)) for v in a.median(0).values],
                      'alive_after_plane_max': [int(v) for v in a.max(0).values],
                      'mb_per_token_median': round(float(mb.median()), 1),
                      'mb_per_token_p90': round(float(mb.quantile(0.9)), 1),
                      'mb_per_token_max': round(float(mb.max()), 1)}
        out['by_cols'][C] = res
        print(C, json.dumps(res), flush=True)
    out['top_channels'] = order[:16].tolist()
    out['top_channel_mean_abs'] = [round(float(v), 3) for v in mean_abs[order[:16]]]
    out['median_channel_mean_abs'] = round(float(mean_abs.median()), 4)
    path = os.path.join(ROOT, 'benchmarks', 'results', 'lmhead_planes_qwen4.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'by_cols'}, indent=1))


if __name__ == '__main__':
    main()

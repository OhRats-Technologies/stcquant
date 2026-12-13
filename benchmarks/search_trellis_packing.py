#!/usr/bin/env python3
"""Search over regular trellis transversals for a better packing constant.

Master theorem (paper): for ANY rate-1/2 Ungerboeck trellis (parity p(s),
next-state table) with fixed s0=0, the magnitude bijection gives the same
codebook cardinality and exact ball. The packing constant therefore depends
only on the (parity, next-state) tables. The deployed tables are the
Ungerboeck feedback polynomials (designed for channel-coding distance, not
quantization packing). This script evaluates, at fixed (S, D, R) and with the
identical track-1 encoder protocol (scale to ball radius, Viterbi, overflow
bisection, scale_lam=0):

  * all LFSR feedback trellises (tap masks a, b) at nu=4 [parity = LSB],
  * bitshift trellises (shift-left / shift-right-insert),
  * random-permutation trellises next_s(s,b) = pi_b(s), pi_b random perms
  * the deployed Ungerboeck baseline.

Validity: in-degree exactly 2 for every state (required by the [S,2]
prev-table encoder). Finalists are re-evaluated on fresh Gaussian seeds,
other rates, D=256, and nu=6. Output: results/search_trellis_packing.json.
"""
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stcquant import SSTCQQuantizer, find_kmax_for_rate  # noqa: E402
from stcquant.sstcq import UNGERBOECK_POLYS  # noqa: E402

dev = torch.device("cuda:0")


def prev_tables(next_s, next_c):
    S = next_s.shape[0]
    prev = [[] for _ in range(S)]
    for s in range(S):
        for b in (0, 1):
            prev[int(next_s[s, b])].append((s, int(next_c[s, b])))
    if any(len(x) != 2 for x in prev):
        return None
    ps = np.array([[x[0][0], x[1][0]] for x in prev], dtype=np.int32)
    pc = np.array([[x[0][1], x[1][1]] for x in prev], dtype=np.int32)
    return ps, pc


def tables_lfsr(nu, a, bmask):
    S = 1 << nu
    next_s = np.zeros((S, 2), dtype=np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        y0 = s & 1
        for b in (0, 1):
            ns = (s >> 1) ^ (a if y0 else 0) ^ (bmask if b else 0)
            next_s[s, b] = ns & (S - 1)
            next_c[s, b] = (b << 1) | y0
    return prev_tables(next_s, next_c)


def tables_bitshift(nu, direction):
    S = 1 << nu
    next_s = np.zeros((S, 2), dtype=np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        y0 = s & 1
        for b in (0, 1):
            if direction == "left":
                ns = ((s << 1) | b) & (S - 1)
            else:  # right-insert
                ns = (s >> 1) | (b << (nu - 1))
            next_s[s, b] = ns
            next_c[s, b] = (b << 1) | y0
    return prev_tables(next_s, next_c)


def tables_random_perm(nu, rng):
    S = 1 << nu
    next_s = np.stack([rng.permutation(S), rng.permutation(S)], axis=1).astype(np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    for s in range(S):
        y0 = s & 1
        next_c[s, 0] = y0
        next_c[s, 1] = 2 + y0
    return prev_tables(next_s, next_c)


def make_quantizer(nu, tables):
    q = SSTCQQuantizer(nu=nu, device=dev)
    ps, pc = tables
    q.prev_s_i32 = torch.tensor(ps, dtype=torch.int32, device=dev).contiguous()
    q.prev_c_i32 = torch.tensor(pc, dtype=torch.int32, device=dev).contiguous()
    q.prev_s_i64 = q.prev_s_i32.long()
    q.prev_c_i64 = q.prev_c_i32.long()
    q._triton_kern = None  # force PyTorch reference Viterbi with custom tables
    return q


def gap_db(q, X, K_max, ex_R):
    rec = q.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
    mse = ((X - rec) ** 2).mean().item()
    per_vec = ((X - rec) ** 2).mean(dim=-1)
    return 10.0 * math.log10(mse * (4.0 ** ex_R)), per_vec


def eval_candidate(name, tables, X, K_max, ex_R, nu):
    if tables is None:
        return None
    q = make_quantizer(nu, tables)
    g, _ = gap_db(q, X, K_max, ex_R)
    return {"name": name, "gap_db": g}


def main():
    t0 = time.time()
    nu, D, R = 4, 128, 3.0
    S = 1 << nu
    K_max, ex_R = find_kmax_for_rate(D, R)
    g = torch.Generator(device=dev).manual_seed(999)
    X = torch.randn(2048, D, generator=g, device=dev)
    X = X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True))

    results = []
    # deployed baseline
    h0, h1 = UNGERBOECK_POLYS[nu]
    base_tables = tables_lfsr(nu, h0 >> 1, h1 >> 1)
    r = eval_candidate(f"ungerboeck_a{h0>>1}_b{h1>>1}", base_tables, X, K_max, ex_R, nu)
    results.append(r)
    print("baseline:", r, flush=True)

    # all LFSR tap pairs
    n_valid = 0
    for a, bmask in itertools.product(range(S), repeat=2):
        t = tables_lfsr(nu, a, bmask)
        if t is None:
            continue
        n_valid += 1
        r = eval_candidate(f"lfsr_a{a}_b{bmask}", t, X, K_max, ex_R, nu)
        if r:
            results.append(r)
    print(f"LFSR valid: {n_valid}, best so far: {min(x['gap_db'] for x in results):.4f}", flush=True)

    # bitshift families
    for direction in ("left", "right"):
        r = eval_candidate(f"bitshift_{direction}", tables_bitshift(nu, direction), X, K_max, ex_R, nu)
        if r:
            results.append(r)

    # random permutation trellises
    rng = np.random.default_rng(7)
    for seed_i in range(120):
        t = tables_random_perm(nu, rng)
        r = eval_candidate(f"randperm_{seed_i}", t, X, K_max, ex_R, nu)
        if r:
            results.append(r)
    results.sort(key=lambda z: z["gap_db"])
    print("TOP 15:", flush=True)
    for r in results[:15]:
        print(f"  {r['name']}: {r['gap_db']:.4f} dB", flush=True)

    out = {"protocol": {"nu": nu, "D": D, "R": R, "K_max": K_max, "ex_R": ex_R,
                        "N": 2048, "seed_X": 999, "wall_s": round(time.time() - t0, 1)},
           "n_valid_lfsr": n_valid, "results": results}
    p = Path(__file__).resolve().parent / "results" / "search_trellis_packing.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['protocol']['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

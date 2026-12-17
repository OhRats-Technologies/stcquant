"""F2BP offline search: global beam (M-algorithm) vs per-survivor reduced-state
Viterbi (RSSE) vs exact short-window Viterbi, at matched transitions per weight.

Code F2BP(R, L, P): window w in F2^L (newest R bits at the LSB end), plane bits
y_m = parity(w & mask_m), reconstruction  sum_m c_m (1 - 2 y_m).  Every search
below scores candidate windows with the same code, so the comparison isolates
the encoder.

Search families (transitions = candidate windows scored per weight):
  beam(M)     keep the global top-M paths; 2^R * M transitions + a top-M select.
  rsse(k)     one survivor per value of the newest k window bits; each survivor
              carries its full L-bit window. 2^R * 2^k transitions, compare-select
              only (no sort). k = L - R is exact Viterbi.
  exact(L')   rsse with k = L' - R on a short code (the STC2-like regime).
  viterbi_uncoded exact Viterbi for make_masks_uncoded one-coded/one-uncoded
              bit codes: 2^nu states, 2 coded branches, per-transition coset min.

Source: i.i.d. N(0,1) rows (RHT output model) or rows of a real weight matrix
after a seeded RHT. Levels c are refit by least squares on the chosen planes,
then the search is rerun (alternating minimization, 3 rounds).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np


def make_masks(L: int, R: int, P: int, taps: int, seed: int, lo: int | None = None) -> np.ndarray:
    """Sparse plane masks with set partitioning: new bit j (j < R) enters only the
    j-th most significant plane, so a parent's 2^R children span the coarse
    levels; every plane also reads 1..taps random older taps in [R, L), which gives the
    long memory. `lo` (default R) is the lowest tap position for planes that
    take no new bit; a larger `lo` fixes those planes for more lookahead depths
    (FutureBound). Rejection-sampled until H has rank P."""
    if L < P:
        raise ValueError(f"rank {P} needs a window of at least {P} bits, got L={L}")
    rng = np.random.default_rng(seed)
    while True:
        masks = []
        for m in range(P):
            lo_m = R if (m < R or lo is None) else lo
            k = int(rng.integers(1, min(taps, L - lo_m) + 1))
            pos = rng.choice(np.arange(lo_m, L), size=k, replace=False)
            mk = int(sum(1 << int(p) for p in pos))
            if m < R:
                mk |= 1 << m
            masks.append(mk)
        masks = np.array(masks, dtype=np.uint32)
        if _rank(masks, L) == P:
            return masks


def _rank(vecs: np.ndarray, nbits: int) -> int:
    rows = [int(v) for v in vecs]
    r = 0
    for bit in range(nbits):
        piv = next((i for i in range(r, len(rows)) if (rows[i] >> bit) & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and (rows[i] >> bit) & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def plane_index(w: np.ndarray, masks: np.ndarray) -> np.ndarray:
    y = np.zeros(w.shape, dtype=np.uint8)
    for m, mk in enumerate(masks):
        y |= ((np.bitwise_count(w & mk) & 1).astype(np.uint8) << m)
    return y


def level_table(c: np.ndarray) -> np.ndarray:
    P = len(c)
    ys = np.arange(1 << P)
    chi = 1.0 - 2.0 * ((ys[:, None] >> np.arange(P)[None, :]) & 1)
    return chi @ c  # (2^P,)


class FutureBound:
    """Admissible lower bound on the cost of every continuation of a window.

    After j more steps the window is (w << jR) | u with u the new bits. Plane m
    reads no new bit iff mask_m has no tap below jR; then its bit is
    parity((mask_m >> jR) & w), fixed by w. For each future step the bound is
    the minimum step cost over patterns that agree with those fixed planes
    (FutureBound.future_lower_bound_linear, scratch Lean proof). The fixed plane
    set S_j depends only on the masks, so each term costs |S_j| parities and
    one lookup in a table of size 2^|S_j| built once per row and step."""

    def __init__(self, x: np.ndarray, masks: np.ndarray, lv: np.ndarray, L: int, R: int,
                 depth: int | None = None):
        B, T = x.shape
        P = len(masks)
        dall = (x[:, :, None] - lv[None, None, :]) ** 2  # (B, T, 2^P)
        ys = np.arange(1 << P)
        self.terms = []
        self.fixed = {}
        jmax = (L - 1) // R if depth is None else depth
        for j in range(1, jmax + 1):
            S = [m for m in range(P) if int(masks[m]) & ((1 << (j * R)) - 1) == 0
                 and (int(masks[m]) >> (j * R)) != 0]
            if not S:
                continue
            key = np.zeros(len(ys), dtype=np.int64)
            for i, m in enumerate(S):
                key |= ((ys >> m) & 1) << i
            order = np.argsort(key, kind="stable")
            tab = dall[:, :, order].reshape(B, T, 1 << len(S), -1).min(-1)
            # pad so that steps past the end contribute zero
            tab = np.concatenate([tab, np.zeros((B, j, 1 << len(S)))], axis=1)
            shifted = np.array([int(masks[m]) >> (j * R) for m in S], dtype=np.uint32)
            self.terms.append((j, shifted, tab))
            self.fixed[j] = S
        self.rows = np.arange(B)[:, None]

    def __call__(self, t: int, cand: np.ndarray) -> np.ndarray:
        h = np.zeros(cand.shape)
        for j, shifted, tab in self.terms:
            k = np.zeros(cand.shape, dtype=np.int64)
            for i, mk in enumerate(shifted):
                k |= (np.bitwise_count(cand & mk) & 1).astype(np.int64) << i
            h += tab[self.rows, t + j, k]
        return h

    def parities_per_candidate(self) -> int:
        return sum(len(s) for _, s, _ in self.terms)


def search_trajectory(x: np.ndarray, masks: np.ndarray, c: np.ndarray, L: int, R: int,
                      width: int, prune: bool = False):
    """beamh without parity evaluation. Each survivor carries its trajectory
    tau[j] = H(A^j w) (A = R-bit window shift), j = 0..J-1, J = ceil(L / R).
    A child w' = A w + b has tau'[j] = tau[j + 1] ^ H(A^j b)
    (Trajectory.traj_step, scratch Lean proof), so a candidate costs one
    depth shift and one XOR with a 2^R-entry branch table. tau'[0] is the output
    pattern; the FutureBound key at depth j is read from tau'[j].

    prune=True simulates the exact skip rule and returns (paths, stats). The
    child's depth-j term is at least the parent's depth-(j+1) term (same time,
    nested fibers; SafeSkip.fiber_mono), so inherited terms lower-bound h with
    no lookup. The M candidates with the smallest inherited bound are scored in
    full; U is their largest rank. Any other candidate is dropped as soon as
    g + evaluated terms + inherited remaining terms exceeds U
    (SafeSkip.skip_sound). Only lookups the rule executes are counted."""
    B, T = x.shape
    P = len(masks)
    lv = level_table(c)
    fb = FutureBound(x, masks, lv, L, R)
    J = -(-L // R)
    nb = 1 << R
    maskL = (1 << L) - 1
    bt = np.array([[plane_index(np.array([(b << (j * R)) & maskL], dtype=np.uint32), masks)[0]
                    for j in range(J)] for b in range(nb)], dtype=np.uint8)  # (nb, J)
    ys = np.arange(1 << P)
    keymap = {}
    for j, S in fb.fixed.items():
        km = np.zeros(1 << P, dtype=np.int64)
        for i, m in enumerate(S):
            km |= ((ys >> m) & 1) << i
        keymap[j] = km
    tabs = {j: tab for j, _, tab in fb.terms}
    rows = np.arange(B)[:, None]
    tau = np.zeros((B, 1, J), dtype=np.uint8)
    pterm = np.zeros((B, 1, J + 1))
    depths = sorted(keymap)
    # depths whose key no branch bit can change: one lookup per parent
    shared = {j for j in depths
              if not any(int(bt[b, j]) & sum(1 << m for m in fb.fixed[j]) for b in range(nb))}
    stats = dict(lookups=0, full_lookups=0, candidates=0, scored_full=0, dropped=0,
                 lookups_shared=0, shared_depths=sorted(shared))
    cost = np.zeros((B, 1))
    back = np.zeros((T, B, width), dtype=np.uint32)
    ybuf = np.zeros((T, B, width), dtype=np.uint8)
    for t in range(T):
        d = (x[:, t:t + 1] - lv[None, :]) ** 2
        up = np.concatenate([tau[:, :, 1:], np.zeros_like(tau[:, :, :1])], axis=2)
        child = (up[:, :, None, :] ^ bt[None, None, :, :]).reshape(B, -1, J)
        y = child[:, :, 0]
        cc = np.repeat(cost, nb, axis=1) + np.take_along_axis(d, y.astype(np.int64), 1)
        K = cc.shape[1]
        term = np.zeros((B, K, J + 1))
        for j in depths:
            term[:, :, j] = tabs[j][rows, t + j, keymap[j][child[:, :, j]]]
        h = term.sum(2)
        Mk = min(width, K)
        rank = cc + h
        if prune and Mk < K:
            inh = np.zeros((B, K, J + 1))
            inh[:, :, :J] = np.repeat(pterm[:, :, 1:], nb, axis=1)
            assert np.all(term[:, :, 1:] >= inh[:, :, 1:] - 1e-12), "fiber monotonicity"
            lb = cc + inh[:, :, 1:].sum(2)  # depth 0 is exact in cc
            seed = np.argpartition(lb, Mk - 1, axis=1)[:, :Mk]
            U = np.take_along_axis(rank, seed, 1).max(1, keepdims=True)
            is_seed = np.zeros((B, K), dtype=bool)
            np.put_along_axis(is_seed, seed, True, 1)
            alive = np.ones((B, K), dtype=bool)
            used = np.zeros((B, K), dtype=np.int64)
            bound = lb.copy()
            alive &= is_seed | (bound <= U)
            need = is_seed.copy()  # seeds are scored at every depth
            shared_used = 0
            for j in depths:
                active = alive & ~is_seed
                used += active
                if j in shared:
                    shared_used += int((active | need).reshape(B, -1, nb).any(2).sum())
                else:
                    shared_used += int((active | need).sum())
                bound = np.where(active, bound - inh[:, :, j] + term[:, :, j], bound)
                alive &= is_seed | (bound <= U)
            used += is_seed * len(depths)
            stats["lookups"] += int(used.sum())
            stats["lookups_shared"] += shared_used
            stats["full_lookups"] += B * K * len(depths)
            stats["candidates"] += B * K
            stats["scored_full"] += int((alive & ~is_seed).sum() + is_seed.sum())
            stats["dropped"] += int((~alive).sum())
            masked = np.where(alive, rank, np.inf)
            sel = np.argsort(masked, axis=1, kind="stable")[:, :Mk]
        else:
            # stable sort: ties (equal plane weights give equal ranks) break by
            # candidate index, so pruned and unpruned runs are comparable
            sel = np.argsort(rank, axis=1, kind="stable")[:, :Mk]
        pterm = np.take_along_axis(term, sel[:, :, None], 1)
        tau = np.take_along_axis(child, sel[:, :, None], 1)
        cost = np.take_along_axis(cc, sel, 1)
        back[t, :, :Mk] = sel // nb
        ybuf[t, :, :Mk] = np.take_along_axis(y, sel, 1)
    j = np.argmin(cost, axis=1)
    out = np.empty((B, T), dtype=np.uint8)
    for t in range(T - 1, -1, -1):
        out[:, t] = ybuf[t, np.arange(B), j]
        j = back[t, np.arange(B), j]
    return (out, stats) if prune else out


def search(x: np.ndarray, masks: np.ndarray, c: np.ndarray, L: int, R: int,
           mode: str, width: int) -> np.ndarray:
    """Return chosen plane indices y (B, T). mode in {beam, beamh, rsse}.
    beamh ranks candidates by cost + FutureBound; survivors keep the true cost."""
    B, T = x.shape
    lv = level_table(c)
    fb = FutureBound(x, masks, lv, L, R) if mode == "beamh" else None
    if mode == "beamh":
        mode = "beam"
    maskL = np.uint32((1 << L) - 1)
    nb = 1 << R
    br = np.arange(nb, dtype=np.uint32)
    rows = np.arange(B)[:, None]
    if mode == "beam":
        S = 1
        win = np.zeros((B, 1), dtype=np.uint32)
    else:
        k = width
        S = 1 << k
        maskk = (1 << k) - 1
        sig = np.arange(S)
        # predecessors of new state s': (s' >> R) | (a << (k - R))
        pred = (sig[:, None] >> R) | (np.arange(nb)[None, :] << (k - R))  # (S, nb)
        bnew = (sig & (nb - 1)).astype(np.uint32)  # branch bits of s'
        win = np.zeros((B, S), dtype=np.uint32)
    cost = np.zeros((B, S), dtype=np.float64)
    if mode == "rsse":
        cost[:, 1:] = np.inf  # start in the all-zero state
    back = np.empty((T, B, max(width if mode == "beam" else S, 1)), dtype=np.uint32)
    ybuf = np.empty((T, B, back.shape[2]), dtype=np.uint8)
    for t in range(T):
        d = (x[:, t:t + 1] - lv[None, :]) ** 2  # (B, 2^P)
        if mode == "beam":
            cand = ((win[:, :, None] << np.uint32(R)) | br[None, None, :]) & maskL
            cand = cand.reshape(B, -1)
            y = plane_index(cand, masks)
            cc = np.repeat(cost, nb, axis=1) + np.take_along_axis(d, y.astype(np.int64), 1)
            Mk = min(width, cc.shape[1])
            rank = cc if fb is None else cc + fb(t, cand)
            if Mk < cc.shape[1]:
                sel = np.argpartition(rank, Mk - 1, axis=1)[:, :Mk]
            else:
                sel = np.broadcast_to(np.arange(Mk), (B, Mk)).copy()
            win = np.take_along_axis(cand, sel, 1)
            cost = np.take_along_axis(cc, sel, 1)
            y = np.take_along_axis(y, sel, 1)
            back[t, :, :Mk] = sel // nb
            ybuf[t, :, :Mk] = y
            if Mk < width:
                back[t, :, Mk:] = 0
                ybuf[t, :, Mk:] = 0
        else:
            pw = win[:, pred]  # (B, S, nb)
            cand = ((pw << np.uint32(R)) | bnew[None, :, None]) & maskL
            y = plane_index(cand, masks)
            cc = cost[:, pred] + np.take_along_axis(d, y.reshape(B, -1).astype(np.int64), 1).reshape(B, S, nb)
            a = np.argmin(cc, axis=2)  # (B, S)
            cost = np.take_along_axis(cc, a[:, :, None], 2)[:, :, 0]
            win = np.take_along_axis(cand, a[:, :, None], 2)[:, :, 0]
            back[t] = pred[np.arange(S)[None, :], a]
            ybuf[t] = np.take_along_axis(y, a[:, :, None], 2)[:, :, 0]
    # traceback
    j = np.argmin(cost, axis=1)  # at t = T - 1 the bound is zero, so cost is exact
    out = np.empty((B, T), dtype=np.uint8)
    for t in range(T - 1, -1, -1):
        out[:, t] = ybuf[t, np.arange(B), j]
        j = back[t, np.arange(B), j]
    return out


def refit_levels(x: np.ndarray, y: np.ndarray, P: int) -> np.ndarray:
    chi = 1.0 - 2.0 * ((y.reshape(-1)[:, None] >> np.arange(P)[None, :]) & 1)
    c, *_ = np.linalg.lstsq(chi, x.reshape(-1), rcond=None)
    return c


def run(x, masks, L, R, P, mode, width, rounds):
    # Initial levels: geometric planes, top plane 1.0 (near the 2-bit Gaussian step).
    c = 2.0 ** -np.arange(P)
    t0 = time.perf_counter()
    for _ in range(rounds):
        y = search(x, masks, c, L, R, mode, width)
        c = refit_levels(x, y, P)
    y = search(x, masks, c, L, R, mode, width)
    dt = time.perf_counter() - t0
    xh = level_table(c)[y]
    mse = float(np.mean((x - xh) ** 2) / np.mean(x ** 2))
    return mse, c, dt


def make_masks_uncoded(L: int, P: int, taps: int, seed: int) -> np.ndarray:
    """R = 2 with one coded and one uncoded bit per step. The coded bit enters
    at position 0, the uncoded bit at position 1. Plane 0 reads the uncoded bit
    and older coded taps, plane 1 reads the coded bit and older coded taps,
    planes 2.. read older coded taps only. Odd positions above 1 are never
    tapped, so the uncoded bit affects only the current output and its best
    value is a per-step minimum over two levels (parallel transitions)."""
    if L < P:
        raise ValueError(f"rank {P} needs a window of at least {P} bits, got L={L}")
    rng = np.random.default_rng(seed)
    old = np.arange(2, L, 2)
    while True:
        masks = []
        for m in range(P):
            k = int(rng.integers(1, min(taps, len(old)) + 1))
            mk = int(sum(1 << int(p) for p in rng.choice(old, size=k, replace=False)))
            if m == 0:
                mk |= 2
            elif m == 1:
                mk |= 1
            masks.append(mk)
        masks = np.array(masks, dtype=np.uint32)
        if _rank(masks, L) == P:
            return masks


def viterbi_uncoded(x: np.ndarray, masks: np.ndarray, c: np.ndarray, L: int) -> np.ndarray:
    """Exact Viterbi for make_masks_uncoded codes. State = the nu = L/2 - 1
    older coded bits (positions 2, 4, .., L - 2): 2^nu states, 2 coded branches
    each, the uncoded bit resolved by a per-step minimum over its two levels (it
    is read only by plane 0 at position 1). Starts in state 0, free end, no
    tail biting. Cost per weight: 2^(nu+1) add-compare-selects plus the coset
    minima. Returns plane indices (B, T)."""
    B, T = x.shape
    nu = L // 2 - 1
    S = 1 << nu
    lv = level_table(c)

    def spread(ci):  # coded index bit i -> window position 2i
        return sum(((ci >> i) & 1) << (2 * i) for i in range(nu + 1))
    w0 = np.array([spread(v) for v in range(2 * S)], dtype=np.uint32)
    y0 = plane_index(w0, masks).astype(np.int64)
    y1 = plane_index(w0 | np.uint32(2), masks).astype(np.int64)
    sig = np.arange(S)
    pred = (sig[:, None] >> 1) | (np.arange(2)[None, :] << (nu - 1))   # (S, 2)
    trans = (pred << 1) | (sig[:, None] & 1)
    cost = np.full((B, S), np.inf)
    cost[:, 0] = 0.0
    back = np.empty((T, B, S), dtype=np.uint8)
    ybuf = np.empty((T, B, S), dtype=np.uint8)
    for t in range(T):
        d = (x[:, t:t + 1] - lv[None, :]) ** 2
        d0, d1 = d[:, y0[trans]], d[:, y1[trans]]
        cc = cost[:, pred] + np.minimum(d0, d1)
        a = np.argmin(cc, axis=2)
        cost = np.take_along_axis(cc, a[:, :, None], 2)[:, :, 0]
        back[t] = a
        tsel = trans[sig[None, :], a]
        pick = np.take_along_axis(d1 < d0, a[:, :, None], 2)[:, :, 0]
        ybuf[t] = np.where(pick, y1[tsel], y0[tsel])
    j = np.argmin(cost, axis=1)
    out = np.empty((B, T), dtype=np.uint8)
    rows = np.arange(B)
    for t in range(T - 1, -1, -1):
        out[:, t] = ybuf[t, rows, j]
        j = pred[j, back[t, rows, j]]
    return out


def uncoded_selftest() -> None:
    """Exact uncoded Viterbi equals brute force over all 4^T bit sequences."""
    import itertools
    L, T = 10, 6
    m = make_masks_uncoded(L, 6, 4, 1)
    c = np.array([0.65, 0.38, 0.38, 0.38, 0.38, 0.22])
    lv = level_table(c)
    x = np.random.default_rng(3).standard_normal((4, T))
    got = ((x - lv[viterbi_uncoded(x, m, c, L)]) ** 2).sum(1)
    S = np.zeros((4, 4 ** T))
    for i, bits in enumerate(itertools.product(range(4), repeat=T)):
        w = 0
        for t, bb in enumerate(bits):
            w = ((w << 2) | bb) & ((1 << L) - 1)
            S[:, i] += (x[:, t] - lv[plane_index(np.array([w], dtype=np.uint32), m)[0]]) ** 2
    assert np.allclose(got, S.min(1)), (got, S.min(1))
    print("uncoded selftest: exact Viterbi == brute force over 4^6 sequences", flush=True)


def selftest() -> None:
    """Exact Viterbi (rsse, k = L - R) must equal a beam wider than the state
    space, which keeps every path to every state and is therefore exhaustive."""
    L, R, P = 8, 2, 6
    masks = make_masks(L, R, P, 4, 0)
    c = 2.0 ** -np.arange(P)
    lv = level_table(c)
    x = np.random.default_rng(0).standard_normal((8, 40))
    e = ((x - lv[search(x, masks, c, L, R, "rsse", L - R)]) ** 2).sum(1)
    b = ((x - lv[search(x, masks, c, L, R, "beam", 4 ** (L - R + 1))]) ** 2).sum(1)
    assert np.allclose(e, b), (e, b)
    print("selftest: exact Viterbi == exhaustive beam on 8 rows x 40 steps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--uncoded-selftest", action="store_true")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--L", type=int, default=24)
    ap.add_argument("--taps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--configs", default="beam:24:8,rsse:24:3,exact:6")
    ap.add_argument("--source", default="gauss")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.uncoded_selftest:
        uncoded_selftest()
        return
    rng = np.random.default_rng(1234)
    if a.source == "gauss":
        x = rng.standard_normal((a.rows, a.T))
    else:
        x = np.load(a.source)[: a.rows, : a.T].astype(np.float64)
        x /= np.sqrt(np.mean(x ** 2))
    DR = 2.0 ** (-2 * a.R)
    res = []
    for spec in a.configs.split(","):
        parts = spec.split(":")
        mode = parts[0]
        if mode == "exact":
            L = int(parts[1]); k = L - a.R; m = "rsse"; width = k
        else:
            L = int(parts[1]); width = int(parts[2]); m = mode
        masks = make_masks(L, a.R, a.P, a.taps, a.seed)
        trans = (1 << a.R) * (width if m in ("beam", "beamh") else (1 << width))
        mse, c, dt = run(x, masks, L, a.R, a.P, m, width, a.rounds)
        r = dict(spec=spec, mode=mode, L=L, width=width, trans_per_weight=trans,
                 nmse=mse, gap_db=10 * math.log10(mse / DR), seconds=dt,
                 levels=c.tolist(), masks=[int(v) for v in masks])
        res.append(r)
        print(f"{spec:14s} trans/wt={trans:6d}  NMSE={mse:.5f}  gap={r['gap_db']:+.3f} dB  {dt:.1f}s", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(args=vars(a), results=res), f, indent=1)


if __name__ == "__main__":
    main()

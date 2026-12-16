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


def make_masks(L: int, R: int, P: int, taps: int, seed: int) -> np.ndarray:
    """Random sparse plane masks. Constraint: H restricted to the newest R bits
    has rank R (each parent's 2^R children are distinct) and H has rank P."""
    rng = np.random.default_rng(seed)
    while True:
        masks = []
        for m in range(P):
            pos = rng.choice(L, size=min(taps, L), replace=False)
            masks.append(int(sum(1 << int(p) for p in pos)))
        masks = np.array(masks, dtype=np.uint32)
        if _rank(masks, L) == P and _rank(_restrict(masks, R), R) == R:
            return masks


def _restrict(masks: np.ndarray, R: int) -> np.ndarray:
    # columns = newest R bits; build R vectors of length P (transpose view)
    cols = []
    for j in range(R):
        cols.append(int(sum(((int(mk) >> j) & 1) << m for m, mk in enumerate(masks))))
    return np.array(cols, dtype=np.uint32)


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


def search(x: np.ndarray, masks: np.ndarray, c: np.ndarray, L: int, R: int,
           mode: str, width: int) -> np.ndarray:
    """Return chosen plane indices y (B, T). mode in {beam, rsse}."""
    B, T = x.shape
    lv = level_table(c)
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
            if Mk < cc.shape[1]:
                sel = np.argpartition(cc, Mk - 1, axis=1)[:, :Mk]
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
    j = np.argmin(cost, axis=1)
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
    # Initial levels: uniform 2^P-level grid scaled for a unit Gaussian at rate R.
    c = 2.0 ** -np.arange(1, P + 1) * 2.0 * 2.2
    t0 = time.perf_counter()
    for _ in range(rounds):
        y = search(x, masks, c, L, R, mode, width)
        c = refit_levels(x, y, P)
    y = search(x, masks, c, L, R, mode, width)
    dt = time.perf_counter() - t0
    xh = level_table(c)[y]
    mse = float(np.mean((x - xh) ** 2) / np.mean(x ** 2))
    return mse, c, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--R", type=int, default=2)
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--L", type=int, default=24)
    ap.add_argument("--taps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--configs", default="beam:24:8,rsse:24:3,exact:6")
    ap.add_argument("--source", default="gauss")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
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
        trans = (1 << a.R) * (width if m == "beam" else (1 << width))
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

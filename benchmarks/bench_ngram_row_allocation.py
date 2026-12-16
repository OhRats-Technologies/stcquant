"""Held-out test of frequency water-filling for a hashed n-gram table (Qwen4 PLE).

Fit a per-row bit allocation on one half of a corpus, then score expected row distortion
sum_r p_r * D(K_r) on the other half. Compare it with one rate for every row at the same
table bytes. D(K) is measured EXL3 mul1 codebook MSE per weight on unit-variance rows; K = 0
stores nothing and reconstructs zero (D = 1). Each row with K >= 1 also stores a 16-bit scale.
Unseen rows take the Good-Turing mass n1 / N. Hash multipliers are random odd 64-bit integers in place of the checkpoint's: the row-load
distribution of a multiplicative-XOR hash does not depend on the particular odd multipliers.
"""
import argparse, json, math
import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--parquet", required=True); p.add_argument("--tokenizer", required=True)
p.add_argument("--tokens", type=int, required=True); p.add_argument("--row_dim", type=int, required=True)
p.add_argument("--head_rows", type=int, required=True); p.add_argument("--heads_per_ngram", type=int, required=True)
p.add_argument("--ngram_size", type=int, required=True); p.add_argument("--seed", type=int, required=True)
p.add_argument("--rates", type=float, nargs="+", required=True); p.add_argument("--out", required=True)
a = p.parse_args()

D = {0: 1.0, 1: 0.26657, 2: 0.06833, 3: 0.01776}
for k in range(4, 9): D[k] = D[3] * 4.0 ** (3 - k)
KS = np.arange(9); DK = np.array([D[k] for k in KS])
BITS = KS * a.row_dim + np.where(KS > 0, 16, 0)

tok = Tokenizer.from_file(a.tokenizer); eos = 0
ids, n = [], 0
for b in pq.ParquetFile(a.parquet).iter_batches(batch_size=2000, columns=["text"]):
    for e in tok.encode_batch(b.column("text").to_pylist()):
        ids.append(np.array(e.ids + [eos], dtype=np.uint64)); n += len(e.ids) + 1
    if n >= a.tokens: break
half = len(ids) // 2
rng = np.random.default_rng(a.seed)
H = (a.ngram_size - 1) * a.heads_per_ngram
mult = rng.integers(1, 2**62, size=a.ngram_size, dtype=np.uint64) | np.uint64(1)

def counts(docs):
    c = np.zeros((H, a.head_rows), dtype=np.int64)
    for t in docs:
        sh = [np.concatenate([np.full(s, eos, np.uint64), t[:len(t) - s]]) for s in range(a.ngram_size)]
        for g in range(2, a.ngram_size + 1):
            m = sh[0] * mult[0]
            for q in range(1, g): m = m ^ (sh[q] * mult[q])
            for h in range(a.heads_per_ngram):
                hh = (g - 2) * a.heads_per_ngram + h
                salt = np.uint64((0x9E3779B97F4A7C15 * (hh + 1)) % 2**64)
                c[hh] += np.bincount((((m ^ salt) * np.uint64(0xBF58476D1CE4E5B9) >> np.uint64(20)) % np.uint64(a.head_rows)).astype(np.int64), minlength=a.head_rows)
    return c

fit, held = counts(ids[:half]), counts(ids[half:])
# Good-Turing: rows unseen in the fit half share the singleton mass n1 / N equally.
N = fit.sum(axis=1, keepdims=True); n1 = (fit == 1).sum(axis=1, keepdims=True); n0 = (fit == 0).sum(axis=1, keepdims=True)
m0 = n1 / N
pf = np.where(fit > 0, fit / N * (1 - m0), m0 / np.maximum(n0, 1)); ph = held / held.sum(axis=1, keepdims=True)
rows = H * a.head_rows

# Rows of one head with equal fit counts share p_hat, hence their optimal K: allocate per (head, count).
groups = [np.unique(fit[h], return_inverse=True, return_counts=True) for h in range(H)]
gp = np.concatenate([pf[h][np.searchsorted(fit[h], 0) * 0 + np.unique(fit[h], return_index=True)[1]] for h in range(H)])
gw = np.concatenate([g[2] for g in groups])

def allocate(budget_bits):
    def pick(lam):
        return (gp[:, None] * DK[None, :] + lam * BITS[None, :]).argmin(axis=1)
    lo, hi = 0.0, 1.0
    while (gw * BITS[pick(hi)]).sum() > budget_bits: hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (gw * BITS[pick(mid)]).sum() > budget_bits else (lo, mid)
    kg = pick(hi); out, o = [], 0
    for h in range(H):
        n = len(groups[h][0]); out.append(kg[o:o + n][groups[h][1]]); o += n
    return np.stack(out)

res = {"tokens_fit": int(fit[0].sum()), "tokens_held": int(held[0].sum()), "rows": rows,
       "touched_fit": float((fit > 0).mean()), "touched_held": float((held > 0).mean()),
       "good_turing_unseen_mass": float(m0.mean()), "held_rows_unseen_in_fit_mass": float(ph[fit == 0].sum() / H), "rates": {}}
for R in a.rates:
    budget = rows * (R * a.row_dim + 16)
    K = allocate(budget).reshape(H, a.head_rows)
    Ku = int(R) if R == int(R) else None
    uni = float(D[int(R)]) if Ku is not None else float("nan")
    wf = float((ph * DK[K]).sum() / H)
    res["rates"][str(R)] = {"uniform_D": uni, "waterfill_held_D": wf, "gain_db": 10 * math.log10(uni / wf),
        "bpw_incl_scale": float(BITS[K].sum() / (rows * a.row_dim)),
        "K_hist": np.bincount(K.ravel(), minlength=9).tolist()}
    print(R, res["rates"][str(R)], flush=True)
json.dump(res, open(a.out, "w"), indent=1); print({k: v for k, v in res.items() if k != "rates"})

"""Engram (PLE hashed n-gram table) row access distribution and the rate-allocation gain it
allows. CPU only.

Row ids come from the model's own Qwen4MoeTextNGramEmbedding hashing (bigram and trigram
heads, EOS-segmented), on WikiText-103 train split into two disjoint halves A and B.
Allocation is fitted on A counts and evaluated on B frequencies, so unseen-row mass and
sampling noise are charged. Rate model: per-row distortion D(R) = 4^-R (equal sensitivity,
the code factor cancels in ratios). Rate classes are discrete; the per-row allocation
is the exact Lagrangian solution of min sum_v p_v D(R_v) + lam R_v over classes (each row
independently), which attains the lower convex hull (STCQuant.MixAlloc). Metadata: a class
label per row of 128 weights, priced at ceil(log2(#classes)) / 128 bits per weight.
Writes benchmarks/results/engram_access_qwen4.json.
"""
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
WT_DIR = os.path.expanduser('~/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0/'
                            'b08601e04326c79dfdd32d625aee71d232d685c3')
MODEL_DIR = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'engram_access_qwen4.json')
N_CHARS = int(os.environ.get('ENGRAM_CHARS', 60_000_000))


class _Ids(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, ids):
        return ids


def build_hasher():
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    cfg = getattr(cfg, 'text_config', cfg)
    li = cfg.ple_layer_ids[0]
    with torch.device('meta'):
        m = mq.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, li, 0)
    m.layer_multipliers = mq._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed)
    m.ngram_heads_vocab_sizes = torch.tensor(m.head_vocab_sizes, dtype=torch.long)
    m.ngram_heads_offsets = torch.tensor(m.head_offsets, dtype=torch.long)
    m.ngram_embedding = _Ids()
    return m, cfg


def corpus_ids(tok, eos):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    texts, n = [], 0
    for shard in ('wikitext-train-00000-of-00002.arrow', 'wikitext-train-00001-of-00002.arrow'):
        with pa.memory_map(os.path.join(WT_DIR, shard), 'r') as src:
            for b in ipc.open_stream(src):
                for t in b.column('text').to_pylist():
                    if t.strip():
                        texts.append(t)
                        n += len(t)
                if n >= N_CHARS:
                    break
        if n >= N_CHARS:
            break
    # Documents are WikiText articles; headings " = Title = " start a new article.
    docs, cur = [], []
    for t in texts:
        if t.startswith(' = ') and not t.startswith(' = = '):
            if cur:
                docs.append(''.join(cur))
            cur = []
        cur.append(t)
    if cur:
        docs.append(''.join(cur))
    ids = []
    for i in range(0, len(docs), 512):
        for d in tok(docs[i:i + 512], add_special_tokens=False).input_ids:
            ids.append(np.asarray(d + [eos], dtype=np.int64))
    return ids


def row_counts(m, docs, total_rows, chunk_tokens=2_000_000):
    counts = np.zeros(total_rows, dtype=np.int64)
    buf, n = [], 0
    def flush(buf):
        x = torch.from_numpy(np.concatenate(buf))[None]
        with torch.no_grad():
            rid = m(x, None).reshape(-1).numpy()
        counts[:] += np.bincount(rid, minlength=counts.size)
    for d in docs:
        buf.append(d)
        n += len(d)
        if n >= chunk_tokens:
            flush(buf)
            buf, n = [], 0
    if buf:
        flush(buf)
    return counts


def allocate(cA, classes, budget_bpw, meta_bpw, eps=0.0):
    """Exact per-row Lagrangian allocation on A counts (+eps smoothing), grouped by count.
    Returns class index per distinct count and the achieved average rate."""
    uc, inv, mult = np.unique(cA, return_inverse=True, return_counts=True)
    p = (uc + eps) / (cA.sum() + eps * cA.size)
    R = np.asarray(classes, dtype=np.float64)
    D = 4.0 ** (-R)
    D[R == 0] = 1.0

    def choose(lam):
        cost = p[:, None] * D[None] + lam * R[None]
        return cost.argmin(1)

    lo, hi = 1e-30, 1e3
    for _ in range(200):
        lam = math.sqrt(lo * hi)
        k = choose(lam)
        avg = (R[k] * mult).sum() / mult.sum()
        if avg > budget_bpw - meta_bpw:
            lo = lam
        else:
            hi = lam
    k = choose(hi)
    return k[inv], (R[k] * mult).sum() / mult.sum()


def evaluate(row_rate, cB, classes):
    R = np.asarray(classes, dtype=np.float64)
    D = 4.0 ** (-R)
    D[R == 0] = 1.0
    pB = cB / cB.sum()
    return float((pB * D[row_rate]).sum())


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    m, cfg = build_hasher()
    eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
    total_rows = int(math.ceil(m.total_vocab_size / cfg.make_ngram_vocab_size_divisible_by)
                     * cfg.make_ngram_vocab_size_divisible_by)
    docs = corpus_ids(tok, eos)
    half = len(docs) // 2
    cA = row_counts(m, docs[:half], total_rows)
    cB = row_counts(m, docs[half:], total_rows)
    nA, nB = int(cA.sum()), int(cB.sum())
    res = {'table': {'heads': m.ngram_heads, 'rows': total_rows, 'row_dim': m.ngram_embedding_dim
                     if hasattr(m, 'ngram_embedding_dim') else cfg.ple_embed_dim // m.ngram_heads,
                     'head_rows': m.head_vocab_sizes},
           'corpus': {'chars': N_CHARS, 'docs': len(docs), 'lookups_A': nA, 'lookups_B': nB,
                      'tokens_A': nA // m.ngram_heads}}
    seenA = cA > 0
    res['access'] = {
        'rows_seen_A_fraction': float(seenA.mean()),
        'rows_seen_AorB_fraction': float(((cA + cB) > 0).mean()),
        'B_mass_on_rows_unseen_in_A': float(cB[~seenA].sum() / nB),
        'top_1pct_rows_share_of_B': float(np.sort(cB)[::-1][:total_rows // 100].sum() / nB),
        'top_10pct_rows_share_of_B': float(np.sort(cB)[::-1][:total_rows // 10].sum() / nB),
        'singletons_A': int((cA == 1).sum()),
    }
    # Per-head: bigram heads vs trigram heads
    offs = list(m.head_offsets) + [m.total_vocab_size]
    per = []
    for h in range(m.ngram_heads):
        a, b = offs[h], offs[h + 1]
        per.append({'head': h, 'order': 2 if h < m.heads_per_ngram else 3,
                    'seen_A': float((cA[a:b] > 0).mean()),
                    'B_unseen_mass': float(cB[a:b][cA[a:b] == 0].sum() / max(cB[a:b].sum(), 1))})
    res['per_head'] = per
    classes = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    meta = math.ceil(math.log2(len(classes))) / 128
    out = {}
    for floor in (0.0, 1.0, 1.5):
        cl = [c for c in classes if c == 0.0 and floor == 0.0 or c >= floor and c > 0]
        for budget in (1.0, 1.5, 2.0, 2.25):
            if budget < floor + meta:
                continue
            for eps in (0.0, 0.5):
                rr, avg = allocate(cA, cl, budget, meta, eps)
                e_alloc = evaluate(rr, cB, cl)
                e_uni = 4.0 ** (-budget)
                out[f'floor{floor}_budget{budget}_eps{eps}'] = {
                    'avg_payload_bpw': float(avg), 'meta_bpw': meta,
                    'distortion_B_alloc': e_alloc, 'distortion_B_uniform': e_uni,
                    'gain_db': 10 * math.log10(e_uni / e_alloc),
                    'equivalent_uniform_bpw': float(-math.log(e_alloc, 4)),
                    'class_fraction': {str(c): float((np.asarray(cl)[rr] == c).mean()) for c in cl}}
    res['allocation'] = out
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ('table', 'corpus', 'access')}, indent=1, default=str)[:3000])
    for k, v in out.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != 'class_fraction'})
    print('wrote', OUT)


if __name__ == '__main__':
    sys.exit(main())

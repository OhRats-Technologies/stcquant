"""Build the Engram hot-row set for the tiered PLE lookup (ENGRAM_HOT in
scripts/run_qwen4_stc2_local.py).

Counts Engram row accesses with the model's own n-gram hash on WikiText-103 train
(benchmarks/bench_engram_access.py) and writes the sorted int32 ids of the most frequent
rows. The hot fraction is an explicit argument: it trades pinned RAM against SSD reads per
token (benchmarks/results/engram_access_qwen4.json gives the measured curve).

Usage: build_engram_hotset.py <hot_fraction> [out.npy] [counts.npy ...]
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    frac = float(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        f'~/.cache/stcquant/engram_hot_{frac:g}.npy')
    counts = None
    for p in sys.argv[3:]:
        c = np.load(p).astype(np.int64)
        counts = c if counts is None else counts + c
    import bench_engram_access as be
    m, cfg = be.build_hasher()
    total = int(math.ceil(m.total_vocab_size / cfg.make_ngram_vocab_size_divisible_by)
                * cfg.make_ngram_vocab_size_divisible_by)
    if counts is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
        eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
        counts = be.row_counts(m, be.corpus_ids(tok, eos), total)
    assert counts.size == total, (counts.size, total)
    k = int(total * frac)
    hot = np.sort(np.argsort(-counts, kind='stable')[:k]).astype(np.int32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out, hot)
    print(f'wrote {out}: {k} rows ({frac:g} of {total}), '
          f'{int((counts[hot] > 0).sum())} with nonzero count')


if __name__ == '__main__':
    main()

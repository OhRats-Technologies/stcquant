#!/usr/bin/env python3
"""Sampler, streaming and prefix reuse of `water/metal_session.py`. The first two parts need no GPU.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_metal_session.py --pack-dir <pack>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.metal_session import MetalSession, Sampling, sample, stream_text  # noqa: E402

DRAWS = 20000
# Total variation between an empirical and the true distribution over n outcomes is about sqrt(n / (2 pi DRAWS));
# the limit is four times that, fixed before the first run.
CASES = ((1.0, 1.0), (0.7, 0.9), (1.5, 0.5), (1.0, 0.05))


def expected(logits: np.ndarray, how: Sampling) -> np.ndarray:
    """The definition, by a full sort in float64."""
    p = np.exp((logits.astype(np.float64) - logits.max()) / how.temperature)
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    before = np.cumsum(p[order]) - p[order]
    q = np.zeros_like(p)
    kept = order[before < how.top_p]
    q[kept] = p[kept]
    return q / q.sum()


def test_sampler() -> None:
    rng = np.random.default_rng(0)
    for size in (50, 3000):  # 3000 needs more than the first 1024 candidates when top_p is high
        logits = rng.standard_normal(size).astype(np.float32)
        for temperature, top_p in CASES:
            how = Sampling(temperature, top_p)
            want = expected(logits, how)
            got = np.bincount([sample(logits, how, rng) for _ in range(DRAWS)], minlength=size) / DRAWS
            distance, limit = 0.5 * np.abs(got - want).sum(), 4 * np.sqrt((want > 0).sum() / (2 * np.pi * DRAWS))
            assert distance <= limit and not got[want == 0].any(), (size, how, distance, limit)
    assert sample(np.array([0, 3, 3, 1], np.float32), Sampling(0, 1), rng) == 1
    print(f"[ok] sampler matches the sorted definition on {2 * len(CASES)} cases")


def test_streaming() -> None:
    text = "a\u00e9\n\u6c34 \U0001f30a end"
    pieces = list(stream_text(iter(text.encode()), lambda t: bytes(t).decode("utf-8", "replace")))
    assert "".join(pieces) == text and not any("\ufffd" in p for p in pieces), pieces
    print("[ok] split characters are held back until complete")


def test_session(pack_dir: str) -> None:
    from bench_metal import eval_ids

    from water.metal_decoder import MetalDecoder
    from water.targets.metal import MetalBackend
    from water.targets.metal_bench import saved_tuning

    cap, new, greedy = 256, 20, Sampling(0, 1)
    dec, ids = MetalDecoder(pack_dir, cap, saved_tuning(MetalBackend(), pack_dir, print), fuse=False), eval_ids(pack_dir, 300)

    def fresh(prompt, limit=new, how=greedy, stop=(), seed=0):
        session = MetalSession(dec, stop, seed)
        return list(session.complete(prompt, limit, how)), session

    first, session = fresh(ids[:100])
    assert len(first) == new and session.stats.finish == "length"
    longer = ids[:100] + first + ids[100:140]
    reused = list(session.complete(longer, new, greedy))
    assert session.stats.reused_tokens == 100 + new - 1, session.stats
    assert reused == fresh(longer)[0], "reusing the cache changed the answer"
    edited = ids[:50] + ids[60:120]
    assert list(session.complete(edited, new, greedy)) == fresh(edited)[0] and session.stats.reused_tokens == 50
    assert list(session.complete(edited, new, greedy)) == fresh(edited)[0], "the same prompt again"
    print("[ok] a continued, an edited and a repeated prompt match cold runs")

    stop_at = first[11]
    until = first[:first.index(stop_at)]
    got, session = fresh(ids[:100], stop=[stop_at])
    assert got == until and session.stats.finish == "stop"
    after = list(session.complete(longer, new, greedy))
    assert after == reused, "tokens computed after the stop token leaked into the next answer"
    print("[ok] stop token ends the answer and leaves the cache valid")

    full, session = fresh(ids[:250], limit=100)
    assert len(full) == cap - 250 + 1 and session.stats.finish == "context"
    for bad in ([], ids[:cap + 1], [dec.cfg["vocab_size"]]):
        try:
            next(session.complete(bad, 1, greedy))
        except ValueError:
            continue
        raise AssertionError(f"accepted a bad prompt of {len(bad)} tokens")
    print("[ok] the end of the context and bad prompts are handled")

    how = Sampling(1.0, 0.95)
    assert fresh(ids[:100], how=how, seed=7)[0] == fresh(ids[:100], how=how, seed=7)[0] != fresh(ids[:100], how=how, seed=8)[0]
    print("[ok] sampling repeats with its seed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", help="also test a session on this pack (needs an Apple GPU)")
    args = ap.parse_args()
    test_sampler()
    test_streaming()
    if args.pack_dir:
        test_session(args.pack_dir)


if __name__ == "__main__":
    main()

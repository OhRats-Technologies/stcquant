#!/usr/bin/env python3
"""Where the time of a prompt, of one decode step and of the drafter goes, for any family the engine serves.

  PYTHONPATH=. python scripts/bench/profile_serving.py --model-dir <pack> [--draft-dir <drafter>] --context 32768 --prompt 2048 --steps 64
"""
from __future__ import annotations

import argparse
import time
from typing import Callable

import torch
from torch.profiler import ProfilerActivity, profile

from water.runtime.sampling import SamplingParams
from water.serving.engine import WaterEngine


def measure(title: str, tokens: int, run: Callable[[], object]) -> None:
    """Best of three runs, then the kernels of one more."""
    seconds = []
    for _ in range(4):  # the first may compile kernels and does not count
        torch.cuda.synchronize()
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    best = min(seconds[1:])
    print(f"\n{title}: {best * 1e3:.2f} ms, {tokens / best:.1f} tokens/s")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--draft-dir")
    ap.add_argument("--source-dir", help="original checkpoint, for a pack without the tables that stay in host memory")
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--prompt", type=int, required=True, help="tokens of the prompt")
    ap.add_argument("--steps", type=int, required=True, help="tokens to generate")
    ap.add_argument("--kv-bits-k", type=int, default=0)
    ap.add_argument("--kv-bits-v", type=int, default=0)
    args = ap.parse_args()

    engine = WaterEngine(
        args.model_dir, args.draft_dir, device=torch.device("cuda"), max_seq_len=args.context, source_dir=args.source_dir,
        kv_quant_bits_k=args.kv_bits_k, kv_quant_bits_v=args.kv_bits_v,
    )
    session, greedy = engine.session, SamplingParams(temperature=0.0)
    ids = [100 + i % 5000 for i in range(args.prompt)]

    def prompt() -> None:
        session.clear()
        session.hold(ids)

    def decode() -> None:
        for _ in session.generate(ids, args.steps, greedy):
            pass

    measure(f"prompt of {len(ids)} tokens", len(ids), prompt)
    decode()  # from here on the prompt is cached
    measure(f"{args.steps} tokens after it", args.steps, decode)
    if session.drafter is not None:
        measure("one draft", session.drafter.width, lambda: session.drafter.propose(ids[-1]))


if __name__ == "__main__":
    main()

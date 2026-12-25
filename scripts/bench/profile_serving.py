#!/usr/bin/env python3
"""Reusable CUDA profiler and roofline diagnostic for Water serving engines.

Usage:
  PYTHONPATH=. .venv-qwen4/bin/python scripts/bench/profile_serving.py \
      --model-dir /models/muse-trellis-12g-m4 \
      --draft-dir /models/dflash2-trellis3-m4 \
      --context 32768 --prefill-len 2048 --verify-pos 16384
"""

from __future__ import annotations

import argparse
import time
import torch

from water.serving.engine import WaterEngine


def _print_table(title: str, prof: torch.profiler.profile, row_limit: int = 18) -> None:
    print(f"\n=== {title} ===")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=row_limit))


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile Water serving prefill, verify, and drafter kernels.")
    ap.add_argument("--model-dir", default="/models/muse-trellis-12g-m4")
    ap.add_argument("--draft-dir", default="/models/dflash2-trellis3-m4")
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--kv-bits-k", type=int, default=0)
    ap.add_argument("--kv-bits-v", type=int, default=0)
    ap.add_argument("--prefill-len", type=int, default=2048)
    ap.add_argument("--verify-pos", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--skip-prefill-prof", action="store_true")
    ap.add_argument("--skip-verify-prof", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    eng = WaterEngine(
        args.model_dir,
        args.draft_dir if args.draft_dir else None,
        device=dev,
        max_seq_len=args.context,
        kv_quant_bits_k=args.kv_bits_k,
        kv_quant_bits_v=args.kv_bits_v,
    )

    # 1. Measure & profile prefill chunk
    L = args.prefill_len
    ids = [100 + (i % 5000) for i in range(L)]
    inp = torch.tensor([ids], device=dev, dtype=torch.long)
    cap_ids = eng.drafter.target_layer_ids if eng.drafter is not None else None
    cap_tail = eng.drafter._buf_cap if eng.drafter is not None else None

    # Warmup prefill
    eng.kv.reset()
    eng.target.forward_fast(inp, eng.kv, capture_layer_ids=cap_ids, capture_tail=cap_tail, commit_quant=eng.kv.has_quantized_full)
    torch.cuda.synchronize()

    eng.kv.reset()
    t0 = time.perf_counter()
    eng.target.forward_fast(inp, eng.kv, capture_layer_ids=cap_ids, capture_tail=cap_tail, commit_quant=eng.kv.has_quantized_full)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[SUMMARY] Prefill L={L}: {prefill_ms:.1f} ms ({L / (prefill_ms / 1000.0):.1f} tok/s)")

    if not args.skip_prefill_prof:
        eng.kv.reset()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            eng.target.forward_fast(inp, eng.kv, capture_layer_ids=cap_ids, capture_tail=cap_tail, commit_quant=eng.kv.has_quantized_full)
            torch.cuda.synchronize()
        _print_table(f"Top CUDA kernels: Prefill L={L}", prof)

    # 2. Measure & profile verify step
    pos = min(args.verify_pos, args.context - 32)
    tree_ids = [100 + i for i in range(16)]
    if hasattr(eng.target, "_verify_graph_obj"):
        for _ in range(3):
            eng.kv.seq_len = pos
            eng.target.verify_tree_graphed(tree_ids, eng.kv)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.kv.seq_len = pos
            eng.target.verify_tree_graphed(tree_ids, eng.kv)
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0 / args.iters

        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.target._verify_graph_obj.replay()
        torch.cuda.synchronize()
        graph_ms = (time.perf_counter() - t0) * 1000.0 / args.iters
        print(f"[SUMMARY] Verify TREE16 @ pos={pos}: total={total_ms:.2f} ms | graph={graph_ms:.2f} ms | host_overhead={total_ms - graph_ms:.2f} ms")

        if not args.skip_verify_prof:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                eng.target._verify_graph_obj.replay()
                torch.cuda.synchronize()
            _print_table(f"Top CUDA kernels: Verify TREE16 @ pos={pos}", prof)

    # 3. Drafter timing
    if eng.drafter is not None:
        for _ in range(3):
            eng.drafter.draft_tree(100, embed_fn=eng._embed_fn(), lm_head_fn=eng._lm_head_fn())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.drafter.draft_tree(100, embed_fn=eng._embed_fn(), lm_head_fn=eng._lm_head_fn())
        torch.cuda.synchronize()
        draft_ms = (time.perf_counter() - t0) * 1000.0 / args.iters
        print(f"[SUMMARY] Drafter draft_tree(16): {draft_ms:.2f} ms")
        if hasattr(eng.target, "_verify_graph_obj"):
            step_ms = total_ms + draft_ms
            print(f"[SUMMARY] Combined step (verify+draft): {step_ms:.2f} ms -> {3.9/(step_ms/1000):.1f} tok/s @ tau=3.9 | {5.05/(step_ms/1000):.1f} tok/s @ tau=5.05")


if __name__ == "__main__":
    main()

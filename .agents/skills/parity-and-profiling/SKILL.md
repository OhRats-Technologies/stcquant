---
name: parity-and-profiling
description: Systematic profiling, incremental layer-by-layer parity debugging, and fast failure isolation for GPU inference runtimes. Use before debugging numerical mismatches or running long optimization loops.
---

# Parity and Profiling Discipline

## 1. The 60-Second Profiling Gate

Before writing a single optimization line:
1. Run one short profiled forward (`torch.profiler` or per-module `torch.cuda.Event` timings) on `T = 1` and `T = block_size`.
2. Print three numbers: **wall ms**, **CUDA kernel total ms**, and **top-5 module ms**.
3. If `wall_ms > 1.5 * cuda_ms`, the bottleneck is **CPU launch overhead** (fix with static buffers + CUDA Graphs + C++ dispatch, NOT by micro-optimizing kernels).
4. Never spend >10 minutes tuning a fallback path (like Hugging Face Python `forward()`) once profiling proves it is CPU-launch-bound.

## 2. Incremental Parity Debugging (Stop Ad-Hoc Shell Loops)

Never write 500 lines of a new runner and debug end-to-end logits with ad-hoc shell scripts. Follow this exact 4-stage ladder:

1. **Stage 1 (Kernel unit tests, < 5 s, no model load):** Test each new CUDA/Triton kernel on synthetic tensors against PyTorch FP32/FP64 reference for `T = 1, 7, 8, 16` AND multi-step carry (`chunk 1 -> commit -> chunk 2`).
   - Specifically test stateful kernels (`conv_state_restore`, `gdn_forward`, `ple_update`) with **partial keeps** (`kept = 1, 3, 7, 8`) and **multi-chunk sequences** (`S = 4` and `S = 9` with `dilation = 1, 3`).
2. **Stage 2 (Single-layer parity, 10 s):** Compare layer 0 (GDN), layer 1 (PLE), and layer 3 (full attention) individually against HF on 1 chunk (`T = 8`) and 2 chunks (`8 + 8`).
3. **Stage 3 (Full-model binary-search parity, 1 run):** Write ONE reusable diagnostic script (not throwaway heredocs) that hooks every layer `0 .. L-1` in both HF and the fast runner, asserts identical tensor shapes (`assert a.shape == b.shape`) before subtracting, and prints the **first layer index `li`** where `max_abs_diff > 0.1` or `cos_sim < 0.999` on:
   - Chunk 0 (`tokens[0:8]`)
   - Chunk 1 (`tokens[8:16]` after commit)
   - Rollback (`verify(8) -> commit(3) -> verify(8)` vs `forward_ar`)
4. **Stage 4 (Speed + E2E quality):** Only benchmark `tok/s` after Stage 3 reports `cos_sim >= 0.999` across all layers and multi-chunk parity passes.

## 3. Hard Debugging Rules

- **Assert shapes before slicing or subtracting:** A single wrong slice (`[0, :, 8:16]` vs `[0, 8:16, :]`) wastes an entire 15 GB model load. Always `assert ref.shape == cand.shape, (ref.shape, cand.shape)`.
- **Avoid reload tax:** Keep a single Python process or small synthetic model for iterative debugging; do not reload 15 GB checkpoints 30 times in a shell loop.
- **Isolate nondeterminism first:** Run the same path twice on identical inputs before hunting for bugs. If two runs of the same path differ, look for uninitialized memory, `atomicAdd` race conditions, or read-after-write hazards in in-place state kernels.
- **Check in-place kernel hazards explicitly:** In any kernel that reads and writes the same buffer (like `conv_state_restore`), verify whether `state[j]` is overwritten before another iteration `j'` reads it; prefer loading all `S` outputs into registers before writing back.

## 4. Reusable Serving Profiler (`scripts/bench/profile_serving.py`)

Before changing any serving kernel, attention path, or prefill chunking, run the repo profiler on an idle GPU:
```bash
PYTHONPATH=. .venv-qwen4/bin/python scripts/bench/profile_serving.py \
    --model-dir /models/muse-trellis-12g-m4 \
    --draft-dir /models/dflash2-trellis3-m4 \
    --context 32768 --prefill-len 2048 --verify-pos 16384
```
1. Compare top CUDA kernels against hardware ceilings (`benchmarks/serving/THEORY.md`: ~807 GB/s copy, ~117.5 TFLOPS FP16/BF16 GEMM on RTX 3090).
2. Separate `verify_total_ms`, pure `graph.replay()` ms, and `host_overhead_ms`. Attack whichever term dominates (>20% of step time) first.
3. Verify numerical parity (`max_abs_diff <= 0.016` BF16 or `top1_match=True`) on synthetic tensors and real model logits before declaring a speedup.
4. Measure actual peak allocated/reserved VRAM (`torch.cuda.max_memory_allocated` and `torch.cuda.mem_get_info`) after any KV cache or headroom change; never tune `HEADROOM_BYTES` from guesses.
5. **Profile the integrated wrapper, not just the inner kernel:** When wiring a new CUDA kernel behind a Python/Triton wrapper, always run `torch.profiler` on the full wrapper call so slow glue kernels (like a 32-CTA Triton reduce) do not hide behind outer wall-clock timings.
6. **Verify `nvidia-smi` P-state (`P0` vs `P8`) before explaining a timing gap:** Single-layer Python microbenchmarks frequently let the GPU drop to `P8` (`210 MHz` SM clock). Always warm clocks with a sustained matmul or full-model `CUDAGraph` replay and check `nvidia-smi --query-gpu=clocks.sm,pstate` before attributing a 2x-3x gap to L2 caching or GPU contention.

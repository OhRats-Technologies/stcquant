---
name: decode-kernels
description: Fuse, replace, or optimize GPU prefill and decode kernels (CUDA/NVRTC, Triton, Trellis2D weight decode, MoE, attention). Use before writing any GPU kernel or claiming a speedup.
---

# Decode and Prefill Kernels

## 1. Check Existing Assets and Roofline First

1. Check `kernels/`, `water/`, `docs/DEAD_ENDS.md`, and `git ls-tree -r --name-only stcquant-archive` before writing any kernel. Many Qwen4/SSM/MoE/HC kernels already exist in `stcquant-archive` (`patches/qwen_*.cu`, `patches/gdn_verify_multi.cu`, `patches/hyper_tc_multi.cu`).
2. Profile first (`torch.profiler` or isolated `CUDAGraph` replay with warm clocks). Separate:
   - **CPU launch-bound** (`CPU time >> CUDA time`, e.g., HF Python loop at 212 ms CPU vs 34 ms CUDA): stop tuning individual kernels and move to a static-buffer CUDA-graphed runner (`cuda-graphs-and-serving`).
   - **HBM bandwidth-bound** (large GEMV / B<=16 verify): RTX 3090 peak is 936 GB/s; `lm_head` hits 610-859 GB/s, `gu_proj` hits 510-530 GB/s, 3D MoE `B=8` hits 550 GB/s. Only fewer weight bytes, better SM wave fill, or eliminating extra HBM round-trips helps.
   - **Launch/latency-bound** (norms, RoPE, QKV split, gating, KV scatter at 5-20 us each): fuse into a single CUDA C++ kernel launched via C++ `libwater_dispatch` (content-hashed `libwater_dispatch_<sha8>.so`).
   - **Compute-bound** (prefill `B >= 32`): dequantize to FP16 scratch and call cuBLAS FP16 Tensor Cores (`allow_fp16_reduced_precision_reduction = True`). Never run decode GEMV kernels at `B >= 32`.
3. State expected gain before editing: large (>= 0.5 ms/step), medium (0.2-0.5 ms), small (< 0.2 ms). Revert any change that measures slower, even if exact, and log the failure in `docs/DEAD_ENDS.md`.

## 2. CUDA/NVRTC vs Triton vs PyTorch

- **Use NVRTC CUDA C++ + C++ `ctypes` dispatch** (`kernels/trellis2d.cu` + `water/trellis2d.py`) for hot decode/verify kernels, weight unpack + `mma.sync`, warp-shuffle norms, QKV-norm-RoPE-KV scatter, and 3D MoE dispatch. Zero Python/Triton launch overhead, full control over `mma.sync`, `__ldg`, SMEM bank layout, and `bfloat162` vectorized loads.
- **Use Triton only when** prototyping complex recurrences (e.g., chunked GDN/SSM scans or causal conv1d) where Triton's block compiler saves engineering time AND the kernel will be captured inside a CUDA Graph so Python dispatch is amortized to zero. Never leave 10+ eager Triton glue kernels in an ungraphed Python loop.
- **Avoid slow library fallbacks** in hot paths: never leave Hugging Face eager attention/conv/norm loops, ungraphed `torch.cat` on KV caches, or approximate `fla` softplus (`ex2`/`lg2`) inside verified paths without checking precision and launch overhead.

## 3. Proven High-Impact Kernel Patterns

- **Vertical weight fusion (share 1 RHT prologue):** Fuse sibling projections sharing the same input activation (`qkvg_proj`, `gu_proj`, `in_proj_qkv`+`in_proj_z`, `shared.gate_proj`+`shared.up_proj`) by locking them to the same rate and canonical `act_rms` during packing. Cuts `rht_pre_gemm_bf16` launches and HBM reads.
- **Single-kernel QKV-split + QK-RMSNorm + scale + RoPE + KV-scatter** (`qkv_norm_rope_kv_bf16`): replaces ~25 PyTorch ops/layer with 1 CTA per `(token, head)` (128 threads), writing `Q` directly in `(1, H_q, L, D)` SDPA layout and scattering `K`/`V` directly into static KV slots (`0.018 ms/layer`, 14x faster than eager PyTorch).
- **Direct-BF16 epilogue when `k_splits == 1`:** Write BF16 directly from Tensor Core registers with row-scale folded in; only allocate FP32 scratch + `row_scale_to_bf16` when `k_splits > 1`.
- **Wave-aware `k_splits` (RTX 3090 = 82 SMs):** Target ~2-3.5 waves (`164-280` CTAs). Over-splitting (`ks = 8..13`) causes `atomicAdd` contention; under-splitting (`ks = 1` on `52` M-blocks) starves SMs. Example: `down_proj (6656x19968)` jumped from 391 GB/s (`ks=4`) to 453 GB/s (`ks=6`), while `o_proj`/`qkvg_proj` regressed at `ks > 4`.
- **Zero-copy FP16 prefill handoff:** On prefill (`B >= 32`), pass cuBLAS FP16 output of `gu_proj` straight into `silu_mul_fp16_to_bf16` to eliminate `8.5 GB` of FP16->BF16 traffic across 52 layers.
- **Write kernels for `T in 1..16`**, not only `T = 1`. Speculative verify (`B = 8` or `B = 16`) needs the same kernels.

## 4. Known Kernel Anti-Patterns (Do Not Repeat)

- **Do not fuse elementwise activations into `perm_k`-scattered RHT prologues** (Dead End #80): reading `A[perm[i]]` and `G[perm[i]]` doubles uncoalesced scalar loads and thrashes L1/L2. Keep coalesced `bfloat162` `silu_mul_bf16`/`sigmoid_mul_bf16` into L2 followed by single-load `rht_pre_gemm_bf16`.
- **Do not raise `nt_k > 256` in FWHT shared-memory prologues** (Dead End #80): 1024 threads/CTA lowers occupancy and increases `__syncthreads()` barrier cost.
- **Do not fold global/group norms into GEMV prologues** (Dead End #40): every CTA recomputes the same reduction.
- **Do not replace Tensor Core SDPA with scalar 128-thread GQA kernels** (Dead End #76): bucketed PyTorch SDPA (`M_SEQ = 512, 2048`) is 6.8x faster (`0.051 ms/L` vs `0.348 ms/L`).
- **Do not use sequential warp-rANS decode for speculative verify** (Dead End #73) or 2-stage residual `2.0+2.0` Trellis2D over single-stage byte-aligned `4.0 bpw` (Dead End #77).

## 5. Verification Rules

- Warm GPU clocks (0.5-1 s matmul) and benchmark inside `CUDAGraph` replay; cold runs under-read Tensor Core kernels by 2-4x.
- Compare each kernel against an FP32/FP64 reference on random inputs and edge shapes (`T = 1, 7, 8, 16`, unaligned `N`, `past > 0`).
- Verify `scripts/test_water.py` and keep Lean invariants in `Water/` aligned when changing mathematical formulations.

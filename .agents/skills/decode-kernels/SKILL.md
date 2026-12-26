---
name: decode-kernels
description: Fuse, replace, or optimize GPU prefill and decode kernels (CUDA/NVRTC, Triton, Trellis2D weight decode, MoE, attention). Use before writing any GPU kernel or claiming a speedup.
---

# Decode and Prefill Kernels

## 1. Check Existing Assets and Roofline First

1. Check `kernels/`, `water/`, `docs/DEAD_ENDS.md`, and `git ls-tree -r --name-only stcquant-archive` before writing any kernel. Many Qwen4/SSM/MoE/HC kernels already exist in `stcquant-archive` (`patches/qwen_*.cu`, `patches/gdn_verify_multi.cu`, `patches/hyper_tc_multi.cu`).
2. Run `scripts/bench/profile_serving.py` first (`torch.profiler` + isolated `CUDAGraph` replay with warm clocks). For every top kernel, compute its achieved GB/s or TFLOPS against the hardware ceiling (RTX 3090: ~807 GB/s copy, ~117.5 TFLOPS FP16/BF16 GEMM). Separate four regimes:
   - **CPU launch-bound** (`wall_ms > 1.5 * cuda_ms`, e.g., HF Python loop at 212 ms CPU vs 34 ms CUDA): stop tuning individual kernels and move to a static-buffer CUDA-graphed runner (`cuda-graphs-and-serving`).
   - **Wrong-regime library kernel** (e.g., PyTorch `fmha_cutlassF` prefill kernel called for `L=16` verify at 16K context: 32.77 ms = 57.4% of step): replace with a Split-K decode kernel (`flash_decode_bf16` -> 3.40 ms, 9.6x faster).
   - **HBM bandwidth-bound** (large GEMV / `B <= 16` verify): `trellis2d_r4/r3_bf16_n16` already hits ~708 GB/s (88% of copy ceiling). Focus on eliminating extra HBM round-trips (RHT prologues, transposes, activations) and tuning SM wave fill.
   - **Small-byte barrier/launch-bound** (e.g., `rht_pre_gemm_bf16` moving 124 MB in 4.06 ms = 30 GB/s due to SMEM FWHT barriers, or `torch.topk` radix sort taking 403 us for Top-3): move to register/warp-shuffle kernels with folded pre-scales and C++ `libwater_dispatch` (`content-hashed libwater_dispatch_<sha8>.so`).
   - **Compute-bound** (prefill `B >= 32`): dequantize to FP16 scratch and call cuBLAS FP16 Tensor Cores with `allow_fp16_reduced_precision_reduction = True` AND `allow_fp16_accumulation = True` (GA102 jumps from 64.2 to 107.7 TFLOPS). Match `mlp_chunk` to `_prefill_chunk` (2048) so weights dequantize once per chunk instead of twice.
3. State expected gain before editing: large (>= 0.5 ms/step), medium (0.2-0.5 ms), small (< 0.2 ms). Revert any change that measures slower, even if exact, and log the failure in `docs/DEAD_ENDS.md`.

## 2. CUDA/NVRTC vs Triton vs PyTorch

- **Use NVRTC CUDA C++ + C++ `ctypes` dispatch** (`kernels/trellis2d.cu` + `water/codecs/trellis2d/`) for hot decode/verify kernels, weight unpack + `mma.sync`, register/warp-shuffle RHT + activation fusions, warp-shuffle norms, QKV-norm-RoPE-KV scatter, vectorized `top3_bf16`, and 3D MoE dispatch. Zero Python/Triton launch overhead, full control over `mma.sync`, `__ldg`, SMEM bank layout, and `bfloat162`/`half2` vectorized IO.
- **Use Triton when** building Tensor Core Split-K FlashDecoding (`water/kv/flash_decode.py`) or prototyping complex recurrences (GDN/SSM scans, causal conv1d) where Triton's block compiler saves engineering time AND the kernel is captured inside a CUDA Graph so Python launch overhead is amortized to zero.
- **Attention of consecutive tokens is `causal_attention` in `water/kv/flash_decode.py`**, for one token, a chunk of a prompt, full, sliding or ring, on every family. Do not write another one and do not call `F.scaled_dot_product_attention`: with a mask it took 31 ms where ours takes 2.6 ms (2,048 tokens after 6,144, 16 heads, A10G). Keep the token count a run-time argument, since each compile-time length costs seconds on a user's first prompt.
- **Size a Triton block by its values, not its rows.** 128 rows of 128 are the fastest; 128 rows of 256 do not fit shared memory (`OutOfResources`).
- **Avoid slow library fallbacks** in hot paths: never leave Hugging Face eager loops, PyTorch `fmha_cutlassF` for `L <= 16` decode, radix `torch.topk` for small `k`, or ungraphed `torch.cat` on KV caches.

## 3. Proven High-Impact Kernel Patterns

- **Tensor Core Split-K GQA FlashDecoding (`water/kv/flash_decode.py`):** Group all `G = H_q / H_kv` query heads (e.g., `G = 16` on Muse) into an `M = 16` Tensor Core `tl.dot` tile to decode (up to 128 rows for a prompt), split the KV sequence across SMs (`NUM_SPLITS = 8..16`), read dynamic `pos0` / `valid_ctx` from a 1-element GPU `int32` scalar, and evaluate modulo-ring sliding windows, `BLK_BASE` drafter context offsets, and `16x16` TREE16 ancestor masks in registers. Beats PyTorch `fmha_cutlassF` by 9.6x at 16K context and enables one bucketless CUDA Graph.
- **Register + warp-shuffle FWHT (`rht_pre_fast_512`, `rht_pre_fast_4096`):** Decompose `b_k = 512` as `32 lanes x 16 registers` (`fwht16_reg` + `fwht32_warp` via `__shfl_xor_sync`: zero SMEM, zero `__syncthreads()`). Decompose `b_k = 4096` as `8 warps x 32 lanes x 16 registers` (only 2 `__syncthreads()` per pass instead of 12). Pre-fold `col_inv[perm_k] * s1` into one `pre_scale` buffer, pre-scale `s2 * (b_k ** -0.5)`, and narrow `perm_k` from `int64` to `int32`. Cuts RHT prologue latency 1.7x-3.3x.
- **Fuse activations and layout transposes into register RHT prologues:** Once RHT is register-resident (`fwht16_reg` + `fwht32_warp`), fuse `SiLU(gate)*up` (`silu_mul_rht_fast_512`, `silu_mul_fp16_rht_fast_512`) and `transpose(H_q, B, 128) + sigmoid(strided gate) * attn` (`sigmoid_mul_trans_rht_fast_4096`) directly into the input gather. Eliminates `silu_mul_bf16`, `sigmoid_mul_bf16`, `attn.transpose(1,2).contiguous()`, and standalone `rht_pre_gemm_bf16` (-2.0 ms/step on Muse-30B).
- **Factor linear transforms out of inner decode loops (RHT-factored K4V2):** When compressed KV blocks apply an inverse transform `C` per block, factor `q @ (feat @ C)^T = (q @ C^T) @ feat^T` (pre-rotate `Q` once outside the loop) and accumulate `V` in transformed space, applying `C_v` once after the loop. Eliminates `O(N_blocks)` matmuls and prevents SMEM `OutOfResources`. Share each decoded block across multiple tree tokens (`Q_TOKENS_PER_CTA = 8`).
- **Vertical weight fusion (share 1 RHT prologue):** Fuse sibling projections sharing the same input activation (`qkvg_proj`, `gu_proj`, `in_proj_qkv`+`in_proj_z`, `shared.gate_proj`+`shared.up_proj`) by locking them to the same rate and canonical `act_rms` during packing.
- **Single-kernel QKV-split + QK-RMSNorm + scale + RoPE + KV-scatter (`qkv_norm_rope_kv_bf16`):** Replaces ~25 PyTorch ops/layer with 1 CTA per `(token, head)` (128 threads), writing `Q` directly in `(1, H_q, L, D)` layout and scattering `K`/`V` into static KV slots.
- **Direct-BF16 epilogue when `k_splits == 1`:** Write BF16 directly from Tensor Core registers with row-scale folded in; only zero FP32 scratch + run `row_scale_to_bf16` when `k_splits > 1`.
- **Wave-aware `k_splits` (RTX 3090 = 82 SMs):** Target ~2-3.5 waves (`164-280` CTAs). Each split writes its own row and the finishing kernel adds the rows in order: no FP32 atomics, or steps stop repeating (Dead End #91). Over-splitting costs memory traffic; under-splitting starves SMs.
- **Single-pass vectorized `top3_bf16` and sliced `lm_head`:** For `draft_tree(16)`, slice `lm_head` to only the 9 rows actually used (`h_norm[:, 1:10, :]`) and run 1-pass `bfloat162` `top3_bf16` instead of radix `torch.topk` over all 15 rows.
- **Write kernels for `T in 1..16`**, not only `T = 1`. Speculative verify (`B = 8` or `B = 16`) needs the same kernels.
- **Generalized grouped zero-materialization 3D MoE prefill (`get_moe_grouped_prefill_fn(rate)` in `water/codecs/codegen.py`):** Never hardcode per-rate MoE prefill kernels in model runners. Use the parametric `water_moe_{tag}_grouped_tc_bf16` kernel (`1.0` to `8.0` bpw, 32-token double-buffered `cp.async` tiles + `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`, reading each active expert's weights once per 32-token tile directly from HBM without FP16 weight materialization). Paired with `enable_fast_fp16_matmul()` (auto-called in `Trellis2DLinear.__init__`), this lifts `NemoChonk-Nano-95B/m1.5d4.0` prefill from `105 tok/s` to `3,467 tok/s` on RTX 3090.

## 4. Known Kernel Anti-Patterns (Do Not Repeat)

- **Do not use PyTorch `F.scaled_dot_product_attention` (`fmha_cutlassF`) for `L <= 16` decode or drafter verify:** It is a prefill kernel that leaves SMs idle and scans dense `(L, M_SEQ)` masks. Use Split-K Tensor Core `flash_decode_bf16`.
- **Do not write scalar 128-thread GQA kernels** (Dead End #76): always use Tensor Core `M=16` GQA tiles (`tl.dot` or `mma.sync`).
- **Do not raise `nt_k > 256` in shared-memory FWHT prologues** (Dead End #80): 1024 threads/CTA lowers occupancy and increases barrier cost; use register/warp-shuffle FWHT instead.
- **Do not fold global/group norms into GEMV prologues** (Dead End #40): every CTA recomputes the same reduction.
- **Do not use sequential warp-rANS decode for speculative verify** (Dead End #73) or 2-stage residual `2.0+2.0` Trellis2D over single-stage byte-aligned `4.0 bpw` (Dead End #77).

## 5. NVRTC JIT and Stride Checklist

- **No `<stdint.h>` in NVRTC CUDA sources:** Use explicit `typedef unsigned int uint32_t; typedef unsigned short uint16_t; typedef unsigned char uint8_t;` so NVRTC does not emit host-header errors.
- **Keep static `__shared__` memory <= 48 KB:** Exceeding 48 KB static SMEM causes silent `cuModuleLoadData` failures unless dynamic SMEM (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) is configured. Reuse SMEM buffers via `union` and store secondary accumulators in `half` when precision permits.
- **Pass explicit tensor strides into custom kernels:** Never hardcode `stride == logical_dim` (e.g., `num_packed_splits` vs `total_splits` when a scratch buffer holds an extra split). Always pass `mid_row_stride` or `row_stride` explicitly and verify parity against a reference at multiple context lengths.
- **Saturate SMs on reduction kernels too:** Never launch a 32-CTA Triton reduction (`grid = (H_q,)`) when `H_q * L_Q = 512` independent reductions are available. A 512-CTA CUDA reduce + cuBLAS `torch.addmm` is 48x faster (`11.97 us` vs `573.9 us`).

## 6. Verification Rules

- Warm GPU clocks (0.5-1 s matmul) and benchmark inside `CUDAGraph` replay; cold runs under-read Tensor Core kernels by 2-4x, and post-prefill thermal throttling can add 1-2 ms of noise.
- Compare each kernel against an FP32/FP64 or PyTorch reference on random inputs and edge shapes (`T = 1, 7, 8, 16`, unaligned `N`, `past > 0`, and BF16 value ties for `top3`).
- Verify `tests/test_water.py` and keep Lean invariants in `lean/Water/` aligned when changing mathematical formulations.

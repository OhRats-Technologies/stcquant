# Serving optimization log

## 2026-12-20: KV quantization bottleneck profile and fixes

Baseline before this pass: quantized KV server ran target verify eager and
decoded all sealed blocks per layer every step; `commit_pending` encoded one
block synchronously per 16 accepted tokens.

Measured at 2,200 context, verify L=16:
- Eager target forward: 107 ms wall, 102 ms CPU, 41 ms CUDA, 4,415 launches.
- `commit_pending(16)`: 112.7 ms.
- Draft block: 4.5 ms.

Changes (one lever at a time, verified by profiles):
1. Dense 128x128 RHT matrices and fused combined decode matrices for KV.
2. Fixed packed encode/decode batch path across all 13 full layers.
3. Batch predecode of sealed blocks once per forward instead of per layer.
4. Restored TREE16 eager verification for quantized mode, with accepted-node
   commit and tree sliding-window masks.
5. Shared full-attention and ring attention masks across layers instead of
   rebuilding them 13 and 39 times per step.

Current single-sample profile after fixes:
- Tree target forward L=16: 32.8 ms wall (was 107 ms).
- Commit 16 tokens: 17.2 ms per block (was 112.7 ms); currently seals one
  16-token block per step at steady state; batching seal chunks is next.
- c1 decode on the skill harness (6 runs, temperature 0): 70.3 tok/s median
  (samples 80.72, 76.84, 59.52, 59.10, 78.17, 63.75; flags []); direct README
  prompt check: 81.5 tok/s with quantized tree verify versus 95.9 tok/s for the
  BF16 CUDA-graph reference. Skill harness run: 6 samples, control panel fixed,
  no loop/failure flags.

6. Fused packed bit-plane KV decode (`water/serving/kv_fused.py`): one Triton
   kernel per layer side decodes trellis stage codes, RHT inverse, BMS subtraction
   and BF16 store, replacing the torch check-decode/unpack/concat/matmul path.
   `predecode_full_layers` and `QuantFullLayer.materialize` call the fused kernel.
7. Batched BMS preprocessing in `encode_kv_blocks_multi` across layers as one
   stacked tensor; verified bit-identical output to the per-layer path at rates
   2, 3, 4, 6.

Measurements after fused decode:
- Sealed-block decode at 2,200 context, 13 full layers, K=4 V=2: torch batched
  path 4.02 ms, fused per-layer kernels 1.48 ms (2.7x).
- Max abs difference vs FP32 reference decode is one to two BF16 ulps (0.0156 to
  0.03125) across rates 1 through 8.
- Target verify at 2,048 context, tree L=16: 33.7 ms wall, 29.5 ms CUDA;
  `fused_decode` accounts for 0.98 ms CUDA across 26 launches.
- c1 decode on the skill harness final run (6 samples, temperature 0): 72.59
  tok/s median (samples 90.28, 82.24, 73.56, 71.63, 68.25, 63.74; flags []).
  Run-to-run spread is large; treat the median as within noise of the 70.3
  prior.

8. Native CUDA K4V2 packed FlashDecode (`kernels/k4v2_flash.cu`,
   `water/serving/k4v2_cuda.py`, wired into `flash_decode_k4v2`): the NVRTC
   `k4v2_nm_w{4,8}` kernel decodes the packed full blocks (tensor-core QK and PV,
   16 q heads per KV head, 4 or 8 tree tokens per CTA), the Triton kernel now runs
   only the sink/window split (`SPLIT_OFFSET`), and `_k4v2_nm_reduce` combines the
   splits and applies `C_v0` / `C_vbms` once. The launcher is CUDA-Graph safe
   (static pointers, no sync, no allocation).

Measurements for the CUDA packed path, one full layer on the RTX 3090, same
QuantFullLayer data as the Triton path:
- Parity vs SDPA: max abs diff 0.000061 at 4K and 16K, 0.000122 at 1K; the
  Triton path gives the identical figures at every size.
- Per layer: 16K 2.44 to 2.55 ms (Triton 6.33), 4K 0.91 to 1.00 ms (Triton 2.5
  to 3.8), 1K 0.45 ms (Triton 2.72).
- With `total_splits=64` instead of 16 the 16K path measures 1.34 ms.
- The isolated kernel benchmark (13 identical launches, L2-hot) reports
  0.58 ms/layer; the integrated cold-data figure above is the honest one.
- Run-to-run spread on the shared GPU is large; one 4K sample read 3.0 ms and
  did not reproduce.

Remaining levers:
- Batch sealing/encoding across multiple 16-token blocks and overlap with decode.
- Avoid repeated sealed-block predecode at long context (bounded decode cache or
  fused packed-KV decode attention).
- Restore a graph-capturable target verify path; eager warmup is CPU-launch bound.
- Run interleaved controls and 6+ samples for publishable medians.

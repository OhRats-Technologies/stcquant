---
name: kernel-codegen-and-diagnostics
description: Synthesize, optimize, and regression-test parametric Water CUDA kernels (dense 2D and routed 3D MoE) via NVRTC, wave-aware Split-K, and automated parity/bandwidth diagnostics.
---

# Kernel Codegen and Auto-Diagnostics

Use this workflow whenever modifying `water/codecs/codegen.py`, `water/planning/hw_bench.py`, `water/codecs/trellis2d.py`, or adding new bit-rate codecs.
`water/codecs/codegen.py` only re-exports: the CUDA synthesizer is `water/targets/cuda_synth.py`, compile and load are in
`water/targets/cuda_load.py`, and the codec ladder is `water/codecs/emit.py`. `tests/test_targets.py` pins the
generated source; update its hashes only for an intended CUDA change.

## 1. Non-Negotiable Invariants

1. **Unified coalesced bit-stream layout**: Every rate `R` bpw packs `32` weight pairs per warp lane at `B = 2R` bits/pair into `(..., 2, B, 32)` `uint32` words (`256 * B` bytes per `32 x 128` tile, exact `(256 * B * 8) / 4096 = R` bpw).
2. **No fixed hidden-dimension SMEM buffers**: Never declare `__shared__ uint32_t s_X[1024]` assuming `K <= 2048`. Always double-buffer per `k128` tile (`__shared__ uint32_t s_X[2][64]` with `cp.async.cg.shared.global`) so any `K` works at 512 bytes of SMEM.
3. **Barrier safety**: Every thread in a CTA must execute every `__syncthreads()` in loops; guard warp work with `bool valid_warp = (m32 < n_m32)` and return only after the `kt` loop finishes.
4. **Wave-aware Split-K (`choose_k_splits`)**: Target `~2.5-3.5` waves of `sm_count` CTAs (e.g. `~246` CTAs on an 82-SM RTX 3090) while keeping at least `4` `k128` tiles per split to avoid `atomicAdd` contention. Under-splitting starves SMs and cuts bandwidth by 40-50%.
5. **Exact `N(0,1)` MSE calibration**: Every entry in `CODEC_SPECS[r].mse` must match measured codebook MSE (`trellis2d`) or exact numerical integration (`scalar_rht` at `SCALAR_CLIP_SIGMA`), and `PACKABLE_DENSE_RATES` / `PACKABLE_MOE_RATES` must be strictly convex (`-dD/dR` decreasing) so Everett's Lagrangian bisection reaches every operating point.
6. **Zero system-CUDA-path assumptions**: `_find_cuda_include()` must search venv `site-packages/nvidia/*/include` and `triton/backends/nvidia/include` before `/opt/cuda/include`.

## 2. Mandatory Auto-Diagnostic Gate

Run the automated parity + bandwidth diagnostic after every codegen or kernel change:

```bash
PYTHONPATH=. .venv-qwen4/bin/python -m water.planning.hw_bench --check
```

Pass criteria:
- **Exact parity**: Every synthesized dense and MoE kernel (`2.0, 2.5, 3.0, 3.5, 4.0` bpw) matches the FP32 trellis reconstruction within BF16 rounding (`max_abs_err < 0.25` on `K = 256` unit-variance dot products).
- **Warm P0/P2 boost clocks**: `water.planning.hw_bench` runs a 400 ms compute warmup before timing; verify `hbm_bw_gbs` is within 80-92% of the GPU's theoretical HBM ceiling (e.g. `~800-850 GB/s` on RTX 3090). If `hbm_bw_gbs < 200 GB/s`, the GPU stayed in idle P8 clocks; do not trust the run.
- **No bandwidth regression**: Compare `dense_bw_gbs` and `moe_bw_gbs` against the previous baseline (RTX 3090 reference: `dense_4.0 >= 700 GB/s`, `dense_3.0 >= 600 GB/s`, `dense_2.0 >= 450 GB/s`, `moe_4.0 >= 600 GB/s`). Revert any kernel edit that regresses bandwidth.

## 3. Joint MoE + Dense Allocation Contract

- `solve_water_allocation` optimizes dense fusion groups (`2.0..4.0, 16.0` bpw) and 3D MoE tensors (`2.0..4.0` bpw) jointly under one shared Lagrange multiplier `mu` (`lean/Water/Allocation/Lagrangian.lean` + `lean/Water/Allocation/EnergyDensity.lean`).
- Never lock MoE to a single rate in continuous `target_gib` mode; `pack_moe_trellis2d` and `Trellis2DMoEExperts` read the per-tensor rate from `meta[4] / 10.0` and dispatch to the matching synthesized `water_moe_{tag}_bf16` kernel.

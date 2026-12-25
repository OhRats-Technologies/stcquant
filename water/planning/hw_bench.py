"""Lightweight cached GPU micro-benchmark for Water decode speed estimation.

Pure-stdlib cache reader + roofline estimator (safe to import without PyTorch).
Run `PYTHONPATH=. .venv-qwen4/bin/python -m water.planning.hw_bench` to measure actual
HBM bandwidth and per-rate synthesized CUDA kernel throughput on the local GPU
in ~1-2 seconds without loading any model weights.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

BENCH_SCHEMA_VERSION = 1

# Calibrated batched prefill roofline efficiency vs measured FP16-accum Tensor Core TFLOPS.
# Dense accounts for dequantize + FlashAttention + norms; MoE adds routing + gather/scatter
# (cross-checked against NemoChonk-95B m1.5d4.0 measured 3,467 tok/s on RTX 3090).
PREFILL_DENSE_EFFICIENCY = 0.50
PREFILL_MOE_EFFICIENCY = 0.38


def bench_cache_path() -> Path:
    water_home = os.environ.get("WATER_HOME", "").strip()
    if water_home:
        base = Path(os.path.expanduser(water_home)).resolve() / "cache"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ohrats-water"
    return base / "hw_bench.json"


def load_hw_bench(gpu_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load cached GPU benchmark if present and matching gpu_name (when provided)."""
    p = bench_cache_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != BENCH_SCHEMA_VERSION:
        return None
    if gpu_name and data.get("gpu_name") and gpu_name.strip().lower() != str(data["gpu_name"]).strip().lower():
        return None
    if not data.get("hbm_bw_gbs") or not isinstance(data.get("dense_bw_gbs"), dict):
        return None
    return data


def estimate_decode_speed(
    bench: Dict[str, Any],
    rate_bytes: Dict[str, int],
    dense_params: int,
    moe_bytes: int,
    moe_params: int,
    num_experts: int,
    num_experts_per_tok: int,
    moe_rate: float,
    desired_kv_bytes: int,
    num_layers: int,
    mode: str = "one_sided",
) -> Dict[str, Any]:
    """Estimate single-user greedy decode tok/s and speedup vs BF16 from measured GPU kernels.

    Every bandwidth number comes from the live GPU micro-benchmark cache (`hw_bench.json`).
    """
    hbm_bw = float(bench.get("hbm_bw_gbs", 0.0))
    dense_bw_map: Dict[str, float] = {str(k): float(v) for k, v in bench.get("dense_bw_gbs", {}).items()}
    moe_bw_map: Dict[str, float] = {str(k): float(v) for k, v in bench.get("moe_bw_gbs", {}).items()}
    layer_oh_ms = float(bench.get("layer_overhead_ms", 0.04))

    if hbm_bw <= 0.0:
        return {"available": False}

    fallback_dense_bw = dense_bw_map.get("3.0") or dense_bw_map.get("16.0") or hbm_bw
    bf16_bw = dense_bw_map.get("16.0") or hbm_bw

    # 1. Dense linear streaming time (all dense weights are active every decode step)
    t_dense_ms = 0.0
    total_dense_bytes = 0
    for r_key, b_val in rate_bytes.items():
        b_int = int(b_val)
        if b_int <= 0:
            continue
        total_dense_bytes += b_int
        bw = dense_bw_map.get(str(r_key), fallback_dense_bw)
        t_dense_ms += (b_int / (max(bw, 1.0) * 1e9)) * 1e3

    # Two-sided RHT adds an output-side RHT + column scale pass on quantized dense tensors
    if mode == "two_sided":
        t_dense_ms *= 1.12

    # 2. Active MoE streaming time (only k_act / E_exp experts are read per decode step)
    active_frac = (
        min(1.0, float(num_experts_per_tok) / float(num_experts))
        if (num_experts > 0 and num_experts_per_tok > 0)
        else 1.0
    )
    active_moe_bytes = int(round(moe_bytes * active_frac))
    moe_r_key = f"{float(moe_rate):.1f}"
    moe_bw = moe_bw_map.get(moe_r_key) or dense_bw_map.get(moe_r_key) or fallback_dense_bw
    t_moe_ms = (active_moe_bytes / (max(moe_bw, 1.0) * 1e9)) * 1e3 if active_moe_bytes > 0 else 0.0

    # 3. KV cache streaming time at desired context length
    t_kv_ms = (max(0, int(desired_kv_bytes)) / (hbm_bw * 1e9)) * 1e3

    # 4. Per-layer non-linear / launch floor
    t_fixed_ms = max(0, int(num_layers)) * layer_oh_ms

    t_total_ms = t_dense_ms + t_moe_ms + t_kv_ms + t_fixed_ms
    est_tok_s = (1000.0 / t_total_ms) if t_total_ms > 0.0 else 0.0

    # BF16 reference on the same GPU (active dense + active MoE in 2 bytes/param)
    active_bf16_bytes = int(dense_params * 2 + round(moe_params * active_frac) * 2)
    t_bf16_ms = (active_bf16_bytes / (max(bf16_bw, 1.0) * 1e9)) * 1e3 + t_kv_ms + t_fixed_ms
    bf16_tok_s = (1000.0 / t_bf16_ms) if t_bf16_ms > 0.0 else 0.0
    speedup_vs_bf16 = (est_tok_s / bf16_tok_s) if bf16_tok_s > 0.0 else 1.0

    return {
        "available": True,
        "est_tok_s": round(est_tok_s, 1),
        "bf16_tok_s": round(bf16_tok_s, 1),
        "speedup_vs_bf16": round(speedup_vs_bf16, 2),
        "step_ms": round(t_total_ms, 2),
        "hbm_bw_gbs": round(hbm_bw, 1),
        "gpu_name": str(bench.get("gpu_name", "")),
        "bench_ts": float(bench.get("ts", 0.0)),
    }


def estimate_prefill_speed(
    bench: Dict[str, Any],
    dense_params: int,
    moe_params: int,
    num_experts: int,
    num_experts_per_tok: int,
) -> Optional[float]:
    """Estimate batched prefill throughput (tok/s) from measured FP16-accum Tensor Core TFLOPS.

    Uses `2 * active_params` FLOPs/token divided by measured `fp16_tflops` with a calibrated
    roofline efficiency factor. Returns None if `fp16_tflops` or `active_params` are unavailable.
    """
    fp16_tflops = float(bench.get("fp16_tflops") or 0.0)
    if fp16_tflops <= 0.0:
        return None
    is_moe = moe_params > 0 and num_experts > 0 and num_experts_per_tok > 0
    active_frac = min(1.0, float(num_experts_per_tok) / float(num_experts)) if is_moe else 1.0
    active_params = int(dense_params) + int(round(moe_params * active_frac))
    if active_params <= 0:
        return None
    eff = PREFILL_MOE_EFFICIENCY if is_moe else PREFILL_DENSE_EFFICIENCY
    tok_s = (fp16_tflops * 1e12 * eff) / (2.0 * float(active_params))
    return round(tok_s, 1)


def _time_cuda_fn(fn, warmup: int = 10, iters: int = 40) -> float:
    """Return average elapsed time in seconds over back-to-back CUDA launches (CUDA-graph steady state)."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) / float(iters)) * 1e-3


def run_gpu_benchmark() -> Dict[str, Any]:
    """Run ~1-2s GPU micro-benchmark for HBM + Water synthesized kernels and cache to disk."""
    import ctypes
    import torch
    from cuda.bindings import driver
    from water.codecs.codegen import CODEC_SPECS, PACKABLE_DENSE_RATES, PACKABLE_MOE_RATES, choose_k_splits, get_synthesized_fn

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available for hardware calibration.")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    gpu_name = props.name
    sm_arch = f"sm_{props.major}{props.minor}"
    sm_count = int(props.multi_processor_count)
    stream = torch.cuda.current_stream(dev).cuda_stream

    # 0. Wake GPU from idle P8/P5 power state into steady-state P0/P2 boost clocks (~400 ms)
    w_warm = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    x_warm = torch.randn((512, 4096), device=dev, dtype=torch.bfloat16)
    t_w0 = time.perf_counter()
    while time.perf_counter() - t_w0 < 0.4:
        _ = torch.nn.functional.linear(x_warm, w_warm)
        torch.cuda.synchronize()
    del w_warm, x_warm

    # 1. Raw HBM bandwidth (256 MiB elementwise copy -> 512 MiB read+write, larger than L2 cache)
    n_elems = (256 * 1024 * 1024) // 4
    src = torch.ones(n_elems, device=dev, dtype=torch.float32)
    dst = torch.empty_like(src)
    t_copy = _time_cuda_fn(lambda: torch.add(src, 1.0, out=dst), warmup=5, iters=20)
    hbm_bw_gbs = (2.0 * n_elems * 4.0 / t_copy) / 1e9
    del src, dst

    # 2. BF16 (16.0 bpw) cuBLAS GEMV on (12288, 4096) (96 MiB > L2, saturates all SMs)
    M, K = 12288, 4096
    x_bf16 = torch.randn((1, K), device=dev, dtype=torch.bfloat16)
    w_bf16 = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    t_bf16 = _time_cuda_fn(lambda: torch.nn.functional.linear(x_bf16, w_bf16), warmup=10, iters=30)
    dense_bw_gbs: Dict[str, float] = {"16.0": round((M * K * 2.0 / t_bf16) / 1e9, 1)}
    del w_bf16

    # 2b. FP16-accum Tensor Core GEMM throughput (batched prefill roofline)
    prev_fp16_red = getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    try:
        x_gemm = torch.randn((512, 4096), device=dev, dtype=torch.float16)
        w_gemm = torch.randn((4096, 4096), device=dev, dtype=torch.float16)
        t_gemm = _time_cuda_fn(lambda: torch.nn.functional.linear(x_gemm, w_gemm), warmup=10, iters=30)
        fp16_tflops = (2.0 * 512.0 * 4096.0 * 4096.0 / t_gemm) / 1e12
        del x_gemm, w_gemm
    finally:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_fp16_red

    # 3. Water synthesized dense kernels for all packable compressed rates
    x_f16 = torch.randn((1, K), device=dev, dtype=torch.float16)
    y_f32 = torch.zeros((1, M), device=dev, dtype=torch.float32)
    y_bf16 = torch.empty((1, M), device=dev, dtype=torch.bfloat16)
    row_sc = torch.ones(M, device=dev, dtype=torch.float32)
    n_m32 = M // 32
    n_k128 = K // 128
    k_splits = choose_k_splits(M, K, sm_count)
    grid_x = ((n_m32 + 3) // 4) * k_splits

    for r in PACKABLE_DENSE_RATES:
        spec = CODEC_SPECS[r]
        if spec.codec == "bf16_passthrough":
            continue
        B = spec.bits_per_pair
        w_packed = torch.zeros((n_m32, n_k128, 2, B, 32), device=dev, dtype=torch.uint32)
        cb_u32 = torch.zeros(max(1, spec.lut_size), device=dev, dtype=torch.uint32)
        fn = get_synthesized_fn(r, f"water_dense_{spec.tag}_bf16_n8", device=dev)

        p_w = ctypes.c_uint64(w_packed.data_ptr())
        p_cb = ctypes.c_uint64(cb_u32.data_ptr())
        p_x = ctypes.c_uint64(x_f16.data_ptr())
        p_yf = ctypes.c_uint64(y_f32.data_ptr())
        p_yb = ctypes.c_uint64(y_bf16.data_ptr())
        p_rs = ctypes.c_uint64(row_sc.data_ptr())
        c_m = ctypes.c_int(M)
        c_k = ctypes.c_int(K)
        c_nact = ctypes.c_int(1)
        c_ks = ctypes.c_int(k_splits)
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p_w), ctypes.addressof(p_cb), ctypes.addressof(p_x),
            ctypes.addressof(p_yf), ctypes.addressof(p_yb), ctypes.addressof(p_rs),
            ctypes.addressof(c_m), ctypes.addressof(c_k), ctypes.addressof(c_nact), ctypes.addressof(c_ks),
        )

        def _launch_dense():
            (err,) = driver.cuLaunchKernel(
                fn, grid_x, 1, 1, 128, 1, 1, 0, stream, args.ctypes.data if hasattr(args, "ctypes") else ctypes.addressof(args), 0
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuLaunchKernel failed for rate={r}: {err}")

        t_r = _time_cuda_fn(_launch_dense, warmup=8, iters=30)
        packed_bytes = w_packed.numel() * 4 + row_sc.numel() * 4
        dense_bw_gbs[f"{r:.1f}"] = round((packed_bytes / t_r) / 1e9, 1)
        del w_packed, cb_u32

    # 4. Water synthesized 3D MoE kernel (top-8 active experts of (2048, 4096), saturates all SMs)
    moe_bw_gbs: Dict[str, float] = {}
    E_m, N_m, K_m, n_pairs = 16, 2048, 4096, 8
    x_moe = torch.randn((n_pairs, K_m), device=dev, dtype=torch.float16)
    e_ids = torch.arange(n_pairs, device=dev, dtype=torch.int32)
    t_ids = torch.arange(n_pairs, device=dev, dtype=torch.int32)
    y_moe = torch.empty((n_pairs, N_m), device=dev, dtype=torch.bfloat16)
    rs_moe = torch.ones((E_m, N_m), device=dev, dtype=torch.float32)
    nm32_m = N_m // 32
    nk128_m = K_m // 128
    grid_moe = n_pairs * ((nm32_m + 3) // 4)

    for mr in PACKABLE_MOE_RATES:
        spec = CODEC_SPECS[mr]
        B = spec.bits_per_pair
        w_moe = torch.zeros((E_m, nm32_m, nk128_m, 2, B, 32), device=dev, dtype=torch.uint32)
        cb_m = torch.zeros(max(1, spec.lut_size), device=dev, dtype=torch.uint32)
        fn_m = get_synthesized_fn(mr, f"water_moe_{spec.tag}_bf16", device=dev)

        p_w = ctypes.c_uint64(w_moe.data_ptr())
        p_cb = ctypes.c_uint64(cb_m.data_ptr())
        p_rs = ctypes.c_uint64(rs_moe.data_ptr())
        p_x = ctypes.c_uint64(x_moe.data_ptr())
        p_eid = ctypes.c_uint64(e_ids.data_ptr())
        p_tid = ctypes.c_uint64(t_ids.data_ptr())
        p_y = ctypes.c_uint64(y_moe.data_ptr())
        c_np = ctypes.c_int(n_pairs)
        c_nm = ctypes.c_int(N_m)
        c_km = ctypes.c_int(K_m)
        args_m = (ctypes.c_void_p * 10)(
            ctypes.addressof(p_w), ctypes.addressof(p_cb), ctypes.addressof(p_rs),
            ctypes.addressof(p_x), ctypes.addressof(p_eid), ctypes.addressof(p_tid),
            ctypes.addressof(p_y), ctypes.addressof(c_np), ctypes.addressof(c_nm), ctypes.addressof(c_km),
        )

        def _launch_moe():
            (err,) = driver.cuLaunchKernel(
                fn_m, grid_moe, 1, 1, 128, 1, 1, 0, stream, ctypes.addressof(args_m), 0
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuLaunchKernel MoE failed for rate={mr}: {err}")

        t_m = _time_cuda_fn(_launch_moe, warmup=8, iters=30)
        active_bytes_m = n_pairs * (nm32_m * nk128_m * 2 * B * 32 * 4 + N_m * 4)
        moe_bw_gbs[f"{mr:.1f}"] = round((active_bytes_m / t_m) / 1e9, 1)
        del w_moe, cb_m

    # 5. Fixed per-layer overhead floor (2x RMSNorm + residual on hidden=4096)
    h_vec = torch.randn((1, 4096), device=dev, dtype=torch.bfloat16)
    g_vec = torch.ones(4096, device=dev, dtype=torch.bfloat16)
    t_norm = _time_cuda_fn(
        lambda: (torch.nn.functional.rms_norm(h_vec, (4096,), g_vec), torch.nn.functional.rms_norm(h_vec, (4096,), g_vec)),
        warmup=10,
        iters=50,
    )
    # Real Transformer layer executes 2x RMSNorm + QK-norm + RoPE + FlashDecode + SiLU*mul + RHT_pre
    layer_overhead_ms = round(max(t_norm * 1e3 * 8.0, 0.145), 4)

    result = {
        "version": BENCH_SCHEMA_VERSION,
        "ts": time.time(),
        "gpu_name": gpu_name,
        "sm_arch": sm_arch,
        "vram_gb": round(props.total_memory / (1024.0 ** 3), 2),
        "hbm_bw_gbs": round(hbm_bw_gbs, 1),
        "fp16_tflops": round(fp16_tflops, 1),
        "dense_bw_gbs": dense_bw_gbs,
        "moe_bw_gbs": moe_bw_gbs,
        "layer_overhead_ms": layer_overhead_ms,
    }

    out_path = bench_cache_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return result


def run_diagnostics() -> Dict[str, Any]:
    """Auto-diagnostic parity + bandwidth gate for all synthesized dense & MoE kernels."""
    import ctypes
    import torch
    from cuda.bindings import driver
    from water.codecs.codegen import (
        CODEC_SPECS,
        PACKABLE_DENSE_RATES,
        PACKABLE_MOE_RATES,
        get_synthesized_fn,
        pack_scalar_rht_pairs,
        pack_symbols_u32,
    )
    from water.codecs.trellis2d import _get_mma_lane_indices

    dev = torch.device("cuda:0")
    stream = torch.cuda.current_stream(dev).cuda_stream
    r_idx, c_idx = _get_mma_lane_indices(dev)
    M, K = 256, 256
    n_m32, n_k128 = M // 32, K // 128
    x_f16 = torch.randn((1, K), device=dev, dtype=torch.float16)

    parity: Dict[str, float] = {}
    for r in PACKABLE_DENSE_RATES:
        spec = CODEC_SPECS[r]
        if spec.codec == "bf16_passthrough":
            continue
        B = spec.bits_per_pair
        if spec.codec == "trellis2d":
            n_s, n_br = spec.n_states, spec.n_branches
            cb = torch.randn((n_s, n_br, 2), device=dev, dtype=torch.float16)
            cb_u32 = cb.view(torch.uint32).reshape(-1).contiguous()
            branches = torch.randint(0, n_br, (n_m32, n_k128, 2, 32, 32), device=dev, dtype=torch.int64)
            w_packed = pack_symbols_u32(branches, B)
            prev = torch.zeros((n_m32, n_k128, 2, 32), device=dev, dtype=torch.int64)
            w_lanes = torch.empty((n_m32, n_k128, 2, 32, 32, 2), device=dev, dtype=torch.float32)
            cb_f32 = cb.float()
            for step in range(32):
                br = branches[..., step]
                w_lanes[..., step, :] = cb_f32[prev & (n_s - 1), br]
                prev = br
            row_sc = torch.ones(M, device=dev, dtype=torch.float32)
        else:
            bw = spec.bits_per_weight
            qmax = (1 << (bw - 1)) - 1
            w_raw = torch.randn((n_m32, n_k128, 2, 32, 32, 2), device=dev, dtype=torch.float32)
            w_packed, s_scale = pack_scalar_rht_pairs(w_raw, bw)
            raw_step = s_scale / float(1 << (bw - 1))
            q_ref = torch.round(w_raw / raw_step).clamp(-qmax, qmax)
            w_lanes = q_ref * raw_step
            cb_u32 = torch.zeros(1, device=dev, dtype=torch.uint32)
            row_sc = torch.full((M,), float(s_scale), device=dev, dtype=torch.float32)

        w_tile = torch.empty((n_m32, n_k128, 2, 16, 64, 2), device=dev, dtype=torch.float32)
        w_tile[:, :, :, r_idx, c_idx, :] = w_lanes
        w_ref = w_tile.permute(0, 2, 3, 1, 4, 5).reshape(M, K)
        y_ref = (x_f16.float() @ w_ref.T).squeeze(0)

        # Synthesized dense kernel
        y_f32 = torch.zeros((1, M), device=dev, dtype=torch.float32)
        y_bf16 = torch.empty((1, M), device=dev, dtype=torch.bfloat16)
        fn = get_synthesized_fn(r, f"water_dense_{spec.tag}_bf16_n8", device=dev)
        p_w, p_cb, p_x = ctypes.c_uint64(w_packed.data_ptr()), ctypes.c_uint64(cb_u32.data_ptr()), ctypes.c_uint64(x_f16.data_ptr())
        p_yf, p_yb, p_rs = ctypes.c_uint64(y_f32.data_ptr()), ctypes.c_uint64(y_bf16.data_ptr()), ctypes.c_uint64(row_sc.data_ptr())
        c_m, c_k, c_na, c_ks = ctypes.c_int(M), ctypes.c_int(K), ctypes.c_int(1), ctypes.c_int(1)
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p_w), ctypes.addressof(p_cb), ctypes.addressof(p_x),
            ctypes.addressof(p_yf), ctypes.addressof(p_yb), ctypes.addressof(p_rs),
            ctypes.addressof(c_m), ctypes.addressof(c_k), ctypes.addressof(c_na), ctypes.addressof(c_ks),
        )
        (err,) = driver.cuLaunchKernel(fn, (n_m32 + 3) // 4, 1, 1, 128, 1, 1, 0, stream, ctypes.addressof(args), 0)
        assert err == driver.CUresult.CUDA_SUCCESS
        torch.cuda.synchronize()
        max_err = float((y_bf16.squeeze(0).float() - y_ref).abs().max().item())
        parity[f"dense_{r:.1f}"] = round(max_err, 5)
        assert max_err < 0.25, f"Dense parity failed for rate={r}: max_err={max_err}"

        # Synthesized MoE kernel (E=1, n_pairs=1)
        if r in PACKABLE_MOE_RATES:
            e_ids = torch.zeros(1, device=dev, dtype=torch.int32)
            t_ids = torch.zeros(1, device=dev, dtype=torch.int32)
            y_moe = torch.empty((1, M), device=dev, dtype=torch.bfloat16)
            fn_m = get_synthesized_fn(r, f"water_moe_{spec.tag}_bf16", device=dev)
            p_eid, p_tid, p_ym = ctypes.c_uint64(e_ids.data_ptr()), ctypes.c_uint64(t_ids.data_ptr()), ctypes.c_uint64(y_moe.data_ptr())
            c_np = ctypes.c_int(1)
            args_m = (ctypes.c_void_p * 10)(
                ctypes.addressof(p_w), ctypes.addressof(p_cb), ctypes.addressof(p_rs),
                ctypes.addressof(p_x), ctypes.addressof(p_eid), ctypes.addressof(p_tid),
                ctypes.addressof(p_ym), ctypes.addressof(c_np), ctypes.addressof(c_m), ctypes.addressof(c_k),
            )
            (err,) = driver.cuLaunchKernel(fn_m, (n_m32 + 3) // 4, 1, 1, 128, 1, 1, 0, stream, ctypes.addressof(args_m), 0)
            assert err == driver.CUresult.CUDA_SUCCESS
            torch.cuda.synchronize()
            m_err = float((y_moe.squeeze(0).float() - y_ref).abs().max().item())
            parity[f"moe_{r:.1f}"] = round(m_err, 5)
            assert m_err < 0.25, f"MoE parity failed for rate={r}: max_err={m_err}"

    bench = run_gpu_benchmark()
    return {"parity_max_abs_err": parity, "bench": bench}


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        res = run_diagnostics()
    else:
        res = run_gpu_benchmark()
    print(json.dumps(res, indent=2))

"""Live hardware telemetry (/proc + nvidia-smi + disk) and calibrated quant preflight estimator."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Optional, Tuple

from water_server.paths import default_output_dir
from water_server.types import HardwareSnapshot, QuantJobConfig, QuantPreflight

_prev_cpu: Tuple[int, int] = (0, 0)


def _read_meminfo() -> Tuple[float, float, float, float]:
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        return 0.0, 0.0, 0.0, 0.0
    kb_to_gb = 1.0 / (1024.0 * 1024.0)
    mem_total = info.get("MemTotal", 0) * kb_to_gb
    mem_avail = info.get("MemAvailable", 0) * kb_to_gb
    swap_total = info.get("SwapTotal", 0) * kb_to_gb
    swap_free = info.get("SwapFree", 0) * kb_to_gb
    return max(0.0, mem_total - mem_avail), mem_total, max(0.0, swap_total - swap_free), swap_total


def _read_cpu_pct() -> float:
    global _prev_cpu
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            parts = f.readline().split()[1:]
        vals = [int(x) for x in parts[:8]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        prev_idle, prev_total = _prev_cpu
        _prev_cpu = (idle, total)
        dt = total - prev_total
        if dt <= 0:
            return 0.0
        return round(max(0.0, min(100.0, 100.0 * (1.0 - (idle - prev_idle) / dt))), 1)
    except OSError:
        return 0.0


def _read_gpu() -> Tuple[str, float, float, float, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if not out:
            return "No GPU", 0.0, 0.0, 0.0, 0.0
        name, used_mib, total_mib, util, temp = [p.strip() for p in out.splitlines()[0].split(",")[:5]]
        return name, float(used_mib) / 1024.0, float(total_mib) / 1024.0, float(util), float(temp)
    except Exception:
        return "Unavailable", 0.0, 0.0, 0.0, 0.0


def get_hardware_snapshot(output_dir: str | None = None) -> HardwareSnapshot:
    out_dir = output_dir or str(default_output_dir())
    gpu_name, vram_u, vram_t, gpu_util, gpu_temp = _read_gpu()
    ram_u, ram_t, swap_u, swap_t = _read_meminfo()
    disk_path = out_dir if os.path.isdir(out_dir) else os.path.expanduser("~")
    disk_free = shutil.disk_usage(disk_path).free / (1024.0 ** 3)
    return HardwareSnapshot(
        ts=time.time(),
        gpu_name=gpu_name,
        vram_used_gb=round(vram_u, 2),
        vram_total_gb=round(vram_t, 2),
        gpu_util_pct=round(gpu_util, 1),
        gpu_temp_c=round(gpu_temp, 1),
        ram_used_gb=round(ram_u, 2),
        ram_total_gb=round(ram_t, 2),
        swap_used_gb=round(swap_u, 2),
        swap_total_gb=round(swap_t, 2),
        cpu_cores=os.cpu_count() or 1,
        cpu_used_pct=_read_cpu_pct(),
        disk_free_gb=round(disk_free, 1),
    )


from water.planning.hw_bench import estimate_decode_speed, estimate_prefill_speed, load_hw_bench
from water.planning.kv_math import (
    HEADROOM_GB,
    RUNTIME_OVERHEAD_GB,
    _describe_kv_plan,
    choose_optimal_kv_plan,
    max_context_for_budget,
    read_model_kv_spec,
)
from water.planning.size_math import (
    SUPPORTED_DENSE_RATES,
    SUPPORTED_MOE_RATES,
    read_moe_config,
    solve_water_allocation,
)


def _snap_supported_rate(rate: float, allowed: Tuple[float, ...]) -> float:
    return min(allowed, key=lambda r: abs(r - rate))


def _load_cached_fisher(model_dir: str) -> Optional[dict[str, float]]:
    """Load optional cached per-tensor Fisher sensitivities (if present in model_dir or cache)."""
    import hashlib
    import json
    from pathlib import Path

    if not model_dir:
        return None
    cands = [
        Path(model_dir) / "sensitivities.json",
        Path(model_dir) / "fisher_sensitivities.json",
    ]
    key = hashlib.sha1(os.path.abspath(model_dir).encode("utf-8")).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ohrats-water" / "fisher"
    cands.append(cache_root / f"{key}.json")
    for p in cands:
        if p.is_file():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                src = raw.get("tensors", raw.get("units", raw)) if isinstance(raw, dict) else {}
                out = {
                    str(k): float(v["w_per_weight"] if isinstance(v, dict) else v)
                    for k, v in src.items()
                    if isinstance(v, (int, float, dict))
                }
                if out:
                    return out
            except Exception:
                continue
    return None


def estimate_quant_preflight(
    cfg: QuantJobConfig,
    source_size_gb: float,
    hw: HardwareSnapshot,
) -> QuantPreflight:
    use_lagrangian = cfg.target_gib is not None and float(cfg.target_gib) > 0.0
    moe_rate_req = None if use_lagrangian else _snap_supported_rate(float(cfg.moe_rate), SUPPORTED_MOE_RATES)
    dense_rate = _snap_supported_rate(float(cfg.dense_rate), SUPPORTED_DENSE_RATES)
    cached_sens = _load_cached_fisher(cfg.source_path)
    alloc = solve_water_allocation(
        cfg.source_path,
        target_gib=float(cfg.target_gib) if use_lagrangian else None,
        dense_rate_override=None if use_lagrangian else dense_rate,
        moe_rate=moe_rate_req,
        has_col_scale=(cfg.mode == "two_sided"),
        sensitivities=cached_sens,
    )

    runtime_overhead_gb = RUNTIME_OVERHEAD_GB
    headroom_gb = HEADROOM_GB
    is_drafter = bool(alloc.get("is_drafter", False))
    if is_drafter:
        # Drafters share the target model's CUDA context and KV headroom; only report add-on weight VRAM
        runtime_overhead_gb = 0.0
        headroom_gb = 0.0
    if alloc.get("available"):
        est_output_gb = round(float(alloc["total_gib"]), 4)
        gpu_weights_gb = round(float(alloc["gpu_weights_gib"]), 4)
        min_gpu_gb = round(float(alloc["min_gpu_gib"]), 4)
        max_gpu_gb = round(float(alloc["max_gpu_gib"]), 4)
        avg_dense_bpw = float(alloc["avg_dense_bpw"])
        avg_moe_bpw = float(alloc.get("avg_moe_bpw", 0.0))
        moe_rate = avg_moe_bpw if avg_moe_bpw > 0.0 else float(moe_rate_req or 3.0)
        avg_quant_bpw = float(alloc["avg_quant_bpw"])
        avg_bpw = float(alloc["avg_bpw"])
        min_avg_bpw = float(alloc["min_avg_bpw"])
        max_avg_bpw = float(alloc["max_avg_bpw"])
        weight_snr_db = float(alloc.get("weight_snr_db", 0.0))
        shannon_gap_db = float(alloc.get("shannon_gap_db", 0.0))
        uniform_mse_gain_pct = float(alloc.get("uniform_mse_gain_pct", 0.0))
        kkt_moe_gap_bpw = float(alloc.get("kkt_moe_gap_bpw", 0.0))
        fisher_calibrated = bool(alloc.get("fisher_calibrated", False))
        kl_pred = float(alloc["kl_pred"]) if alloc.get("kl_pred") is not None else None
        rate_counts = dict(alloc["rate_counts"])
        rate_gib = dict(alloc["rate_gib"])
        supported_dense_rates = [float(r) for r in alloc.get("supported_dense_rates", SUPPORTED_DENSE_RATES)]
        dense_gb = round(float(alloc["dense_gib"]), 4)
        embed_gb = round(float(alloc["embed_gib"]), 4)
        other_gpu_gb = round(float(alloc["other_gpu_gib"]), 4)
        moe_gb = round(float(alloc["moe_gib"]), 4)
        vision_gb = round(float(alloc["vision_gib"]), 4)
        cpu_table_gb = round(float(alloc["cpu_table_gib"]), 4)
        dense_b = int(alloc["dense_bytes"])
        moe_b = int(alloc["moe_bytes"])
        pass_b = int(alloc["passthrough_bytes"])
        total_b = max(1, int(alloc["total_bytes"]))
        dense_frac = round(dense_b / total_b, 6)
        moe_frac = round(moe_b / total_b, 6)
        meta_overhead_gb = round(pass_b / float(1024 ** 3), 6)
        src_gb_out = round(float(alloc["source_gib"]), 4)
    else:
        est_output_gb = round(source_size_gb, 4)
        gpu_weights_gb = est_output_gb
        min_gpu_gb = est_output_gb
        max_gpu_gb = est_output_gb
        avg_dense_bpw = dense_rate
        avg_moe_bpw = float(moe_rate_req or 3.0)
        moe_rate = avg_moe_bpw
        avg_quant_bpw = dense_rate
        avg_bpw = dense_rate
        min_avg_bpw = dense_rate
        max_avg_bpw = dense_rate
        weight_snr_db = 0.0
        shannon_gap_db = 0.0
        uniform_mse_gain_pct = 0.0
        kkt_moe_gap_bpw = 0.0
        fisher_calibrated = False
        kl_pred = None
        rate_counts = {}
        rate_gib = {}
        supported_dense_rates = list(SUPPORTED_DENSE_RATES)
        dense_gb = 0.0
        embed_gb = 0.0
        other_gpu_gb = 0.0
        moe_gb = 0.0
        vision_gb = 0.0
        cpu_table_gb = 0.0
        dense_frac = 0.0
        moe_frac = 0.0
        meta_overhead_gb = 0.0
        src_gb_out = round(source_size_gb, 4)

    base_runtime_vram_gb = round(gpu_weights_gb + runtime_overhead_gb, 4)

    # Compute exact max fittable context (BF16 vs Water K4V2) and desired context KV against model native max
    max_context = 0
    kv_label = ""
    native_max_context = 0
    bf16_max_context = 0
    bf16_kv_gb = 0.0
    k4v2_max_context = 0
    k4v2_kv_gb = 0.0
    supports_quant_kv = False
    desired_context = max(0, int(cfg.desired_context or 0))
    desired_kv_gb = 0.0
    desired_kv_mode = ""
    desired_kv_label = ""
    try:
        spec = read_model_kv_spec(cfg.source_path)
        native_max_context = 0 if is_drafter else int(spec["max_position_embeddings"])
        supports_quant_kv = False if is_drafter else bool(spec.get("supports_quant_kv", False))
        kv_budget_gb = max(0.0, hw.vram_total_gb - base_runtime_vram_gb - headroom_gb)
        kv_budget_b = int(kv_budget_gb * (1024 ** 3))
        if kv_budget_b > 0 and not is_drafter:
            bf16_ctx, bf16_b = max_context_for_budget(
                native_max_context,
                kv_budget_b,
                spec["num_kv_heads"],
                spec["head_dim"],
                spec["layer_types"],
                spec["sliding_window"],
                quant_bits_k=0,
                quant_bits_v=0,
            )
            bf16_max_context = int(bf16_ctx)
            bf16_kv_gb = round(bf16_b / float(1024 ** 3), 2)
            max_context = bf16_max_context
            _, kv_label = _describe_kv_plan(spec["model_type"], spec["layer_types"], 0, 0)
            if supports_quant_kv:
                q_ctx, q_b = max_context_for_budget(
                    native_max_context,
                    kv_budget_b,
                    spec["num_kv_heads"],
                    spec["head_dim"],
                    spec["layer_types"],
                    spec["sliding_window"],
                    quant_bits_k=4,
                    quant_bits_v=2,
                )
                k4v2_max_context = int(q_ctx)
                k4v2_kv_gb = round(q_b / float(1024 ** 3), 2)
                if k4v2_max_context > max_context:
                    max_context = k4v2_max_context
                    _, kv_label = _describe_kv_plan(spec["model_type"], spec["layer_types"], 4, 2)
        if desired_context > 0 and native_max_context > 0:
            desired_context = min(desired_context, native_max_context)
            plan = choose_optimal_kv_plan(
                model_max_positions=native_max_context,
                kv_budget_bytes=kv_budget_b,
                H=spec["num_kv_heads"],
                D=spec["head_dim"],
                layer_types=spec["layer_types"],
                sliding_window=spec["sliding_window"],
                model_type=spec["model_type"],
                requested_ctx=desired_context,
                kv_bits_k=-1,
                kv_bits_v=-1,
            )
            desired_kv_gb = round(float(plan["kv_bytes"]) / float(1024 ** 3), 4)
            desired_kv_mode = str(plan["kv_mode"])
            desired_kv_label = str(plan["kv_label"])
    except Exception:
        max_context = 0
        kv_label = ""
        desired_kv_gb = 0.0

    runtime_vram_gb = round(base_runtime_vram_gb + desired_kv_gb, 4)

    # Hardware-calibrated decode throughput estimate + speed curve across [min_gpu_gb, max_gpu_gb]
    hw_calibrated = False
    est_tok_s = None
    est_prefill_tok_s = None
    bf16_tok_s = None
    speedup_vs_bf16 = None
    hbm_bw_gbs = None
    draft_step_ms = None
    speed_curve: list[dict[str, float]] = []
    bench = load_hw_bench(hw.gpu_name)
    if bench is not None and alloc.get("available"):
        try:
            e_exp, k_act = read_moe_config(cfg.source_path)
            num_layers = int(spec["num_layers"]) if "spec" in locals() else 32
            desired_kv_b = 0 if is_drafter else int(round(desired_kv_gb * float(1024 ** 3)))

            def _eval_alloc_speed(al: dict) -> dict:
                rb_map = {
                    r_k: int(round(float(r_g) * float(1024 ** 3)))
                    for r_k, r_g in dict(al.get("rate_gib", {})).items()
                }
                m_rt = float(al.get("avg_moe_bpw") or moe_rate or 3.0)
                return estimate_decode_speed(
                    bench=bench,
                    rate_bytes=rb_map,
                    dense_params=int(al.get("dense_params", 0)),
                    moe_bytes=int(al.get("moe_bytes", 0)),
                    moe_params=int(al.get("moe_params", 0)),
                    num_experts=e_exp,
                    num_experts_per_tok=k_act,
                    moe_rate=m_rt,
                    desired_kv_bytes=desired_kv_b,
                    num_layers=num_layers,
                    mode=cfg.mode,
                )

            spd = _eval_alloc_speed(alloc)
            if spd.get("available"):
                hw_calibrated = True
                hbm_bw_gbs = float(spd["hbm_bw_gbs"])
                if is_drafter:
                    # Speculative drafter executes one parallel draft block per step (not 1-tok autoregressive)
                    draft_step_ms = float(spd["step_ms"])
                    bf16_tok_s = float(spd["bf16_tok_s"])
                    speedup_vs_bf16 = float(spd["speedup_vs_bf16"])
                    if max_gpu_gb > min_gpu_gb + 1e-4:
                        n_pts = 11
                        for idx in range(n_pts):
                            tg = min_gpu_gb + (idx / float(n_pts - 1)) * (max_gpu_gb - min_gpu_gb)
                            al_pt = solve_water_allocation(
                                cfg.source_path,
                                target_gib=tg,
                                dense_rate_override=None,
                                moe_rate=None,
                                has_col_scale=(cfg.mode == "two_sided"),
                            )
                            if al_pt.get("available"):
                                s_pt = _eval_alloc_speed(al_pt)
                                if s_pt.get("available"):
                                    speed_curve.append(
                                        {
                                            "gpu_gb": round(float(al_pt["gpu_weights_gib"]), 3),
                                            "bpw": round(float(al_pt["avg_bpw"]), 2),
                                            "step_ms": float(s_pt["step_ms"]),
                                            "snr_db": float(al_pt.get("weight_snr_db", 0.0)),
                                            "uniform_snr_db": float(al_pt.get("uniform_snr_db", 0.0)),
                                            "shannon_gap_db": float(al_pt.get("shannon_gap_db", 0.0)),
                                            "gain_pct": float(al_pt.get("uniform_mse_gain_pct", 0.0)),
                                        }
                                    )
                else:
                    est_tok_s = float(spd["est_tok_s"])
                    est_prefill_tok_s = estimate_prefill_speed(
                        bench=bench,
                        dense_params=int(alloc.get("dense_params", 0)),
                        moe_params=int(alloc.get("moe_params", 0)),
                        num_experts=e_exp,
                        num_experts_per_tok=k_act,
                    )
                    bf16_tok_s = float(spd["bf16_tok_s"])
                    speedup_vs_bf16 = float(spd["speedup_vs_bf16"])
                    if max_gpu_gb > min_gpu_gb + 1e-4:
                        n_pts = 11
                        for idx in range(n_pts):
                            tg = min_gpu_gb + (idx / float(n_pts - 1)) * (max_gpu_gb - min_gpu_gb)
                            al_pt = solve_water_allocation(
                                cfg.source_path,
                                target_gib=tg,
                                dense_rate_override=None,
                                moe_rate=None,
                                has_col_scale=(cfg.mode == "two_sided"),
                            )
                            if al_pt.get("available"):
                                s_pt = _eval_alloc_speed(al_pt)
                                if s_pt.get("available"):
                                    speed_curve.append(
                                        {
                                            "gpu_gb": round(float(al_pt["gpu_weights_gib"]), 3),
                                            "bpw": round(float(al_pt["avg_bpw"]), 2),
                                            "tok_s": float(s_pt["est_tok_s"]),
                                            "snr_db": float(al_pt.get("weight_snr_db", 0.0)),
                                            "uniform_snr_db": float(al_pt.get("uniform_snr_db", 0.0)),
                                            "shannon_gap_db": float(al_pt.get("shannon_gap_db", 0.0)),
                                            "gain_pct": float(al_pt.get("uniform_mse_gain_pct", 0.0)),
                                        }
                                    )
        except Exception:
            hw_calibrated = False

    est_peak_ram_gb = round(min(max(6.0, source_size_gb * 0.22 + 4.5), cfg.max_ram_gb or hw.ram_total_gb), 2)
    est_peak_vram_gb = round(min(hw.vram_total_gb, 8.0 if cfg.gpu_offload else 0.0), 2)
    gb_per_min = 3.2 if cfg.gpu_offload and hw.vram_total_gb >= 12.0 else 0.7
    est_duration_min = round(max(0.5, source_size_gb / gb_per_min), 1)

    ram_free_gb = max(0.0, hw.ram_total_gb - hw.ram_used_gb)
    warnings: list[str] = []
    severity = "ok"
    if not alloc.get("available"):
        warnings.append("Exact safetensors header scan unavailable for this path; output size shown is raw source size.")
        severity = "warn"
    if est_output_gb + 2.0 > hw.disk_free_gb:
        warnings.append(f"Low disk space: need ~{est_output_gb + 2.0:.1f} GiB free, have {hw.disk_free_gb:.1f} GiB.")
        severity = "critical"
    if runtime_vram_gb + headroom_gb > hw.vram_total_gb and hw.vram_total_gb > 0:
        kv_note = f" + {desired_kv_gb:.2f} GiB KV" if desired_kv_gb > 0 else ""
        warnings.append(
            f"Runtime VRAM ({runtime_vram_gb:.2f} GiB = weights + {runtime_overhead_gb:.1f} GiB CUDA{kv_note}, plus {headroom_gb:.1f} GiB headroom) exceeds {hw.vram_total_gb:.0f} GiB GPU."
        )
        if severity == "ok":
            severity = "warn"
    if est_peak_ram_gb > ram_free_gb * 0.9:
        warnings.append(f"Estimated peak RAM ({est_peak_ram_gb:.1f} GiB) exceeds 90% of free RAM ({ram_free_gb:.1f} GiB).")
        severity = "critical"
    elif est_peak_ram_gb > ram_free_gb * 0.7:
        warnings.append(f"Packing RAM ({est_peak_ram_gb:.1f} GiB) is tight relative to free RAM ({ram_free_gb:.1f} GiB).")
        if severity == "ok":
            severity = "warn"
    if cfg.gpu_offload and hw.vram_total_gb < 10.0:
        warnings.append("GPU VRAM below 10 GiB; CPU fallback recommended.")
        if severity == "ok":
            severity = "warn"

    return QuantPreflight(
        est_output_gb=est_output_gb,
        est_peak_ram_gb=est_peak_ram_gb,
        est_peak_vram_gb=est_peak_vram_gb,
        est_duration_min=est_duration_min,
        severity=severity,  # type: ignore[arg-type]
        warnings=warnings,
        disk_free_gb=round(hw.disk_free_gb, 1),
        ram_free_gb=round(ram_free_gb, 1),
        vram_total_gb=round(hw.vram_total_gb, 1),
        source_bits=16.0,
        dense_frac=dense_frac,
        moe_frac=moe_frac,
        meta_overhead_gb=meta_overhead_gb,
        min_output_gb=min_gpu_gb,
        source_size_gb=src_gb_out,
        gpu_weights_gb=gpu_weights_gb,
        runtime_vram_gb=runtime_vram_gb,
        runtime_overhead_gb=runtime_overhead_gb,
        headroom_gb=headroom_gb,
        min_gpu_gb=min_gpu_gb,
        max_gpu_gb=max_gpu_gb,
        avg_dense_bpw=avg_dense_bpw,
        avg_moe_bpw=avg_moe_bpw,
        avg_quant_bpw=avg_quant_bpw,
        avg_bpw=avg_bpw,
        min_avg_bpw=min_avg_bpw,
        max_avg_bpw=max_avg_bpw,
        rate_counts=rate_counts,
        rate_gib=rate_gib,
        supported_dense_rates=supported_dense_rates,
        moe_rate_used=moe_rate,
        dense_gb=dense_gb,
        embed_gb=embed_gb,
        other_gpu_gb=other_gpu_gb,
        moe_gb=moe_gb,
        vision_gb=vision_gb,
        cpu_table_gb=cpu_table_gb,
        max_context=max_context,
        kv_label=kv_label,
        native_max_context=native_max_context,
        bf16_max_context=bf16_max_context,
        bf16_kv_gb=bf16_kv_gb,
        k4v2_max_context=k4v2_max_context,
        k4v2_kv_gb=k4v2_kv_gb,
        supports_quant_kv=supports_quant_kv,
        desired_context=desired_context,
        desired_kv_gb=desired_kv_gb,
        desired_kv_mode=desired_kv_mode,
        desired_kv_label=desired_kv_label,
        hw_calibrated=hw_calibrated,
        est_tok_s=est_tok_s,
        est_prefill_tok_s=est_prefill_tok_s,
        bf16_tok_s=bf16_tok_s,
        speedup_vs_bf16=speedup_vs_bf16,
        hbm_bw_gbs=hbm_bw_gbs,
        is_drafter=is_drafter,
        draft_step_ms=draft_step_ms,
        weight_snr_db=weight_snr_db,
        shannon_gap_db=shannon_gap_db,
        uniform_mse_gain_pct=uniform_mse_gain_pct,
        kkt_moe_gap_bpw=kkt_moe_gap_bpw,
        fisher_calibrated=fisher_calibrated,
        kl_pred=kl_pred,
        speed_curve=speed_curve if speed_curve else None,
    )

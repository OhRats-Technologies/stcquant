"""Live hardware telemetry (/proc + nvidia-smi + disk) and calibrated quant preflight estimator."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Tuple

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


def estimate_quant_preflight(
    cfg: QuantJobConfig,
    source_size_gb: float,
    hw: HardwareSnapshot,
) -> QuantPreflight:
    avg_bpw = 0.20 * cfg.dense_rate + 0.80 * cfg.moe_rate
    est_output_gb = round(max(0.25, source_size_gb * (avg_bpw / 16.0) + 0.4), 2)
    est_peak_ram_gb = round(min(max(6.0, source_size_gb * 0.22 + 4.5), cfg.max_ram_gb or hw.ram_total_gb), 2)
    est_peak_vram_gb = round(min(hw.vram_total_gb, 8.0 if cfg.gpu_offload else 0.0), 2)
    # Calibrated from RTX 3090 pack_trellis2d runs (~70 GB raw BF16 -> ~22 min on 3090)
    gb_per_min = 3.2 if cfg.gpu_offload and hw.vram_total_gb >= 12.0 else 0.7
    est_duration_min = round(max(0.5, source_size_gb / gb_per_min), 1)

    ram_free_gb = max(0.0, hw.ram_total_gb - hw.ram_used_gb)
    warnings: list[str] = []
    severity = "ok"
    if est_output_gb + 2.0 > hw.disk_free_gb:
        warnings.append(f"Low disk space: need ~{est_output_gb + 2.0:.1f} GiB free, have {hw.disk_free_gb:.1f} GiB.")
        severity = "critical"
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
    if cfg.max_threads >= hw.cpu_cores:
        warnings.append(f"Using all {hw.cpu_cores} CPU threads may make the desktop sluggish while packing.")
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
    )

"""Strict model directory scanner: runnable Water quants vs raw BF16 base weights (no GGUF/third-party quants)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from water.planning.kv_math import compute_gpu_weight_bytes
from water_server.types import ModelEntry

_QUANT_SKIP_MARKERS = ("gguf", "ggml", "f2bp", "nvfp4", "fp4", "awq", "gptq", "exl2", "bnb", "int4", "int8")
_SCAN_CACHE: Dict[str, Tuple[float, List[ModelEntry]]] = {}


def _dir_size_gb(path: Path) -> Tuple[float, int]:
    total = 0
    shards = 0
    try:
        for entry in path.iterdir():
            if entry.is_file():
                sz = entry.stat().st_size
                total += sz
                if entry.suffix == ".safetensors":
                    shards += 1
    except OSError:
        pass
    return round(total / (1024.0 ** 3), 2), shards


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _estimate_params_b(cfg: dict, size_gb: float, kind: str) -> float:
    name_hint = str(cfg.get("_name_or_path", "")).lower()
    if "35b" in name_hint:
        return 35.0
    if "30b" in name_hint:
        return 30.0
    if kind == "base_bf16" and size_gb > 0:
        return round(size_gb / 2.0, 1)
    return round(size_gb / 0.45, 1) if size_gb > 0 else 0.0


def _classify_dir(path: Path, vram_total_gb: float) -> Optional[ModelEntry]:
    if not path.is_dir():
        return None
    manifest_p = path / "trellis2d_manifest.json"
    partial_p = path / "trellis2d_manifest.partial.json"
    cfg_p = path / "config.json"

    has_manifest = manifest_p.is_file()
    is_partial = (not has_manifest) and partial_p.is_file()
    if not has_manifest and not is_partial and not cfg_p.is_file():
        return None

    low_name = path.name.lower()
    cfg = _read_json(cfg_p) or {}
    model_type = str(cfg.get("model_type", "unknown"))
    archs = cfg.get("architectures") or []
    arch = str(archs[0]) if isinstance(archs, list) and archs else model_type
    size_gb, n_shards = _dir_size_gb(path)
    mtime = path.stat().st_mtime
    mid = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]

    if has_manifest or is_partial:
        man = _read_json(manifest_p if has_manifest else partial_p) or {}
        is_drafter = "dflash" in low_name or "dflash" in model_type.lower() or "dflash_config" in cfg
        kind = "water_drafter" if is_drafter else "water_quant"
        d_rate = man.get("dense_rate")
        m_rate = man.get("moe_rate")
        avg_bpw = man.get("avg_bpw")
        if d_rate and m_rate:
            rate_summary = f"dense {d_rate}b · moe {m_rate}b"
        elif d_rate:
            rate_summary = f"{d_rate} bpw"
        elif avg_bpw:
            rate_summary = f"{float(avg_bpw):.2f} bpw · Trellis2D"
        else:
            rate_summary = "Trellis2D"
        wt = compute_gpu_weight_bytes(str(path), cpu_embed=False)
        gpu_weights_gb = round(wt["gpu_bytes"] / (1024.0 ** 3), 2)
        cpu_offload_gb = round(wt["always_cpu_bytes"] / (1024.0 ** 3), 2)
        embed_gb = round(wt["embed_bytes"] / (1024.0 ** 3), 2)
        cpu_embed_forced = bool(wt["cpu_embed_forced"])
        if vram_total_gb <= 0:
            fits = "tight"
        elif gpu_weights_gb + 1.5 <= vram_total_gb:
            fits = "fits"
        elif gpu_weights_gb <= vram_total_gb:
            fits = "tight"
        else:
            fits = "exceeds"
        org = "OhRats"
        compat = "dflash2-qwen4-trellis3-m4" if model_type == "qwen4_moe" and not is_drafter else (
            "dflash2-trellis3-m4" if ("muse" in low_name or "muse" in model_type.lower()) and not is_drafter else None
        )
        return ModelEntry(
            id=mid,
            name=path.name,
            org=org,
            path=str(path),
            kind=kind,  # type: ignore[arg-type]
            size_gb=size_gb,
            gpu_weights_gb=gpu_weights_gb,
            cpu_offload_gb=cpu_offload_gb,
            embed_gb=embed_gb,
            cpu_embed_forced=cpu_embed_forced,
            model_type=model_type,
            arch=arch,
            params_b=0.39 if is_drafter else _estimate_params_b(cfg, size_gb, kind),
            fits_vram=fits,  # type: ignore[arg-type]
            has_manifest=has_manifest,
            has_pack_report=(path / "pack_report.json").is_file(),
            rate_summary=rate_summary,
            compatible_drafter=compat,
            mtime=mtime,
            n_shards=n_shards,
            is_partial=is_partial,
        )

    # Raw BF16 / FP16 base model check (strictly exclude GGUFs and third-party pre-quantized repos)
    if any(m in low_name for m in _QUANT_SKIP_MARKERS):
        return None
    if cfg.get("quantization_config"):
        return None
    if n_shards == 0:
        return None
    if "assistant" in low_name or "dflash" in low_name:
        return None
    return ModelEntry(
        id=mid,
        name=path.name,
        org="Base BF16",
        path=str(path),
        kind="base_bf16",
        size_gb=size_gb,
        model_type=model_type,
        arch=arch,
        params_b=_estimate_params_b(cfg, size_gb, "base_bf16"),
        fits_vram="base_only",
        has_manifest=False,
        has_pack_report=False,
        rate_summary="BF16 / FP16 source",
        compatible_drafter=None,
        mtime=mtime,
        n_shards=n_shards,
        is_partial=False,
    )


def scan_models(roots: List[str], include_hf_cache: bool, vram_total_gb: float, force: bool = False) -> List[ModelEntry]:
    dirs_to_check: List[str] = list(roots)
    if include_hf_cache:
        hf_hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
        if not hf_hub:
            hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
            hf_hub = os.path.join(hf_home, "hub")
        if os.path.isdir(hf_hub):
            dirs_to_check.append(hf_hub)

    seen_paths = set()
    entries: List[ModelEntry] = []

    for root_str in dirs_to_check:
        root = Path(os.path.expanduser(root_str))
        if not root.is_dir():
            continue
        try:
            root_mtime = root.stat().st_mtime
        except OSError:
            continue
        cache_key = f"{root}:{vram_total_gb:.1f}"
        cached = _SCAN_CACHE.get(cache_key)
        if not force and cached and cached[0] == root_mtime:
            root_entries = cached[1]
        else:
            root_entries = []
            # Check root itself
            self_e = _classify_dir(root, vram_total_gb)
            if self_e is not None:
                root_entries.append(self_e)
            # Check direct children (and HF hub snapshots/*)
            try:
                for child in sorted(root.iterdir()):
                    if not child.is_dir():
                        continue
                    if child.name.startswith("models--"):
                        snaps = child / "snapshots"
                        if snaps.is_dir():
                            for snap in sorted(snaps.iterdir()):
                                e = _classify_dir(snap, vram_total_gb)
                                if e is not None:
                                    e.name = child.name.replace("models--", "").replace("--", "/")
                                    e.org = e.name.split("/")[0] if "/" in e.name else "HF Cache"
                                    root_entries.append(e)
                    else:
                        e = _classify_dir(child, vram_total_gb)
                        if e is not None:
                            root_entries.append(e)
            except OSError:
                pass
            _SCAN_CACHE[cache_key] = (root_mtime, root_entries)

        for e in root_entries:
            if e.path not in seen_paths:
                seen_paths.add(e.path)
                entries.append(e)

    entries.sort(key=lambda x: (0 if x.kind == "water_quant" else 1 if x.kind == "water_drafter" else 2, -x.mtime))
    return entries

#!/usr/bin/env python3
"""Publish unified Water Trellis2D model family repositories to Hugging Face.

Each family repo (`OhRats/<Model>-Water`) contains:
  - One subfolder per published quantization rate (e.g. `3.0b/`, `4.0b/`, ...)
  - A dark OhRats-styled Pareto chart (`pareto.png`) generated from calibration JSON
  - A concise model card (`README.md`) with exact measured metrics
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from huggingface_hub import HfApi

from water.planning.kv_math import RUNTIME_OVERHEAD_GB, read_model_kv_spec, static_kv_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

UNIFIED_REPOS: List[Dict[str, Any]] = [
    {
        "repo_id": "OhRats/Qwen3.5-0.8B-Water",
        "base_model": "Qwen/Qwen3.5-0.8B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_0.8b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_0.8b/Qwen3.5-0.8B-Water-4.0b",
                "pack_name": "Qwen3.5-0.8B-Water-4.0b",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_0.8b/Qwen3.5-0.8B-Water-5.0b",
                "pack_name": "Qwen3.5-0.8B-Water-5.0b",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_0.8b/Qwen3.5-0.8B-Water-6.0b",
                "pack_name": "Qwen3.5-0.8B-Water-6.0b",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_0.8b/Qwen3.5-0.8B-Water-8.0b",
                "pack_name": "Qwen3.5-0.8B-Water-8.0b",
            },
        ],
    },
    {
        "repo_id": "OhRats/Qwen3.5-2B-Water",
        "base_model": "Qwen/Qwen3.5-2B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_2b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_2b/Qwen3.5-2B-Water-4.0b",
                "pack_name": "Qwen3.5-2B-Water-4.0b",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_2b/Qwen3.5-2B-Water-5.0b",
                "pack_name": "Qwen3.5-2B-Water-5.0b",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_2b/Qwen3.5-2B-Water-6.0b",
                "pack_name": "Qwen3.5-2B-Water-6.0b",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_2b/Qwen3.5-2B-Water-8.0b",
                "pack_name": "Qwen3.5-2B-Water-8.0b",
            },
        ],
    },
    {
        "repo_id": "OhRats/Qwen3.5-4B-Water",
        "base_model": "Qwen/Qwen3.5-4B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_4b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_4b/Qwen3.5-4B-Water-4.0b",
                "pack_name": "Qwen3.5-4B-Water-4.0b",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_4b/Qwen3.5-4B-Water-5.0b",
                "pack_name": "Qwen3.5-4B-Water-5.0b",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_4b/Qwen3.5-4B-Water-6.0b",
                "pack_name": "Qwen3.5-4B-Water-6.0b",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_4b/Qwen3.5-4B-Water-8.0b",
                "pack_name": "Qwen3.5-4B-Water-8.0b",
            },
        ],
    },
    {
        "repo_id": "OhRats/MiniCPM5-2B-Water",
        "base_model": "openbmb/MiniCPM5-2B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/minicpm5_2b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-high",
                "pack_name": "minicpm5-2b-everett-high",
                "old_repo": "OhRats/MiniCPM5-2B-Water-4bpw",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-5.0b",
                "pack_name": "minicpm5-2b-everett-5.0b",
                "old_repo": "OhRats/MiniCPM5-2B-Water-5bpw",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-6.0b",
                "pack_name": "minicpm5-2b-everett-6.0b",
                "old_repo": "OhRats/MiniCPM5-2B-Water-6bpw",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-8.0b",
                "pack_name": "minicpm5-2b-everett-8.0b",
                "old_repo": "OhRats/MiniCPM5-2B-Water-8bpw",
            },
        ],
    },
    {
        "repo_id": "OhRats/LFM3-Omni-2B-Water",
        "base_model": "LiquidAI/LFM3-Omni-2B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/lfm3_omni_2b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-high",
                "pack_name": "lfm3-omni-2b-everett-high",
                "old_repo": "OhRats/LFM3-Omni-2B-Water-4bpw",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-5.0b",
                "pack_name": "lfm3-omni-2b-everett-5.0b",
                "old_repo": "OhRats/LFM3-Omni-2B-Water-5bpw",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-6.0b",
                "pack_name": "lfm3-omni-2b-everett-6.0b",
                "old_repo": "OhRats/LFM3-Omni-2B-Water-6bpw",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-8.0b",
                "pack_name": "lfm3-omni-2b-everett-8.0b",
                "old_repo": "OhRats/LFM3-Omni-2B-Water-8bpw",
            },
        ],
    },
    {
        "repo_id": "OhRats/d1-Omni-2B-Water",
        "base_model": "LiquidAI/d1-Omni-2B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/d1_omni_2b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "4.0b",
                "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-high",
                "pack_name": "d1-omni-2b-everett-high",
                "old_repo": "OhRats/d1-Omni-2B-Water-4bpw",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-5.0b",
                "pack_name": "d1-omni-2b-everett-5.0b",
                "old_repo": "OhRats/d1-Omni-2B-Water-5bpw",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-6.0b",
                "pack_name": "d1-omni-2b-everett-6.0b",
                "old_repo": "OhRats/d1-Omni-2B-Water-6bpw",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-8.0b",
                "pack_name": "d1-omni-2b-everett-8.0b",
                "old_repo": "OhRats/d1-Omni-2B-Water-8bpw",
            },
        ],
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water",
        "base_model": "Qwen/Qwen3.5-9B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "default_quant": "4.0b",
        "variants": [
            {
                "quant": "3.0b",
                "local_dir": "/models/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-mid",
                "pack_name": "qwen3.5-9b-everett-mid",
                "old_repo": "OhRats/Qwen3.5-9B-Water-3bpw",
            },
            {
                "quant": "4.0b",
                "local_dir": "/models/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-high",
                "pack_name": "qwen3.5-9b-everett-high",
                "old_repo": "OhRats/Qwen3.5-9B-Water-4bpw",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-5.0b",
                "pack_name": "qwen3.5-9b-everett-5.0b",
                "old_repo": "OhRats/Qwen3.5-9B-Water-5bpw",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-6.0b",
                "pack_name": "qwen3.5-9b-everett-6.0b",
                "old_repo": "OhRats/Qwen3.5-9B-Water-6bpw",
            },
            {
                "quant": "8.0b",
                "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-8.0b",
                "pack_name": "qwen3.5-9b-everett-8.0b",
                "old_repo": "OhRats/Qwen3.5-9B-Water-8bpw",
            },
        ],
    },
    {
        "repo_id": "OhRats/Muse-Glimmer-1.5-30B-Water",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/muse_glimmer_1_5_calibration.json"),
        "default_quant": "3.9b",
        "variants": [
            {
                "quant": "3.0b",
                "local_dir": "/models/water_cal_out/muse_glimmer/muse-1.5-everett-mid",
                "pack_name": "muse-1.5-everett-mid",
                "old_repo": "OhRats/Muse-Glimmer-1.5-30B-Water-3bpw",
            },
            {
                "quant": "3.9b",
                "local_dir": "/models/water_cal_out/muse_glimmer/muse-1.5-everett-14.5g",
                "pack_name": "muse-1.5-everett-14.5g",
                "old_repo": "OhRats/Muse-Glimmer-1.5-30B-Water-3.9bpw",
            },
            {
                "quant": "5.0b",
                "local_dir": "/home/fer/water_cal_out/muse_glimmer/muse-1.5-everett-18.0g",
                "pack_name": "muse-1.5-everett-18.0g",
                "old_repo": "OhRats/Muse-Glimmer-1.5-30B-Water-5bpw",
            },
            {
                "quant": "6.0b",
                "local_dir": "/home/fer/water_cal_out/muse_glimmer/muse-1.5-everett-21.0g",
                "pack_name": "muse-1.5-everett-21.0g",
                "old_repo": "OhRats/Muse-Glimmer-1.5-30B-Water-6bpw",
            },
        ],
    },
    {
        "repo_id": "OhRats/Qwen4-35B-A3B-Water",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen4_35b_a3b_calibration.json"),
        "default_quant": "m3.0d4.0",
        "description": (
            "Water Trellis2D quantizations of `Qwen/Qwen4-35B-A3B` (65.3 GiB BF16 text trunk; "
            "sparse PLE n-gram table loaded on demand from the base model) with 4.0 bpw dense "
            "projections and 1.5 to 4.0 bpw routed MoE experts (mode 4 fast decode). Quality and "
            "decode throughput are measured on an RTX 3090 across {n_tok:,} held-out WikiText-2 tokens."
        ),
        "variants": [
            {
                "quant": "m1.5d4.0",
                "local_dir": "/home/fer/water_cal_out/qwen4_35b_a3b/m1.5d4.0",
                "pack_name": "m1.5d4.0",
            },
            {
                "quant": "m2.0d4.0",
                "local_dir": "/home/fer/water_cal_out/qwen4_35b_a3b/m2.0d4.0",
                "pack_name": "m2.0d4.0",
            },
            {
                "quant": "m3.0d4.0",
                "local_dir": "/models/Qwen4-35B-A3B-Water-m3.0d4.0",
                "pack_name": "m3.0d4.0",
            },
            {
                "quant": "m4.0d4.0",
                "local_dir": "/home/fer/water_cal_out/qwen4_35b_a3b/m4.0d4.0",
                "pack_name": "m4.0d4.0",
            },
        ],
    },
]

# OhRats dark palette
BG_OUTER = "#0d0d0f"
BG_PANEL = "#16161a"
GRID_COLOR = "#26262e"
SPINE_COLOR = "#34343e"
TEXT_PRIMARY = "#ececf1"
TEXT_MUTED = "#9898a6"
ACCENT_ORANGE = "#e07a38"
ACCENT_GREEN = "#3fa97f"

def _load_calibration(repo_cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cal = json.loads(Path(repo_cfg["cal_json"]).read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in cal.get("packs", [])}

    published: List[Dict[str, Any]] = []
    for var in repo_cfg["variants"]:
        entry = by_name.get(var["pack_name"])
        if entry is None:
            raise ValueError(f"Missing pack {var['pack_name']} in {repo_cfg['cal_json']}")
        published.append({**entry, "_quant": var["quant"]})
    published.sort(key=lambda r: float(r["disk_gib"]))
    return cal, published


def _annotate_points(
    ax: Any,
    xs: List[float],
    ys: List[float],
    labels: List[str],
    log_y: bool,
) -> None:
    n = len(xs)
    for i, (x, y, lbl) in enumerate(zip(xs, ys, labels)):
        if not log_y:
            # Water dominates Uniform upward on Top-1; place labels cleanly above Water dots.
            dx = 4 if i == 0 else (-4 if i == n - 1 else -2)
            dy = 10
            ha, va = "center", "bottom"
        else:
            # Water dominates Uniform downward on KL; place labels cleanly below Water dots.
            dx = 6 if i == 0 else (-6 if i == n - 1 else -4)
            dy = -11
            ha, va = "center", "top"

        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            fontfamily="monospace",
            fontweight="bold",
            color=TEXT_PRIMARY,
            ha=ha,
            va=va,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": BG_PANEL,
                "edgecolor": "none",
                "alpha": 0.85,
            },
            zorder=5,
        )


def generate_pareto_chart(repo_cfg: Dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, FuncFormatter

    cal, published = _load_calibration(repo_cfg)
    model_name = cal.get("model", repo_cfg["repo_id"].split("/")[-1].replace("-Water", ""))
    n_tok = int(cal.get("n_eval_tokens", 0))
    source_gib = cal.get("source_gib")

    pub_x = [float(p["disk_gib"]) for p in published]
    pub_top1 = [float(p["top1_pct"]) for p in published]
    pub_kl = [float(p["meas_kl_nats"]) for p in published]
    pub_lbl = [str(p["_quant"]) for p in published]

    x_span = max(pub_x) - min(pub_x)
    x_pad = max(x_span * 0.14, 0.12)
    xlim = (min(pub_x) - x_pad, max(pub_x) + x_pad)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7), facecolor=BG_OUTER)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.79, bottom=0.15, wspace=0.23)

    for ax in (ax1, ax2):
        ax.set_facecolor(BG_PANEL)
        ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.8, zorder=0)
        ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.45, alpha=0.5, zorder=0)
        ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(SPINE_COLOR)
            ax.spines[side].set_linewidth(0.9)
        ax.set_xlim(xlim)
        ax.set_xlabel("Packed Size (GiB)", color=TEXT_MUTED, fontsize=9.5, labelpad=7)

    # Left: Size vs Top-1 Agreement (%)
    y1_lo = max(0.0, min(pub_top1) - 3.8)
    y1_hi = min(102.5, max(pub_top1) + 4.8)
    ax1.set_ylim(y1_lo, y1_hi)
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.0f%%"))
    ax1.set_ylabel("Top-1 Agreement (%)", color=TEXT_MUTED, fontsize=9.5, labelpad=6)
    ax1.set_title("Top-1 Agreement vs Size (higher is better)", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10)

    ax1.plot(
        pub_x,
        pub_top1,
        color=ACCENT_ORANGE,
        linewidth=2.4,
        marker="o",
        markersize=7.6,
        markeredgecolor=BG_OUTER,
        markeredgewidth=1.0,
        zorder=3,
    )
    _annotate_points(ax1, pub_x, pub_top1, pub_lbl, log_y=False)

    # Right: Size vs Held-Out KL (nats, log scale)
    ax2.set_yscale("log")
    ax2.set_ylim(min(pub_kl) * 0.42, max(pub_kl) * 1.9)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_ylabel("Held-Out KL (nats, log scale)", color=TEXT_MUTED, fontsize=9.5, labelpad=6)
    ax2.set_title("Held-Out KL vs Size (lower is better)", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10)

    ax2.plot(
        pub_x,
        pub_kl,
        color=ACCENT_GREEN,
        linewidth=2.4,
        marker="o",
        markersize=7.6,
        markeredgecolor=BG_OUTER,
        markeredgewidth=1.0,
        zorder=3,
    )
    _annotate_points(ax2, pub_x, pub_kl, pub_lbl, log_y=True)

    sub_parts = [f"Held-out WikiText-2 ({n_tok:,} tokens)"]
    if source_gib is not None:
        sub_parts.append(f"BF16 reference: {float(source_gib):.1f} GiB")
    subtitle = "  |  ".join(sub_parts)

    fig.text(0.075, 0.925, f"{model_name}  Water Pareto Frontier", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold")
    fig.text(0.075, 0.875, subtitle, color=TEXT_MUTED, fontsize=9.2, fontfamily="monospace")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)


def build_model_card(repo_cfg: Dict[str, Any]) -> str:
    cal, published = _load_calibration(repo_cfg)
    repo_id = repo_cfg["repo_id"]
    base_model = repo_cfg["base_model"]
    model_name = cal.get("model", repo_id.split("/")[-1].replace("-Water", ""))
    n_tok = int(cal.get("n_eval_tokens", 0))
    source_gib = cal.get("source_gib")
    default_q = repo_cfg["default_quant"]
    local_slug = model_name.lower()

    # Compute exact Water K4V2 KV cache at native max context via water/planning/kv_math.py
    kv_k4v2_gib = 0.0
    ctx_label = ""
    kv_dir = repo_cfg["variants"][0]["local_dir"] if repo_cfg.get("variants") else ""
    if not (kv_dir and Path(kv_dir, "config.json").is_file()):
        kv_dir = str(cal.get("bf16_dir") or "")
    if kv_dir and Path(kv_dir, "config.json").is_file():
        spec = read_model_kv_spec(kv_dir)
        native_ctx = int(spec["max_position_embeddings"])
        kv_bytes = static_kv_bytes(
            native_ctx,
            spec["num_kv_heads"],
            spec["head_dim"],
            spec["layer_types"],
            spec["sliding_window"],
            quant_bits_k=4,
            quant_bits_v=2,
        )
        kv_k4v2_gib = kv_bytes / float(1024 ** 3)
        ctx_label = f"{native_ctx // 1048576}M" if native_ctx >= 1048576 else f"{native_ctx // 1024}K"

    rows = []
    dflash_notes = []
    for p in published:
        q = str(p["_quant"])
        w_gib = float(p["disk_gib"])
        size = f"{w_gib:.1f} GiB"
        vram_max = f"{(w_gib + RUNTIME_OVERHEAD_GB + kv_k4v2_gib):.1f} GiB"
        top1 = f"{float(p['top1_pct']):.1f}%"
        kl = f"{float(p['meas_kl_nats']):.3f}"
        tok_s = f"{round(float(p['meas_tok_s']))} tok/s"
        if ctx_label:
            rows.append(f"| `{q}` | {size} | {vram_max} | {top1} | {kl} | {tok_s} |")
        else:
            rows.append(f"| `{q}` | {size} | {top1} | {kl} | {tok_s} |")
        if p.get("dflash2_tree16_tok_s"):
            dflash_notes.append(f"`{q}`: {round(float(p['dflash2_tree16_tok_s']))} tok/s")
    table = "\n".join(rows)
    if ctx_label:
        table_header = f"| Quant | Size | VRAM @ {ctx_label} (K4V2) | Top-1 | KL | RTX 3090 |\n|---|---:|---:|---:|---:|---:|"
    else:
        table_header = "| Quant | Size | Top-1 | KL | RTX 3090 |\n|---|---:|---:|---:|---:|"

    bf16_clause = f" from {float(source_gib):.1f} GiB BF16" if source_gib is not None else ""
    intro = repo_cfg["description"].format(n_tok=n_tok) if repo_cfg.get("description") else (
        f"Fisher-calibrated Water Trellis2D quantizations of `{base_model}`{bf16_clause}, "
        f"allocated with a single Lagrangian multiplier per checkpoint. Quality and decode "
        f"throughput are measured on an RTX 3090 across {n_tok:,} held-out WikiText-2 tokens."
    )
    dflash_line = ""
    if dflash_notes:
        dflash_line = f"\nWith DFlash-2 speculative decoding on RTX 3090: {', '.join(dflash_notes)}.\n"

    return f"""---
base_model: {base_model}
tags:
  - water
  - trellis2d
  - quantization
library_name: water
---

# {repo_id}

{intro}

![Pareto Frontier](pareto.png)

{table_header}
{table}
{dflash_line}
## Download and Run

```bash
huggingface-cli download {repo_id} --include "{default_q}/*" --local-dir ./{local_slug}
python -m water.serving.http_api --model-dir ./{local_slug}/{default_q}
```
"""


def _verify_unified_repo(api: HfApi, repo_cfg: Dict[str, Any]) -> List[str]:
    repo_id = repo_cfg["repo_id"]
    issues: List[str] = []
    try:
        info = api.repo_info(repo_id, files_metadata=True)
    except Exception as exc:
        return [f"{repo_id}: repo_info failed: {exc}"]

    remote = {s.rfilename: int(s.size or 0) for s in info.siblings}
    for root_file in ("README.md", "pareto.png"):
        if remote.get(root_file, 0) <= 0:
            issues.append(f"{repo_id}: missing or empty {root_file}")

    for var in repo_cfg["variants"]:
        q = var["quant"]
        local_dir = Path(var["local_dir"])
        expected = {
            f"{q}/{p.name}": p.stat().st_size
            for p in local_dir.iterdir()
            if p.is_file() and p.name != "README.md"
        }
        if f"{q}/trellis2d_manifest.json" not in expected:
            issues.append(f"{repo_id}: local missing {q}/trellis2d_manifest.json")
            continue
        for rel, size in sorted(expected.items()):
            if rel not in remote:
                issues.append(f"{repo_id}: missing {rel}")
            elif remote[rel] != size:
                issues.append(f"{repo_id}: size mismatch {rel} (remote={remote[rel]} local={size})")
    return issues


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="Generate pareto.png and README.md locally without uploading")
    ap.add_argument("--skip-upload-variants", action="store_true", help="Upload only pareto.png and README.md")
    ap.add_argument("--verify", action="store_true", help="Verify all selected unified repos on Hugging Face")
    ap.add_argument("--cleanup-old", action="store_true", help="Verify all unified repos, then delete legacy repos")
    ap.add_argument("--stage-dir", default="/tmp/water_hf_stage", help="Directory for generated README.md and pareto.png")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    stage_root = Path(args.stage_dir)
    selected = [r for r in UNIFIED_REPOS if not args.only or r["repo_id"] in args.only]
    api = HfApi()

    if args.verify:
        all_issues: List[str] = []
        for repo_cfg in selected:
            issues = _verify_unified_repo(api, repo_cfg)
            if issues:
                print(f"[FAIL] {repo_cfg['repo_id']}")
                for msg in issues:
                    print(f"  - {msg}")
                all_issues.extend(issues)
            else:
                quants = ", ".join(v["quant"] for v in repo_cfg["variants"])
                print(f"[OK] {repo_cfg['repo_id']} ({quants}, pareto.png, README.md)")
        if all_issues:
            raise SystemExit(1)
        return

    if args.cleanup_old:
        if args.only:
            raise SystemExit("Refusing --cleanup-old with --only; all unified repos must be verified first.")
        all_issues = []
        for repo_cfg in UNIFIED_REPOS:
            issues = _verify_unified_repo(api, repo_cfg)
            if issues:
                all_issues.extend(issues)
        if all_issues:
            print("[ABORT] Verification failed; not deleting any legacy repos:")
            for msg in all_issues:
                print(f"  - {msg}")
            raise SystemExit(1)
        for repo_cfg in UNIFIED_REPOS:
            for var in repo_cfg["variants"]:
                old_repo = var.get("old_repo")
                if not old_repo:
                    continue
                if args.dry_run:
                    print(f"[dry-run] Would delete legacy repo {old_repo}")
                else:
                    print(f"[delete] Deleting legacy repo {old_repo}...")
                    api.delete_repo(repo_id=old_repo, repo_type="model", missing_ok=True)
                    print(f"[deleted] {old_repo}")
        return

    for repo_cfg in selected:
        repo_id = repo_cfg["repo_id"]
        slug = repo_id.replace("/", "__")
        stage_dir = stage_root / slug
        stage_dir.mkdir(parents=True, exist_ok=True)

        pareto_path = stage_dir / "pareto.png"
        readme_path = stage_dir / "README.md"
        generate_pareto_chart(repo_cfg, pareto_path)
        readme_path.write_text(build_model_card(repo_cfg), encoding="utf-8")

        if args.render_only or args.dry_run:
            mode = "render-only" if args.render_only else "dry-run"
            print(f"[{mode}] {repo_id} -> {stage_dir} (variants={[v['quant'] for v in repo_cfg['variants']]})")
            continue

        print(f"[repo] Ensuring https://huggingface.co/{repo_id}...")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

        if not args.skip_upload_variants:
            for var in repo_cfg["variants"]:
                q = var["quant"]
                local_dir = Path(var["local_dir"])
                if not (local_dir / "trellis2d_manifest.json").is_file():
                    raise FileNotFoundError(f"Missing trellis2d_manifest.json in {local_dir}")
                print(f"[upload] {repo_id}/{q}/ <- {local_dir}")
                api.upload_folder(
                    folder_path=str(local_dir),
                    path_in_repo=q,
                    repo_id=repo_id,
                    repo_type="model",
                    ignore_patterns=["README.md"],
                    commit_message=f"Add {q} Water Trellis2D checkpoint",
                )

        print(f"[upload] {repo_id}/pareto.png and README.md")
        api.upload_file(
            path_or_fileobj=str(pareto_path),
            path_in_repo="pareto.png",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update Pareto chart",
        )
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Update model card",
        )
        print(f"[done] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()

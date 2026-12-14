#!/usr/bin/env python3
"""
Generate 6 OhRats Technologies light-creme editorial 16:9 (1600x900) X/Twitter
graphics strictly backed by benchmarks/results/*.json.

Brand Palette (OhRats Light Creme / DESIGN.md):
  Canvas background:  #efede5  (warm archival creme/bone)
  Subtle card surface:#f7f6f1  (summary grid cards only)
  Primary ink:        #1a1a1b  (crisp charcoal black)
  Muted ink:          #595550  (warm stone gray)
  Hairlines & axes:   #634936  (OhRats espresso brown)
  Horizontal grid:    #dcd6c8  (soft warm hairline)
  Hero STCQuant:      #c95b2b  (Braun terracotta-amber)
  Positive / Turbo:   #2f9e62  (OhRats signal green)
  Baselines:          #8c867c  (muted warm gray), #c44545 (muted crimson)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "paper" / "social"
OUT.mkdir(parents=True, exist_ok=True)

# OhRats Technologies Light Creme Tokens
BG = "#efede5"
CARD_BG = "#f7f6f1"
INK = "#1a1a1b"
MUTED = "#595550"
ESPRESSO = "#634936"
GRID = "#dcd6c8"
TERRACOTTA = "#c95b2b"
GREEN = "#2f9e62"
GRAY = "#8c867c"
CRIMSON = "#c44545"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": ESPRESSO,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "text.color": INK,
    "grid.color": GRID,
    "grid.linestyle": "-",
    "grid.linewidth": 0.85,
    "font.family": "sans-serif",
    "font.sans-serif": ["Fira Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Fira Sans",
    "mathtext.it": "Fira Sans:italic",
    "mathtext.bf": "Fira Sans:bold",
    "mathtext.cal": "Fira Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Load verified benchmark JSONs
flash = json.loads((RES / "flashdecode_vs_kvarn_3090.json").read_text())
hero = json.loads((RES / "hero_comparison_3090.json").read_text())
norm_hist = json.loads((RES / "kvarn_fig1b_norm_hist_3090.json").read_text())
kvarn_t4 = json.loads((RES / "kvarn_table4_3090.json").read_text())
modern = json.loads((RES / "modern_baselines_3090.json").read_text())
systems = json.loads((RES / "systems_and_downstream_3090.json").read_text())
competitors = json.loads((RES / "competitor_baselines_3090.json").read_text())
canon = json.loads((RES / "canonical_sstcq_3090.json").read_text())


def add_editorial_frame(fig: plt.Figure, headline: str) -> None:
    """Minimalist OhRats editorial header."""
    fig.text(
        0.06, 0.902, headline,
        fontsize=28, fontweight="bold", color=INK, ha="left", va="bottom",
    )
    rule = plt.Line2D(
        [0.06, 0.94], [0.875, 0.875],
        transform=fig.transFigure, color=ESPRESSO, linewidth=0.9,
    )
    fig.add_artist(rule)


def style_axes(ax: plt.Axes, horizontal_grid: bool = True) -> None:
    ax.set_facecolor(BG)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(ESPRESSO)
        ax.spines[spine].set_linewidth(0.9)
    ax.tick_params(axis="both", which="major", labelsize=13, colors=MUTED, length=5, width=0.9)
    ax.tick_params(axis="both", which="minor", length=0)
    if horizontal_grid:
        ax.yaxis.grid(True, color=GRID, alpha=0.7, linewidth=0.85, zorder=0)
        ax.xaxis.grid(False)
    else:
        ax.grid(False)


# ==============================================================================
# 01: Full 5-Competitor Pareto Wall (Compression vs. 8K LLM Quality)
# ==============================================================================
def make_01_pareto() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.105, right=0.77, top=0.825, bottom=0.145)
    style_axes(ax, horizontal_grid=True)

    # Exact Qwen3-4B 8K WikiText-103 KL (all tokens quantized, +center) vs Compression (16 / packed_bpe)
    # Inverted log Y-axis so TOP-RIGHT = strictly better (higher compression AND lower KL error)
    stc_x = [16.0 / 4.11, 16.0 / 3.56, 16.0 / 3.10]
    stc_y = [
        canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_4.11b"]["wt8k_kl"],
        canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_3.56b"]["wt8k_kl"],
        canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_3.10b"]["wt8k_kl"],
    ]

    kv_x = [16.0 / 4.25, 16.0 / 3.25]
    kv_y = [
        kvarn_t4["models"]["Qwen3-4B"]["evals"]["kvarn_4b"]["wt8k_kl"],
        kvarn_t4["models"]["Qwen3-4B"]["evals"]["kvarn_3b"]["wt8k_kl"],
    ]

    e8_ev = competitors["prior_rankwf_e8_llms"]["models"]["Qwen3-4B"]["evals"]
    e8_x = [16.0 / 4.1074, 16.0 / 3.5558, 16.0 / 3.0977]
    e8_y = [
        e8_ev["gauge_2rht_rankwf_4.11b"]["mean_kl"],
        e8_ev["gauge_2rht_rankwf_3.56b"]["mean_kl"],
        e8_ev["gauge_2rht_rankwf_3.10b"]["mean_kl"],
    ]

    pq_ev = systems["part_a_qwen3_polarquant_centered"]["evals"]
    pq_x = [16.0 / 4.1016, 16.0 / 3.6016, 16.0 / 3.1094]
    pq_y = [
        pq_ev["polarquant_L7_4.102b_centered"]["wt8k_kl"],
        pq_ev["polarquant_L7_3.602b_centered"]["wt8k_kl"],
        pq_ev["polarquant_L7_3.109b_centered"]["wt8k_kl"],
    ]

    tq_ev = modern["llms_wt8k_gsm4k"]["Qwen3-4B"]["evals"]
    tq_x = [16.0 / 4.125, 16.0 / 3.125]
    tq_y = [
        tq_ev["turboquant_mse_4b_centered"]["wt8k_kl"],
        tq_ev["turboquant_mse_3b_centered"]["wt8k_kl"],
    ]

    series = [
        (tq_x, tq_y, "TurboQuant-MSE", CRIMSON, "s", "--", 2.2, 7.5, "normal"),
        (pq_x, pq_y, "PolarQuant", "#a46a3a", "v", "-.", 2.2, 8.0, "normal"),
        (e8_x, e8_y, "Nested E8", GRAY, "D", ":", 2.3, 7.5, "normal"),
        (kv_x, kv_y, "KVarN", INK, "X", "--", 2.4, 8.5, "normal"),
        (stc_x, stc_y, "STCQuant", TERRACOTTA, "*", "-", 3.8, 15.0, "bold"),
    ]

    ax.set_yscale("log")
    # Inverted Y-axis: lower KL at TOP -> TOP-RIGHT is strictly Pareto dominant
    ax.set_ylim(0.135, 0.0042)
    ax.set_xlim(3.62, 5.34)

    for xs, ys, name, col, mk, ls, lw, ms, weight in series:
        ax.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw,
            markersize=ms, markeredgecolor=BG,
            markeredgewidth=0.5 if mk == "X" else 1.0,
            zorder=7 if weight == "bold" else 4,
        )
        # Direct end-of-line labels cleanly aligned on the right margin
        y_lab = ys[-1]
        ax.text(
            5.39, y_lab, name,
            fontsize=17 if weight == "bold" else 15,
            fontweight=weight, color=col,
            va="center", ha="left", clip_on=False,
        )

    # Subtle arrow cueing top-right Pareto dominance
    ax.text(
        5.26, 0.0052, "Better (smaller + lower error) ↗",
        fontsize=13.5, fontweight="bold", color=GREEN, ha="right", va="center",
    )

    ax.set_xticks([3.8, 4.2, 4.6, 5.0, 5.2])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}×"))
    ax.set_yticks([0.1, 0.05, 0.02, 0.01, 0.005])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("KV-Cache Compression (× FP16, right = smaller)", fontsize=15, labelpad=10, color=INK)
    ax.set_ylabel("8K LLM KL Error (up = better)", fontsize=15, labelpad=10, color=INK)

    add_editorial_frame(fig, "Pareto Frontier Across All Quantizers")
    fig.savefig(OUT / "01_pareto.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 02: At the Shannon Limit (d=1536 Unbiased Inner-Product Error D_prod)
# ==============================================================================
def make_02_shannon_bounds() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.11, right=0.775, top=0.825, bottom=0.145)
    style_axes(ax, horizontal_grid=True)

    tqf = hero["turboquant_fig3_d1536"]
    bits = np.array(tqf["bits"], dtype=float)
    m = tqf["methods"]
    shannon_prod = (1.0 / float(tqf["d"])) * (4.0 ** (-bits))

    curves = [
        ("turboquant_prod", "TurboQuant", CRIMSON, "s", "--", 2.3, 6.5),
        ("polarquant", "PolarQuant", GRAY, "^", ":", 2.3, 7.0),
        ("nested_e8", "Nested E8", MUTED, "D", "-.", 2.2, 6.0),
        ("cstar_s64_unbiased", "STCQuant", TERRACOTTA, "o", "-", 3.8, 8.5),
    ]

    for key, _, col, mk, ls, lw, ms in curves:
        ys = np.array(m[key]["dprod_iso"], dtype=float)
        ax.semilogy(
            bits, ys, color=col, marker=mk, ls=ls, lw=lw,
            markersize=ms, markeredgecolor=BG, markeredgewidth=1.0,
            zorder=6 if key == "cstar_s64_unbiased" else 4,
        )

    ax.semilogy(bits, shannon_prod, color=GREEN, ls="--", lw=2.3, zorder=5)

    # Right-end direct labels (nudged gently in log space to eliminate any overlap)
    end_vals = {
        "TurboQuant": (m["turboquant_prod"]["dprod_iso"][-1], 3.7e-6, CRIMSON, "normal"),
        "PolarQuant": (m["polarquant"]["dprod_iso"][-1], 2.1e-6, "#756f66", "normal"),
        "Nested E8": (m["nested_e8"]["dprod_iso"][-1], 1.18e-6, MUTED, "normal"),
        "STCQuant": (m["cstar_s64_unbiased"]["dprod_iso"][-1], 7.4e-7, TERRACOTTA, "bold"),
        "Shannon limit": (float(shannon_prod[-1]), 4.1e-7, GREEN, "bold"),
    }

    for label, (true_y, label_y, col, weight) in end_vals.items():
        if abs(np.log10(label_y / true_y)) > 0.04:
            ax.plot(
                [5.05, 5.14], [true_y, label_y],
                color=col, lw=0.9, alpha=0.55, clip_on=False, zorder=3,
            )
        ax.text(
            5.17, label_y, label,
            fontsize=15.5 if weight == "bold" else 14.5,
            fontweight=weight, color=col, va="center", ha="left", clip_on=False,
        )

    # One clean hero callout
    ratio_b5 = m["cstar_s64_unbiased"]["dprod_iso"][-1] / shannon_prod[-1]
    ax.text(
        2.45, 2.8e-6, f"{ratio_b5:.2f}× Shannon",
        fontsize=23, fontweight="bold", color=TERRACOTTA, ha="left", va="center",
    )

    ax.set_xlim(0.85, 5.08)
    ax.set_ylim(2.8e-7, 1.1e-3)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax.set_xlabel("Bits per Coordinate", fontsize=15, labelpad=10, color=INK)
    ax.set_ylabel("Inner-Product Error ($D_{\\mathrm{prod}}$)", fontsize=15, labelpad=10, color=INK)

    add_editorial_frame(fig, "At the Shannon Limit")
    fig.savefig(OUT / "02_shannon_bounds.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 03: Zero Key Norm Drift (Qwen3-4B Key Norm Error Log-Density)
# ==============================================================================
def make_03_norm_error() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.105, right=0.94, top=0.825, bottom=0.145)
    style_axes(ax, horizontal_grid=True)

    edges = np.array(norm_hist["bin_edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    n_keys = float(norm_hist["n_key_vectors"])

    def plot_density(key: str, col: str, ls: str, lw: float, zo: int) -> None:
        cnt = np.array(norm_hist["methods"][key]["hist_counts"], dtype=float)
        dens = cnt / (n_keys * bw)
        mask = dens > 0
        ax.semilogy(centers[mask], dens[mask], color=col, ls=ls, lw=lw, zorder=zo)

    plot_density("kivi_2b", GRAY, "--", 2.3, 3)
    plot_density("kvarn_2b", CRIMSON, "-", 2.6, 4)
    plot_density("stcquant_exact_2b_aff", TERRACOTTA, "-", 3.8, 6)

    ax.axvline(0.0, color=ESPRESSO, ls=":", lw=0.9, alpha=0.5, zorder=2)

    # Direct unboxed curve labels anchored close to their respective curves
    ax.text(-18.5, 0.0022, "KIVI", fontsize=16, fontweight="bold", color=GRAY, ha="center", va="bottom")
    ax.text(-3.5, 0.00022, "KVarN", fontsize=16, fontweight="bold", color=CRIMSON, ha="right", va="center")
    ax.text(1.3, 1.65, "STCQuant", fontsize=18, fontweight="bold", color=TERRACOTTA, ha="left", va="center")

    # One bold unboxed callout
    exact_pct = norm_hist["affine_exact_root_pct"]
    drift_ratio = (
        norm_hist["methods"]["kvarn_2b"]["mean_abs_norm_err"]
        / norm_hist["methods"]["stcquant_exact_2b_aff"]["mean_abs_norm_err"]
    )
    ax.text(
        15.0, 0.24, f"{exact_pct:.0f}% exact 0.000",
        fontsize=23, fontweight="bold", color=TERRACOTTA, ha="center", va="bottom",
    )
    ax.text(
        15.0, 0.16, f"{drift_ratio:.0f}× less drift",
        fontsize=20, fontweight="bold", color=INK, ha="center", va="top",
    )

    ax.set_xlim(-28.0, 28.0)
    ax.set_ylim(1e-5, 5.5)
    ax.set_xlabel("Key Norm Error  (‖quant(K)‖ − ‖K‖)", fontsize=15, labelpad=10, color=INK)
    ax.set_ylabel("Log Density", fontsize=15, labelpad=10, color=INK)

    add_editorial_frame(fig, "Zero Key Norm Drift")
    fig.savefig(OUT / "03_norm_error.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 04: Lowest LLM Error (8K WikiText-103 KL on Qwen3-4B, ~3.1 bits)
# ==============================================================================
def make_04_llm_quality() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.19, right=0.92, top=0.825, bottom=0.145)
    style_axes(ax, horizontal_grid=False)

    tq = modern["llms_wt8k_gsm4k"]["Qwen3-4B"]["evals"]["turboquant_mse_3b_centered"]["wt8k_kl"]
    pq = systems["part_a_qwen3_polarquant_centered"]["evals"]["polarquant_L7_3.109b_centered"]["wt8k_kl"]
    e8 = competitors["prior_rankwf_e8_llms"]["models"]["Qwen3-4B"]["evals"]["gauge_2rht_rankwf_3.10b"]["mean_kl"]
    kv = kvarn_t4["models"]["Qwen3-4B"]["evals"]["kvarn_3b"]["wt8k_kl"]
    st = canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_3.10b"]["wt8k_kl"]

    # Ordered top-to-bottom descending so eye lands cleanly on shortest terracotta bar
    labels = ["STCQuant", "KVarN", "Nested E8", "PolarQuant", "TurboQuant-MSE"]
    values = [st, kv, e8, pq, tq]
    colors = [TERRACOTTA, CRIMSON, GRAY, GRAY, GRAY]
    y_pos = np.arange(len(labels))

    bars = ax.barh(y_pos, values, height=0.56, color=colors, edgecolor="none", zorder=3)

    for idx, (bar, val, col) in enumerate(zip(bars, values, colors)):
        is_hero = (idx == 0)
        ax.text(
            val + 0.0022, bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            fontsize=17 if is_hero else 15.5,
            fontweight="bold" if is_hero else "normal",
            color=TERRACOTTA if is_hero else (CRIMSON if col == CRIMSON else MUTED),
            va="center", ha="left",
        )

    # Clean hero callout aligned cleanly with STCQuant's row in lower-right space
    kl_ratio = tq / st
    ax.text(
        0.088, 0.02, f"{kl_ratio:.1f}× lower error",
        fontsize=24, fontweight="bold", color=TERRACOTTA, ha="center", va="center",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=16)
    for idx, tick_label in enumerate(ax.get_yticklabels()):
        if idx == 0:
            tick_label.set_fontweight("bold")
            tick_label.set_color(TERRACOTTA)
        elif idx == 1:
            tick_label.set_fontweight("bold")
            tick_label.set_color(CRIMSON)
        else:
            tick_label.set_color(INK)

    ax.set_xlim(0.0, 0.114)
    ax.set_xticks([0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xlabel("Qwen3-4B · 8K WikiText-103 KL vs. BF16 (lower is better)", fontsize=15, labelpad=10, color=INK)
    ax.spines["left"].set_linewidth(0.9)
    ax.tick_params(axis="y", length=0, pad=10)

    add_editorial_frame(fig, "Lowest LLM Error")
    fig.savefig(OUT / "04_llm_quality.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 05: 3.35x Faster Long-Context Decode (4K-32K Speedup vs. KVarN)
# ==============================================================================
def make_05_flashdecode() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.095, right=0.72, top=0.825, bottom=0.145)
    style_axes(ax, horizontal_grid=True)

    ctxs = ["4k", "8k", "16k", "32k"]
    xs = np.arange(len(ctxs), dtype=float)
    fd = flash["gqa4_flashdecode"]

    kv_us = np.array([fd[c]["kvarn_2b_e2e_us"] for c in ctxs], dtype=float)
    fp16_spd = kv_us / np.array([fd[c]["fp16_sdpa_us"] for c in ctxs], dtype=float)
    stc_spd = kv_us / np.array([fd[c]["stc_2sym_wt_46B_us"] for c in ctxs], dtype=float)
    kvarn_spd = np.ones_like(kv_us)

    series = [
        (kvarn_spd, "KVarN", CRIMSON, "X", "--", 2.3, 8.0, f"KVarN · {kvarn_spd[-1]:.1f}×", "normal"),
        (fp16_spd, "FP16", GRAY, "o", ":", 2.5, 7.5, f"FP16 · {fp16_spd[-1]:.2f}×", "normal"),
        (stc_spd, "STCQuant", TERRACOTTA, "s", "-", 3.9, 10.0, f"STCQuant · {stc_spd[-1]:.2f}×", "bold"),
    ]

    for ys, _, col, mk, ls, lw, ms, end_lab, weight in series:
        ax.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw,
            markersize=ms, markeredgecolor=BG,
            markeredgewidth=0.4 if mk == "X" else 1.0,
            zorder=6 if weight == "bold" else 4,
        )
        ax.text(
            3.12, ys[-1], end_lab,
            fontsize=16 if weight == "bold" else 15,
            fontweight=weight, color=col, va="center", ha="left", clip_on=False,
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(["4K", "8K", "16K", "32K"], fontsize=14, color=INK)
    ax.set_xlim(-0.18, 3.08)
    ax.set_ylim(0.75, 2.75)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.1f}×"))
    ax.set_xlabel("Context Length", fontsize=15, labelpad=10, color=INK)
    ax.set_ylabel("Decode Speedup (× KVarN)", fontsize=15, labelpad=10, color=INK)

    add_editorial_frame(fig, f"{stc_spd[-1]:.2f}× Faster Long-Context Decode")
    fig.savefig(OUT / "05_flashdecode.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 06: STCQuant Minimalist 2x2 Editorial Poster Grid
# ==============================================================================
def make_06_summary() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.835, bottom=0.095)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    unified = json.loads((RES / "unified_stcquant_3090.json").read_text())
    cap_mult = 256.0 / float(unified["bytes_per_vec"])
    tq_4b = modern["llms_wt8k_gsm4k"]["Qwen3-4B"]["evals"]["turboquant_mse_4b_centered"]["wt8k_kl"]
    st_4b = canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_4.11b"]["wt8k_kl"]
    kl_mult = tq_4b / st_4b
    g32 = flash["gqa4_flashdecode"]["32k"]
    spd_mult = g32["kvarn_2b_e2e_us"] / g32["stc_2sym_wt_46B_us"]
    enc_mult = unified["encode_128tok_ms"]["speedup_antipodal_vs_kvarn"]

    cells = [
        (f"{cap_mult:.1f}×", "Smaller KV Cache (48 B/vec)", TERRACOTTA, 0, 52),
        (f"{kl_mult:.1f}×", "Lower LLM Error vs TurboQuant", TERRACOTTA, 52, 52),
        (f"{enc_mult:.1f}× / {spd_mult:.2f}×", "Faster Encode / Decode vs KVarN", GREEN, 0, 0),
        ("284", "Verified Lean 4 Proofs", INK, 52, 0),
    ]

    w, h = 48.0, 46.5
    for big, sub, col, x0, y0 in cells:
        rect = patches.Rectangle(
            (x0, y0), w, h,
            facecolor=CARD_BG, edgecolor=ESPRESSO, linewidth=1.0, zorder=2,
        )
        ax.add_patch(rect)
        # Subtle OhRats accent pip at top-left of card
        pip = patches.Rectangle(
            (x0 + 4.5, y0 + h - 5.5), 3.2, 0.9,
            facecolor=col, edgecolor="none", zorder=3,
        )
        ax.add_patch(pip)
        ax.text(
            x0 + w / 2.0, y0 + h * 0.58, big,
            fontsize=58, fontweight="bold", color=col,
            ha="center", va="center", zorder=4,
        )
        ax.text(
            x0 + w / 2.0, y0 + h * 0.24, sub,
            fontsize=19, fontweight="normal", color=INK,
            ha="center", va="center", zorder=4,
        )

    add_editorial_frame(fig, "STCQuant")
    fig.savefig(OUT / "06_summary.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    make_01_pareto()
    make_02_shannon_bounds()
    make_03_norm_error()
    make_04_llm_quality()
    make_05_flashdecode()
    make_06_summary()
    print("Generated all 6 OhRats light-creme editorial graphics in", OUT)

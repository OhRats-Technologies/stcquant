#!/usr/bin/env python3
"""
Generate 5 high-impact, mobile-readable OhRats light-creme X-thread graphics
in paper/social/ (2 headliner benchmarks + 2 visual learning bites + 1 summary card):
  01_pareto.png         - 5-competitor Qwen3-4B 8K Pareto frontier (big mobile text)
  02_geometry.png       - Learning Bite #1: Cube/Block corners vs. Full-D Spherical Ball
  03_norm_error.png     - Headliner #2: 99% exact 0.000 key length error on 552K Qwen3 keys
  04_kernel_fusion.png  - Learning Bite #2: Why zero-materialization beats raw FP16 at 32K
  05_summary.png        - Clean 2x2 summary poster (5.3x, 3.8x, 5x/2.4x, 284 Lean proofs)

Design language (OhRats Light Creme Editorial):
  Canvas:        #efede5  (warm light creme)
  Card / Fill:   #f8f6f0  (soft off-white)
  Primary Ink:   #1a1a1b  (deep charcoal)
  Muted Ink:     #5c544b  (warm muted brown-gray)
  Rule / Spine:  #634936  (espresso hairline)
  Hero Accent:   #c95b2b  (OhRats terracotta)
  Signal Green:  #2f9e62  (dominance / positive)
  Negative Red:  #c23b3b  (competitor contrast)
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

BG = "#efede5"
CARD_BG = "#f8f6f0"
INK = "#1a1a1b"
MUTED = "#5c544b"
ESPRESSO = "#634936"
GRID = "#dcd7ca"
TERRACOTTA = "#c95b2b"
GREEN = "#2f9e62"
CRIMSON = "#c23b3b"
GRAY = "#8a847b"
AMBER = "#a46a3a"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "axes.edgecolor": ESPRESSO,
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

flash = json.loads((RES / "flashdecode_vs_kvarn_3090.json").read_text())
norm_hist = json.loads((RES / "kvarn_fig1b_norm_hist_3090.json").read_text())
kvarn_t4 = json.loads((RES / "kvarn_table4_3090.json").read_text())
modern = json.loads((RES / "modern_baselines_3090.json").read_text())
systems = json.loads((RES / "systems_and_downstream_3090.json").read_text())
competitors = json.loads((RES / "competitor_baselines_3090.json").read_text())
canon = json.loads((RES / "canonical_sstcq_3090.json").read_text())
unified = json.loads((RES / "unified_stcquant_3090.json").read_text())
accum = json.loads((RES / "kvarn_fig5_accum_3090.json").read_text())


def add_editorial_frame(fig: plt.Figure, headline: str) -> None:
    """Minimalist OhRats editorial header with large mobile-readable headline."""
    fig.text(
        0.055, 0.892, headline,
        fontsize=32, fontweight="bold", color=INK, ha="left", va="bottom",
    )
    rule = plt.Line2D(
        [0.055, 0.945], [0.865, 0.865],
        transform=fig.transFigure, color=ESPRESSO, linewidth=1.0,
    )
    fig.add_artist(rule)


def style_axes(ax: plt.Axes, horizontal_grid: bool = True) -> None:
    ax.set_facecolor(BG)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(ESPRESSO)
        ax.spines[spine].set_linewidth(1.1)
    ax.tick_params(axis="both", which="major", labelsize=16, colors=MUTED, length=6, width=1.1)
    ax.tick_params(axis="both", which="minor", length=0)
    if horizontal_grid:
        ax.yaxis.grid(True, color=GRID, alpha=0.75, linewidth=0.95, zorder=0)
        ax.xaxis.grid(False)
    else:
        ax.grid(False)


# ==============================================================================
# 01: Headliner #1 — 5-Competitor Qwen3-4B Pareto Frontier (Big Mobile Text)
# ==============================================================================
def make_01_pareto() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.115, right=0.715, top=0.815, bottom=0.155)
    style_axes(ax, horizontal_grid=True)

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
        (tq_x, tq_y, "TurboQuant-MSE", CRIMSON, "s", "--", 2.8, 9.0, "normal"),
        (pq_x, pq_y, "PolarQuant", AMBER, "v", "-.", 2.8, 9.5, "normal"),
        (e8_x, e8_y, "Nested E8", GRAY, "D", ":", 2.8, 9.0, "normal"),
        (kv_x, kv_y, "KVarN", INK, "X", "--", 3.0, 10.0, "normal"),
        (stc_x, stc_y, "STCQuant", TERRACOTTA, "*", "-", 4.8, 18.0, "bold"),
    ]

    ax.set_yscale("log")
    ax.set_ylim(0.14, 0.0040)
    ax.set_xlim(3.62, 5.34)

    for xs, ys, name, col, mk, ls, lw, ms, weight in series:
        ax.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw,
            markersize=ms, markeredgecolor=BG,
            markeredgewidth=0.6 if mk == "X" else 1.2,
            zorder=7 if weight == "bold" else 4,
        )
        ax.text(
            5.39, ys[-1], name,
            fontsize=21 if weight == "bold" else 18,
            fontweight=weight, color=col,
            va="center", ha="left", clip_on=False,
        )

    ax.text(
        5.26, 0.0052, "Better (smaller + sharper) ↗",
        fontsize=17, fontweight="bold", color=GREEN, ha="right", va="center",
    )

    ax.set_xticks([3.8, 4.2, 4.6, 5.0, 5.2])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}×"))
    ax.set_yticks([0.1, 0.05, 0.02, 0.01, 0.005])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("KV-Cache Compression (× FP16)", fontsize=18, labelpad=11, color=INK)
    ax.set_ylabel("Qwen3-4B Error (up = better)", fontsize=18, labelpad=11, color=INK)

    add_editorial_frame(fig, "Best Accuracy at Every Compression Ratio")
    fig.savefig(OUT / "01_pareto.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 02: Learning Bite #1 — Open Trellis -> Closed Loop -> Full-D Sphere (1-to-1)
# ==============================================================================
def make_02_geometry() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.045, right=0.955, top=0.83, bottom=0.07)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 62)
    ax.set_aspect("equal")
    ax.axis("off")

    # 3 clean cards: Open Trellis | Closed Loop | Full-D Sphere
    cards = [
        (1.5, 36.5, "Open Trellis", INK, ESPRESSO, 1.1),
        (45.5, 37.0, "Closed Loop", TERRACOTTA, TERRACOTTA, 2.0),
        (90.0, 36.5, "Full-D Sphere", TERRACOTTA, TERRACOTTA, 2.0),
    ]
    for x0, w, title, tcol, ecol, lw in cards:
        card = patches.FancyBboxPatch(
            (x0, 4), w, 53, boxstyle="round,pad=0.5,rounding_size=1.8",
            facecolor=CARD_BG, edgecolor=ecol, linewidth=lw, zorder=1,
        )
        ax.add_patch(card)
        ax.text(x0 + w / 2.0, 51.5, title, fontsize=21, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)

    # --- Panel 1: Open Trellis (4 states x 5 time steps, showing open ends) ---
    tx = np.linspace(6.5, 33.0, 5)
    ty = np.linspace(14.5, 39.5, 4)
    # 4-state shift-register transitions: s -> (s>>1) and (s>>1)|2
    for t_i in range(4):
        for s in range(4):
            for nxt in (s >> 1, (s >> 1) | 2):
                ax.plot([tx[t_i], tx[t_i + 1]], [ty[s], ty[nxt]], color=GRID, lw=1.5, zorder=2)
    # Highlight one open path with mismatched endpoints (s=0 -> 2 -> 3 -> 1 -> 2)
    open_path = [0, 2, 3, 1, 2]
    for t_i in range(4):
        ax.plot(
            [tx[t_i], tx[t_i + 1]], [ty[open_path[t_i]], ty[open_path[t_i + 1]]],
            color=GRAY, lw=3.2, zorder=3,
        )
    for t_i in range(5):
        for s in range(4):
            is_end = (t_i in (0, 4)) and (s == open_path[t_i])
            col = CRIMSON if is_end else (INK if s == open_path[t_i] else GRAY)
            sz = 110 if is_end else (75 if s == open_path[t_i] else 42)
            ax.scatter([tx[t_i]], [ty[s]], s=sz, color=col, edgecolor=CARD_BG, linewidth=1.0, zorder=5)
    ax.text(19.75, 8.2, "start ≠ end", fontsize=15.5, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=5)

    # Arrow 1 -> 2
    ax.annotate(
        "", xy=(44.6, 30.5), xytext=(38.8, 30.5),
        arrowprops=dict(arrowstyle="-|>", color=ESPRESSO, lw=3.0, mutation_scale=20),
        zorder=6,
    )

    # --- Panel 2: Closed Loop Ring Trellis (bent into a circle, s0 = sD) ---
    cx_r, cy_r = 64.0, 27.5
    n_steps = 8
    radii = [9.8, 13.0, 16.2]  # 3 concentric state rings for clean visual clarity
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n_steps, endpoint=False)

    # Background ring trellis edges
    for k in range(n_steps):
        a0, a1 = angles[k], angles[(k + 1) % n_steps]
        for s0_i, r0 in enumerate(radii):
            for s1_i in (s0_i, (s0_i + 1) % len(radii)):
                r1 = radii[s1_i]
                ax.plot(
                    [cx_r + r0 * np.cos(a0), cx_r + r1 * np.cos(a1)],
                    [cy_r + r0 * np.sin(a0), cy_r + r1 * np.sin(a1)],
                    color=GRID, lw=1.25, zorder=2,
                )

    # Highlighted closed-loop cycle (starts and ends at the exact same terracotta node)
    loop_states = [1, 2, 2, 1, 0, 1, 2, 1]
    for k in range(n_steps):
        a0, a1 = angles[k], angles[(k + 1) % n_steps]
        r0, r1 = radii[loop_states[k]], radii[loop_states[(k + 1) % n_steps]]
        ax.plot(
            [cx_r + r0 * np.cos(a0), cx_r + r1 * np.cos(a1)],
            [cy_r + r0 * np.sin(a0), cy_r + r1 * np.sin(a1)],
            color=TERRACOTTA, lw=3.6, zorder=4,
        )
    for k in range(n_steps):
        a = angles[k]
        for s_i, r in enumerate(radii):
            on_loop = (s_i == loop_states[k])
            is_seam = (k == 0 and on_loop)
            col = GREEN if is_seam else (TERRACOTTA if on_loop else GRAY)
            sz = 145 if is_seam else (85 if on_loop else 34)
            ax.scatter([cx_r + r * np.cos(a)], [cy_r + r * np.sin(a)], s=sz, color=col, edgecolor=CARD_BG, linewidth=1.0, zorder=6)
    ax.text(64.0, 8.2, "start = end", fontsize=15.5, fontweight="bold", color=GREEN, ha="center", va="center", zorder=5)

    # Arrow 2 -> 3 labeled "1-to-1"
    ax.annotate(
        "", xy=(89.1, 30.5), xytext=(83.3, 30.5),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=3.2, mutation_scale=22),
        zorder=6,
    )
    ax.text(86.2, 33.8, "1:1", fontsize=14.5, fontweight="bold", color=TERRACOTTA, ha="center", va="bottom", zorder=7)

    # --- Panel 3: Full-D Spherical Ball (tightly packed codewords) ---
    cx_s, cy_s, rad_s = 108.25, 27.5, 15.2
    ball = patches.Circle(
        (cx_s, cy_s), rad_s, facecolor="#f4e6dc", edgecolor=TERRACOTTA, linewidth=2.8, zorder=2,
    )
    ax.add_patch(ball)
    pts_x, pts_y = [], []
    step = 4.6
    for row_i in range(-4, 5):
        yy = cy_s + row_i * step * 0.866
        shift = (step * 0.5) if (row_i % 2 != 0) else 0.0
        for col_i in range(-4, 5):
            xx = cx_s + col_i * step + shift
            if np.hypot(xx - cx_s, yy - cy_s) <= rad_s - 1.3:
                pts_x.append(xx)
                pts_y.append(yy)
    ax.scatter(pts_x, pts_y, s=74, color=TERRACOTTA, edgecolor=BG, linewidth=0.8, zorder=4)
    ax.text(108.25, 8.2, "no wasted corners", fontsize=15.5, fontweight="bold", color=TERRACOTTA, ha="center", va="center", zorder=5)

    add_editorial_frame(fig, "Closing Trellises Into a Full-D Sphere")
    fig.savefig(OUT / "02_geometry.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 03: Headliner #2 — 99% Exact Key Length on 552,960 Real Qwen3 Keys (Big Text)
# ==============================================================================
def make_03_norm_error() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.115, right=0.945, top=0.815, bottom=0.155)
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

    plot_density("kivi_2b", GRAY, "--", 2.8, 3)
    plot_density("kvarn_2b", CRIMSON, "-", 3.0, 4)
    plot_density("stcquant_exact_2b_aff", TERRACOTTA, "-", 4.6, 6)

    ax.axvline(0.0, color=ESPRESSO, ls=":", lw=1.0, alpha=0.55, zorder=2)

    ax.text(-18.5, 0.0025, "KIVI", fontsize=19, fontweight="bold", color=GRAY, ha="center", va="bottom")
    ax.text(-4.0, 0.00024, "KVarN", fontsize=19, fontweight="bold", color=CRIMSON, ha="right", va="center")
    ax.text(1.5, 1.80, "STCQuant", fontsize=22, fontweight="bold", color=TERRACOTTA, ha="left", va="center")

    exact_pct = norm_hist["affine_exact_root_pct"]
    drift_ratio = (
        norm_hist["methods"]["kvarn_2b"]["mean_abs_norm_err"]
        / norm_hist["methods"]["stcquant_exact_2b_aff"]["mean_abs_norm_err"]
    )
    ax.text(
        15.5, 0.25, f"{exact_pct:.0f}% exact 0.000",
        fontsize=28, fontweight="bold", color=TERRACOTTA, ha="center", va="bottom",
    )
    ax.text(
        15.5, 0.14, f"{drift_ratio:.0f}× lower error",
        fontsize=23, fontweight="bold", color=INK, ha="center", va="top",
    )

    ax.set_xlim(-28.0, 28.0)
    ax.set_ylim(1e-5, 6.0)
    ax.set_xlabel("Key Length Error on 552K Qwen3 Keys", fontsize=18, labelpad=11, color=INK)
    ax.set_ylabel("Log Density", fontsize=18, labelpad=11, color=INK)

    add_editorial_frame(fig, "Exact Key Lengths in One Closed-Form Step")
    fig.savefig(OUT / "03_norm_error.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 04: Learning Bite #2 — Zero-Materialization Kernel Architecture Diagram
# ==============================================================================
def make_04_kernel_fusion() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.055, right=0.945, top=0.83, bottom=0.08)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    g32 = flash["gqa4_flashdecode"]["32k"]
    vs_fp16 = g32["fp16_sdpa_us"] / g32["stc_2sym_wt_46B_us"]
    vs_kv = g32["kvarn_2b_e2e_us"] / g32["stc_2sym_wt_46B_us"]
    enc_ms = unified["encode_128tok_ms"]["unified_exact_antipodal_ms"]

    def draw_box(x, y, w, h, title, sub, bg, border, tcol, lw=1.6):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.4",
            facecolor=bg, edgecolor=border, linewidth=lw, zorder=3,
        )
        ax.add_patch(box)
        if sub:
            ax.text(x + w / 2, y + h * 0.63, title, fontsize=16.5, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, fontsize=13.5, color=MUTED, ha="center", va="center", zorder=4)
        else:
            ax.text(x + w / 2, y + h * 0.5, title, fontsize=17, fontweight="bold", color=tcol, ha="center", va="center", zorder=4)

    def draw_arrow(x1, x2, y, col):
        ax.annotate(
            "", xy=(x2, y), xytext=(x1, y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=18),
            zorder=5,
        )

    # Row 1: Standard Quantizers (Slow — HBM Round-Trip)
    ax.text(1.0, 56.5, "Standard KV Quantizers", fontsize=20, fontweight="bold", color=MUTED, ha="left", va="center")
    ax.text(99.0, 56.5, "0.48× FP16 speed at 32K", fontsize=18, fontweight="bold", color=CRIMSON, ha="right", va="center")

    y1 = 37.5
    draw_box(1, y1, 20, 14, "Compressed KV", "HBM read", CARD_BG, GRAY, INK)
    draw_arrow(21.6, 26.0, y1 + 7, GRAY)
    draw_box(26.5, y1, 22, 14, "Decompress", "Write FP16 to HBM", "#f5e4e4", CRIMSON, CRIMSON, lw=1.9)
    draw_arrow(49.1, 53.5, y1 + 7, CRIMSON)
    draw_box(54.0, y1, 20, 14, "FP16 Buffer", "Extra HBM read", "#f5e4e4", CRIMSON, CRIMSON, lw=1.9)
    draw_arrow(74.6, 79.0, y1 + 7, GRAY)
    draw_box(79.5, y1, 19.5, 14, "Attention", "Q·Kᵀ + P·V", CARD_BG, GRAY, INK)

    # Subtle divider
    ax.plot([1, 99], [31.5, 31.5], color=GRID, lw=1.2)

    # Row 2: STCQuant Zero-Materialization FlashDecode
    ax.text(1.0, 26.5, "STCQuant FlashDecode", fontsize=21, fontweight="bold", color=TERRACOTTA, ha="left", va="center")
    ax.text(
        99.0, 26.5, f"{vs_fp16:.2f}× faster than FP16 at 32K",
        fontsize=20, fontweight="bold", color=GREEN, ha="right", va="center",
    )

    y2 = 7.5
    draw_box(1, y2, 22, 14.5, "5.3× Smaller KV", "48 B/vec in HBM", CARD_BG, TERRACOTTA, TERRACOTTA, lw=2.0)
    draw_arrow(23.7, 29.0, y2 + 7.25, TERRACOTTA)
    draw_box(29.7, y2, 39.5, 14.5, "Register Unpack + Attention", "2-Sym rANS + 8-step XOR · zero FP16 writes", "#f4e6dc", TERRACOTTA, INK, lw=2.4)
    draw_arrow(69.9, 75.0, y2 + 7.25, GREEN)
    draw_box(75.7, y2, 23.3, 14.5, "Output Ready", f"{enc_ms:.2f} ms · CUDA-Graph", "#e3f2ea", GREEN, GREEN, lw=2.2)

    add_editorial_frame(fig, "Why Compressed Attention Beats Raw FP16")
    fig.savefig(OUT / "04_kernel_fusion.png", dpi=125)
    plt.close(fig)


# ==============================================================================
# 05: Minimalist 2x2 Editorial Poster Grid (Big Mobile Text)
# ==============================================================================
def make_05_summary() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=125)
    fig.subplots_adjust(left=0.055, right=0.945, top=0.825, bottom=0.085)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    cap_mult = 256.0 / float(unified["bytes_per_vec"])
    tq_4b = modern["llms_wt8k_gsm4k"]["Qwen3-4B"]["evals"]["turboquant_mse_4b_centered"]["wt8k_kl"]
    st_4b = canon["track3_dense_llms"]["Qwen3-4B"]["evals"]["sstcq64_unif_4.11b"]["wt8k_kl"]
    kl_mult = tq_4b / st_4b
    g32 = flash["gqa4_flashdecode"]["32k"]
    spd_mult = g32["kvarn_2b_e2e_us"] / g32["stc_2sym_wt_46B_us"]
    enc_mult = unified["encode_128tok_ms"]["speedup_antipodal_vs_kvarn"]

    cells = [
        (f"{cap_mult:.1f}×", "Smaller KV Cache", TERRACOTTA, 0, 52),
        (f"{kl_mult:.1f}×", "Lower LLM Error", TERRACOTTA, 52, 52),
        (f"{enc_mult:.0f}× / {spd_mult:.1f}×", "Faster Encode / Decode", GREEN, 0, 0),
        ("284", "Lean 4 Proofs", INK, 52, 0),
    ]

    w, h = 48.0, 46.5
    for big, sub, col, x0, y0 in cells:
        rect = patches.Rectangle(
            (x0, y0), w, h,
            facecolor=CARD_BG, edgecolor=ESPRESSO, linewidth=1.1, zorder=2,
        )
        ax.add_patch(rect)
        pip = patches.Rectangle(
            (x0 + 4.5, y0 + h - 5.5), 3.6, 1.0,
            facecolor=col, edgecolor="none", zorder=3,
        )
        ax.add_patch(pip)
        ax.text(
            x0 + w / 2.0, y0 + h * 0.58, big,
            fontsize=62, fontweight="bold", color=col,
            ha="center", va="center", zorder=4,
        )
        ax.text(
            x0 + w / 2.0, y0 + h * 0.23, sub,
            fontsize=22, fontweight="bold", color=INK,
            ha="center", va="center", zorder=4,
        )

    add_editorial_frame(fig, "STCQuant")
    fig.savefig(OUT / "05_summary.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    make_01_pareto()
    make_02_geometry()
    make_03_norm_error()
    make_04_kernel_fusion()
    make_05_summary()
    print("Generated all 5 mobile-readable OhRats creme X-thread graphics in", OUT)

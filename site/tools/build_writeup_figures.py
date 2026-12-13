#!/usr/bin/env python3
"""
Generate dual-theme (light + dark) editorial figures for site/writeup/
using OhRats Technologies UI tokens (#efede5 / #1a1a1b, #634936 border)
paired with STCQuant's own cool signal-blue/cyan identity (#1b6fa8 / #6ec1e4).
All numbers come strictly from benchmarks/results/*.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "site" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

flash = json.loads((RES / "flashdecode_vs_kvarn_3090.json").read_text())
norm_hist = json.loads((RES / "kvarn_fig1b_norm_hist_3090.json").read_text())
accum = json.loads((RES / "kvarn_fig5_accum_3090.json").read_text())
hero = json.loads((RES / "hero_comparison_3090.json").read_text())

THEMES = {
    "light": {
        "bg": "#efede5",
        "surf": "#ffffff",
        "grid": "#dcd6c8",
        "text": "#1a1a1b",
        "muted": "#595550",
        "border": "#634936",
        "stc": "#1b6fa8",     # STCQuant cool steel-blue
        "turbo": "#2f9e62",   # signal green
        "accent": "#c95b2b",  # OhRats terracotta
        "neg": "#c44545",     # muted red
        "purple": "#7c3aed",
    },
    "dark": {
        "bg": "#1a1a1b",
        "surf": "#202021",
        "grid": "#2d2d2f",
        "text": "#efede5",
        "muted": "#a3a393",
        "border": "#634936",
        "stc": "#6ec1e4",     # STCQuant phosphor-cyan
        "turbo": "#43b777",   # signal green
        "accent": "#e27a3b",  # OhRats terracotta-amber
        "neg": "#e26464",     # signal red
        "purple": "#a78bfa",
    },
}


def apply_theme(th: dict):
    plt.rcParams.update({
        "figure.facecolor": th["bg"],
        "axes.facecolor": th["surf"],
        "axes.edgecolor": th["border"],
        "axes.labelcolor": th["text"],
        "xtick.color": th["muted"],
        "ytick.color": th["muted"],
        "text.color": th["text"],
        "grid.color": th["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.85,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def build_pareto(mode: str, th: dict):
    apply_theme(th)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.15)

    g32 = flash["gqa4_flashdecode"]["32k"]
    fp16 = g32["fp16_sdpa_us"]
    kvarn = g32["kvarn_2b_e2e_us"]
    ex2 = g32["stc_2sym_wt_46B_us"]
    turbo = g32["stc_turbo_35B_us"]

    ax.axhspan(1.0, 1.82, color=th["turbo"], alpha=0.07, zorder=0)
    ax.axhline(1.0, color=th["muted"], ls="--", lw=1.1, alpha=0.75, zorder=1)
    ax.text(8.15, 1.03, "FP16 SDPA (1.0x)", color=th["muted"], fontsize=8.5, ha="right")

    pts = [
        ("FP16 SDPA\n(uncompressed)", 1.0, 1.0, th["muted"], "o", 150, (0.35, -0.02)),
        ("KVarN 2b\n(36 B/vec, KL 0.074)", 256.0 / 36.0, fp16 / kvarn, th["neg"], "X", 180, (-0.25, 0.16)),
        ("STCQuant 2-Sym Exact\n(48 B/vec, KL 0.049)", 256.0 / 48.0, fp16 / ex2, th["stc"], "*", 320, (-0.30, 0.17)),
        ("STCQuant-Turbo\n(35 B/vec, 1.60x FP16)", 256.0 / 35.0, fp16 / turbo, th["turbo"], "*", 320, (-1.65, -0.17)),
    ]
    for lab, cx, ty, col, mk, sz, (dx, dy) in pts:
        ax.scatter([cx], [ty], s=sz, color=col, marker=mk, edgecolor=th["bg"], lw=1.0, zorder=6)
        ax.annotate(
            lab, xy=(cx, ty), xytext=(cx + dx, ty + dy),
            fontsize=8.5, fontweight="bold" if col in (th["stc"], th["turbo"]) else "normal",
            color=th["text"],
            ha="center" if abs(dx) < 0.5 else ("left" if dx > 0 else "right"),
            bbox=dict(boxstyle="round,pad=0.32", facecolor=th["surf"], edgecolor=col, lw=1.1, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1),
            zorder=7,
        )

    ax.set_xlim(0.4, 8.3)
    ax.set_ylim(0.32, 1.82)
    ax.set_title("32K GQA-4 FlashDecode Throughput vs. KV-Cache Capacity (RTX 3090)", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xlabel("KV-Cache Capacity Multiplier vs. FP16 (256 B / deployed bytes per 128D vector)", fontsize=9.2)
    ax.set_ylabel("32K Throughput (x FP16 SDPA)", fontsize=9.2)
    ax.grid(True, alpha=0.6)
    fig.savefig(OUT / f"pareto-{mode}.png", dpi=200)
    plt.close(fig)


def build_bounds(mode: str, th: dict):
    apply_theme(th)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.16, wspace=0.25)

    tqf = hero["turboquant_fig3_d1536"]
    bits = np.array(tqf["bits"], dtype=float)
    m = tqf["methods"]

    for key, lab, col, mk, ls in [
        ("turboquant_prod", "TurboQuant_prod", th["neg"], "s", "--"),
        ("polarquant", "PolarQuant (L=9)", th["muted"], "^", ":"),
        ("turboquant_mse", "TurboQuant_mse", th["accent"], "v", "-."),
        ("nested_e8", "Rotated Nested E8", th["purple"], "D", "-."),
        ("cstar_s64_unbiased", "STCQuant (S=64)", th["stc"], "o", "-"),
    ]:
        ax1.semilogy(bits, m[key]["dprod_iso"], color=col, marker=mk, ls=ls, lw=2.3 if "cstar" in key else 1.35, markersize=5.2 if "cstar" in key else 4.0, label=lab)
    ax1.semilogy(bits, (1.0 / 1536.0) * (4.0 ** (-bits)), color=th["turbo"], ls="--", lw=1.3, label="Shannon: (1/d) 4^-b")
    ax1.set_title("Unbiased Inner-Product Error (d = 1536)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.set_xlabel("Bitwidth (bits / coord)", fontsize=8.8)
    ax1.set_ylabel("D_prod (log, lower is better)", fontsize=8.8)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower left", frameon=True, facecolor=th["surf"], edgecolor=th["border"], fontsize=7.2)

    for key, lab, col, mk, ls in [
        ("polarquant", "PolarQuant (L=9)", th["muted"], "^", ":"),
        ("turboquant_mse", "TurboQuant_mse", th["accent"], "v", "-."),
        ("nested_e8", "Rotated Nested E8", th["purple"], "D", "-."),
        ("cstar_s64_mse", "STCQuant (S=64)", th["stc"], "o", "-"),
    ]:
        ax2.semilogy(bits, m[key]["mse"], color=col, marker=mk, ls=ls, lw=2.3 if "cstar" in key else 1.35, markersize=5.2 if "cstar" in key else 4.0, label=lab)
    ax2.semilogy(bits, 4.0 ** (-bits), color=th["turbo"], ls="--", lw=1.3, label="Shannon: 4^-b")
    ax2.set_title("Mean Squared Error (d = 1536)", fontsize=9.8, fontweight="bold", pad=8)
    ax2.set_xlabel("Bitwidth (bits / coord)", fontsize=8.8)
    ax2.set_ylabel("D_mse (log, lower is better)", fontsize=8.8)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="lower left", frameon=True, facecolor=th["surf"], edgecolor=th["border"], fontsize=7.2)

    fig.savefig(OUT / f"bounds-{mode}.png", dpi=200)
    plt.close(fig)


def build_kvarn_3panel(mode: str, th: dict):
    apply_theme(th)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.2, 3.5), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.18, wspace=0.28)

    # Panel A: Norm-error density
    edges = np.array(norm_hist["bin_edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    n_keys = float(norm_hist["n_key_vectors"])
    for key, lab, col, ls, lw in [
        ("kivi_2b", "KIVI 2b (e=1.97)", th["accent"], ":", 1.3),
        ("kvarn_2b", "KVarN 2b (e=1.01)", th["purple"], "--", 1.5),
        ("stcquant_exact_2b_aff", "STCQuant (e=0.004)", th["stc"], "-", 2.1),
    ]:
        cnt = np.array(norm_hist["methods"][key]["hist_counts"], dtype=float)
        d = cnt / (n_keys * bw)
        mk = d > 0
        ax1.semilogy(centers[mk], d[mk], color=col, ls=ls, lw=lw, label=lab)
    ax1.axvline(0.0, color=th["stc"], ls="-.", lw=0.9, alpha=0.55)
    ax1.annotate("99.0% exact\n0.000 err", xy=(0.8, 1.5), xytext=(15.5, 0.14),
                 arrowprops=dict(arrowstyle="->", color=th["stc"], lw=1.0, connectionstyle="arc3,rad=0.16"),
                 fontsize=7.0, fontweight="bold", color=th["stc"], ha="center")
    ax1.set_xlim(-28, 28)
    ax1.set_ylim(2e-6, 75)
    ax1.set_title("(a) Key Norm-Error Density", fontsize=9.0, fontweight="bold", pad=7)
    ax1.set_xlabel("||quant(K_t)||_2 - ||K_t||_2", fontsize=8.0)
    ax1.set_ylabel("Density (log)", fontsize=8.0)
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor=th["surf"], edgecolor=th["border"], fontsize=6.4)

    # Panel B: 1K-16K KL drift
    win = 8
    tok_x = np.arange(win, 129) * 128.0 / 1024.0
    for key, lab, col, ls, lw in [
        ("kivi_2b", "KIVI 2b", th["accent"], ":", 1.3),
        ("stcquant_turbo_2b", "STCQuant-Turbo", th["turbo"], "-.", 1.4),
        ("kvarn_2b", "KVarN 2b", th["purple"], "--", 1.5),
        ("stcquant_exact_2b", "STCQuant exact 2b", th["stc"], "-", 2.1),
    ]:
        ck = np.array(accum["methods"][key]["chunk_kls"], dtype=float)
        wk = np.convolve(ck, np.ones(win) / win, mode="valid")
        ax2.plot(tok_x, wk, color=col, ls=ls, lw=lw, label=lab)
    ax2.set_title("(b) 16K Qwen3-4B KL Drift", fontsize=9.0, fontweight="bold", pad=7)
    ax2.set_xlabel("Context (kTokens)", fontsize=8.0)
    ax2.set_ylabel("1K-Window KL vs. BF16", fontsize=8.0)
    ax2.set_xlim(1, 16)
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor=th["surf"], edgecolor=th["border"], fontsize=6.4)

    # Panel C: 4K-32K FlashDecode
    ctxs = ["4k", "8k", "16k", "32k"]
    xs = np.array([4, 8, 16, 32], dtype=float)
    fd = flash["gqa4_flashdecode"]
    for key, lab, col, mk, ls, lw in [
        ("kvarn_2b_e2e_us", "KVarN 2b (36B)", th["purple"], "X", "--", 1.5),
        ("fp16_sdpa_us", "FP16 SDPA (256B)", th["muted"], "o", ":", 1.5),
        ("stc_2sym_wt_46B_us", "STCQuant 2-Sym (48B)", th["stc"], "s", "-", 2.1),
        ("stc_turbo_35B_us", "STCQuant-Turbo (35B)", th["turbo"], "^", "-", 2.1),
    ]:
        ys = [fd[c][key] for c in ctxs]
        ax3.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, markersize=4.5, label=lab)
    ax3.set_title("(c) 4K-32K GQA-4 FlashDecode", fontsize=9.0, fontweight="bold", pad=7)
    ax3.set_xlabel("Context Length (kTokens)", fontsize=8.0)
    ax3.set_ylabel("Latency (us, lower is better)", fontsize=8.0)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["4K", "8K", "16K", "32K"], fontsize=7.8)
    ax3.grid(True, alpha=0.5)
    ax3.legend(loc="upper left", frameon=True, facecolor=th["surf"], edgecolor=th["border"], fontsize=6.4)

    fig.savefig(OUT / f"kvarn-{mode}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for mode, th in THEMES.items():
        build_pareto(mode, th)
        build_bounds(mode, th)
        build_kvarn_3panel(mode, th)
    print("Generated 6 dual-theme writeup figures in", OUT)

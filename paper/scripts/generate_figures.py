#!/usr/bin/env python3
"""Generate every figure of paper/main.tex from benchmarks/results/*.json.

fig_wall.pdf   KL and top-1 agreement against model size, Water and Unsloth UD GGUF.
fig_alloc.pdf  Bits per weight by component and pruned experts for each Water tier.
fig_codec.pdf  Gap of the ECTCQ code to the Gaussian rate-distortion function.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "benchmarks", "results")
OUT = os.path.join(os.path.dirname(HERE), "figures")

WATER = "#0B6FB0"
UNSLOTH = "#D9541A"
FLOOR = "#555555"
TRUNK = "#0B6FB0"
ROUTED = "#2A9D8F"
ENGRAM = "#8E5DB0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E3E3E3",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def wall_rows():
    rows = sorted(load("qwen4_water_wall.json")["rows"], key=lambda r: r["size_gb"])
    base = load("qwen4_baselines.json")
    uns = sorted(base["unsloth_matched"].items(), key=lambda kv: kv[1]["size_gb"])
    floor = base["floors"]["cross_kernel_bf16"]["h200_vs_3090_ref"]
    return rows, uns, floor


def fig_wall():
    rows, uns, floor = wall_rows()
    ws = [r["size_gb"] for r in rows]
    us = [v["size_gb"] for _, v in uns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.35))
    a.plot(ws, [r["matched_kl_ref"] for r in rows], "-o", color=WATER, ms=3.2, lw=1.4, label="Water")
    a.plot(us, [v["matched_kl_mean"] for _, v in uns], "-s", color=UNSLOTH, ms=3.2, lw=1.4,
           label="Unsloth UD GGUF")
    a.axhline(floor["kl"], color=FLOOR, ls=":", lw=0.9)
    a.text(6, floor["kl"] * 0.955, "BF16 cross-kernel floor", ha="left", va="top", fontsize=6.5, color=FLOOR)
    a.set_yscale("log")
    a.set_ylim(0.021, 0.25)
    a.set_yticks([0.025, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2])
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylabel("KL to BF16 reference (nats/token)")
    a.set_xlabel("Model size (GB)")
    for name, v in uns:
        a.annotate(name.replace("UD-", ""), (v["size_gb"], v["matched_kl_mean"]), xytext=(3, 2),
                   textcoords="offset points", fontsize=5.5, color=UNSLOTH)
    a.legend(loc="upper right", frameon=False)

    b.plot(ws, [100 * r["matched_top1_ref"] for r in rows], "-o", color=WATER, ms=3.2, lw=1.4)
    b.plot(us, [v["matched_top1_percent"] for _, v in uns], "-s", color=UNSLOTH, ms=3.2, lw=1.4)
    b.axhline(100 * floor["top1"], color=FLOOR, ls=":", lw=0.9)
    b.set_ylabel("Top-1 agreement (%)")
    b.set_xlabel("Model size (GB)")
    for ax in (a, b):
        ax.set_xlim(5, 66)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "fig_wall.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_alloc():
    rows, _, _ = wall_rows()
    ws = [r["size_gb"] for r in rows]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 2.9), sharex=True,
                               gridspec_kw={"height_ratios": [2.0, 1.0]})
    a.plot(ws, [r["plan_summary"]["trunk"]["bpw"] for r in rows], "-o", color=TRUNK, ms=2.8, lw=1.2,
           label="Dense trunk")
    a.plot(ws, [r["plan_summary"]["routed"]["bpw"] for r in rows], "-s", color=ROUTED, ms=2.8, lw=1.2,
           label="Routed experts")
    a.plot(ws, [r["plan_summary"]["engram"]["bpw"] for r in rows], "-^", color=ENGRAM, ms=2.8, lw=1.2,
           label="N-gram table")
    a.set_ylabel("Bits per weight")
    a.legend(loc="upper left", frameon=False)
    b.bar(ws, [r["plan_summary"]["pruned_experts"] for r in rows], width=0.9, color=ROUTED, alpha=0.8)
    b.set_ylabel("Pruned experts")
    b.set_xlabel("Model size (GB)")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_alloc.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_codec():
    rows = [r for r in load("ectcq_slope_calibration.json")["rows"] if 0.4 < r["rate_bpw"] < 9.0]
    R = [r["rate_bpw"] for r in rows]
    gap = [10 * math.log10(r["nmse"] / 4 ** (-r["rate_bpw"])) for r in rows]
    fig, a = plt.subplots(figsize=(3.35, 1.55))
    a.plot(R, gap, "-o", color=WATER, ms=2.6, lw=1.2, label="ECTCQ, 256 states")
    a.axhline(10 * math.log10(math.pi * math.e / 6), color=FLOOR, ls=":", lw=0.9)
    a.text(0.5, 10 * math.log10(math.pi * math.e / 6) - 0.05, "uniform scalar quantizer, high rate (1.53 dB)",
           ha="left", va="top", fontsize=6.5, color=FLOOR)
    a.set_ylim(0, 1.7)
    a.set_xlabel("Rate (bits per sample)")
    a.set_ylabel("Gap to $D(R)$ (dB)")
    a.legend(loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_codec.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_wall()
    fig_alloc()
    fig_codec()
    print("wrote", ", ".join(sorted(f for f in os.listdir(OUT) if f.startswith("fig_"))))

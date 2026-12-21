#!/usr/bin/env python3
"""Generate every figure of paper/main.tex from benchmarks/results/*.json.

fig_wall.pdf   Hero 2-panel: (a) Fisher KL prediction law across six architectures;
               (b) single-GPU RTX 3090 fused decode throughput across model families.
fig_alloc.pdf  Everett Lagrangian vs. uniform rate allocation at matched 3.0b and 4.0b.
fig_codec.pdf  Fixed-rate Water operating ladder SNR vs. Gaussian R-D bound and ECTCQ.
"""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "benchmarks", "results")
OUT = os.path.join(os.path.dirname(HERE), "figures")

NAVY = "#0E2252"
BLUE = "#0B6FB0"
TEAL = "#1F8A70"
ORANGE = "#D9541A"
PURPLE = "#6C4AB6"
CRIMSON = "#8B1E24"
GRAY = "#5C6670"
BAND = "#DCE6F2"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


MODELS = [
    ("minicpm5_2b_calibration.json", "MiniCPM5-2B", BLUE, "o"),
    ("lfm3_omni_2b_calibration.json", "LFM3-Omni-2B", TEAL, "s"),
    ("d1_omni_2b_calibration.json", "d1-Omni-2B", PURPLE, "^"),
    ("qwen3_4b_calibration.json", "Qwen3-4B", ORANGE, "D"),
    ("qwen3_5_9b_calibration.json", "Qwen3.5-9B", CRIMSON, "v"),
    ("muse_glimmer_1_5_calibration.json", "Muse-30B", NAVY, "P"),
]


def is_everett_pack(model_name, pack):
    nm = pack["name"]
    if model_name == "Muse-30B":
        return nm in (
            "muse-1.5-everett-mid",
            "muse-1.5-everett-14.5g",
            "muse-1.5-everett-18.0g",
            "muse-1.5-everett-21.0g",
        )
    if model_name == "Qwen3-4B":
        return "everett-fisher" in nm
    return "everett" in nm


def fig_wall():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.05, 2.40), gridspec_kw={"width_ratios": [1.02, 1.14]}
    )

    # Panel (a): Predicted vs Measured KL (Fisher KL prediction law)
    xs = np.logspace(-3.3, 0.4, 120)
    ax1.fill_between(xs, xs * 0.7, xs * 1.4, color=BAND, alpha=0.65, linewidth=0, zorder=1)
    ax1.plot(xs, xs, "--", color=GRAY, lw=0.9, zorder=2, label=r"$y = x$")

    for fname, label, color, marker in MODELS:
        d = load(fname)
        pts = [p for p in d["packs"] if is_everett_pack(label, p)]
        px = [p["pred_kl_nats"] for p in pts]
        py = [p["meas_kl_nats"] for p in pts]
        ax1.scatter(px, py, s=22, color=color, marker=marker, zorder=4,
                    edgecolors="white", linewidths=0.35, label=label)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(6.0e-4, 2.3)
    ax1.set_ylim(1.4e-3, 3.0)
    ax1.set_xlabel("Predicted KL (nats/token)")
    ax1.set_ylabel("Measured KL (nats/token)")
    ax1.text(0.018, 0.0020, "0.7x to 1.4x band", fontsize=6.0, color=GRAY, ha="left", va="bottom")
    ax1.legend(loc="upper left", frameon=False, ncol=1, handletextpad=0.35,
               borderaxespad=0.25, labelspacing=0.22)

    # Panel (b): RTX 3090 single-GPU decode throughput (tok/s) at matched 3.0b and 4.0b
    rows = [
        ("LFM3-Omni-2B", "lfm3_omni_2b_calibration.json", "lfm3-omni-2b-everett-high", "lfm3-omni-2b-everett-mid", None),
        ("d1-Omni-2B", "d1_omni_2b_calibration.json", "d1-omni-2b-everett-high", "d1-omni-2b-everett-mid", None),
        ("MiniCPM5-2B", "minicpm5_2b_calibration.json", "minicpm5-2b-everett-high", "minicpm5-2b-everett-mid", None),
        ("Qwen3-4B", "qwen3_4b_calibration.json", "qwen3-4b-everett-fisher-2.42g", "qwen3-4b-everett-fisher-2.0g", None),
        ("Qwen3.5-9B", "qwen3_5_9b_calibration.json", "qwen3.5-9b-everett-high", "qwen3.5-9b-everett-mid", None),
        ("Muse-30B", "muse_glimmer_1_5_calibration.json", "muse-1.5-everett-14.5g", None, "dflash2_tree16_tok_s"),
    ]
    labels = [r[0] for r in rows][::-1]
    y = np.arange(len(rows))
    h = 0.25

    bf16_vals, w4_vals, w3_vals = [], [], []
    for _, fname, p4, p3, df_key in rows[::-1]:
        d = load(fname)
        by_name = {p["name"]: p for p in d["packs"]}
        bf16_vals.append(d["bf16"]["tok_s"] or 0.0)
        w4_vals.append(by_name[p4]["meas_tok_s"])
        if df_key:
            w3_vals.append(by_name[p4][df_key])
        else:
            w3_vals.append(by_name[p3]["meas_tok_s"])

    ax2.barh(y + h, bf16_vals, height=h, color="#B8C2CC", label="BF16", zorder=3)
    ax2.barh(y, w4_vals, height=h, color=BLUE, label="Water 4.0b (3.9b Muse)", zorder=3)
    ax2.barh(y - h, w3_vals, height=h, color=TEAL, label="Water 3.0b (DFlash-2*)", zorder=3)

    for i in range(len(rows)):
        if bf16_vals[i] > 0:
            ax2.text(bf16_vals[i] + 5, y[i] + h, f"{bf16_vals[i]:.0f}", va="center", ha="left", fontsize=5.3, color=GRAY)
        else:
            ax2.text(5, y[i] + h, "OOM", va="center", ha="left", fontsize=5.3, color=GRAY, style="italic")
        ax2.text(w4_vals[i] + 5, y[i], f"{w4_vals[i]:.0f}", va="center", ha="left", fontsize=5.5, color=NAVY)
        suf = "*" if i == 0 else ""
        ax2.text(w3_vals[i] + 5, y[i] - h, f"{w3_vals[i]:.0f}{suf}", va="center", ha="left", fontsize=5.5, color=TEAL)

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(0, 415)
    ax2.set_xlabel("Decode throughput (tokens/s, RTX 3090)")
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="lower right", frameon=False, borderaxespad=0.2, labelspacing=0.22)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "fig_wall.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_alloc():
    """Paired Everett vs Uniform KL reduction at matched 3.0b and 4.0b."""
    items = [
        ("MiniCPM5-2B", "minicpm5_2b_calibration.json", "minicpm5-2b-u3.0", "minicpm5-2b-everett-mid", "minicpm5-2b-u4.0", "minicpm5-2b-everett-high"),
        ("LFM3-Omni-2B", "lfm3_omni_2b_calibration.json", "lfm3-omni-2b-u3.0", "lfm3-omni-2b-everett-mid", "lfm3-omni-2b-u4.0", "lfm3-omni-2b-everett-high"),
        ("d1-Omni-2B", "d1_omni_2b_calibration.json", "d1-omni-2b-u3.0", "d1-omni-2b-everett-mid", "d1-omni-2b-u4.0", "d1-omni-2b-everett-high"),
        ("Qwen3-4B", "qwen3_4b_calibration.json", "qwen3-4b-u3.0", "qwen3-4b-everett-fisher-2.0g", "qwen3-4b-u4.0", "qwen3-4b-everett-fisher-2.42g"),
        ("Qwen3.5-9B", "qwen3_5_9b_calibration.json", "qwen3.5-9b-u3.0", "qwen3.5-9b-everett-mid", "qwen3.5-9b-u4.0", "qwen3.5-9b-everett-high"),
    ]
    labels = [it[0] for it in items]
    u3, e3, u4, e4 = [], [], [], []
    for _, fn, k_u3, k_e3, k_u4, k_e4 in items:
        by = {p["name"]: p["meas_kl_nats"] for p in load(fn)["packs"]}
        u3.append(by[k_u3])
        e3.append(by[k_e3])
        u4.append(by[k_u4])
        e4.append(by[k_e4])

    red3 = [100.0 * (1.0 - e / u) for u, e in zip(u3, e3)]
    red4 = [100.0 * (1.0 - e / u) for u, e in zip(u4, e4)]

    x = np.arange(len(items))
    w = 0.34
    fig, ax = plt.subplots(figsize=(3.35, 1.98))
    ax.bar(x - w / 2, red3, width=w, color=BLUE, label="Matched 3.0b")
    ax.bar(x + w / 2, red4, width=w, color=TEAL, label="Matched 4.0b")
    for i in range(len(items)):
        ax.text(x[i] - w / 2, red3[i] + 1.0, f"{red3[i]:.0f}%", ha="center", va="bottom", fontsize=5.6, color=NAVY)
        ax.text(x[i] + w / 2, red4[i] + 1.0, f"{red4[i]:.0f}%", ha="center", va="bottom", fontsize=5.6, color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=6.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel("KL reduction vs. uniform (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_alloc.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_codec():
    """Fixed-rate Water operating ladder SNR vs. Gaussian R-D bound and ECTCQ."""
    t_rates = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    t_mse = np.array([0.28500, 0.16200, 0.08551, 0.04394, 0.02424, 0.01378, 0.00760])
    s_rates = np.array([5.0, 6.0, 8.0])
    s_mse = np.array([0.00369, 0.00107, 0.00009])

    t_snr = -10.0 * np.log10(t_mse)
    s_snr = -10.0 * np.log10(s_mse)

    erows = [r for r in load("ectcq_slope_calibration.json")["rows"] if 0.9 <= r["rate_bpw"] <= 8.2]
    e_r = np.array([r["rate_bpw"] for r in erows])
    e_snr = -10.0 * np.log10(np.array([r["nmse"] for r in erows]))

    rs = np.linspace(0.8, 8.3, 100)
    rd_snr = 10.0 * np.log10(4.0 ** rs)

    fig, ax = plt.subplots(figsize=(3.35, 1.92))
    ax.plot(rs, rd_snr, ":", color=GRAY, lw=1.0, label=r"Gaussian R-D ($6.02 R$ dB)")
    ax.plot(e_r, e_snr, "--", color="#8C97A3", lw=1.0, label="Variable-rate ECTCQ")
    ax.plot(t_rates, t_snr, "-o", color=BLUE, ms=3.5, lw=1.35, label="2D trellis LUT (fixed-rate)")
    ax.plot(s_rates, s_snr, "-s", color=ORANGE, ms=3.5, lw=1.35, label="Clipped scalar RHT (fixed-rate)")

    ax.set_xlim(0.7, 8.35)
    ax.set_ylim(2, 52)
    ax.set_xlabel("Rate (bits per weight)")
    ax.set_ylabel(r"Gaussian SNR (dB, $-10\log_{10}\mathrm{MSE}$)")
    ax.legend(loc="upper left", frameon=False, fontsize=5.8, borderaxespad=0.2, labelspacing=0.22)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_codec.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_pareto():
    """Multi-model Pareto curves: Pack size (GiB) vs KL and Top-1 across six models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.26))

    def is_uniform_pack(model_name, pack):
        nm = pack["name"]
        if model_name == "Muse-30B":
            return nm == "muse-1.5-u3.0"
        return "-u3.0" in nm or "-u4.0" in nm

    for fname, label, color, marker in MODELS:
        d = load(fname)
        epts = sorted([p for p in d["packs"] if is_everett_pack(label, p)], key=lambda p: p["disk_gib"])
        upts = sorted([p for p in d["packs"] if is_uniform_pack(label, p)], key=lambda p: p["disk_gib"])

        gx = [p["disk_gib"] for p in epts]
        kl = [p["meas_kl_nats"] for p in epts]
        t1 = [p["top1_pct"] for p in epts]

        ax1.plot(gx, kl, "-", color=color, lw=1.25, zorder=3)
        ax1.scatter(gx, kl, s=22, color=color, marker=marker, zorder=4,
                    edgecolors="white", linewidths=0.35, label=label)
        ax2.plot(gx, t1, "-", color=color, lw=1.25, zorder=3)
        ax2.scatter(gx, t1, s=22, color=color, marker=marker, zorder=4,
                    edgecolors="white", linewidths=0.35)

        if upts:
            ax1.scatter([p["disk_gib"] for p in upts], [p["meas_kl_nats"] for p in upts],
                        s=18, facecolors="none", edgecolors=color, marker=marker, linewidths=0.75, zorder=2)
            ax2.scatter([p["disk_gib"] for p in upts], [p["top1_pct"] for p in upts],
                        s=18, facecolors="none", edgecolors=color, marker=marker, linewidths=0.75, zorder=2)

    # One legend handle hint for hollow uniform markers
    ax1.scatter([], [], s=18, facecolors="none", edgecolors=GRAY, marker="o", linewidths=0.75, label="Uniform 3/4b")

    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xlim(1.32, 28.0)
        ax.set_xticks([1.5, 2, 3, 4, 6, 8, 12, 16, 24])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Total pack size (GiB, log scale)")

    ax1.set_yscale("log")
    ax1.set_ylim(1.5e-3, 3.2)
    ax1.set_ylabel("KL to BF16 (nats/token)")

    ax2.set_ylim(36, 101)
    ax2.set_ylabel("Top-1 agreement (%)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=7, frameon=False, fontsize=6.0, handletextpad=0.25, columnspacing=0.9)

    fig.tight_layout(w_pad=1.5, rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(OUT, "fig_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_kv():
    """KV cache quantization on Qwen3-4B: bit-plane vs scalar INT (KL & Top-1)."""
    d = load("qwen3_4b_kv_bitplane.json")
    by = {r["name"]: r for r in d["results"]}

    bp_keys = ["Bitplane-K2V2-BMS", "Bitplane-K3V2-BMS", "Bitplane-K4V2-BMS", "Bitplane-K4V4-BMS"]
    in_keys = ["INT-K2V2-BMS", "INT-K4V2-BMS", "INT-K4V4-BMS"]

    bp_x = [by[k]["stored_bits_per_val"] for k in bp_keys]
    bp_kl = [by[k]["kl_all_x1e3"] for k in bp_keys]
    bp_t1 = [by[k]["top1_all_pct"] for k in bp_keys]

    in_x = [by[k]["stored_bits_per_val"] for k in in_keys]
    in_kl = [by[k]["kl_all_x1e3"] for k in in_keys]
    in_t1 = [by[k]["top1_all_pct"] for k in in_keys]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.35, 2.65), sharex=True,
                                   gridspec_kw={"height_ratios": [1.08, 1.0]})

    ax1.plot(in_x, in_kl, "--s", color=ORANGE, ms=3.8, lw=1.25, label="Scalar INT")
    ax1.plot(bp_x, bp_kl, "-o", color=BLUE, ms=3.8, lw=1.35, label="Water bit-plane")
    ax1.set_yscale("log")
    ax1.set_ylim(0.85, 950)
    ax1.set_yticks([1, 3, 10, 30, 100, 400])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylabel(r"KL ($\times 10^{-3}$ nats)")
    ax1.legend(loc="upper right", frameon=False, fontsize=6.1)

    ax1.annotate("", xy=(2.33, bp_kl[0]), xytext=(2.33, in_kl[0]),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.75))
    ax1.text(2.29, math.sqrt(bp_kl[0] * in_kl[0]), r"17.8$\times$",
             fontsize=5.6, color=NAVY, ha="right", va="center", rotation=90)

    ax2.plot(in_x, in_t1, "--s", color=ORANGE, ms=3.8, lw=1.25)
    ax2.plot(bp_x, bp_t1, "-o", color=BLUE, ms=3.8, lw=1.35)
    ax2.set_ylim(74, 102)
    ax2.set_ylabel("Top-1 (%)")
    ax2.set_xlim(2.14, 4.62)
    ax2.set_xticks([2.4062, 2.9062, 3.4062, 4.4062])
    ax2.set_xticklabels(["2.41\n(K2V2)", "2.91\n(K3V2)", "3.41\n(K4V2)", "4.41\n(K4V4)"], fontsize=6.1)
    ax2.set_xlabel("Stored bits per value (incl. scales & means)")

    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(OUT, "fig_kv.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_wall()
    fig_alloc()
    fig_codec()
    fig_pareto()
    fig_kv()
    print("wrote", ", ".join(sorted(f for f in os.listdir(OUT) if f.startswith("fig_"))))

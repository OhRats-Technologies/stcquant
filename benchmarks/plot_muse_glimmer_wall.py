#!/usr/bin/env python3
"""Clean Pareto wall figures for Muse-Glimmer-1.5-30B Water Quants vs. Unsloth UD GGUF & Official NVFP4.

Figure 1 (muse_glimmer_water_wall[_dark].png):
  Two panels sharing the size axis (all bytes including 3.85 GB BF16 vision):
  Mean KL vs. BF16 (log scale) and Top-1 agreement (%) on matched 2,046-token WikiText-2.

Figure 2 (muse_glimmer_water_excess_kl_wall[_dark].png):
  Floor-subtracted excess KL above the measured BF16 1-ULP floor (KL - floor_kl, log scale).
"""
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SENS_PATH = "/home/fer/water_muse_out/sensitivities.json"

THEMES = {
    "light": dict(
        bg="#ffffff", ink="#191919", ink2="#5c5c5c", grid="#e7e7e7",
        s1="#0284c7", s2="#ea580c", s3="#9333ea", accent="#059669", suffix="",
    ),
    "dark": dict(
        bg="#191919", ink="#efefef", ink2="#a3a3a3", grid="#2e2e2e",
        s1="#38bdf8", s2="#fb923c", s3="#c084fc", accent="#34d399", suffix="_dark",
    ),
}


def _get_bf16_floor() -> float:
    if os.path.isfile(SENS_PATH):
        s = json.load(open(SENS_PATH))
        ctrls = [v["ctrl_kl"] for v in s.get("prefixes", {}).values() if v.get("ctrl_kl", 0) > 0]
        if ctrls:
            return float(statistics.median(ctrls))
    return 0.000356


def main():
    wdata = json.load(open(os.path.join(R, "muse_glimmer_water_matched_2x2048.json")))
    gdata = json.load(open(os.path.join(R, "muse_glimmer_matched_baselines.json")))["gguf_matched"]
    fl_kl = _get_bf16_floor()

    # Water Quants series (12.4G through 24.1G)
    w_rows = sorted(wdata["rows"], key=lambda r: r["total_size_gb"])
    w_kl = [(r["total_size_gb"], r["kl_mean"]) for r in w_rows]
    w_t1 = [(r["total_size_gb"], r["top1_percent"]) for r in w_rows]
    w_lbls = [f"{r['total_size_gb']:.1f}G" for r in w_rows]

    # Unsloth non-QAT GGUF Pareto curve (same BF16 source)
    non_qat_keys = ["UD-IQ2_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS"]
    u_rows = sorted((gdata[k] for k in non_qat_keys if k in gdata), key=lambda r: r["total_with_bf16_mmproj_gb"])
    u_kl = [(r["total_with_bf16_mmproj_gb"], r["kl_mean"]) for r in u_rows]
    u_t1 = [(r["total_with_bf16_mmproj_gb"], r["top1_percent"]) for r in u_rows]
    u_lbls = [r["name"].replace("UD-", "") for r in u_rows]

    # QAT checkpoints (Official NVFP4 & Unsloth UD-Q4_K_XL)
    qat_keys = ["UD-Q4_K_XL", "NVFP4"]
    q_rows = [gdata[k] for k in qat_keys if k in gdata]

    # Label offsets (points) tuned for zero overlap
    # Water points: 0:12.4G, 1:14.3G, 2:16.2G, 3:18.1G, 4:20.1G, 5:24.1G
    kl_w_off = {
        0: (8, 2),
        1: (-36, -6),
        2: (-38, -8),
        3: (-38, -8),
        4: (-38, -8),
        5: (-12, 9),
    }
    kl_u_off = {
        0: (7, 5),     # IQ2_XXS
        1: (7, 5),     # Q2_K_XL
        2: (7, 5),     # Q3_K_XL
        3: (7, -10),   # IQ4_XS
    }
    t1_w_off = {
        0: (8, -3),
        1: (-38, -4),
        2: (-38, 4),
        3: (-14, 9),
        4: (8, -2),
        5: (-12, -14),
    }
    t1_u_off = {
        0: (7, -10),   # IQ2_XXS
        1: (7, -11),   # Q2_K_XL
        2: (7, -12),   # Q3_K_XL
        3: (7, 5),     # IQ4_XS
    }

    for mode, t in THEMES.items():
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": t["ink"],
            "axes.labelcolor": t["ink2"],
            "xtick.color": t["ink2"],
            "ytick.color": t["ink2"],
        })

        # --- Figure 1: Two-panel Pareto Wall ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), facecolor=t["bg"])

        for ax in (ax1, ax2):
            ax.set_facecolor(t["bg"])
            for sd in ax.spines.values():
                sd.set_visible(False)
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(t["grid"])
            ax.grid(True, axis="y", color=t["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlim(11.4, 25.6)
            ax.set_xlabel("Model size (GB, all bytes incl. 3.85 GB BF16 vision)", labelpad=6)

        # Left Panel: Mean KL vs BF16
        ax1.axhline(fl_kl, color=t["ink2"], lw=1.1, ls=":", zorder=1)
        ax1.plot(*zip(*u_kl), color=t["s2"], lw=2.1, marker="s", ms=6.2, mec=t["bg"], mew=1.4, zorder=3,
                 label="Unsloth UD GGUF (non-QAT)")
        ax1.plot(*zip(*w_kl), color=t["s1"], lw=2.6, marker="o", ms=6.8, mec=t["bg"], mew=1.4, zorder=4,
                 label="Water Quants")
        for r in q_rows:
            x, y = r["total_with_bf16_mmproj_gb"], r["kl_mean"]
            ax1.scatter([x], [y], color=t["s3"], marker="D", s=46, edgecolors=t["bg"], linewidths=1.3, zorder=5,
                        label="Official NVFP4 / QAT Q4_K_XL" if r is q_rows[0] else None)
            lbl = "NVFP4 (official)" if r["name"] == "NVFP4" else "Q4_K_XL (QAT)"
            dx, dy = (7, -3) if r["name"] == "NVFP4" else (7, 4)
            ax1.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.9, color=t["s3"], fontweight="bold")

        ax1.set_yscale("log")
        ax1.set_ylim(0.00025, 0.55)
        ax1.set_yticks([0.0005, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax1.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax1.set_ylabel("Mean KL vs. BF16 (log scale, lower is better)", labelpad=6)
        ax1.text(11.7, fl_kl * 1.15, f"BF16 1-ULP floor ({fl_kl:.5f})",
                 ha="left", va="bottom", fontsize=8.2, color=t["ink2"])

        for idx, (dx, dy) in kl_w_off.items():
            x, y = w_kl[idx]
            ax1.annotate(w_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8.2, color=t["s1"], fontweight="bold")
        for idx, (dx, dy) in kl_u_off.items():
            x, y = u_kl[idx]
            ax1.annotate(u_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.9, color=t["s2"])

        # Right Panel: Top-1 Agreement
        ax2.plot(*zip(*u_t1), color=t["s2"], lw=2.1, marker="s", ms=6.2, mec=t["bg"], mew=1.4, zorder=3,
                 label="Unsloth UD GGUF (non-QAT)")
        ax2.plot(*zip(*w_t1), color=t["s1"], lw=2.6, marker="o", ms=6.8, mec=t["bg"], mew=1.4, zorder=4,
                 label="Water Quants")
        for r in q_rows:
            x, y = r["total_with_bf16_mmproj_gb"], r["top1_percent"]
            ax2.scatter([x], [y], color=t["s3"], marker="D", s=46, edgecolors=t["bg"], linewidths=1.3, zorder=5)
            lbl = "NVFP4" if r["name"] == "NVFP4" else "Q4_K_XL (QAT)"
            dx, dy = (7, -2) if r["name"] == "NVFP4" else (7, -11)
            ax2.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.9, color=t["s3"], fontweight="bold")

        ax2.set_ylim(73.0, 99.5)
        ax2.set_yticks([75, 80, 85, 90, 95, 98])
        ax2.set_ylabel("Top-1 agreement with BF16 (%)", labelpad=6)

        for idx, (dx, dy) in t1_w_off.items():
            x, y = w_t1[idx]
            ax2.annotate(w_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8.2, color=t["s1"], fontweight="bold")
        for idx, (dx, dy) in t1_u_off.items():
            x, y = u_t1[idx]
            ax2.annotate(u_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.9, color=t["s2"])

        h, l = ax1.get_legend_handles_labels()
        fig.legend([h[1], h[0], h[2]], [l[1], l[0], l[2]], loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 0.965), labelcolor=t["ink"], fontsize=10.2)
        fig.suptitle(
            "Muse-Glimmer-1.5-30B Water Quants vs. Unsloth UD GGUF & Official NVFP4 (matched 2,046-token WikiText-2)",
            y=1.025, color=t["ink"], fontsize=12.0, fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        out1 = os.path.join(R, f"muse_glimmer_water_wall{t['suffix']}.png")
        fig.savefig(out1, dpi=180, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig)
        print(out1)

        # --- Figure 2: Floor-Subtracted Excess KL Wall ---
        w_ex = [(s, max(k - fl_kl, 1e-5)) for s, k in w_kl]
        u_ex = [(s, max(k - fl_kl, 1e-5)) for s, k in u_kl]

        fig2, ax = plt.subplots(figsize=(9.2, 5.3), facecolor=t["bg"])
        ax.set_facecolor(t["bg"])
        for sd in ax.spines.values():
            sd.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(t["grid"])
        ax.grid(True, which="both", axis="y", color=t["grid"], lw=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

        ax.plot(*zip(*u_ex), color=t["s2"], lw=2.0, ls="--", marker="s", ms=6.2, mec=t["bg"], mew=1.4, zorder=3,
                label="Unsloth UD GGUF (non-QAT)")
        ax.plot(*zip(*w_ex), color=t["s1"], lw=2.6, marker="o", ms=6.8, mec=t["bg"], mew=1.4, zorder=4,
                label="Water Quants")
        for r in q_rows:
            x, y = r["total_with_bf16_mmproj_gb"], max(r["kl_mean"] - fl_kl, 1e-5)
            ax.scatter([x], [y], color=t["s3"], marker="D", s=46, edgecolors=t["bg"], linewidths=1.3, zorder=5,
                       label="Official NVFP4 / QAT Q4_K_XL" if r is q_rows[0] else None)
            lbl = "NVFP4 (official)" if r["name"] == "NVFP4" else "Q4_K_XL (QAT)"
            dx, dy = (7, -3) if r["name"] == "NVFP4" else (7, 4)
            ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.0, color=t["s3"], fontweight="bold")

        for idx, (dx, dy) in kl_w_off.items():
            x, y = w_ex[idx]
            ax.annotate(w_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.2, color=t["s1"], fontweight="bold")
        for idx, (dx, dy) in kl_u_off.items():
            x, y = u_ex[idx]
            ax.annotate(u_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.0, color=t["s2"])

        ax.set_yscale("log")
        ax.set_xlim(11.4, 25.6)
        ax.set_ylim(0.0015, 0.55)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("Model size (GB, all bytes incl. 3.85 GB BF16 vision)", labelpad=6)
        ax.set_ylabel(f"Excess KL above BF16 floor (KL - {fl_kl:.5f})", labelpad=6)
        ax.set_title("Muse-Glimmer-1.5-30B Water Quants: Floor-Subtracted Rate-Distortion Wall",
                     color=t["ink"], fontsize=11.5, fontweight="bold", pad=10)
        ax.legend(loc="upper right", frameon=False, labelcolor=t["ink"])
        fig2.tight_layout()
        out2 = os.path.join(R, f"muse_glimmer_water_excess_kl_wall{t['suffix']}.png")
        fig2.savefig(out2, dpi=180, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig2)
        print(out2)


if __name__ == "__main__":
    main()

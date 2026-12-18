#!/usr/bin/env python3
"""Clean Pareto wall figures for Qwen4-35B-A3B Water Quants vs. Unsloth UD GGUF.

Figure 1 (qwen4_pareto_wall[_dark].png):
  Two panels sharing the size axis: mean KL (log) and Top-1 agreement against BF16 reference.
  Clean 2-series comparison: Water Quants (OhRat) vs. Unsloth UD GGUF + BF16 cross-kernel floor.

Figure 2 (qwen4_water_excess_kl_wall[_dark].png):
  Floor-subtracted excess KL above the BF16 cross-kernel floor (KL - floor_kl, log scale).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#5c5c5c", grid="#e7e7e7",
                  s1="#0284c7", s2="#ea580c", accent="#059669", suffix=""),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#a3a3a3", grid="#2e2e2e",
                 s1="#38bdf8", s2="#fb923c", accent="#34d399", suffix="_dark"),
}


def main():
    w = json.load(open(os.path.join(R, "qwen4_pareto_wall.json")))
    plat = json.load(open(os.path.join(R, "qwen4_platonic_wall.json")))["rows"]
    floor = w["floors"]["cross_kernel_bf16"]["h200_vs_3090_ref"]
    fl_kl = floor["kl"]
    fl_t1 = 100.0 * floor["top1"]

    plat_sorted = sorted(plat, key=lambda r: r["size_gb"])
    plat_kl = [(r["size_gb"], r["matched_kl_ref"]) for r in plat_sorted]
    plat_t1 = [(r["size_gb"], 100.0 * r["matched_top1_ref"]) for r in plat_sorted]
    plat_lbls = [f"{r['size_gb']:.1f}G" for r in plat_sorted]

    uns_items = sorted(
        (v["size_gb"], v["matched_kl_mean"], v["matched_top1_percent"], k.replace("UD-", ""))
        for k, v in w["unsloth_matched"].items()
    )
    uns_kl = [(s, k) for s, k, _, _ in uns_items]
    uns_t1 = [(s, p) for s, _, p, _ in uns_items]
    uns_lbls = [lbl for _, _, _, lbl in uns_items]

    # Select clean non-overlapping label indices for Water Quants (skip 19.4G in dense cluster if needed, or place cleanly)
    # Points: 0:8.2, 1:10.2, 2:14.3, 3:17.1, 4:19.4, 5:20.8, 6:24.9, 7:30.7, 8:34.6, 9:37.7
    kl_water_offsets = {
        0: (7, 3),      # 8.2G
        1: (7, 2),      # 10.2G
        2: (-36, -3),   # 14.3G
        3: (-36, -3),   # 17.1G
        # skip 4 (19.4G) to avoid crowding between 17.1G and 20.8G
        5: (-36, -5),   # 20.8G
        6: (-16, -15),  # 24.9G
        7: (5, 7),      # 30.7G
        8: (-24, -15),  # 34.6G
        9: (6, -14),    # 37.7G
    }
    kl_uns_offsets = {
        0: (7, 2),      # IQ2_XS
        1: (7, 2),      # Q2_K_XL
        2: (7, 2),      # Q3_K_XL
        3: (7, 3),      # Q4_K_XL
        4: (4, 8),      # Q5_K_XL
        5: (4, 8),      # Q6_K_XL
        6: (-24, 10),   # Q8_K_XL
    }

    t1_water_offsets = {
        0: (7, -3),     # 8.2G
        1: (7, -3),     # 10.2G
        2: (-36, 3),    # 14.3G
        3: (-36, 4),    # 17.1G
        # skip 4 (19.4G)
        5: (-26, 8),    # 20.8G
        6: (-12, 8),    # 24.9G
        7: (-10, 8),    # 30.7G
        8: (-14, -14),  # 34.6G
        9: (7, -10),    # 37.7G
    }
    t1_uns_offsets = {
        0: (7, -4),     # IQ2_XS
        1: (7, -4),     # Q2_K_XL
        2: (7, -6),     # Q3_K_XL
        3: (7, -10),    # Q4_K_XL
        4: (4, -12),    # Q5_K_XL
        5: (4, -12),    # Q6_K_XL
        6: (-22, -14),  # Q8_K_XL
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
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), facecolor=t["bg"])

        for ax in (ax1, ax2):
            ax.set_facecolor(t["bg"])
            for sd in ax.spines.values():
                sd.set_visible(False)
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(t["grid"])
            ax.grid(True, axis="y", color=t["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlim(4, 67)
            ax.set_xlabel("Model size (GB, all bytes counted)", labelpad=6)

        # Left Panel: KL Divergence
        ax1.axhline(fl_kl, color=t["ink2"], lw=1.1, ls=":", zorder=1)
        ax1.plot(*zip(*uns_kl), color=t["s2"], lw=2.1, marker="s", ms=6, mec=t["bg"], mew=1.4, zorder=3,
                 label="Unsloth UD GGUF (matched)")
        ax1.plot(*zip(*plat_kl), color=t["s1"], lw=2.5, marker="o", ms=6.5, mec=t["bg"], mew=1.4, zorder=4,
                 label="Water Quants (OhRat, fully open)")

        ax1.set_yscale("log")
        ax1.set_ylim(0.019, 0.28)
        ax1.set_yticks([0.025, 0.035, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25])
        ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        ax1.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax1.set_ylabel("Mean KL vs. BF16 (log scale, lower is better)", labelpad=6)

        ax1.text(5.2, fl_kl * 0.91, f"BF16 cross-kernel floor ({fl_kl:.4f})",
                 ha="left", va="top", fontsize=8.3, color=t["ink2"])

        for idx, (dx, dy) in kl_water_offsets.items():
            x, y = plat_kl[idx]
            ax1.annotate(plat_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8.0, color=t["s1"], fontweight="bold")
        for idx, (dx, dy) in kl_uns_offsets.items():
            x, y = uns_kl[idx]
            ax1.annotate(uns_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.8, color=t["s2"])

        # Clean horizontal size-savings callout at Q8_K_XL level
        ax1.annotate("", xy=(35.1, uns_kl[-1][1]), xytext=(61.6, uns_kl[-1][1]),
                     arrowprops=dict(arrowstyle="<->", color=t["accent"], lw=1.4))
        ax1.text(48.3, uns_kl[-1][1] * 1.06, "1.80x smaller than Q8_K_XL",
                 ha="center", va="bottom", fontsize=8.2, color=t["accent"], fontweight="bold")

        # Right Panel: Top-1 Agreement
        ax2.axhline(fl_t1, color=t["ink2"], lw=1.1, ls=":", zorder=1)
        ax2.plot(*zip(*uns_t1), color=t["s2"], lw=2.1, marker="s", ms=6, mec=t["bg"], mew=1.4, zorder=3,
                 label="Unsloth UD GGUF (matched)")
        ax2.plot(*zip(*plat_t1), color=t["s1"], lw=2.5, marker="o", ms=6.5, mec=t["bg"], mew=1.4, zorder=4,
                 label="Water Quants (OhRat, fully open)")

        ax2.set_ylim(79.5, 95.0)
        ax2.set_ylabel("Top-1 agreement with BF16 (%)", labelpad=6)
        ax2.text(5.2, fl_t1 + 0.35, f"BF16 cross-kernel floor ({fl_t1:.2f}%)",
                 ha="left", va="bottom", fontsize=8.3, color=t["ink2"])

        for idx, (dx, dy) in t1_water_offsets.items():
            x, y = plat_t1[idx]
            ax2.annotate(plat_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8.0, color=t["s1"], fontweight="bold")
        for idx, (dx, dy) in t1_uns_offsets.items():
            x, y = uns_t1[idx]
            ax2.annotate(uns_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                         fontsize=7.8, color=t["s2"])

        h, l = ax1.get_legend_handles_labels()
        fig.legend([h[1], h[0]], [l[1], l[0]], loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.97), labelcolor=t["ink"], fontsize=10.5)
        fig.suptitle("Qwen4-35B-A3B Water Quants vs. Unsloth UD GGUF (matched 2,046-token WikiText protocol)",
                     y=1.03, color=t["ink"], fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        out = os.path.join(R, f"qwen4_pareto_wall{t['suffix']}.png")
        fig.savefig(out, dpi=180, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig)
        print(out)

        # --- Figure 2: Floor-Subtracted Excess KL Wall ---
        w_ex = [(s, max(k - fl_kl, 1e-5)) for s, k in plat_kl]
        u_ex = [(s, max(k - fl_kl, 1e-5)) for s, k in uns_kl]

        fig2, ax = plt.subplots(figsize=(8.8, 5.2), facecolor=t["bg"])
        ax.set_facecolor(t["bg"])
        for sd in ax.spines.values():
            sd.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(t["grid"])
        ax.grid(True, which="both", axis="y", color=t["grid"], lw=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

        ax.plot(*zip(*u_ex), color=t["s2"], lw=2.0, ls="--", marker="s", ms=6, mec=t["bg"], mew=1.4, zorder=3,
                label="Unsloth UD GGUF (matched)")
        ax.plot(*zip(*w_ex), color=t["s1"], lw=2.5, marker="o", ms=6.5, mec=t["bg"], mew=1.4, zorder=4,
                label="Water Quants (OhRat, fully open)")

        ex_water_offsets = {
            0: (7, 4), 1: (7, 4), 2: (7, 4), 3: (7, 4),
            5: (7, 4), 6: (7, 4), 7: (7, 4), 8: (-38, -4), 9: (7, -4),
        }
        for idx, (dx, dy) in ex_water_offsets.items():
            x, y = w_ex[idx]
            ax.annotate(plat_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.0, color=t["s1"], fontweight="bold")
        for idx, (x, y) in enumerate(u_ex):
            dx, dy = (-18, 8) if idx == len(u_ex) - 1 else (7, 4)
            ax.annotate(uns_lbls[idx], (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.8, color=t["s2"])

        ax.set_yscale("log")
        ax.set_xlim(5, 67)
        ax.set_ylim(1e-4, 0.30)
        ax.set_xlabel("Model size (GB, all bytes counted)", labelpad=6)
        ax.set_ylabel(f"Excess KL above BF16 floor (KL - {fl_kl:.5f})", labelpad=6)
        ax.set_title("Qwen4-35B-A3B Water Quants: Floor-Subtracted Rate-Distortion Wall",
                     color=t["ink"], fontsize=11.5, fontweight="bold", pad=10)
        ax.legend(loc="upper right", frameon=False, labelcolor=t["ink"])
        fig2.tight_layout()
        out2 = os.path.join(R, f"qwen4_water_excess_kl_wall{t['suffix']}.png")
        fig2.savefig(out2, dpi=180, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig2)
        print(out2)


if __name__ == "__main__":
    main()

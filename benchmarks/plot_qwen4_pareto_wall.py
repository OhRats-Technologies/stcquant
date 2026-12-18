#!/usr/bin/env python3
"""Line figures of the Qwen4-35B-A3B Water Quants Pareto wall (matched 2,046-token protocol).

Figure 1 (qwen4_pareto_wall[_dark].png):
  Panels share the size axis: mean KL (log) and Top-1 agreement against the stored BF16 reference.
  Series (3 clean curves, zero superseded clutter):
    1. Water Quants (OhRat, Probit-MM + nu=8 ECTCQ, zero heuristics)
    2. Unsloth UD GGUF (matched 2,046-token protocol)
    3. Ideal codec ceiling on prior F2BP allocation (same-bytes reference)
  The dotted line is the cross-kernel exact BF16 disagreement (H200 vs 3090 reference).

Figure 2 (qwen4_water_excess_kl_wall[_dark].png):
  Floor-subtracted excess KL above the BF16 cross-kernel floor (KL - floor_kl, log scale).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  s1="#0284c7", s2="#f47230", s3="#00b894", suffix=""),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 s1="#38bdf8", s2="#e76624", s3="#00a888", suffix="_dark"),
}


def main():
    w = json.load(open(os.path.join(R, "qwen4_pareto_wall.json")))
    runs = {x["name"]: x for x in json.load(open(os.path.join(R, "qwen4_breakthrough_matched_2046.json")))["results"]}
    plat = json.load(open(os.path.join(R, "qwen4_platonic_wall.json")))["rows"]
    floor = w["floors"]["cross_kernel_bf16"]["h200_vs_3090_ref"]

    plat_sorted = sorted(plat, key=lambda r: r["size_gb"])
    plat_kl = [(r["size_gb"], r["matched_kl_ref"]) for r in plat_sorted]
    plat_t1 = [(r["size_gb"], 100.0 * r["matched_top1_ref"]) for r in plat_sorted]
    plat_lbls = [f"{r['target_gb']:g}G" for r in plat_sorted]

    uns_items = sorted(
        (v["size_gb"], v["matched_kl_mean"], v["matched_top1_percent"], k.replace("UD-", ""))
        for k, v in w["unsloth_matched"].items()
    )
    uns = [(s, k, p) for s, k, p, _ in uns_items]

    wall_ideal = os.path.join(R, "qwen4_ideal_codec_wall.json")
    rows = json.load(open(wall_ideal))["rows"] if os.path.exists(wall_ideal) else w["ideal_ceiling"]
    ide = sorted((r["size_gb"],
                  runs[r["name"]]["matched_kl_mean"] + r["ideal_minus_actual_kl_run"],
                  100.0 * (runs[r["name"]]["matched_top1_agreement"] + r["ideal_minus_actual_t1_run"]))
                 for r in rows)
    ide_kl = [(p[0], p[1]) for i, p in enumerate(ide) if all(q[1] > p[1] for q in ide[:i])]
    ide_t1 = [(p[0], p[2]) for i, p in enumerate(ide) if all(q[2] < p[2] for q in ide[:i])]

    for mode, t in THEMES.items():
        plt.rcParams.update({"font.size": 10, "text.color": t["ink"], "axes.labelcolor": t["ink2"],
                             "xtick.color": t["ink2"], "ytick.color": t["ink2"]})

        # --- Figure 1: Two-panel Pareto Wall ---
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=t["bg"])
        panels = (
            (axes[0], plat_kl, [(s, k) for s, k, _ in uns], ide_kl,
             floor["kl"], "Mean KL vs BF16 (log scale, lower is better)"),
            (axes[1], plat_t1, [(s, p) for s, _, p in uns], ide_t1,
             100.0 * floor["top1"], "Top-1 agreement with BF16 (%)"),
        )
        for i, (ax, wall, un, idl, fl, ylab) in enumerate(panels):
            ax.set_facecolor(t["bg"])
            for sd in ax.spines.values():
                sd.set_visible(False)
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(t["grid"])
            ax.grid(True, axis="y", color=t["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.axhline(fl, color=t["ink2"], lw=1, ls=":", zorder=1)
            ax.plot(*zip(*un), color=t["s2"], lw=2, marker="s", ms=6, mec=t["bg"], mew=1.5, zorder=3,
                    label="Unsloth UD GGUF (matched)")
            ax.plot(*zip(*idl), color=t["s3"], lw=1.8, ls="--", marker="D", ms=5, mec=t["bg"], mew=1.3, zorder=4,
                    label="Ideal codec (prior F2BP allocation)")
            ax.plot(*zip(*wall), color=t["s1"], lw=2.4, marker="o", ms=6.5, mec=t["bg"], mew=1.5, zorder=5,
                    label="Water Quants (OhRat, Probit-MM)")
            ax.set_xlabel("Model size (GB, all bytes counted)")
            ax.set_ylabel(ylab)
            ax.set_xlim(4, 65)
            if i == 0:
                ax.set_yscale("log")
                ax.set_ylim(0.015, 0.45)
                ax.text(5, fl * 0.90, f"BF16 cross-kernel disagreement ({fl:.4f})", ha="left", va="top",
                        fontsize=8.5, color=t["ink2"])
                ax.annotate("Water 34.7G\n(beats Q8_K_XL)", wall[-2], xytext=(-10, 20),
                            textcoords="offset points", ha="right", color=t["s1"], fontsize=8.5,
                            arrowprops=dict(arrowstyle="->", color=t["s1"], lw=1.0))
                ax.annotate("Unsloth Q8_K_XL\n(62.3G)", un[-1], xytext=(-8, 16),
                            textcoords="offset points", ha="right", color=t["s2"], fontsize=8.5,
                            arrowprops=dict(arrowstyle="->", color=t["s2"], lw=1.0))
            else:
                ax.set_ylim(75, 96)
                ax.text(36, fl + 0.5, f"BF16 cross-kernel ({fl:.2f}%)", ha="left", va="bottom",
                        fontsize=8.5, color=t["ink2"])
                ax.annotate("Water 34.7G\n(92.82%)", wall[-2], xytext=(-10, -28),
                            textcoords="offset points", ha="right", color=t["s1"], fontsize=8.5,
                            arrowprops=dict(arrowstyle="->", color=t["s1"], lw=1.0))
                ax.annotate("Unsloth Q8_K_XL\n(62.3G, 92.81%)", un[-1], xytext=(-8, -28),
                            textcoords="offset points", ha="right", color=t["s2"], fontsize=8.5,
                            arrowprops=dict(arrowstyle="->", color=t["s2"], lw=1.0))
        h, l = axes[0].get_legend_handles_labels()
        order = [2, 0, 1]
        fig.legend([h[k] for k in order], [l[k] for k in order], loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 0.98), labelcolor=t["ink"])
        fig.suptitle("Qwen4-35B-A3B Water Quants Pareto Wall (matched 2,046-token WikiText protocol)",
                     y=1.04, color=t["ink"], fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = os.path.join(R, f"qwen4_pareto_wall{t['suffix']}.png")
        fig.savefig(out, dpi=150, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig)
        print(out)

        # --- Figure 2: Floor-Subtracted Excess KL Wall ---
        fl_kl = floor["kl"]
        w_ex = [(s, max(k - fl_kl, 1e-5)) for s, k in plat_kl]
        u_ex = [(s, max(k - fl_kl, 1e-5)) for s, k, _, _ in uns_items]

        fig2, ax = plt.subplots(figsize=(8.6, 5.0), facecolor=t["bg"])
        ax.set_facecolor(t["bg"])
        for sd in ax.spines.values():
            sd.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(t["grid"])
        ax.grid(True, which="both", axis="y", color=t["grid"], lw=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

        ax.plot(*zip(*u_ex), color=t["s2"], lw=2.0, ls="--", marker="s", ms=6, mec=t["bg"], mew=1.5, zorder=3,
                label="Unsloth UD GGUF (matched)")
        ax.plot(*zip(*w_ex), color=t["s1"], lw=2.4, marker="o", ms=6.5, mec=t["bg"], mew=1.5, zorder=4,
                label="Water Quants (OhRat, Probit-MM)")

        for (x, y), lbl in zip(w_ex, plat_lbls):
            dx, dy = (-36, -4) if lbl.startswith("34.") else (6, 5)
            ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.2, color=t["s1"], fontweight="bold")
        for (x, y), (_, _, _, ulbl) in zip(u_ex, uns_items):
            ax.annotate(ulbl, (x, y), xytext=(6, 4), textcoords="offset points",
                        fontsize=8.0, color=t["s2"])

        ax.set_yscale("log")
        ax.set_xlim(5, 67)
        ax.set_ylim(1e-4, 0.30)
        ax.set_xlabel("Model size (GB, all bytes counted)")
        ax.set_ylabel(f"Excess KL above BF16 floor (KL - {fl_kl:.5f})")
        ax.set_title("Qwen4-35B-A3B Water Quants: Floor-Subtracted Rate-Distortion Wall",
                     color=t["ink"], fontsize=11.5, pad=10)
        ax.legend(loc="upper right", frameon=False, labelcolor=t["ink"])
        fig2.tight_layout()
        out2 = os.path.join(R, f"qwen4_water_excess_kl_wall{t['suffix']}.png")
        fig2.savefig(out2, dpi=150, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig2)
        print(out2)


if __name__ == "__main__":
    main()

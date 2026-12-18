#!/usr/bin/env python3
"""Line figure of the Qwen4-35B-A3B Pareto wall from benchmarks/results/qwen4_pareto_wall.json.

Panels share the size axis: mean KL (log) and Top-1 agreement, both on the matched
2,046-token protocol against the stored BF16 reference. Series: STCQuant wall, matched
Unsloth UD GGUF, and the same-bytes ideal codec (wall value plus the paired in-run delta). Superseded runs
are faint points. The dotted line is the cross-kernel exact BF16 disagreement (two exact
BF16 forwards on different GPUs), a numerics reference, not a bound.
Writes benchmarks/results/qwen4_pareto_wall.png (light) and qwen4_pareto_wall_dark.png.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  s1="#257de0", s2="#f47230", s3="#00b894", faint="#bdbdbd", suffix=""),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 s1="#338ced", s2="#e76624", s3="#00a888", faint="#555555", suffix="_dark"),
}


def main():
    w = json.load(open(os.path.join(R, "qwen4_pareto_wall.json")))
    runs = {x["name"]: x for x in json.load(open(os.path.join(R, "qwen4_breakthrough_matched_2046.json")))["results"]}
    sup = [runs[s["name"]] for s in w["superseded"]]
    floor = w["floors"]["cross_kernel_bf16"]["h200_vs_3090_ref"]
    wall_kl = [(x["size_gb"], x["kl"]) for x in w["wall_kl"]]
    wall_t1 = [(x["size_gb"], 100 * x["top1"]) for x in w["wall_top1"]]
    uns = sorted((v["size_gb"], v["matched_kl_mean"], v["matched_top1_percent"]) for v in w["unsloth_matched"].values())
    # Ideal codec at each wall recipe: the wall's own measurement plus the paired ideal-minus-actual delta
    # (both paths scored against the same in-run BF16 pass). Scoring against the stored reference instead
    # adds cross-kernel noise of about 0.024 KL, which dominates above 35 GB.
    wall_ideal = os.path.join(R, "qwen4_ideal_codec_wall.json")
    rows = json.load(open(wall_ideal))["rows"] if os.path.exists(wall_ideal) else w["ideal_ceiling"]
    ide = sorted((r["size_gb"],
                  runs[r["name"]]["matched_kl_mean"] + r["ideal_minus_actual_kl_run"],
                  100 * (runs[r["name"]]["matched_top1_agreement"] + r["ideal_minus_actual_t1_run"]))
                 for r in rows)
    ide_kl = [(p[0], p[1]) for i, p in enumerate(ide) if all(q[1] > p[1] for q in ide[:i])]
    ide_t1 = [(p[0], p[2]) for i, p in enumerate(ide) if all(q[2] < p[2] for q in ide[:i])]

    for mode, t in THEMES.items():
        plt.rcParams.update({"font.size": 10, "text.color": t["ink"], "axes.labelcolor": t["ink2"],
                             "xtick.color": t["ink2"], "ytick.color": t["ink2"]})
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=t["bg"])
        panels = (
            (axes[0], wall_kl, [(s, k) for s, k, _ in uns], ide_kl,
             [(x["size_gb"], x["matched_kl_mean"]) for x in sup], floor["kl"], "Mean KL vs BF16 (log scale, lower is better)"),
            (axes[1], wall_t1, [(s, p) for s, _, p in uns], ide_t1,
             [(x["size_gb"], 100 * x["matched_top1_agreement"]) for x in sup], 100 * floor["top1"], "Top-1 agreement with BF16 (%)"),
        )
        for i, (ax, wall, un, idl, sp, fl, ylab) in enumerate(panels):
            ax.set_facecolor(t["bg"])
            for sd in ax.spines.values():
                sd.set_visible(False)
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(t["grid"])
            ax.grid(True, axis="y", color=t["grid"], lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.scatter(*zip(*sp), s=22, color=t["faint"], zorder=2, label="Superseded runs")
            ax.axhline(fl, color=t["ink2"], lw=1, ls=":", zorder=1)
            ax.plot(*zip(*un), color=t["s2"], lw=2, marker="s", ms=6, mec=t["bg"], mew=1.5, zorder=3, label="Unsloth UD GGUF (matched)")
            ax.plot(*zip(*idl), color=t["s3"], lw=2, ls="--", marker="D", ms=6, mec=t["bg"], mew=1.5, zorder=4, label="Ideal codec, same bytes")
            ax.plot(*zip(*wall), color=t["s1"], lw=2, marker="o", ms=6, mec=t["bg"], mew=1.5, zorder=5, label="STCQuant wall")
            ax.set_xlabel("Model size (GB, all bytes counted)")
            ax.set_ylabel(ylab)
            ax.set_xlim(0, 66)
            if i == 0:
                ax.set_yscale("log")
                ax.text(1, fl * 0.92, "BF16 cross-kernel disagreement", ha="left", va="top", fontsize=8.5, color=t["ink2"])
                ax.annotate("STCQuant", wall[2], xytext=(10, 6), textcoords="offset points", color=t["ink"], fontsize=9)
            else:
                ax.set_ylim(0, 100)
                ax.text(38, fl + 1.2, "BF16 cross-kernel disagreement", ha="left", va="bottom", fontsize=8.5, color=t["ink2"])
                ax.annotate("STCQuant", wall[4], xytext=(6, -16), textcoords="offset points", color=t["ink"], fontsize=9)
            ax.annotate("Unsloth", un[0], xytext=(4, -16) if i else (-4, -14), textcoords="offset points", ha="left" if i else "right", color=t["ink"], fontsize=9)
            ax.annotate("Ideal codec", idl[2], xytext=(-8, -6) if i == 0 else (-8, 4), textcoords="offset points",
                        ha="right", va="top" if i == 0 else "bottom", color=t["ink"], fontsize=9)
        h, l = axes[0].get_legend_handles_labels()
        order = [3, 1, 2, 0]
        fig.legend([h[k] for k in order], [l[k] for k in order], loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 0.98), labelcolor=t["ink"])
        fig.suptitle("Qwen4-35B-A3B Pareto wall, matched 2,046-token WikiText protocol", y=1.04, color=t["ink"], fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = os.path.join(R, f"qwen4_pareto_wall{t['suffix']}.png")
        fig.savefig(out, dpi=150, facecolor=t["bg"], bbox_inches="tight")
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()

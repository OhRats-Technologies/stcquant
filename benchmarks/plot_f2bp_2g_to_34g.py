#!/usr/bin/env python3
"""Generate a single combined PNG of all matched Qwen4-35B-A3B runs from
2 GB up to 34 GB (smallest to largest), comparing STCQuant / F2BP against
Unsloth Dynamic GGUF on Top-1 Agreement (left) and Mean KLD (right).

Writes benchmarks/results/f2bp_vs_unsloth_2g_to_34g.png.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pareto_top1(pts):
    out, best = [], -1.0
    for p in sorted(pts, key=lambda x: x["size_gb"]):
        if p["t1"] > best:
            out.append(p)
            best = p["t1"]
    return out


def pareto_kl(pts):
    out, best = [], float("inf")
    for p in sorted(pts, key=lambda x: x["size_gb"]):
        if p["kl"] < best:
            out.append(p)
            best = p["kl"]
    return out


def main():
    d = json.load(open("benchmarks/results/qwen4_breakthrough_matched_2046.json"))
    unsloth_pub = [
        p for p in json.load(open("benchmarks/results/unsloth_qwen4_gguf_reference.json"))["points"]
        if p["size_gb"] <= 35.5
    ]

    ours_all, rescue_pts, ablation_pts = [], [], []
    for r in d["results"]:
        if "matched_kl_mean" not in r or float(r["size_gb"]) > 35.0:
            continue
        t1 = float(r["matched_top1_agreement"])
        if t1 <= 1.0:
            t1 *= 100.0
        pt = {
            "name": r["name"],
            "size_gb": float(r["size_gb"]),
            "kl": float(r["matched_kl_mean"]),
            "t1": t1,
        }
        ours_all.append(pt)
        if r["name"].startswith("Rescue-"):
            rescue_pts.append(pt)
        elif r["name"].startswith("FarLands-"):
            ablation_pts.append(pt)

    unsloth_m = sorted(
        [
            {
                "name": k,
                "size_gb": float(v["size_gb"]),
                "kl": float(v["matched_kl_mean"]),
                "t1": float(v["matched_top1_percent"]),
            }
            for k, v in d["unsloth_matched_reference"].items()
            if float(v["size_gb"]) <= 35.5
        ],
        key=lambda x: x["size_gb"],
    )

    ours_sorted = sorted(ours_all, key=lambda x: x["size_gb"])
    p_t1 = pareto_top1(ours_sorted)
    p_kl = pareto_kl(ours_sorted)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6))

    # Panel 1: Top-1 Agreement (2 GB -> 34 GB)
    ax = axes[0]
    if unsloth_pub:
        ax.plot(
            [p["size_gb"] for p in unsloth_pub], [p["top1_agreement"] for p in unsloth_pub],
            "o--", color="#a7c7f5", linewidth=1.2, markersize=4.0, alpha=0.85,
            label="Unsloth published (<=35G)",
        )
    if unsloth_m:
        ax.plot(
            [p["size_gb"] for p in unsloth_m], [p["t1"] for p in unsloth_m],
            "D-", color="#1d5fc4", linewidth=2.2, markersize=6.8, zorder=4,
            label="Unsloth matched GGUF (2,046 tok)",
        )
        for p in unsloth_m:
            ax.annotate(
                p["name"].replace("UD-", ""), (p["size_gb"], p["t1"]),
                textcoords="offset points", xytext=(6, -13), fontsize=8.0,
                color="#1d5fc4", fontweight="bold",
            )

    ax.scatter(
        [p["size_gb"] for p in ours_sorted], [p["t1"] for p in ours_sorted],
        s=32, color="#e89a88", alpha=0.8, zorder=3,
        label="F2BP / STCQuant runs (2G to 34G)",
    )
    ax.plot(
        [p["size_gb"] for p in p_t1], [p["t1"] for p in p_t1],
        "s-", color="#d9482b", linewidth=2.6, markersize=6.5, zorder=5,
        label="F2BP / STCQuant Top-1 Pareto",
    )
    if rescue_pts:
        ax.scatter(
            [p["size_gb"] for p in rescue_pts], [p["t1"] for p in rescue_pts],
            marker="^", s=78, color="#8f1d0c", zorder=6,
            label="Far Lands Rescue (F2BP-1/m)",
        )
    if ablation_pts:
        ax.scatter(
            [p["size_gb"] for p in ablation_pts], [p["t1"] for p in ablation_pts],
            marker="x", s=64, linewidths=1.8, color="#666666", zorder=4,
            label="Prior Far Lands ablations",
        )

    ax.scatter([34.40], [94.18], marker="*", s=170, color="#0f766e", zorder=7,
               label="Solver-34G + rb_0.03 (1x pass)")
    ax.annotate("34G rb_0.03\n(94.18%)", (34.40, 94.18), textcoords="offset points",
                xytext=(-68, -10), fontsize=8.0, color="#0f766e", fontweight="bold")

    t1_labels = {
        "Rescue-2G-E0.25": ("2G", (7, -2)),
        "Rescue-4G": ("4G", (7, -2)),
        "Rescue-6G": ("6G", (7, -10)),
        "Rescue-8G": ("8G", (-26, 8)),
        "Rescue-10G": ("10G", (7, -10)),
        "Pself-R2.0-E1": ("14G", (-10, 8)),
        "Pself-G3D3E2-A0.5": ("20.6G", (-32, 8)),
        "Pself-G4D4E2-A0.5": ("24.6G", (5, -13)),
        "Pself-R4.5-E3": ("29.9G", (-24, 8)),
        "Solver-34G": ("34G base", (-46, -16)),
    }
    for p in ours_sorted:
        if p["name"] in t1_labels:
            txt, (dx, dy) = t1_labels[p["name"]]
            ax.annotate(
                txt, (p["size_gb"], p["t1"]),
                textcoords="offset points", xytext=(dx, dy), fontsize=8.0,
                color="#9a2712", fontweight="bold",
            )

    ax.axvline(13.94, color="#d9482b", linestyle=":", linewidth=1.0, alpha=0.55)
    ax.set_xlim(0.5, 36.5)
    ax.set_ylim(10, 98)
    ax.set_xlabel("Model size (GB, text weights, smallest to largest)")
    ax.set_ylabel("Top-1 agreement with BF16 (%)")
    ax.set_title("Top-1 Agreement vs Size (2 GB to 34 GB)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel 2: Mean KLD (log scale, 2 GB -> 34 GB)
    ax = axes[1]
    if unsloth_pub:
        ax.plot(
            [p["size_gb"] for p in unsloth_pub], [p["kl_mean"] for p in unsloth_pub],
            "o--", color="#a7c7f5", linewidth=1.2, markersize=4.0, alpha=0.85,
            label="Unsloth published (<=35G)",
        )
    if unsloth_m:
        ax.plot(
            [p["size_gb"] for p in unsloth_m], [p["kl"] for p in unsloth_m],
            "D-", color="#1d5fc4", linewidth=2.2, markersize=6.8, zorder=4,
            label="Unsloth matched GGUF (2,046 tok)",
        )
        for p in unsloth_m:
            ax.annotate(
                p["name"].replace("UD-", ""), (p["size_gb"], p["kl"]),
                textcoords="offset points", xytext=(6, 6), fontsize=8.0,
                color="#1d5fc4", fontweight="bold",
            )

    ax.scatter(
        [p["size_gb"] for p in ours_sorted], [p["kl"] for p in ours_sorted],
        s=32, color="#e89a88", alpha=0.8, zorder=3,
        label="F2BP / STCQuant runs (2G to 34G)",
    )
    ax.plot(
        [p["size_gb"] for p in p_kl], [p["kl"] for p in p_kl],
        "s-", color="#d9482b", linewidth=2.6, markersize=6.5, zorder=5,
        label="F2BP / STCQuant KLD Pareto",
    )
    if rescue_pts:
        ax.scatter(
            [p["size_gb"] for p in rescue_pts], [p["kl"] for p in rescue_pts],
            marker="^", s=78, color="#8f1d0c", zorder=6,
            label="Far Lands Rescue (F2BP-1/m)",
        )
    if ablation_pts:
        ax.scatter(
            [p["size_gb"] for p in ablation_pts], [p["kl"] for p in ablation_pts],
            marker="x", s=64, linewidths=1.8, color="#666666", zorder=4,
            label="Prior Far Lands ablations",
        )

    ax.scatter([34.40], [0.02923], marker="*", s=170, color="#0f766e", zorder=7,
               label="Solver-34G + rb_0.03 (0.0292)")
    ax.annotate("34G rb_0.03\n(0.0292)", (34.40, 0.02923), textcoords="offset points",
                xytext=(-68, -22), fontsize=8.0, color="#0f766e", fontweight="bold")

    kl_labels = {
        "Rescue-2G-E0.25": ("2G", (7, -2)),
        "Rescue-4G": ("4G", (7, -2)),
        "Rescue-6G": ("6G", (7, 4)),
        "Rescue-8G": ("8G", (-26, -13)),
        "Rescue-10G": ("10G", (7, -11)),
        "Pself-R2.0-E1": ("14G", (-10, -13)),
        "Pself-G3D3E2-A0.5": ("20.6G", (-32, -13)),
        "Pself-G4D4E2-A0.5": ("24.6G", (-26, -14)),
        "Pself-R4.5-E3": ("29.9G", (-26, -13)),
        "Solver-34G": ("34G base", (7, 6)),
    }
    for p in ours_sorted:
        if p["name"] in kl_labels:
            txt, (dx, dy) = kl_labels[p["name"]]
            ax.annotate(
                txt, (p["size_gb"], p["kl"]),
                textcoords="offset points", xytext=(dx, dy), fontsize=8.0,
                color="#9a2712", fontweight="bold",
            )

    ax.axvline(13.94, color="#d9482b", linestyle=":", linewidth=1.0, alpha=0.55)
    ax.set_yscale("log")
    ax.set_xlim(0.5, 36.5)
    ax.set_ylim(0.02, 8.0)
    ax.set_xlabel("Model size (GB, text weights, smallest to largest)")
    ax.set_ylabel("Mean KLD vs BF16 (log scale, lower is better)")
    ax.set_title("Mean KLD vs Size (2 GB to 34 GB)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Qwen4-35B-A3B Frontier (2 GB to 34 GB): STCQuant / F2BP vs Unsloth GGUF\n"
        "Exact matched 2,046-token protocol; 26 runs from 2 GB to 34.47 GB",
        fontsize=11.5,
    )
    fig.tight_layout()
    out_path = "benchmarks/results/f2bp_vs_unsloth_2g_to_34g.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"Wrote {out_path} (ours={len(ours_sorted)}, unsloth_matched={len(unsloth_m)})")


if __name__ == "__main__":
    main()

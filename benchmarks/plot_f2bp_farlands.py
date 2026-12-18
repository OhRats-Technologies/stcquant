#!/usr/bin/env python3
"""Plot the full Qwen4-35B-A3B matched 2,046-token frontier including the Far Lands
(2G, 4G, 8G, 10G) alongside 14G-62G F2BP and Unsloth Dynamic GGUF.

Writes benchmarks/results/f2bp_vs_unsloth_farlands.{png,svg}.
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
    unsloth_pub = json.load(open("benchmarks/results/unsloth_qwen4_gguf_reference.json"))["points"]

    ours_all, far_e0, far_e1 = [], [], []
    for r in d["results"]:
        if "matched_kl_mean" not in r:
            continue
        t1 = float(r["matched_top1_agreement"])
        if t1 <= 1.0:
            t1 *= 100.0
        pt = {
            "name": r["name"],
            "size_gb": float(r["size_gb"]),
            "kl": float(r["matched_kl_mean"]),
            "t1": t1,
            "r_eng": r.get("r_eng"),
        }
        ours_all.append(pt)
        if r["name"].startswith("FarLands-"):
            if r["name"].endswith("-E0"):
                far_e0.append(pt)
            else:
                far_e1.append(pt)

    unsloth_m = sorted(
        [
            {
                "name": k,
                "size_gb": float(v["size_gb"]),
                "kl": float(v["matched_kl_mean"]),
                "t1": float(v["matched_top1_percent"]),
            }
            for k, v in d["unsloth_matched_reference"].items()
        ],
        key=lambda x: x["size_gb"],
    )

    p_t1 = pareto_top1(ours_all)
    p_kl = pareto_kl(ours_all)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.2))

    # Panel 1: Top-1 Agreement (full 2G..62G)
    ax = axes[0]
    ax.plot(
        [p["size_gb"] for p in unsloth_pub], [p["top1_agreement"] for p in unsloth_pub],
        "o--", color="#9ec2f2", linewidth=1.2, markersize=3.8, alpha=0.85,
        label="Unsloth published (11-set, non-matched)",
    )
    ax.plot(
        [p["size_gb"] for p in unsloth_m], [p["t1"] for p in unsloth_m],
        "D-", color="#1d5fc4", linewidth=2.2, markersize=6.8,
        label="Unsloth matched (2,046 tok, llama.cpp)",
    )
    for p in unsloth_m:
        dx, dy = (5, -13)
        if p["name"] == "UD-Q8_K_XL":
            dx, dy = (-36, -14)
        ax.annotate(p["name"].replace("UD-", ""), (p["size_gb"], p["t1"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=7.6, color="#1d5fc4", fontweight="bold")

    ax.plot(
        [p["size_gb"] for p in p_t1], [p["t1"] for p in p_t1],
        "s-", color="#d9482b", linewidth=2.5, markersize=6.6,
        label="F2BP matched Top-1 Pareto (2G to 62G)",
    )
    if far_e0:
        far_e0_s = sorted(far_e0, key=lambda x: x["size_gb"])
        ax.scatter(
            [p["size_gb"] for p in far_e0_s], [p["t1"] for p in far_e0_s],
            marker="x", s=72, linewidths=2.0, color="#666666", zorder=5,
            label="Far Lands Engram-dropped ablation (E0)",
        )
        for p in far_e0_s:
            lbl = p["name"].replace("FarLands-", "")
            off = (6, -3) if p["size_gb"] in (2.0, 4.0) else (6, -10)
            if p["name"] == "FarLands-8G-E0":
                off = (-38, -14)
            ax.annotate(lbl, (p["size_gb"], p["t1"]),
                        textcoords="offset points", xytext=off, fontsize=7.4, color="#555555")

    t1_labels = {
        "FarLands-8G-E1": ("8G (E1)", (-12, 8)),
        "FarLands-10G-E1": ("10G (E1)", (5, -12)),
        "Pself-R2.0-E1": ("14G", (-6, 8)),
        "Pself-G4D4E2-A0.5": ("25G", (4, -13)),
        "Solver-34G": ("34G", (-8, 8)),
        "Hybrid-K18-11R6-11R5": ("62G", (-22, 8)),
    }
    for p in p_t1:
        if p["name"] in t1_labels:
            txt, (dx, dy) = t1_labels[p["name"]]
            ax.annotate(txt, (p["size_gb"], p["t1"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color="#9a2712", fontweight="bold")

    ax.axvline(13.94, color="#d9482b", linestyle=":", linewidth=1.0, alpha=0.55)
    ax.text(13.6, 22, "14G\nmin E1+full", ha="right", fontsize=7.2, color="#9a2712", alpha=0.8)
    ax.set_xlim(0, 65)
    ax.set_ylim(10, 99)
    ax.set_xlabel("Model size (GB, text weights)")
    ax.set_ylabel("Top-1 agreement with BF16 (%)")
    ax.set_title("Top-1 Agreement vs Size (Full Range: 2 GB to 62 GB)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel 2: Mean KLD (log scale)
    ax = axes[1]
    ax.plot(
        [p["size_gb"] for p in unsloth_pub], [p["kl_mean"] for p in unsloth_pub],
        "o--", color="#9ec2f2", linewidth=1.2, markersize=3.8, alpha=0.85,
        label="Unsloth published (11-set, non-matched)",
    )
    ax.plot(
        [p["size_gb"] for p in unsloth_m], [p["kl"] for p in unsloth_m],
        "D-", color="#1d5fc4", linewidth=2.2, markersize=6.8,
        label="Unsloth matched (2,046 tok, llama.cpp)",
    )
    for p in unsloth_m:
        dx, dy = (5, 6)
        if p["name"] == "UD-Q8_K_XL":
            dx, dy = (-36, 7)
        ax.annotate(p["name"].replace("UD-", ""), (p["size_gb"], p["kl"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=7.6, color="#1d5fc4", fontweight="bold")

    ax.plot(
        [p["size_gb"] for p in p_kl], [p["kl"] for p in p_kl],
        "s-", color="#d9482b", linewidth=2.5, markersize=6.6,
        label="F2BP matched KLD Pareto (2G to 62G)",
    )
    if far_e0:
        far_e0_s = sorted(far_e0, key=lambda x: x["size_gb"])
        ax.scatter(
            [p["size_gb"] for p in far_e0_s], [p["kl"] for p in far_e0_s],
            marker="x", s=72, linewidths=2.0, color="#666666", zorder=5,
            label="Far Lands Engram-dropped ablation (E0)",
        )
        for p in far_e0_s:
            lbl = p["name"].replace("FarLands-", "")
            off = (6, -3) if p["size_gb"] in (2.0, 4.0) else (6, 4)
            if p["name"] == "FarLands-8G-E0":
                off = (-38, 6)
            ax.annotate(lbl, (p["size_gb"], p["kl"]),
                        textcoords="offset points", xytext=off, fontsize=7.4, color="#555555")

    kl_labels = {
        "FarLands-8G-E1": ("8G (E1)", (-12, -13)),
        "FarLands-10G-E1": ("10G (E1)", (5, -11)),
        "Pself-R2.0-E1": ("14G", (-6, -13)),
        "Pself-G4D4E2-A0.5": ("25G", (-18, -14)),
        "Solver-34G": ("34G", (-12, -13)),
        "Hybrid-K18-11R6-11R5": ("62G", (-22, -13)),
    }
    for p in p_kl:
        if p["name"] in kl_labels:
            txt, (dx, dy) = kl_labels[p["name"]]
            ax.annotate(txt, (p["size_gb"], p["kl"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color="#9a2712", fontweight="bold")

    ax.axvline(13.94, color="#d9482b", linestyle=":", linewidth=1.0, alpha=0.55)
    ax.set_yscale("log")
    ax.set_xlim(0, 65)
    ax.set_ylim(0.01, 8.0)
    ax.set_xlabel("Model size (GB, text weights)")
    ax.set_ylabel("Mean KLD vs BF16 (Lower is Better)")
    ax.set_title("Mean KLD vs Size (Log Scale, 2 GB to 62 GB)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Qwen4-35B-A3B Far Lands: F2BP-2G / 4G / 8G / 10G vs Full Frontier and Unsloth GGUF\n"
        "Exact matched 2,046-token protocol; keeping Engram at F2BP-1 (E1) is worth +28.7 to +32.0 pp Top-1 at 8 to 10 GB",
        fontsize=11,
    )
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"benchmarks/results/f2bp_vs_unsloth_farlands.{ext}", dpi=160, bbox_inches="tight")
    print(f"wrote benchmarks/results/f2bp_vs_unsloth_farlands.png and .svg (Top1 Pareto={len(p_t1)}, KLD Pareto={len(p_kl)})")


if __name__ == "__main__":
    main()

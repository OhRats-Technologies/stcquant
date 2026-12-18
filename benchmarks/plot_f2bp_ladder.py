#!/usr/bin/env python3
"""Plot Qwen4-35B-A3B exact matched-protocol quantization frontier vs Unsloth GGUF.

Panel 1 plots the exact Top-1 Pareto frontier; Panel 2 plots the exact KLD Pareto frontier.
"""
import argparse
import json


def load_matched(path):
    d = json.load(open(path))
    ours = []
    for r in d.get("results", []):
        if "matched_kl_mean" not in r:
            continue
        t1 = float(r["matched_top1_agreement"])
        if t1 <= 1.0:
            t1 *= 100.0
        ours.append({
            "name": r["name"],
            "size_gb": float(r["size_gb"]),
            "kl_mean": float(r["matched_kl_mean"]),
            "top1_agreement": t1,
        })
    ref = []
    for name, v in d.get("unsloth_matched_reference", {}).items():
        ref.append({
            "name": name,
            "size_gb": float(v["size_gb"]),
            "kl_mean": float(v["matched_kl_mean"]),
            "top1_agreement": float(v["matched_top1_percent"]),
        })
    return sorted(ours, key=lambda x: x["size_gb"]), sorted(ref, key=lambda x: x["size_gb"])


def pareto_frontier_kl(pts):
    out = []
    best_kl = float("inf")
    for p in sorted(pts, key=lambda x: x["size_gb"]):
        if p["kl_mean"] < best_kl:
            out.append(p)
            best_kl = p["kl_mean"]
    return out


def pareto_frontier_top1(pts):
    out = []
    best_t1 = -1.0
    for p in sorted(pts, key=lambda x: x["size_gb"]):
        if p["top1_agreement"] > best_t1:
            out.append(p)
            best_t1 = p["top1_agreement"]
    return out


def clean_label(size_gb: float, prefix: str) -> str:
    return f"{prefix}-{round(size_gb)}G"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", default="benchmarks/results/qwen4_breakthrough_matched_2046.json")
    ap.add_argument("--ref", default="benchmarks/results/unsloth_qwen4_gguf_reference.json")
    ap.add_argument("--prefix", default="F2BP")
    ap.add_argument("--out-prefix", default="benchmarks/results/f2bp_vs_unsloth")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ours_raw, unsloth_m = load_matched(args.matched)
    ours_t1 = pareto_frontier_top1(ours_raw)
    ours_kl = pareto_frontier_kl(ours_raw)
    unsloth_pub = json.load(open(args.ref))["points"]

    top1_annotate = {
        "Pself-R2.0-E1": (-4, 8),
        "Pself-R2.5-E2": (-28, 7),
        "Pself-G3D3E2-A0.5": (6, -13),
        "Pself-G4D4E2-A0.5": (6, -13),
        "Solver-30G": (-34, 8),
        "Solver-34G": (-18, 9),
        "Hybrid-K18-11R6-11R5": (-38, 8),
    }
    kl_annotate = {
        "Pself-R2.0-E1": (5, 7),
        "Pself-R2.5-E2": (-34, -14),
        "Pself-G3D3E2-A0.5": (6, 7),
        "Pself-G4D4E2-A0.5": (-30, -14),
        "Solver-30G": (-32, -14),
        "Solver-34G": (-24, -14),
        "Pself-Q5-R5.8E5-BF16T": (-20, -14),
        "Solver-51G": (-24, -14),
        "Hybrid-K18-11R6-11R5": (-44, 8),
    }
    unsloth_t1_offsets = {
        "UD-IQ2_XS": (6, -11),
        "UD-Q2_K_XL": (6, -11),
        "UD-Q3_K_XL": (6, -12),
        "UD-Q4_K_XL": (5, -13),
        "UD-Q5_K_XL": (5, -13),
        "UD-Q6_K_XL": (4, -13),
        "UD-Q8_K_XL": (-38, -14),
    }
    unsloth_kl_offsets = {
        "UD-IQ2_XS": (6, 6),
        "UD-Q2_K_XL": (6, 6),
        "UD-Q3_K_XL": (6, 6),
        "UD-Q4_K_XL": (5, 7),
        "UD-Q5_K_XL": (5, 7),
        "UD-Q6_K_XL": (4, 7),
        "UD-Q8_K_XL": (-34, 8),
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))

    # Panel 1: Top-1 agreement
    ax = axes[0]
    ax.plot(
        [p["size_gb"] for p in unsloth_pub], [p["top1_agreement"] for p in unsloth_pub],
        "o--", color="#9ec2f2", linewidth=1.3, markersize=4.0, alpha=0.85,
        label="Unsloth GGUF published (11-set, non-matched)",
    )
    ax.plot(
        [p["size_gb"] for p in unsloth_m], [p["top1_agreement"] for p in unsloth_m],
        "D-", color="#1d5fc4", linewidth=2.3, markersize=7.2,
        label="Unsloth GGUF matched (2,046 tok, llama.cpp)",
    )
    for p in unsloth_m:
        dx, dy = unsloth_t1_offsets.get(p["name"], (5, -13))
        ax.annotate(
            p["name"].replace("UD-", ""), (p["size_gb"], p["top1_agreement"]),
            textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#1d5fc4", fontweight="bold",
        )
    ax.plot(
        [p["size_gb"] for p in ours_t1], [p["top1_agreement"] for p in ours_t1],
        "s-", color="#d9482b", linewidth=2.5, markersize=6.8,
        label=f"{args.prefix} matched Top-1 Pareto (2,046 tok, zero-dataset)",
    )
    for p in ours_t1:
        if p["name"] in top1_annotate:
            dx, dy = top1_annotate[p["name"]]
            ax.annotate(
                clean_label(p["size_gb"], args.prefix), (p["size_gb"], p["top1_agreement"]),
                textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#9a2712", fontweight="bold",
            )
    ax.set_xlabel("Model size (GB, text weights)")
    ax.set_ylabel("Top-1 agreement with BF16 (%)")
    ax.set_title("Top-1 Agreement vs Size (Higher is Better)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3)

    # Panel 2: Mean KLD (log scale)
    ax = axes[1]
    ax.plot(
        [p["size_gb"] for p in unsloth_pub], [p["kl_mean"] for p in unsloth_pub],
        "o--", color="#9ec2f2", linewidth=1.3, markersize=4.0, alpha=0.85,
        label="Unsloth GGUF published (11-set, non-matched)",
    )
    ax.plot(
        [p["size_gb"] for p in unsloth_m], [p["kl_mean"] for p in unsloth_m],
        "D-", color="#1d5fc4", linewidth=2.3, markersize=7.2,
        label="Unsloth GGUF matched (2,046 tok, llama.cpp)",
    )
    for p in unsloth_m:
        dx, dy = unsloth_kl_offsets.get(p["name"], (5, 7))
        ax.annotate(
            p["name"].replace("UD-", ""), (p["size_gb"], p["kl_mean"]),
            textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#1d5fc4", fontweight="bold",
        )
    ax.plot(
        [p["size_gb"] for p in ours_kl], [p["kl_mean"] for p in ours_kl],
        "s-", color="#d9482b", linewidth=2.5, markersize=6.8,
        label=f"{args.prefix} matched KLD Pareto (2,046 tok, zero-dataset)",
    )
    for p in ours_kl:
        if p["name"] in kl_annotate:
            dx, dy = kl_annotate[p["name"]]
            ax.annotate(
                clean_label(p["size_gb"], args.prefix), (p["size_gb"], p["kl_mean"]),
                textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#9a2712", fontweight="bold",
            )
    ax.set_yscale("log")
    ax.set_xlabel("Model size (GB, text weights)")
    ax.set_ylabel("Mean KLD vs BF16 (Lower is Better)")
    ax.set_title("Mean KLD vs Size (Log Scale)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle(
        f"Qwen4-35B-A3B: {args.prefix} vs Unsloth Dynamic GGUF (Exact Matched 2,046-Token Protocol)\n"
        "Solid curves are apples-to-apples matched against identical HF BF16 logits; dashed light blue is Unsloth 11-set reference",
        fontsize=11,
    )
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{args.out_prefix}.{ext}", dpi=160, bbox_inches="tight")
    print(f"wrote {args.out_prefix}.png and .svg (Top1 Pareto={len(ours_t1)}, KLD Pareto={len(ours_kl)}, Unsloth matched={len(unsloth_m)})")


if __name__ == "__main__":
    main()

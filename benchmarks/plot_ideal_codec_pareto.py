"""Pareto plot: STCQuant frontier vs Unsloth GGUF vs ideal-codec ceiling (Qwen4-35B-A3B).

All points are scored against the same stored BF16 reference on the matched 2,046-token
protocol. The dashed line marks the cross-kernel BF16 floor (two exact BF16 runs differ
by KL ~0.024, Top-1 ~93%).
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d = json.load(open(os.path.join(R, "qwen4_breakthrough_matched_2046.json")))
c = json.load(open(os.path.join(R, "qwen4_ideal_codec_ceiling.json")))

ours = sorted((x["size_gb"], x["matched_kl_mean"], 100 * x["matched_top1_agreement"])
              for x in d["results"] if "matched_kl_mean" in x)
def pareto(pts, better):
    out, best = [], None
    for p in pts:
        if best is None or better(p, best):
            out.append(p); best = p
    return out
kl_front = pareto(ours, lambda p, b: p[1] < b[1])
t1_front = pareto(ours, lambda p, b: p[2] > b[2])
uns = sorted((v["size_gb"], v["matched_kl_mean"], v["matched_top1_percent"]) for v in d["unsloth_matched_reference"].values())
ideal = sorted((r["size_gb"], r["ideal_kl_ref"], 100 * r["ideal_t1_ref"]) for r in c["rows"])

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, k, front, ylab in ((ax[0], 1, kl_front, "Mean KL vs BF16 (log)"), (ax[1], 2, t1_front, "Top-1 agreement (%)")):
    a.scatter([p[0] for p in ours], [p[k] for p in ours], s=12, color="#9aa5b1", label="STCQuant runs")
    a.plot([p[0] for p in front], [p[k] for p in front], "-o", color="#1f6feb", ms=4, label="STCQuant Pareto")
    a.plot([p[0] for p in uns], [p[k] for p in uns], "-s", color="#d9480f", ms=5, label="Unsloth GGUF (matched)")
    a.plot([p[0] for p in ideal], [p[k] for p in ideal], "--D", color="#2b8a3e", ms=6, label="Ideal codec, same bytes")
    a.axhline(0.024 if k == 1 else 93.0, ls=":", color="k", lw=1, label="BF16 cross-kernel floor")
    a.set_xlabel("Model size (GB)"); a.set_ylabel(ylab); a.grid(alpha=0.3)
ax[0].set_yscale("log"); ax[1].set_ylim(60, 100); ax[0].legend(fontsize=8)
fig.suptitle("Qwen4-35B-A3B: STCQuant vs Unsloth vs ideal-codec ceiling (matched 2,046 tokens)")
fig.tight_layout()
fig.savefig(os.path.join(R, "f2bp_vs_unsloth_vs_ideal.png"), dpi=150)

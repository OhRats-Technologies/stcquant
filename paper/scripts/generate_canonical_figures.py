#!/usr/bin/env python3
"""Generate publication-grade canonical PDF figures directly from canonical_sstcq_3090.json."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

canon = json.loads((RES / "canonical_sstcq_3090.json").read_text())
comp = json.loads((RES / "competitor_baselines_3090.json").read_text())


def sphere_cap_lb2_db(D: int, R: float) -> float:
    """Exact finite-D antipodal spherical-cap lower bound relative to 4^(-R) (dB)."""
    log_target = -R * D * math.log(2.0) - math.log(2.0)
    a = (D - 1) / 2.0
    rhs = log_target + math.log(2.0) + (math.lgamma(a) + math.lgamma(0.5) - math.lgamma(a + 0.5))

    def log_Bx(x: float, alpha: float) -> float:
        acc, term = 0.0, 1.0
        for k in range(200):
            add = term / (alpha + k)
            acc += add
            if add < 1e-16 * acc:
                break
            term *= (k + 0.5) / (k + 1.0) * x
        return alpha * math.log(x) + math.log(acc)

    log_lo = (rhs + math.log(a)) / a - 2.0
    log_hi = -1e-15
    if log_hi < log_lo:
        log_lo = log_hi - 50.0
    for _ in range(100):
        mid = 0.5 * (log_lo + log_hi)
        if log_Bx(math.exp(mid), a) < rhs:
            log_lo = mid
        else:
            log_hi = mid
    x = math.exp(0.5 * (log_lo + log_hi))
    lb = math.exp(log_Bx(x, a + 1.0) - log_Bx(x, a))
    return 10.0 * math.log10(lb / (4.0 ** (-R)))


# ==============================================================================
# Figure 1: Breaking the Lattice Packing Wall — Gap Above Shannon's Bound (dB)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), dpi=300)

rates = [1, 2, 3, 4, 5]
s16_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S16"][f"R{r}"]["gap_db"] for r in rates]
s64_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S64"][f"R{r}"]["gap_db"] for r in rates]
s256_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S256"][f"R{r}"]["gap_db"] for r in rates]
s64_1536 = [canon["track1_synthetic"]["scaling"]["D1536"]["S64"][f"R{r}"]["gap_db"] for r in [1, 2, 3, 4]]
sphlb_128 = [sphere_cap_lb2_db(128, canon["track1_synthetic"]["scaling"]["D128"]["S64"][f"R{r}"]["exact_R"]) for r in rates]

ax1.axhline(0.0, color="#111111", lw=1.0, ls="-", label="Asymptotic $4^{-R}$ (0.00 dB)")
ax1.plot(rates, sphlb_128, "--", color="#374151", lw=1.1, label="$\\mathrm{SphLB}_2$ ($D=128$)")
ax1.axhline(1.38, color="#B91C1C", lw=1.0, ls=":", label="$E_8$ Zador-Gersho (+1.38 dB)")
ax1.axhline(0.93, color="#D97706", lw=1.0, ls=":", label="$\\Lambda_{16}$ limit (+0.93 dB)")
ax1.axhline(0.68, color="#6B7280", lw=1.0, ls="-.", label="Leech $\\Lambda_{24}$ limit (+0.68 dB)")

ax1.plot(rates, s16_128, "s-", color="#60A5FA", lw=1.4, ms=4.2, label="$\\mathcal{C}^*$ ($S=16, D=128$)")
ax1.plot(rates, s64_128, "o-", color="#1D4ED8", lw=1.8, ms=4.8, label="$\\mathcal{C}^*$ ($S=64, D=128$)")
ax1.plot(rates, s256_128, "^-", color="#0F172A", lw=1.5, ms=4.5, label="$\\mathcal{C}^*$ ($S=256, D=128$)")
ax1.plot([1, 2, 3, 4], s64_1536, "D--", color="#059669", lw=1.4, ms=4.2, label="$\\mathcal{C}^*$ ($S=64, D=1536$)")

ax1.set_xlabel("Exact Fixed Rate $R$ (bits / coord)")
ax1.set_ylabel("Gap Relative to $4^{-R}$ (dB)")
ax1.set_title("(a) Fixed-Rate $\\mathcal{C}^*$ Gap on $\\mathcal{N}(0, I_D)$")
ax1.set_xticks(rates)
ax1.set_ylim(-0.20, 1.62)
ax1.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1, fontsize=6.0)

# Panel (b): Shaping + Packing decomposition across the tower
gap_1536_s64 = canon["track1_synthetic"]["scaling"]["D1536"]["S64"]["R4"]["gap_db"]
gap_128_s256_vs_lb = canon["track1_synthetic"]["scaling"]["D128"]["S256"]["R5"]["gap_db"] - sphlb_128[-1]
labels = [
    "1D $\\mathbb{Z}$\n(Panter-Dite)",
    "$E_8$\n($m=8$)",
    "$\\Lambda_{16}$\n($m=16$)",
    "Leech $\\Lambda_{24}$\n($m=24$)",
    "$\\mathcal{C}^*$ SS-TCQ\n($S=64, D=1536$)",
    "$\\mathcal{C}^*$ vs $\\mathrm{SphLB}_2$\n($S=256, D=128$)",
]
pack_db = [1.53, 0.88, 0.65, 0.40, max(gap_1536_s64 - 0.003, 0.0), max(gap_128_s256_vs_lb, 0.0)]
shape_db = [2.82, 0.50, 0.28, 0.28, 0.003, 0.0]
x = np.arange(len(labels))
ax2.bar(x, pack_db, width=0.58, color="#1D4ED8", label="Packing / excess above bound")
ax2.bar(x, shape_db, width=0.58, bottom=pack_db, color="#93C5FD", label="Shaping gap $S(m)$")
for i, (p, s) in enumerate(zip(pack_db, shape_db)):
    ax2.text(i, p + s + 0.08, f"+{p+s:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=6.2)
ax2.set_ylabel("Excess Distortion (dB)")
ax2.set_title("(b) Packing $\\times$ Shaping Tower")
ax2.set_ylim(0, 4.95)
ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_sstcq_shannon_tower.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 2: OpenAI3-1536 Vector Search (10-Seed Haar + H3xH512) vs Competitors
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300)

t2 = canon["track2_openai3_1536"]["haar_10seed"]
t2_k = canon["track2_openai3_1536"]["kronecker_h3_h512_3seed"]
rs = [1, 2, 3, 4]
ss64_dp = [t2[f"sstcq64_{r}b"]["dprod_mean"] for r in rs]
ss64_k_dp = [t2_k[f"sstcq64_{r}b"]["dprod_mean"] for r in rs]
ss64_r1 = [t2[f"sstcq64_{r}b"]["r1_mean"] * 100 for r in rs]

rb = comp["openai3_1536_10seed_e8_and_rabitq"]["haar_10seed_summary"]
rb_dp = [rb[f"{r}b"]["rabitq_fixed"]["dprod_mean"] for r in rs]
rb_r1 = [rb[f"{r}b"]["rabitq_fixed"]["r1_mean"] * 100 for r in rs]

tq_dp = [comp["openai3_1536_sec41"][f"turboquant_prod_{r}b"]["ip_mse_dprod"] for r in [1, 2, 3, 4]]
shan_floor = [(1.0 / 1536.0) / (4.0 ** r - 1.0) for r in rs]

ax1.semilogy(rs, shan_floor, "k--", lw=1.1, label="Unbiased Shannon $\\frac{1}{D(4^R-1)}$")
ax1.semilogy(rs, tq_dp, "x:", color="#9CA3AF", lw=1.2, ms=5, label="$\\mathrm{TurboQuant}_{\\mathrm{prod}}$")
ax1.semilogy(rs, rb_dp, "s--", color="#D97706", lw=1.4, ms=4.5, label="Extended $\\mathrm{RaBitQ}$")
ax1.semilogy(rs, ss64_dp, "o-", color="#1D4ED8", lw=1.9, ms=5.0, label="SS-TCQ-64 $+ s_{\\mathrm{ip}}$ (Haar)")
ax1.semilogy(rs, ss64_k_dp, "D", color="#059669", ms=4.2, fillstyle="none", mew=1.2, label="SS-TCQ-64 ($H_3 \\otimes H_{512}$)")

ax1.set_xlabel("Exact Fixed Rate $R$ (bits / coord)")
ax1.set_ylabel("Inner-Product MSE $D_{\\mathrm{prod}}$ (log)")
ax1.set_title("(a) OpenAI3-1536 Unbiased $D_{\\mathrm{prod}}$")
ax1.set_xticks(rs)
ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5)

ax2.plot(rs, rb_r1, "s--", color="#D97706", lw=1.4, ms=4.5, label="Extended $\\mathrm{RaBitQ}$")
ax2.plot(rs, ss64_r1, "o-", color="#1D4ED8", lw=1.9, ms=5.0, label="SS-TCQ-64 $+ s_{\\mathrm{ip}}$")
ax2.set_xlabel("Exact Fixed Rate $R$ (bits / coord)")
ax2.set_ylabel("Top-1 Retrieval Recall (%)")
ax2.set_title("(b) OpenAI3-1536 Recall@1 (10-Seed)")
ax2.set_xticks(rs)
ax2.set_ylim(75, 99.5)
ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_sstcq_openai3.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 3: Paired 0-Exact-Sink Dense LLMs (Qwen3-4B & Llama-3.1-8B, WT8K KL)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300)

t3 = canon["track3_dense_llms"]
for ax, mname, tags, title in [
    (ax1, "Qwen3-4B", ["3.10b", "3.56b", "4.11b"], "(a) Qwen3-4B (8K WikiText-103)"),
    (ax2, "Llama-3.1-8B", ["3.07b", "3.61b", "4.01b"], "(b) Llama-3.1-8B (8K WikiText-103)"),
]:
    ev = t3[mname]["evals"]
    sf_b = [ev[f"sstcq64_fisher_{t}"]["packed_bpe"] for t in tags]
    sf_kl = [ev[f"sstcq64_fisher_{t}"]["wt8k_kl"] for t in tags]
    su_b = [ev[f"sstcq64_unif_{t}"]["packed_bpe"] for t in tags]
    su_kl = [ev[f"sstcq64_unif_{t}"]["wt8k_kl"] for t in tags]

    ax.semilogy(su_b, su_kl, "s--", color="#60A5FA", lw=1.4, ms=4.5, label="SS-TCQ-64 uniform")
    ax.semilogy(sf_b, sf_kl, "o-", color="#1D4ED8", lw=1.9, ms=5.2, label="SS-TCQ-64 + Fisher ($p=0.5$)")
    ckey = {"Qwen3-4B": "qwen3_4b_competitors", "Llama-3.1-8B": "llama31_8b_competitors"}[mname]
    kiv = comp[ckey]["kivi_official"]
    ax.plot([kiv["config"]["packed_bpe_at_8k"]], [kiv["wikitext_8k"]["mean_kl"]], "kx", ms=8, mew=1.8, label="KIVI official (2b)")
    pk = comp[ckey]["wikitext_8k"]["polykv_k8v3"]
    ax.plot([pk["packed_bpe"]], [pk["mean_kl"]], "P", color="#374151", ms=7, label="PolyKV K8/V3 (5.5b)")
    ax.set_xlabel("Packed KV-Cache Rate (bits / coord)")
    ax.set_ylabel("Mean Next-Token KL (log)")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_sstcq_llms.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated 3 canonical PDF figures in paper/figures/ cleanly!")

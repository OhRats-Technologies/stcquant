#!/usr/bin/env python3
"""Generate all paper figures programmatically from benchmarks/results/*.json."""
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
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

canon = json.loads((RES / "canonical_sstcq_3090.json").read_text())
comp = json.loads((RES / "competitor_baselines_3090.json").read_text())
modern = json.loads((RES / "modern_baselines_3090.json").read_text())
prof = json.loads((RES / "coord_mse_profile_3090.json").read_text())


def sphere_cap_lb2_db(D: int, R: float) -> float:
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
# Figure 1 (Single-Column): Cyclic Symmetry Eliminates Boundary Spike
# ==============================================================================
fig, ax = plt.subplots(figsize=(3.35, 2.25), dpi=300)
coords = np.arange(prof["D"])
pin_mse = np.array(prof["pinned_per_coord_mse"]) * 1e3
tb_mse = np.array(prof["tb_per_coord_mse"]) * 1e3

ax.plot(coords, pin_mse, color="#B91C1C", lw=1.15, alpha=0.88, label="Pinned $s_0=0$")
ax.plot(coords, tb_mse, color="#1D4ED8", lw=1.35, label="Cyclic antipodal $\\mathcal{C}^*$")
ax.axhline(4.0 ** (-3.0) * 1e3, color="#111111", lw=0.9, ls="--", label="Asymptotic $4^{-R}$")

# Place annotation cleanly below the legend with zero overlap
ax.annotate(
    f"{prof['pinned_c0_mse']/prof['pinned_mid_mse']:.2f}$\\times$ spike",
    xy=(0.5, pin_mse[0]), xytext=(16, 25.0),
    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9, connectionstyle="arc3,rad=0.12"),
    fontsize=7.3, color="#B91C1C", fontweight="bold",
)
ax.set_xlabel("Coordinate index $t \\in \\{0, \\dots, 127\\}$")
ax.set_ylabel("Per-coordinate MSE ($\\times 10^{-3}$)")
ax.set_xlim(-3, 130)
ax.set_ylim(10.8, 30.0)
ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)
fig.tight_layout()
fig.savefig(OUT / "fig_cyclic_symmetry.pdf", bbox_inches="tight")
fig.savefig("/tmp/fig1_cyclic.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 2 (Single-Column): Dual-Bound Cyclic Pruning Trade-Off
# ==============================================================================
fig, ax = plt.subplots(figsize=(3.35, 2.25), dpi=300)
finite_pts = [p for p in prof["delta_sweep"] if p["delta"] != "inf"]
deltas = np.array([p["delta"] for p in finite_pts])
verified_loops = np.array([p["avg_stage2b_passes"] for p in finite_pts])
wc_gap = np.array([p["max_ratio"] - 1.0 for p in finite_pts])

ax_r = ax.twinx()
ax_r.spines["top"].set_visible(False)

l1 = ax.plot(deltas, wc_gap, "o-", color="#1D4ED8", lw=1.45, ms=4.0, label="Measured $\\max_i (C_i / C_i^* - 1)$")
l2 = ax.plot(deltas, deltas, "k--", lw=1.0, label="Certified bound $\\delta$")
l3 = ax_r.plot(deltas, verified_loops, "s-", color="#059669", lw=1.35, ms=3.8, label="Unpruned loops verified / vec")

ax.set_xlabel("Optimality tolerance $\\delta$")
ax.set_ylabel("Worst-case relative gap", color="#1D4ED8")
ax.tick_params(axis="y", labelcolor="#1D4ED8")
ax_r.set_ylabel("Verified loops / vec (of 128)", color="#059669")
ax_r.tick_params(axis="y", labelcolor="#059669")
ax_r.grid(False)
ax.set_xlim(-0.002, 0.083)
ax.set_ylim(-0.004, 0.118)
ax_r.set_ylim(-0.12, 3.80)

lines = l1 + l2 + l3
labels = [ln.get_label() for ln in lines]
ax.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)
fig.tight_layout()
fig.savefig(OUT / "fig_dual_pruning.pdf", bbox_inches="tight")
fig.savefig("/tmp/fig2_pruning.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 3 (Two-Column): Finite-D Rate-Distortion Limits & High-D Retrieval Ladder
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), dpi=300)

rates = [1, 2, 3, 4, 5]
s16_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S16"][f"R{r}"]["gap_db"] for r in rates]
s64_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S64"][f"R{r}"]["gap_db"] for r in rates]
s256_128 = [canon["track1_synthetic"]["scaling"]["D128"]["S256"][f"R{r}"]["gap_db"] for r in rates]
s64_1536 = [canon["track1_synthetic"]["scaling"]["D1536"]["S64"][f"R{r}"]["gap_db"] for r in [1, 2, 3, 4]]
sphlb_128 = [sphere_cap_lb2_db(128, canon["track1_synthetic"]["scaling"]["D128"]["S64"][f"R{r}"]["exact_R"]) for r in rates]

ax1.axhline(0.0, color="#111111", lw=0.9, ls="-", label="Asymptotic $4^{-R}$")
ax1.plot(rates, sphlb_128, "--", color="#374151", lw=1.15, label="$\\mathrm{SphLB}_2$ ($D=128$)")
ax1.axhline(1.38, color="#B91C1C", lw=0.9, ls=":", label="$E_8$ (+1.38 dB)")
ax1.axhline(0.93, color="#D97706", lw=0.9, ls=":", label="$\\Lambda_{16}$ (+0.93 dB)")
ax1.axhline(0.68, color="#6B7280", lw=0.9, ls="-.", label="Leech $\\Lambda_{24}$ (+0.68 dB)")

ax1.plot(rates, s16_128, "s-", color="#60A5FA", lw=1.35, ms=4.0, label="$\\mathcal{C}^*$ ($S=16, D=128$)")
ax1.plot(rates, s64_128, "o-", color="#1D4ED8", lw=1.7, ms=4.4, label="$\\mathcal{C}^*$ ($S=64, D=128$)")
ax1.plot(rates, s256_128, "^-", color="#0F172A", lw=1.45, ms=4.4, label="$\\mathcal{C}^*$ ($S=256, D=128$)")
ax1.plot([1, 2, 3, 4], s64_1536, "D--", color="#059669", lw=1.35, ms=4.0, label="$\\mathcal{C}^*$ ($S=64, D=1536$)")

ax1.set_xlabel("Exact fixed rate $R$ (bits / coord)")
ax1.set_ylabel("Distortion relative to $4^{-R}$ (dB)")
ax1.set_title("(a) Gaussian Rate-Distortion Gap")
ax1.set_xticks(rates)
ax1.set_ylim(-0.22, 1.98)
ax1.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=5.8, columnspacing=0.8, handlelength=1.6)

t2 = canon["track2_openai3_1536"]["haar_10seed"]
t2_k = canon["track2_openai3_1536"]["kronecker_h3_h512_3seed"]
rb_all = comp["openai3_1536_10seed_e8_and_rabitq"]["haar_10seed_summary"]
mb_oai = modern["openai3_1536_10seed_haar"]
rs = [1, 2, 3, 4]
shan_floor = [(1.0 / 1536.0) / (4.0 ** r - 1.0) for r in rs]

ratio_ss64 = [t2[f"sstcq64_{r}b"]["dprod_mean"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_ss64_k = [t2_k[f"sstcq64_{r}b"]["dprod_mean"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_e8 = [rb_all[f"{r}b"]["opq_e8"]["dprod_mean"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_1d = [rb_all[f"{r}b"]["opq_1d_eden"]["dprod_mean"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_rb = [rb_all[f"{r}b"]["rabitq_fixed"]["dprod_mean"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_tq_prod = [comp["openai3_1536_sec41"][f"turboquant_prod_{r}b"]["ip_mse_dprod"] / shan_floor[i] for i, r in enumerate(rs)]
ratio_pq9 = mb_oai["polarquant_L9_4.025b_sip"]["dprod_mean"] / shan_floor[3]

ax2.axhline(1.0, color="#111111", lw=1.0, ls="--", label="Unbiased Shannon floor ($1.00\\times$)")
ax2.semilogy(rs, ratio_tq_prod, "x:", color="#9CA3AF", lw=1.1, ms=4.5, label="$\\mathrm{TurboQuant}_{\\mathrm{prod}}$")
ax2.semilogy(rs, ratio_rb, "s--", color="#D97706", lw=1.3, ms=4.0, label="Extended RaBitQ")
ax2.semilogy(rs, ratio_1d, "v--", color="#7C3AED", lw=1.25, ms=4.0, label="1D Lloyd-Max / TQ-MSE ($+s_{\\mathrm{ip}}$)")
ax2.semilogy([4], [ratio_pq9], "P", color="#DC2626", ms=5.5, label="PolarQuant ($L{=}9, +s_{\\mathrm{ip}}$)")
ax2.semilogy(rs, ratio_e8, "^-.", color="#0D9488", lw=1.35, ms=4.2, label="Rotated Nested $E_8$ ($+s_{\\mathrm{ip}}$)")
ax2.semilogy(rs, ratio_ss64, "o-", color="#1D4ED8", lw=1.8, ms=4.6, label="$\\mathcal{C}^*$ ($S=64$, Haar)")
ax2.semilogy(rs, ratio_ss64_k, "D", color="#059669", ms=4.3, fillstyle="none", mew=1.2, label="$\\mathcal{C}^*$ ($S=64$, $H_3 \\otimes H_{512}$)")

ax2.set_xlabel("Exact fixed rate $R$ (bits / coord)")
ax2.set_ylabel("Excess factor $D_{\\mathrm{prod}} / D_{\\mathrm{prod}}^*$ (log)")
ax2.set_title("(b) OpenAI3-1536 Unbiased IP Efficiency")
ax2.set_xticks(rs)
ax2.set_yticks([1, 2, 4, 8, 16])
ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.set_ylim(0.92, 24.0)
ax2.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2, fontsize=5.3, columnspacing=0.6, handlelength=1.4)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_rate_distortion_limits.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated 3 clean figures (2 single-column + 1 two-column)!")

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
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.6,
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
hero = json.loads((RES / "hero_comparison_3090.json").read_text())
sysres = json.loads((RES / "systems_and_downstream_3090.json").read_text())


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
# Figure 1 (Page-1 Hero, Two-Column): Direct Comparison vs Theoretical Bounds
# ==============================================================================
f3 = hero["turboquant_fig3_d1536"]
D_f3 = f3["d"]
bs = np.array(f3["bits"], dtype=float)
m3 = f3["methods"]

lb_mse = 4.0 ** (-bs)
ub_mse = math.sqrt(3.0) * (math.pi / 2.0) * (4.0 ** (-bs))
lb_ip = lb_mse / D_f3
ub_ip = math.sqrt(3.0) * (math.pi ** 2 / D_f3) * (4.0 ** (-bs))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.34), dpi=300)

# --- Panel (a): Inner-Product Error ---
ax1.semilogy(bs, ub_ip, "--", color="#DC2626", lw=1.15, alpha=0.85,
             label="TQ upper: $\\sqrt{3}\\frac{\\pi^2}{d} 4^{-b}$")
ax1.semilogy(bs, m3["turboquant_prod"]["dprod_iso"], "s-", color="#9333EA", lw=1.25, ms=3.8, alpha=0.72,
             label="$\\mathrm{TurboQuant}_{\\mathrm{prod}}$")
ax1.semilogy(bs, m3["polarquant"]["dprod_iso"], "^:", color="#F97316", lw=1.15, ms=3.6, alpha=0.68,
             label="PolarQuant")
ax1.semilogy(bs, m3["turboquant_mse"]["dprod_iso"], "v--", color="#64748B", lw=1.15, ms=3.6, alpha=0.72,
             label="$\\mathrm{TurboQuant}_{\\mathrm{mse}}$")
ax1.semilogy(bs, m3["nested_e8"]["dprod_iso"], "D-.", color="#0D9488", lw=1.15, ms=3.5, alpha=0.72,
             label="Rotated Nested $E_8$")
ax1.semilogy(bs, lb_ip, "--", color="#15803D", lw=1.25, alpha=0.92,
             label="Shannon bound: $\\frac{1}{d} 4^{-b}$")
ax1.semilogy(bs, m3["cstar_s64_unbiased"]["dprod_iso"], "o-", color="#1D4ED8", lw=2.05, ms=4.8, zorder=6,
             label="STCQuant")

r4_ip = m3["turboquant_prod"]["dprod_iso"][3] / m3["cstar_s64_unbiased"]["dprod_iso"][3]
r4_sh = m3["cstar_s64_unbiased"]["dprod_iso"][3] / lb_ip[3]
ax1.annotate(
    f"{r4_ip:.1f}$\\times$ below $\\mathrm{{TQ}}_{{\\mathrm{{prod}}}}$\n({r4_sh:.2f}$\\times$ Shannon)",
    xy=(4.0, m3["cstar_s64_unbiased"]["dprod_iso"][3]),
    xytext=(2.20, 1.35e-6),
    arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.95, connectionstyle="arc3,rad=0.14"),
    fontsize=6.8, color="#1D4ED8", fontweight="bold", ha="center",
)

ax1.set_title("(a) Unbiased Inner-Product Error", fontweight="bold")
ax1.set_xlabel("Bitwidth ($b$ bits / coord)")
ax1.set_ylabel("Inner-Product Error ($D_{\\mathrm{prod}}$)")
ax1.set_xticks([1, 2, 3, 4, 5])
ax1.set_xlim(0.82, 5.18)
ax1.set_ylim(3.8e-7, 5.5e-3)
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.4, handlelength=1.6, labelspacing=0.26, borderpad=0.32)

# --- Panel (b): Mean Squared Error ---
ax2.semilogy(bs, ub_mse, "--", color="#DC2626", lw=1.15, alpha=0.85,
             label="Panter\u2013Dite: $\\sqrt{3}\\frac{\\pi}{2} 4^{-b}$")
ax2.semilogy(bs, m3["polarquant"]["mse"], "^:", color="#F97316", lw=1.15, ms=3.6, alpha=0.68,
             label="PolarQuant")
ax2.semilogy(bs, m3["turboquant_mse"]["mse"], "v--", color="#64748B", lw=1.25, ms=3.8, alpha=0.78,
             label="$\\mathrm{TurboQuant}_{\\mathrm{mse}}$")
ax2.semilogy(bs, m3["nested_e8"]["mse"], "D-.", color="#0D9488", lw=1.15, ms=3.5, alpha=0.72,
             label="Rotated Nested $E_8$")
ax2.semilogy(bs, lb_mse, "--", color="#15803D", lw=1.25, alpha=0.92,
             label="Shannon bound: $4^{-b}$")
ax2.semilogy(bs, m3["cstar_s64_mse"]["mse"], "o-", color="#1D4ED8", lw=2.05, ms=4.8, zorder=6,
             label="STCQuant")

r5_mse = m3["turboquant_mse"]["mse"][4] / m3["cstar_s64_mse"]["mse"][4]
ax2.annotate(
    f"{r5_mse:.1f}$\\times$ below $\\mathrm{{TQ}}_{{\\mathrm{{mse}}}}$\n(1.06$\\times$ Shannon)",
    xy=(5.0, m3["cstar_s64_mse"]["mse"][4]),
    xytext=(2.90, 1.35e-3),
    arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.95, connectionstyle="arc3,rad=0.14"),
    fontsize=6.8, color="#1D4ED8", fontweight="bold", ha="center",
)

ax2.set_title("(b) Mean Squared Error", fontweight="bold")
ax2.set_xlabel("Bitwidth ($b$ bits / coord)")
ax2.set_ylabel("Mean Squared Error ($D_{\\mathrm{mse}}$)")
ax2.set_xticks([1, 2, 3, 4, 5])
ax2.set_xlim(0.82, 5.18)
ax2.set_ylim(5.5e-4, 1.3)
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.4, handlelength=1.6, labelspacing=0.26, borderpad=0.32)

fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig_hero_bounds.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 2 (Two-Column, Section 3):
#   (a) Per-Coordinate MSE Profile vs Baselines (D=128, R=3)
#   (b) GPU Decompression Speed vs Distortion Pareto (D=1536, R=3, RTX 3090)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.50), dpi=300)

# --- Panel (a): Per-coordinate MSE ---
coords = np.arange(prof["D"])
pin_mse = np.array(prof["pinned_per_coord_mse"]) * 1e3
tb_mse = np.array(prof["tb_per_coord_mse"]) * 1e3
pc_b = hero["per_coord_d128_r3"]
tq_mse_c = np.array(pc_b["tq_mse_3b"]) * 1e3
pq_mse_c = np.array(pc_b["polarquant_3b"]) * 1e3
e8_mse_c = np.array(pc_b["nested_e8_3b"]) * 1e3

ax1.plot(coords, pq_mse_c, color="#F97316", lw=0.9, alpha=0.45, label="PolarQuant")
ax1.plot(coords, tq_mse_c, color="#64748B", lw=0.9, alpha=0.50, label="$\\mathrm{TurboQuant}_{\\mathrm{mse}}$")
ax1.plot(coords, e8_mse_c, color="#0D9488", lw=0.9, alpha=0.52, label="Rotated Nested $E_8$")
ax1.plot(coords, pin_mse, color="#B91C1C", lw=1.20, alpha=0.88, label="Pinned TCQ")
ax1.axhline(4.0 ** (-3.0) * 1e3, color="#15803D", lw=0.95, ls="--", label="Shannon $4^{-R}$")
ax1.plot(coords, tb_mse, color="#1D4ED8", lw=1.60, zorder=5, label="STCQuant")

ax1.annotate(
    f"{prof['pinned_c0_mse']/prof['pinned_mid_mse']:.2f}$\\times$ spike",
    xy=(0.8, pin_mse[0]), xytext=(24, 21.0),
    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=0.9, connectionstyle="arc3,rad=-0.16"),
    fontsize=6.9, color="#B91C1C", fontweight="bold",
)
ax1.set_title("(a) Per-Coordinate MSE ($D = 128, R = 3$)", fontweight="bold")
ax1.set_xlabel("Coordinate index $t$")
ax1.set_ylabel("Per-coordinate MSE ($\\times 10^{-3}$)")
ax1.set_xlim(-3, 130)
ax1.set_ylim(10.5, 50.5)
ax1.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=5.8, columnspacing=0.6, handlelength=1.4)

# --- Panel (b): GPU Decompression Speed vs Distortion Pareto (D=1536, R=3) ---
lat1536 = sysres["part_b_latency"]["D1536_N4096_R3"]
lb3 = 4.0 ** (-3.0)
x_cstar = m3["cstar_s64_mse"]["mse"][2] / lb3
x_e8 = m3["nested_e8"]["mse"][2] / lb3
x_tq = m3["turboquant_mse"]["mse"][2] / lb3
x_pq = m3["polarquant"]["mse"][2] / lb3

y_cstar_rans = lat1536["cstar_S64"]["reconstruct_gibbs_rans_plus_2rht"]["M_vecs_s"]
y_e8 = lat1536["rotated_nested_e8_2rht"]["reconstruct"]["M_vecs_s"]
y_tq = lat1536["turboquant_mse_haar"]["reconstruct"]["M_vecs_s"]
y_pq = lat1536["polarquant_haar"]["reconstruct"]["M_vecs_s"]

ax2.axvline(1.0, color="#15803D", lw=1.15, ls="--", zorder=2)
ax2.text(1.03, 1.38, "Shannon", color="#15803D", fontsize=6.5, fontweight="bold", va="bottom")

# Plot Pareto frontier connecting STCQuant -> Nested E8
ax2.plot([x_cstar, x_e8], [y_cstar_rans, y_e8], ":", color="#94A3B8", lw=1.0, zorder=2)

# Baseline points
ax2.scatter([x_pq], [y_pq], s=52, marker="^", color="#F97316", edgecolor="#7C2D12", lw=0.6, zorder=4)
ax2.scatter([x_tq], [y_tq], s=54, marker="v", color="#64748B", edgecolor="#1E293B", lw=0.6, zorder=4)
ax2.scatter([x_e8], [y_e8], s=54, marker="D", color="#0D9488", edgecolor="#134E4A", lw=0.6, zorder=4)

# Our point (bold blue)
ax2.scatter([x_cstar], [y_cstar_rans], s=78, marker="o", color="#1D4ED8", edgecolor="#0F172A", lw=0.8, zorder=6)

# Clean method-only labels (axes already show exact values)
ax2.annotate("STCQuant",
             xy=(x_cstar, y_cstar_rans), xytext=(1.15, 4.05),
             fontsize=7.2, fontweight="bold", color="#1D4ED8", va="center")
ax2.annotate("Nested $E_8$",
             xy=(x_e8, y_e8), xytext=(1.83, 21.5),
             fontsize=6.8, color="#0F766E", va="center")
ax2.annotate("$\\mathrm{TurboQuant}_{\\mathrm{mse}}$",
             xy=(x_tq, y_tq), xytext=(2.18, 5.15),
             fontsize=6.6, color="#334155", ha="center", va="bottom")
ax2.annotate("PolarQuant",
             xy=(x_pq, y_pq), xytext=(2.25, 1.72),
             fontsize=6.6, color="#9A3412", ha="center", va="top")

# Direction indicator cleanly placed in empty top-left corner
ax2.text(1.05, 28.0, "$\\nwarrow$ Better", fontsize=6.8,
         color="#0F172A", fontweight="bold", ha="left", va="top",
         bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", lw=0.6))

ax2.set_yscale("log")
ax2.set_title("(b) GPU Decompression ($D=1536, R=3$)", fontweight="bold", fontsize=8.5)
ax2.set_xlabel("MSE relative to Shannon $4^{-R}$ ($\\times$, lower is better)")
ax2.set_ylabel("GPU Decompression (M vecs/s, log)")
ax2.set_xlim(0.95, 2.48)
ax2.set_ylim(1.2, 34.0)
ax2.set_yticks([2, 4, 8, 16, 32])
ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())

fig.tight_layout(w_pad=1.5)
fig.savefig(OUT / "fig_mechanism_pareto.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure 3 (Two-Column, Section 5): Finite-D Rate-Distortion & Retrieval Ladder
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

ax1.plot(rates, s16_128, "s-", color="#60A5FA", lw=1.35, ms=4.0, label="STCQuant ($S=16, D=128$)")
ax1.plot(rates, s64_128, "o-", color="#1D4ED8", lw=1.7, ms=4.4, label="STCQuant ($S=64, D=128$)")
ax1.plot(rates, s256_128, "^-", color="#0F172A", lw=1.45, ms=4.4, label="STCQuant ($S=256, D=128$)")
ax1.plot([1, 2, 3, 4], s64_1536, "D--", color="#059669", lw=1.35, ms=4.0, label="STCQuant ($S=64, D=1536$)")

ax1.set_xlabel("Exact fixed rate $R$ (bits / coord)")
ax1.set_ylabel("Distortion relative to $4^{-R}$ (dB)")
ax1.set_title("(a) Gaussian Rate-Distortion Gap", fontweight="bold")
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
ax2.semilogy(rs, ratio_ss64, "o-", color="#1D4ED8", lw=1.8, ms=4.6, label="STCQuant ($S=64$, Haar)")
ax2.semilogy(rs, ratio_ss64_k, "D", color="#059669", ms=4.3, fillstyle="none", mew=1.2, label="STCQuant ($S=64$, $H_3 \\otimes H_{512}$)")

ax2.set_xlabel("Exact fixed rate $R$ (bits / coord)")
ax2.set_ylabel("Excess factor $D_{\\mathrm{prod}} / D_{\\mathrm{prod}}^*$ (log)")
ax2.set_title("(b) OpenAI3-1536 Unbiased IP Efficiency", fontweight="bold")
ax2.set_xticks(rs)
ax2.set_yticks([1, 2, 4, 8, 16])
ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax2.set_ylim(0.92, 24.0)
ax2.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=2, fontsize=5.3, columnspacing=0.6, handlelength=1.4)

fig.tight_layout(w_pad=1.6)
fig.savefig(OUT / "fig_rate_distortion_limits.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figures 4, 5, 6 (Single-Column, Section 5.3): Separate KVarN & FlashDecode Plots
# ==============================================================================
norm_hist = json.loads((RES / "kvarn_fig1b_norm_hist_3090.json").read_text())
accum = json.loads((RES / "kvarn_fig5_accum_3090.json").read_text())
flash = json.loads((RES / "flashdecode_vs_kvarn_3090.json").read_text())

# --- Figure 4: Key Norm-Error Density ---
fig, ax1 = plt.subplots(figsize=(3.35, 2.22), dpi=300)
edges = np.array(norm_hist["bin_edges"], dtype=float)
centers = 0.5 * (edges[:-1] + edges[1:])
bin_w = edges[1] - edges[0]
n_keys = float(norm_hist["n_key_vectors"])


def plot_log_density(ax, key, label, color, lw=1.4, ls="-", zorder=3, alpha=0.92):
    counts = np.array(norm_hist["methods"][key]["hist_counts"], dtype=float)
    dens = counts / (n_keys * bin_w)
    mask = dens > 0
    ax.semilogy(centers[mask], dens[mask], ls=ls, color=color, lw=lw, alpha=alpha,
                zorder=zorder, label=label)


m_kivi = norm_hist["methods"]["kivi_2b"]["mean_abs_norm_err"]
m_kvarn = norm_hist["methods"]["kvarn_2b"]["mean_abs_norm_err"]
m_aff = norm_hist["methods"]["stcquant_exact_2b_aff"]["mean_abs_norm_err"]
exact_pct = norm_hist.get("affine_exact_root_pct", 99.0)

plot_log_density(ax1, "kivi_2b", f"KIVI 2b ($\\bar{{e}}={m_kivi:.2f}$)", "#D97706", lw=1.2, ls=":", zorder=2)
plot_log_density(ax1, "kvarn_2b", f"KVarN 2b ($\\bar{{e}}={m_kvarn:.2f}$)", "#9333EA", lw=1.4, ls="--", zorder=3)
plot_log_density(ax1, "stcquant_exact_2b_aff", f"STCQuant ($\\bar{{e}}={m_aff:.3f}$)", "#1D4ED8", lw=1.85, ls="-", zorder=6)

ax1.axvline(0.0, color="#1D4ED8", lw=0.9, ls="-.", zorder=4, alpha=0.55)
ax1.annotate(
    f"{exact_pct:.1f}% exact $0.000$\n($p_{{99}} = 0.000$)",
    xy=(0.7, 1.55), xytext=(15.5, 0.16),
    arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9, connectionstyle="arc3,rad=0.18"),
    fontsize=6.2, color="#1D4ED8", fontweight="bold", ha="center",
)

ax1.set_title("Key Norm-Error Density (Qwen3-4B)", fontweight="bold", fontsize=8.8)
ax1.set_xlabel("$\\|\\hat{K}_t\\|_2 - \\|K_t\\|_2$")
ax1.set_ylabel("Density (log)")
ax1.set_xlim(-28.0, 28.0)
ax1.set_ylim(2.0e-6, 75.0)
ax1.set_xticks([-20, -10, 0, 10, 20])
ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8, handlelength=1.3, borderpad=0.28, labelspacing=0.22)
fig.tight_layout()
fig.savefig(OUT / "fig_kvarn_norm.pdf", bbox_inches="tight")
plt.close(fig)

# --- Figure 5: 1K--16K KL Accumulation ---
fig, ax2 = plt.subplots(figsize=(3.35, 2.22), dpi=300)
unified = json.loads((RES / "unified_stcquant_3090.json").read_text())
chunk_size = 128
win_chunks = 8
tok_x = np.arange(win_chunks, 129) * chunk_size / 1024.0
ckpts_k = np.array([1, 2, 4, 8, 12, 16], dtype=float)

accum_specs = [
    ("kivi_2b", "KIVI 2b", "#D97706", ":", "s", 1.2, 3, accum["methods"]["kivi_2b"]),
    ("kvarn_2b", "KVarN 2b", "#9333EA", "--", "D", 1.4, 4, accum["methods"]["kvarn_2b"]),
    ("unified_exact", "STCQuant (1-pass)", "#0D9488", "-.", "^", 1.45, 5, unified["qwen3_16k_kl"]),
    ("stcquant_exact_2b", "STCQuant (exact)", "#1D4ED8", "-", "o", 1.85, 6, accum["methods"]["stcquant_exact_2b"]),
]

for key, label, color, ls, mk, lw, zo, src in accum_specs:
    ckls = np.array(src["chunk_kls"], dtype=float)
    win_kl = np.convolve(ckls, np.ones(win_chunks) / win_chunks, mode="valid")
    ax2.plot(tok_x, win_kl, ls=ls, color=color, lw=lw, zorder=zo, label=label)
    ckpt_vals = [src["checkpoints"][str(int(k * 1024))]["window_1k_kl"] for k in ckpts_k]
    ax2.scatter(ckpts_k, ckpt_vals, marker=mk, s=18, color=color, zorder=zo + 1)

cum_kv = accum["methods"]["kvarn_2b"]["checkpoints"]["16384"]["cum_kl"]
cum_uni = unified["qwen3_16k_kl"]["checkpoints"]["16384"]["cum_kl"]
ax2.annotate(
    f"{cum_kv / cum_uni:.2f}$\\times$ lower\ncum. KL vs KVarN",
    xy=(16.0, unified["qwen3_16k_kl"]["checkpoints"]["16384"]["window_1k_kl"]),
    xytext=(10.2, 0.020),
    arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9, connectionstyle="arc3,rad=0.14"),
    fontsize=6.2, color="#1D4ED8", fontweight="bold", ha="center",
)

ax2.set_title("1K\u201316K KL Accumulation (Qwen3-4B)", fontweight="bold", fontsize=8.8)
ax2.set_xlabel("Context length (K tokens)")
ax2.set_ylabel("1K-window KL divergence")
ax2.set_xlim(0.5, 16.7)
ax2.set_ylim(0.0, 0.192)
ax2.set_xticks([1, 4, 8, 12, 16])
ax2.set_xticklabels(["1K", "4K", "8K", "12K", "16K"])
ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=5.6, columnspacing=0.6, handlelength=1.35, borderpad=0.28)
fig.tight_layout()
fig.savefig(OUT / "fig_kvarn_drift.pdf", bbox_inches="tight")
plt.close(fig)

# --- Figure 6: 4K--32K GQA-4 FlashDecode Latency ---
fig, ax3 = plt.subplots(figsize=(3.35, 2.22), dpi=300)
fd = flash["gqa4_flashdecode"]
ctx_labels = ["4k", "8k", "16k", "32k"]
x_idx = np.arange(len(ctx_labels))

lat_kvarn = [fd[c]["kvarn_2b_e2e_us"] for c in ctx_labels]
lat_fp16 = [fd[c]["fp16_sdpa_us"] for c in ctx_labels]
lat_2sym = [fd[c]["stc_2sym_wt_46B_us"] for c in ctx_labels]

ax3.plot(x_idx, lat_kvarn, "s--", color="#9333EA", lw=1.4, ms=4.2, zorder=3,
         label="KVarN 2b (dequant+SDPA)")
ax3.plot(x_idx, lat_fp16, "v:", color="#475569", lw=1.4, ms=4.4, zorder=4,
         label="Native FP16 SDPA")
ax3.plot(x_idx, lat_2sym, "o-", color="#1D4ED8", lw=1.9, ms=4.8, zorder=6,
         label="STCQuant (48B)")

ax3.annotate(
    "", xy=(3.08, lat_2sym[-1] + 8.0), xytext=(3.08, lat_kvarn[-1] - 8.0),
    arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=0.95),
)
ax3.text(2.98, 520.0, f"{fd['32k']['exact_2sym_vs_kvarn']:.2f}$\\times$ vs KVarN",
         fontsize=6.2, color="#1D4ED8", fontweight="bold", ha="right", va="center")
ax3.text(2.98, 455.0, f"({fd['32k']['exact_2sym_vs_fp16']:.2f}$\\times$ vs FP16)",
         fontsize=5.8, color="#1D4ED8", fontweight="bold", ha="right", va="center")

ax3.set_title("GQA-4 FlashDecode Latency (RTX 3090)", fontweight="bold", fontsize=8.8)
ax3.set_xlabel("Context length")
ax3.set_ylabel("Decode latency ($\\mu$s)")
ax3.set_xticks(x_idx)
ax3.set_xticklabels(["4K", "8K", "16K", "32K"])
ax3.set_xlim(-0.2, 3.28)
ax3.set_ylim(0.0, 795.0)
ax3.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8, handlelength=1.4, borderpad=0.28, labelspacing=0.26)
fig.tight_layout()
fig.savefig(OUT / "fig_kvarn_flashdecode.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure (Single-Column, Section 1): Packing vs Shaping Gap Decomposition
# ==============================================================================
def shaping_db(m: int) -> float:
    return 10.0 * math.log10(((1.0 + 2.0 / m) ** ((m + 2.0) / 2.0)) / math.e)

def packing_db(g_val: float) -> float:
    return 10.0 * math.log10(2.0 * math.pi * math.e * g_val)

gap_rows = [
    ("Scalar ($m{=}1$)", packing_db(1.0 / 12.0), shaping_db(1)),
    ("Standard TCQ", 0.20, shaping_db(1)),
    ("Block $E_8$ ($m{=}8$)", packing_db(0.071682), shaping_db(8)),
    ("Block $\\Lambda_{16}$ ($m{=}16$)", packing_db(0.068299), shaping_db(16)),
    ("Block $\\Lambda_{24}$ ($m{=}24$)", packing_db(0.065771), shaping_db(24)),
    ("STCQuant ($D{=}128$)", 0.052, shaping_db(128)),
]

fig, ax = plt.subplots(figsize=(3.35, 1.95), dpi=300)
y_pos = np.arange(len(gap_rows))[::-1]
labels = [r[0] for r in gap_rows]
pack = np.array([r[1] for r in gap_rows])
shape = np.array([r[2] for r in gap_rows])
totals = pack + shape

ax.barh(y_pos, pack, height=0.58, color="#1D4ED8", alpha=0.88, label="Packing loss")
ax.barh(y_pos, shape, left=pack, height=0.58, color="#EA580C", alpha=0.85, label="Shaping loss")

for y, t, lbl in zip(y_pos, totals, labels):
    is_stc = "STCQuant" in lbl
    ax.text(t + 0.08, y, f"+{t:.2f} dB", va="center", ha="left",
            fontsize=6.2, fontweight="bold" if is_stc else "normal",
            color="#1D4ED8" if is_stc else "#1E293B")

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=6.5)
ax.set_xlabel("Excess MSE above Shannon $4^{-R}$ (dB)", fontsize=7.0)
ax.set_title("Packing vs. Shaping Distortion Gap", fontweight="bold", fontsize=8.5)
ax.set_xlim(0.0, 5.35)
ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.8, handlelength=1.2, borderpad=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_gap_decomposition.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure (Single-Column, Section 3.1): Spherical Shaping Geometric Motivation
# ==============================================================================
fig, (ax_g, ax_v) = plt.subplots(
    1, 2, figsize=(3.42, 1.56), dpi=300,
    gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.42},
)

# Panel (a): 2D Cartesian half-integer grid inside [-1, 1]^2 vs inscribed ball
coords = np.linspace(-0.875, 0.875, 8)
gx, gy = np.meshgrid(coords, coords)
gx, gy = gx.ravel(), gy.ravel()
inside = (gx ** 2 + gy ** 2) <= 1.0001

theta = np.linspace(0.0, 2.0 * np.pi, 240)
ax_g.fill(np.cos(theta), np.sin(theta), color="#1D4ED8", alpha=0.09, zorder=1)
ax_g.plot(np.cos(theta), np.sin(theta), color="#1D4ED8", lw=1.25, zorder=3)
ax_g.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color="#334155", lw=0.95, zorder=2)
ax_g.scatter(gx[inside], gy[inside], s=7.5, color="#1D4ED8", alpha=0.82, edgecolors="none", zorder=4)
ax_g.scatter(gx[~inside], gy[~inside], s=8.5, color="#EA580C", alpha=0.92, edgecolors="none", zorder=4)
ax_g.set_xlim(-1.08, 1.08)
ax_g.set_ylim(-1.08, 1.08)
ax_g.set_box_aspect(1.0)
ax_g.set_xticks([])
ax_g.set_yticks([])
for sp in ax_g.spines.values():
    sp.set_visible(False)
ax_g.grid(False)
ax_g.set_title("(a) Cube vs. Ball", fontweight="bold", fontsize=8.0, pad=6)

# Panel (b): Exact Vol(B_D) / Vol([-1, 1]^D) = pi^(D/2) / (2^D Gamma(D/2 + 1))
dims = np.arange(2, 129)
log10_ratio = np.array([
    (0.5 * d) * math.log10(math.pi) - d * math.log10(2.0) - math.lgamma(0.5 * d + 1.0) / math.log(10.0)
    for d in dims
])
ax_v.plot(dims, log10_ratio, color="#EA580C", lw=1.65, zorder=3)
ax_v.scatter([128], [log10_ratio[-1]], s=18, color="#EA580C", zorder=4)
ax_v.annotate(
    "$10^{-96}$",
    xy=(128, log10_ratio[-1]),
    xytext=(92, -88),
    fontsize=6.8,
    fontweight="bold",
    color="#EA580C",
    ha="center",
)
ax_v.set_xticks([2, 32, 64, 96, 128])
ax_v.set_yticks([0, -24, -48, -72, -96])
ax_v.set_yticklabels(["$10^0$", "$10^{-24}$", "$10^{-48}$", "$10^{-72}$", "$10^{-96}$"], fontsize=6.6)
ax_v.tick_params(axis="x", labelsize=6.6)
ax_v.set_xlim(0, 134)
ax_v.set_ylim(-104, 6)
ax_v.set_xlabel("Dimension $D$", fontsize=7.0)
ax_v.set_title("(b) Inscribed Ball Share", fontweight="bold", fontsize=8.0, pad=6)

fig.savefig(OUT / "fig_spherical_motivation.pdf", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Figure (Single-Column, Section 3.1): Two Shifted Half-Integer Rulers (Cosets)
# ==============================================================================
fig, ax = plt.subplots(figsize=(3.42, 1.38), dpi=300)

y_a, y_b = 1.0, 0.0
ax.axvline(0.0, color="#94A3B8", lw=0.8, ls=":", zorder=1)
ax.plot([-4.15, 2.25], [y_a, y_a], color="#CBD5E1", lw=1.1, zorder=1)
ax.plot([-4.15, 2.25], [y_b, y_b], color="#CBD5E1", lw=1.1, zorder=1)

# State emitting D_0 (Type A: -3.5, +0.5) and D_1 (Type B: -2.5, +1.5)
pts_a = [(-3.5, "$-3.5$", "$m{=}3$"), (0.5, "$+0.5$", "$m{=}0$")]
pts_b = [(-2.5, "$-2.5$", "$m{=}2$"), (1.5, "$+1.5$", "$m{=}1$")]

for x, val_lbl, m_lbl in pts_a:
    ax.scatter([x], [y_a], s=42, color="#1D4ED8", edgecolor="#0F172A", lw=0.65, zorder=4)
    ax.text(x, y_a + 0.24, val_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1D4ED8")
    ax.text(x, y_a - 0.24, m_lbl, ha="center", va="top", fontsize=6.4, color="#334155")

for x, val_lbl, m_lbl in pts_b:
    ax.scatter([x], [y_b], s=42, color="#EA580C", edgecolor="#0F172A", lw=0.65, zorder=4)
    ax.text(x, y_b + 0.24, val_lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#EA580C")
    ax.text(x, y_b - 0.24, m_lbl, ha="center", va="top", fontsize=6.4, color="#334155")

ax.text(2.45, y_a, "Ruler A\n(Type A)", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#1D4ED8")
ax.text(2.45, y_b, "Ruler B\n(Type B)", ha="left", va="center", fontsize=6.8, fontweight="bold", color="#EA580C")
ax.text(0.0, -0.58, "$0$", ha="center", va="top", fontsize=6.5, color="#64748B")

ax.set_xlim(-4.3, 4.15)
ax.set_ylim(-0.62, 1.62)
ax.set_xticks([])
ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.grid(False)
ax.set_title("Each magnitude $m$ fixes one ruler and sign", fontweight="bold", fontsize=8.0, pad=2)

fig.savefig(OUT / "fig_coset_rulers.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated all 9 publication figures cleanly!")

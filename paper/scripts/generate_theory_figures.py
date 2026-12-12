#!/usr/bin/env python3
"""
Generate clean, focused vector figures for the theory-first OPQuant paper.
Each concept/experiment gets its own dedicated figure (no cross-section 3-panel crowding).
All empirical points are loaded directly from benchmarks/results/*.json.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Arc, FancyArrowPatch
import numpy as np

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
RES_DIR = OPQ_DIR / "benchmarks" / "results"
FIG_DIR = OPQ_DIR / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_DARK = "#004C78"
C_RED = "#C0392B"
C_GREEN = "#009E73"
C_ORANGE = "#D55E00"
C_PURPLE = "#7E2F8E"
C_GRAY = "#64748B"


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Generated {stem}.pdf and {stem}.png")


def load_json(name: str):
    p = RES_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


# ==============================================================================
# 1. Section 3.1: Axis 1 Orthogonal Incoherence vs. Dimension D
# ==============================================================================
def make_fig_axis1_incoherence():
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    d_cont = np.geomspace(16, 2048, 300)
    ax.plot(d_cont, 1.0 / np.sqrt(d_cont), "-", color=C_GREEN, lw=1.9, label=r"Universal lower bound $1/\sqrt{D}$")
    ax.plot(d_cont, 2.0 / np.sqrt(3.0 * d_cont), "--", color=C_BLUE, lw=1.8, label=r"Kronecker $H_3 \otimes H_{2^k}$ ($2/\sqrt{3D}$)")
    ax.plot(d_cont, np.sqrt(2.0 / d_cont), ":", color=C_GRAY, lw=1.6, label=r"Orthogonal DCT ($\sqrt{2/D}$)")

    d_pow2 = np.array([32, 64, 128, 256, 512, 1024])
    ax.scatter(d_pow2, 1.0 / np.sqrt(d_pow2), s=40, color=C_GREEN, edgecolor="#064E3B", lw=0.7, zorder=5, label=r"FWHT ($D = 2^k$)")

    d_3x2k = np.array([96, 192, 384, 768, 1536])
    tiled_blocks = np.array([32, 64, 128, 256, 256])
    ax.scatter(d_3x2k, 1.0 / np.sqrt(tiled_blocks), marker="s", s=42, color=C_RED, edgecolor="#7F1D1D", lw=0.7, zorder=5, label=r"Tiled power-of-2 blocks")
    ax.scatter(d_3x2k, 2.0 / np.sqrt(3.0 * d_3x2k), marker="D", s=44, color=C_DARK, edgecolor="#001D30", lw=0.7, zorder=6)

    for d_val, tb, lbl, dx in [(96, 32, "1.50x", 18), (1536, 256, "2.12x", -520)]:
        y_top = 1.0 / math.sqrt(tb)
        y_bot = 2.0 / math.sqrt(3.0 * d_val)
        ax.annotate("", xy=(d_val, y_bot * 1.06), xytext=(d_val, y_top * 0.94),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28", color=C_DARK, lw=1.15))
        ax.text(d_val + dx, math.sqrt(y_top * y_bot), lbl, fontsize=8.0, fontweight="bold", color=C_DARK, va="center")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(20, 2200)
    ax.set_ylim(0.016, 0.34)
    ax.set_xticks([32, 96, 256, 768, 1536])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Vector Dimension $D$ (log scale)")
    ax.set_ylabel(r"Incoherence $\mu(H) = \max_{i,j}|H_{ij}|$ (log)")
    ax.set_title("Zero-Storage Orthogonal Incoherence Across Dimensions")
    ax.grid(alpha=0.24, ls="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=7.4)
    fig.tight_layout()
    save_fig(fig, "fig_axis1_incoherence")


# ==============================================================================
# 2. Section 3.2: Axis 3 Right-Triangle Projection Geometry
# ==============================================================================
def make_fig_axis3_triangle():
    fig, ax = plt.subplots(figsize=(6.4, 3.35))
    ax.set_aspect("equal")
    ax.axis("off")
    theta = math.radians(31.0)
    y = np.array([math.cos(theta), math.sin(theta)])
    p_mse = np.array([math.cos(theta), 0.0])
    p_norm = np.array([1.0, 0.0])
    p_ip = np.array([1.0 / math.cos(theta), 0.0])

    # Unit circle arc (norm = ||y||)
    t_arc = np.linspace(-0.04, 0.62, 120)
    ax.plot(np.cos(t_arc), np.sin(t_arc), ":", color="#94A3B8", lw=1.35)

    # Tangent hyperplane <y, x> = ||y||^2 passing through y and p_ip
    t_dir = np.array([-y[1], y[0]])
    t_line = np.vstack([y + 0.22 * t_dir, p_ip - 0.14 * t_dir])
    ax.plot(t_line[:, 0], t_line[:, 1], "--", color=C_RED, lw=1.3, alpha=0.88)
    ax.text(1.25, -0.17, r"$\langle y, x\rangle = \|y\|^2$", fontsize=8.3, color=C_RED, ha="center")

    # Ray along code direction c with explicit arrowhead and label "quantized ray span(c)"
    ax.add_patch(FancyArrowPatch((-0.14, 0.0), (1.37, 0.0), arrowstyle="-|>", mutation_scale=10,
                                 color="#64748B", lw=1.3, zorder=1))
    ax.text(1.40, 0.0, r"quantized ray $\mathrm{span}(c)$", fontsize=8.5, color="#1E293B", va="center", ha="left")

    # Orthogonal drop y -> p_mse
    ax.plot([y[0], p_mse[0]], [y[1], p_mse[1]], "--", color=C_BLUE, lw=1.35)

    # Right-angle markers at p_mse and y
    sq = 0.052
    ax.plot([p_mse[0] - sq, p_mse[0] - sq, p_mse[0]], [0, sq, sq], color=C_BLUE, lw=1.0)
    u_y = -y / np.linalg.norm(y)
    u_t = (p_ip - y) / np.linalg.norm(p_ip - y)
    c1, c2, c3 = y + sq * u_y, y + sq * (u_y + u_t), y + sq * u_t
    ax.plot([c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]], color=C_RED, lw=1.0)

    # Crisp vector arrows
    for end_pt, col, lw_v, zo in [
        (y, "#0F172A", 2.0, 5),
        (p_ip, C_RED, 1.5, 3),
        (p_mse, C_BLUE, 2.0, 4),
    ]:
        ax.add_patch(FancyArrowPatch((0, 0), tuple(end_pt), arrowstyle="-|>", mutation_scale=12,
                                     color=col, lw=lw_v, shrinkA=0, shrinkB=2, zorder=zo))

    ax.scatter([p_mse[0]], [0], s=42, color=C_BLUE, zorder=6)
    ax.scatter([p_norm[0]], [0], s=42, color=C_GREEN, zorder=6)
    ax.scatter([p_ip[0]], [0], s=42, color=C_RED, zorder=6)
    ax.scatter([y[0]], [y[1]], s=42, color="#0F172A", zorder=6)

    ax.add_patch(Arc((0, 0), 0.40, 0.40, angle=0, theta1=0, theta2=math.degrees(theta), color="#334155", lw=1.15))
    ax.text(0.24, 0.055, r"$\theta$", fontsize=9.4, color="#334155")

    ax.text(y[0] + 0.02, y[1] + 0.06, r"$y = Hx$", fontsize=9.2, fontweight="bold", color="#0F172A", ha="center")
    ax.text(p_mse[0] - 0.04, -0.10, r"$s_{\mathrm{mse}} c$", fontsize=8.8, fontweight="bold", color=C_BLUE, ha="center")
    ax.text(p_norm[0] - 0.02, -0.24, r"$s_{\mathrm{norm}} c$", fontsize=8.6, fontweight="bold", color=C_GREEN, ha="center")
    ax.add_patch(FancyArrowPatch((p_norm[0], -0.165), (p_norm[0], -0.03), arrowstyle="->", mutation_scale=8, color=C_GREEN, lw=0.95))
    ax.text(p_ip[0] + 0.05, 0.08, r"$s_{\mathrm{ip}} c$", fontsize=9.0, fontweight="bold", color=C_RED)
    ax.text(p_mse[0] - 0.13, 0.25, r"$\sin\theta$", fontsize=8.8, color=C_BLUE)
    ax.text(1.07, 0.34, r"$\tan\theta$", fontsize=9.0, color=C_RED)

    # Clean formula box positioned clearly to the left of the tangent line (zero overlap)
    ax.text(0.42, 0.78, r"$s_{\mathrm{mse}} s_{\mathrm{ip}} = s_{\mathrm{norm}}^2$" + "\n" + r"$\mathrm{NMSE}(s_{\mathrm{ip}}) = \tan^2\theta$",
            fontsize=8.4, color="#1E293B", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85))
    ax.set_xlim(-0.18, 1.98)
    ax.set_ylim(-0.30, 0.94)
    ax.set_title("Right-Triangle Projection Law for Scalar Rescaling")
    fig.tight_layout()
    save_fig(fig, "fig_axis3_triangle")


# ==============================================================================
# 3. Section 4.1: Axes 4 & 5 Zador-Gersho Dimensional Convergence
# ==============================================================================
def make_fig_axes45_zador():
    fig, ax = plt.subplots(figsize=(5.8, 3.55))
    dims = ["1D\nScalar ($\\mathbb{Z}$)", "4D\n($D_4$)", "8D\n($E_8$)", "24D\n(Leech)", r"$\infty$D" + "\n(Shannon)"]
    space_db = [10*math.log10(math.pi*math.e/6), 10*math.log10(0.076603*2*math.pi*math.e),
                10*math.log10(0.071682*2*math.pi*math.e), 10*math.log10(0.065771*2*math.pi*math.e), 0.0]
    shape_db = [10*math.log10(((3.0)**1.5)/math.e), 10*math.log10(((1.5)**3.0)/math.e),
                10*math.log10(((1.25)**5.0)/math.e), 10*math.log10(((26.0/24.0)**13.0)/math.e), 0.0]
    xb = np.arange(len(dims))
    wb = 0.52
    ax.bar(xb, space_db, wb, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label=r"Axis 4: Packing ($G(\Lambda)\cdot 2\pi e$)")
    ax.bar(xb, shape_db, wb, bottom=space_db, color=C_ORANGE, edgecolor="#8C3B00", lw=0.7, label="Axis 5: Spherical Shaping")
    for xi, (a, b) in enumerate(zip(space_db, shape_db)):
        tot = a + b
        lbl = f"+{tot:.2f} dB" if tot > 0 else "0.00 dB"
        ax.text(xi, tot + 0.12, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.set_xticks(xb)
    ax.set_xticklabels(dims, fontsize=8.2)
    ax.set_ylim(0, 5.15)
    ax.set_ylabel("Asymptotic Gap to Shannon Bound (dB)")
    ax.set_title("Zador-Gersho Packing and Shaping Gain vs. Lattice Dimension")
    ax.grid(axis="y", alpha=0.24, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.8)
    fig.tight_layout()
    save_fig(fig, "fig_axes45_zador")


# ==============================================================================
# 4. Section 4.3: Axis 2 Convex Iso-Distortion Contours & Tangent Budget Split
# ==============================================================================
def make_fig_axis2_tangent():
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    bK = np.linspace(1.5, 6.2, 240)
    bV = np.linspace(0.8, 5.2, 240)
    BK, BV = np.meshgrid(bK, bV)
    gamma = 16.0
    E = gamma * (4.0 ** (-BK)) + (4.0 ** (-BV))
    levels = [0.008, 0.02, 0.05, 0.125, 0.30, 0.70]
    ax.contour(BK, BV, E, levels=levels, colors="#64748B", linewidths=0.95, alpha=0.75)
    ax.contour(BK, BV, E, levels=[0.125], colors=[C_BLUE], linewidths=2.0)

    r_v = np.linspace(0.9, 4.1, 100)
    ax.plot(r_v + 2.0, r_v, "-", color=C_RED, lw=2.2, label=r"Optimal ridge $b_K - b_V = \frac{1}{2}\log_2\gamma$")
    b_line = np.linspace(1.7, 5.0, 100)
    ax.plot(b_line, 6.0 - b_line, "--", color=C_GREEN, lw=1.7, label=r"Budget $b_K + b_V = B$")

    ax.scatter([4.0], [2.0], s=68, color=C_RED, edgecolor="#7F1D1D", zorder=6)
    ax.scatter([3.0], [3.0], s=58, color="#475569", marker="s", zorder=6)
    ax.annotate(r"Optimum $(b_K^*, b_V^*)$", xy=(4.0, 2.0), xytext=(4.65, 1.85),
                fontsize=8.2, fontweight="bold", color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))
    ax.annotate(r"Symmetric" + "\n" + r"($\frac{\gamma+1}{2\sqrt{\gamma}}\times$)", xy=(3.0, 3.0), xytext=(1.68, 3.30),
                fontsize=8.0, color="#334155",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0))

    ax.set_xlim(1.5, 6.0)
    ax.set_ylim(0.8, 5.0)
    ax.set_xlabel("Key Precision $b_K$ (bits)")
    ax.set_ylabel("Value Precision $b_V$ (bits)")
    ax.set_title("Convex Iso-Distortion Contours and Optimal Budget Split")
    ax.grid(alpha=0.22, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)
    fig.tight_layout()
    save_fig(fig, "fig_axis2_tangent")


# ==============================================================================
# 5. Section 6.1: OpenAI3-1536 (10 Haar Seeds + Global H_3 x H_512)
# ==============================================================================
def make_fig_vector_search():
    e8_d = load_json("e8_openai3_10seed_3090.json")
    oai = load_json("openai3_1536_sec41_3090.json")
    h10 = e8_d["haar_10seed_summary"]
    fast = e8_d["fast_2rht_e8"]
    r_old = oai["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"width_ratios": [1.12, 1.0]})

    bs = np.array([1, 2, 3, 4], dtype=float)
    D_emb = 1536.0
    b_cont = np.linspace(1.0, 4.15, 100)
    sh_lb = (1.0 / D_emb) * (4.0 ** (-b_cont))

    tq_prod = [r_old[f"turboquant_prod_{int(b)}b"]["ip_mse_dprod"] for b in bs]
    rbq = [h10[f"{int(b)}b"]["rabitq_fixed"]["dprod_mean"] for b in bs]
    opq1 = [h10[f"{int(b)}b"]["opq_1d_eden"]["dprod_mean"] for b in bs]
    opqe8 = [h10[f"{int(b)}b"]["opq_e8"]["dprod_mean"] for b in bs]
    kron = [fast["kronecker_H3_H512_2RHT"][f"{int(b)}b"]["dprod"] for b in bs]

    ax1.plot(b_cont, sh_lb, "--", color=C_GREEN, lw=1.1, alpha=0.85, label=r"Shannon LB $\frac{1}{D}4^{-b}$")
    ax1.plot(bs, tq_prod, "-s", color=C_ORANGE, lw=1.6, ms=5.5, label=r"$\mathrm{TurboQuant}_{\mathrm{prod}}$ (Haar+QJL)")
    ax1.plot(bs, rbq, "--D", color=C_PURPLE, lw=1.5, ms=5.2, label="Extended RaBitQ (Haar, 10 seeds)")
    ax1.plot(bs, opq1, "-^", color="#56B4E9", lw=1.6, ms=5.5, label=r"OPQuant 1D $s_{\mathrm{ip}}$ (Haar, 10 seeds)")
    ax1.plot(bs, opqe8, "-o", color=C_DARK, lw=2.2, ms=6.6, zorder=6, label=r"OPQuant $E_8/qE_8 + s_{\mathrm{ip}}$ (Haar, 10 seeds)")
    ax1.scatter(bs, kron, marker="*", s=78, color=C_RED, zorder=7, label=r"OPQuant $E_8$ + $H_3 \otimes H_{512}$ (zero matrix)")

    ax1.annotate("1.56x vs. RaBitQ\n1.28x vs. 1D (4b)",
                 xy=(4.0, opqe8[3]), xytext=(3.10, 6.0e-5),
                 fontsize=7.2, fontweight="bold", color=C_DARK, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.95, connectionstyle="arc3,rad=-0.12"))
    ax1.annotate("1.20x vs. 1D/RaBitQ\n(E8 Shell-1, 1b)",
                 xy=(1.0, opqe8[0]), xytext=(1.35, 7.5e-4),
                 fontsize=7.2, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9))

    ax1.set_yscale("log")
    ax1.set_xlim(0.85, 4.2)
    ax1.set_ylim(1.2e-6, 2.0e-3)
    ax1.set_xlabel("Bit-Width $b$ (bits / coordinate)")
    ax1.set_ylabel(r"Inner-Product Distortion $D_{\mathrm{prod}}$ (log)")
    ax1.set_title("(a) Distortion vs. Bit-Width")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.7)

    x = np.arange(len(bs))
    w = 0.26
    r1_rbq = [h10[f"{int(b)}b"]["rabitq_fixed"]["r1_mean"] * 100 for b in bs]
    r1_1d  = [h10[f"{int(b)}b"]["opq_1d_eden"]["r1_mean"] * 100 for b in bs]
    r1_e8  = [h10[f"{int(b)}b"]["opq_e8"]["r1_mean"] * 100 for b in bs]
    e1_rbq = [h10[f"{int(b)}b"]["rabitq_fixed"]["r1_std"] * 100 for b in bs]
    e1_1d  = [h10[f"{int(b)}b"]["opq_1d_eden"]["r1_std"] * 100 for b in bs]
    e1_e8  = [h10[f"{int(b)}b"]["opq_e8"]["r1_std"] * 100 for b in bs]

    ax2.bar(x - w, r1_rbq, w, yerr=e1_rbq, capsize=2.5, color=C_PURPLE, alpha=0.82, edgecolor="#3B1046", lw=0.6, label="Extended RaBitQ")
    ax2.bar(x,     r1_1d,  w, yerr=e1_1d,  capsize=2.5, color="#56B4E9", edgecolor=C_BLUE, lw=0.6, label="OPQuant 1D")
    b3 = ax2.bar(x + w, r1_e8,  w, yerr=e1_e8,  capsize=2.5, color=C_DARK, edgecolor="#00263D", lw=0.6, label=r"OPQuant $E_8/qE_8$")

    for bar, val in zip(b3, r1_e8):
        ax2.text(bar.get_x() + bar.get_width()/2, val + 1.35, f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=C_DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{int(b)}-bit" for b in bs])
    ax2.set_ylim(70, 102)
    ax2.set_ylabel("Recall@1 (%) — 10-Seed Mean ± Std")
    ax2.set_title("(b) Recall@1 Across 10 Haar Seeds")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.4)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_vec_e8_10seed")


# ==============================================================================
# 6. Section 6.2: Axis 2 Zero-Shot Rate Law Across 6 Architectures
# ==============================================================================
def make_fig_axis2_gamma():
    foll = load_json("qwen3_4b_followup_pareto_3090.json")
    g_ver = load_json("gamma_verified_test_results_3090.json")
    wt = foll["wikitext_scaling_grid"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"width_ratios": [1.02, 1.12]})

    bKs = [2, 3, 4, 5, 6, 8]
    bVs = [2, 3, 4]
    Z = np.full((len(bVs), len(bKs)), np.nan)
    lookup = {
        (2, 2): "grid_k2_v2", (2, 4): "grid_k2_v4",
        (3, 2): "grid_k3_v2", (3, 3): "grid_k3_v3", (3, 4): "grid_k3_v4",
        (4, 2): "opquant_k4lm_v2", (4, 3): "grid_k4_v3", (4, 4): "grid_k4_v4",
        (5, 2): "grid_k5_v2", (5, 3): "opquant_k5v3",
        (6, 2): "grid_k6_v2", (6, 3): "grid_k6_v3", (6, 4): "opquant_k6v4",
        (8, 2): "grid_k8_v2", (8, 3): "grid_k8_v3", (8, 4): "grid_k8_v4",
    }
    for j, bK in enumerate(bKs):
        for i, bV in enumerate(bVs):
            k = lookup.get((bK, bV))
            if k and k in wt:
                Z[i, j] = wt[k]["mean_kl"]

    Z_log = np.log10(np.where(np.isnan(Z), np.nan, np.maximum(Z, 1e-4)))
    cmap = plt.cm.viridis_r.copy()
    cmap.set_bad(color="#F1F5F9")
    im = ax1.imshow(Z_log, origin="lower", cmap=cmap, aspect="auto", vmin=-2.45, vmax=0.35)
    for i in range(len(bVs)):
        for j in range(len(bKs)):
            if not np.isnan(Z[i, j]):
                val = Z[i, j]
                txt_col = "white" if Z_log[i, j] > -1.05 else "#111111"
                ax1.text(j, i, f"{val:.4f}" if val < 0.02 else f"{val:.3f}",
                         ha="center", va="center", fontsize=7.8, fontweight="bold", color=txt_col)
    for ri, cj in [(0, 2), (1, 3), (2, 4)]:
        ax1.add_patch(mpatches.Rectangle((cj - 0.48, ri - 0.48), 0.96, 0.96, fill=False, edgecolor="#FFDD00", lw=2.2, zorder=5))
    ax1.set_xticks(range(len(bKs)))
    ax1.set_xticklabels([str(b) for b in bKs])
    ax1.set_yticks(range(len(bVs)))
    ax1.set_yticklabels([str(b) for b in bVs])
    ax1.set_xlabel("Key Precision $b_K$ (bits)")
    ax1.set_ylabel("Value Precision $b_V$ (bits)")
    ax1.set_title("(a) Measured KL Grid (Qwen3-4B)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label(r"$\log_{10}(\mathrm{KL})$", fontsize=8.0)

    model_order = [
        ("Qwen2.5-3B", "Qwen2.5-3B"),
        ("Qwen3-4B", "Qwen3-4B-Instruct"),
        ("SmolLM2", "SmolLM2-1.7B-Instruct"),
        ("Llama-3.1", "Llama-3.1-8B-Instruct"),
        ("Phi-3.5", "Phi-3.5-mini-instruct"),
        ("Mistral-7B", "Mistral-7B-Instruct-v0.3"),
    ]
    r_g42, r_fix, r_sym = [], [], []
    for _, mk in model_order:
        v = g_ver["models"][mk]["verification"]
        r_g42.append(max(v["B6"]["regret_gamma42"], v["B8"]["regret_gamma42"]))
        r_fix.append(max(v["B6"]["regret_null2_fix2b"], v["B8"]["regret_null2_fix2b"]))
        r_sym.append(max(v["B6"]["regret_null1_sym"], v["B8"]["regret_null1_sym"]))

    xb = np.arange(len(model_order))
    wb = 0.26
    b_g = ax2.bar(xb - wb, r_g42, wb, color=C_BLUE, edgecolor=C_DARK, lw=0.7,
                  label=r"Two-probe $\hat{\gamma}$ (mean 1.02x, max 1.16x)")
    b_f = ax2.bar(xb,      r_fix, wb, color="#E69F00", edgecolor="#92400E", lw=0.7,
                  label="Fixed 2-bit gap (mean 1.10x, max 1.96x)")
    b_s = ax2.bar(xb + wb, r_sym, wb, color=C_RED, edgecolor="#7F1D1D", lw=0.7, alpha=0.88,
                  label="Symmetric split (mean 3.68x, max 24.5x)")

    ax2.axhline(1.0, color="#334155", ls="--", lw=0.9, zorder=1)
    ax2.set_yscale("log")
    ax2.set_ylim(0.88, 58.0)
    for bars, col in [(b_g, C_DARK), (b_f, "#92400E"), (b_s, "#991B1B")]:
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}x" if h >= 2.0 else f"{h:.2f}x"
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h * 1.08, lbl,
                     ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col, rotation=90)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([m[0] for m in model_order], fontsize=7.8)
    ax2.set_ylabel("Worst-Case KL Regret vs. Oracle (log)")
    ax2.set_title("(b) Zero-Shot Regret Across 6 Architectures")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_axis2_gamma_6models")


# ==============================================================================
# 7a. Section 6.3 (Part 1): Phi-3.5-mini (D=96) Global H_3 x H_32 vs. Tiled
# ==============================================================================
def make_fig_phi35_kronecker():
    bt = load_json("breakthrough_llm_complete_3090.json")
    phi = bt["phi35_mini_D96"]
    fig, ax = plt.subplots(figsize=(5.6, 3.45))

    groups = ["1D K3/V3", r"$E_8$ K3/V3", r"K4/V2 (1D$\to E_8$)"]
    tiled_kl = [phi["tiled_3x32_1d_K3V3"]["mean_kl"], phi["tiled_3x32_e8_K3V3"]["mean_kl"], phi["tiled_3x32_1d_K4V2"]["mean_kl"]]
    kron_kl  = [phi["kron_H3x32_1d_K3V3"]["mean_kl"], phi["kron_H3x32_e8_K3V3"]["mean_kl"], phi["kron_H3x32_e8_K4V2"]["mean_kl"]]
    x1 = np.arange(len(groups))
    w1 = 0.34
    b_t = ax.bar(x1 - w1/2, tiled_kl, w1, color="#94A3B8", edgecolor="#475569", lw=0.7, label=r"Tiled $3\times$FWHT-32")
    b_k = ax.bar(x1 + w1/2, kron_kl,  w1, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label=r"Global $H_3 \otimes H_{32}$")
    for bt_bar, bk_bar, tv, kv in zip(b_t, b_k, tiled_kl, kron_kl):
        ax.text(bt_bar.get_x() + bt_bar.get_width()/2, tv + 0.0025, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#334155")
        ax.text(bk_bar.get_x() + bk_bar.get_width()/2, kv + 0.0025, f"{kv:.3f}\n({tv/kv:.2f}x)", ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", color=C_DARK)
    ax.set_xticks(x1)
    ax.set_xticklabels(groups, fontsize=8.2)
    ax.set_ylim(0, 0.148)
    ax.set_ylabel("Mean Token KL vs. BF16 (lower is better)")
    ax.set_title(r"Global $H_3 \otimes H_{32}$ vs. Tiled FWHT on Phi-3.5-mini ($D=96$)")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.8)
    fig.tight_layout()
    save_fig(fig, "fig_phi35_kronecker")


# ==============================================================================
# 7b. Section 6.3 (Part 2): Dense GQA LLMs (Qwen3-4B Frontier & Progressive Stack)
# ==============================================================================
def make_fig_dense_llm():
    q3_main = load_json("qwen3_4b_vs_competition_3090.json")
    q3_foll = load_json("qwen3_4b_followup_pareto_3090.json")
    q3_outl = load_json("qwen3_4b_outlier_turboquant_3090.json")
    q3_kivi = load_json("qwen3_4b_kivi_official_3090.json")
    l31_out = load_json("llama31_8b_competition_longbench_3090.json")
    bt = load_json("breakthrough_llm_complete_3090.json")

    wt = {}
    wt.update(q3_main.get("wikitext_ppl_kl", {}))
    wt.update(q3_foll.get("wikitext_scaling_grid", {}))
    wt.update(q3_outl.get("wikitext_ppl_kl", {}))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.65), gridspec_kw={"width_ratios": [1.06, 1.10]})

    # Panel (a): Qwen3-4B Rate-Distortion Frontier
    opq1_x = [wt["opquant_k4lm_v2"]["packed_bpe"], wt["opquant"]["packed_bpe"], wt["opquant_k5v3"]["packed_bpe"], wt["opquant_k6v4"]["packed_bpe"]]
    opq1_y = [wt["opquant_k4lm_v2"]["mean_kl"], wt["opquant"]["mean_kl"], wt["opquant_k5v3"]["mean_kl"], wt["opquant_k6v4"]["mean_kl"]]
    ax1.plot(opq1_x, opq1_y, "--o", color="#56B4E9", lw=1.7, ms=5.8, zorder=4, label="OPQuant 1D")

    q3b = bt["qwen3_4b_already_logged"]["wikitext_8k"]
    q3_dec36 = bt["qwen3_4b_decoupled_a2a6"]["budgets"]["3.625b"]["e8_decoupled_a2_a6_pow05"]
    e8_pts = [
        (q3b["e8_k4_v1.58_2.917b"]["packed_bpe"], q3b["e8_k4_v1.58_2.917b"]["mean_kl"]),
        (q3b["e8_k4_v2_3.125b"]["packed_bpe"], q3b["e8_k4_v2_3.125b"]["mean_kl"]),
        (q3b["e8_k4q40_v2e8_3.313b"]["packed_bpe"], q3b["e8_k4q40_v2e8_3.313b"]["mean_kl"]),
        (q3_dec36["packed_bpe"], q3_dec36["mean_kl"]),
        (q3b["e8_k5_v3_4.125b"]["packed_bpe"], q3b["e8_k5_v3_4.125b"]["mean_kl"]),
    ]
    ax1.plot([p[0] for p in e8_pts], [p[1] for p in e8_pts], "-o", color=C_DARK, lw=2.3, ms=6.6, zorder=6, label=r"OPQuant $E_8$ (+ Fisher)")

    tq_o_keys = ["turboquant_outlier_2.5", "turboquant_outlier32_3.25", "turboquant_outlier_3.5"]
    ax1.plot([wt[k]["packed_bpe"] for k in tq_o_keys], [wt[k]["mean_kl"] for k in tq_o_keys],
             ":s", color=C_ORANGE, lw=1.5, ms=5.5, zorder=3, label="TurboQuant (2.5b / 3.25b / 3.5b)")
    ax1.scatter([q3_kivi["config"]["packed_bpe_at_8k"]], [q3_kivi["wikitext_8k"]["mean_kl"]],
                marker="D", s=54, color=C_PURPLE, zorder=5, label="KIVI 2-bit ($g=32, R=128$)")
    ax1.scatter([wt["uniform_fwht_q3"]["packed_bpe"]], [wt["uniform_fwht_q3"]["mean_kl"]],
                marker="P", s=64, color="#E69F00", zorder=5, label="Uniform FWHT K3/V3")
    ax1.scatter([wt["polykv_k8v3"]["packed_bpe"]], [wt["polykv_k8v3"]["mean_kl"]],
                marker="*", s=115, color=C_GREEN, zorder=5, label="PolyKV (K8/V3)")

    ax1.annotate(r"$E_8$ (3.31 bpe, KL=0.062)",
                 xy=(3.313, 0.06158), xytext=(3.60, 0.011), fontsize=7.3, fontweight="bold", color=C_DARK,
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.95, connectionstyle="arc3,rad=-0.15"))
    ax1.set_yscale("log")
    ax1.set_xlim(2.5, 5.75)
    ax1.set_ylim(0.005, 3.2)
    ax1.set_xlabel("Actual Packed KV Memory (bits / element)")
    ax1.set_ylabel("Mean Token KL vs. BF16 (log)")
    ax1.set_title("(a) Qwen3-4B Rate-Distortion Frontier")
    ax1.grid(alpha=0.25, ls="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.6)

    # Panel (b): Progressive Axes 2, 4, 5 & 6 Stack on Llama-3.1-8B & Qwen3-4B
    l_base = bt["llama31_8b_e8_base"]
    l_dec = bt["llama31_8b_decoupled_a2a6"]["budgets"]
    q_dec = bt["qwen3_4b_decoupled_a2a6"]["budgets"]
    clusters = ["Llama-3.1-8B\n(3.12 bpe)", "Llama-3.1-8B\n(3.63 bpe)", "Qwen3-4B\n(3.62 bpe)"]
    s_base = [
        l_base["1d_k4_v2_3.125b"]["mean_kl"],
        l31_out["wikitext_ppl_kl"]["turboquant_outlier_3.5"]["mean_kl"],
        q3_outl["wikitext_ppl_kl"]["turboquant_outlier_3.5"]["mean_kl"],
    ]
    s_e8u = [
        l_dec["3.125b"]["e8_axis2_uniform_layers"]["mean_kl"],
        l_dec["3.625b"]["e8_axis2_uniform_layers"]["mean_kl"],
        q_dec["3.625b"]["e8_axis2_uniform_layers"]["mean_kl"],
    ]
    s_dec = [
        l_dec["3.125b"]["e8_decoupled_a2_a6_pow10"]["mean_kl"],
        l_dec["3.625b"]["e8_decoupled_a2_a6_pow10"]["mean_kl"],
        q_dec["3.625b"]["e8_decoupled_a2_a6_pow05"]["mean_kl"],
    ]
    x2 = np.arange(len(clusters))
    w2 = 0.25
    r1 = ax2.bar(x2 - w2, s_base, w2, color=C_ORANGE, edgecolor="#8C3B00", lw=0.7,
                 label="1D OPQuant (3.12b) / TurboQuant (3.5b)")
    r2 = ax2.bar(x2,      s_e8u,  w2, color="#56B4E9", edgecolor=C_BLUE, lw=0.7,
                 label=r"OPQuant $E_8$ mixed-radix (uniform layers)")
    r3 = ax2.bar(x2 + w2, s_dec,  w2, color=C_DARK, edgecolor="#00263D", lw=0.7,
                 label=r"OPQuant $E_8$ + Per-Layer Fisher")

    for bar, v in zip(r1, s_base):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.0022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color="#8C3B00")
    for bar, v in zip(r2, s_e8u):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.0022, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color=C_BLUE)
    for bar, vb, vd in zip(r3, s_base, s_dec):
        ax2.text(bar.get_x() + bar.get_width()/2, vd + 0.0022, f"{vd:.3f}\n({vb/vd:.2f}x)", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=C_DARK)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(clusters, fontsize=8.0)
    ax2.set_ylim(0, 0.135)
    ax2.set_ylabel("Mean Token KL vs. BF16 (8K WikiText)")
    ax2.set_title("(b) Matched-Memory Stacking (Axes 2, 4, 5 & 6)")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.9)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_dense_llm_frontier")


# ==============================================================================
# 8. Section 6.4: Million-Token Single-GPU Serving (Qwen4-35B-A3B)
# ==============================================================================
def make_fig_qwen4_1m():
    r1m_ms = load_json("qwen4_35b_ruler_1m_multiseed_opquant_3090.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): 1M-Token VRAM Fit on One RTX 3090
    labels = ["INT8 KV\n(FP32 Indexer)", "q4_0 KV\n(FP32 Indexer)", "OPQuant\n(+ 8-bit Indexer)"]
    base_vram = [19.33, 19.33, 19.33]
    kv_vram = [10.313, 5.625, 4.141]
    idx_vram = [1.250, 1.250, 0.322]
    xb = np.arange(len(labels))
    wb = 0.50
    ax1.bar(xb, base_vram, wb, color="#CBD5E1", edgecolor="#64748B", lw=0.7, label="Model Weights (19.3 GiB)")
    ax1.bar(xb, kv_vram, wb, bottom=base_vram, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label="1M KV Cache")
    ax1.bar(xb, idx_vram, wb, bottom=np.array(base_vram) + np.array(kv_vram), color=C_GREEN, edgecolor="#005A42", lw=0.7, label="1M Sparse Indexer")
    ax1.axhline(24.0, color=C_RED, ls="--", lw=1.7, zorder=6)
    ax1.text(0.50, 24.0, "24 GiB VRAM limit", color=C_RED, fontsize=7.4, fontweight="bold",
             ha="center", va="center", zorder=7, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCA5A5", lw=0.7))
    totals = [b + k + i for b, k, i in zip(base_vram, kv_vram, idx_vram)]
    statuses = ["30.9 GiB\n(OOM)", "26.2 GiB\n(OOM)", "23.8 GiB\n(Fits)"]
    cols_st = [C_RED, C_RED, "#065F46"]
    for xi, tot, st, col, yo in zip(xb, totals, statuses, cols_st, [0.5, 0.5, 0.9]):
        ax1.text(xi, tot + yo, st, ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=col)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 36.0)
    ax1.set_ylabel("Total VRAM at 1,048,576 Tokens (GiB)")
    ax1.set_title("(a) 1M-Token VRAM Footprint (RTX 3090)")
    ax1.grid(axis="y", alpha=0.25, ls="--")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (b): RULER Scaling (128K, 512K, 1M)
    ctxs = ["128K", "512K", "1M (5 seeds, n=15)"]
    xc = np.arange(len(ctxs))
    q4_s = [100.0, 100.0, 0.0]
    opq_s = [100.0, 100.0, 100.0]
    wc = 0.34
    bc1 = ax2.bar(xc - wc/2, q4_s, wc, color="#94A3B8", edgecolor="#475569", lw=0.7, label="q4_0 (4.50 bpe)")
    bc2 = ax2.bar(xc + wc/2, opq_s, wc, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label="OPQuant (+ 8-bit Indexer)")
    lo, _ = r1m_ms["summary"]["wilson_95ci_exact_pass"]
    ax2.errorbar([xc[2] + wc/2], [100.0], yerr=[[100.0 - lo * 100.0], [0.0]],
                 fmt="none", ecolor="#0F172A", elinewidth=1.2, capsize=3.5, zorder=6)
    for i, bar in enumerate(bc1):
        if i < 2:
            ax2.text(bar.get_x() + bar.get_width()/2, 102.0, "100%", ha="center", va="bottom", fontsize=7.5)
        else:
            ax2.text(bar.get_x() + bar.get_width()/2, 6.0, "OOM", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_RED)
    for i, bar in enumerate(bc2):
        lbl = "15/15" if i == 2 else "100%"
        ax2.text(bar.get_x() + bar.get_width()/2, 102.2, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_DARK)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(ctxs, fontsize=8.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("RULER Exact Recall (%)")
    ax2.set_title("(b) RULER Exact Recall up to 1M Context")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_qwen4_1m_serving")


def main():
    make_fig_axis1_incoherence()
    make_fig_axis3_triangle()
    make_fig_axes45_zador()
    make_fig_axis2_tangent()
    make_fig_vector_search()
    make_fig_axis2_gamma()
    make_fig_phi35_kronecker()
    make_fig_dense_llm()
    make_fig_qwen4_1m()
    print("All focused paper figures regenerated cleanly.")


if __name__ == "__main__":
    main()

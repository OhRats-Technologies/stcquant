#!/usr/bin/env python3
"""Generate the first-page overview schematic (fig_overview.pdf).

Schematic only: deterministic illustrative points, no measured data.
Panels compare codebook geometries: (a) fixed-block lattice with faceted
outer boundary, (b) trellis product of 1D marginals inside the desired
ball, (c) SS-TCQ exact spherical ball with trellis path.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "paper" / "figures" / "fig_overview.pdf"

plt.rcParams.update({"font.family": "serif", "font.size": 9})
rng = np.random.default_rng(0)

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), dpi=300)
for ax in axes:
    ax.set_xlim(-1.28, 1.28)
    ax.set_ylim(-1.85, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")

# (a) Fixed-block lattice: tiled squares, faceted outer boundary.
ax = axes[0]
ax.set_title("(a) Block lattice", fontweight="bold", fontsize=10, pad=2)
for i in range(4):
    for j in range(4):
        ax.add_patch(Rectangle((-1 + 0.5 * i, -1 + 0.5 * j), 0.5, 0.5,
                               fill=False, edgecolor="#9CA3AF", lw=0.7))
pts = np.array([[-1 + 0.5 * i + 0.25, -1 + 0.5 * j + 0.25]
                for i in range(4) for j in range(4)], dtype=float)
pts += rng.normal(0, 0.045, pts.shape)
ax.scatter(pts[:, 0], pts[:, 1], s=8, color="#374151", zorder=3)
ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, edgecolor="#B91C1C", lw=1.7))
ax.text(0, -1.34, "fixed $m \\mid D$; faceted boundary", ha="center", fontsize=7.5)
ax.text(0, -1.62, r"$E_8/\Lambda_{16}$: $+0.93$ to $+1.38$ dB above Shannon",
        ha="center", fontsize=7.3, color="#B91C1C")

# (b) Standard TCQ: Cartesian product of 1D levels inside desired ball.
ax = axes[1]
ax.set_title("(b) Standard TCQ", fontweight="bold", fontsize=10, pad=2)
ball = Circle((0, 0), 1, fill=False, edgecolor="#B91C1C", lw=1.7)
ax.add_patch(ball)
levels = [-0.85, -0.5, -0.18, 0.18, 0.5, 0.85]
for lv in levels:
    ln, = ax.plot([lv, lv], [-1, 1], color="#F3C98B", lw=0.8, zorder=1)
    ln.set_clip_path(ball)
    ln, = ax.plot([-1, 1], [lv, lv], color="#F3C98B", lw=0.8, zorder=1)
    ln.set_clip_path(ball)
grid = np.array([(x, y) for x in levels for y in levels
                 if x * x + y * y <= 1.0], dtype=float)
ax.scatter(grid[:, 0], grid[:, 1], s=11, color="#D97706", zorder=3)
ax.text(0, -1.34, "product of 1D marginals", ha="center", fontsize=7.5)
ax.text(0, -1.62, r"shaping $\rightarrow +2.81$ dB at high rate",
        ha="center", fontsize=7.3, color="#B45309")

# (c) SS-TCQ: points on spherical shells in exact ball + trellis path.
ax = axes[2]
ax.set_title("(c) SS-TCQ (ours)", fontweight="bold", fontsize=10, pad=2)
ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#059669", lw=1.8))
for r in (0.3, 0.55, 0.8):
    ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="#A7D7C5", lw=0.8))
shell_pts = []
for r, n in ((0.3, 7), (0.55, 11), (0.8, 15), (1.0, 19)):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 0.3)
    shell_pts.append(np.column_stack([r * np.cos(th), r * np.sin(th)]))
shell_pts = np.vstack(shell_pts)
path = np.array([[-0.88, 0.12], [-0.42, 0.52], [0.12, 0.32], [0.52, 0.78],
                 [0.84, 0.28], [0.34, -0.62], [-0.52, -0.44], [-0.9, -0.2]])
ax.plot(path[:, 0], path[:, 1], "-", color="#7C3AED", lw=1.4, zorder=2)
ax.scatter(path[:, 0], path[:, 1], s=16, facecolor="white",
           edgecolor="#7C3AED", lw=1.2, zorder=4)
ax.scatter(shell_pts[:, 0], shell_pts[:, 1], s=8, color="#1D4ED8", zorder=3)
ax.text(0, -1.34, r"exact ball: $\sum \mathrm{tri}(m_t) \leq K_{\max}(D,R)$",
        ha="center", fontsize=7.5)
ax.text(0, -1.62, r"SS-TCQ: $+0.21$ dB at $D=128$",
        ha="center", fontsize=7.3, color="#059669", fontweight="bold")

fig.tight_layout(w_pad=1.2)
fig.savefig(OUT, bbox_inches="tight")
print(f"wrote {OUT}")

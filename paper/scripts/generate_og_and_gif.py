#!/usr/bin/env python3
"""
Generate:
  1. site/assets/og-card.png (1200x630) — OhRats creme OpenGraph / Twitter link preview card
  2. paper/social/05_end_to_end.gif (960x540, 20 fps) — Smooth end-to-end visual morph GIF:
     Rotate -> Closed-Loop Sphere -> Exact Scale -> Fused Attention
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
SITE_ASSETS = ROOT / "site" / "assets"
SOCIAL_OUT = ROOT / "paper" / "social"
SITE_ASSETS.mkdir(parents=True, exist_ok=True)
SOCIAL_OUT.mkdir(parents=True, exist_ok=True)

BG = "#efede5"
CARD_BG = "#f8f6f0"
INK = "#1a1a1b"
MUTED = "#5c544b"
ESPRESSO = "#634936"
GRID = "#dcd7ca"
TERRACOTTA = "#c95b2b"
GREEN = "#2f9e62"
CRIMSON = "#c23b3b"
GRAY = "#8a847b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
})


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def make_og_card() -> None:
    """1200x630 OpenGraph / Twitter summary_large_image card for stcquant.ohrats.party."""
    fig, ax = plt.subplots(figsize=(12.0, 6.3), dpi=100)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 63)
    ax.set_aspect("equal")
    ax.axis("off")

    # Subtle outer hairline frame
    frame = patches.FancyBboxPatch(
        (2.2, 2.2), 115.6, 58.6, boxstyle="round,pad=0.0,rounding_size=2.0",
        facecolor=CARD_BG, edgecolor=ESPRESSO, linewidth=1.2, zorder=1,
    )
    ax.add_patch(frame)

    # Left typography block
    bar = patches.Rectangle((8.5, 44.5), 5.5, 1.1, facecolor=TERRACOTTA, edgecolor="none", zorder=3)
    ax.add_patch(bar)
    ax.text(8.5, 36.0, "STCQuant", fontsize=46, fontweight="bold", color=INK, ha="left", va="center", zorder=4)
    ax.text(8.5, 26.8, "A sphere built from integers.", fontsize=19.5, fontweight="bold", color=TERRACOTTA, ha="left", va="center", zorder=4)
    ax.text(
        8.5, 18.0,
        "Exact spherical trellis quantization\nfor LLM KV caches and vector search.",
        fontsize=15.0, color=MUTED, ha="left", va="center", linespacing=1.45, zorder=4,
    )
    ax.text(8.5, 8.2, "stcquant.ohrats.party", fontsize=13.5, color=ESPRESSO, family="DejaVu Sans Mono", ha="left", va="center", zorder=4)

    # Right visual motif: Closed-loop ring trellis -> 1:1 -> 3D-cued High-D Sphere
    cx_r, cy_r = 73.5, 31.5
    n_steps = 16
    radii = [7.0, 9.1, 11.2]
    angles = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi, n_steps, endpoint=False)
    for r in radii:
        ax.add_patch(patches.Circle((cx_r, cy_r), r, facecolor="none", edgecolor=GRID, lw=0.8, zorder=2))
    loop_s = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]
    for k in range(n_steps):
        a0, a1 = angles[k], angles[(k + 1) % n_steps]
        for s0_i, r0 in enumerate(radii):
            for s1_i in (s0_i, (s0_i + 1) % 3):
                r1 = radii[s1_i]
                ax.plot([cx_r + r0 * math.cos(a0), cx_r + r1 * math.cos(a1)],
                        [cy_r + r0 * math.sin(a0), cy_r + r1 * math.sin(a1)],
                        color=GRID, lw=0.8, alpha=0.7, zorder=2)
    for k in range(n_steps):
        a0, a1 = angles[k], angles[(k + 1) % n_steps]
        r0, r1 = radii[loop_s[k]], radii[loop_s[(k + 1) % n_steps]]
        ax.plot([cx_r + r0 * math.cos(a0), cx_r + r1 * math.cos(a1)],
                [cy_r + r0 * math.sin(a0), cy_r + r1 * math.sin(a1)],
                color=TERRACOTTA, lw=2.8, zorder=4)
    for k in range(n_steps):
        a = angles[k]
        r = radii[loop_s[k]]
        col = GREEN if k == 0 else TERRACOTTA
        sz = 95 if k == 0 else 42
        ax.scatter([cx_r + r * math.cos(a)], [cy_r + r * math.sin(a)], s=sz, color=col, edgecolor=CARD_BG, lw=0.8, zorder=5)

    # Arrow
    ax.annotate(
        "", xy=(92.4, 31.5), xytext=(86.2, 31.5),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=2.8, mutation_scale=20),
        zorder=6,
    )
    ax.text(89.3, 34.0, "1:1", fontsize=12.5, fontweight="bold", color=TERRACOTTA, ha="center", va="bottom", zorder=7)

    # 3D-cued Sphere
    cx_s, cy_s, rad_s = 104.2, 31.5, 10.6
    ax.add_patch(patches.Circle((cx_s, cy_s), rad_s, facecolor="#f4e6dc", edgecolor=TERRACOTTA, lw=2.5, zorder=2))
    ax.add_patch(patches.Ellipse((cx_s, cy_s), 2 * rad_s, 0.56 * rad_s, facecolor="none", edgecolor=TERRACOTTA, lw=1.2, ls="--", alpha=0.5, zorder=3))
    ax.add_patch(patches.Ellipse((cx_s, cy_s), 0.62 * rad_s, 2 * rad_s, facecolor="none", edgecolor=TERRACOTTA, lw=1.0, ls="--", alpha=0.38, zorder=3))
    pts_x, pts_y = [], []
    step = 3.5
    for ri in range(-4, 5):
        yy = cy_s + ri * step * 0.866
        sh = (step * 0.5) if (ri % 2 != 0) else 0.0
        for ci in range(-4, 5):
            xx = cx_s + ci * step + sh
            if math.hypot(xx - cx_s, yy - cy_s) <= rad_s - 1.1:
                pts_x.append(xx)
                pts_y.append(yy)
    ax.scatter(pts_x, pts_y, s=44, color=TERRACOTTA, edgecolor=BG, lw=0.6, zorder=5)

    out_path = SITE_ASSETS / "og-card.png"
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"Saved {out_path} (1200x630)")


def make_end_to_end_gif() -> None:
    """960x540 smooth 20 fps looping GIF morphing Rotate -> Closed-Loop Sphere -> Exact Scale -> Fused Attention."""
    stages = ["1. Rotate", "2. Sphere Loop", "3. Exact Scale", "4. Fused Attention"]
    frames_per_stage = 32  # 1.6s per stage -> 6.4s seamless loop at 20 fps (128 frames)
    total_frames = frames_per_stage * 4

    # Deterministic spiky input vector -> balanced rotated vector (16 dims for clean visual)
    raw_v = np.array([0.15, 0.20, 0.96, 0.12, -0.18, 0.14, -0.88, 0.16, 0.10, -0.22, 0.82, 0.15, -0.14, 0.18, -0.12, 0.24])
    rot_v = np.array([0.42, -0.36, 0.39, -0.45, 0.33, 0.41, -0.38, 0.44, -0.35, 0.40, -0.42, 0.37, 0.46, -0.34, 0.38, -0.40])
    loop_s = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]

    pil_frames: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=100)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.94, bottom=0.06)

    for fi in range(total_frames):
        st_idx = fi // frames_per_stage
        local_t = (fi % frames_per_stage) / (frames_per_stage - 1)
        u = ease(min(1.0, local_t / 0.72))  # smooth morph in first 72%, brief hold for readability

        ax.clear()
        ax.set_facecolor(BG)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 56)
        ax.axis("off")

        # Top stage indicator bar
        xs_pill = [13.5, 37.5, 62.5, 86.5]
        for idx, (xp, lab) in enumerate(zip(xs_pill, stages)):
            active = (idx == st_idx)
            done = (idx < st_idx)
            bg_c = TERRACOTTA if active else ("#e3f2ea" if done else CARD_BG)
            bd_c = TERRACOTTA if active else (GREEN if done else GRID)
            tx_c = "#ffffff" if active else (GREEN if done else MUTED)
            pill = patches.FancyBboxPatch(
                (xp - 10.8, 48.2), 21.6, 5.2, boxstyle="round,pad=0.2,rounding_size=1.4",
                facecolor=bg_c, edgecolor=bd_c, linewidth=1.4, zorder=3,
            )
            ax.add_patch(pill)
            ax.text(xp, 50.8, lab, fontsize=11.5, fontweight="bold" if active else "normal", color=tx_c, ha="center", va="center", zorder=4)

        # Main visual card
        main_card = patches.FancyBboxPatch(
            (3.0, 3.0), 94.0, 42.0, boxstyle="round,pad=0.3,rounding_size=2.0",
            facecolor=CARD_BG, edgecolor=ESPRESSO, linewidth=1.1, zorder=1,
        )
        ax.add_patch(main_card)

        if st_idx == 0:
            # Stage 1: Rotate spiky outlier bars -> smooth even bars
            vals = (1.0 - u) * raw_v + u * rot_v
            bx = np.linspace(12.0, 88.0, 16)
            ax.plot([9.0, 91.0], [24.0, 24.0], color=GRID, lw=1.2, zorder=2)
            for x0, v in zip(bx, vals):
                is_spike = abs(v) > 0.65
                col = CRIMSON if is_spike else TERRACOTTA
                h = v * 15.5
                y0 = 24.0 if h >= 0 else 24.0 + h
                ax.add_patch(patches.Rectangle((x0 - 1.6, y0), 3.2, abs(h), facecolor=col, edgecolor="none", alpha=0.92, zorder=3))
            lbl = "Raw KV Vector (outliers)" if u < 0.35 else ("Rotating..." if u < 0.75 else "Balanced Coordinates")
            ax.text(50.0, 7.2, lbl, fontsize=16, fontweight="bold", color=INK if u < 0.75 else TERRACOTTA, ha="center", va="center", zorder=5)

        elif st_idx == 1:
            # Stage 2: 16 nodes curl into a closed-loop ring trellis -> morph onto 3D-cued Sphere
            # Left half: ring trellis assembling; Right half: sphere lighting up
            cx_r, cy_r = 31.0, 24.8
            radii = [7.8, 10.2, 12.6]
            angles = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi, 16, endpoint=False)
            for r in radii:
                ax.add_patch(patches.Circle((cx_r, cy_r), r, facecolor="none", edgecolor=GRID, lw=0.8, zorder=2))
            n_lit = max(1, int(round(u * 16)))
            for k in range(16):
                a0, a1 = angles[k], angles[(k + 1) % 16]
                r0, r1 = radii[loop_s[k]], radii[loop_s[(k + 1) % 16]]
                if k < n_lit:
                    ax.plot([cx_r + r0 * math.cos(a0), cx_r + r1 * math.cos(a1)],
                            [cy_r + r0 * math.sin(a0), cy_r + r1 * math.sin(a1)],
                            color=TERRACOTTA, lw=3.0, zorder=4)
                else:
                    ax.plot([cx_r + r0 * math.cos(a0), cx_r + r1 * math.cos(a1)],
                            [cy_r + r0 * math.sin(a0), cy_r + r1 * math.sin(a1)],
                            color=GRID, lw=1.2, zorder=2)
                col = GREEN if k == 0 else (TERRACOTTA if k <= n_lit else GRAY)
                sz = 95 if k == 0 else (50 if k <= n_lit else 22)
                ax.scatter([cx_r + r0 * math.cos(a0)], [cy_r + r0 * math.sin(a0)], s=sz, color=col, edgecolor=CARD_BG, lw=0.8, zorder=5)

            # Arrow
            ax.annotate("", xy=(56.5, 24.8), xytext=(46.5, 24.8),
                        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=2.8, mutation_scale=20), zorder=6)
            ax.text(51.5, 27.6, "1:1", fontsize=13.5, fontweight="bold", color=TERRACOTTA, ha="center", va="bottom")

            # Right half: High-D Sphere
            cx_s, cy_s, rad_s = 72.5, 24.8, 12.2
            ax.add_patch(patches.Circle((cx_s, cy_s), rad_s, facecolor="#f4e6dc", edgecolor=TERRACOTTA, lw=2.6, alpha=0.35 + 0.65 * u, zorder=2))
            ax.add_patch(patches.Ellipse((cx_s, cy_s), 2 * rad_s, 0.56 * rad_s, facecolor="none", edgecolor=TERRACOTTA, lw=1.2, ls="--", alpha=0.45 * u, zorder=3))
            ax.add_patch(patches.Ellipse((cx_s, cy_s), 0.62 * rad_s, 2 * rad_s, facecolor="none", edgecolor=TERRACOTTA, lw=1.0, ls="--", alpha=0.35 * u, zorder=3))
            # Glowing mapped point on sphere
            px, py = cx_s + 5.2, cy_s + 4.4
            ax.scatter([px], [py], s=140 * (0.5 + 0.5 * u), color=TERRACOTTA, edgecolor="#ffffff", lw=1.5, zorder=6)
            ax.text(50.0, 6.8, "Closed Loop → High-D Sphere", fontsize=16, fontweight="bold", color=TERRACOTTA, ha="center", va="center", zorder=5)

        elif st_idx == 2:
            # Stage 3: Exact Closed-Form Scale snaps quantized vector length to exact target circle
            cx, cy = 50.0, 25.0
            r_target = 13.5
            r_init = 9.2
            r_cur = r_init + u * (r_target - r_init)
            ang = 0.52

            # Target exact norm circle
            ax.add_patch(patches.Circle((cx, cy), r_target, facecolor="none", edgecolor=GREEN if u > 0.92 else MUTED, lw=2.2 if u > 0.92 else 1.5, ls="--", zorder=2))
            # Origin
            ax.scatter([cx], [cy], s=55, color=INK, zorder=5)
            # Vector arrow snapping to exact norm
            vx, vy = cx + r_cur * math.cos(ang), cy + r_cur * math.sin(ang)
            v_col = GREEN if u > 0.92 else TERRACOTTA
            ax.annotate("", xy=(vx, vy), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=v_col, lw=4.0, mutation_scale=22), zorder=6)
            ax.scatter([vx], [vy], s=110, color=v_col, edgecolor="#ffffff", lw=1.4, zorder=7)

            # Target dot on circumference
            tx, ty = cx + r_target * math.cos(ang), cy + r_target * math.sin(ang)
            ax.scatter([tx], [ty], s=90, facecolors="none", edgecolors=GREEN, lw=2.0, zorder=5)

            lbl = "Rescaling key length..." if u < 0.92 else "Exact Key Length Preserved (0.000 error)"
            ax.text(50.0, 6.8, lbl, fontsize=16, fontweight="bold", color=GREEN if u > 0.92 else INK, ha="center", va="center", zorder=5)

        else:
            # Stage 4: Compact packet glides cleanly under fused Unpack + Attention -> Output Ready
            y_box = 20.5
            # Left box: Packed KV
            ax.add_patch(patches.FancyBboxPatch((8, y_box), 21, 13, boxstyle="round,pad=0.3,rounding_size=1.5",
                                                facecolor=BG, edgecolor=TERRACOTTA, lw=2.0, zorder=2))
            ax.text(18.5, y_box + 6.5, "Packed KV", fontsize=15, fontweight="bold", color=TERRACOTTA, ha="center", va="center", zorder=4)

            # Center box: Fused Unpack + Attention
            glow = "#e3f2ea" if u > 0.65 else "#f4e6dc"
            ax.add_patch(patches.FancyBboxPatch((37, y_box), 27, 13, boxstyle="round,pad=0.3,rounding_size=1.5",
                                                facecolor=glow, edgecolor=TERRACOTTA, lw=2.4, zorder=2))
            ax.text(50.5, y_box + 8.0, "Unpack + Attention", fontsize=14.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
            ax.text(50.5, y_box + 3.8, "Fused on the fly", fontsize=11.5, color=MUTED, ha="center", va="center", zorder=4)

            # Right box: Output
            out_bg = "#e3f2ea" if u > 0.85 else BG
            ax.add_patch(patches.FancyBboxPatch((72, y_box), 20, 13, boxstyle="round,pad=0.3,rounding_size=1.5",
                                                facecolor=out_bg, edgecolor=GREEN, lw=2.2, zorder=2))
            ax.text(82.0, y_box + 6.5, "Done", fontsize=15.5, fontweight="bold", color=GREEN, ha="center", va="center", zorder=4)

            # Arrows
            ax.annotate("", xy=(36.2, y_box + 6.5), xytext=(29.8, y_box + 6.5),
                        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=2.6, mutation_scale=18), zorder=3)
            ax.annotate("", xy=(71.2, y_box + 6.5), xytext=(64.8, y_box + 6.5),
                        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.6, mutation_scale=18), zorder=3)

            # Clean progress rail below the boxes (zero overlap with text)
            y_rail = y_box - 4.8
            ax.plot([18.5, 82.0], [y_rail, y_rail], color=GRID, lw=2.2, zorder=2)
            pkt_x = 18.5 + u * (82.0 - 18.5)
            pkt_col = GREEN if u > 0.72 else TERRACOTTA
            ax.plot([18.5, pkt_x], [y_rail, y_rail], color=pkt_col, lw=3.0, zorder=3)
            ax.scatter([pkt_x], [y_rail], s=190, color=pkt_col, edgecolor="#ffffff", lw=2.0, zorder=8)

            ax.text(50.0, 7.0, "Unpacked on the fly, zero extra memory trips", fontsize=15.5, fontweight="bold", color=GREEN, ha="center", va="center", zorder=5)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))

    plt.close(fig)
    gif_path = SOCIAL_OUT / "05_end_to_end.gif"
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=50,  # 20 fps
        loop=0,
        optimize=True,
    )
    print(f"Saved {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB, {len(pil_frames)} frames)")


if __name__ == "__main__":
    make_og_card()
    make_end_to_end_gif()

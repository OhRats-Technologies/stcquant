#!/usr/bin/env python3
"""Render a 60-second 1080p60 OhRats Light-Creme 3b1b-style Socratic video for STCQuant.

Features:
- Real Computer Modern TeX equations (matplotlib mathtext -> cached transparent PNGs)
- Zero Unicode middle dots anywhere
- Zero eyebrows, zero layout shift, large mobile-readable typography
- High-D spiky hypercube paradox with big steady sphere
- True constant-arc-length circular trellis bending (zero bow-tie self-collapse)
- Live integer coordinates + running triangular-energy budget -> 1:1 sphere point
- Hypnotic Option B register unpack: live bitstream -> XOR state -> live q * k_hat dot product
- Sculptural sphere + orbiting closed-loop trellis finale
"""

from __future__ import annotations

import io
import math
import multiprocessing as mp
import subprocess
from pathlib import Path

import cairo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
AUDIO_WAV = Path("/tmp/stcquant_song_60s.wav")
TEX_DIR = Path("/tmp/stcquant_tex_cache")
OUT_MP4 = ROOT / "paper" / "social" / "05_stcquant_60s.mp4"

W, H = 1920, 1080
FPS = 60
DURATION = 60.0
N_FRAMES = int(DURATION * FPS)  # 3600

# Beat-synced musical phrase boundaries (tight, zero wasted dead-air fades)
T0 = 0.00
T_ROT = 4.80    # Phrase 1 hit: Hadamard matrix sweeps across X -> Y = Hx
T1 = 13.80      # Phrase 2: High-D Spiky Hypercube Paradox (big steady sphere)
T2 = 23.60      # Phrase 3: True-arc trellis loop -> live integers & energy -> 1:1 sphere
T3 = 34.40      # Phrase 4: Socratic closed-form scale derivation + norm lock
T4 = 43.40      # Phrase 5: Option B hypnotic live bitstream -> register unpack -> dot product
T5 = 52.20      # Phrase 6: Sculptural finale

# High-contrast OhRats Light-Creme Editorial Palette (RGB 0..1)
C_BG_EDGE = (0.914, 0.902, 0.867)    # #e9e6dd
C_BG_MID = (0.973, 0.965, 0.941)     # #f8f6f0
C_CARD = (0.988, 0.984, 0.969)       # #fcfbf7
C_GRID = (0.388, 0.286, 0.212)       # #634936
C_INK = (0.090, 0.090, 0.098)        # #171719
C_MUTED = (0.345, 0.302, 0.267)      # #584d44
C_TERRA = (0.776, 0.310, 0.125)      # #c64f20
C_TERRA_HI = (0.859, 0.388, 0.169)   # #db632b
C_CYAN = (0.094, 0.435, 0.565)       # #186f90
C_GREEN = (0.102, 0.506, 0.294)      # #1a814b
C_RED = (0.745, 0.165, 0.176)        # #be2a2d
C_GOLD = (0.647, 0.431, 0.055)       # #a56e0e

HEX_INK = "#171719"
HEX_TERRA = "#c64f20"
HEX_CYAN = "#186f90"
HEX_GREEN = "#1a814b"
HEX_RED = "#be2a2d"
HEX_GOLD = "#a56e0e"

# Shared worker state
ENV_60HZ: np.ndarray = np.zeros(N_FRAMES, dtype=np.float64)
MAT_RAW: np.ndarray = np.zeros((8, 16), dtype=np.float64)
MAT_ROT: np.ndarray = np.zeros((8, 16), dtype=np.float64)
H_MAT: np.ndarray = np.zeros((8, 8), dtype=np.float64)
FIB_SPHERE: np.ndarray = np.zeros((1, 3), dtype=np.float64)
TEX_SURFS: dict[str, cairo.ImageSurface] = {}

# Real integer trellis path (16 steps) with half-integer coordinates and exact triangular energy
LOOP_STATES = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]
LOOP_MAGS = [0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 0, 1, 1, 0, 1, 0]       # m_t in {0, 1, 2}
LOOP_SIGNS = [1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1]
LOOP_COORDS = [s * (m + 0.5) for s, m in zip(LOOP_SIGNS, LOOP_MAGS)]  # signed half-integers
LOOP_TRI = [m * (m + 1) // 2 for m in LOOP_MAGS]                      # tri(m_t) = 0, 1, 3
LOOP_KMAX = 16

# Live Option B unpack vectors (8 real coordinates)
LIVE_BITS = ["10", "11", "01", "00", "10", "11", "01", "10"]
LIVE_Q = [0.72, -1.15, 0.44, 0.88, -0.62, 1.08, -0.35, 0.81]
LIVE_K = [0.5, -1.5, 0.5, 0.5, -0.5, 1.5, -0.5, 0.5]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    t = clamp(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_rgb(c0: tuple[float, float, float], c1: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = clamp(t)
    return (lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t), lerp(c0[2], c1[2], t))


def sylvester_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def render_tex_pngs() -> None:
    """Pre-render every mathematical formula using real Computer Modern TeX into PNGs."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"

    specs: list[tuple[str, str, float, str]] = [
        ("act1_cons", r"$\|H x\|_2 = \|x\|_2 \qquad \langle H q, H k \rangle = \langle q, k \rangle$", 26, HEX_INK),
        ("act1_H", r"$H$", 32, HEX_CYAN),
        ("act1_X", r"$X \;\; \mathrm{(KV\;Cache)}$", 26, HEX_RED),
        ("act1_Y", r"$Y = H X \;\; \mathrm{(Isotropic)}$", 26, HEX_GREEN),
        ("act2_corner_eq", r"$\mathrm{corner} = \sqrt{D}\, r$", 26, HEX_RED),
        ("act2_vol_eq", r"$\frac{\mathrm{Vol}(B_D)}{\mathrm{Vol}([-1,1]^D)}$", 28, HEX_GOLD),
        ("act2_vol_low", r"$\approx 0.79$", 26, HEX_GOLD),
        ("act2_vol_mid", r"$\approx 10^{-18}$", 26, HEX_GOLD),
        ("act2_vol_hi", r"$\approx 10^{-96}$", 26, HEX_GOLD),
        ("act3_bij", r"$\sum_{t=1}^{D} \mathrm{tri}(m_t) \leq K_{\max} \;\Longleftrightarrow\; \|c\|_2^2 \leq R^2$", 26, HEX_INK),
        ("act4_obj", r"$\min_{s}\; \|k - s c\|_2^2 + \mu\left(\|s c\|_2 - \|k\|_2\right)^2$", 24, HEX_INK),
        ("act4_sol", r"$s^*(\mu) = \frac{\langle k, c \rangle + \mu \|k\|_2 \|c\|_2}{(1 + \mu)\|c\|_2^2}$", 28, HEX_TERRA),
        ("act4_lock", r"$\|\hat{k}\|_2 = \|k\|_2$", 32, HEX_GREEN),
        ("act5_dot", r"$\langle q, \hat{k} \rangle = \sum_{t} q_t \hat{k}_t$", 28, HEX_INK),
    ]

    for name, expr, fsize, color in specs:
        fig = plt.figure(figsize=(8.0, 1.6), dpi=220)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, expr, ha="center", va="center", fontsize=fsize, color=color)
        out = TEX_DIR / f"{name}.png"
        fig.savefig(out, format="png", transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


def init_globals() -> None:
    global ENV_60HZ, MAT_RAW, MAT_ROT, H_MAT, FIB_SPHERE, TEX_SURFS

    sr, data = wavfile.read(AUDIO_WAV)
    mono = data.mean(axis=1).astype(np.float64) / 32768.0
    step = sr / FPS
    raw_env = np.zeros(N_FRAMES, dtype=np.float64)
    win = int(sr * 0.06)
    for f in range(N_FRAMES):
        c = int(f * step)
        s0 = max(0, c - win // 2)
        s1 = min(len(mono), c + win // 2)
        if s1 > s0:
            raw_env[f] = math.sqrt(float(np.mean(mono[s0:s1] ** 2)))
    k = np.exp(-0.5 * (np.linspace(-2.5, 2.5, 13)) ** 2)
    k /= k.sum()
    sm = np.convolve(raw_env, k, mode="same")
    ENV_60HZ = np.clip(sm / (np.percentile(sm, 95) + 1e-9), 0.0, 1.35)

    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 0.35, size=(8, 16))
    raw[2, :] += rng.normal(0.0, 0.35, size=16) + 2.35 * np.sign(rng.normal(size=16))
    raw[5, :] += rng.normal(0.0, 0.35, size=16) - 2.15 * np.sign(rng.normal(size=16))
    raw[1, 4] = 2.9
    raw[6, 11] = -2.8
    H_MAT = sylvester_hadamard(8)
    MAT_RAW = raw
    MAT_ROT = H_MAT @ raw

    n_fib = 200
    idx = np.arange(n_fib, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_fib)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    FIB_SPHERE = np.stack([
        np.sin(phi) * np.cos(theta),
        np.cos(phi),
        np.sin(phi) * np.sin(theta),
    ], axis=1)

    TEX_SURFS = {}
    for p in TEX_DIR.glob("*.png"):
        TEX_SURFS[p.stem] = cairo.ImageSurface.create_from_png(str(p))


def draw_tex(ctx: cairo.Context, name: str, cx: float, cy: float, scale: float = 0.62, alpha: float = 1.0, align: str = "center") -> None:
    if alpha <= 0.005:
        return
    surf = TEX_SURFS[name]
    sw = surf.get_width() * scale
    sh = surf.get_height() * scale
    if align == "center":
        ox = cx - sw / 2.0
    elif align == "left":
        ox = cx
    else:
        ox = cx - sw
    oy = cy - sh / 2.0
    ctx.save()
    ctx.translate(ox, oy)
    ctx.scale(scale, scale)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(clamp(alpha))
    ctx.restore()


def rot_3d(pts: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = pts[..., 0] * cy + pts[..., 2] * sy
    z = -pts[..., 0] * sy + pts[..., 2] * cy
    y = pts[..., 1] * cp - z * sp
    z2 = pts[..., 1] * sp + z * cp
    return np.stack([x, y, z2], axis=-1)


def project_3d(pts: np.ndarray, cx: float, cy: float, scale: float, cam_dist: float = 4.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = pts[..., 2]
    persp = cam_dist / (cam_dist - z)
    sx = cx + pts[..., 0] * scale * persp
    sy = cy - pts[..., 1] * scale * persp
    return sx, sy, persp


def draw_bg(ctx: cairo.Context, pulse: float) -> None:
    pat = cairo.RadialGradient(W * 0.5, H * 0.45, 80, W * 0.5, H * 0.5, W * 0.72)
    pat.add_color_stop_rgb(0.0, C_BG_MID[0], C_BG_MID[1], C_BG_MID[2])
    pat.add_color_stop_rgb(1.0, C_BG_EDGE[0], C_BG_EDGE[1], C_BG_EDGE[2])
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()

    ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], 0.052 + 0.012 * pulse)
    ctx.set_line_width(1.0)
    for x in range(0, W + 1, 60):
        ctx.move_to(x, 0)
        ctx.line_to(x, H)
    for y in range(0, H + 1, 60):
        ctx.move_to(0, y)
        ctx.line_to(W, y)
    ctx.stroke()


def draw_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    size: float,
    color: tuple[float, float, float],
    alpha: float = 1.0,
    align: str = "center",
    family: str = "Fira Sans",
    weight: cairo.FontWeight = cairo.FONT_WEIGHT_NORMAL,
    slant: cairo.FontSlant = cairo.FONT_SLANT_NORMAL,
) -> None:
    if alpha <= 0.005:
        return
    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    if align == "center":
        tx = x - (ext.width / 2.0 + ext.x_bearing)
    elif align == "right":
        tx = x - (ext.width + ext.x_bearing)
    else:
        tx = x - ext.x_bearing
    ty = y - (ext.height / 2.0 + ext.y_bearing)
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.move_to(tx, ty)
    ctx.show_text(text)


def draw_round_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_crisp_line(
    ctx: cairo.Context,
    x0: float, y0: float, x1: float, y1: float,
    color: tuple[float, float, float],
    width: float,
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.005:
        return
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha * 0.16))
    ctx.set_line_width(width * 2.4)
    ctx.move_to(x0, y0)
    ctx.line_to(x1, y1)
    ctx.stroke()

    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.set_line_width(width)
    ctx.move_to(x0, y0)
    ctx.line_to(x1, y1)
    ctx.stroke()


def draw_crisp_dot(
    ctx: cairo.Context,
    x: float, y: float, r: float,
    color: tuple[float, float, float],
    alpha: float = 1.0,
    ring: bool = True,
) -> None:
    if alpha <= 0.005 or r <= 0.2:
        return
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha * 0.18))
    ctx.arc(x, y, r * 1.85, 0, 2 * math.pi)
    ctx.fill()
    if ring:
        ctx.set_source_rgba(C_CARD[0], C_CARD[1], C_CARD[2], clamp(alpha))
        ctx.arc(x, y, r + 2.0, 0, 2 * math.pi)
        ctx.fill()
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.fill()


def draw_arrow(
    ctx: cairo.Context,
    x0: float, y0: float, x1: float, y1: float,
    color: tuple[float, float, float],
    width: float = 5.0,
    head: float = 20.0,
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.005:
        return
    ang = math.atan2(y1 - y0, x1 - x0)
    bx = x1 - head * 0.85 * math.cos(ang)
    by = y1 - head * 0.85 * math.sin(ang)
    draw_crisp_line(ctx, x0, y0, bx, by, color, width, alpha)
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.move_to(x1, y1)
    ctx.line_to(x1 - head * math.cos(ang - 0.42), y1 - head * math.sin(ang - 0.42))
    ctx.line_to(x1 - head * math.cos(ang + 0.42), y1 - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


def draw_caption(ctx: cairo.Context, subtitle: str, alpha: float) -> None:
    if alpha <= 0.005 or not subtitle:
        return
    draw_text(ctx, subtitle, W * 0.5, H - 68, 44, C_INK, alpha * 0.96, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)


def draw_wireframe_sphere(
    ctx: cairo.Context,
    cx: float, cy: float, scale: float,
    yaw: float, pitch: float,
    color: tuple[float, float, float],
    alpha: float,
    pulse: float = 0.0,
    draw_points: bool = True,
    n_lat: int = 5,
    n_lon: int = 8,
) -> None:
    if alpha <= 0.005:
        return
    pat = cairo.RadialGradient(cx - scale * 0.30, cy - scale * 0.30, scale * 0.08, cx, cy, scale * 1.05)
    pat.add_color_stop_rgba(0.0, 1.0, 0.99, 0.97, alpha * 0.55)
    pat.add_color_stop_rgba(0.65, color[0], color[1], color[2], alpha * (0.10 + 0.03 * pulse))
    pat.add_color_stop_rgba(1.0, color[0], color[1], color[2], alpha * 0.22)
    ctx.set_source(pat)
    ctx.arc(cx, cy, scale * 1.02, 0, 2 * math.pi)
    ctx.fill()

    n_seg = 64
    th = np.linspace(0, 2 * math.pi, n_seg + 1)
    for lat_deg in np.linspace(-60, 60, n_lat):
        lat = math.radians(lat_deg)
        r = math.cos(lat)
        y = math.sin(lat)
        ring = np.stack([r * np.cos(th), np.full_like(th, y), r * np.sin(th)], axis=1)
        rr = rot_3d(ring, yaw, pitch)
        sx, sy, _ = project_3d(rr, cx, cy, scale)
        for i in range(n_seg):
            zm = 0.5 * (rr[i, 2] + rr[i + 1, 2])
            depth = clamp((zm + 1.0) * 0.5)
            ctx.set_source_rgba(color[0], color[1], color[2], alpha * (0.14 + 0.42 * depth))
            ctx.set_line_width(1.2 + 1.4 * depth)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()

    ph = np.linspace(-math.pi / 2, math.pi / 2, n_seg + 1)
    for lon_i in range(n_lon):
        lon = lon_i * math.pi / n_lon
        mer = np.stack([
            np.cos(ph) * math.cos(lon),
            np.sin(ph),
            np.cos(ph) * math.sin(lon),
        ], axis=1)
        mer2 = np.concatenate([mer, np.stack([
            -np.cos(ph[::-1]) * math.cos(lon),
            np.sin(ph[::-1]),
            -np.cos(ph[::-1]) * math.sin(lon),
        ], axis=1)], axis=0)
        rr = rot_3d(mer2, yaw, pitch)
        sx, sy, _ = project_3d(rr, cx, cy, scale)
        for i in range(len(rr) - 1):
            zm = 0.5 * (rr[i, 2] + rr[i + 1, 2])
            depth = clamp((zm + 1.0) * 0.5)
            ctx.set_source_rgba(color[0], color[1], color[2], alpha * (0.12 + 0.36 * depth))
            ctx.set_line_width(1.1 + 1.3 * depth)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()

    ctx.set_source_rgba(color[0], color[1], color[2], alpha * 0.90)
    ctx.set_line_width(3.2)
    ctx.arc(cx, cy, scale * 1.022, 0, 2 * math.pi)
    ctx.stroke()

    if draw_points:
        rr = rot_3d(FIB_SPHERE, yaw, pitch)
        order = np.argsort(rr[:, 2])
        sx, sy, persp = project_3d(rr, cx, cy, scale)
        for idx in order:
            z = rr[idx, 2]
            depth = clamp((z + 1.0) * 0.5)
            rad = (2.6 + 3.6 * depth) * persp[idx]
            col = lerp_rgb(C_MUTED, color, 0.35 + 0.65 * depth)
            ctx.set_source_rgba(col[0], col[1], col[2], alpha * (0.20 + 0.80 * depth))
            ctx.arc(sx[idx], sy[idx], rad, 0, 2 * math.pi)
            ctx.fill()


def render_act1_matrix(ctx: cairo.Context, t: float, pulse: float) -> None:
    """0.0s -> 13.8s: Socratic outlier problem -> Hadamard transform H X (real TeX, zero layout shift)."""
    fade_in = smoothstep((t - T0) / 0.55)
    fade_out = 1.0 - smoothstep((t - (T1 - 0.45)) / 0.45)
    alpha = fade_in * fade_out

    p_h_in = smootherstep((t - (T_ROT - 1.1)) / 1.0)
    p_rot = smootherstep((t - T_ROT) / 3.5)
    p_eq = smootherstep((t - (T_ROT + 1.8)) / 1.0)

    if t < T_ROT + 0.8:
        sub = "How do you tame huge outliers without losing any dot product?"
    else:
        sub = "A fast Hadamard rotation spreads energy evenly across every coordinate"
    draw_caption(ctx, sub, alpha)

    if p_eq > 0.01:
        draw_tex(ctx, "act1_cons", W * 0.50, 108, scale=0.68, alpha=alpha * p_eq)

    # Fixed anchors (zero layout shift!)
    cell = 52.0
    gap = 6.0
    step = cell + gap
    mat_w = 16 * step - gap
    mat_h = 8 * step - gap
    cx_main = W * 0.635
    cy_main = H * 0.53
    x0_m = cx_main - mat_w / 2.0
    y0_m = cy_main - mat_h / 2.0

    # Fixed left slot for Hadamard matrix H
    h_cell = 36.0
    h_gap = 4.0
    h_step = h_cell + h_gap
    hw = 8 * h_step - h_gap
    hh = 8 * h_step - h_gap
    hx0 = 155.0
    hy0 = cy_main - hh / 2.0

    if p_h_in > 0.01:
        ha = alpha * p_h_in
        draw_tex(ctx, "act1_H", hx0 + hw / 2.0, hy0 - 46, scale=0.68, alpha=ha)
        ctx.set_source_rgba(C_CYAN[0], C_CYAN[1], C_CYAN[2], ha * 0.85)
        ctx.set_line_width(3.8)
        for bx, sgn in ((hx0 - 16, 1), (hx0 + hw + 16, -1)):
            ctx.move_to(bx + sgn * 14, hy0 - 10)
            ctx.line_to(bx, hy0 - 10)
            ctx.line_to(bx, hy0 + hh + 10)
            ctx.line_to(bx + sgn * 14, hy0 + hh + 10)
            ctx.stroke()

        for r in range(8):
            for c in range(8):
                val = H_MAT[r, c]
                col = C_CYAN if val > 0 else C_TERRA
                wave = math.sin((t - T_ROT) * 6.0 - (r + c) * 0.45) * 0.5 + 0.5 if t > T_ROT else 0.0
                draw_round_rect(ctx, hx0 + c * h_step, hy0 + r * h_step, h_cell, h_cell, 5.0)
                ctx.set_source_rgba(col[0], col[1], col[2], ha * (0.20 + 0.25 * wave * (1.0 - p_rot * 0.6)))
                ctx.fill()
                draw_text(ctx, "+" if val > 0 else "-", hx0 + c * h_step + h_cell / 2, hy0 + r * h_step + h_cell / 2, 22, C_INK, ha * 0.90, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

        # Clean multiplication cross (no unicode middot!)
        draw_text(ctx, "×", (hx0 + hw + x0_m) * 0.5, cy_main, 44, C_INK, ha * 0.85, family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)

    if p_rot < 0.5:
        draw_tex(ctx, "act1_X", cx_main, y0_m - 46, scale=0.68, alpha=alpha)
    else:
        draw_tex(ctx, "act1_Y", cx_main, y0_m - 46, scale=0.68, alpha=alpha)

    ctx.set_source_rgba(C_INK[0], C_INK[1], C_INK[2], alpha * 0.80)
    ctx.set_line_width(4.0)
    for bx, sgn in ((x0_m - 20, 1), (x0_m + mat_w + 20, -1)):
        ctx.move_to(bx + sgn * 16, y0_m - 12)
        ctx.line_to(bx, y0_m - 12)
        ctx.line_to(bx, y0_m + mat_h + 12)
        ctx.line_to(bx + sgn * 16, y0_m + mat_h + 12)
        ctx.stroke()

    for r in range(8):
        for c in range(16):
            col_delay = c * 0.045 + r * 0.015
            u_cell = smootherstep((p_rot * 1.45 - col_delay) / 0.55)
            val = lerp(MAT_RAW[r, c], MAT_ROT[r, c], u_cell)
            mag = abs(val)

            is_outlier = mag > 1.35
            cx_c = x0_m + c * step
            cy_c = y0_m + r * step
            wave_front = math.exp(-((p_rot * 1.45 - col_delay - 0.25) ** 2) / 0.015) * (1.0 if 0.02 < p_rot < 0.98 else 0.0)

            if is_outlier:
                col = lerp_rgb(C_TERRA_HI, C_RED, clamp((mag - 1.35) / 1.4))
                fill_a = alpha * clamp(0.75 + 0.25 * (mag / 2.8))
                txt_col = (1.0, 0.99, 0.97)
            else:
                col = C_TERRA if val >= 0 else C_CYAN
                fill_a = alpha * clamp(0.10 + 0.30 * (mag / 1.35))
                txt_col = C_INK

            draw_round_rect(ctx, cx_c, cy_c, cell, cell, 7.0)
            ctx.set_source_rgba(col[0], col[1], col[2], clamp(fill_a + 0.25 * wave_front))
            ctx.fill()

            ctx.set_source_rgba(col[0], col[1], col[2], alpha * (0.70 if is_outlier else (0.28 + 0.50 * wave_front)))
            ctx.set_line_width(2.0 if (is_outlier or wave_front > 0.25) else 1.1)
            draw_round_rect(ctx, cx_c, cy_c, cell, cell, 7.0)
            ctx.stroke()

            draw_text(ctx, f"{val:+.1f}", cx_c + cell / 2, cy_c + cell / 2, 16.5, txt_col, alpha * 0.95, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD if is_outlier else cairo.FONT_WEIGHT_NORMAL)


def render_act2_spiky_hypercube(ctx: cairo.Context, t: float, pulse: float) -> None:
    """13.8s -> 23.6s: Big steady sphere + exploding spiky hypercube -> Socratic question (tight pace)."""
    fade_in = smoothstep((t - T1) / 0.45)
    fade_out = 1.0 - smoothstep((t - (T2 - 0.45)) / 0.45)
    alpha = fade_in * fade_out
    u = (t - T1) / (T2 - T1)

    # Tighter pacing: spikes grow smoothly u=0.05..0.60, evaporate u=0.64..0.82, crisp hook at end
    p_spike = smootherstep((u - 0.05) / 0.52)
    p_evap = smootherstep((u - 0.64) / 0.18)
    p_hook = smootherstep((u - 0.72) / 0.16)

    if u < 0.66:
        sub = "What happens to a square grid in 128 dimensions?"
    else:
        sub = "A sphere is optimal. How do we build one from integers?"
    draw_caption(ctx, sub, alpha)

    # BIG, ROCK-STEADY sphere from frame 1 (r = 192px, zero growing/shrinking!)
    cx, cy = W * 0.34, H * 0.47
    r_sphere = 192.0

    d_val = 2.0 * (64.0 ** p_spike)
    d_int = int(round(d_val))
    corner_ratio = math.sqrt(d_val)

    # Exploding Spiky Hypercube around the big steady sphere
    spike_alpha = alpha * (1.0 - p_evap)
    if spike_alpha > 0.01:
        n_pts = 320
        th = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
        r_sq = r_sphere / np.maximum(np.abs(np.cos(th)), np.abs(np.sin(th)))
        c4 = np.maximum(0.0, -np.cos(4.0 * th))
        sharpness = lerp(1.0, 5.8, p_spike)
        spike_reach = r_sphere * lerp(0.0, 1.15, p_spike) * (c4 ** sharpness)
        pinch = r_sphere * lerp(0.0, 0.22, p_spike) * ((1.0 - c4) ** 1.4)
        r_curve = (r_sq + spike_reach - pinch) * (1.0 + 0.12 * p_evap)

        rot_ang = 0.06 * math.sin((t - T1) * 0.7)
        xs = cx + r_curve * np.cos(th + rot_ang)
        ys = cy + r_curve * np.sin(th + rot_ang)

        col_cube = lerp_rgb(C_CYAN, C_RED, p_spike)
        ctx.new_path()
        ctx.move_to(xs[0], ys[0])
        for i in range(1, n_pts):
            ctx.line_to(xs[i], ys[i])
        ctx.close_path()
        ctx.set_source_rgba(col_cube[0], col_cube[1], col_cube[2], spike_alpha * (0.10 + 0.10 * p_spike))
        ctx.fill_preserve()

        ctx.set_source_rgba(col_cube[0], col_cube[1], col_cube[2], spike_alpha * 0.95)
        ctx.set_line_width(4.2)
        ctx.stroke()

        for k_tip in range(4):
            ang_t = math.pi / 4.0 + k_tip * math.pi / 2.0 + rot_ang
            r_tip = (r_sphere * math.sqrt(2.0) + r_sphere * lerp(0.0, 1.15, p_spike)) * (1.0 + 0.12 * p_evap)
            draw_crisp_dot(ctx, cx + r_tip * math.cos(ang_t), cy + r_tip * math.sin(ang_t), 7.5 + 2.0 * p_spike, col_cube, spike_alpha)

    yaw = 0.4 + (t - T1) * 0.45
    pitch = 0.25
    draw_wireframe_sphere(
        ctx, cx, cy, r_sphere, yaw, pitch,
        C_TERRA, alpha, pulse=pulse,
        draw_points=(p_evap > 0.1),
        n_lat=5, n_lon=8,
    )

    # Right side: Real Computer Modern TeX readouts (zero fake Unicode!)
    rx = W * 0.725
    draw_text(ctx, f"D = {d_int}", rx, H * 0.25, 58, C_INK, alpha, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    a_metrics = alpha * (1.0 - 0.55 * p_evap)
    draw_tex(ctx, "act2_corner_eq", rx - 105, H * 0.40, scale=0.68, alpha=a_metrics, align="center")
    draw_text(ctx, f"= {corner_ratio:.1f} r", rx + 145, H * 0.40, 40, C_RED, a_metrics, align="left", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    draw_tex(ctx, "act2_vol_eq", rx - 95, H * 0.54, scale=0.68, alpha=a_metrics, align="center")
    vol_key = "act2_vol_low" if d_int < 10 else ("act2_vol_mid" if d_int < 64 else "act2_vol_hi")
    draw_tex(ctx, vol_key, rx + 130, H * 0.54, scale=0.68, alpha=a_metrics, align="center")

    if p_hook > 0.02:
        draw_text(ctx, "Cubes waste 99.999999% in spikes.", rx, H * 0.69, 32, C_MUTED, alpha * p_hook, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "Optimal shape: a sphere.", rx, H * 0.77, 42, C_TERRA, alpha * p_hook, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)


def render_act3_trellis_to_sphere(ctx: cairo.Context, t: float, pulse: float) -> None:
    """23.6s -> 34.4s: Constant-arc-length circular trellis bending + LIVE integer coordinates & energy -> Sphere."""
    fade_in = smoothstep((t - T2) / 0.45)
    fade_out = 1.0 - smoothstep((t - (T3 - 0.45)) / 0.45)
    alpha = fade_in * fade_out
    u = (t - T2) / (T3 - T2)

    p_bend = smootherstep((u - 0.06) / 0.24)      # Smooth physical arc bend (zero bow-tie!)
    p_trace = smootherstep((u - 0.30) / 0.44)     # Step-by-step integer emission + energy sum
    p_map = smootherstep((u - 0.36) / 0.22)       # Sphere + live coordinate landing

    if u < 0.30:
        sub = "Bend a trellis into a closed loop so every path wraps smoothly"
    else:
        sub = "Each step emits an integer; bounded energy lands right on the sphere"
    draw_caption(ctx, sub, alpha)

    # Top real LaTeX bijection formula
    draw_tex(ctx, "act3_bij", W * 0.50, 96, scale=0.66, alpha=alpha * smootherstep((u - 0.18) / 0.18))

    # TRUE CONSTANT-ARC-LENGTH CIRCULAR BENDING (zero self-collapse!)
    cx_t = W * 0.28
    cy_t = H * 0.48
    n_steps = 16
    r_mid = 148.0
    arc_len = 2.0 * math.pi * r_mid  # ~930 px -> curls smoothly into radius 148px!
    kappa = p_bend * (2.0 * math.pi / arc_len)

    def trellis_pos(step_i: int, state_j: int) -> tuple[float, float]:
        # s in [-L/2, +L/2]; ends step_i=0 and step_i=16 kiss smoothly at the bottom!
        s = (step_i / n_steps - 0.5) * arc_len
        v = (state_j - 1) * 34.0
        # Keep centroid visually anchored at (cx_t, cy_t)
        if kappa < 1e-4:
            return cx_t + s * 0.72, cy_t - v
        r_curv = 1.0 / kappa
        theta = s * kappa
        # Center of curvature sits below top anchor; blend top anchor so final circle centers at cy_t
        y_top = cy_t - r_mid * p_bend
        px = cx_t + (r_curv + v) * math.sin(theta)
        py = (y_top + r_curv) - (r_curv + v) * math.cos(theta)
        # Smoothly blend horizontal width from compact straight bar (0.72) to full circle (1.0)
        sx_scale = lerp(0.72, 1.0, smoothstep(p_bend * 1.4))
        return cx_t + (px - cx_t) * sx_scale, py

    # Draw trellis grid edges (steps 0..16; when closed, step 16 coincides with step 0!)
    for k in range(n_steps):
        for s0 in range(3):
            x0, y0 = trellis_pos(k, s0)
            for s1 in (s0, (s0 + 1) % 3):
                x1, y1 = trellis_pos(k + 1, s1)
                ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.24)
                ctx.set_line_width(1.7)
                ctx.move_to(x0, y0)
                ctx.line_to(x1, y1)
                ctx.stroke()

    # Active terracotta path tracing step-by-step around the loop
    active_steps = p_trace * n_steps if p_bend > 0.85 else 0.0
    n_emitted = min(n_steps, int(active_steps))

    for k in range(n_steps):
        x0, y0 = trellis_pos(k, LOOP_STATES[k])
        x1, y1 = trellis_pos(k + 1, LOOP_STATES[(k + 1) % n_steps])
        seg_p = clamp(active_steps - k)
        if seg_p > 0.01:
            draw_crisp_line(ctx, x0, y0, lerp(x0, x1, seg_p), lerp(y0, y1, seg_p), C_TERRA, 5.2, alpha)

    # Nodes + live integer coordinate badges popping right next to active nodes!
    for k in range(n_steps + (0 if p_bend > 0.96 else 1)):
        st_k = LOOP_STATES[k % n_steps]
        x, y = trellis_pos(k, st_k)
        lit = active_steps >= k - 0.05
        if k == 0 or (k == n_steps and p_bend <= 0.96):
            col = C_GREEN if p_bend > 0.92 else C_RED
            draw_crisp_dot(ctx, x, y, 11.0 if p_bend > 0.92 else 8.5, col, alpha)
        elif lit:
            draw_crisp_dot(ctx, x, y, 7.5, C_TERRA, alpha)
            # Show crisp signed half-integer coordinate outside every other lit node
            if k < n_steps and k % 2 == 1:
                dx, dy = x - cx_t, y - cy_t
                dn = math.hypot(dx, dy) + 1e-6
                lx = x + (dx / dn) * 34.0
                ly = y + (dy / dn) * 34.0
                draw_text(ctx, f"{LOOP_COORDS[k]:+.1f}", lx, ly, 18, C_INK, alpha * 0.88, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)
        else:
            ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.55)
            ctx.arc(x, y, 4.5, 0, 2 * math.pi)
            ctx.fill()

    # Live Running Energy Budget Bar directly under the closed loop!
    cum_energy = sum(LOOP_TRI[:n_emitted])
    bar_x, bar_y, bar_w, bar_h = cx_t - 185, cy_t + 250, 370.0, 20.0
    if p_bend > 0.8:
        a_bar = alpha * smoothstep((p_bend - 0.8) / 0.2)
        draw_text(ctx, f"Path Energy:  {cum_energy} / {LOOP_KMAX}", cx_t, bar_y - 24, 26, C_INK, a_bar, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)
        draw_round_rect(ctx, bar_x, bar_y, bar_w, bar_h, 10.0)
        ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], a_bar * 0.16)
        ctx.fill()
        fill_w = bar_w * clamp(cum_energy / LOOP_KMAX)
        if fill_w > 2.0:
            draw_round_rect(ctx, bar_x, bar_y, fill_w, bar_h, 10.0)
            ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], a_bar * 0.90)
            ctx.fill()

    # Right half: Live emitted coordinate vector -> big 3D sphere point!
    if p_map > 0.01:
        draw_arrow(ctx, W * 0.455, cy_t, W * 0.545, cy_t, C_TERRA, width=5.5, head=22.0, alpha=alpha * p_map)
        draw_text(ctx, "1 : 1", W * 0.500, cy_t - 38, 36, C_TERRA, alpha * p_map, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

        cx_s, cy_s, sc_s = W * 0.74, cy_t, 222.0
        yaw = 0.55 + (t - T2) * 0.50
        pitch = 0.26
        draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha * p_map, pulse=pulse, draw_points=True)

        # Glowing mapped codeword point on the sphere
        pt = rot_3d(np.array([[0.60, 0.55, 0.58]]), yaw, pitch)
        px, py, _ = project_3d(pt, cx_s, cy_s, sc_s)
        draw_crisp_dot(ctx, float(px[0]), float(py[0]), 11.5 + 2.5 * pulse, C_GREEN, alpha * p_map)

        # Show the live growing coordinate tuple under the sphere!
        shown = LOOP_COORDS[:min(5, max(1, n_emitted))]
        tup_str = "c = (" + ", ".join(f"{v:+.1f}" for v in shown) + (", ...)" if n_emitted >= 5 else ")")
        draw_text(ctx, tup_str, cx_s, cy_s + 265, 26, C_TERRA, alpha * p_map, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)


def render_act4_exact_scale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """34.4s -> 43.4s: Real Computer Modern LaTeX closed-form scale derivation + live norm lock."""
    fade_in = smoothstep((t - T3) / 0.45)
    fade_out = 1.0 - smoothstep((t - (T4 - 0.45)) / 0.45)
    alpha = fade_in * fade_out
    u = (t - T3) / (T4 - T3)

    p_step1 = smootherstep((u - 0.02) / 0.16)
    p_step2 = smootherstep((u - 0.22) / 0.18)
    p_snap = smootherstep((u - 0.44) / 0.26)
    snapped = p_snap > 0.96

    if not snapped:
        sub = "Rounding shrinks key lengths. Can one scalar fix it?"
    else:
        sub = "One closed-form scale locks exact key length (0.000 error)"
    draw_caption(ctx, sub, alpha)

    # Left half: Real Computer Modern TeX derivation (zero fake Unicode!)
    lx = W * 0.295
    if p_step1 > 0.01:
        draw_text(ctx, "Joint MSE + Length Objective", lx, H * 0.20, 28, C_MUTED, alpha * p_step1, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_tex(ctx, "act4_obj", lx, H * 0.29, scale=0.68, alpha=alpha * p_step1)

    if p_step2 > 0.01:
        draw_text(ctx, "Exact Closed-Form Optimum", lx, H * 0.42, 28, C_CYAN, alpha * p_step2, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_tex(ctx, "act4_sol", lx, H * 0.54, scale=0.72, alpha=alpha * p_step2)

    err_val = lerp(0.351, 0.000, p_snap)
    col_res = lerp_rgb(C_TERRA, C_GREEN, smootherstep((p_snap - 0.78) / 0.22))
    if p_snap > 0.4:
        draw_tex(ctx, "act4_lock", lx, H * 0.71, scale=0.70, alpha=alpha * smoothstep((p_snap - 0.4) / 0.4))
    draw_text(ctx, f"norm error: {err_val:.3f}", lx, H * 0.79, 32, col_res, alpha, align="center", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

    # Right half: Translucent sphere + dashed exact-norm target shell + snapping vector
    cx, cy = W * 0.735, H * 0.48
    r_target = 250.0
    r_init = 156.0
    r_cur = lerp(r_init, r_target, p_snap)
    ang = -0.58

    draw_wireframe_sphere(ctx, cx, cy, r_target * 0.96, 0.4 + (t - T3) * 0.25, 0.25, C_CYAN, alpha * 0.34, pulse=pulse, draw_points=False, n_lat=3, n_lon=6)

    shell_col = lerp_rgb(C_MUTED, C_GREEN, smootherstep((p_snap - 0.85) / 0.15))
    ctx.save()
    ctx.set_dash([14.0, 10.0])
    ctx.set_source_rgba(shell_col[0], shell_col[1], shell_col[2], alpha * (0.75 + 0.25 * p_snap))
    ctx.set_line_width(4.2 if snapped else 3.2)
    ctx.arc(cx, cy, r_target, 0, 2 * math.pi)
    ctx.stroke()
    ctx.restore()

    if p_snap > 0.90:
        ring_p = clamp((u - 0.68) / 0.20)
        if 0.0 < ring_p < 1.0:
            ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * (1.0 - ring_p) * 0.70)
            ctx.set_line_width(5.0 * (1.0 - ring_p))
            ctx.arc(cx, cy, r_target + 62.0 * ring_p, 0, 2 * math.pi)
            ctx.stroke()

    vx = cx + r_cur * math.cos(ang)
    vy = cy + r_cur * math.sin(ang)
    tx = cx + r_target * math.cos(ang)
    ty = cy + r_target * math.sin(ang)

    if p_snap < 0.95:
        ctx.save()
        ctx.set_dash([7.0, 7.0])
        ctx.set_source_rgba(C_RED[0], C_RED[1], C_RED[2], alpha * (1.0 - p_snap) * 0.95)
        ctx.set_line_width(4.0)
        ctx.move_to(vx, vy)
        ctx.line_to(tx, ty)
        ctx.stroke()
        ctx.restore()

    v_col = lerp_rgb(C_TERRA, C_GREEN, smootherstep((p_snap - 0.80) / 0.20))
    draw_arrow(ctx, cx, cy, vx, vy, v_col, width=7.5, head=26.0, alpha=alpha)
    draw_crisp_dot(ctx, cx, cy, 9.0, C_INK, alpha)
    draw_crisp_dot(ctx, vx, vy, 11.5, v_col, alpha)

    ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * 0.95)
    ctx.set_line_width(3.8)
    ctx.arc(tx, ty, 17.0, 0, 2 * math.pi)
    ctx.stroke()


def render_act5_live_unpack(ctx: cairo.Context, t: float, pulse: float) -> None:
    """43.4s -> 52.2s: Option B Hypnotic Live Bitstream -> Register Unpack -> Live Dot Product (NO boxes!)."""
    fade_in = smoothstep((t - T4) / 0.45)
    fade_out = 1.0 - smoothstep((t - (T5 - 0.45)) / 0.45)
    alpha = fade_in * fade_out
    u = (t - T4) / (T5 - T4)

    sub = "Compressed bits unpack directly into live attention dot products"
    draw_caption(ctx, sub, alpha)

    # Top TeX formula for inner product
    draw_tex(ctx, "act5_dot", W * 0.50, 108, scale=0.68, alpha=alpha)

    # 8 parallel live coordinate lanes across the center of the canvas!
    n_lanes = 8
    x_start = 260.0
    x_step = 165.0
    y_bits = 265.0
    y_k = 445.0
    y_q = 605.0
    y_prod = 765.0

    # Left-margin row labels (crisp, zero clutter)
    draw_text(ctx, "Bits", 120, y_bits, 28, C_TERRA, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, "Unpack", 120, y_k, 28, C_CYAN, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, "Query", 120, y_q, 28, C_MUTED, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, "Score", 120, y_prod, 28, C_GREEN, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)

    # Progressive left-to-right wave processing all 8 lanes in registers
    wave = smootherstep((u - 0.05) / 0.72) * n_lanes
    running_sum = 0.0

    for i in range(n_lanes):
        xc = x_start + i * x_step
        p_i = clamp(wave - i)
        done_i = p_i > 0.65

        # 1. Packed 2-bit token at top
        draw_round_rect(ctx, xc - 46, y_bits - 30, 92, 60, 12.0)
        ctx.set_source_rgba(C_TERRA[0], C_TERRA[1], C_TERRA[2], alpha * (0.12 + 0.16 * p_i))
        ctx.fill()
        draw_round_rect(ctx, xc - 46, y_bits - 30, 92, 60, 12.0)
        ctx.set_source_rgba(C_TERRA[0], C_TERRA[1], C_TERRA[2], alpha * 0.85)
        ctx.set_line_width(2.6)
        ctx.stroke()
        draw_text(ctx, LIVE_BITS[i], xc, y_bits, 28, C_TERRA, alpha, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

        # Flowing vertical unpack connector (Bits -> Unpacked k_hat)
        if p_i > 0.02:
            y_mid = lerp(y_bits + 34, y_k - 34, clamp(p_i * 2.0))
            draw_crisp_line(ctx, xc, y_bits + 34, xc, y_mid, C_CYAN, 3.6, alpha * clamp(p_i * 2.0))
            if p_i < 0.55:
                draw_crisp_dot(ctx, xc, y_mid, 6.5, C_TERRA, alpha)

        # 2. Unpacked Key float in register
        a_k = alpha * smoothstep((p_i - 0.25) / 0.35)
        if a_k > 0.01:
            draw_round_rect(ctx, xc - 54, y_k - 30, 108, 60, 12.0)
            ctx.set_source_rgba(C_CARD[0], C_CARD[1], C_CARD[2], a_k * 0.96)
            ctx.fill()
            draw_round_rect(ctx, xc - 54, y_k - 30, 108, 60, 12.0)
            ctx.set_source_rgba(C_CYAN[0], C_CYAN[1], C_CYAN[2], a_k * 0.90)
            ctx.set_line_width(2.8)
            ctx.stroke()
            draw_text(ctx, f"{LIVE_K[i]:+.1f}", xc, y_k, 27, C_INK, a_k, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

        # 3. Live Query coordinate (always ready in register)
        draw_round_rect(ctx, xc - 54, y_q - 28, 108, 56, 12.0)
        ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], alpha * 0.08)
        ctx.fill()
        draw_text(ctx, f"{LIVE_Q[i]:+.2f}", xc, y_q, 24, C_MUTED, alpha * 0.95, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

        # Multiply symbol between k_hat and q
        draw_text(ctx, "×", xc, (y_k + y_q) * 0.5, 26, C_MUTED, alpha * (0.35 + 0.65 * (a_k / max(alpha, 1e-6))), weight=cairo.FONT_WEIGHT_BOLD)

        # 4. Pairwise product feeding into live score accumulator
        if done_i:
            prod = LIVE_Q[i] * LIVE_K[i]
            running_sum += prod
            a_p = alpha * smoothstep((p_i - 0.65) / 0.35)
            draw_crisp_line(ctx, xc, y_q + 30, xc, y_prod - 32, C_GREEN, 3.2, a_p * 0.8)
            draw_text(ctx, f"{prod:+.2f}", xc, y_prod, 25, C_GREEN, a_p, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

    # Right-side live accumulating dot-product total (big, bold emerald!)
    ax_tot = 1710.0
    draw_round_rect(ctx, ax_tot - 135, y_prod - 46, 270, 92, 18.0)
    ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * 0.12)
    ctx.fill()
    draw_round_rect(ctx, ax_tot - 135, y_prod - 46, 270, 92, 18.0)
    ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * 0.90)
    ctx.set_line_width(3.4)
    ctx.stroke()
    draw_text(ctx, "Sum", ax_tot, y_prod - 18, 22, C_MUTED, alpha, weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, f"{running_sum:+.2f}", ax_tot, y_prod + 18, 36, C_GREEN, alpha, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)


def render_act6_finale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """52.2s -> 60.0s: Sculptural Sphere + Orbiting Closed-Loop Trellis Halo (zero middots!)."""
    fade_in = smoothstep((t - T5) / 0.75)
    fade_out = 1.0 - smoothstep((t - 58.3) / 1.7)
    alpha = fade_in * fade_out

    cx_s, cy_s, sc_s = W * 0.50, H * 0.40, 238.0
    yaw = 0.2 + (t - T5) * 0.45
    pitch = 0.26 + 0.05 * math.sin((t - T5) * 0.6)
    draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha, pulse=pulse, draw_points=True, n_lat=7, n_lon=10)

    n_ring = 16
    halo_rx = sc_s * 1.48
    halo_ry = sc_s * 0.40
    tilt = -0.22
    ct, st = math.cos(tilt), math.sin(tilt)
    ang0 = (t - T5) * 0.55

    ring_pts = []
    for k in range(n_ring):
        a = ang0 + 2.0 * math.pi * k / n_ring
        lx = halo_rx * math.cos(a)
        ly = halo_ry * math.sin(a)
        rx = cx_s + lx * ct - ly * st
        ry = cy_s + lx * st + ly * ct
        ring_pts.append((rx, ry, math.sin(a)))

    for k in range(n_ring):
        x0, y0, z0 = ring_pts[k]
        x1, y1, z1 = ring_pts[(k + 1) % n_ring]
        depth = clamp((0.5 * (z0 + z1) + 1.0) * 0.5)
        ctx.set_source_rgba(C_TERRA[0], C_TERRA[1], C_TERRA[2], alpha * (0.22 + 0.65 * depth))
        ctx.set_line_width(2.0 + 2.4 * depth)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.stroke()

    for k, (rx, ry, zk) in enumerate(ring_pts):
        depth = clamp((zk + 1.0) * 0.5)
        if k == 0:
            draw_crisp_dot(ctx, rx, ry, 10.5, C_GREEN, alpha)
        else:
            draw_crisp_dot(ctx, rx, ry, 4.5 + 3.0 * depth, C_TERRA, alpha * (0.35 + 0.65 * depth), ring=False)

    a_line1 = alpha * smoothstep((t - (T5 + 0.30)) / 0.65)
    a_line2 = alpha * smoothstep((t - (T5 + 0.85)) / 0.65)
    draw_text(ctx, "A sphere built from integers.", W * 0.50, H * 0.745, 68, C_INK, a_line1, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, "STCQuant   |   stcquant.ohrats.party", W * 0.50, H * 0.855, 38, C_TERRA, a_line2, align="center", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)


def render_frame_bytes(frame_idx: int) -> bytes:
    t = frame_idx / FPS
    pulse = float(ENV_60HZ[frame_idx])

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)

    draw_bg(ctx, pulse)

    if t < T1:
        render_act1_matrix(ctx, t, pulse)
    elif t < T2:
        render_act2_spiky_hypercube(ctx, t, pulse)
    elif t < T3:
        render_act3_trellis_to_sphere(ctx, t, pulse)
    elif t < T4:
        render_act4_exact_scale(ctx, t, pulse)
    elif t < T5:
        render_act5_live_unpack(ctx, t, pulse)
    else:
        render_act6_finale(ctx, t, pulse)

    return bytes(surf.get_data())


def main() -> None:
    render_tex_pngs()
    init_globals()
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgra",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(AUDIO_WAV),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    n_workers = min(16, mp.cpu_count() or 4)
    print(f"Rendering {N_FRAMES} frames ({W}x{H} @ {FPS}fps) across {n_workers} workers...")
    with mp.Pool(processes=n_workers, initializer=init_globals) as pool:
        for idx, raw in enumerate(pool.imap(render_frame_bytes, range(N_FRAMES), chunksize=12)):
            proc.stdin.write(raw)
            if (idx + 1) % 600 == 0:
                print(f"  {idx + 1}/{N_FRAMES} frames ({(idx + 1) / FPS:.1f}s)")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{err}")

    sz_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Done! Saved {OUT_MP4} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()

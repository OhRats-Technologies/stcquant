#!/usr/bin/env python3
"""Render a 60-second 1080p60 OhRats Light-Creme 3b1b-style mathematical theatre video for STCQuant.

High-contrast light creme editorial palette matching the X thread graphics,
zero eyebrows, large mobile-readable typography, zero layout shift, high-D spiky
hypercube paradox, live closed-form formula derivations, and 9.40s beat-synced transitions.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import subprocess
from pathlib import Path

import cairo
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
AUDIO_WAV = Path("/tmp/stcquant_song_60s.wav")
OUT_MP4 = ROOT / "paper" / "social" / "05_stcquant_60s.mp4"

W, H = 1920, 1080
FPS = 60
DURATION = 60.0
N_FRAMES = int(DURATION * FPS)  # 3600

# Exact musical phrase boundaries detected from onset analysis (9.40s / 2 bars)
T0 = 0.00
T_ROT = 4.80    # Phrase 1 hit: Hadamard matrix sweeps across X -> Y = Hx
T1 = 14.20      # Phrase 2 hit: High-D Spiky Hypercube Paradox -> Why Spheres?
T2 = 23.60      # Phrase 3 hit: Closed-Loop Trellis + Energy Bijection -> 1:1 Sphere
T3 = 33.00      # Phrase 4 hit: Live Closed-Form Scale Derivation + Norm Lock
T4 = 42.40      # Phrase 5 hit: Fused Register Attention
T5 = 51.85      # Phrase 6 climax: Sculptural Sphere + Orbiting Trellis Finale

# High-contrast OhRats Light-Creme Editorial Palette (RGB in 0..1)
C_BG_EDGE = (0.914, 0.902, 0.867)    # #e9e6dd warm creme edge
C_BG_MID = (0.973, 0.965, 0.941)     # #f8f6f0 luminous parchment center
C_CARD = (0.988, 0.984, 0.969)       # #fcfbf7 crisp card fill
C_GRID = (0.388, 0.286, 0.212)       # #634936 subtle espresso grid
C_INK = (0.090, 0.090, 0.098)        # #171719 deep charcoal-black ink (15:1 contrast)
C_MUTED = (0.345, 0.302, 0.267)      # #584d44 rich warm slate-brown
C_TERRA = (0.776, 0.310, 0.125)      # #c64f20 deep punchy terracotta
C_TERRA_HI = (0.859, 0.388, 0.169)   # #db632b warm vibrant terracotta
C_CYAN = (0.094, 0.435, 0.565)       # #186f90 deep high-contrast cerulean
C_GREEN = (0.102, 0.506, 0.294)      # #1a814b rich emerald green
C_RED = (0.745, 0.165, 0.176)        # #be2a2d vivid crimson
C_GOLD = (0.647, 0.431, 0.055)       # #a56e0e deep editorial ochre-gold

# Shared worker state (populated via Pool initializer)
ENV_60HZ: np.ndarray = np.zeros(N_FRAMES, dtype=np.float64)
MAT_RAW: np.ndarray = np.zeros((8, 16), dtype=np.float64)
MAT_ROT: np.ndarray = np.zeros((8, 16), dtype=np.float64)
H_MAT: np.ndarray = np.zeros((8, 8), dtype=np.float64)
FIB_SPHERE: np.ndarray = np.zeros((1, 3), dtype=np.float64)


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


def init_globals() -> None:
    global ENV_60HZ, MAT_RAW, MAT_ROT, H_MAT, FIB_SPHERE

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

    # Crisp subtle graph-paper grid
    ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], 0.055 + 0.012 * pulse)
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
    # Soft warm halo + razor-sharp ink stroke (tuned for light background)
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha * 0.16))
    ctx.set_line_width(width * 2.5)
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
    # Soft halo
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha * 0.18))
    ctx.arc(x, y, r * 1.9, 0, 2 * math.pi)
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
    """Large, high-contrast bottom caption — ZERO top-left eyebrow."""
    if alpha <= 0.005 or not subtitle:
        return
    draw_text(ctx, subtitle, W * 0.5, H - 74, 44, C_INK, alpha * 0.96, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)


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
    # Soft dimensional sphere shading (light-creme friendly!)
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
            a_seg = alpha * (0.14 + 0.42 * depth)
            lw = 1.2 + 1.4 * depth
            ctx.set_source_rgba(color[0], color[1], color[2], a_seg)
            ctx.set_line_width(lw)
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
            a_seg = alpha * (0.12 + 0.36 * depth)
            lw = 1.1 + 1.3 * depth
            ctx.set_source_rgba(color[0], color[1], color[2], a_seg)
            ctx.set_line_width(lw)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()

    # Crisp outer rim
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
            a_pt = alpha * (0.20 + 0.80 * depth)
            col = lerp_rgb(C_MUTED, color, 0.35 + 0.65 * depth)
            ctx.set_source_rgba(col[0], col[1], col[2], a_pt)
            ctx.arc(sx[idx], sy[idx], rad, 0, 2 * math.pi)
            ctx.fill()


def render_act1_matrix(ctx: cairo.Context, t: float, pulse: float) -> None:
    """0.0s -> 14.2s: Fixed-anchor KV Matrix X transformed in place by H -> Y = Hx."""
    fade_in = smoothstep((t - T0) / 0.9)
    fade_out = 1.0 - smoothstep((t - (T1 - 0.8)) / 0.8)
    alpha = fade_in * fade_out

    p_h_in = smootherstep((t - (T_ROT - 1.3)) / 1.2)
    p_rot = smootherstep((t - T_ROT) / 3.8)
    p_eq = smootherstep((t - (T_ROT + 2.0)) / 1.2)

    if t < T_ROT + 1.0:
        sub = "Raw KV-cache matrices have extreme outlier channels"
    else:
        sub = "Hadamard rotation spreads energy evenly with zero distortion"
    draw_caption(ctx, sub, alpha)

    # Top conservation law (large, high-contrast serif)
    if p_eq > 0.01:
        draw_text(ctx, "‖ H x ‖₂  =  ‖ x ‖₂     ·     ⟨ H q , H k ⟩  =  ⟨ q , k ⟩", W * 0.50, 118, 36, C_INK, alpha * p_eq, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    # FIXED ANCHORS (zero layout shift!)
    cell = 52.0
    gap = 6.0
    step = cell + gap
    mat_w = 16 * step - gap
    mat_h = 8 * step - gap
    cx_main = W * 0.635
    cy_main = H * 0.525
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
        draw_text(ctx, "H", hx0 + hw / 2.0, hy0 - 42, 46, C_CYAN, ha, align="center", family="DejaVu Serif", slant=cairo.FONT_SLANT_ITALIC, weight=cairo.FONT_WEIGHT_BOLD)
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
                a_cell = ha * (0.20 + 0.25 * wave * (1.0 - p_rot * 0.6))
                draw_round_rect(ctx, hx0 + c * h_step, hy0 + r * h_step, h_cell, h_cell, 5.0)
                ctx.set_source_rgba(col[0], col[1], col[2], a_cell)
                ctx.fill()
                draw_text(ctx, "+" if val > 0 else "−", hx0 + c * h_step + h_cell / 2, hy0 + r * h_step + h_cell / 2, 22, C_INK, ha * 0.90, family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

        draw_text(ctx, "·", (hx0 + hw + x0_m) * 0.5, cy_main, 60, C_INK, ha * 0.90, family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    lbl_m = "X   (KV Cache)" if p_rot < 0.5 else "Y  =  H · X   (Isotropic)"
    lbl_col = lerp_rgb(C_RED, C_GREEN, p_rot)
    draw_text(ctx, lbl_m, cx_main, y0_m - 44, 38, lbl_col, alpha, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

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
    """14.2s -> 23.6s: High-D Spiky Hypercube Paradox -> Why Spheres Are Optimal."""
    fade_in = smoothstep((t - T1) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T2 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T1) / (T2 - T1)

    p_spike = smootherstep((u - 0.08) / 0.44)
    p_evap = smootherstep((u - 0.58) / 0.24)
    p_sphere_bloom = smootherstep((u - 0.62) / 0.25)

    if u < 0.56:
        sub = "In high dimensions, cubes explode into empty spikes"
    else:
        sub = "The optimal shape is a sphere. How do we build one from integers?"
    draw_caption(ctx, sub, alpha)

    # Fixed geometry center-left & fixed math theatre on right (ZERO layout shift!)
    cx, cy = W * 0.34, H * 0.47
    r_sphere = 148.0

    d_val = 2.0 * (64.0 ** p_spike)
    d_int = int(round(d_val))
    corner_ratio = math.sqrt(d_val)

    # Iconic morphing Spiky Hypercube
    spike_alpha = alpha * (1.0 - p_evap)
    if spike_alpha > 0.01:
        n_pts = 320
        th = np.linspace(0, 2 * math.pi, n_pts, endpoint=False)
        r_sq = r_sphere / np.maximum(np.abs(np.cos(th)), np.abs(np.sin(th)))
        c4 = np.maximum(0.0, -np.cos(4.0 * th))
        sharpness = lerp(1.0, 5.5, p_spike)
        spike_reach = r_sphere * lerp(0.0, 1.42, p_spike) * (c4 ** sharpness)
        pinch = r_sphere * lerp(0.0, 0.24, p_spike) * ((1.0 - c4) ** 1.4)
        r_curve = (r_sq + spike_reach - pinch) * (1.0 + 0.14 * p_evap)

        rot_ang = 0.08 * math.sin((t - T1) * 0.7)
        xs = cx + r_curve * np.cos(th + rot_ang)
        ys = cy + r_curve * np.sin(th + rot_ang)

        col_cube = lerp_rgb(C_CYAN, C_RED, p_spike)
        ctx.new_path()
        ctx.move_to(xs[0], ys[0])
        for i in range(1, n_pts):
            ctx.line_to(xs[i], ys[i])
        ctx.close_path()
        ctx.set_source_rgba(col_cube[0], col_cube[1], col_cube[2], spike_alpha * (0.11 + 0.09 * p_spike))
        ctx.fill_preserve()

        ctx.set_source_rgba(col_cube[0], col_cube[1], col_cube[2], spike_alpha * 0.95)
        ctx.set_line_width(4.2)
        ctx.stroke()

        for k_tip in range(4):
            ang_t = math.pi / 4.0 + k_tip * math.pi / 2.0 + rot_ang
            r_tip = (r_sphere * math.sqrt(2.0) + r_sphere * lerp(0.0, 1.42, p_spike)) * (1.0 + 0.14 * p_evap)
            draw_crisp_dot(ctx, cx + r_tip * math.cos(ang_t), cy + r_tip * math.sin(ang_t), 7.5 + 2.5 * p_spike, col_cube, spike_alpha)

    # Central inscribed sphere (smooth bloom once spikes dissolve)
    yaw = 0.4 + (t - T1) * 0.45
    pitch = 0.25
    r_sph_now = lerp(r_sphere, 215.0, p_sphere_bloom)
    draw_wireframe_sphere(
        ctx, cx, cy, r_sph_now, yaw, pitch,
        C_TERRA, alpha, pulse=pulse,
        draw_points=(p_sphere_bloom > 0.15),
        n_lat=5, n_lon=8,
    )

    # Right side: Large high-contrast live math theatre
    rx = W * 0.73
    draw_text(ctx, f"Dimension   D  =  {d_int}", rx, H * 0.25, 48, C_INK, alpha, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    eq1_col = lerp_rgb(C_CYAN, C_RED, p_spike)
    draw_text(ctx, f"corner  =  √D · r  =  {corner_ratio:.1f}× r", rx, H * 0.39, 36, eq1_col, alpha * (1.0 - 0.50 * p_evap), align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    log10_ratio = (d_val / 2.0) * math.log10(math.pi) - d_val * math.log10(2.0) - math.lgamma(d_val / 2.0 + 1.0) / math.log(10.0)
    ratio_str = f"{10.0 ** log10_ratio:.2f}" if d_int <= 4 else f"10^{int(round(log10_ratio))}"
    draw_text(ctx, f"Vol(Sphere) / Vol(Cube)  ≈  {ratio_str}", rx, H * 0.51, 34, C_GOLD, alpha * (1.0 - 0.50 * p_evap), align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    if p_sphere_bloom > 0.05:
        draw_text(ctx, "99.999999% of a 128D cube is empty spikes.", rx, H * 0.65, 30, C_MUTED, alpha * p_sphere_bloom, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "Optimal Codebook  =  Sphere", rx, H * 0.74, 42, C_TERRA, alpha * p_sphere_bloom, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)


def render_act3_trellis_to_sphere(ctx: cairo.Context, t: float, pulse: float) -> None:
    """23.6s -> 33.0s: Fixed-anchor open trellis bends into closed ring + Energy Bijection -> 1:1 Sphere."""
    fade_in = smoothstep((t - T2) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T3 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T2) / (T3 - T2)

    p_bend = smootherstep((u - 0.14) / 0.30)
    p_trace = smootherstep((u - 0.44) / 0.34)
    p_eq = smootherstep((u - 0.32) / 0.24)
    p_map = smootherstep((u - 0.46) / 0.30)

    if u < 0.42:
        sub = "Close a trellis into a loop: start = end, zero lookup tables"
    else:
        sub = "Bounded path energy maps every closed loop 1:1 onto a sphere"
    draw_caption(ctx, sub, alpha)

    # Top mathematical theatre: exact triangular-energy bijection formula (BIG!)
    if p_eq > 0.01:
        draw_text(
            ctx,
            "∑  tri(mₜ)  ≤  K_max     ⟺     ‖ c ‖₂²  ≤  R²",
            W * 0.50, 118, 40, C_INK, alpha * p_eq,
            align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD,
        )

    # FIXED left anchor
    cx_t = W * 0.285
    cy_t = H * 0.51
    n_steps = 16
    loop_states = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]

    def trellis_pos(step_i: int, state_j: int) -> tuple[float, float]:
        ox = cx_t + (step_i - (n_steps - 1) / 2.0) * 32.0
        oy = cy_t + (state_j - 1) * 58.0
        ang = math.pi / 2.0 - 2.0 * math.pi * (step_i / n_steps)
        rad = 142.0 + state_j * 42.0
        rx = cx_t + rad * math.cos(ang)
        ry = cy_t - rad * math.sin(ang)
        return lerp(ox, rx, p_bend), lerp(oy, ry, p_bend)

    n_edges = n_steps if p_bend > 0.85 else n_steps - 1
    for k in range(n_edges):
        k_next = (k + 1) % n_steps
        for s0 in range(3):
            x0, y0 = trellis_pos(k, s0)
            for s1 in (s0, (s0 + 1) % 3):
                x1, y1 = trellis_pos(k_next, s1)
                ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.25)
                ctx.set_line_width(1.8)
                ctx.move_to(x0, y0)
                ctx.line_to(x1, y1)
                ctx.stroke()

    if p_bend > 0.5:
        a_ring = alpha * smoothstep((p_bend - 0.5) / 0.5) * 0.20
        for s in range(3):
            ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], a_ring)
            ctx.set_line_width(1.4)
            ctx.arc(cx_t, cy_t, 142.0 + s * 42.0, 0, 2 * math.pi)
            ctx.stroke()

    active_edges = p_trace * n_steps if p_bend > 0.7 else 0.0
    for k in range(n_steps):
        k_next = (k + 1) % n_steps
        x0, y0 = trellis_pos(k, loop_states[k])
        x1, y1 = trellis_pos(k_next, loop_states[k_next])
        seg_p = clamp(active_edges - k)
        if seg_p > 0.01:
            draw_crisp_line(ctx, x0, y0, lerp(x0, x1, seg_p), lerp(y0, y1, seg_p), C_TERRA, 5.5, alpha)

    for k in range(n_steps):
        x, y = trellis_pos(k, loop_states[k])
        lit = active_edges >= k - 0.1
        if k == 0:
            col = C_GREEN if p_bend > 0.85 else C_RED
            draw_crisp_dot(ctx, x, y, 12.0 if p_bend > 0.85 else 9.0, col, alpha)
        elif lit:
            draw_crisp_dot(ctx, x, y, 8.0, C_TERRA, alpha)
        else:
            ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.60)
            ctx.arc(x, y, 5.0, 0, 2 * math.pi)
            ctx.fill()

    lbl_t = "Open Trellis" if p_bend < 0.75 else "Closed Loop  (start = end)"
    col_t = C_MUTED if p_bend < 0.75 else C_GREEN
    draw_text(ctx, lbl_t, cx_t, cy_t + 275, 34, col_t, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)

    if p_map > 0.01:
        draw_arrow(ctx, W * 0.455, cy_t, W * 0.555, cy_t, C_TERRA, width=6.0, head=24.0, alpha=alpha * p_map)
        draw_text(ctx, "1 : 1", W * 0.505, cy_t - 42, 38, C_TERRA, alpha * p_map, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

        cx_s, cy_s, sc_s = W * 0.735, cy_t, 232.0
        yaw = 0.6 + (t - T2) * 0.55
        pitch = 0.28
        draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha * p_map, pulse=pulse, draw_points=True)

        pt = rot_3d(np.array([[0.62, 0.54, 0.57]]), yaw, pitch)
        px, py, _ = project_3d(pt, cx_s, cy_s, sc_s)
        draw_crisp_dot(ctx, float(px[0]), float(py[0]), 12.0 + 2.5 * pulse, C_GREEN, alpha * p_map)
        draw_text(ctx, "High-D Sphere", cx_s, cy_s + 275, 34, C_TERRA, alpha * p_map, align="center", weight=cairo.FONT_WEIGHT_BOLD)


def render_act4_exact_scale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """33.0s -> 42.4s: Live Closed-Form Scale Derivation + Norm Lock (BIG text, ZERO overlap)."""
    fade_in = smoothstep((t - T3) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T4 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T3) / (T4 - T3)

    p_step1 = smootherstep((u - 0.04) / 0.16)
    p_step2 = smootherstep((u - 0.24) / 0.18)
    p_snap = smootherstep((u - 0.45) / 0.26)
    snapped = p_snap > 0.96

    if not snapped:
        sub = "Rounding shrinks key lengths and scrambles attention"
    else:
        sub = "One closed-form scale locks exact key length (0.000 error)"
    draw_caption(ctx, sub, alpha)

    # LEFT HALF (FIXED ANCHOR): Live 3-step closed-form derivation
    lx = W * 0.295
    if p_step1 > 0.01:
        draw_text(ctx, "1. Joint MSE + Norm Objective", lx, H * 0.21, 28, C_MUTED, alpha * p_step1, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "min_s  ‖ k − s·c ‖² + μ(‖ s·c ‖ − ‖ k ‖)²", lx, H * 0.285, 34, C_INK, alpha * p_step1, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    if p_step2 > 0.01:
        draw_text(ctx, "2. Exact Closed-Form Solution", lx, H * 0.415, 28, C_CYAN, alpha * p_step2, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "s*(μ) =", lx - 235, H * 0.52, 36, C_CYAN, alpha * p_step2, align="right", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "⟨ k , c ⟩  +  μ · ‖ k ‖ · ‖ c ‖", lx + 48, H * 0.482, 33, C_TERRA, alpha * p_step2, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)
        ctx.set_source_rgba(C_INK[0], C_INK[1], C_INK[2], alpha * p_step2 * 0.90)
        ctx.set_line_width(3.0)
        ctx.move_to(lx - 210, H * 0.52)
        ctx.line_to(lx + 305, H * 0.52)
        ctx.stroke()
        draw_text(ctx, "( 1 + μ ) · ‖ c ‖²", lx + 48, H * 0.560, 33, C_INK, alpha * p_step2, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    err_val = lerp(0.351, 0.000, p_snap)
    col_res = lerp_rgb(C_TERRA, C_GREEN, smootherstep((p_snap - 0.78) / 0.22))
    draw_text(ctx, "‖ k̂ ‖   =   ‖ k ‖", lx, H * 0.70, 46, col_res, alpha * (0.45 + 0.55 * p_snap), align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, f"norm error :  {err_val:.3f}", lx, H * 0.775, 32, col_res, alpha, align="center", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)

    # RIGHT HALF (FIXED ANCHOR): Sphere + dashed norm shell + snapping vector
    cx, cy = W * 0.73, H * 0.48
    r_target = 255.0
    r_init = 158.0
    r_cur = lerp(r_init, r_target, p_snap)
    ang = -0.58

    draw_wireframe_sphere(ctx, cx, cy, r_target * 0.96, 0.4 + (t - T3) * 0.25, 0.25, C_CYAN, alpha * 0.35, pulse=pulse, draw_points=False, n_lat=3, n_lon=6)

    shell_col = lerp_rgb(C_MUTED, C_GREEN, smootherstep((p_snap - 0.85) / 0.15))
    ctx.save()
    ctx.set_dash([14.0, 10.0])
    ctx.set_source_rgba(shell_col[0], shell_col[1], shell_col[2], alpha * (0.75 + 0.25 * p_snap))
    ctx.set_line_width(4.2 if snapped else 3.2)
    ctx.arc(cx, cy, r_target, 0, 2 * math.pi)
    ctx.stroke()
    ctx.restore()

    if p_snap > 0.90:
        ring_p = clamp((u - 0.69) / 0.20)
        if 0.0 < ring_p < 1.0:
            ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * (1.0 - ring_p) * 0.70)
            ctx.set_line_width(5.0 * (1.0 - ring_p))
            ctx.arc(cx, cy, r_target + 65.0 * ring_p, 0, 2 * math.pi)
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


def render_act5_fused_attention(ctx: cairo.Context, t: float, pulse: float) -> None:
    """42.4s -> 51.85s: Compact bitstreams unpack on the fly inside fused register attention."""
    fade_in = smoothstep((t - T4) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T5 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T4) / (T5 - T4)

    sub = "Packed caches unpack straight inside registers, zero extra memory trips"
    draw_caption(ctx, sub, alpha)

    cy = H * 0.46
    bh = 230.0
    by = cy - bh / 2.0

    boxes = [
        (140.0, 410.0, "Packed KV", "Compressed in HBM", C_TERRA),
        (700.0, 520.0, "Unpack + Attention", "Fused inside registers", C_CYAN),
        (1370.0, 410.0, "Output", "Ready in one pass", C_GREEN),
    ]

    for bx, bw, title, cap, col in boxes:
        draw_round_rect(ctx, bx, by, bw, bh, 24.0)
        ctx.set_source_rgba(C_CARD[0], C_CARD[1], C_CARD[2], alpha * 0.96)
        ctx.fill()
        draw_round_rect(ctx, bx, by, bw, bh, 24.0)
        ctx.set_source_rgba(col[0], col[1], col[2], alpha * (0.08 + 0.04 * pulse))
        ctx.fill()
        draw_round_rect(ctx, bx, by, bw, bh, 24.0)
        ctx.set_source_rgba(col[0], col[1], col[2], alpha * 0.90)
        ctx.set_line_width(3.8)
        ctx.stroke()
        draw_text(ctx, title, bx + bw / 2, cy - 26, 42, C_INK, alpha, weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, cap, bx + bw / 2, cy + 36, 27, C_MUTED, alpha, weight=cairo.FONT_WEIGHT_BOLD)

    draw_arrow(ctx, 565.0, cy, 685.0, cy, C_TERRA, width=6.0, head=22.0, alpha=alpha)
    draw_arrow(ctx, 1235.0, cy, 1355.0, cy, C_GREEN, width=6.0, head=22.0, alpha=alpha)

    for lane_i, y_off in enumerate((-28.0, 0.0, 28.0)):
        yr = by + bh + 80.0 + y_off
        ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.24)
        ctx.set_line_width(2.4)
        ctx.move_to(240.0, yr)
        ctx.line_to(1680.0, yr)
        ctx.stroke()

        for p_i in range(3):
            prog = (u * 2.1 + p_i / 3.0 + lane_i * 0.11) % 1.0
            px = lerp(240.0, 1680.0, prog)
            pcol = C_TERRA if prog < 0.35 else (C_CYAN if prog < 0.72 else C_GREEN)
            tx = max(240.0, px - 78.0)
            draw_crisp_line(ctx, tx, yr, px, yr, pcol, 4.5, alpha * 0.90)
            draw_crisp_dot(ctx, px, yr, 7.5, pcol, alpha)


def render_act6_finale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """51.85s -> 60.0s: Sculptural centered 3D Sphere + Orbiting Trellis Halo + Editorial Lockup."""
    fade_in = smoothstep((t - T5) / 1.0)
    fade_out = 1.0 - smoothstep((t - 58.2) / 1.8)
    alpha = fade_in * fade_out

    # Centered sculptural 3D sphere in upper-center
    cx_s, cy_s, sc_s = W * 0.50, H * 0.40, 235.0
    yaw = 0.2 + (t - T5) * 0.45
    pitch = 0.26 + 0.05 * math.sin((t - T5) * 0.6)
    draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha, pulse=pulse, draw_points=True, n_lat=7, n_lon=10)

    # Delicate orbiting closed-loop trellis halo around the sphere!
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

    # Draw closed-loop halo edges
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

    # Bold centered editorial typography underneath (NO dash, NO eyebrow, BIG!)
    a_line1 = alpha * smoothstep((t - (T5 + 0.35)) / 0.75)
    a_line2 = alpha * smoothstep((t - (T5 + 0.95)) / 0.75)
    draw_text(ctx, "A sphere built from integers.", W * 0.50, H * 0.745, 68, C_INK, a_line1, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, "STCQuant   ·   stcquant.ohrats.party", W * 0.50, H * 0.855, 38, C_TERRA, a_line2, align="center", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)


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
        render_act5_fused_attention(ctx, t, pulse)
    else:
        render_act6_finale(ctx, t, pulse)

    return bytes(surf.get_data())


def main() -> None:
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

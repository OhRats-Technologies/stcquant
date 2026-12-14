#!/usr/bin/env python3
"""Render a 60-second 1080p60 3Blue1Brown-style mathematical animation for STCQuant.

Audio-synced to the 9.40s musical phrase boundaries of the trimmed 60s track
(/tmp/stcquant_song_60s.wav), rendered with anti-aliased pycairo across CPU workers
and muxed with ffmpeg into paper/social/05_stcquant_60s.mp4.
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
T_ROT = 4.80    # Phrase 1 hit: Hadamard matrix sweeps in & transforms KV matrix
T1 = 14.20      # Phrase 2 hit: Matrix lifts into 3D cube vs sphere
T2 = 23.60      # Phrase 3 hit: Open trellis bends into closed 16-step ring -> 1:1 sphere
T3 = 33.00      # Phrase 4 hit: Exact closed-form key length preservation
T4 = 42.40      # Phrase 5 hit: Fused register unpack + attention stream
T5 = 51.85      # Phrase 6 climax: Final rotating sphere + STCQuant title card
T_END = 60.00

# 3b1b obsidian + OhRats luminous accent palette (RGB in 0..1)
C_BG_EDGE = (0.043, 0.051, 0.067)
C_BG_MID = (0.082, 0.098, 0.129)
C_GRID = (1.0, 1.0, 1.0)
C_INK = (0.957, 0.945, 0.918)
C_MUTED = (0.604, 0.639, 0.698)
C_TERRA = (0.910, 0.451, 0.227)      # #e8733a
C_TERRA_HI = (1.000, 0.620, 0.392)   # #ff9e64
C_CYAN = (0.345, 0.769, 0.867)       # #58c4dd (classic 3b1b blue)
C_GREEN = (0.310, 0.820, 0.545)      # #4fd18b
C_RED = (0.878, 0.322, 0.322)        # #e05252
C_GOLD = (0.941, 0.776, 0.455)       # #f0c674

# Global precomputed data shared cleanly across forked workers
ENV_60HZ: np.ndarray = np.zeros(N_FRAMES, dtype=np.float64)
MAT_RAW: np.ndarray = np.zeros((8, 16), dtype=np.float64)
MAT_ROT: np.ndarray = np.zeros((8, 16), dtype=np.float64)
H_MAT: np.ndarray = np.zeros((8, 8), dtype=np.float64)
CUBE_PTS: np.ndarray = np.zeros((1, 3), dtype=np.float64)
CUBE_IN_SPHERE: np.ndarray = np.zeros(1, dtype=bool)
FIB_SPHERE: np.ndarray = np.zeros((1, 3), dtype=np.float64)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    t = clamp(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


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
    global ENV_60HZ, MAT_RAW, MAT_ROT, H_MAT, CUBE_PTS, CUBE_IN_SPHERE, FIB_SPHERE

    # 1. Smoothed 60 Hz audio energy envelope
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
    # Smooth envelope gently
    k = np.exp(-0.5 * (np.linspace(-2.5, 2.5, 13)) ** 2)
    k /= k.sum()
    sm = np.convolve(raw_env, k, mode="same")
    ENV_60HZ = np.clip(sm / (np.percentile(sm, 95) + 1e-9), 0.0, 1.35)

    # 2. Deterministic realistic KV matrix (8x16) with classic LLM channel outliers
    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 0.35, size=(8, 16))
    # Inject strong outlier channels (rows 2 and 5, plus a few bright spikes)
    raw[2, :] += rng.normal(0.0, 0.35, size=16) + 2.35 * np.sign(rng.normal(size=16))
    raw[5, :] += rng.normal(0.0, 0.35, size=16) - 2.15 * np.sign(rng.normal(size=16))
    raw[1, 4] = 2.9
    raw[6, 11] = -2.8
    H_MAT = sylvester_hadamard(8)
    # Apply orthonormal Hadamard along the 8-dim channel axis (rows)
    MAT_RAW = raw
    MAT_ROT = H_MAT @ raw

    # 3. 3D integer cube lattice [-1, 1]^3 (5x5x5 = 125 points)
    g = np.linspace(-1.0, 1.0, 5)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    CUBE_PTS = pts
    CUBE_IN_SPHERE = np.linalg.norm(pts, axis=1) <= 1.04

    # 4. Uniform Fibonacci sphere points (220 points)
    n_fib = 220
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
    # Rotate Y (yaw) then X (pitch)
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


def draw_bg(ctx: cairo.Context, t: float, pulse: float) -> None:
    # Radial obsidian gradient
    pat = cairo.RadialGradient(W * 0.5, H * 0.46, 60, W * 0.5, H * 0.5, W * 0.72)
    boost = 0.014 * pulse
    pat.add_color_stop_rgb(0.0, C_BG_MID[0] + boost, C_BG_MID[1] + boost, C_BG_MID[2] + boost * 1.2)
    pat.add_color_stop_rgb(1.0, C_BG_EDGE[0], C_BG_EDGE[1], C_BG_EDGE[2])
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()

    # Subtle 3b1b coordinate grid
    ctx.set_source_rgba(C_GRID[0], C_GRID[1], C_GRID[2], 0.028 + 0.010 * pulse)
    ctx.set_line_width(1.0)
    step = 60
    for x in range(0, W + 1, step):
        ctx.move_to(x, 0)
        ctx.line_to(x, H)
    for y in range(0, H + 1, step):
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


def draw_glow_line(
    ctx: cairo.Context,
    x0: float, y0: float, x1: float, y1: float,
    color: tuple[float, float, float],
    width: float,
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.005:
        return
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for mult, a_mult in ((4.0, 0.11), (2.2, 0.25), (1.0, 1.0)):
        ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha * a_mult))
        ctx.set_line_width(width * mult)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.stroke()


def draw_glow_dot(
    ctx: cairo.Context,
    x: float, y: float, r: float,
    color: tuple[float, float, float],
    alpha: float = 1.0,
) -> None:
    if alpha <= 0.005 or r <= 0.2:
        return
    pat = cairo.RadialGradient(x, y, 0, x, y, r * 3.4)
    pat.add_color_stop_rgba(0.0, color[0], color[1], color[2], clamp(alpha * 0.55))
    pat.add_color_stop_rgba(0.45, color[0], color[1], color[2], clamp(alpha * 0.18))
    pat.add_color_stop_rgba(1.0, color[0], color[1], color[2], 0.0)
    ctx.set_source(pat)
    ctx.arc(x, y, r * 3.4, 0, 2 * math.pi)
    ctx.fill()

    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.fill()


def draw_arrow(
    ctx: cairo.Context,
    x0: float, y0: float, x1: float, y1: float,
    color: tuple[float, float, float],
    width: float = 4.0,
    head: float = 16.0,
    alpha: float = 1.0,
    glow: bool = True,
) -> None:
    if alpha <= 0.005:
        return
    ang = math.atan2(y1 - y0, x1 - x0)
    bx = x1 - head * 0.85 * math.cos(ang)
    by = y1 - head * 0.85 * math.sin(ang)
    if glow:
        draw_glow_line(ctx, x0, y0, bx, by, color, width, alpha)
    else:
        ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
        ctx.set_line_width(width)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x0, y0)
        ctx.line_to(bx, by)
        ctx.stroke()
    ctx.set_source_rgba(color[0], color[1], color[2], clamp(alpha))
    ctx.move_to(x1, y1)
    ctx.line_to(x1 - head * math.cos(ang - 0.42), y1 - head * math.sin(ang - 0.42))
    ctx.line_to(x1 - head * math.cos(ang + 0.42), y1 - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


def draw_chapter_hud(ctx: cairo.Context, num: str, title: str, subtitle: str, alpha: float) -> None:
    if alpha <= 0.005:
        return
    # Top-left clean chapter indicator
    draw_text(ctx, num, 76, 68, 22, C_TERRA, alpha * 0.95, align="left", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)
    draw_text(ctx, title, 128, 68, 26, C_INK, alpha * 0.92, align="left", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
    # Bottom clean 3b1b caption
    if subtitle:
        draw_text(ctx, subtitle, W * 0.5, H - 72, 34, C_INK, alpha * 0.95, align="center", family="Fira Sans", weight=cairo.FONT_WEIGHT_NORMAL)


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
    # Subtle soft spherical aura
    pat = cairo.RadialGradient(cx - scale * 0.25, cy - scale * 0.25, scale * 0.1, cx, cy, scale * 1.25)
    pat.add_color_stop_rgba(0.0, color[0], color[1], color[2], alpha * (0.14 + 0.05 * pulse))
    pat.add_color_stop_rgba(0.75, color[0], color[1], color[2], alpha * 0.04)
    pat.add_color_stop_rgba(1.0, color[0], color[1], color[2], 0.0)
    ctx.set_source(pat)
    ctx.arc(cx, cy, scale * 1.25, 0, 2 * math.pi)
    ctx.fill()

    # Latitude rings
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
            a_seg = alpha * (0.12 + 0.32 * clamp((zm + 1.0) * 0.5))
            lw = 1.1 + 1.1 * clamp((zm + 1.0) * 0.5)
            ctx.set_source_rgba(color[0], color[1], color[2], a_seg)
            ctx.set_line_width(lw)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()

    # Longitude meridians
    ph = np.linspace(-math.pi / 2, math.pi / 2, n_seg + 1)
    for lon_i in range(n_lon):
        lon = lon_i * math.pi / n_lon
        mer = np.stack([
            np.cos(ph) * math.cos(lon),
            np.sin(ph),
            np.cos(ph) * math.sin(lon),
        ], axis=1)
        # Draw full circle (both halves)
        mer2 = np.concatenate([mer, np.stack([
            -np.cos(ph[::-1]) * math.cos(lon),
            np.sin(ph[::-1]),
            -np.cos(ph[::-1]) * math.sin(lon),
        ], axis=1)], axis=0)
        rr = rot_3d(mer2, yaw, pitch)
        sx, sy, _ = project_3d(rr, cx, cy, scale)
        for i in range(len(rr) - 1):
            zm = 0.5 * (rr[i, 2] + rr[i + 1, 2])
            a_seg = alpha * (0.10 + 0.28 * clamp((zm + 1.0) * 0.5))
            lw = 1.0 + 1.0 * clamp((zm + 1.0) * 0.5)
            ctx.set_source_rgba(color[0], color[1], color[2], a_seg)
            ctx.set_line_width(lw)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()

    # Outer glowing silhouette ring
    ctx.set_source_rgba(color[0], color[1], color[2], alpha * 0.72)
    ctx.set_line_width(2.4)
    ctx.arc(cx, cy, scale * 1.025, 0, 2 * math.pi)
    ctx.stroke()

    # Fibonacci points on sphere surface (depth sorted)
    if draw_points:
        rr = rot_3d(FIB_SPHERE, yaw, pitch)
        order = np.argsort(rr[:, 2])
        sx, sy, persp = project_3d(rr, cx, cy, scale)
        for idx in order:
            z = rr[idx, 2]
            depth = clamp((z + 1.0) * 0.5)
            rad = (2.1 + 3.0 * depth) * persp[idx]
            a_pt = alpha * (0.18 + 0.78 * depth)
            col = lerp_rgb(color, C_TERRA_HI, depth * 0.55)
            ctx.set_source_rgba(col[0], col[1], col[2], a_pt)
            ctx.arc(sx[idx], sy[idx], rad, 0, 2 * math.pi)
            ctx.fill()


def render_act1_matrix(ctx: cairo.Context, t: float, pulse: float) -> None:
    """0.0s -> 14.2s: Spiky KV Matrix transformed by Hadamard H -> smooth Gaussian matrix."""
    fade_in = smoothstep((t - T0) / 0.9)
    fade_out = 1.0 - smoothstep((t - (T1 - 0.8)) / 0.8)
    alpha = fade_in * fade_out

    # Transform progress starts right on the 4.80s musical phrase hit!
    p_rot = smootherstep((t - T_ROT) / 3.8)
    p_h_slide = smootherstep((t - (T_ROT - 1.2)) / 1.4)

    # Subtitle shifts cleanly when Hadamard sweeps across
    if t < T_ROT + 1.2:
        sub = "Raw KV-cache matrices have extreme outlier channels"
    else:
        sub = "A fast Hadamard rotation spreads energy evenly across every coordinate"
    draw_chapter_hud(ctx, "01", "Hadamard Transform", sub, alpha)

    # Layout: Left small H (8x8) slides in; Right main matrix X -> HX (8x16)
    cell = 50.0
    gap = 6.0
    step = cell + gap

    # Main matrix center shifts gently right as H enters on the left
    mat_w = 16 * step - gap
    mat_h = 8 * step - gap
    cx_main = lerp(W * 0.50, W * 0.615, p_h_slide)
    cy_main = H * 0.51
    x0_m = cx_main - mat_w / 2.0
    y0_m = cy_main - mat_h / 2.0

    # Draw Hadamard matrix H on the left
    if p_h_slide > 0.01:
        h_cell = 34.0
        h_gap = 4.0
        h_step = h_cell + h_gap
        hw = 8 * h_step - h_gap
        hh = 8 * h_step - h_gap
        hx0 = lerp(120.0, 185.0, p_h_slide)
        hy0 = cy_main - hh / 2.0
        ha = alpha * p_h_slide
        draw_text(ctx, "H", hx0 + hw / 2.0, hy0 - 34, 34, C_CYAN, ha, align="center", family="DejaVu Serif", slant=cairo.FONT_SLANT_ITALIC, weight=cairo.FONT_WEIGHT_BOLD)
        # Matrix brackets for H
        ctx.set_source_rgba(C_CYAN[0], C_CYAN[1], C_CYAN[2], ha * 0.75)
        ctx.set_line_width(3.0)
        for bx, sgn in ((hx0 - 14, 1), (hx0 + hw + 14, -1)):
            ctx.move_to(bx + sgn * 12, hy0 - 8)
            ctx.line_to(bx, hy0 - 8)
            ctx.line_to(bx, hy0 + hh + 8)
            ctx.line_to(bx + sgn * 12, hy0 + hh + 8)
            ctx.stroke()

        for r in range(8):
            for c in range(8):
                val = H_MAT[r, c]
                col = C_CYAN if val > 0 else C_TERRA
                # Ripple shimmer during transform
                wave = math.sin((t - T_ROT) * 6.0 - (r + c) * 0.45) * 0.5 + 0.5 if t > T_ROT else 0.0
                a_cell = ha * (0.28 + 0.35 * wave * (1.0 - p_rot * 0.6))
                draw_round_rect(ctx, hx0 + c * h_step, hy0 + r * h_step, h_cell, h_cell, 5.0)
                ctx.set_source_rgba(col[0], col[1], col[2], a_cell)
                ctx.fill()
                # Subtle +/- sign
                draw_text(ctx, "+" if val > 0 else "−", hx0 + c * h_step + h_cell / 2, hy0 + r * h_step + h_cell / 2, 18, C_INK, ha * 0.72, family="DejaVu Sans Mono")

        # Multiplication dot between H and X
        draw_text(ctx, "·", (hx0 + hw + x0_m) * 0.5, cy_main, 46, C_INK, ha * 0.85, family="DejaVu Serif")

    # Main matrix label & brackets
    lbl_m = "X  (KV Cache)" if p_rot < 0.5 else "Y = H · X  (Isotropic)"
    lbl_col = lerp_rgb(C_RED, C_GREEN, p_rot)
    draw_text(ctx, lbl_m, cx_main, y0_m - 38, 30, lbl_col, alpha, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

    ctx.set_source_rgba(C_INK[0], C_INK[1], C_INK[2], alpha * 0.65)
    ctx.set_line_width(3.2)
    for bx, sgn in ((x0_m - 18, 1), (x0_m + mat_w + 18, -1)):
        ctx.move_to(bx + sgn * 14, y0_m - 10)
        ctx.line_to(bx, y0_m - 10)
        ctx.line_to(bx, y0_m + mat_h + 10)
        ctx.line_to(bx + sgn * 14, y0_m + mat_h + 10)
        ctx.stroke()

    # Sweeping column wave for the Hadamard transform
    for r in range(8):
        for c in range(16):
            # Each column transforms smoothly left-to-right as the wave passes
            col_delay = c * 0.045 + r * 0.015
            u_cell = smootherstep((p_rot * 1.45 - col_delay) / 0.55)
            val = lerp(MAT_RAW[r, c], MAT_ROT[r, c], u_cell)
            mag = abs(val)

            # Color mapping: outliers blaze red/gold; balanced rotated values glow warm terracotta/cyan
            is_outlier = mag > 1.35
            if is_outlier:
                col = lerp_rgb(C_TERRA_HI, C_RED, clamp((mag - 1.35) / 1.4))
                fill_a = alpha * clamp(0.45 + 0.50 * (mag / 2.8))
            else:
                col = C_TERRA if val >= 0 else C_CYAN
                fill_a = alpha * clamp(0.14 + 0.52 * (mag / 1.35))

            cx_c = x0_m + c * step
            cy_c = y0_m + r * step

            # Subtle pulse on the active wave front
            wave_front = math.exp(-((p_rot * 1.45 - col_delay - 0.25) ** 2) / 0.015) * (1.0 if 0.02 < p_rot < 0.98 else 0.0)
            scale_c = 1.0 + 0.10 * wave_front

            draw_round_rect(
                ctx,
                cx_c + cell * (1 - scale_c) / 2,
                cy_c + cell * (1 - scale_c) / 2,
                cell * scale_c,
                cell * scale_c,
                7.0,
            )
            ctx.set_source_rgba(col[0], col[1], col[2], clamp(fill_a + 0.25 * wave_front))
            ctx.fill()

            # Crisp border for outliers or active wave
            if is_outlier or wave_front > 0.25:
                ctx.set_source_rgba(C_INK[0], C_INK[1], C_INK[2], alpha * (0.45 * wave_front + (0.55 if is_outlier else 0.0)))
                ctx.set_line_width(1.6)
                draw_round_rect(ctx, cx_c, cy_c, cell, cell, 7.0)
                ctx.stroke()

            # Clean numeric value inside each cell
            txt_a = alpha * (0.85 if is_outlier else 0.55)
            draw_text(ctx, f"{val:+.1f}", cx_c + cell / 2, cy_c + cell / 2, 13.5, C_INK, txt_a, family="DejaVu Sans Mono")


def render_act2_cube_vs_sphere(ctx: cairo.Context, t: float, pulse: float) -> None:
    """14.2s -> 23.6s: 3D Cube Grid wastes corners -> dissolves into glowing inscribed Sphere."""
    fade_in = smoothstep((t - T1) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T2 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T1) / (T2 - T1)

    p_dissolve = smootherstep((u - 0.30) / 0.38)
    p_sphere = smootherstep((u - 0.42) / 0.35)

    sub = "Standard grids waste bits in empty cube corners" if u < 0.48 else "Spherical geometry packs every bit inside the ball"
    draw_chapter_hud(ctx, "02", "Spherical Geometry", sub, alpha)

    yaw = 0.45 + (t - T1) * 0.48
    pitch = 0.32 + 0.08 * math.sin((t - T1) * 0.7)
    cx, cy = W * 0.5, H * 0.50
    scale = 290.0

    # 1. Draw 3D Cube wireframe (fades out as corners dissolve)
    cube_alpha = alpha * (1.0 - 0.82 * p_dissolve)
    if cube_alpha > 0.01:
        corners = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ], dtype=np.float64)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        rc = rot_3d(corners, yaw, pitch)
        sx, sy, _ = project_3d(rc, cx, cy, scale)
        for i, j in edges:
            ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], cube_alpha * 0.55)
            ctx.set_line_width(2.0)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[j], sy[j])
            ctx.stroke()

    # 2. Draw inscribed 3D Sphere emerging cleanly
    if p_sphere > 0.01:
        draw_wireframe_sphere(ctx, cx, cy, scale, yaw, pitch, C_TERRA, alpha * p_sphere, pulse=pulse, draw_points=False)

    # 3. Draw 5x5x5 cube lattice points: corners flash red & drift outward/fade, interior stays terracotta!
    rr = rot_3d(CUBE_PTS, yaw, pitch)
    order = np.argsort(rr[:, 2])
    # Push corner points slightly outward as they dissolve
    disp = np.where(CUBE_IN_SPHERE[:, None], 1.0, 1.0 + 0.45 * p_dissolve)
    rr_disp = rr * disp
    sx, sy, persp = project_3d(rr_disp, cx, cy, scale)

    for idx in order:
        inside = bool(CUBE_IN_SPHERE[idx])
        depth = clamp((rr[idx, 2] + 1.2) / 2.4)
        if inside:
            col = lerp_rgb(C_CYAN, C_TERRA_HI, p_sphere)
            a_pt = alpha * (0.28 + 0.72 * depth)
            rad = (4.2 + 3.8 * depth) * persp[idx]
            draw_glow_dot(ctx, sx[idx], sy[idx], rad, col, a_pt)
        else:
            a_pt = alpha * (1.0 - p_dissolve) * (0.25 + 0.70 * depth)
            if a_pt > 0.01:
                rad = (4.0 + 3.2 * depth) * persp[idx] * (1.0 - 0.4 * p_dissolve)
                draw_glow_dot(ctx, sx[idx], sy[idx], rad, C_RED, a_pt)

    # Side callout pills (minimal, large, clean)
    if u < 0.55:
        a_l = alpha * (1.0 - smoothstep((u - 0.35) / 0.20))
        draw_text(ctx, "Empty corners", W * 0.20, H * 0.36, 30, C_RED, a_l, align="center", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "Wasted bits", W * 0.20, H * 0.41, 22, C_MUTED, a_l, align="center")
    if p_sphere > 0.25:
        a_r = alpha * smoothstep((p_sphere - 0.25) / 0.5)
        draw_text(ctx, "Inscribed Sphere", W * 0.81, H * 0.36, 30, C_TERRA_HI, a_r, align="center", weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, "Zero wasted corners", W * 0.81, H * 0.41, 22, C_MUTED, a_r, align="center")


def render_act3_trellis_to_sphere(ctx: cairo.Context, t: float, pulse: float) -> None:
    """23.6s -> 33.0s: Open trellis bends smoothly into a closed 16-step loop -> 1:1 Sphere."""
    fade_in = smoothstep((t - T2) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T3 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T2) / (T3 - T2)

    p_bend = smootherstep((u - 0.18) / 0.32)      # 0 = open horizontal trellis, 1 = closed ring
    p_trace = smootherstep((u - 0.48) / 0.35)     # glowing path traces around loop
    p_map = smootherstep((u - 0.52) / 0.35)       # 1:1 arrow + points light up on sphere

    if u < 0.45:
        sub = "Closing a trellis into a loop enforces start = end"
    else:
        sub = "Every bounded-energy loop maps 1:1 onto a high-dimensional sphere"
    draw_chapter_hud(ctx, "03", "Closed-Loop Trellis", sub, alpha)

    # Left visual: Morphing trellis (16 steps, 3 radial state tracks)
    cx_t = lerp(W * 0.50, W * 0.31, p_bend)
    cy_t = H * 0.50
    n_steps = 16
    loop_states = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]

    def trellis_pos(step_i: int, state_j: int) -> tuple[float, float]:
        # Open horizontal coords
        ox = cx_t + (step_i - n_steps / 2.0) * 44.0
        oy = cy_t + (state_j - 1) * 62.0
        # Closed circular ring coords
        ang = math.pi / 2.0 - 2.0 * math.pi * (step_i / n_steps)
        rad = 148.0 + state_j * 42.0
        rx = cx_t + rad * math.cos(ang)
        ry = cy_t - rad * math.sin(ang)
        return lerp(ox, rx, p_bend), lerp(oy, ry, p_bend)

    # Background trellis lattice edges
    n_edges = n_steps if p_bend > 0.85 else n_steps - 1
    for k in range(n_edges):
        k_next = (k + 1) % n_steps
        for s0 in range(3):
            x0, y0 = trellis_pos(k, s0)
            for s1 in (s0, (s0 + 1) % 3):
                x1, y1 = trellis_pos(k_next, s1)
                ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.22)
                ctx.set_line_width(1.6)
                ctx.move_to(x0, y0)
                ctx.line_to(x1, y1)
                ctx.stroke()

    # Subtle guide circles once bent into ring
    if p_bend > 0.5:
        a_ring = alpha * smoothstep((p_bend - 0.5) / 0.5) * 0.16
        for s in range(3):
            ctx.set_source_rgba(C_INK[0], C_INK[1], C_INK[2], a_ring)
            ctx.set_line_width(1.2)
            ctx.arc(cx_t, cy_t, 148.0 + s * 42.0, 0, 2 * math.pi)
            ctx.stroke()

    # Active terracotta path tracing around the closed loop
    active_edges = p_trace * n_steps if p_bend > 0.7 else 0.0
    for k in range(n_steps):
        k_next = (k + 1) % n_steps
        x0, y0 = trellis_pos(k, loop_states[k])
        x1, y1 = trellis_pos(k_next, loop_states[k_next])
        seg_p = clamp(active_edges - k)
        if seg_p > 0.01:
            xm = lerp(x0, x1, seg_p)
            ym = lerp(y0, y1, seg_p)
            draw_glow_line(ctx, x0, y0, xm, ym, C_TERRA, 4.8, alpha)

    # Nodes along the loop
    for k in range(n_steps):
        x, y = trellis_pos(k, loop_states[k])
        lit = active_edges >= k - 0.1
        if k == 0:
            col = C_GREEN if p_bend > 0.85 else C_RED
            draw_glow_dot(ctx, x, y, 10.5 if p_bend > 0.85 else 8.0, col, alpha)
        elif lit:
            draw_glow_dot(ctx, x, y, 7.2, C_TERRA_HI, alpha)
        else:
            ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.55)
            ctx.arc(x, y, 4.5, 0, 2 * math.pi)
            ctx.fill()

    # Label under trellis
    lbl_t = "Open Trellis" if p_bend < 0.75 else "Closed Loop  (start = end)"
    col_t = C_MUTED if p_bend < 0.75 else C_GREEN
    draw_text(ctx, lbl_t, cx_t, cy_t + 285, 26, col_t, alpha, align="center", weight=cairo.FONT_WEIGHT_BOLD)

    # Center 1:1 glowing arrow + Right 3D Sphere
    if p_map > 0.01:
        draw_arrow(ctx, W * 0.475, cy_t, W * 0.565, cy_t, C_TERRA_HI, width=5.0, head=20.0, alpha=alpha * p_map)
        draw_text(ctx, "1 : 1", W * 0.520, cy_t - 34, 30, C_TERRA_HI, alpha * p_map, align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)

        cx_s, cy_s, sc_s = W * 0.735, cy_t, 235.0
        yaw = 0.6 + (t - T2) * 0.55
        pitch = 0.28
        draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha * p_map, pulse=pulse, draw_points=True)

        # Highlight one mapped codeword point pulsing brightly on the sphere
        pt = rot_3d(np.array([[0.62, 0.54, 0.57]]), yaw, pitch)
        px, py, _ = project_3d(pt, cx_s, cy_s, sc_s)
        draw_glow_dot(ctx, float(px[0]), float(py[0]), 11.0 + 3.0 * pulse, C_GREEN, alpha * p_map)
        draw_text(ctx, "High-D Sphere", cx_s, cy_s + 285, 26, C_TERRA_HI, alpha * p_map, align="center", weight=cairo.FONT_WEIGHT_BOLD)


def render_act4_exact_scale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """33.0s -> 42.4s: Closed-form scale snaps quantized key vector onto exact norm shell."""
    fade_in = smoothstep((t - T3) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T4 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T3) / (T4 - T3)

    p_snap = smootherstep((u - 0.36) / 0.30)
    snapped = p_snap > 0.96

    if not snapped:
        sub = "Rounding shrinks key lengths and distorts long-context attention"
    else:
        sub = "One exact closed-form scale restores 0.000 length error on 99% of keys"
    draw_chapter_hud(ctx, "04", "Exact Key Length", sub, alpha)

    cx, cy = W * 0.50, H * 0.50
    r_target = 270.0
    r_init = 175.0
    r_cur = lerp(r_init, r_target, p_snap)
    ang = -0.58  # upper-right crisp angle

    # Faint translucent 3D sphere background
    draw_wireframe_sphere(ctx, cx, cy, r_target * 0.97, 0.4 + (t - T3) * 0.25, 0.25, C_CYAN, alpha * 0.32, pulse=pulse, draw_points=False, n_lat=3, n_lon=6)

    # Target exact-norm dashed circle
    shell_col = lerp_rgb(C_MUTED, C_GREEN, smootherstep((p_snap - 0.85) / 0.15))
    ctx.save()
    ctx.set_dash([14.0, 10.0])
    ctx.set_source_rgba(shell_col[0], shell_col[1], shell_col[2], alpha * (0.65 + 0.35 * p_snap))
    ctx.set_line_width(3.6 if snapped else 2.6)
    ctx.arc(cx, cy, r_target, 0, 2 * math.pi)
    ctx.stroke()
    ctx.restore()

    # Shockwave ring right when the vector locks onto the exact radius!
    if p_snap > 0.90:
        ring_p = clamp((u - 0.64) / 0.22)
        if 0.0 < ring_p < 1.0:
            ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * (1.0 - ring_p) * 0.65)
            ctx.set_line_width(4.0 * (1.0 - ring_p))
            ctx.arc(cx, cy, r_target + 65.0 * ring_p, 0, 2 * math.pi)
            ctx.stroke()

    # Radial error gap segment (before snap)
    vx = cx + r_cur * math.cos(ang)
    vy = cy + r_cur * math.sin(ang)
    tx = cx + r_target * math.cos(ang)
    ty = cy + r_target * math.sin(ang)

    if p_snap < 0.95:
        ctx.save()
        ctx.set_dash([6.0, 6.0])
        ctx.set_source_rgba(C_RED[0], C_RED[1], C_RED[2], alpha * (1.0 - p_snap) * 0.9)
        ctx.set_line_width(3.2)
        ctx.move_to(vx, vy)
        ctx.line_to(tx, ty)
        ctx.stroke()
        ctx.restore()
        draw_text(ctx, "length drift", (vx + tx) * 0.5 + 82, (vy + ty) * 0.5 + 12, 24, C_RED, alpha * (1.0 - p_snap), align="left", weight=cairo.FONT_WEIGHT_BOLD)

    # Origin & glowing quantized vector
    v_col = lerp_rgb(C_TERRA_HI, C_GREEN, smootherstep((p_snap - 0.80) / 0.20))
    draw_arrow(ctx, cx, cy, vx, vy, v_col, width=6.5, head=24.0, alpha=alpha)
    draw_glow_dot(ctx, cx, cy, 8.0, C_INK, alpha)
    draw_glow_dot(ctx, vx, vy, 10.5, v_col, alpha)

    # Target ring marker on exact circumference
    ctx.set_source_rgba(C_GREEN[0], C_GREEN[1], C_GREEN[2], alpha * 0.9)
    ctx.set_line_width(3.2)
    ctx.arc(tx, ty, 15.0, 0, 2 * math.pi)
    ctx.stroke()

    # Clean math callout on the left
    draw_text(ctx, "|| k̂ ||  =  || k ||", W * 0.21, H * 0.45, 36, C_GREEN if snapped else C_INK, alpha * (0.45 + 0.55 * p_snap), align="center", family="DejaVu Serif", weight=cairo.FONT_WEIGHT_BOLD)
    err_val = lerp(0.351, 0.000, p_snap)
    draw_text(ctx, f"norm error: {err_val:.3f}", W * 0.21, H * 0.52, 24, C_GREEN if snapped else C_TERRA_HI, alpha, align="center", family="DejaVu Sans Mono", weight=cairo.FONT_WEIGHT_BOLD)


def render_act5_fused_attention(ctx: cairo.Context, t: float, pulse: float) -> None:
    """42.4s -> 51.85s: Compact bitstreams unpack on the fly inside fused register attention."""
    fade_in = smoothstep((t - T4) / 0.8)
    fade_out = 1.0 - smoothstep((t - (T5 - 0.8)) / 0.8)
    alpha = fade_in * fade_out
    u = (t - T4) / (T5 - T4)

    sub = "Packed caches unpack straight inside GPU registers, with zero extra memory trips"
    draw_chapter_hud(ctx, "05", "Fused Attention", sub, alpha)

    cy = H * 0.50
    bh = 210.0
    by = cy - bh / 2.0

    # Three sleek architectural glass modules
    boxes = [
        (170.0, 380.0, "Packed KV", "Compressed in HBM", C_TERRA),
        (720.0, 480.0, "Unpack + Attention", "Fused inside registers", C_CYAN),
        (1370.0, 380.0, "Output", "Ready in one pass", C_GREEN),
    ]

    for bx, bw, title, cap, col in boxes:
        draw_round_rect(ctx, bx, by, bw, bh, 22.0)
        ctx.set_source_rgba(col[0], col[1], col[2], alpha * (0.10 + 0.04 * pulse))
        ctx.fill()
        draw_round_rect(ctx, bx, by, bw, bh, 22.0)
        ctx.set_source_rgba(col[0], col[1], col[2], alpha * 0.82)
        ctx.set_line_width(3.0)
        ctx.stroke()
        draw_text(ctx, title, bx + bw / 2, cy - 22, 34, C_INK, alpha, weight=cairo.FONT_WEIGHT_BOLD)
        draw_text(ctx, cap, bx + bw / 2, cy + 32, 22, C_MUTED, alpha)

    # Arrows connecting modules
    draw_arrow(ctx, 565.0, cy, 705.0, cy, C_TERRA_HI, width=5.0, head=20.0, alpha=alpha)
    draw_arrow(ctx, 1215.0, cy, 1355.0, cy, C_GREEN, width=5.0, head=20.0, alpha=alpha)

    # Multi-lane luminous bit packets streaming along clean rails BELOW the boxes
    for lane_i, y_off in enumerate((-24.0, 0.0, 24.0)):
        yr = by + bh + 68.0 + y_off
        ctx.set_source_rgba(C_MUTED[0], C_MUTED[1], C_MUTED[2], alpha * 0.18)
        ctx.set_line_width(2.0)
        ctx.move_to(260.0, yr)
        ctx.line_to(1660.0, yr)
        ctx.stroke()

        # 3 continuous packets per lane
        for p_i in range(3):
            prog = (u * 2.1 + p_i / 3.0 + lane_i * 0.11) % 1.0
            px = lerp(260.0, 1660.0, prog)
            if prog < 0.35:
                pcol = C_TERRA_HI
            elif prog < 0.72:
                pcol = C_CYAN
            else:
                pcol = C_GREEN
            # Glowing streak tail
            tx = max(260.0, px - 68.0)
            draw_glow_line(ctx, tx, yr, px, yr, pcol, 3.6, alpha * 0.85)
            draw_glow_dot(ctx, px, yr, 6.0, pcol, alpha)


def render_act6_finale(ctx: cairo.Context, t: float, pulse: float) -> None:
    """51.85s -> 60.0s: Rotating 3D sphere blooms alongside the clean STCQuant title card."""
    fade_in = smoothstep((t - T5) / 1.1)
    fade_out = 1.0 - smoothstep((t - 58.2) / 1.8)
    alpha = fade_in * fade_out

    # Right: Majestic rotating 3D sphere
    cx_s, cy_s, sc_s = W * 0.71, H * 0.50, 290.0
    yaw = 0.3 + (t - T5) * 0.42
    pitch = 0.25 + 0.06 * math.sin((t - T5) * 0.6)
    draw_wireframe_sphere(ctx, cx_s, cy_s, sc_s, yaw, pitch, C_TERRA, alpha, pulse=pulse, draw_points=True, n_lat=7, n_lon=10)

    # Left: Crisp 3b1b / OhRats editorial lockup
    x_l = 160.0
    # Accent bar
    ctx.set_source_rgba(C_TERRA[0], C_TERRA[1], C_TERRA[2], alpha)
    draw_round_rect(ctx, x_l, H * 0.33, 96.0, 10.0, 5.0)
    ctx.fill()

    draw_text(ctx, "STCQuant", x_l, H * 0.44, 112, C_INK, alpha, align="left", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
    a_sub = alpha * smoothstep((t - (T5 + 0.6)) / 0.8)
    draw_text(ctx, "A sphere built from integers.", x_l, H * 0.545, 42, C_TERRA_HI, a_sub, align="left", family="Fira Sans", weight=cairo.FONT_WEIGHT_BOLD)
    a_url = alpha * smoothstep((t - (T5 + 1.3)) / 0.8)
    draw_text(ctx, "stcquant.ohrats.party", x_l, H * 0.66, 30, C_MUTED, a_url, align="left", family="DejaVu Sans Mono")


def render_frame_bytes(frame_idx: int) -> bytes:
    t = frame_idx / FPS
    pulse = float(ENV_60HZ[frame_idx])

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)

    draw_bg(ctx, t, pulse)

    if t < T1:
        render_act1_matrix(ctx, t, pulse)
    elif t < T2:
        render_act2_cube_vs_sphere(ctx, t, pulse)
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

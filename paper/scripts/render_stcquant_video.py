#!/usr/bin/env python3
"""STCQuant 60 s thread video (v3): hook-first, dark, kinetic, beat-synced.

Usage:
  render_stcquant_video.py --draft            960x540 @ 24 fps  (fast iteration)
  render_stcquant_video.py --final            1920x1080 @ 60 fps
  render_stcquant_video.py --stills 1,5,9.5   dump PNG stills (draft size) to a folder

Data: norm-error histograms come from benchmarks/results/kvarn_fig1b_norm_hist_3090.json.
The 5.3x / 1.16x / 0.48x figures are the ones already quoted in the X thread graphics.
No middle dots, em dashes or emojis anywhere.
"""

from __future__ import annotations

import argparse
import json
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
WORK = Path("/tmp/claude-1000/s/285722093922/scratchpad")
AUDIO_WAV = WORK / "stcquant_v3.wav"
TEX_DIR = WORK / "tex_v3"
HIST_JSON = ROOT / "benchmarks" / "results" / "kvarn_fig1b_norm_hist_3090.json"
OUT_FINAL = ROOT / "paper" / "social" / "05_stcquant_60s.mp4"
OUT_DRAFT = WORK / "draft.mp4"

LW, LH = 1920, 1080          # logical canvas; everything is authored at this size
W, H, FPS, S = 960, 540, 24, 0.5
DURATION = 60.0
SAFE_K = 0.9

# scene boundaries (all on 2 s bars at 120 bpm)
B = [0.0, 6.0, 13.0, 21.0, 39.0, 46.0, 54.0, 60.0]
TS = [1.0, 8 / 7, 10 / 8, 1.0, 10 / 7, 10 / 8, 8 / 6]
RACE_S, RACE_T0 = 1.8, 3.2   # race starts at this local time; FP16 lane takes RACE_T0 s   # per-scene time compression of the older scene code
BEAT = 0.5

# OhRats brand (ui/css/tokens.css, LIGHT theme): warm bone canvas, ink text, espresso hairlines, terracotta accent
BG = (0.937, 0.929, 0.898)        # --or-bg #efede5
SURFACE = (1.0, 1.0, 1.0)         # --or-surface #ffffff
INK = (0.102, 0.102, 0.106)       # --or-text #1a1a1b
IVORY = INK                        # secondary highlight = ink on the light canvas
MUTED = (0.349, 0.333, 0.314)     # --or-text-muted #595550
ESPRESSO = (0.388, 0.286, 0.212)  # --or-border #634936
GRID = (0.878, 0.863, 0.827)      # --or-grid rgba(99,73,54,.1) composited on bone
ORANGE = (0.788, 0.357, 0.169)    # --or-accent #c95b2b
CYAN = INK
GREEN = INK
RED = (0.69, 0.20, 0.17)          # problem marker (muted brick, semantic only)
GOLD = (0.70, 0.45, 0.12)
DIM = GRID
HEX = {"ink": "#1a1a1b", "orange": "#c95b2b", "cyan": "#1a1a1b", "green": "#1a1a1b", "red": "#b0332b", "gold": "#b3731e"}

TEX: dict[str, cairo.ImageSurface] = {}
LOGO = None
LOGO_SVG = ROOT.parent / "ui" / "images" / "logo.svg"
MAT_RAW = np.zeros((8, 16))
MAT_ROT = np.zeros((8, 16))
H_MAT = np.zeros((8, 8))
FIB = np.zeros((1, 3))
HIST: dict = {}
ENC: dict = {}
HIST_US = tuple(json.loads((Path(__file__).resolve().parents[2] / "benchmarks" / "results" / "flashdecode_vs_kvarn_3090.json").read_text())["gqa4_flashdecode"]["32k"][k] for k in ("fp16_sdpa_us", "kvarn_2b_e2e_us", "stc_2sym_wt_46B_us"))   # us at 32K
SUB = np.array([[-3.5, -1.5, 0.5, 2.5], [-2.5, -0.5, 1.5, 3.5]])   # level subsets for state 0 / state 1

LOOP_STATES = [1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 1, 2, 1, 0, 1]
LOOP_MAGS = [0, 1, 2, 0, 1, 0, 1, 2, 0, 1, 0, 1, 1, 0, 1, 0]
LOOP_SIGNS = [1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1]
LOOP_COORDS = [s * (m + 0.5) for s, m in zip(LOOP_SIGNS, LOOP_MAGS)]
LOOP_TRI = [m * (m + 1) // 2 for m in LOOP_MAGS]
LOOP_KMAX = 16


# ----------------------------------------------------------------------------- math helpers
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_rgb(c0, c1, t):
    t = clamp(t)
    return (lerp(c0[0], c1[0], t), lerp(c0[1], c1[1], t), lerp(c0[2], c1[2], t))


def eio(t):
    t = clamp(t)
    return t * t * t * (t * (t * 6 - 15) + 10)


def eo3(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def eoexp(t):
    t = clamp(t)
    return 1.0 if t >= 1 else 1 - 2 ** (-10 * t)


def eoback(t, k=1.9):
    """Plain ease (fades only, no overshoot, so nothing pops or scales)."""
    return eio(t)


def sylvester(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


# ----------------------------------------------------------------------------- audio
SONG_WAV = Path("/tmp/stcquant_song_60s.wav")


def build_audio() -> None:
    """Music bed: the supplied 60 s track. On top: quiet tactile sound effects locked to the visuals
    (taps, soft low thumps, filtered-air sweeps, soft timpani on scene cuts). No drum kit, no sidechain, no pitched pop bells."""
    from scipy import signal as sg
    if not SONG_WAV.exists():
        raise SystemExit(f"missing music bed: {SONG_WAV}")
    sr = 44100
    n = int(DURATION * sr)
    rng = np.random.default_rng(7)
    fx = np.zeros((2, n))

    def tt(d):
        return np.arange(int(d * sr)) / sr

    def add(t0, sig, gain=1.0, pan=0.0):
        i0 = int(round(t0 * sr))
        if i0 < 0 or i0 >= n:
            return
        seg = sig[: n - i0] * gain
        gl, gr = math.cos((pan + 1) * math.pi / 4) * 1.414, math.sin((pan + 1) * math.pi / 4) * 1.414
        fx[0, i0:i0 + len(seg)] += seg * gl
        fx[1, i0:i0 + len(seg)] += seg * gr

    def lp(x, fc):
        return sg.sosfilt(sg.butter(2, fc, "low", fs=sr, output="sos"), x)

    def hp(x, fc):
        return sg.sosfilt(sg.butter(2, fc, "high", fs=sr, output="sos"), x)

    def edges(x, a=0.004, r=0.02):
        x = x.copy()
        na, nr = int(a * sr), int(r * sr)
        if na > 0:
            x[:na] *= np.linspace(0, 1, na)
        if nr > 0 and len(x) > nr:
            x[-nr:] *= np.linspace(1, 0, nr)
        return x

    def tap(f=1100.0):
        t = tt(0.07)
        return edges(lp(np.sin(2 * np.pi * f * t) * np.exp(-t * 80), 3200) * 0.5, 0.001, 0.01)

    def thump(f=70.0):
        t = tt(0.45)
        ph = 2 * np.pi * np.cumsum(f + 35 * np.exp(-t * 30)) / sr
        return edges(np.sin(ph) * np.exp(-t * 8) * 0.6, 0.003, 0.06)

    def timp(d=1.6, f=55.0):
        t = tt(d)
        ph = 2 * np.pi * np.cumsum(f + 40 * np.exp(-t * 18)) / sr
        x = np.sin(ph) * np.exp(-t * 3.0) + 0.2 * lp(rng.standard_normal(len(t)), 300) * np.exp(-t * 14)
        return edges(x * 0.7, 0.004, 0.15)

    def air(d, f0, f1, ramp=True):
        x = rng.standard_normal(int(d * sr))
        out = np.zeros(len(x))
        ch = 1024
        nch = max(1, len(x) // ch)
        zi = None
        for k in range(nch + 1):
            seg = x[k * ch:(k + 1) * ch]
            if len(seg) == 0:
                break
            sos = sg.butter(2, min(f0 * (f1 / f0) ** (k / nch), 4200), "low", fs=sr, output="sos")
            if zi is None:
                zi = np.zeros((sos.shape[0], 2))
            y, zi = sg.sosfilt(sos, seg, zi=zi)
            out[k * ch:k * ch + len(y)] = y
        t = np.linspace(0, 1, len(out))
        env = t ** 2.0 if ramp else np.sin(np.pi * t) ** 1.8
        return edges(hp(out, 120) * env * 0.5, 0.02, 0.05)

    def glide(f0, f1, d):
        t = tt(d)
        f = f0 * (f1 / f0) ** (t / d)
        return edges(lp(np.sin(2 * np.pi * np.cumsum(f) / sr), 2200) * np.sin(np.pi * t / d) ** 1.5 * 0.25, 0.02, 0.06)

    # ---------------- hook (0-6 s)
    add(0.45, glide(260, 900, 1.2), 0.5, -0.2)
    for tp, f in ((1.25, 70), (1.4, 66), (1.55, 62)):
        add(tp, thump(f), 0.45)
    add(1.95, tap(1300), 0.7)
    add(2.4, timp(1.6, 58), 0.45)                    # STCQuant lands on the limit
    add(2.4, tap(1700), 0.5, -0.3)
    add(2.7, tap(2100), 0.5, 0.3)
    add(3.7, air(1.1, 300, 3500), 0.6)
    add(4.8, timp(2.2, 50), 0.8)                     # "How?"
    # ---------------- cuts
    for bnd in B[1:7]:
        add(bnd - 0.9, air(0.9, 300, 3500), 0.55)
        add(bnd, timp(1.8, 52), 0.55)
    # rotate: chips, butterfly stages, ripple
    for k_ in range(8):
        add(B[1] + 0.3 + k_ * 0.07, tap(900 + 70 * k_), 0.3)
    for k_, t_ in enumerate((3.6, 4.2, 4.8)):
        add(B[1] + t_ / TS[1], thump(64 + 8 * k_), 0.45)
        add(B[1] + (t_ + 0.3) / TS[1], tap(1000 + 250 * k_), 0.35)
    for k_ in range(10):
        add(B[1] + (6.0 + 0.14 * k_) / TS[1], tap(900 + 110 * k_), 0.3, -0.7 + 0.15 * k_)
    # cube
    add(B[2] + 1.2 / TS[2], glide(170, 1200, 3.7), 0.5)
    add(B[2] + 6.2 / TS[2], tap(1500), 0.5)
    add(B[2] + 7.6 / TS[2], tap(1900), 0.5)
    # encode: one ruler, its gaps, the shifted ruler, the cascade
    e0 = B[3]
    mb = lambda X: 9.4 + (X - 8.0) * 0.86      # trellis phases are time-compressed in the scene
    for t_ in range(8):
        add(e0 + 0.15 + t_ * 0.06, tap(1000 + 60 * t_), 0.25)
    for k_ in range(4):
        add(e0 + 0.7 + k_ * 0.1, tap(700 + 140 * k_), 0.3)
    for k_ in range(3):
        add(e0 + 1.2 + k_ * 0.12, thump(70 - 4 * k_), 0.3)       # gaps light up
    add(e0 + 3.1, thump(60), 0.5)                                # -0.6 falls in a gap
    add(e0 + 3.9, glide(300, 900, 0.8), 0.45)                    # second ruler slides in
    for k_ in range(4):
        add(e0 + 4.4 + k_ * 0.07, tap(1100 + 90 * k_), 0.25)
    for ts_, sp_, f_ in ((5.4, 1.3, 880), (6.3, 1.3, 990)):
        add(e0 + ts_ + 0.5 / sp_, tap(1500), 0.4)
        add(e0 + ts_ + 0.8 / sp_, tap(f_), 0.45)
        add(e0 + ts_ + 1.2 / sp_, thump(75), 0.3)
    for k_ in range(6):
        add(e0 + 7.3 + 0.3 * k_ + 0.2, tap(1000 + 90 * k_), 0.35, -0.4 + 0.16 * k_)
    for t_ in range(8):
        add(e0 + mb(8.7 + 0.22 * t_), tap(900 + 90 * t_), 0.35, -0.6 + 0.17 * t_)      # prune sweep
        add(e0 + mb(8.9 + 0.22 * t_), thump(70), 0.2)
    for t_ in range(8):
        add(e0 + mb(10.9 + 0.1 * t_), tap(1200 + 70 * t_), 0.3, -0.5 + 0.14 * t_)    # winning path locks
    add(e0 + mb(11.8), timp(1.2, 55), 0.4)
    for k_ in range(8):
        add(e0 + mb(14.4 + 0.16 * k_), tap(900 + 90 * k_), 0.35)                       # loop emits coordinates
    add(e0 + mb(15.7), glide(300, 1000, 0.9), 0.4)
    for k_ in range(24):
        add(e0 + mb(15.9 + 0.05 * k_), tap(rng.uniform(900, 2200)), 0.18, rng.uniform(-0.7, 0.7))   # sphere fills
    add(e0 + mb(16.0), timp(1.4, 55), 0.45)
    # scale scene
    for loc, f in ((0.9, 58), (2.0, 62), (3.4, 68)):
        add(B[4] + loc / TS[4], thump(f), 0.45)
    add(B[4] + 5.4 / TS[4], tap(1500), 0.5)
    add(B[4] + 7.0 / TS[4], tap(1900), 0.5)
    # race
    us = HIST_US
    lt_fin = {k: RACE_S + RACE_T0 * v / us[0] for k, v in (("fp16", us[0]), ("others", us[1]), ("stc", us[2]))}
    add(B[5] + RACE_S / TS[5], air(1.2, 300, 3500, False), 0.55)
    add(B[5] + lt_fin["stc"] / TS[5], timp(1.6, 58), 0.6)
    add(B[5] + lt_fin["fp16"] / TS[5], tap(900), 0.6)
    add(B[5] + lt_fin["others"] / TS[5], thump(55), 0.5)
    # ending card: three quiet touches only
    g0, T6 = B[6], TS[6]
    add(g0 + 1.2 / T6, tap(1500), 0.4)
    add(g0 + 3.4 / T6, tap(1900), 0.4)
    add(g0 + 4.4 / T6, tap(2300), 0.4)

    # ---------------- mix: song bed + effects with a short warm room; gentle master
    from scipy.signal import resample_poly
    sr0, song = wavfile.read(SONG_WAV)
    song = song.astype(np.float64) / 32768.0
    if song.ndim == 1:
        song = np.stack([song, song], axis=1)
    g = math.gcd(sr, sr0)
    song = np.stack([resample_poly(song[:, c], sr // g, sr0 // g) for c in range(2)])
    bed = np.zeros((2, n))
    bed[:, : min(n, song.shape[1])] = song[:, :n]
    irn = int(1.6 * sr)
    t_ir = np.arange(irn) / sr
    wet = np.zeros((2, n))
    for ch in range(2):
        ir = lp(rng.standard_normal(irn), 3600) * np.exp(-t_ir * 3.2) * np.minimum(1, t_ir * 30)
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        wet[ch] = sg.fftconvolve(fx[ch], ir)[:n]
    tt_n = np.arange(n) / sr
    bed *= np.minimum(1.0, tt_n / 0.8)[None]
    mix = bed * 1.0 + (fx + 0.5 * wet) * 0.9
    mix = np.tanh(mix * 0.9)
    mix *= (np.minimum(1.0, (DURATION - tt_n) / 2.4) ** 1.5)[None]
    mix = mix / np.abs(mix).max() * 0.9
    WORK.mkdir(parents=True, exist_ok=True)
    wavfile.write(AUDIO_WAV, sr, (mix.T * 32767).astype(np.int16))


# ----------------------------------------------------------------------------- setup
def render_tex() -> None:
    if not (WORK / "logo.png").exists():
        subprocess.run(["rsvg-convert", "-w", "512", str(LOGO_SVG), "-o", str(WORK / "logo.png")], check=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "cm"
    specs = {
        "cons": (r"$\|Hx\| = \|x\| \qquad \langle Hq, Hk\rangle = \langle q, k\rangle$", 30, "ink"),
        "sol": (r"$s^{*} = \dfrac{\langle k, c\rangle + \mu \|k\|\|c\|}{(1+\mu)\|c\|^{2}}$", 34, "orange"),
        "bij": (r"$\sum_{t} \mathrm{tri}(m_t) \leq K \;\Longleftrightarrow\; \|c\|^{2} \leq R^{2}$", 30, "ink"),
    }
    for name, (expr, fs, col) in specs.items():
        fig = plt.figure(figsize=(9, 1.8), dpi=200)
        fig.patch.set_alpha(0)
        fig.text(0.5, 0.5, expr, ha="center", va="center", fontsize=fs, color=HEX[col])
        fig.savefig(TEX_DIR / f"{name}.png", transparent=True, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def path_levels(bits: np.ndarray) -> np.ndarray:
    """bits: (..., 8) ints in 0..3. Tail-biting rule: state_0 = last bit-pair parity, state_{t+1} = b_t & 1."""
    st = np.concatenate([bits[..., 7:8] & 1, bits[..., :7] & 1], axis=-1)
    return SUB[st, bits]


def build_enc() -> dict:
    """Toy 2-state tail-biting trellis code, 2 bits per number, 8 numbers = 16 bits = 65,536 codewords."""
    idx = np.arange(65536)
    allb = np.stack([(idx >> (2 * t)) & 3 for t in range(8)], axis=1)
    lv = path_levels(allb)
    rng = np.random.default_rng(5)
    best = None
    for _ in range(400):
        x = np.round(rng.uniform(-3.2, 3.2, 8), 1)
        err = ((lv - x) ** 2).sum(1)
        sc = (np.abs(x[:, None] - np.array([-3.0, -1.0, 1.0, 3.0])[None]).min(1) ** 2).sum()
        r = sc / err.min()
        if best is None or r > best[0]:
            best = (r, x, err, sc)
    _, x, err, sc = best
    perm = np.random.default_rng(11).permutation(65536)
    k = int(np.argmin(err))
    return {"x": x, "err": err, "perm": perm, "premin": np.minimum.accumulate(err[perm]), "allb": allb,
            "best": allb[k], "best_err": float(err[k]), "scalar_err": float(sc), "best_lv": lv[k]}


def init_globals() -> None:
    global LOGO, TEX, MAT_RAW, MAT_ROT, H_MAT, FIB, HIST, ENC
    rng = np.random.default_rng(42)
    raw = rng.normal(0, 0.3, size=(8, 16))
    raw[3, :] = np.where(rng.random(16) < 0.5, -1.0, 1.0) * rng.uniform(6.4, 7.8, 16)   # one massive outlier channel
    H_MAT = sylvester(8)
    MAT_RAW = raw
    MAT_ROT = H_MAT @ raw
    n = 220
    idx = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * idx / n)
    th = math.pi * (1 + math.sqrt(5)) * idx
    FIB = np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1)
    LOGO = cairo.ImageSurface.create_from_png(str(WORK / "logo.png"))
    TEX = {p.stem: cairo.ImageSurface.create_from_png(str(p)) for p in TEX_DIR.glob("*.png")}
    ENC = build_enc()
    d = json.loads(HIST_JSON.read_text())
    edges = np.array(d["bin_edges"])
    HIST = {"centers": 0.5 * (edges[:-1] + edges[1:]), "n": d["n_key_vectors"], "exact": d["affine_exact_root_pct"]}
    for k in ("kivi_2b", "kvarn_2b", "stcquant_exact_2b_aff"):
        HIST[k] = np.array(d["methods"][k]["hist_counts"], dtype=float)
    HIST["kvarn_mean"] = d["methods"]["kvarn_2b"]["mean_abs_norm_err"]
    HIST["kivi_mean"] = d["methods"]["kivi_2b"]["mean_abs_norm_err"]
    kj = json.loads((ROOT / "benchmarks" / "results" / "kvarn_vs_stcquant_3090.json").read_text())["synthetic"]["isotropic_N0I"]
    db = lambda mse, r: 10 * math.log10(mse / 4.0 ** -r)
    HIST["gap_stc"] = {"K": db(0.06533, 2), "V": db(0.06530, 2)}   # exact S=64 on 8,192 real Qwen3-4B-Instruct-2507 K and V vectors
    HIST["gap_base"] = {"KIVI": db(kj["kivi_2b_2.30bpe"]["nmse"], 2), "QuaRot": db(kj["quarot_2b_2.30bpe"]["nmse"], 2), "KVarN": db(kj["kvarn_2b_2.25bpe"]["nmse"], 2)}
    nA = 150
    rs = np.random.default_rng(21)
    HIST["ang"] = 2 * np.pi * (np.arange(nA) + rs.uniform(-0.3, 0.3, nA)) / nA
    for key in ("kivi_2b", "kvarn_2b", "stcquant_exact_2b_aff"):
        c = np.cumsum(HIST[key]) / HIST[key].sum()
        dev = np.interp(rs.random(nA), c, HIST["centers"])
        if key.startswith("stc"):
            dev = np.where(np.abs(dev) < 0.3, 0.0, dev)
        HIST["dev_" + key] = dev
    HIST["stc_mean"] = d["methods"]["stcquant_exact_2b_aff"]["mean_abs_norm_err"]


# ----------------------------------------------------------------------------- drawing primitives
def rgba(ctx, c, a=1.0):
    ctx.set_source_rgba(c[0], c[1], c[2], clamp(a))


def text(ctx, s, x, y, size, col=INK, a=1.0, align="center", mono=False, bold=True, sc=1.0):
    if a <= 0.004 or sc <= 0.01:
        return
    ctx.select_font_face("MesloLGS Nerd Font Mono" if mono else "Inter", cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    ox = {"center": -(ext.width / 2 + ext.x_bearing), "left": -ext.x_bearing, "right": -(ext.width + ext.x_bearing)}[align]
    ctx.save()
    ctx.translate(x, y + size * 0.35)
    ctx.scale(sc, sc)
    rgba(ctx, col, a)
    ctx.move_to(ox, 0)
    ctx.show_text(s)
    ctx.restore()


def text_w(ctx, s, size, mono=False):
    ctx.select_font_face("MesloLGS Nerd Font Mono" if mono else "Inter", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(size)
    return ctx.text_extents(s).x_advance


def headline(ctx, words, lt, y=120, size=84, t_in=0.0, t_out=1e9, stagger=0.08):
    """Kinetic headline: words spring in one by one. words = [(str, color)]."""
    sp = size * 0.30
    ws = [text_w(ctx, w, size) for w, _ in words]
    tot = sum(ws) + sp * (len(words) - 1)
    if tot > 1700:
        size *= 1700 / tot
        sp = size * 0.30
        ws = [text_w(ctx, w, size) for w, _ in words]
    x = LW / 2 - (sum(ws) + sp * (len(ws) - 1)) / 2
    out = 1 - eio((lt - t_out) / 0.25)
    for (w, c), wd in zip(words, ws):
        i = words.index((w, c))
        p = eoback((lt - t_in - i * stagger) / 0.38)
        if p > 0.01 and out > 0.01:
            text(ctx, w, x + wd / 2, y, size, c, clamp(p) * out)
        x += wd + sp


def glow_dot(ctx, x, y, r, col, a=1.0):
    for k, f in ((3.2, 0.07), (2.2, 0.12), (1.5, 0.22)):
        rgba(ctx, col, a * f)
        ctx.arc(x, y, r * k, 0, 2 * math.pi)
        ctx.fill()
    rgba(ctx, col, a)
    ctx.arc(x, y, r, 0, 2 * math.pi)
    ctx.fill()


def glow_line(ctx, x0, y0, x1, y1, col, w, a=1.0):
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for k, f in ((4.0, 0.06), (2.5, 0.12)):
        rgba(ctx, col, a * f)
        ctx.set_line_width(w * k)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.stroke()
    rgba(ctx, col, a)
    ctx.set_line_width(w)
    ctx.move_to(x0, y0)
    ctx.line_to(x1, y1)
    ctx.stroke()


def rrect(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def arrow(ctx, x0, y0, x1, y1, col, w=6, head=24, a=1.0):
    ang = math.atan2(y1 - y0, x1 - x0)
    glow_line(ctx, x0, y0, x1 - head * 0.8 * math.cos(ang), y1 - head * 0.8 * math.sin(ang), col, w, a)
    rgba(ctx, col, a)
    ctx.move_to(x1, y1)
    ctx.line_to(x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    ctx.line_to(x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    ctx.close_path()
    ctx.fill()


def tex(ctx, name, cx, cy, scale=0.7, a=1.0):
    if a <= 0.004:
        return
    s = TEX[name]
    ctx.save()
    ctx.translate(cx - s.get_width() * scale / 2, cy - s.get_height() * scale / 2)
    ctx.scale(scale, scale)
    ctx.set_source_surface(s, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_BEST)
    ctx.paint_with_alpha(clamp(a))
    ctx.restore()


def rot3(p, yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x = p[..., 0] * cy + p[..., 2] * sy
    z = -p[..., 0] * sy + p[..., 2] * cy
    y = p[..., 1] * cp - z * sp
    z2 = p[..., 1] * sp + z * cp
    return np.stack([x, y, z2], -1)


def proj(p, cx, cy, sc, cam=4.6):
    per = cam / (cam - p[..., 2])
    return cx + p[..., 0] * sc * per, cy - p[..., 1] * sc * per, per


def sphere(ctx, cx, cy, sc, yaw, pitch, col, a, points=True, n_lat=5, n_lon=8, lit=None):
    """Wireframe sphere. lit = number of Fibonacci points highlighted in GREEN (landing codewords)."""
    if a <= 0.004:
        return
    g = cairo.RadialGradient(cx - sc * 0.3, cy - sc * 0.3, sc * 0.05, cx, cy, sc * 1.05)
    g.add_color_stop_rgba(0, col[0], col[1], col[2], a * 0.30)
    g.add_color_stop_rgba(1, col[0], col[1], col[2], a * 0.04)
    ctx.set_source(g)
    ctx.arc(cx, cy, sc * 1.02, 0, 2 * math.pi)
    ctx.fill()
    th = np.linspace(0, 2 * math.pi, 65)
    for lat in np.linspace(-60, 60, n_lat):
        r, y = math.cos(math.radians(lat)), math.sin(math.radians(lat))
        rr = rot3(np.stack([r * np.cos(th), np.full_like(th, y), r * np.sin(th)], 1), yaw, pitch)
        sx, sy, _ = proj(rr, cx, cy, sc)
        for i in range(64):
            d = clamp((0.5 * (rr[i, 2] + rr[i + 1, 2]) + 1) / 2)
            rgba(ctx, col, a * (0.10 + 0.45 * d))
            ctx.set_line_width(1.2 + 1.6 * d)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()
    ph = np.linspace(-math.pi / 2, math.pi / 2, 33)
    for k in range(n_lon):
        lon = k * math.pi / n_lon
        m = np.stack([np.cos(ph) * math.cos(lon), np.sin(ph), np.cos(ph) * math.sin(lon)], 1)
        m2 = np.concatenate([m, np.stack([-np.cos(ph[::-1]) * math.cos(lon), np.sin(ph[::-1]), -np.cos(ph[::-1]) * math.sin(lon)], 1)])
        rr = rot3(m2, yaw, pitch)
        sx, sy, _ = proj(rr, cx, cy, sc)
        for i in range(len(rr) - 1):
            d = clamp((0.5 * (rr[i, 2] + rr[i + 1, 2]) + 1) / 2)
            rgba(ctx, col, a * (0.08 + 0.40 * d))
            ctx.set_line_width(1.1 + 1.4 * d)
            ctx.move_to(sx[i], sy[i])
            ctx.line_to(sx[i + 1], sy[i + 1])
            ctx.stroke()
    rgba(ctx, col, a * 0.95)
    ctx.set_line_width(3.5)
    ctx.arc(cx, cy, sc * 1.02, 0, 2 * math.pi)
    ctx.stroke()
    if points:
        rr = rot3(FIB, yaw, pitch)
        sx, sy, per = proj(rr, cx, cy, sc)
        for i in np.argsort(rr[:, 2]):
            d = clamp((rr[i, 2] + 1) / 2)
            on = lit is not None and i < lit
            c = GREEN if on else lerp_rgb(MUTED, col, 0.4 + 0.6 * d)
            rad = (3.0 + 3.8 * d) * per[i] * (1.5 if on else 1.0)
            rgba(ctx, c, a * (0.25 + 0.75 * d) * (1.0 if on else 0.9))
            ctx.arc(sx[i], sy[i], rad, 0, 2 * math.pi)
            ctx.fill()


def logo(ctx, cx, cy, size, a=1.0):
    ctx.save()
    ctx.translate(cx - size / 2, cy - size / 2)
    ctx.scale(size / LOGO.get_width(), size / LOGO.get_height())
    ctx.set_source_surface(LOGO, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_BEST)
    ctx.paint_with_alpha(clamp(a))
    ctx.restore()


def background(ctx, t, pulse):
    ctx.set_source_rgb(*BG)
    ctx.paint()
    off = 0.0   # stationary graph paper
    rgba(ctx, GRID, 1.0)
    ctx.set_line_width(2)
    for gx in range(-1, LW // 80 + 2):
        ctx.move_to(gx * 80 - off, 0)
        ctx.line_to(gx * 80 - off, LH)
    for gy in range(-1, LH // 80 + 2):
        ctx.move_to(0, gy * 80 - off * 0.5)
        ctx.line_to(LW, gy * 80 - off * 0.5)
    ctx.stroke()


# ----------------------------------------------------------------------------- scenes
def scene_hook(ctx, lt, pulse):
    """0-6 s. Error above the Shannon limit (dB) at 2 bits per coordinate. STCQuant bars: exact S=64 on real Qwen3-4B K and V."""
    HOW = 4.8   # "How?" lands after the chart has been held
    y0, ppd = 835.0, 74.0
    xs = [440.0, 690.0, 940.0, 1500.0, 1750.0]
    gb, gs = HIST["gap_base"], HIST["gap_stc"]
    items = [("KIVI", None, gb["KIVI"], RED, 1.2), ("QuaRot", None, gb["QuaRot"], RED, 1.35), ("KVarN", None, gb["KVarN"], RED, 1.5),
             ("STCQuant", "keys", gs["K"], ORANGE, 2.4), ("STCQuant", "values", gs["V"], ORANGE, 2.7)]
    ca = 1 - 0.78 * eio((lt - HOW) / 0.3)
    if lt < 2.4:
        headline(ctx, [("Quantization", INK), ("has", INK), ("a", INK), ("hard", ORANGE), ("limit", ORANGE)], lt, 112, 96, 0.1, 2.3)
    else:
        headline(ctx, [("We", INK), ("are", INK), ("0.2", ORANGE), ("dB", ORANGE), ("from", INK), ("it", INK)], lt, 112, 110, 2.45, HOW - 0.1)
    if lt > 2.9:
        text(ctx, "2 bits per coordinate. STCQuant measured on real Qwen3-4B keys and values.", LW / 2, 200, 38, MUTED, eio((lt - 2.9) / 0.4) * ca, bold=False)
    ga = eio((lt - 0.3) / 0.5) * ca
    for dbv in (2, 4, 6):
        ctx.set_dash([8, 10])
        rgba(ctx, ESPRESSO, 0.35 * ga)
        ctx.set_line_width(2)
        ctx.move_to(330, y0 - dbv * ppd)
        ctx.line_to(1810, y0 - dbv * ppd)
        ctx.stroke()
        ctx.set_dash([])
        text(ctx, f"+{dbv} dB", 300, y0 - dbv * ppd, 38, MUTED, ga, align="right", mono=True, bold=False)
    text(ctx, "error above the limit", 120, 270, 40, MUTED, ga, align="left", bold=False)
    fr = eio((lt - 0.4) / 0.8)
    if fr > 0.01:
        glow_line(ctx, 330, y0, lerp(330, 1810, fr), y0, INK, 7, ca)
        text(ctx, "Shannon limit", 1190, y0 - 46, 44, INK, ca * clamp((fr - 0.7) * 3.3))
    for k, (name, sub, g_, col, t0) in enumerate(items):
        x_ = xs[k]
        grow = eio((lt - t0) / (0.7 if col == RED else 0.35))
        if grow <= 0.01:
            continue
        hgt = max(12.0, g_ * ppd * grow)
        rrect(ctx, x_ - 45, y0 - hgt, 90, hgt, 10)
        rgba(ctx, col, (0.88 if col == RED else 1.0) * ca)
        ctx.fill()
        if col == ORANGE:
            glow_dot(ctx, x_, y0 - hgt, 16, ORANGE, ca)
            ring = clamp((lt - t0 - 0.25) / 0.5)
            if 0 < ring < 1:
                rgba(ctx, ORANGE, (1 - ring) * 0.8)
                ctx.set_line_width(6 * (1 - ring))
                ctx.new_path()
                ctx.arc(x_, y0, 24 + 110 * ring, 0, 2 * math.pi)
                ctx.stroke()
        la = clamp((grow - 0.6) * 2.5) * ca
        if col == RED:
            text(ctx, f"+{g_:.1f} dB", x_, y0 - g_ * ppd - 44, 44, RED, la, mono=True)
        else:
            text(ctx, f"+{g_:.2f} dB", x_, y0 - 70, 44, ORANGE, la, mono=True)
        text(ctx, name, x_, y0 + 62, 40 if col == RED else 38, col, clamp(grow * 3) * ca)
        if sub:
            text(ctx, sub, x_, y0 + 108, 34, MUTED, clamp(grow * 3) * ca, bold=False)
    if lt > HOW:
        p = eoback((lt - HOW) / 0.35)
        text(ctx, "How?", LW / 2, 540, 440, ORANGE, clamp(p * 2))


SLATE = (0.30, 0.36, 0.44)
EMERALD = (0.10, 0.55, 0.38)


def wire_col(v):
    m = abs(v)
    if m > 4.2:
        return RED
    if m < 0.6:
        return ESPRESSO
    return ORANGE if v >= 0 else SLATE


def draw_butterfly(ctx, lt, ba):
    """Own stage: input column (left), 3-stage Hadamard butterfly (center), balanced column (right). Nothing is layered on text."""
    cc = int(np.argmax(MAT_RAW[3]))
    v0 = MAT_RAW[:, cc].copy()
    ys = [262.0 + r * 88.0 for r in range(8)]
    ST = [(480.0, 650.0), (760.0, 930.0), (1040.0, 1210.0)]
    TST = [3.6, 4.2, 4.8]
    vecs = [v0]
    for k in (4, 2, 1):
        v = vecs[-1].copy()
        for r in range(8):
            if r & k == 0:
                a_, b_ = vecs[-1][r], vecs[-1][r | k]
                v[r], v[r | k] = (a_ + b_) / math.sqrt(2), (a_ - b_) / math.sqrt(2)
        vecs.append(v)
    pr = [eio((lt - t_) / 0.6) for t_ in TST]
    lx, rx = 320.0, 1600.0
    cw, ch = 150.0, 58.0

    def cell(cx, cy, v, a):
        hot = abs(v) > 4.2
        col = wire_col(v) if abs(v) >= 0.6 else ESPRESSO
        rrect(ctx, cx - cw / 2, cy - ch / 2, cw, ch, 12)
        rgba(ctx, col, a * (0.95 if hot else clamp(0.30 + 0.6 * abs(v) / 4.2)))
        ctx.fill()
        text(ctx, f"{v:+.1f}", cx, cy, 32, (1, 1, 1) if hot else INK, a, mono=True, bold=hot)

    for r in range(8):
        cell(lx, ys[r], v0[r], ba)
    # connectors between stages (value of the wire at that point)
    segs = [(lx + cw / 2, ST[0][0], 0, 1.0), (ST[0][1], ST[1][0], 1, pr[0] ** 4), (ST[1][1], ST[2][0], 2, pr[1] ** 4), (ST[2][1], rx - cw / 2, 3, pr[2] ** 4)]
    for xa_, xb_, vi, al in segs:
        for r in range(8):
            m_ = abs(vecs[vi][r])
            glow_line(ctx, xa_, ys[r], xb_, ys[r], wire_col(vecs[vi][r]), 2.0 + 0.8 * m_, ba * al * (0.9 if m_ > 0.6 else 0.45))
    # butterfly stages: a, b -> a+b, a-b
    for j, k in enumerate((4, 2, 1)):
        x0_, x1_ = ST[j]
        vin = vecs[j]
        links = []
        for r in range(8):
            if r & k == 0:
                for src in (r, r | k):
                    for dst in (r, r | k):
                        links.append((abs(vin[src]), vin[src], src, dst))
        for m_, v_, src, dst in sorted(links, key=lambda q: q[0]):
            ex, ey = lerp(x0_, x1_, pr[j]), lerp(ys[src], ys[dst], pr[j])
            glow_line(ctx, x0_, ys[src], ex, ey, wire_col(v_), 2.0 + 0.8 * m_, ba * (0.95 if m_ > 0.6 else 0.5))
        for r in range(8):
            glow_dot(ctx, x0_, ys[r], 5, wire_col(vin[r]), ba)
        text(ctx, f"stage {j + 1}", (x0_ + x1_) / 2, 212, 32, MUTED, ba * eio((lt - TST[j] + 0.2) / 0.3), bold=False)
    for r in range(8):
        cell(rx, ys[r], vecs[3][r], ba * pr[2] ** 4)
    text(ctx, "one column", lx, 212, 32, MUTED, ba, bold=False)
    text(ctx, "rotated", rx, 212, 32, MUTED, ba * pr[2] ** 4, bold=False)
    text(ctx, "each stage adds and subtracts pairs", LW / 2, 978, 50, INK, ba * (1 - eio((lt - 5.0) / 0.3)))
    text(ctx, "1 spike becomes 8 equal parts", LW / 2, 978, 50, ORANGE, ba * eio((lt - 5.2) / 0.3))


def scene_rotate(ctx, lt, pulse):
    """Outliers wreck quantization. One Hadamard rotation flattens them: butterfly on its own stage, then the matrix ripples in place."""
    cell, step = 70.0, 76.0
    mw, mh = 16 * step - 6, 8 * step - 6
    x0, y0 = (LW - mw) / 2, 292.0
    ma = clamp(1 - eio((lt - 2.9) / 0.4) + eio((lt - 5.9) / 0.4))
    ba = eio((lt - 3.2) / 0.4) * (1 - eio((lt - 5.9) / 0.4))
    cf = -1.5 + eio((lt - 5.9) / 1.5) * 19.5
    if lt < 3.0:
        headline(ctx, [("Outliers", RED), ("wreck", INK), ("2-bit", INK), ("quantization", INK)], lt, 118, 88, 0.1, 2.85)
    else:
        headline(ctx, [("One", INK), ("Hadamard", ORANGE), ("rotation.", ORANGE), ("Spikes", INK), ("gone.", INK)], lt, 105, 92, 3.05)
    peak = 0.0
    vals = []
    for r in range(8):
        for c in range(16):
            u = eio((cf - c) / 2.0 + 0.5)
            v = lerp(MAT_RAW[r, c], MAT_ROT[r, c], u)
            peak = max(peak, abs(v))
            vals.append(abs(v))
            if ma < 0.01:
                continue
            appear = eio((lt - 0.2 - (c * 0.02 + r * 0.015)) / 0.35)
            mag = abs(v)
            hot = mag > 4.2
            col = RED if hot else (ORANGE if v >= 0 else CYAN)
            a = (clamp(0.20 + 0.65 * mag / 4.2) if not hot else 0.95) * ma
            sz = cell * clamp(appear)
            if sz < 1:
                continue
            cx, cy = x0 + c * step + cell / 2, y0 + r * step + cell / 2
            if hot:
                rgba(ctx, RED, 0.2 * ma)
                rrect(ctx, cx - sz / 2 - 8, cy - sz / 2 - 8, sz + 16, sz + 16, 16)
                ctx.fill()
            rrect(ctx, cx - sz / 2, cy - sz / 2, sz, sz, 10)
            rgba(ctx, col, a)
            ctx.fill()
            if sz > cell * 0.8:
                text(ctx, f"{v:+.1f}", cx, cy, 23, INK if not hot else (1, 1, 1), 0.95 * ma, mono=True, bold=hot)
    if ba > 0.01:
        draw_butterfly(ctx, lt, ba)
    ratio = peak / max(float(np.median(vals)), 1e-6)
    ra_ = clamp((lt - 0.8) * 3) * ma
    lw_ = text_w(ctx, "peak / typical", 52)
    sx_ = 960 - (lw_ + 34 + 250) / 2
    text(ctx, "peak / typical", sx_, 978, 52, MUTED, ra_, align="left")
    col = lerp_rgb(RED, INK, eio((cf - 6.0) / 9.0))
    text(ctx, f"{ratio:.0f}x" if ratio >= 9.5 else f"{ratio:.1f}x", sx_ + lw_ + 34, 978, 82, col, ra_, align="left", mono=True)
    if lt > 6.6:
        tex(ctx, "cons", 960, 220, 0.55, eio((lt - 6.6) / 0.5))


def pow10_text(ctx, x, y, e, size, col, a, align="left"):
    """'10' with a raised exponent. align: left or right edge at x."""
    es = f"{e}"
    w1, w2 = text_w(ctx, "10", size, True), text_w(ctx, es, size * 0.55, True)
    x0 = x if align == "left" else x - (w1 + w2)
    text(ctx, "10", x0, y, size, col, a, align="left", mono=True)
    text(ctx, es, x0 + w1, y - size * 0.38, size * 0.55, col, a, align="left", mono=True)


def log10_fill(d):
    return ((d / 2) * math.log(math.pi) - math.lgamma(d / 2 + 1) - d * math.log(2)) / math.log(10)


def scene_cube(ctx, lt, pulse):
    """12-20 s. Cube grids waste volume in high D (live curve), then the sphere owns the frame."""
    p_d = eio((lt - 1.2) / 4.6)
    p_ev = eio((lt - 6.2) / 0.7)
    d_f = 2 * 64 ** p_d
    d = int(round(d_f))
    if lt < 7.4:
        headline(ctx, [("Cube", INK), ("grids", INK), ("waste", RED), ("everything", RED)], lt, 118, 92, 0.1, 7.3)
    else:
        headline(ctx, [("So", INK), ("use", INK), ("a", INK), ("sphere", ORANGE)], lt, 118, 100, 7.5)
    cx, cy, rs = 540.0, 600.0, 190.0
    star = 1 - p_ev
    if star > 0.01:
        # hypercube cross-section: flat faces stay tangent to the sphere, corners stretch into spikes
        th = np.linspace(0, 2 * math.pi, 721)[:-1]
        sq = rs / np.maximum(np.abs(np.cos(th)), np.abs(np.sin(th)))
        c4 = np.maximum(0, -np.cos(4 * th))
        rc = sq + rs * 1.0 * p_d * (c4 ** lerp(1, 7, p_d))
        rot = 0.0
        xs, ys = cx + rc * np.cos(th), cy + rc * np.sin(th)
        col = lerp_rgb(CYAN, RED, p_d)
        ctx.new_path()
        ctx.move_to(xs[0], ys[0])
        for i in range(1, len(xs)):
            ctx.line_to(xs[i], ys[i])
        ctx.close_path()
        rgba(ctx, col, star * (0.08 + 0.10 * p_d))
        ctx.fill_preserve()
        rgba(ctx, col, star * 0.18)
        ctx.set_line_width(12)
        ctx.stroke_preserve()
        rgba(ctx, col, star)
        ctx.set_line_width(5)
        ctx.stroke()
        # D = 2: the actual grid, inside points clean, corner points red
        ga = eio((lt - 0.3) / 0.5) * (1 - eio((lt - 1.9) / 0.7))
        if ga > 0.01:
            n = 11
            pitch = 2 * rs / (n - 1)
            for iy in range(n):
                for ix in range(n):
                    gx, gy = -rs + ix * pitch, -rs + iy * pitch
                    out = math.hypot(gx, gy) > rs * 1.001
                    rgba(ctx, RED if out else INK, ga * (0.95 if out else 0.5))
                    ctx.new_path()
                    ctx.arc(cx + gx, cy + gy, 7 if out else 5, 0, 2 * math.pi)
                    ctx.fill()
            text(ctx, "corner points fall outside the sphere", cx, 905, 38, RED, ga)
        else:
            for k in range(4):
                a = math.pi / 4 + k * math.pi / 2
                rt = rs * math.sqrt(2) + rs * 1.0 * p_d
                glow_dot(ctx, cx + rt * math.cos(a), cy + rt * math.sin(a), 9 + 3 * p_d, col, star)
    # sphere: moves to the center and grows once the cube is gone
    p_mv = eio((lt - 6.9) / 0.9)
    scx, scy, srs = lerp(cx, 960.0, p_mv), lerp(cy, 520.0, p_mv), lerp(rs, 235.0, p_mv)
    sphere(ctx, scx, scy, srs, 0.4 + lt * 0.5, 0.25, ORANGE, 1.0, points=p_ev > 0.2, n_lat=5, n_lon=8)
    # live curve: share of the cube the sphere fills
    gA = eio((lt - 0.9) / 0.5) * (1 - eio((lt - 6.2) / 0.5))
    if gA > 0.01:
        px0, px1, py0, py1 = 1150.0, 1800.0, 400.0, 900.0
        Xd = lambda dd: px0 + (dd - 2) / 126.0 * (px1 - px0)
        Ye = lambda e: py0 + (-e) / 96.0 * (py1 - py0)
        text(ctx, f"D = {d}", 1130, 275, 70, INK, gA, align="left", mono=True)
        text(ctx, "share of the cube the sphere fills", 1130, 340, 36, MUTED, gA, align="left", bold=False)
        for e in (0, -24, -48, -72, -96):
            rgba(ctx, ESPRESSO, 0.28 * gA)
            ctx.set_dash([8, 10])
            ctx.set_line_width(2)
            ctx.move_to(px0, Ye(e))
            ctx.line_to(px1, Ye(e))
            ctx.stroke()
            ctx.set_dash([])
            if e == 0:
                text(ctx, "100%", px0 - 20, Ye(e), 32, MUTED, gA, align="right", mono=True, bold=False)
            else:
                pow10_text(ctx, px0 - 20, Ye(e), e, 32, MUTED, gA, "right")
        rgba(ctx, ESPRESSO, 0.7 * gA)
        ctx.set_line_width(3)
        ctx.move_to(px0, py1 + 12)
        ctx.line_to(px1, py1 + 12)
        ctx.stroke()
        for dd in (2, 32, 64, 96, 128):
            text(ctx, f"{dd}", Xd(dd), py1 + 48, 30, MUTED, gA, mono=True, bold=False)
        text(ctx, "dimensions", px1, py1 + 92, 32, MUTED, gA, align="right", bold=False)
        ds = np.linspace(2, d_f, max(2, int((d_f - 2) / 126.0 * 220) + 2))
        pts = [(Xd(v), Ye(log10_fill(v))) for v in ds]
        ctx.new_path()
        ctx.move_to(*pts[0])
        for q in pts[1:]:
            ctx.line_to(*q)
        rgba(ctx, GOLD, 0.25 * gA)
        ctx.set_line_width(16)
        ctx.stroke_preserve()
        rgba(ctx, GOLD, gA)
        ctx.set_line_width(6)
        ctx.stroke()
        glow_dot(ctx, pts[-1][0], pts[-1][1], 13, GOLD, gA)
        e10 = log10_fill(d_f)
        if 10 ** e10 > 0.02:
            text(ctx, f"{100 * 10 ** e10:.0f}%", 1800, 275, 70, GOLD, gA, align="right", mono=True)
        else:
            pow10_text(ctx, 1800, 275, int(math.floor(e10)), 70, GOLD, gA, "right")
    if lt > 7.6:
        a1 = eio((lt - 7.6) / 0.5)
        segs = [("How do you build a sphere ", INK), ("from integers?", ORANGE)]
        sz = 66
        ws = [text_w(ctx, s_, sz) for s_, _ in segs]
        x = LW / 2 - sum(ws) / 2
        for (s_, c_), w_ in zip(segs, ws):
            text(ctx, s_, x, 905, sz, c_, a1, align="left")
            x += w_


def tpos(t, st):
    return 300.0 + t * 165.0, 520.0 + st * 160.0


def path_states(bits):
    return [int(bits[7]) & 1] + [int(b) & 1 for b in bits[:7]] + [int(bits[7]) & 1]


def draw_trellis(ctx, a):
    for t in range(8):
        for st in range(2):
            for b in range(4):
                x0, y0 = tpos(t, st)
                x1, y1 = tpos(t + 1, b & 1)
                off = -7 if b >= 2 else 7
                rgba(ctx, ESPRESSO, 0.9 * a)
                ctx.set_line_width(2.5)
                ctx.move_to(x0, y0 + off)
                ctx.line_to(x1, y1 + off)
                ctx.stroke()
    for t in range(9):
        for st in range(2):
            x, y = tpos(t, st)
            rgba(ctx, MUTED, 0.55 * a * (0.5 if t == 8 else 1.0))
            ctx.arc(x, y, 9, 0, 2 * math.pi)
            ctx.fill()


def draw_path(ctx, bits, col, w, a, upto=8.0):
    sts = path_states(bits)
    for t in range(8):
        sp = clamp(upto - t)
        if sp <= 0.01:
            continue
        x0, y0 = tpos(t, sts[t])
        x1, y1 = tpos(t + 1, sts[t + 1])
        off = -7 if bits[t] >= 2 else 7
        glow_line(ctx, x0, y0 + off, lerp(x0, x1, sp), lerp(y0 + off, y1 + off, sp), col, w, a)
    for t in range(min(9, int(upto) + 1)):
        x, y = tpos(t, sts[t])
        glow_dot(ctx, x, y, 11, col, a)


PLAIN = np.array([-3.0, -1.0, 1.0, 3.0])


def vx(v):
    return 960.0 + 171.0 * v


def draw_notches(ctx, vs, ys, col, a):
    for k, v in enumerate(vs):
        x, y = vx(v), ys[k]
        rgba(ctx, col, 0.9 * a)
        ctx.set_line_width(4)
        ctx.move_to(x, y - 20)
        ctx.line_to(x, y + 20)
        ctx.stroke()
        glow_dot(ctx, x, y, 11, col, a)
        lab = f"{v:+.0f}" if abs(v - round(v)) < 1e-6 else f"{v:+.1f}"
        text(ctx, f"{k:02b}", x, y + 44, 30, col, a, mono=True)
        text(ctx, lab, x, y + 78, 28, MUTED, a, mono=True, bold=False)


VIT = {}


def get_viterbi():
    """Real Viterbi pass on the toy trellis: per-edge status, per-node cumulative cost, winning chain."""
    if VIT:
        return VIT
    x = ENC["x"]
    INF = 1e9
    cost, back, status = [[0.0, INF]], [], {}
    for t in range(8):
        c0 = cost[-1]
        nc, src = [INF, INF], [None, None]
        for sp in (0, 1):
            cand = []
            for s in (0, 1):
                bs = (sp, 2 + sp)
                if c0[s] >= INF:
                    for b in bs:
                        status[(t, s, b)] = "dead"
                    continue
                es = [(x[t] - SUB[s][b]) ** 2 for b in bs]
                k = int(np.argmin(es))
                status[(t, s, bs[1 - k])] = "par"
                cand.append((c0[s] + es[k], s, bs[k]))
            cand.sort()
            nc[sp], src[sp] = cand[0][0], (cand[0][1], cand[0][2])
            status[(t, cand[0][1], cand[0][2])] = "win"
            for c_ in cand[1:]:
                status[(t, c_[1], c_[2])] = "lose"
        cost.append(nc)
        back.append(src)
    chain, st = set(), 0
    for t in range(7, -1, -1):
        s, b = back[t][st]
        chain.add((t, s, b))
        st = s
    VIT.update(status=status, cost=cost, chain=chain)
    return VIT


def draw_viterbi(ctx, lb, a):
    """Left-to-right pruning sweep: compare incoming branches at each node, fade the loser, lock the survivor."""
    V = get_viterbi()
    T0, DT = 8.7, 0.22
    fin = eio((lb - 10.9) / 0.4)      # survivors that are not on the best path fade out
    for t in range(8):
        tc = T0 + DT * t
        u = clamp((lb - tc) / 0.5)
        for s in (0, 1):
            for b in range(4):
                x0, y0 = tpos(t, s)
                x1, y1 = tpos(t + 1, b & 1)
                off = -7 if b >= 2 else 7
                st = V["status"][(t, s, b)]
                col, al, w = ESPRESSO, 0.6, 2.5
                if st == "dead":
                    al = 0.08
                elif u > 0:
                    hi = math.sin(math.pi * min(u * 2, 1.0)) if u < 0.5 else 0.0
                    if st == "par":
                        rd = math.sin(math.pi * clamp(u * 1.6))
                        col, al, w = lerp_rgb(ESPRESSO, RED, rd), lerp(0.6, 0.08, eio(u)), 2.5 + 1.5 * rd
                    elif st == "lose":
                        # both candidates light up, then the loser flashes red and fades out
                        cmp_ = math.sin(math.pi * clamp(u / 0.4)) if u < 0.4 else 0.0
                        rd = math.sin(math.pi * clamp((u - 0.3) / 0.5)) if u > 0.3 else 0.0
                        col = lerp_rgb(lerp_rgb(ESPRESSO, INK, cmp_), RED, rd)
                        al = lerp(0.9, 0.08, eio((u - 0.55) / 0.45)) if u > 0.55 else 0.6 + 0.3 * max(cmp_, rd)
                        w = 2.5 + 2.5 * max(cmp_, rd)
                    else:
                        fo = 1.0 if (t, s, b) in V["chain"] else 1 - 0.85 * fin
                        col = lerp_rgb(lerp_rgb(ESPRESSO, INK, hi), ORANGE, eio((u - 0.5) * 2))
                        al, w = lerp(0.5, 1.0, eio(u)) * (fo if u >= 1 else 1.0), 2.5 + 3.5 * eio(u)
                rgba(ctx, col, al * a)
                ctx.set_line_width(w)
                ctx.move_to(x0, y0 + off)
                ctx.line_to(x1, y1 + off)
                ctx.stroke()
        # sweep highlight and node costs
        if 0 < lb - tc < 0.7:
            bx_ = (tpos(t, 0)[0] + tpos(t + 1, 0)[0]) / 2
            rrect(ctx, bx_ - 80, 455, 160, 290, 18)
            rgba(ctx, ORANGE, 0.08 * a * math.sin(math.pi * clamp((lb - tc) / 0.7)))
            ctx.fill()
        if u > 0.5:
            for sp in (0, 1):
                c_ = V["cost"][t + 1][sp]
                if c_ < 1e8:
                    nx_, ny_ = tpos(t + 1, sp)
                    text(ctx, (f"err {c_:.1f}" if t == 0 else f"{c_:.1f}"), nx_, ny_ + (-34 if sp == 0 else 34), 24, INK if t == 0 else MUTED, a * eio((u - 0.5) * 2), mono=True, bold=(t == 0))
    for t in range(9):
        for s in (0, 1):
            x, y = tpos(t, s)
            rgba(ctx, MUTED, 0.55 * a * (0.5 if (t == 8 or (t == 0 and s == 1)) else 1.0))
            ctx.new_path()
            ctx.arc(x, y, 9, 0, 2 * math.pi)
            ctx.fill()


CLOUD = {}


def get_cloud():
    if CLOUD:
        return CLOUD
    rg = np.random.default_rng(21)
    nv, ni = 300, 40
    d = rg.normal(size=(nv + ni, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rad = np.concatenate([rg.random(nv) ** (1 / 3) * 0.97, 1.12 + 0.45 * rg.random(ni)])
    P = d * rad[:, None]
    v0 = np.array([0.55, 0.25, 0.8])
    v0 = 0.9 * v0 / np.linalg.norm(v0)
    tb_ = 16.2 + 1.2 * rg.permutation(nv + ni) / (nv + ni)
    tb_[nv + 3] = 16.5
    P[nv + 3] = 1.3 * np.array([1.0, 0.05, 0.4]) / np.linalg.norm([1.0, 0.05, 0.4])   # equatorial: stays clear of the caption
    CLOUD.update(P=P, nv=nv, tb=tb_, v0=v0)
    return CLOUD


def scene_encode(ctx, lt, pulse):
    """18 s. A: one ruler and its gaps, a second shifted ruler, then all 8 numbers cascade. B-D: trellis, best path, loop, sphere."""
    x = ENC["x"]
    bits = ENC["best"]
    lv = ENC["best_lv"]
    xs = [300.0 + t * 165.0 for t in range(8)]
    CY = 290.0
    lb = -10.0 if lt < 9.4 else 8.0 + (lt - 9.4) * (10.0 / 8.6)    # trellis phases run on a compressed clock
    if lt < 9.3:
        headline(ctx, [("Compress", INK), ("8", ORANGE), ("numbers", INK), ("into", INK), ("16", ORANGE), ("bits", ORANGE)], lt, 112, 82, 0.1, 9.25)
    elif lb < 10.9:
        headline(ctx, [("Prune", ORANGE), ("the", INK), ("losing", INK), ("paths", INK)], lb, 112, 96, 8.1, 10.85)
    elif lb < 13.4:
        headline(ctx, [("Keep", INK), ("the", INK), ("closest", ORANGE), ("path", INK)], lb, 112, 96, 11.0, 13.35)
    else:
        headline(ctx, [("Close", INK), ("the", INK), ("loop.", ORANGE), ("Build", INK), ("the", INK), ("sphere.", ORANGE)], lb, 112, 84, 13.6)

    sts_ = path_states(bits)
    tsl = [5.4, 6.3] + [7.3 + 0.3 * k for k in range(6)]
    spl = [1.3, 1.3] + [6.0] * 6
    JOBS = [dict(i=1, ts=2.5, sp=1.0, r="demo")] + [dict(i=i_, ts=tsl[i_], sp=spl[i_], r="AB"[sts_[i_]]) for i_ in range(8)]
    EM = [J["ts"] + 1.5 / J["sp"] for J in JOBS[1:]]
    active_i = None
    for J in JOBS:
        u = (lt - J["ts"]) * J["sp"]
        if -0.15 < u < 1.7 and not (J["r"] == "demo" and lt > 3.8):
            active_i = J["i"]
    chips_a = 1.0 - eio((lb - 13.3) / 0.4)
    for t in range(8):
        pa = eio((lt - 0.2 - t * 0.06) / 0.35) * chips_a
        if pa <= 0.01:
            continue
        hot = (active_i == t)
        cx, cy = xs[t], CY
        rrect(ctx, cx - 68, cy - 40, 136, 80, 16)
        rgba(ctx, ORANGE if hot else INK, (0.14 if hot else 0.08) * clamp(pa))
        ctx.fill_preserve()
        rgba(ctx, ORANGE if hot else INK, (0.95 if hot else 0.5) * clamp(pa))
        ctx.set_line_width(4 if hot else 2.5)
        ctx.stroke()
        text(ctx, f"{x[t]:+.1f}", cx, cy, 44, INK, clamp(pa), mono=True)

    # ---------------- Phase A
    ra = eio((lt - 0.5) / 0.5) * (1 - eio((lt - 9.4) / 0.5))
    if ra > 0.01:
        m = eio((lt - 3.9) / 0.8)
        n_em = sum(1 for e_ in EM if lt >= e_)
        cur = "A" if n_em == 0 else "AB"[int(bits[n_em - 1]) & 1]
        act = cur
        for J in JOBS[1:]:
            if J["ts"] <= lt < J["ts"] + 1.9 / J["sp"]:
                act = J["r"]
        yA, yB = lerp(585.0, 490.0, m), lerp(760.0, 680.0, m)
        dimA = 1.0 if (m < 0.9 or act == "A") else 0.35
        dimB = 1.0 if act == "B" or m < 0.9 else 0.35
        rgba(ctx, ESPRESSO, 0.5 * ra * dimA)
        ctx.set_line_width(3)
        ctx.move_to(vx(-3.9), yA)
        ctx.line_to(vx(3.9), yA)
        ctx.stroke()
        draw_notches(ctx, SUB[0], [yA] * 4, INK, ra * dimA)
        if m > 0.001:
            rgba(ctx, ESPRESSO, 0.5 * ra * dimB * m)
            ctx.move_to(vx(-3.9), yB)
            ctx.line_to(vx(3.9), yB)
            ctx.stroke()
            draw_notches(ctx, SUB[1], [yB] * 4, ORANGE, ra * dimB * m)
        if m > 0.8:
            la_ = ra * clamp((m - 0.8) * 5)
            text(ctx, "Ruler A", vx(3.9) + 40, yA, 40, INK, la_ * dimA, align="left")
            text(ctx, "Ruler B", vx(3.9) + 40, yB, 40, ORANGE, la_ * dimB, align="left")
        # the gaps of a single ruler
        ga = eio((lt - 1.2) / 0.4) * (1 - eio((lt - 3.7) / 0.4)) * ra
        if ga > 0.01:
            for k_ in range(3):
                xa_, xb_ = vx(SUB[0][k_]) + 16, vx(SUB[0][k_ + 1]) - 16
                rrect(ctx, xa_, yA - 14, xb_ - xa_, 28, 14)
                rgba(ctx, RED, 0.28 * ga)
                ctx.fill()
            text(ctx, "wide gaps", vx(1.5), yA - 56, 34, RED, ga)
        for J in JOBS:
            u = (lt - J["ts"]) * J["sp"]
            if u < 0 or u > 1.9:
                continue
            i = J["i"]
            xv = x[i]
            if J["r"] == "demo":
                vals, yr = SUB[0], yA
                fadeJ = 1 - eio((lt - 3.7) / 0.3)
            else:
                vals, yr = (SUB[0], yA) if J["r"] == "A" else (SUB[1], yB)
                fadeJ = 1 - eio((u - 1.6) / 0.3)
            if fadeJ <= 0.01:
                continue
            idx = int(np.argmin(np.abs(vals - xv))) if J["r"] == "demo" else int(bits[i])
            lvl = float(vals[idx])
            err = abs(xv - lvl)
            pd = eio(u / 0.5)
            hx, hy = vx(xv), yr - 62
            cx_, cy_ = lerp(xs[i], hx, pd), lerp(CY + 44, hy, pd)
            rrect(ctx, cx_ - 66, cy_ - 32, 132, 64, 16)
            rgba(ctx, SURFACE, 0.95 * fadeJ)
            ctx.fill_preserve()
            rgba(ctx, ORANGE, fadeJ)
            ctx.set_line_width(4)
            ctx.stroke()
            text(ctx, f"{xv:+.1f}", cx_, cy_, 38, INK, fadeJ, mono=True)
            if pd > 0.85:
                pp = (pd - 0.85) / 0.15
                glow_line(ctx, hx, hy + 32, hx, lerp(hy + 32, yr, pp), ORANGE, 4, fadeJ)
                if pp > 0.99:
                    glow_dot(ctx, hx, yr, 9, ORANGE, fadeJ)
            ps = eio((u - 0.5) / 0.3)
            if ps > 0.01:
                glow_line(ctx, hx, yr, lerp(hx, vx(lvl), ps), yr, RED, 9, fadeJ)
                glow_dot(ctx, vx(lvl), yr, 17, RED if J["r"] == "demo" else ORANGE, ps * fadeJ)
                text(ctx, f"error {err:.1f}", (hx + vx(lvl)) / 2, yr + 122, 38, RED, clamp(ps * 2) * fadeJ * (1.0 if (J["r"] == "demo" or i < 2) else 0.0), mono=True)
            if J["r"] != "demo":
                pe = eio((u - 0.8) / 0.7)
                if 0 < pe < 1:
                    fx_, fy_ = lerp(vx(lvl), xs[i], pe), lerp(yr, 880.0, pe)
                    rrect(ctx, fx_ - 36, fy_ - 26, 72, 52, 12)
                    rgba(ctx, ORANGE, 1.0)
                    ctx.fill()
                    text(ctx, f"{idx:02b}", fx_, fy_, 34, BG, 1.0, mono=True)
        if lt > 4.6:
            sa = ra * eio((lt - 4.6) / 0.4)
            rrect(ctx, 115, 510, 150, 150, 24)
            rgba(ctx, SURFACE, 0.9 * sa)
            ctx.fill_preserve()
            rgba(ctx, ESPRESSO, 0.8 * sa)
            ctx.set_line_width(3)
            ctx.stroke()
            text(ctx, "state", 190, 480, 34, MUTED, sa, bold=False)
            text(ctx, cur, 190, 585, 96, INK if cur == "A" else ORANGE, sa)
            for k_ in range(2):
                if EM[k_] < lt < EM[k_] + 1.0:
                    text(ctx, f"last bit {int(bits[k_]) & 1}", 190, 700, 34, ORANGE, sa * (1 - eio((lt - EM[k_] - 0.7) / 0.3)), mono=True)
            text(ctx, "bits", 110, 880, 34, MUTED, sa, bold=False)
            for t in range(8):
                rrect(ctx, xs[t] - 36, 854, 72, 52, 12)
                ctx.set_dash([6, 6])
                rgba(ctx, ESPRESSO, 0.5 * sa)
                ctx.set_line_width(2)
                ctx.stroke()
                ctx.set_dash([])
                if lt >= EM[t]:
                    pp = eio((lt - EM[t]) / 0.25)
                    rrect(ctx, xs[t] - 36, 854, 72, 52, 12)
                    rgba(ctx, ORANGE, clamp(pp) * ra)
                    ctx.fill()
                    text(ctx, f"{int(bits[t]):02b}", xs[t], 880, 34, BG, clamp(pp) * ra, mono=True)
        caps = [(0.8, 2.5, "1 ruler = a grid with wide gaps", INK), (2.5, 3.9, "-0.6 falls in a gap and snaps far", INK),
                (3.9, 5.3, "2 shifted rulers fill every gap, like a brick wall", ORANGE), (8.6, 9.5, "8 numbers x 2 bits = 16 bits", ORANGE)]
        for c0, c1, ct, cc in caps:
            if c0 <= lt < c1 + 0.2:
                text(ctx, ct, LW / 2, 985, 50, cc, eio((lt - c0 - 0.1) / 0.2) * (1 - eio((lt - c1 + 0.2) / 0.2)))
        ta_ = eio((lt - 5.3) / 0.3) * (1 - eio((lt - 8.4) / 0.3))
        if ta_ > 0.01:
            text(ctx, "Twice the levels, still 2 bits per number", LW / 2, 955, 46, INK, ta_)
            text(ctx, "the trellis state picks the ruler for free", LW / 2, 1012, 46, ORANGE, ta_)

    # ---------------- Phase B-D
    ta = eio((lb - 8.3) / 0.5) * (1 - eio((lb - 13.3) / 0.4))
    if ta > 0.01:
        draw_viterbi(ctx, lb, ta)
        text(ctx, "ruler A", 180, 520, 32, ORANGE, ta, bold=False)
        text(ctx, "ruler B", 180, 680, 32, INK, ta, bold=False)
    cap_a = eio((lb - 9.0) / 0.4) * (1 - eio((lb - 11.5) / 0.3))
    text(ctx, "8 steps find the best of 65,536 codewords, no brute force", LW / 2, 950, 44, INK, cap_a)
    if lb >= 10.8:
        pc = eio((lb - 10.9) / 0.8) * 8.0
        kf = 1 - eio((lb - 13.3) / 0.4)
        if lb < 13.6:
            draw_path(ctx, bits, ORANGE, 8, 1.0, upto=min(8.0, pc))
        for t in range(8):
            if pc > t + 0.9:
                pa = eio((pc - t - 0.9) / 0.5) * kf
                text(ctx, f"{lv[t]:+.1f}", xs[t], 810, 44, ORANGE, clamp(pa), mono=True)
                text(ctx, f"{int(bits[t]):02b}", xs[t], 890, 52, INK, clamp(pa), mono=True)
        if pc > 8.5:
            pa = eio((pc - 8.5) / 0.5) * kf
            text(ctx, "levels", 150, 810, 34, MUTED, clamp(pa), bold=False)
            text(ctx, "bits", 150, 890, 34, MUTED, clamp(pa), bold=False)
        if lb > 11.8:
            pa = eio((lb - 11.8) / 0.3) * kf
            text(ctx, f"error {ENC['best_err']:.1f}", 560, 950, 52, ORANGE, clamp(pa), mono=True)
            text(ctx, f"plain 2-bit rounding {ENC['scalar_err']:.1f}", 1340, 950, 46, MUTED, clamp(pa), mono=True)
    if lb >= 13.6:
        lb = lb + 0.3
        # one continuous space: the closed loop emits its coordinates, then zooms out into the sphere of all bounded-energy loops
        p_b = eio((lb - 13.9) / 0.7)
        sts = path_states(bits)
        ccx, ccy, cr = 960.0, 545.0, 205.0
        ang = lambda t: -math.pi / 2 + 2 * math.pi * t / 8
        q2 = eio((lb - 16.0) / 0.8)                       # loop shrinks into its point
        yaw = 0.4 + 0.45 * max(0.0, lb - 15.9)
        C = get_cloud()
        rr0 = rot3(C["v0"][None, :], yaw, 0.3)
        sx0, sy0, _ = proj(rr0, ccx, ccy, 255.0)
        lcx, lcy = lerp(ccx, float(sx0[0]), q2), lerp(ccy, float(sy0[0]), q2)
        lr = cr * (1 - q2)
        node = [(lcx + lr * math.cos(ang(t)), lcy + lr * math.sin(ang(t))) for t in range(8)]
        node.append(node[0])
        Rl = 1 - eio((lb - 16.0) / 0.5)
        if Rl > 0.01:
            for t in range(8):
                x0_, y0_ = tpos(t, sts[t])
                x1_, y1_ = tpos(t + 1, sts[t + 1])
                off = -7 if bits[t] >= 2 else 7
                glow_line(ctx, lerp(x0_, node[t][0], p_b), lerp(y0_ + off, node[t][1], p_b),
                          lerp(x1_, node[t + 1][0], p_b), lerp(y1_ + off, node[t + 1][1], p_b), ORANGE, 8, Rl)
            for t in range(8):
                x0_, y0_ = tpos(t, sts[t])
                glow_dot(ctx, lerp(x0_, node[t][0], p_b), lerp(y0_, node[t][1], p_b), 11, ORANGE, Rl)
        # coordinates emitted around the loop, with the running energy sum
        q = clamp((lb - 14.7) / 1.3) * 8.0
        acc = 0.0
        for t in range(8):
            if q > t:
                acc += float(lv[t]) ** 2 * clamp((q - t) * 2)
                mid = ang(t)
                text(ctx, f"{lv[t]:+.1f}", ccx + (cr + 62) * math.cos(mid), ccy + (cr + 62) * math.sin(mid), 36, INK, clamp((q - t) * 2) * Rl, mono=True)
        if p_b > 0.9 and Rl > 0.01:
            text(ctx, "sum of squares", ccx, ccy - 50, 36, MUTED, Rl * eio((lb - 14.5) / 0.3), bold=False)
            text(ctx, f"{acc:.1f}", ccx, ccy + 15, 84, INK, Rl * eio((lb - 14.5) / 0.3), mono=True)
            text(ctx, "≤ R² = 32", ccx, ccy + 88, 40, ORANGE, Rl * eio((lb - 15.9) / 0.1) * 1.0, mono=True)
        if 0 < q < 8.0 and Rl > 0.01:
            ti = int(q)
            fr = q - ti
            glow_dot(ctx, lerp(node[ti][0], node[ti + 1][0], fr), lerp(node[ti][1], node[ti + 1][1], fr), 17, EMERALD, Rl)
        # the space of all closed loops: sphere of radius R carved out of bounded-energy loops
        ps = eio((lb - 16.0) / 0.6)
        scl = 255.0 * ps
        if ps > 0.01:
            sphere(ctx, ccx, ccy, scl, yaw, 0.3, ORANGE, ps, False, n_lat=5, n_lon=8)
            rr = rot3(C["P"], yaw, 0.3)
            px_, py_, per = proj(rr, ccx, ccy, scl)
            order = np.argsort(rr[:, 2])
            for i in order:
                g = eio((lb - C["tb"][i]) / 0.35)
                if g <= 0.01:
                    continue
                dd = clamp((rr[i, 2] + 1.5) / 3.0)
                if i < C["nv"]:
                    rad_ = (4.5 + 5.5 * dd) * per[i] * g
                    glow_dot(ctx, float(px_[i]), float(py_[i]), rad_, ORANGE, g * (0.45 + 0.55 * dd))
                else:
                    age = (lb - C["tb"][i]) / 0.55
                    if 0 < age < 1 and i != C["nv"] + 3:
                        al = math.sin(math.pi * age)
                        glow_dot(ctx, float(px_[i]), float(py_[i]), 10 * per[i], RED, al)
            gv = eio((lb - 16.1) / 0.3)
            rrv = rot3(C["v0"][None, :], yaw, 0.3)
            vx_, vy_, vp_ = proj(rrv, ccx, ccy, scl)
            glow_dot(ctx, float(vx_[0]), float(vy_[0]), 15 * float(vp_[0]), EMERALD, gv)
            rp = (lb - 16.3) / 0.8
            if 0 < rp < 1:
                rgba(ctx, EMERALD, 0.9 * (1 - rp))
                ctx.set_line_width(6 * (1 - rp) + 1)
                ctx.new_path()
                ctx.arc(float(vx_[0]), float(vy_[0]), 18 + 90 * rp, 0, 2 * math.pi)
                ctx.stroke()
            ca_ = eio((lb - 16.6) / 0.4)
            text(ctx, "Loops with energy up to R² fill the sphere. The rest are cut.", LW / 2, 880, 44, INK, ca_)
            text(ctx, f"{sum(float(v_) ** 2 for v_ in lv):.1f} ≤ R²", float(vx_[0]) + 26, float(vy_[0]) - 26, 34, EMERALD, gv, align="left", mono=True)
            ik = C["nv"] + 3
            age = (lb - C["tb"][ik]) / 1.4
            if 0 < age < 1 and ps > 0.5:
                al = clamp(age * 5) * (1 - clamp((age - 0.8) / 0.2))
                glow_dot(ctx, float(px_[ik]), float(py_[ik]), 13 * float(per[ik]), RED, al)
                text(ctx, "> R²", float(px_[ik]) + 24, float(py_[ik]) - 22, 34, RED, al, align="left", mono=True)


def scene_scale(ctx, lt, pulse):
    """Key-length starburst. 150 keys sit on the exact-norm ring. 2-bit rounding scatters their lengths
    (offsets sampled from the real 552K-key Qwen3 histograms, scaled for display). One closed-form scale snaps them back."""
    if lt < 4.6:
        headline(ctx, [("2-bit", INK), ("rounding", INK), ("warps", RED), ("key", INK), ("lengths", RED)], lt, 118, 84, 0.1, 4.5)
    else:
        headline(ctx, [("One", INK), ("closed-form", ORANGE), ("scale", INK), ("fixes", INK), ("it", INK)], lt, 118, 84, 4.7)
    cx, cy, R = 540.0, 590.0, 260.0
    ang = HIST["ang"]
    n = len(ang)
    K, V, S_ = HIST["dev_kivi_2b"], HIST["dev_kvarn_2b"], HIST["dev_stcquant_exact_2b_aff"]
    sc = 0.06
    ra = eio(lt / 0.6)
    # target ring
    ctx.set_dash([14, 12])
    rgba(ctx, ESPRESSO, 0.7 * ra)
    ctx.set_line_width(3)
    ctx.new_path()
    ctx.arc(cx, cy, R, 0, 2 * math.pi)
    ctx.stroke()
    ctx.set_dash([])
    snap = eio((lt - 4.9) / 0.9)
    ring_p = clamp((lt - 5.7) / 0.7)
    if 0 < ring_p < 1:
        rgba(ctx, ORANGE, (1 - ring_p) * 0.8)
        ctx.set_line_width(7 * (1 - ring_p))
        ctx.new_path()
        ctx.arc(cx, cy, R + 90 * ring_p, 0, 2 * math.pi)
        ctx.stroke()
    for i in range(n):
        d_i = 0.45 * i / n
        p1 = eio((lt - 1.1 - d_i) / 0.8)
        p2 = eio((lt - 2.9 - d_i) / 0.8)
        p3 = eio((lt - 4.9 - d_i * 0.8) / 0.8)
        dev = lerp(lerp(lerp(0.0, K[i], p1), V[i], p2), S_[i], p3)
        r = R * (1 + clamp(sc * dev, -0.62, 0.45))
        col = lerp_rgb(lerp_rgb(lerp_rgb(INK, MUTED, p1), RED, p2), ORANGE, p3)
        # arrival stagger around the ring
        pa = eoback((lt - 0.15 - i * 0.004) / 0.4)
        if pa <= 0.01:
            continue
        r *= clamp(pa, 0, 1.1)
        x1, y1 = cx + r * math.cos(ang[i]), cy + r * math.sin(ang[i])
        rgba(ctx, col, 0.30 * ra)
        ctx.set_line_width(1.8)
        ctx.move_to(cx, cy)
        ctx.line_to(x1, y1)
        ctx.stroke()
        rgba(ctx, col, ra)
        ctx.new_path()
        ctx.arc(x1, y1, 6.5, 0, 2 * math.pi)
        ctx.fill()
    glow_dot(ctx, cx, cy, 9, INK, ra)
    # method label
    lab = ("original keys", INK) if lt < 1.0 else (("KIVI", MUTED) if lt < 2.8 else (("KVarN", RED) if lt < 4.8 else ("STCQuant", ORANGE)))
    t_lab = 0.0 if lt < 1.0 else (1.0 if lt < 2.8 else (2.8 if lt < 4.8 else 4.8))
    text(ctx, lab[0], 140, 235, 64, lab[1], eoback((lt - t_lab) / 0.35) if t_lab > 0 else ra, align="left")
    # leaderboard bars (mean length error, from the benchmark file)
    rows = [("KIVI", MUTED, HIST["kivi_mean"], 1.1), ("KVarN", RED, HIST["kvarn_mean"], 2.9), ("STCQuant", ORANGE, HIST["stc_mean"], 4.9)]
    bx0, scale_px = 1060.0, 200.0
    text(ctx, "mean key length error", bx0 + 20, 262, 40, MUTED, eio((lt - 1.0) / 0.5), align="left", bold=False)
    for k, (name, col, val, t0) in enumerate(rows):
        y = 350 + k * 105
        pa = eoback((lt - t0) / 0.45)
        if pa <= 0.01:
            continue
        pa = clamp(pa)
        text(ctx, name, bx0, y, 40, col, pa, align="left")
        grow = eio((lt - t0 - 0.1) / 0.8)
        rrect(ctx, bx0 + 250, y - 24, max(5.0, val * scale_px * grow), 48, 12)
        rgba(ctx, col, 0.9 * pa)
        ctx.fill()
        text(ctx, f"{val * grow:.3f}" if val < 0.1 else f"{val * grow:.2f}", bx0 + 250 + max(5.0, val * scale_px * grow) + 20, y, 40, col, pa, align="left", mono=True)
    if lt > 5.4:
        p = eoback((lt - 5.4) / 0.45)
        pct = HIST["exact"] * eoexp((lt - 5.4) / 0.9)
        text(ctx, f"{pct:.0f}%", 1250, 715, 140, INK, clamp(p), mono=True)
        text(ctx, "of keys have", 1250, 815, 40, MUTED, clamp(p))
        text(ctx, "exact length", 1250, 865, 40, INK, clamp(p))
    if lt > 7.0:
        p = eoback((lt - 7.0) / 0.45)
        ratio = HIST["kvarn_mean"] / HIST["stc_mean"] * eoexp((lt - 7.0) / 0.9)
        text(ctx, f"{ratio:.0f}x", 1660, 715, 140, ORANGE, clamp(p), mono=True)
        text(ctx, "lower error", 1660, 815, 40, INK, clamp(p))
        text(ctx, "than prior methods", 1660, 865, 40, MUTED, clamp(p))
    tex(ctx, "sol", 540, 955, 0.5, eio((lt - 5.0) / 0.6))


def _blocks(ctx, right, n, pitch, w, y, h, col, a, xlo, xhi):
    """Row of n packets, right edge at `right`, clipped to the pipe segment [xlo, xhi]."""
    ctx.save()
    ctx.rectangle(xlo, y - h, xhi - xlo, 2 * h)
    ctx.clip()
    for k in range(n):
        x1 = right - k * pitch
        rrect(ctx, x1 - w, y - h / 2, w, h, 8)
        rgba(ctx, col, a)
        ctx.fill()
    ctx.restore()


def scene_fused(ctx, lt, pulse):
    """Memory-to-GPU highway race. Same pipe, same bandwidth. Finish order is driven by the measured 32K decode
    times (benchmarks/results/flashdecode_vs_kvarn_3090.json): STCQuant 300.0 us, FP16 349.2 us, KVarN 731.1 us."""
    if lt < 4.8:
        headline(ctx, [("Smaller", INK), ("should", INK), ("mean", INK), ("slower.", RED), ("Right?", MUTED)], lt, 112, 90, 0.1, 4.7)
    else:
        headline(ctx, [("Not", INK), ("when", INK), ("you", INK), ("unpack", ORANGE), ("in", INK), ("the", INK), ("core", ORANGE)], lt, 112, 84, 4.9)
    us_fp, us_kv, us_st = HIST_US
    p = max(0.0, (lt - RACE_S) / RACE_T0)           # race clock in FP16-lane units
    U_kv, U_st = us_kv / us_fp, us_st / us_fp
    xA, xB, xG = 260.0, 1540.0, 980.0
    L_s, L_b = 192.0, 1016.0
    lanes = [(330.0, "FP16", MUTED, "5.3x the bytes"), (590.0, "Other quantizers", RED, "19% bytes, unpack first"), (850.0, "STCQuant", ORANGE, "19% bytes, unpack in the core")]
    ga = eio(lt / 0.7)
    # memory and GPU core
    rrect(ctx, 40, 235, 190, 700, 20)
    rgba(ctx, SURFACE, 0.85 * ga)
    ctx.fill_preserve()
    rgba(ctx, ESPRESSO, ga)
    ctx.set_line_width(3)
    ctx.stroke()
    for k in range(8):
        rrect(ctx, 62, 262 + k * 83, 146, 52, 10)
        rgba(ctx, ESPRESSO, 0.16 * ga)
        ctx.fill()
    text(ctx, "Memory", 135, 205, 40, INK, ga)
    rrect(ctx, 1560, 235, 330, 700, 20)
    rgba(ctx, SURFACE, 0.85 * ga)
    ctx.fill_preserve()
    rgba(ctx, ESPRESSO, ga)
    ctx.stroke()
    for gx_ in range(8):
        for gy_ in range(17):
            rrect(ctx, 1578 + gx_ * 38, 252 + gy_ * 40, 30, 30, 6)
            rgba(ctx, ESPRESSO, 0.07 * ga)
            ctx.fill()
    text(ctx, "GPU core", 1725, 205, 40, INK, ga)
    # finish line
    rgba(ctx, INK, 0.45 * ga)
    ctx.set_dash([10, 10])
    ctx.set_line_width(3)
    ctx.move_to(xB + 10, 250)
    ctx.line_to(xB + 10, 920)
    ctx.stroke()
    ctx.set_dash([])
    ends = [1.0, U_kv, U_st]
    names = ["2nd", "3rd", "1st"]
    for li, (y, name, col, sub) in enumerate(lanes):
        a_l = eoback((lt - 0.3 - li * 0.2) / 0.4)
        if a_l <= 0.01:
            continue
        a_l = clamp(a_l)
        # pipe
        rrect(ctx, xA, y - 40, xB + 20 - xA, 80, 18)
        rgba(ctx, SURFACE, 0.55 * a_l)
        ctx.fill_preserve()
        rgba(ctx, ESPRESSO, 0.55 * a_l)
        ctx.set_line_width(2)
        ctx.stroke()
        text(ctx, name, xA + 6, y - 82, 44, col, a_l, align="left")
        text(ctx, sub, xA + 18 + text_w(ctx, name, 44), y - 82, 34, MUTED, a_l, align="left", bold=False)
        if li == 0:   # FP16: one heavy train
            e = lerp(xA, xB + L_b, clamp(p))
            _blocks(ctx, e, 4, 254.0, 246.0, y, 62, MUTED, 0.85 * a_l, xA, xB + 20)
        elif li == 1:  # others: zip, inflate, U-turn, crawl
            s1, s2, s3 = 0.314, 0.534, U_kv - 1.0
            ry = y + 95
            if p < s1:
                _blocks(ctx, lerp(xA, xG, p / s1), 4, 48.0, 40.0, y, 40, ESPRESSO, a_l, xA, xG)
            elif p < s2:
                k = eio((p - s1) / (s2 - s1))
                pitch = lerp(48.0, 254.0, k)
                _blocks(ctx, xG, 4, pitch, pitch - 8, y, lerp(40, 62, k), lerp_rgb(ESPRESSO, RED, k), a_l, xA, xG)
                text(ctx, "x5.3", xG - 12, y - 82 - 4, 50, RED, a_l * clamp(k * 2), align="right", mono=True)
            elif p < s3:
                f = (p - s2) / (s3 - s2)
                yy = lerp(y, ry, eio(f * 5))
                _blocks(ctx, lerp(xG, xA, f), 4, 254.0, 246.0, yy, 62, RED, 0.9 * a_l, xA, xG + 10)
            else:
                e = lerp(xA, xB + L_b, clamp((p - s3) / 1.0))
                _blocks(ctx, e, 4, 254.0, 246.0, y, 62, RED, 0.9 * a_l, xA, xB + 20)
            # gate + return rail
            rrect(ctx, xG + 4, y - 62, 18, 124, 8)
            rgba(ctx, RED, 0.95 * a_l)
            ctx.fill()
            if s2 - 0.02 < p < s3 + 0.05:
                rgba(ctx, RED, 0.45 * a_l)
                ctx.set_dash([10, 10])
                ctx.set_line_width(3)
                ctx.move_to(xA, ry)
                ctx.line_to(xG, ry)
                ctx.stroke()
                ctx.set_dash([])
                text(ctx, "extra round trip to memory", xG + 50, ry, 40, RED, a_l, align="left", mono=False)
        else:          # STCQuant: tiny stream straight through, unfolds in the core
            trav = 0.64
            if p <= trav:
                _blocks(ctx, lerp(xA, xB + L_s, p / trav), 4, 48.0, 40.0, y, 40, ORANGE, a_l, xA, xB + 20)
            if p > trav:
                f = clamp((p - trav) / (U_st - trav))
                bits, lv = ENC["best"], ENC["best_lv"]
                q = (0.7, -1.1, 0.4, 0.9)
                acc = 0.0
                for k in range(4):
                    cx_ = 1615 + k * 78
                    fk = clamp(f * 4.0 - k * 0.7)
                    text(ctx, f"{int(bits[k]):02b}", cx_, y - 52, 27, ORANGE, a_l * (1 - eio(fk * 2)), mono=True)
                    text(ctx, f"{lv[k]:.1f}", cx_, y - 52 + 36 * clamp(fk * 2), 27, INK, a_l * eio(fk * 2), mono=True)
                    prod = lv[k] * q[k]
                    acc += prod * clamp((fk - 0.5) * 2)
                    text(ctx, f"{prod:.1f}", cx_, y + 20, 27, ORANGE, a_l * clamp((fk - 0.5) * 2), mono=True)
                text(ctx, f"score {acc:.2f}", 1725, y + 68, 34, ORANGE, a_l * clamp(f * 3), mono=True)
        # finish badge
        if p >= ends[li]:
            pb = eoback((p - ends[li]) / 0.12)
            spd = us_fp / (us_fp, us_kv, us_st)[li]
            text(ctx, f"{names[li]}   {spd:.2f}x", xB - 4, y - 82, 48, col, clamp(pb), align="right", mono=True)
            ring = clamp((p - ends[li]) / 0.25)
            if 0 < ring < 1 and li == 2:
                rgba(ctx, ORANGE, (1 - ring) * 0.8)
                ctx.set_line_width(6 * (1 - ring))
                ctx.new_path()
                ctx.arc(xB + 10, y, 30 + 120 * ring, 0, 2 * math.pi)
                ctx.stroke()
    if lt > RACE_S + RACE_T0 * U_st + 0.6:
        pv = eoback((lt - RACE_S - RACE_T0 * U_st - 0.6) / 0.4)
        text(ctx, f"{us_fp / us_st:.2f}x faster than FP16", 470, 992, 56, ORANGE, clamp(pv))
        text(ctx, f"{us_kv / us_st:.2f}x faster than other quantizers", 1330, 992, 56, INK, clamp(pv))


def scene_finale(ctx, lt, pulse):
    """Quiet two-zone ending card. Left: the integer lattice settles into a crisp rotating sphere. Right: lockup and sign-off."""
    a_s = eio(lt / 0.8)
    lit = int(220 * eio((lt - 0.3) / 2.0))
    sphere(ctx, 500.0, 540.0, 300.0, 0.2 + lt * 0.35, 0.3, ORANGE, a_s, True, n_lat=7, n_lon=10, lit=lit)
    x0 = 970.0
    text(ctx, "STCQuant", x0, 400, 150, INK, eio((lt - 1.2) / 0.6), align="left", sc=1.0)
    text(ctx, "A sphere built from integers.", x0 + 4, 545, 58, MUTED, eio((lt - 2.4) / 0.6), align="left", bold=False)
    text(ctx, "stcquant.ohrats.party", x0 + 4, 640, 54, ORANGE, eio((lt - 3.4) / 0.6), align="left", mono=True)
    sa = eio((lt - 4.4) / 0.7)
    rgba(ctx, ESPRESSO, 0.5 * sa)
    ctx.set_line_width(2)
    ctx.move_to(x0 + 4, 790)
    ctx.line_to(1830, 790)
    ctx.stroke()
    logo(ctx, x0 + 40, 880, 76, sa)
    text(ctx, "OhRats Technologies", x0 + 100, 880, 44, INK, sa, align="left", mono=True, bold=False)


SCENES = [scene_hook, scene_rotate, scene_cube, scene_encode, scene_scale, scene_fused, scene_finale]


# ----------------------------------------------------------------------------- frame
def beat_pulse(t):
    return 0.0   # camera and background no longer react to the beat


def render_frame(fi: int):
    t = fi / FPS
    pulse = beat_pulse(t)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    fo = cairo.FontOptions()
    fo.set_hint_style(cairo.HINT_STYLE_NONE)
    fo.set_hint_metrics(cairo.HINT_METRICS_OFF)
    fo.set_antialias(cairo.ANTIALIAS_GRAY)
    ctx.set_font_options(fo)
    ctx.scale(S, S)
    si = max(i for i in range(7) if t >= B[i])
    lt = t - B[si]
    # camera: slow push-in, snap-in on each cut, beat thump, shake right after cuts
    z = 1.0   # steady framing: no push-in, no cut snap
    sx = sy = 0.0
    background(ctx, t, pulse)
    ctx.save()
    ctx.translate(LW / 2, 0)
    ctx.scale(SAFE_K, SAFE_K)   # keeps all text above the player scrub bar (y <= ~940)
    ctx.translate(-LW / 2, 0)
    SCENES[si](ctx, lt * TS[si], pulse)
    ctx.restore()
    # fade-out on the last 0.8 s
    if t > DURATION - 0.8:
        ctx.set_source_rgba(BG[0], BG[1], BG[2], clamp((t - (DURATION - 0.8)) / 0.8))
        ctx.paint()
    return bytes(surf.get_data())


def main() -> None:
    global W, H, FPS, S
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--stills", type=str, default="")
    args = ap.parse_args()
    if args.final:
        W, H, FPS, S = 1920, 1080, 60, 1.0
    else:
        W, H, FPS, S = 960, 540, 24, 0.5
    WORK.mkdir(parents=True, exist_ok=True)
    render_tex()
    if not args.stills:
        build_audio()
    init_globals()

    if args.stills:
        out = WORK / "stills"
        out.mkdir(exist_ok=True)
        for s in args.stills.split(","):
            fi = int(float(s) * FPS)
            raw = render_frame(fi)
            surf = cairo.ImageSurface.create_for_data(bytearray(raw), cairo.FORMAT_ARGB32, W, H)
            surf.write_to_png(str(out / f"t{float(s):05.2f}.png"))
        print("stills ->", out)
        return

    n_frames = int(DURATION * FPS)
    out_path = OUT_FINAL if args.final else OUT_DRAFT
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(AUDIO_WAV), "-c:v", "libx264", "-preset", "slow" if args.final else "veryfast",
           "-crf", "16" if args.final else "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
           "-shortest", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    with mp.get_context("fork").Pool(min(16, mp.cpu_count() or 4)) as pool:
        for i, raw in enumerate(pool.imap(render_frame, range(n_frames), chunksize=8)):
            proc.stdin.write(raw)
            if (i + 1) % (FPS * 10) == 0:
                print(f"  {(i + 1) / FPS:.0f}s / {DURATION:.0f}s", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"done: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

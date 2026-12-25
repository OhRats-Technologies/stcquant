#!/usr/bin/env python3
"""Render site/video/water-launch.html to a 1080p MP4 (or QA stills) via headless Chromium + ffmpeg.

Works with zero extra pip installs using `.venv-qwen4/bin/python` (aiohttp + system chromium),
and also automatically supports Playwright if installed.

Usage:
  .venv-qwen4/bin/python scripts/publish/render_launch_video.py --stills 120,450,780,1200,1560,1920,2280,2640,3000,3360,3780,4050,4350
  .venv-qwen4/bin/python scripts/publish/render_launch_video.py --out /tmp/water_launch.mp4 --fps 30
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SITE_VIDEO = ROOT / "site" / "video"
DEFAULT_OUT = Path("/tmp/water_launch.mp4")

CUTS = [0.0, 8.0, 20.0, 32.0, 46.0, 58.0, 70.0, 82.0, 94.0, 106.0, 118.0, 132.0, 140.0]
CHORDS = [
    [174.61, 220.00, 261.63, 329.63],
    [146.83, 220.00, 261.63, 329.63],
    [130.81, 196.00, 246.94, 293.66],
    [174.61, 261.63, 329.63, 392.00],
    [196.00, 246.94, 293.66, 392.00],
    [164.81, 246.94, 293.66, 392.00],
    [146.83, 220.00, 261.63, 349.23],
    [174.61, 220.00, 293.66, 392.00],
    [196.00, 261.63, 329.63, 392.00],
    [174.61, 261.63, 329.63, 440.00],
    [220.00, 261.63, 329.63, 392.00],
    [174.61, 261.63, 349.23, 440.00],
    [174.61, 220.00, 261.63, 329.63],
]


def synthesize_score_wav(out_wav: Path, duration_sec: float = 150.0, sr: int = 48000) -> None:
    """Synthesize a warm, subtle minimalist score with chimes aligned to chapter cuts."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    for i, start in enumerate(CUTS):
        if start >= duration_sec:
            break
        end = min(duration_sec, CUTS[i + 1] if i + 1 < len(CUTS) else duration_sec)
        s0 = max(0, int((start - 0.8) * sr))
        s1 = min(n, int((end + 0.8) * sr))
        lt = t[s0:s1] - start
        seg_len = end - start
        env = np.ones_like(lt)
        fade_in = 1.2 if i > 0 else 0.9
        fade_out = 1.6 if i == len(CUTS) - 1 else 1.2
        in_mask = lt < fade_in
        denom_in = fade_in + (0.8 if i > 0 else 0.0)
        env[in_mask] = 0.5 * (1.0 - np.cos(np.pi * np.clip((lt[in_mask] + (0.8 if i > 0 else 0.0)) / denom_in, 0, 1)))
        out_start = seg_len - (fade_out - 0.8 if i < len(CUTS) - 1 else fade_out)
        out_mask = lt > out_start
        env[out_mask] *= 0.5 * (1.0 + np.cos(np.pi * np.clip((lt[out_mask] - out_start) / fade_out, 0, 1)))

        energy = 0.65 if i in (0, 12) else (0.88 if i in (9, 10, 11) else 0.78)
        chord = CHORDS[i]
        sig_l = np.zeros_like(lt)
        sig_r = np.zeros_like(lt)
        for k, freq in enumerate(chord):
            detune = 1.0 + (k - 1.5) * 0.0018
            pan = 0.35 + 0.3 * (k / max(1, len(chord) - 1))
            tone = (
                0.70 * np.sin(2 * np.pi * freq * detune * lt)
                + 0.16 * np.sin(2 * np.pi * 2 * freq * lt + 0.3)
                + 0.05 * np.sin(2 * np.pi * 3 * freq * lt + 0.7)
            )
            lfo = 0.92 + 0.08 * np.sin(2 * np.pi * (0.18 + 0.04 * k) * lt + k)
            sig_l += tone * lfo * (1.0 - pan)
            sig_r += tone * lfo * pan
        left[s0:s1] += sig_l * env * energy * 0.065
        right[s0:s1] += sig_r * env * energy * 0.065

    beat = 60.0 / 112.0
    t_beat = 0.5
    while t_beat < duration_sec - 3.5:
        idx = int(t_beat * sr)
        ci = max(0, int(np.searchsorted(CUTS, t_beat, side="right")) - 1)
        chord = CHORDS[ci]
        beat_num = int(round(t_beat / beat))
        if 2 <= ci <= 11 and beat_num % 2 == 0:
            plen = int(0.18 * sr)
            if idx + plen < n:
                pt = np.arange(plen, dtype=np.float64) / sr
                pitch = 92.0 * np.exp(-pt * 24.0) + 46.0
                phase = 2 * np.pi * np.cumsum(pitch) / sr
                kick = np.sin(phase) * np.exp(-pt * 18.0) * (0.11 if ci in (9, 10, 11) else 0.07)
                left[idx:idx + plen] += kick
                right[idx:idx + plen] += kick
        if 1 <= ci <= 11:
            note_hz = chord[beat_num % len(chord)] * (2.0 if beat_num % 4 == 3 else 1.0)
            nlen = int(0.42 * sr)
            if idx + nlen < n:
                nt = np.arange(nlen, dtype=np.float64) / sr
                env_n = (1.0 - np.exp(-nt * 220.0)) * np.exp(-nt * 9.5)
                pluck = (np.sin(2 * np.pi * note_hz * nt) + 0.25 * np.sin(2 * np.pi * 2 * note_hz * nt)) * env_n
                pan = 0.3 + 0.4 * ((beat_num % 3) / 2.0)
                amp = 0.055 if ci in (9, 10, 11) else 0.036
                left[idx:idx + nlen] += pluck * amp * (1.0 - pan)
                right[idx:idx + nlen] += pluck * amp * pan
        t_beat += beat

    for i, cut in enumerate(CUTS):
        if cut == 0.0 or cut >= duration_sec:
            continue
        idx = int(cut * sr)
        chord = CHORDS[i]
        clen = int(1.35 * sr)
        if idx + clen < n:
            ct = np.arange(clen, dtype=np.float64) / sr
            env_c = (1.0 - np.exp(-ct * 180.0)) * np.exp(-ct * 4.2)
            chime = (0.65 * np.sin(2 * np.pi * chord[2] * 2.0 * ct) + 0.45 * np.sin(2 * np.pi * chord[3] * 2.0 * ct)) * env_c
            left[idx:idx + clen] += chime * 0.068
            right[idx:idx + clen] += chime * 0.068

    fi = int(0.4 * sr)
    fo = int(min(2.5, duration_sec * 0.25) * sr)
    left[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
    right[:fi] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))
    left[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))
    right[-fo:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fo) / fo))

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo *= (10 ** (-2.5 / 20.0)) / peak
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def start_local_server(directory: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


async def render_via_cdp(
    url: str,
    width: int,
    height: int,
    fps: int,
    out_mp4: Path | None,
    stills: list[int] | None,
    stills_dir: Path,
    frame_start: int,
    frame_end: int | None,
    with_audio: bool,
) -> None:
    import aiohttp

    chromium = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
    if not chromium:
        raise RuntimeError("No chromium binary found on PATH")

    # Pick a free debugging port
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        debug_port = s.getsockname()[1]

    user_data = tempfile.mkdtemp(prefix="water_cdp_")
    proc = subprocess.Popen(
        [
            chromium,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu-sandbox",
            "--disable-dev-shm-usage",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            f"--window-size={width},{height}",
            f"--user-data-dir={user_data}",
            f"--remote-debugging-port={debug_port}",
            url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        async with aiohttp.ClientSession() as session:
            # Wait for DevTools page target
            ws_url = None
            for _ in range(80):
                try:
                    async with session.get(f"http://127.0.0.1:{debug_port}/json/list", timeout=1) as resp:
                        pages = await resp.json()
                        for p in pages:
                            if p.get("type") == "page" and "webSocketDebuggerUrl" in p:
                                ws_url = p["webSocketDebuggerUrl"]
                                break
                        if ws_url:
                            break
                except Exception:
                    await asyncio.sleep(0.1)
            if not ws_url:
                raise RuntimeError("Could not connect to Chromium DevTools target")

            async with session.ws_connect(ws_url, max_msg_size=64 * 1024 * 1024) as ws:
                msg_id = 0

                async def eval_js(expr: str):
                    nonlocal msg_id
                    msg_id += 1
                    cid = msg_id
                    await ws.send_json({
                        "id": cid,
                        "method": "Runtime.evaluate",
                        "params": {"expression": expr, "returnByValue": True, "awaitPromise": True},
                    })
                    while True:
                        msg = await ws.receive_json()
                        if msg.get("id") == cid:
                            res = msg.get("result", {})
                            if "exceptionDetails" in res:
                                raise RuntimeError(f"JS error: {res['exceptionDetails']}")
                            return res.get("result", {}).get("value")

                # Wait for animation metadata + logo image
                for _ in range(100):
                    ready = await eval_js("Boolean(window.__getVideoMeta && window.__seekToFrame)")
                    if ready:
                        break
                    await asyncio.sleep(0.05)
                await eval_js("new Promise(r => setTimeout(r, 150))")
                meta = await eval_js("window.__getVideoMeta()")
                total_frames = int(round(meta["durationSec"] * fps))
                print(f"[render] loaded meta: {meta['width']}x{meta['height']} dur={meta['durationSec']}s total={total_frames} frames @ {fps}fps")

                if stills:
                    stills_dir.mkdir(parents=True, exist_ok=True)
                    for fidx in stills:
                        data_url = await eval_js(
                            f"window.__seekToFrame({fidx}, {fps});"
                            "document.getElementById('wl-canvas').toDataURL('image/png');"
                        )
                        raw = base64.b64decode(data_url.split(",", 1)[1])
                        out_p = stills_dir / f"frame_{fidx:04d}.png"
                        out_p.write_bytes(raw)
                        print(f"[still] wrote {out_p} ({len(raw)} bytes)")
                    return

                assert out_mp4 is not None
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                f0 = max(0, frame_start)
                f1 = min(total_frames, frame_end if frame_end is not None else total_frames)
                n_frames = f1 - f0

                wav_path = None
                if with_audio:
                    wav_path = Path(tempfile.mktemp(suffix=".wav", prefix="water_score_"))
                    synthesize_score_wav(wav_path, duration_sec=meta["durationSec"])
                    print(f"[audio] synthesized score {wav_path}")

                ff_cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                    "-f", "image2pipe", "-vcodec", "png", "-r", str(fps), "-i", "-",
                ]
                if wav_path:
                    ff_cmd += ["-ss", f"{f0 / fps:.3f}", "-i", str(wav_path), "-shortest"]
                ff_cmd += [
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                ]
                if wav_path:
                    ff_cmd += ["-c:a", "aac", "-b:a", "192k"]
                ff_cmd.append(str(out_mp4))

                ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
                assert ff.stdin is not None
                t0 = time.monotonic()
                for idx, fidx in enumerate(range(f0, f1)):
                    data_url = await eval_js(
                        f"window.__seekToFrame({fidx}, {fps});"
                        "document.getElementById('wl-canvas').toDataURL('image/png');"
                    )
                    ff.stdin.write(base64.b64decode(data_url.split(",", 1)[1]))
                    if (idx + 1) % 150 == 0 or (idx + 1) == n_frames:
                        dt = time.monotonic() - t0
                        rate = (idx + 1) / max(1e-6, dt)
                        eta = (n_frames - (idx + 1)) / max(1e-6, rate)
                        print(f"[render] {idx + 1}/{n_frames} ({rate:.1f} fps, ETA {eta:.0f}s)", flush=True)

                ff.stdin.close()
                rc = ff.wait()
                if wav_path and wav_path.exists():
                    wav_path.unlink()
                if rc != 0:
                    raise RuntimeError(f"ffmpeg exited with code {rc}")
                print(f"[done] wrote {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MB)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render site/video/water-launch.html to MP4 or QA stills.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second")
    parser.add_argument("--width", type=int, default=1920, help="Viewport width")
    parser.add_argument("--height", type=int, default=1080, help="Viewport height")
    parser.add_argument("--start", type=int, default=0, help="First frame index")
    parser.add_argument("--end", type=int, default=None, help="Exclusive last frame index")
    parser.add_argument("--stills", type=str, default="", help="Comma-separated frame indices to save as PNGs")
    parser.add_argument("--stills-dir", type=Path, default=Path("/tmp/water_launch_stills"), help="Directory for QA stills")
    parser.add_argument("--no-audio", action="store_true", help="Skip synthesized soundtrack")
    args = parser.parse_args()

    stills = [int(x.strip()) for x in args.stills.split(",") if x.strip()] if args.stills else None
    httpd, port = start_local_server(SITE_VIDEO)
    try:
        url = f"http://127.0.0.1:{port}/water-launch.html?capture=1"
        asyncio.run(
            render_via_cdp(
                url=url,
                width=args.width,
                height=args.height,
                fps=args.fps,
                out_mp4=None if stills else args.out,
                stills=stills,
                stills_dir=args.stills_dir,
                frame_start=args.start,
                frame_end=args.end,
                with_audio=not args.no_audio,
            )
        )
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()

"""Muse-Glimmer vision preprocessing and lazy CPU-resident vision encoder (zero idle VRAM)."""

from __future__ import annotations

import base64
import io
import itertools
import json
import math
import os
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int) -> Tuple[int, int]:
    """Pick the integer patch grid closest to the input aspect ratio under the token cap."""
    ideal_patches_height = height / patch_size
    ideal_patches_width = width / patch_size
    ratio = ideal_patches_width / ideal_patches_height if ideal_patches_height > 0 else 1.0
    if ideal_patches_height * ideal_patches_width > max_tokens:
        ideal_patches_height = (max_tokens / ratio) ** 0.5
        ideal_patches_width = ideal_patches_height * ratio
    candidates = list(
        set(
            itertools.product(
                [math.floor(ideal_patches_height), math.ceil(ideal_patches_height)],
                [math.floor(ideal_patches_width), math.ceil(ideal_patches_width)],
            )
        )
    )
    candidates = [
        (ph, pw)
        for ph, pw in candidates
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_patches_height)), max(1, round(ideal_patches_width)))]
    ph, pw = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return ph * patch_size, pw * patch_size


def load_image_source(src: str) -> Image.Image:
    """Load an RGB PIL image from a data URI, local path/file URI, or HTTP(S) URL."""
    s = src.strip()
    if s.startswith("data:"):
        header, sep, payload = s.partition(",")
        if not sep:
            raise ValueError("Invalid data URI for image input.")
        if ";base64" in header.lower():
            raw = base64.b64decode(payload)
        else:
            raw = payload.encode("utf-8")
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if s.startswith("file://"):
        path = s[len("file://"):]
        return Image.open(path).convert("RGB")
    if s.startswith("http://") or s.startswith("https://"):
        req = urllib.request.Request(s, headers={"User-Agent": "water-server/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if os.path.isfile(s):
        return Image.open(s).convert("RGB")
    raise ValueError(f"Unsupported image source: {s[:80]!r}")


def preprocess_muse_images(
    images: List[Image.Image],
    proc_cfg: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.LongTensor, List[int]]:
    """Preprocess PIL images into MuseGlimmer (pixel_values, image_grid_thw, num_image_tokens).

    Pure PIL + NumPy + PyTorch implementation matching MuseGlimmerImageProcessor without torchvision.
    """
    ip_cfg = (proc_cfg or {}).get("image_processor", proc_cfg or {})
    patch_size = int(ip_cfg.get("patch_size", 14))
    temporal_patch_size = int(ip_cfg.get("temporal_patch_size", 2))
    merge_size = int(ip_cfg.get("merge_size", 2))
    max_image_tokens = int(ip_cfg.get("max_image_tokens", 4096))
    rescale_factor = float(ip_cfg.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(ip_cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(ip_cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    merge_sq = merge_size * merge_size

    all_patches: List[torch.Tensor] = []
    grids: List[List[int]] = []
    token_counts: List[int] = []

    for img in images:
        rgb = img.convert("RGB")
        w, h = rgb.size
        target_h, target_w = smart_resize(
            height=h,
            width=w,
            patch_size=patch_size * merge_size,
            max_tokens=max_image_tokens,
        )
        if (target_w, target_h) != (w, h):
            rgb = rgb.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) * rescale_factor  # (H, W, 3)
        arr = np.transpose(arr, (2, 0, 1))  # (3, H, W)
        arr = (arr - mean) / std
        t = torch.from_numpy(arr.copy())  # (3, H, W)

        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        # Layout matches MuseGlimmerImageProcessor.patchify: (seq_len, temporal * channel * ph * pw)
        patches = t.view(3, grid_h, patch_size, grid_w, patch_size)
        patches = patches.permute(1, 3, 0, 2, 4)  # (gh, gw, C, ph, pw)
        flat = (
            patches.unsqueeze(2)
            .expand(-1, -1, temporal_patch_size, -1, -1, -1)
            .reshape(grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size)
        )
        all_patches.append(flat)
        grids.append([1, grid_h, grid_w])
        token_counts.append((grid_h * grid_w) // merge_sq)

    pixel_values = torch.cat(all_patches, dim=0)
    image_grid_thw = torch.tensor(grids, dtype=torch.long)
    return pixel_values, image_grid_thw, token_counts


def _materialize_video_path(src: str) -> Tuple[str, bool]:
    """Return (local_path, should_delete) for a video data URI, path, file URI, or HTTP URL."""
    s = src.strip()
    if s.startswith("data:"):
        header, sep, payload = s.partition(",")
        if not sep:
            raise ValueError("Invalid data URI for video input.")
        mime = header[5:].split(";", 1)[0].lower()
        ext = ".mp4"
        if "webm" in mime:
            ext = ".webm"
        elif "quicktime" in mime or "mov" in mime:
            ext = ".mov"
        elif "mkv" in mime or "matroska" in mime:
            ext = ".mkv"
        raw = base64.b64decode(payload) if ";base64" in header.lower() else payload.encode("utf-8")
        fd, tmp_path = tempfile.mkstemp(prefix="water_vid_", suffix=ext)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
        except Exception:
            os.unlink(tmp_path)
            raise
        return tmp_path, True
    if s.startswith("file://"):
        path = s[len("file://"):]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video file not found: {path}")
        return path, False
    if s.startswith("http://") or s.startswith("https://"):
        req = urllib.request.Request(s, headers={"User-Agent": "water-server/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        fd, tmp_path = tempfile.mkstemp(prefix="water_vid_", suffix=".mp4")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
        except Exception:
            os.unlink(tmp_path)
            raise
        return tmp_path, True
    if os.path.isfile(s):
        return s, False
    raise ValueError(f"Unsupported video source: {s[:80]!r}")


def _probe_video_metadata(path: str) -> Tuple[int, int, float, float]:
    """Return (width, height, fps, duration_s) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
        "-of", "json",
        path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip()}")
    info = json.loads(res.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise ValueError("No video stream found in input.")
    st = streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid video dimensions: {w}x{h}")
    rfr = str(st.get("r_frame_rate") or "24/1")
    if "/" in rfr:
        num_s, den_s = rfr.split("/", 1)
        den = float(den_s) or 1.0
        fps = float(num_s) / den
    else:
        fps = float(rfr)
    if fps <= 0:
        fps = 24.0
    dur = st.get("duration") or (info.get("format") or {}).get("duration")
    duration_s = float(dur) if dur is not None else 0.0
    return w, h, fps, max(0.0, duration_s)


def load_video_frames(
    src: str,
    target_fps: float = 2.0,
    max_frames: int = 96,
    temporal_patch_size: int = 2,
    target_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Image.Image], List[float]]:
    """Decode sampled RGB frames from a video source using ffmpeg + ffprobe."""
    path, should_delete = _materialize_video_path(src)
    try:
        w, h, src_fps, duration_s = _probe_video_metadata(path)
        out_w, out_h = target_size if target_size is not None else (w, h)
        eff_fps = float(target_fps) if target_fps > 0 else src_fps
        if duration_s > 0:
            est_frames = int(round(duration_s * eff_fps))
            # Cap sample rate if clip exceeds max_frames so we cover the full duration evenly.
            if est_frames > max_frames:
                eff_fps = max_frames / duration_s
        cmd = [
            "ffmpeg",
            "-v", "error",
            "-i", path,
            "-vf", f"fps={eff_fps:.6f},scale={out_w}:{out_h}:flags=lanczos",
            "-frames:v", str(int(max_frames)),
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {res.stderr.decode('utf-8', errors='replace').strip()}")
        frame_bytes = out_w * out_h * 3
        raw = res.stdout
        n_frames = len(raw) // frame_bytes
        if n_frames <= 0:
            raise ValueError("Decoded zero frames from video input.")
        frames = [
            Image.frombytes("RGB", (out_w, out_h), raw[i * frame_bytes : (i + 1) * frame_bytes])
            for i in range(n_frames)
        ]
        # Pad last frame to a multiple of temporal_patch_size (matches MuseGlimmerVideoProcessor).
        pad = (-len(frames)) % temporal_patch_size
        for _ in range(pad):
            frames.append(frames[-1])
        timestamps = [
            (i * duration_s / max(1, n_frames - 1)) if (duration_s > 0 and n_frames > 1) else (i / eff_fps)
            for i in range(len(frames))
        ]
        group_timestamps = timestamps[::temporal_patch_size]
        return frames, group_timestamps
    finally:
        if should_delete:
            try:
                os.unlink(path)
            except OSError:
                pass


def preprocess_muse_videos(
    video_sources: List[str],
    proc_cfg: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.LongTensor, List[dict]]:
    """Decode and preprocess videos into MuseGlimmer (pixel_values_videos, video_grid_thw, metas)."""
    vp_cfg = (proc_cfg or {}).get("video_processor", proc_cfg or {})
    patch_size = int(vp_cfg.get("patch_size", 14))
    temporal_patch_size = int(vp_cfg.get("temporal_patch_size", 2))
    merge_size = int(vp_cfg.get("merge_size", 2))
    max_video_frame_tokens = int(vp_cfg.get("max_video_frame_tokens", 256))
    target_fps = float(vp_cfg.get("fps", 2.0))
    # Cap default frame count to stay practical on a single 24 GB GPU while honoring processor_config.
    max_frames = min(int(vp_cfg.get("num_frames", 96)), 96)
    rescale_factor = float(vp_cfg.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(vp_cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(vp_cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    ts_fmt = str(vp_cfg.get("frame_timestamp_format", "Time: {timestamp:.1f}s"))
    merge_sq = merge_size * merge_size

    all_patches: List[torch.Tensor] = []
    grids: List[List[int]] = []
    metas: List[dict] = []

    for src in video_sources:
        path, should_delete = _materialize_video_path(src)
        try:
            w, h, _, _ = _probe_video_metadata(path)
            target_h, target_w = smart_resize(
                height=h,
                width=w,
                patch_size=patch_size * merge_size,
                max_tokens=max_video_frame_tokens,
            )
            frames, group_timestamps = load_video_frames(
                path,
                target_fps=target_fps,
                max_frames=max_frames,
                temporal_patch_size=temporal_patch_size,
                target_size=(target_w, target_h),
            )
        finally:
            if should_delete:
                try:
                    os.unlink(path)
                except OSError:
                    pass

        arr = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0) * rescale_factor
        arr = np.transpose(arr, (0, 3, 1, 2))  # (T, 3, H, W)
        arr = (arr - mean[None, ...]) / std[None, ...]
        vid = torch.from_numpy(arr.copy())

        num_frames = vid.shape[0]
        grid_t = num_frames // temporal_patch_size
        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        patches = vid.view(
            grid_t,
            temporal_patch_size,
            3,
            grid_h,
            patch_size,
            grid_w,
            patch_size,
        )
        # Matches MuseGlimmerVideoProcessor.patchify: (grid_t, grid_h, grid_w, tp, C, ph, pw)
        flat = patches.permute(0, 3, 5, 1, 2, 4, 6).reshape(
            grid_t * grid_h * grid_w,
            temporal_patch_size * 3 * patch_size * patch_size,
        )
        tokens_per_group = (grid_h * grid_w) // merge_sq
        all_patches.append(flat)
        grids.append([grid_t, grid_h, grid_w])
        metas.append({
            "n_groups": grid_t,
            "tokens_per_group": tokens_per_group,
            "timestamps": group_timestamps[:grid_t],
            "timestamp_format": ts_fmt,
            "total_tokens": grid_t * tokens_per_group,
        })

    pixel_values_videos = torch.cat(all_patches, dim=0)
    video_grid_thw = torch.tensor(grids, dtype=torch.long)
    return pixel_values_videos, video_grid_thw, metas


def find_muse_vision_source(model_dir: str) -> Optional[str]:
    """Return the directory containing Muse-Glimmer vision weights, or None if unavailable."""
    candidates = [model_dir]
    manifest_path = os.path.join(model_dir, "trellis2d_manifest.json")
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                src = json.load(f).get("source_model")
            if isinstance(src, str) and src and os.path.isdir(src):
                candidates.append(src)
        except Exception:
            pass
    for cand in candidates:
        idx_path = os.path.join(cand, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            try:
                with open(idx_path, "r", encoding="utf-8") as f:
                    wm = json.load(f).get("weight_map", {})
                if any(k.startswith("model.vision_tower.") for k in wm):
                    return cand
            except Exception:
                continue
        single_path = os.path.join(cand, "model.safetensors")
        if os.path.isfile(single_path):
            try:
                with open(single_path, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                if any(k.startswith("model.vision_tower.") for k in hdr):
                    return cand
            except Exception:
                continue
    return None


class MuseVisionEncoder(nn.Module):
    """CPU-resident Muse-Glimmer vision tower + adapter + projection.

    Keeps zero extra VRAM when idle. On image encoding requests, temporarily runs on CUDA
    (either whole tower if VRAM headroom permits, or streaming one layer at a time).
    """

    def __init__(self, source_dir: str, config, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerRMSNorm,
            MuseGlimmerVisionAdapter,
            MuseGlimmerVisionModel,
        )

        self.source_dir = source_dir
        self.config = config
        self.dtype = dtype
        self.merge_size = int(config.vision_config.merge_size)
        self.image_token_id = int(config.image_token_id)
        self._lock = threading.Lock()

        proc_path = os.path.join(source_dir, "processor_config.json")
        if os.path.isfile(proc_path):
            with open(proc_path, "r", encoding="utf-8") as f:
                self.proc_cfg = json.load(f)
        else:
            self.proc_cfg = {
                "image_processor": {
                    "patch_size": int(getattr(config.vision_config, "patch_size", 14)),
                    "temporal_patch_size": int(getattr(config.vision_config, "patch_temporal", 2)),
                    "merge_size": self.merge_size,
                    "max_image_tokens": 4096,
                    "rescale_factor": 1.0 / 255.0,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                }
            }

        t0 = time.time()
        with torch.device("meta"):
            self.vision_tower = MuseGlimmerVisionModel(config.vision_config)
            self.vision_adapter = MuseGlimmerVisionAdapter(config)
            self.vision_projection = nn.Linear(
                config.projector_hidden_size, config.text_config.hidden_size, bias=False
            )
            self.perception_emb_norm = MuseGlimmerRMSNorm(
                eps=config.text_config.rms_norm_eps, with_scale=False
            )

        self._load_weights_cpu(source_dir, dtype)
        self.eval()
        self.weight_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        ) + sum(b.numel() * b.element_size() for b in self.buffers())
        print(
            f"[vision] Loaded Muse-Glimmer vision encoder on CPU in {time.time() - t0:.1f}s "
            f"({self.weight_bytes / 1e9:.2f} GB BF16, 0 GB idle VRAM) from {source_dir}",
            flush=True,
        )

    def _load_weights_cpu(self, source_dir: str, dtype: torch.dtype) -> None:
        idx_path = os.path.join(source_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
            shard_to_keys: Dict[str, List[str]] = {}
            for k, shard in wm.items():
                if k.startswith("model.vision_"):
                    shard_to_keys.setdefault(shard, []).append(k)
        else:
            shard_to_keys = {"model.safetensors": []}

        # Materialize all parameter/buffer storage from safetensors on CPU
        loaded: Dict[str, torch.Tensor] = {}
        for shard, keys in shard_to_keys.items():
            path = os.path.join(source_dir, shard)
            with safe_open(path, framework="pt", device="cpu") as sf:
                target_keys = keys if keys else [k for k in sf.keys() if k.startswith("model.vision_")]
                for k in target_keys:
                    t = sf.get_tensor(k)
                    if t.is_floating_point():
                        t = t.to(dtype=dtype)
                    loaded[k[len("model."):]] = t

        def _assign(mod: nn.Module, prefix: str) -> None:
            for name, _ in mod.named_parameters(recurse=False):
                full_k = f"{prefix}.{name}" if prefix else name
                if full_k in loaded:
                    mod._parameters[name] = nn.Parameter(loaded[full_k], requires_grad=False)
            for name, buf in mod.named_buffers(recurse=False):
                full_k = f"{prefix}.{name}" if prefix else name
                if full_k in loaded:
                    mod._buffers[name] = loaded[full_k]
                elif buf is not None and buf.is_meta:
                    mod._buffers[name] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")
            for cname, child in mod.named_children():
                sub = f"{prefix}.{cname}" if prefix else cname
                _assign(child, sub)

        _assign(self, "")
        # Re-initialize non-persistent rotary embeddings on CPU (they were created on meta)
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionRotaryEmbedding
        self.vision_tower.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config=self.config.vision_config)

    @torch.no_grad()
    def _forward_vision_tower_streaming(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.LongTensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Stream vision encoder layers through GPU one at a time (~150 MiB peak VRAM)."""
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            get_vision_cu_seqlens,
            get_vision_position_ids,
            get_vision_window_index,
        )

        vt = self.vision_tower
        cu_seqlens = get_vision_cu_seqlens(grid_thw, kwargs={}).to(device)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=vt.spatial_merge_size,
            window_size=vt.window_size,
            patch_size=vt.patch_size,
            kwargs={},
        )
        window_index = window_index.to(device)
        cu_window_seqlens = cu_window_seqlens.to(device)

        pv = pixel_values.to(device=device, dtype=self.dtype)
        gthw = grid_thw.to(device=device)
        vt.patch_embedder.to(device)
        vt.ln_pre.to(device)
        vt.rotary_emb.to(device)
        try:
            hidden_states = vt.patch_embedder(pv, gthw)
            hidden_states = vt.ln_pre(hidden_states)
            hidden_states = hidden_states[window_index, :]
            pos_ids = get_vision_position_ids(
                grid_thw, spatial_merge_size=vt.spatial_merge_size, kwargs={}
            )
            pos_ids = pos_ids.flip(-1) + 1
            pos_ids = pos_ids.to(device)[window_index, :]
            position_embeddings = vt.rotary_emb(hidden_states, pos_ids)
        finally:
            vt.patch_embedder.to("cpu")
            vt.ln_pre.to("cpu")
            vt.rotary_emb.to("cpu")
        del pv

        cu_map = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }
        for i, block in enumerate(vt.layers):
            block.to(device)
            try:
                hidden_states = block(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    cu_seqlens=cu_map[vt.config.layer_types[i]],
                )
            finally:
                block.to("cpu")

        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :]
        vt.ln_post.to(device)
        try:
            hidden_states = vt.ln_post(hidden_states)
        finally:
            vt.ln_post.to("cpu")
        hidden_states = vt.pixel_shuffle(hidden_states, gthw)
        return hidden_states

    @torch.no_grad()
    def _encode_segments_on_gpu(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode each [1, H, W] frame segment independently to bound activation VRAM.

        MuseGlimmerVisionModel uses merge_temporal=False, so each temporal frame group is
        its own attention segment and encoding frames one at a time is mathematically exact.
        """
        out_parts: List[torch.Tensor] = []
        cursor = 0
        for row in image_grid_thw.tolist():
            t_dim, gh, gw = int(row[0]), int(row[1]), int(row[2])
            seg_patches = gh * gw
            g1 = torch.tensor([[1, gh, gw]], device=target_device, dtype=torch.long)
            for _ in range(t_dim):
                pv_s = pixel_values[cursor : cursor + seg_patches].to(
                    device=target_device, dtype=self.dtype
                )
                cursor += seg_patches
                vis_out = self.vision_tower(pixel_values=pv_s, grid_thw=g1)
                feats = self.vision_adapter(vis_out.last_hidden_state)
                feats = self.vision_projection(feats)
                feats = self.perception_emb_norm(feats)
                out_parts.append(feats.to(device=target_device, dtype=target_dtype))
                del pv_s, vis_out, feats
        return torch.cat(out_parts, dim=0).contiguous()

    @torch.no_grad()
    def encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode preprocessed image/video patches into concatenated LLM embeddings [total_tokens, hidden]."""
        with self._lock:
            free_b, _ = torch.cuda.mem_get_info(target_device)
            headroom_needed = self.weight_bytes + 768 * 1024 * 1024
            if free_b >= headroom_needed:
                self.to(target_device)
                try:
                    return self._encode_segments_on_gpu(
                        pixel_values, image_grid_thw, target_device, target_dtype
                    )
                finally:
                    self.to("cpu")
                    torch.cuda.empty_cache()

            # Tight-VRAM path: stream each vision layer through CUDA (~150 MiB peak overhead).
            # Process up to 4 temporal segments per pass so patch_embedder never OOMs on long videos.
            out_parts: List[torch.Tensor] = []
            cursor = 0
            seg_batch: List[Tuple[torch.Tensor, List[int]]] = []
            for row in image_grid_thw.tolist():
                t_dim, gh, gw = int(row[0]), int(row[1]), int(row[2])
                seg_patches = gh * gw
                for _ in range(t_dim):
                    seg_batch.append((pixel_values[cursor : cursor + seg_patches], [1, gh, gw]))
                    cursor += seg_patches
            try:
                for i in range(0, len(seg_batch), 4):
                    chunk = seg_batch[i : i + 4]
                    pv_c = torch.cat([c[0] for c in chunk], dim=0)
                    g_c = torch.tensor([c[1] for c in chunk], dtype=torch.long)
                    vis_hidden = self._forward_vision_tower_streaming(pv_c, g_c, target_device)
                    self.vision_adapter.to(target_device)
                    self.vision_projection.to(target_device)
                    self.perception_emb_norm.to(target_device)
                    try:
                        feats = self.vision_adapter(vis_hidden)
                        feats = self.vision_projection(feats)
                        feats = self.perception_emb_norm(feats)
                        out_parts.append(feats.to(device=target_device, dtype=target_dtype))
                    finally:
                        self.vision_adapter.to("cpu")
                        self.vision_projection.to("cpu")
                        self.perception_emb_norm.to("cpu")
                    del pv_c, vis_hidden, feats
                return torch.cat(out_parts, dim=0).contiguous()
            finally:
                torch.cuda.empty_cache()


def find_qwen35_vision_source(model_dir: str) -> Optional[str]:
    """Return the directory containing Qwen3.5 vision weights (`model.visual.*`), or None."""
    candidates = [model_dir]
    for meta_name in ("trellis2d_manifest.json", "water_meta.json"):
        meta_path = os.path.join(model_dir, meta_name)
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    src = json.load(f).get("source_model")
                if isinstance(src, str) and src and os.path.isdir(src) and src not in candidates:
                    candidates.append(src)
            except Exception:
                pass
    for cand in candidates:
        idx_path = os.path.join(cand, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            try:
                with open(idx_path, "r", encoding="utf-8") as f:
                    wm = json.load(f).get("weight_map", {})
                if any(k.startswith(("model.visual.", "visual.")) for k in wm):
                    return cand
            except Exception:
                continue
        single_path = os.path.join(cand, "model.safetensors")
        if os.path.isfile(single_path):
            try:
                with open(single_path, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                if any(k.startswith(("model.visual.", "visual.")) for k in hdr):
                    return cand
            except Exception:
                continue
    return None


def preprocess_qwen35_images(
    images: List[Image.Image],
    proc_cfg: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.LongTensor, List[int]]:
    """Preprocess PIL images into Qwen3.5 VL `(pixel_values, image_grid_thw, num_image_tokens)`.

    Pure PIL + NumPy + PyTorch implementation matching Qwen2VLImageProcessor patch ordering
    (including 2x2 spatial merge grouping) without requiring torchvision.
    """
    ip_cfg = (proc_cfg or {}).get("image_processor", proc_cfg or {})
    patch_size = int(ip_cfg.get("patch_size", 16))
    temporal_patch_size = int(ip_cfg.get("temporal_patch_size", 2))
    merge_size = int(ip_cfg.get("merge_size", 2))
    factor = patch_size * merge_size
    min_pixels = int(ip_cfg.get("min_pixels", 65536))
    max_pixels = int(ip_cfg.get("max_pixels", 1048576))
    size_cfg = ip_cfg.get("size")
    if isinstance(size_cfg, dict):
        if "shortest_edge" in size_cfg:
            min_pixels = int(size_cfg["shortest_edge"])
        if "longest_edge" in size_cfg:
            max_pixels = int(size_cfg["longest_edge"])
    rescale_factor = float(ip_cfg.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(ip_cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(ip_cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
    merge_sq = merge_size * merge_size

    all_patches: List[torch.Tensor] = []
    grids: List[List[int]] = []
    token_counts: List[int] = []

    for img in images:
        rgb = img.convert("RGB")
        w, h = rgb.size
        h_bar = max(factor, round(h / factor) * factor)
        w_bar = max(factor, round(w / factor) * factor)
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((h * w) / max_pixels)
            h_bar = max(factor, math.floor(h / beta / factor) * factor)
            w_bar = max(factor, math.floor(w / beta / factor) * factor)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / max(1, h * w))
            h_bar = max(factor, math.ceil(h * beta / factor) * factor)
            w_bar = max(factor, math.ceil(w * beta / factor) * factor)

        if (w_bar, h_bar) != (w, h):
            rgb = rgb.resize((w_bar, h_bar), resample=Image.Resampling.BICUBIC)

        arr = np.asarray(rgb, dtype=np.float32) * rescale_factor
        arr = np.transpose(arr, (2, 0, 1))
        arr = (arr - mean) / std
        t = torch.from_numpy(arr.copy())  # (3, H, W)
        t = t.unsqueeze(0).expand(temporal_patch_size, -1, -1, -1)  # (tp, 3, H, W)

        grid_h = h_bar // patch_size
        grid_w = w_bar // patch_size
        # Qwen VL spatial-merge patch ordering:
        # (grid_t=1, tp, C, gh//m, m, ph, gw//m, m, pw) -> (gh//m, gw//m, m, m, C, tp, ph, pw)
        patches = t.reshape(
            1,
            temporal_patch_size,
            3,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        flat = patches.reshape(
            grid_h * grid_w,
            3 * temporal_patch_size * patch_size * patch_size,
        )
        all_patches.append(flat)
        grids.append([1, grid_h, grid_w])
        token_counts.append((grid_h * grid_w) // merge_sq)

    pixel_values = torch.cat(all_patches, dim=0)
    image_grid_thw = torch.tensor(grids, dtype=torch.long)
    return pixel_values, image_grid_thw, token_counts


class Qwen35VisionEncoder(nn.Module):
    """Lazy CPU-resident Qwen3.5 vision encoder (`model.visual`) with zero idle VRAM."""

    def __init__(self, source_dir: str, config, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

        self.source_dir = source_dir
        self.config = config
        self.dtype = dtype
        self.vision_config = config.vision_config
        self.merge_size = int(getattr(self.vision_config, "spatial_merge_size", 2))
        self.image_token_id = int(getattr(config, "image_token_id", 248056))
        self._lock = threading.Lock()

        proc_cfg: dict = {}
        for fname in ("preprocessor_config.json", "processor_config.json"):
            p = os.path.join(source_dir, fname)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8") as f:
                    proc_cfg = json.load(f)
                break
        if not proc_cfg:
            proc_cfg = {
                "patch_size": int(getattr(self.vision_config, "patch_size", 16)),
                "temporal_patch_size": int(getattr(self.vision_config, "temporal_patch_size", 2)),
                "merge_size": self.merge_size,
                "min_pixels": 65536,
                "max_pixels": 1048576,
                "rescale_factor": 1.0 / 255.0,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        self.proc_cfg = proc_cfg

        t0 = time.time()
        with torch.device("meta"):
            self.visual = Qwen3_5VisionModel(self.vision_config)
        self._load_weights_cpu(source_dir, dtype)
        self.eval()
        self.weight_bytes = sum(
            p.numel() * p.element_size() for p in self.parameters()
        ) + sum(b.numel() * b.element_size() for b in self.buffers())
        print(
            f"[vision] Loaded Qwen3.5 vision encoder on CPU in {time.time() - t0:.1f}s "
            f"({self.weight_bytes / 1e9:.2f} GB BF16, 0 GB idle VRAM) from {source_dir}",
            flush=True,
        )

    def _load_weights_cpu(self, source_dir: str, dtype: torch.dtype) -> None:
        idx_path = os.path.join(source_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
            shard_to_keys: Dict[str, List[str]] = {}
            for k, shard in wm.items():
                if k.startswith(("model.visual.", "visual.")):
                    shard_to_keys.setdefault(shard, []).append(k)
        else:
            shard_to_keys = {"model.safetensors": []}

        loaded: Dict[str, torch.Tensor] = {}
        for shard, keys in shard_to_keys.items():
            path = os.path.join(source_dir, shard)
            with safe_open(path, framework="pt", device="cpu") as sf:
                target_keys = keys if keys else [
                    k for k in sf.keys() if k.startswith(("model.visual.", "visual."))
                ]
                for k in target_keys:
                    t = sf.get_tensor(k)
                    if t.is_floating_point():
                        t = t.to(dtype=dtype)
                    rel = k[len("model.visual."):] if k.startswith("model.visual.") else k[len("visual."):]
                    loaded[rel] = t

        def _assign(mod: nn.Module, prefix: str) -> None:
            for name, _ in mod.named_parameters(recurse=False):
                full_k = f"{prefix}.{name}" if prefix else name
                if full_k in loaded:
                    mod._parameters[name] = nn.Parameter(loaded[full_k], requires_grad=False)
            for name, buf in mod.named_buffers(recurse=False):
                full_k = f"{prefix}.{name}" if prefix else name
                if full_k in loaded:
                    mod._buffers[name] = loaded[full_k]
                elif buf is not None and buf.is_meta:
                    mod._buffers[name] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")
            for cname, child in mod.named_children():
                sub = f"{prefix}.{cname}" if prefix else cname
                _assign(child, sub)

        _assign(self.visual, "")
        if hasattr(self.visual, "rotary_pos_emb"):
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding
            head_dim = self.vision_config.hidden_size // self.vision_config.num_heads
            self.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(head_dim // 2)

    @torch.no_grad()
    def encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Encode preprocessed image patches into concatenated LLM embeddings `[total_tokens, hidden]`."""
        with self._lock:
            self.visual.to(target_device)
            try:
                pv = pixel_values.to(device=target_device, dtype=self.dtype)
                gthw = image_grid_thw.to(device=target_device)
                out = self.visual(pv, grid_thw=gthw)
                feats = out[0] if isinstance(out, tuple) else getattr(out, "pooler_output", getattr(out, "last_hidden_state", out))
                return feats.to(device=target_device, dtype=target_dtype).contiguous()
            finally:
                self.visual.to("cpu")
                torch.cuda.empty_cache()

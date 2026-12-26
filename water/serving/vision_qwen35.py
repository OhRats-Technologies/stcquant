"""Image preprocessing and the vision tower of Qwen3.5 and Qwen4, which have the same one."""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open


def image_positions(ids: Sequence[int], image_token_id: int, grids: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """Rotary positions `(3, len(ids))` for time, height and width.

    Text advances all three together. The slots of an image with `(h, w)` merged patches share one time
    and take the row and column as height and width. The text after it continues from the largest
    position used, so an image advances the sequence by max(h, w) and not by h * w.
    """
    out = torch.empty((3, len(ids)), dtype=torch.long)
    pos = i = 0
    left = list(grids)
    while i < len(ids):
        if ids[i] != image_token_id:
            out[:, i] = pos
            pos, i = pos + 1, i + 1
            continue
        if not left:
            raise ValueError("The prompt has more image slots than the attached images.")
        h, w = left.pop(0)
        n = h * w
        if i + n > len(ids) or any(t != image_token_id for t in ids[i : i + n]):
            raise ValueError(f"The prompt has fewer image slots than the {h}x{w} image needs.")
        cell = torch.arange(n)
        out[:, i : i + n] = pos + torch.stack([torch.zeros_like(cell), cell // w, cell % w])
        pos, i = pos + max(h, w), i + n
    if left:
        raise ValueError(f"{len(left)} attached images have no slots in the prompt.")
    return out


def preprocess_qwen35_images(
    images: List[Image.Image],
    proc_cfg: dict,
) -> Tuple[torch.Tensor, torch.LongTensor, List[int]]:
    """Preprocess PIL images into Qwen3.5 VL `(pixel_values, image_grid_thw, num_image_tokens)`.

    Pure PIL + NumPy + PyTorch implementation matching Qwen2VLImageProcessor patch ordering
    (including 2x2 spatial merge grouping) without requiring torchvision.
    """
    patch_size = int(proc_cfg["patch_size"])
    temporal_patch_size = int(proc_cfg["temporal_patch_size"])
    merge_size = int(proc_cfg["merge_size"])
    factor = patch_size * merge_size
    min_pixels = int(proc_cfg["size"]["shortest_edge"])  # pixel counts, despite the names
    max_pixels = int(proc_cfg["size"]["longest_edge"])
    rescale_factor = float(proc_cfg.get("rescale_factor", 1.0 / 255.0))
    mean = np.asarray(proc_cfg["image_mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(proc_cfg["image_std"], dtype=np.float32).reshape(3, 1, 1)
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


def load_qwen4_tower(folder: str, weight_map: Dict[str, str], config, dtype: torch.dtype) -> nn.Module:
    """The vision tower of Qwen4 from a folder that holds its `model.visual.` tensors, in host memory."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    prefix, by_file = "model.visual.", {}
    for name, file in weight_map.items():
        if name.startswith(prefix):
            by_file.setdefault(file, []).append(name)
    tensors = {}
    for file, names in by_file.items():
        with safe_open(os.path.join(folder, file), "pt") as f:
            tensors.update({n[len(prefix) :]: f.get_tensor(n) for n in names})
    tower = Qwen4MoeVisionModel(config.vision_config).to(dtype)
    tower.load_state_dict(tensors)
    return tower.eval()


class Qwen35VisionEncoder:
    """Runs the vision tower of the model. It stays in host RAM between images.

    The tower is the transformers module: Water has no vision kernels.
    """

    def __init__(self, model_dir: str, visual: nn.Module, dtype: torch.dtype) -> None:
        with open(os.path.join(model_dir, "preprocessor_config.json"), "r", encoding="utf-8") as f:
            self.proc_cfg = json.load(f)
        self.visual = visual
        self.dtype = dtype
        self.merge_size = int(self.proc_cfg["merge_size"])

    @torch.no_grad()
    def encode(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Embeddings `[total_tokens, hidden]` of all images, one after the other."""
        self.visual.to(target_device)
        try:
            pixels = pixel_values.to(device=target_device, dtype=self.dtype)
            feats = self.visual(pixels, grid_thw=image_grid_thw.to(target_device)).pooler_output
            return feats.to(dtype=target_dtype).contiguous()
        finally:
            self.visual.to("cpu")
            torch.cuda.empty_cache()

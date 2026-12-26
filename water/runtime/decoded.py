"""A pack read as ordinary weights, to run in the original model's own code and tell packing errors from kernel errors."""

from __future__ import annotations

import json
import os
from typing import Dict

import torch
from safetensors import safe_open

from water.codecs.cpu_reference import lane_rows_cols
from water.codecs.emit import CODEC_SPECS
from water.codecs.rht import fwht_gpu, get_rht_perm, largest_pow2_divisor, rht_inv
from water.codecs.trellis2d.encode import get_universal_codebooks


def decode_words(words: torch.Tensor, rate: float) -> torch.Tensor:
    """`(m, k, 2 half tiles, 32 lanes, words)` -> `(32 m, 128 k)` weights before the row scale, still transformed."""
    spec, bits = CODEC_SPECS[rate], CODEC_SPECS[rate].bits_per_pair
    words = torch.nn.functional.pad(words.long(), (0, 1))
    at = torch.arange(32, device=words.device) * bits
    first, shift = at >> 5, at & 31
    # The two words are shifted apart: a signed 64-bit integer cannot hold both.
    symbols = ((words[..., first] >> shift) | (words[..., first + 1] << (32 - shift))) & ((1 << bits) - 1)
    if spec.codec == "trellis2d":
        before = torch.nn.functional.pad(symbols[..., :-1], (1, 0))
        pairs = get_universal_codebooks(words.device)[rate].float()[(before & (spec.n_states - 1)) * spec.n_branches + symbols]
    else:
        b = spec.bits_per_weight
        q = torch.stack([symbols & ((1 << b) - 1), symbols >> b], -1)
        pairs = torch.where(q >= 1 << (b - 1), q - (1 << b), q).float() / (1 << (b - 1))
    m, k = words.shape[:2]
    rows, cols = (torch.from_numpy(i).to(words.device) for i in lane_rows_cols())
    tiles = torch.empty((m, k, 2, 16, 64, 2), device=words.device)
    tiles[:, :, :, rows, cols] = pairs
    return tiles.permute(0, 2, 3, 1, 4, 5).reshape(m * 32, k * 128)


def dense_matrix(packed: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    if int(packed["mode"]) != 4:
        raise NotImplementedError(f"pack mode {int(packed['mode'])}")
    rows, columns, seed = (int(v) for v in packed["shape"])
    rate, words = float(packed["rate"]), packed["W_packed"].to(device)
    if rate == 4.0:  # (m, k, halves, half tiles, lanes, 4)
        words = words.permute(0, 1, 3, 4, 2, 5).flatten(-2)
    elif rate != 2.0:
        words = words.transpose(-1, -2)
    code = decode_words(words, rate)[:rows, :columns] * packed["row_eff_scale"].to(device).float()[:, None]
    out = rht_inv(code, largest_pow2_divisor(columns), seed)[:, get_rht_perm(columns, device, seed + 31)[1]]
    return out / packed["col_scale"].to(device).float() if "col_scale" in packed else out


def expert_matrices(packed: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    experts, rows, columns, block, rate = (int(v) for v in packed["meta"][:5])
    s1, s2 = packed["s1_k"].to(device), packed["s2_k"].to(device)
    out = torch.empty((experts, rows, columns), dtype=torch.bfloat16, device=device)
    for e in range(experts):
        code = decode_words(packed["W_packed"][e].to(device).transpose(-1, -2), rate / 10) * packed["row_inv"][e].to(device)[:, None]
        out[e] = (fwht_gpu(fwht_gpu(code.view(-1, block)) * s2) * s1).view(rows, columns)
    return out


class DecodedPack:
    """The reading interface of `water.runtime.streamed.Checkpoint`."""

    def __init__(self, folder: str, device: torch.device) -> None:
        self.folder, self.device = folder, device
        with open(os.path.join(folder, "trellis2d_manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        self.dense, self.experts = manifest["quantized"], manifest.get("moe_quantized", {})
        entries = {**self.dense, **self.experts}
        self.files = {**manifest["passthrough"], **{name: e["shard"] for name, e in entries.items()}}

    def read(self, name: str) -> torch.Tensor:
        entry = self.dense.get(name) or self.experts.get(name)
        with safe_open(os.path.join(self.folder, self.files[name]), "pt") as f:
            if entry is None:
                return f.get_tensor(name)
            packed = {k: f.get_tensor(full) for k, full in entry["keys"].items()}
        return (dense_matrix if name in self.dense else expert_matrices)(packed, self.device).cpu()

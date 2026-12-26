"""Packed matrices back to dense ones, for parts of a model that Water has no kernels for."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict

import torch
from safetensors import safe_open

from water.codecs.cpu_reference import decode_tiles, load_codebooks
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_inv


@torch.no_grad()
def unpack_matrix(packed: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """The dense `(rows, columns)` float32 matrix that the kernels multiply by."""
    n, k, seed = (int(v) for v in packed["shape"])
    rate = float(packed["rate"])
    code = torch.from_numpy(decode_tiles(packed["W_packed"].numpy(), rate, load_codebooks().get(rate)))
    code = code[:n, :k].to(device) * packed["row_eff_scale"].float().to(device)[:, None]
    plain = rht_inv(code, largest_pow2_divisor(k), seed).index_select(1, get_rht_perm(k, device, seed + 31)[1])
    return plain / packed["col_scale"].float().to(device) if "col_scale" in packed else plain


def read_dense(folder: str, prefix: str, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
    """Tensors of `folder` whose names start with `prefix`, on the host. Those stored as `name::part` are unpacked."""
    index = os.path.join(folder, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            files = sorted({file for name, file in json.load(f)["weight_map"].items() if name.startswith(prefix)})
    else:
        files = ["model.safetensors"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: Dict[str, torch.Tensor] = {}
    parts: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    for file in files:
        with safe_open(os.path.join(folder, file), "pt") as f:
            for key in f.keys():
                if not key.startswith(prefix):
                    continue
                name, _, part = key.partition("::")
                if part:
                    parts[name][part] = f.get_tensor(key)
                else:
                    t = f.get_tensor(key)
                    out[name] = t.to(dtype) if t.is_floating_point() else t
    for name, packed in parts.items():
        out[name] = unpack_matrix(packed, device).to(dtype).cpu()
    return out

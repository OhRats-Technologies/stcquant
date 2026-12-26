"""Reads a pack into the modules of a model."""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open

from water.codecs.trellis2d.embedding import PackedEmbedding
from water.codecs.trellis2d.experts import Trellis2DMoEExperts
from water.codecs.trellis2d.linear import Trellis2DLinear


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


def _get_submodule_or_none(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


@torch.no_grad()
def load_trellis2d_into_model(
    model: nn.Module,
    packed_dir: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    key_prefix_strip: Optional[str] = None,
    key_prefix_replace: Optional[Tuple[str, str]] = None,
    cpu_passthrough_regex: Optional[str] = None,
) -> Dict[str, int]:
    """Load a packed `trellis2d_manifest.json` checkpoint directly into any nn.Module on GPU.

    Replaces quantized `nn.Linear` modules with `Trellis2DLinear` and copies passthrough
    parameters/buffers (embeddings, norms, conv kernels, codebooks, router weights) directly
    to `device` without ever materializing full BF16 weights.
    """
    cpu_rx = re.compile(cpu_passthrough_regex) if cpu_passthrough_regex else None

    manifest_path = os.path.join(packed_dir, "trellis2d_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    def _norm_key(k: str) -> str:
        if key_prefix_replace is not None:
            src, dst = key_prefix_replace
            if k.startswith(src):
                k = dst + k[len(src):]
        if key_prefix_strip and k.startswith(key_prefix_strip):
            return k[len(key_prefix_strip):]
        return k

    # Group passthrough and quantized entries by shard to open each shard once
    shard_passthrough: Dict[str, List[str]] = {}
    for orig_k, shard in manifest.get("passthrough", {}).items():
        shard_passthrough.setdefault(shard, []).append(orig_k)

    shard_quant: Dict[str, List[Tuple[str, dict]]] = {}
    for orig_k, entry in manifest.get("quantized", {}).items():
        shard_quant.setdefault(entry["shard"], []).append((orig_k, entry))

    all_shards = sorted(set(shard_passthrough.keys()) | set(shard_quant.keys()))
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())

    # First collect any biases belonging to quantized linears
    bias_cache: Dict[str, torch.Tensor] = {}
    n_quant = 0
    n_pass = 0

    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k in shard_passthrough.get(shard, []):
                nk = _norm_key(orig_k)
                t = f.get_tensor(orig_k)
                if nk.endswith(".bias"):
                    mod_name = nk[:-5]
                    if any(_norm_key(qk) == mod_name + ".weight" for qk in manifest.get("quantized", {})):
                        bias_cache[mod_name] = t
                        continue
                if nk in param_map:
                    p = param_map[nk]
                    p_parent_name, p_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, p_parent_name) if p_parent_name else model
                    if parent is not None:
                        tgt_dev = torch.device("cpu") if (cpu_rx and cpu_rx.search(orig_k)) else device
                        setattr(parent, p_attr, nn.Parameter(t.to(device=tgt_dev, dtype=dtype), requires_grad=False))
                        n_pass += 1
                elif nk in buf_map:
                    b_parent_name, b_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
                    if parent is not None:
                        tgt_dev = torch.device("cpu") if (cpu_rx and cpu_rx.search(orig_k)) else device
                        parent.register_buffer(b_attr, t.to(device=tgt_dev, dtype=t.dtype), persistent=False)
                        n_pass += 1

    own_head = any(k.endswith("lm_head.weight") for kind in ("quantized", "passthrough") for k in manifest.get(kind, {}))

    # Now instantiate Trellis2DLinear modules shard by shard
    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k, entry in shard_quant.get(shard, []):
                nk = _norm_key(orig_k)
                if not nk.endswith(".weight"):
                    continue
                mod_name = nk[:-7]
                if _get_submodule_or_none(model, mod_name) is None:
                    continue
                packed = {pk: f.get_tensor(full_k) for pk, full_k in entry["keys"].items()}
                old = _get_submodule_or_none(model, mod_name)
                if isinstance(old, nn.Embedding):
                    home = torch.device("cpu") if (cpu_rx and cpu_rx.search(orig_k)) else device
                    _set_submodule(model, mod_name, PackedEmbedding(packed, dtype, home, getattr(old, "embed_norm", None)))
                    n_quant += 1
                    head = model.get_output_embeddings()
                    shared = any(getattr(c, "tie_word_embeddings", False) for c in (model.config, model.config.get_text_config()))
                    if head is not None and shared and not own_head:
                        # One matrix serves both ends of the model: the head multiplies by the bytes that the embedding reads.
                        head_name = next(n for n, m in model.named_modules() if m is head)
                        _set_submodule(model, head_name, Trellis2DLinear(packed, bias=None, dtype=dtype, device=device))
                    continue
                bias = bias_cache.get(mod_name)
                lin = Trellis2DLinear(packed, bias=bias, dtype=dtype, device=device)
                _set_submodule(model, mod_name, lin)
                n_quant += 1

    # Ensure any remaining uninitialized buffers (like rotary inv_freq) are on device
    for name, buf in list(model.named_buffers()):
        if buf.device != device and not buf.is_meta and not (cpu_rx and cpu_rx.search(name)):
            b_parent_name, b_attr = (name.rsplit(".", 1) if "." in name else ("", name))
            parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
            if parent is not None:
                parent.register_buffer(b_attr, buf.to(device=device), persistent=False)

    # Load 3D MoE experts into Trellis2DMoEExperts modules if present
    moe_q = manifest.get("moe_quantized", {})
    if moe_q:
        by_prefix: Dict[str, Dict[str, dict]] = {}
        for full_k, entry in moe_q.items():
            if full_k.endswith(".gate_up_proj"):
                by_prefix.setdefault(full_k[:-len(".gate_up_proj")], {})["gu"] = entry
            elif full_k.endswith(".down_proj"):
                by_prefix.setdefault(full_k[:-len(".down_proj")], {})["dn"] = entry
        for mod_prefix, pair in by_prefix.items():
            if "gu" not in pair or "dn" not in pair:
                continue
            gu_p, dn_p = {}, {}
            with safe_open(os.path.join(packed_dir, pair["gu"]["shard"]), framework="pt", device="cpu") as sf:
                for pk, fk in pair["gu"]["keys"].items():
                    gu_p[pk] = sf.get_tensor(fk)
            with safe_open(os.path.join(packed_dir, pair["dn"]["shard"]), framework="pt", device="cpu") as sf:
                for pk, fk in pair["dn"]["keys"].items():
                    dn_p[pk] = sf.get_tensor(fk)
            moe_mod = Trellis2DMoEExperts(gu_p, dn_p, device=device)
            _set_submodule(model, _norm_key(mod_prefix), moe_mod)
            n_quant += 2

    return {"quantized": n_quant, "passthrough": n_pass}

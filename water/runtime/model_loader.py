"""Architecture-agnostic Water Trellis2D and BF16 Hugging Face model loader.

Handles both `AutoModelForCausalLM` and multimodal text backbones
(`AutoModelForImageTextToText` / `text_config` models) automatically from `config.json`.
For packed `trellis2d_manifest.json` checkpoints, instantiates on `meta` device,
infers manifest key prefix remapping, loads quantized/passthrough tensors directly onto
GPU via `load_trellis2d_into_model`, ties configured embeddings, and materializes
non-persistent `meta` buffers (such as `rotary_emb.inv_freq`).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText

from water.codecs.trellis2d.load import load_trellis2d_into_model

_MULTIMODAL_ARCH_TOKENS = (
    "conditionalgeneration",
    "imagetexttotext",
    "vision",
    "omni",
    "multimodal",
)

_PREFIX_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("model.language_model.", "model."),
    ("model.", "model.language_model."),
    ("language_model.model.", "model."),
    ("model.", "language_model.model."),
    ("model.language_model.", ""),
    ("model.", ""),
)


def read_config_json(model_dir: str) -> Dict[str, Any]:
    """Read raw config.json dict (empty dict if missing)."""
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_multimodal_config(raw_cfg: Dict[str, Any]) -> bool:
    """Detect multimodal / ConditionalGeneration configs from config.json."""
    tc = raw_cfg.get("text_config")
    if isinstance(tc, dict) and ("num_hidden_layers" in tc or "hidden_size" in tc):
        return True
    archs = " ".join(str(a) for a in (raw_cfg.get("architectures") or [])).lower()
    return any(tok in archs for tok in _MULTIMODAL_ARCH_TOKENS)


def get_text_config(cfg: Any) -> Any:
    """Extract the decoder text config from either a causal or multimodal HF config."""
    if hasattr(cfg, "get_text_config"):
        try:
            return cfg.get_text_config(decoder=True)
        except TypeError:
            return cfg.get_text_config()
    return getattr(cfg, "text_config", cfg)


def infer_manifest_prefix_replace(
    model: nn.Module,
    manifest: Dict[str, Any],
) -> Optional[Tuple[str, str]]:
    """Auto-detect manifest key prefix remapping against the instantiated HF module tree."""
    q_keys = [k for k in manifest.get("quantized", {}) if k.endswith(".weight")]
    p_keys = list(manifest.get("passthrough", {}).keys())
    sample = q_keys[:64] + p_keys[:32]
    if not sample:
        return None

    known = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}

    def _hits(rep: Optional[Tuple[str, str]]) -> int:
        cnt = 0
        for k in sample:
            nk = (rep[1] + k[len(rep[0]) :]) if (rep and k.startswith(rep[0])) else k
            if nk in known:
                cnt += 1
        return cnt

    best_rep: Optional[Tuple[str, str]] = None
    best_hits = _hits(None)
    if best_hits >= max(1, int(0.8 * len(sample))):
        return None
    for cand in _PREFIX_CANDIDATES:
        h = _hits(cand)
        if h > best_hits:
            best_hits = h
            best_rep = cand
    return best_rep


def _compute_inv_freq(
    mod: nn.Module,
    mod_cfg: Any,
    text_cfg: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, float]:
    """Compute RoPE inverse frequencies using HF's own init functions when available."""
    rope_type = getattr(mod, "rope_type", "default")
    if rope_type != "default":
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        if rope_type not in ROPE_INIT_FUNCTIONS:  # other angles would give a wrong model without an error
            raise ValueError(f"unknown rotary type {rope_type!r}; known: {sorted(ROPE_INIT_FUNCTIONS)}")
        inv_f, scaling = ROPE_INIT_FUNCTIONS[rope_type](mod_cfg, device=device)
        return inv_f.to(device=device, dtype=torch.float32), float(scaling)

    if hasattr(mod, "compute_default_rope_parameters"):
        inv_f, scaling = mod.compute_default_rope_parameters(mod_cfg)
        return inv_f.to(device=device, dtype=torch.float32), float(scaling)

    cfg_src = mod_cfg if mod_cfg is not None else text_cfg
    rope_params = getattr(cfg_src, "rope_parameters", None) or {}
    theta = float(
        rope_params.get("rope_theta")
        or getattr(cfg_src, "rope_theta", None)
        or getattr(text_cfg, "rope_theta", 10000.0)
    )
    hidden_size = int(getattr(cfg_src, "hidden_size", getattr(text_cfg, "hidden_size", 0)))
    n_heads = int(getattr(cfg_src, "num_attention_heads", getattr(text_cfg, "num_attention_heads", 1)))
    head_dim = int(getattr(cfg_src, "head_dim", None) or (hidden_size // max(1, n_heads)))
    partial = float(rope_params.get("partial_rotary_factor", getattr(cfg_src, "partial_rotary_factor", 1.0)))
    rot_dim = int(head_dim * partial)
    inv_f = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim))
    return inv_f, 1.0


def _reinit_module_meta_buffers(mod: nn.Module, device: torch.device) -> int:
    """Recompute all meta buffers on a rotary/positional module using its own constructor."""
    mod_cfg = getattr(mod, "config", None)
    if mod_cfg is None:
        return 0
    fresh: Optional[nn.Module] = None
    for args_try in ((mod_cfg, device), (mod_cfg,)):
        try:
            with torch.device(device):
                fresh = type(mod)(*args_try)
            break
        except Exception:
            fresh = None
    if fresh is None:
        return 0
    fresh_bufs = dict(fresh.named_buffers(recurse=False))
    n_mat = 0
    for bname, buf in list(mod.named_buffers(recurse=False)):
        if buf.is_meta and bname in fresh_bufs and not fresh_bufs[bname].is_meta:
            mod.register_buffer(bname, fresh_bufs[bname].to(device=device, dtype=buf.dtype), persistent=False)
            n_mat += 1
    for attr in ("attention_scaling", "max_seq_len_cached", "original_max_seq_len"):
        if hasattr(fresh, attr) and hasattr(mod, attr):
            setattr(mod, attr, getattr(fresh, attr))
    for attr in list(vars(fresh).keys()):
        if attr.endswith("_attention_scaling") and hasattr(mod, attr):
            setattr(mod, attr, getattr(fresh, attr))
    return n_mat


def materialize_meta_buffers(model: nn.Module, text_cfg: Any, device: torch.device) -> int:
    """Materialize non-persistent buffers left on `meta` after `from_config` + weight loading."""
    n_mat = 0
    for mod_name, mod in model.named_modules():
        meta_bufs = [(bn, b) for bn, b in list(mod.named_buffers(recurse=False)) if b.is_meta]
        if not meta_bufs:
            continue
        if "rotary" in mod_name.lower() or any(bn.endswith("inv_freq") for bn, _ in meta_bufs):
            rebuilt = _reinit_module_meta_buffers(mod, device)
            n_mat += rebuilt
            meta_bufs = [(bn, b) for bn, b in list(mod.named_buffers(recurse=False)) if b.is_meta]
            if not meta_bufs:
                continue
        for bname, buf in meta_bufs:
            if bname.endswith(("inv_freq", "original_inv_freq")):
                mod_cfg = getattr(mod, "config", text_cfg)
                inv_f, scaling = _compute_inv_freq(mod, mod_cfg, text_cfg, device)
                if inv_f.shape == buf.shape:
                    mod.register_buffer(bname, inv_f, persistent=False)
                    if hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = scaling
                    n_mat += 1
                    continue
            # Only non-positional buffers (e.g. causal masks / unused caches) reach zero init
            if bname.endswith("inv_freq"):
                print(f"[model_loader] WARNING: zero-initializing unresolved rotary buffer {mod_name}.{bname}")
            mod.register_buffer(
                bname,
                torch.zeros(buf.shape, device=device, dtype=buf.dtype),
                persistent=False,
            )
            n_mat += 1
    return n_mat


def tie_embeddings_if_needed(model: nn.Module, cfg: Any, text_cfg: Any) -> bool:
    """Tie lm_head weight to input embeddings when configured or when lm_head remains on meta."""
    tie = bool(
        getattr(text_cfg, "tie_word_embeddings", False)
        or getattr(cfg, "tie_word_embeddings", False)
    )
    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if in_emb is None or out_emb is None:
        return False
    in_w = getattr(in_emb, "weight", None)
    out_w = getattr(out_emb, "weight", None)
    if in_w is not None and not in_w.is_meta and (tie or out_w is None or out_w.is_meta):
        if out_w is not in_w:
            out_emb.weight = in_w
            return True
    return False


def _instantiate_from_config(cfg: Any, dtype: torch.dtype, is_multimodal: bool) -> nn.Module:
    loaders = (
        (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel)
        if is_multimodal
        else (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)
    )
    errors: List[str] = []
    for cls in loaders:
        try:
            with torch.device("meta"):
                return cls.from_config(cfg, dtype=dtype, trust_remote_code=True)
        except Exception as exc:
            errors.append(f"{cls.__name__}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Failed to instantiate model from config:\n  " + "\n  ".join(errors))


def _load_bf16_pretrained(model_dir: str, device: str, dtype: torch.dtype, is_multimodal: bool) -> nn.Module:
    loaders = (
        (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel)
        if is_multimodal
        else (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)
    )
    errors: List[str] = []
    for cls in loaders:
        try:
            return cls.from_pretrained(
                model_dir, dtype=dtype, device_map=device, trust_remote_code=True, use_kernels=False
            )
        except Exception as exc:
            errors.append(f"{cls.__name__}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Failed to load BF16 checkpoint from {model_dir}:\n  " + "\n  ".join(errors))


def load_water_model(
    model_dir: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    cpu_passthrough_regex: Optional[str] = None,
    text_only: bool = False,
) -> Tuple[nn.Module, Any, Any, bool, Dict[str, Any]]:
    """Load either a packed Water Trellis2D checkpoint or a native BF16 HF checkpoint.

    `text_only` takes the causal model of a multimodal config, whose modules have no `language_model` level.
    """
    raw_cfg = read_config_json(model_dir)
    is_mm = is_multimodal_config(raw_cfg) and not text_only
    manifest_path = os.path.join(model_dir, "trellis2d_manifest.json")
    is_water = os.path.isfile(manifest_path)

    stats: Dict[str, Any] = {"is_multimodal": is_mm, "is_water": is_water}
    if is_water:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        text_cfg = get_text_config(cfg)
        model = _instantiate_from_config(cfg, dtype=dtype, is_multimodal=is_mm)
        prefix_rep = infer_manifest_prefix_replace(model, manifest)
        load_res = load_trellis2d_into_model(
            model,
            model_dir,
            device,
            dtype=dtype,
            key_prefix_replace=prefix_rep,
            cpu_passthrough_regex=cpu_passthrough_regex,
        )
        tied = tie_embeddings_if_needed(model, cfg, text_cfg)
        n_mat = materialize_meta_buffers(model, text_cfg, device)
        meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        stats.update(
            {
                **load_res,
                "prefix_replace": prefix_rep,
                "tied_embeddings": tied,
                "materialized_buffers": n_mat,
                "meta_params_remaining": len(meta_params),
            }
        )
    else:
        model = _load_bf16_pretrained(model_dir, str(device), dtype=dtype, is_multimodal=is_mm)
        cfg = model.config
        text_cfg = get_text_config(cfg)
        stats.update({"meta_params_remaining": 0})

    model.eval()
    return model, cfg, text_cfg, is_water, stats

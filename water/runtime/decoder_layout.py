"""Reads a transformers module tree as a list of layers the shared decoder can run.

A model family is a row of `LAYOUTS`: the names its checkpoint uses for the same parts. Anything in the
tree that the decoder would not compute raises `UnsupportedArchitecture`, so a model either runs on
Water's kernels or says why it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

from water.runtime.decoder_kernels import ACTIVATIONS


class UnsupportedArchitecture(RuntimeError):
    """The model has a part that no Water kernel computes."""


@dataclass(frozen=True)
class Layout:
    """Names of the parts of a decoder layer."""

    norm: str
    mixer_out_norm: Optional[str]
    mlp_norm: str
    mlp_out_norm: Optional[str]
    mlp: str
    gate: str
    up: str
    down: str
    final_norm: str


LAYOUTS = (
    Layout("input_layernorm", None, "post_attention_layernorm", None, "mlp", "gate_proj", "up_proj", "down_proj", "norm"),
    Layout("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm", "feed_forward", "w1", "w3", "w2", "embedding_norm"),
)

# Name of the mixer module and the parts it may hold, by layer type.
_ATTENTION_PARTS = {"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "gate_proj", "g_proj"}
MIXERS: Dict[str, Tuple[str, Set[str]]] = {
    "full_attention": ("self_attn", _ATTENTION_PARTS),
    "sliding_attention": ("self_attn", _ATTENTION_PARTS),
    "linear_attention": ("linear_attn", {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "conv1d", "norm", "out_proj"}),
    "conv": ("conv", {"in_proj", "conv", "out_proj"}),
}

# Config fields that scale something the decoder does not scale.
_SCALES = (
    "embedding_multiplier", "residual_multiplier", "logits_scaling", "attention_multiplier", "scale_emb", "scale_depth",
    "final_logit_softcapping", "attn_logit_softcapping",
)


@dataclass
class LayerParts:
    kind: str
    mixer: nn.Module
    mlp: nn.Module
    norm: torch.Tensor
    mlp_norm: torch.Tensor
    mixer_out_norm: Optional[torch.Tensor] = None
    mlp_out_norm: Optional[torch.Tensor] = None


@dataclass
class DecoderLayout:
    names: Layout
    embed: nn.Module
    lm_head: nn.Module
    final_norm: torch.Tensor
    layers: List[LayerParts]
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    act: str
    sliding_window: int
    inv_freq: Dict[str, Tuple[torch.Tensor, float]]  # by layer type: inverse frequencies and scale of cos and sin
    mrope_section: Sequence[int] = field(default_factory=tuple)


def norm_weight(module: nn.Module, eps: float, what: str) -> Tuple[torch.Tensor, bool]:
    """FP32 factor of an RMSNorm and whether it was stored centered at zero (`1 + weight`).

    The module itself says which: it is run on one vector and compared with both forms.
    """
    extra = {n for n, _ in module.named_parameters()} - {"weight"}
    w = getattr(module, "weight", None)
    if w is None or extra:
        raise UnsupportedArchitecture(f"{what} ({type(module).__name__}) is not an RMSNorm with one weight")
    x = torch.linspace(-1.0, 2.0, w.numel(), device=w.device, dtype=torch.float32)
    unit = x * torch.rsqrt(x.pow(2).mean() + eps)
    with torch.no_grad():
        got = module(x.to(w.dtype)[None])[0].float()
    for centered in (False, True):
        factor = w.data.float() + centered
        if torch.allclose(got, unit * factor, rtol=0.03, atol=0.03):
            return factor.contiguous(), centered
    raise UnsupportedArchitecture(f"{what} ({type(module).__name__}) does not compute an RMSNorm")


def _children(module: nn.Module) -> Set[str]:
    return {n for n, c in module.named_children() if next(c.parameters(), None) is not None or not isinstance(c, nn.Identity)}


def _check_parts(module: nn.Module, required: Set[str], optional: Set[str], what: str) -> None:
    have = _children(module)
    missing, unknown = required - have, {n for n in have - required - optional if next(getattr(module, n).parameters(), None) is not None}
    if missing or unknown:
        raise UnsupportedArchitecture(
            f"{what} ({type(module).__name__})" + (f" lacks {sorted(missing)}" if missing else "")
            + (f" has {sorted(unknown)}, which no kernel computes" if unknown else "")
        )


def _backbone(model: nn.Module) -> Tuple[nn.Module, nn.Module, Layout]:
    inner = getattr(model, "model", None)
    inner = getattr(inner, "language_model", inner)
    head = getattr(model, "lm_head", None)
    if inner is None or head is None or not hasattr(inner, "layers") or not hasattr(inner, "embed_tokens"):
        raise UnsupportedArchitecture(f"{type(model).__name__} has no decoder with embed_tokens, layers and lm_head")
    for names in LAYOUTS:
        if hasattr(inner, names.final_norm) and hasattr(inner.layers[0], names.norm):
            return inner, head, names
    raise UnsupportedArchitecture(f"The layers of {type(model).__name__} match no row of LAYOUTS: {sorted(_children(inner.layers[0]))}")


def _frequencies(rotary: nn.Module, kinds: Set[str]) -> Dict[str, Tuple[torch.Tensor, float]]:
    out = {}
    for kind in kinds:
        per_kind = hasattr(rotary, f"{kind}_inv_freq")
        prefix = f"{kind}_" if per_kind else ""
        freq = getattr(rotary, f"{prefix}inv_freq", None)
        rope_type = getattr(rotary, "rope_type", "default")
        rope_type = rope_type.get(kind, "default") if isinstance(rope_type, dict) else rope_type
        if freq is None or freq.is_meta or freq.dtype != torch.float32:
            raise UnsupportedArchitecture(f"{type(rotary).__name__} has no FP32 inverse frequencies for {kind}")
        if rope_type in ("dynamic", "longrope"):
            raise UnsupportedArchitecture(f"rotary angles of type {rope_type!r} change with the length")
        out[kind] = (freq, float(getattr(rotary, f"{prefix}attention_scaling", 1.0)))
    return out


def read_layout(model: nn.Module, cfg: Any, layer_types: Sequence[str], sliding_window: int) -> DecoderLayout:
    """Describe `model`, or raise `UnsupportedArchitecture` naming the first part that has no kernel."""
    inner, head, names = _backbone(model)
    scales = {n: getattr(cfg, n) for n in _SCALES if getattr(cfg, n, None) not in (None, 1, 1.0)}
    if scales:
        raise UnsupportedArchitecture(f"config scales {scales} are not applied by the decoder")
    act = str(getattr(cfg, "hidden_act", "silu")).lower()
    if act not in ACTIVATIONS:
        raise UnsupportedArchitecture(f"activation {act!r} has no kernel")
    hidden, heads = int(cfg.hidden_size), int(cfg.num_attention_heads)
    kv_heads = int(getattr(cfg, "num_key_value_heads", None) or heads)
    head_dim = int(getattr(cfg, "head_dim", None) or hidden // heads)
    group = heads // kv_heads
    if heads % kv_heads or group & (group - 1) or head_dim not in (32, 64, 128, 256):
        raise UnsupportedArchitecture(f"attention with {heads} heads, {kv_heads} key heads and head size {head_dim}")
    if len(layer_types) != len(inner.layers):
        raise UnsupportedArchitecture(f"{len(layer_types)} layer types for {len(inner.layers)} layers")
    eps = float(getattr(cfg, "rms_norm_eps", None) or getattr(cfg, "norm_eps", 1e-6))
    dtype = next(inner.embed_tokens.parameters()).dtype

    def factor(module: nn.Module, what: str) -> torch.Tensor:
        return norm_weight(module, eps, what)[0].to(dtype)

    layers = []
    for i, (layer, kind) in enumerate(zip(inner.layers, layer_types)):
        if kind not in MIXERS:
            raise UnsupportedArchitecture(f"layer {i} is a {kind!r} layer, which no kernel computes")
        mixer_name, mixer_parts = MIXERS[kind]
        out_norms = {n for n in (names.mixer_out_norm, names.mlp_out_norm) if n}
        _check_parts(layer, {names.norm, names.mlp_norm, names.mlp, mixer_name}, out_norms, f"layer {i}")
        mlp, mixer = getattr(layer, names.mlp), getattr(layer, mixer_name)
        _check_parts(mlp, {names.gate, names.up, names.down}, set(), f"layer {i} {names.mlp}")
        _check_parts(mixer, set(), mixer_parts, f"layer {i} {mixer_name}")
        has_out_norms = [n for n in sorted(out_norms) if n in _children(layer) and hasattr(getattr(layer, n), "weight")]
        if has_out_norms and len(has_out_norms) != 2:
            raise UnsupportedArchitecture(f"layer {i} normalizes only one of its two outputs")
        parts = LayerParts(
            kind, mixer, mlp, factor(getattr(layer, names.norm), names.norm), factor(getattr(layer, names.mlp_norm), names.mlp_norm)
        )
        if has_out_norms:
            parts.mixer_out_norm = factor(getattr(layer, names.mixer_out_norm), names.mixer_out_norm)
            parts.mlp_out_norm = factor(getattr(layer, names.mlp_out_norm), names.mlp_out_norm)
        layers.append(parts)

    attention_kinds = {k for k in layer_types if k.endswith("attention") and k != "linear_attention"}
    rope = getattr(cfg, "rope_parameters", None) or {}
    return DecoderLayout(
        names=names, embed=inner.embed_tokens, lm_head=head, final_norm=factor(getattr(inner, names.final_norm), names.final_norm),
        layers=layers, hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps, act=act,
        sliding_window=int(sliding_window or 0), inv_freq=_frequencies(inner.rotary_emb, attention_kinds),
        mrope_section=tuple(int(x) for x in rope.get("mrope_section") or ()),
    )


__all__ = ["DecoderLayout", "LAYOUTS", "LayerParts", "Layout", "UnsupportedArchitecture", "norm_weight", "read_layout"]

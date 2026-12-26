"""Describes a model as a list of layers the shared decoder can run, and reads a transformers module tree as one.

A model family is a row of `LAYOUTS`: the names its checkpoint uses for the same parts. Anything in the
tree that the decoder would not compute raises `UnsupportedArchitecture`, so a model either runs on
Water's kernels or says why it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.codecs.trellis2d.embedding import PackedEmbedding
from water.codecs.trellis2d.linear import Trellis2DLinear
from water.decoder.kernels import ACTIVATIONS


class UnsupportedArchitecture(RuntimeError):
    """The model has a part that no Water kernel computes."""


@dataclass(frozen=True)
class Layout:
    """Names of the parts of a decoder layer. A layer has norms before its mixer and MLP, or mixes of several streams."""

    norm: Optional[str]
    mixer_out_norm: Optional[str]
    mlp_norm: Optional[str]
    mlp_out_norm: Optional[str]
    mlp: str
    gate: Optional[str]
    up: str
    down: str
    final_norm: Optional[str]
    mixer_streams: Optional[str] = None
    mlp_streams: Optional[str] = None
    final_streams: Optional[str] = None
    memory: Optional[str] = None  # n-gram memory, in some of the layers

    @property
    def inputs(self) -> Set[str]:
        """What every layer computes the inputs of its mixer and MLP with."""
        return {n for n in (self.norm, self.mlp_norm, self.mixer_streams, self.mlp_streams) if n}

    @property
    def final(self) -> str:
        return self.final_norm or self.final_streams


LAYOUTS = (
    Layout(
        "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
        "mlp", "gate_proj", "up_proj", "down_proj", "norm",
    ),
    Layout("input_layernorm", None, "post_attention_layernorm", None, "mlp", "gate_proj", "up_proj", "down_proj", "norm"),
    Layout("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm", "feed_forward", "w1", "w3", "w2", "embedding_norm"),
    Layout(
        None, None, None, None, "mlp", "gate_proj", "up_proj", "down_proj", None,
        "attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer", "ple",
    ),
)

# Name of the mixer module and the parts it may hold, by layer type.
_ATTENTION_PARTS = {"q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "qk_norm", "gate_proj", "g_proj", "indexer"}
EXPERT_PARTS = {"gate", "experts", "shared_expert", "shared_expert_gate"}
MIXERS: Dict[str, Tuple[str, Set[str]]] = {
    "full_attention": ("self_attn", _ATTENTION_PARTS),
    "sliding_attention": ("self_attn", _ATTENTION_PARTS),
    "indexed_attention": ("self_attn", _ATTENTION_PARTS),
    "linear_attention": ("linear_attn", {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "conv1d", "norm", "out_proj"}),
    "conv": ("conv", {"in_proj", "conv", "out_proj"}),
}

# Config fields that scale something the decoder does not scale.
_SCALES = (
    "embedding_multiplier", "residual_multiplier", "logits_scaling", "attention_multiplier", "scale_emb", "scale_depth",
    "attn_logit_softcapping",
)


@dataclass
class LayerParts:
    kind: str
    mixer: nn.Module
    mlp: Optional[nn.Module]
    norm: Optional[torch.Tensor]
    mlp_norm: Optional[torch.Tensor]
    mixer_out_norm: Optional[torch.Tensor] = None
    mlp_out_norm: Optional[torch.Tensor] = None
    rotated: bool = True  # whether attention turns queries and keys by position
    mixer_streams: Optional[Any] = None  # how the mixer and the MLP read and write several streams
    mlp_streams: Optional[Any] = None
    memory: Optional[nn.Module] = None
    experts: Optional[Any] = None  # routed experts that read the residual by themselves, beside the mixer


class Embedding:
    """Token embeddings on the GPU. The matrix may stay in host memory, which then sends the rows of each call."""

    def __init__(self, module: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
        self.module, self.device, self.dtype = module, device, dtype
        self.packed = isinstance(module, PackedEmbedding)
        self.in_host_memory = (module.words if self.packed else module.weight).device.type == "cpu" and device.type != "cpu"
        self.norm = getattr(module, "embed_norm", None)
        if self.in_host_memory and self.norm is None and type(module) not in (nn.Embedding, PackedEmbedding):
            raise UnsupportedArchitecture(f"{type(module).__name__} cannot stay in host memory")

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """The matrix rows alone, as drafters of a model with normalized embeddings take them."""
        if self.packed:
            return self.module.rows(ids).to(self.device, self.dtype)
        weight = self.module.weight
        return F.embedding(ids.to(weight.device), weight).to(self.device, self.dtype)

    def finish(self, rows: torch.Tensor) -> torch.Tensor:
        """The embeddings of `rows` from host memory."""
        return rows if self.norm is None else self.norm(rows)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        return self.finish(self.rows(ids)) if self.in_host_memory else self.module(ids)


class Head:
    """Logits of normalized hidden states."""

    def __init__(self, module: nn.Module, multiplier: float, softcap: float) -> None:
        self.module, self.multiplier, self.softcap = module, multiplier, softcap

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.module(h)
        if self.multiplier != 1.0:
            logits = logits * self.multiplier
        return torch.tanh(logits / self.softcap) * self.softcap if self.softcap else logits


@dataclass
class DecoderLayout:
    names: Layout
    embed: Embedding
    lm_head: Callable[[torch.Tensor], torch.Tensor]
    final_norm: Optional[torch.Tensor]
    layers: List[LayerParts]
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    out_eps: float  # of the norms after a mixer and an MLP
    act: str
    sliding_window: int
    inv_freq: Dict[str, Tuple[torch.Tensor, float]]  # by layer type: inverse frequencies and scale of cos and sin
    mrope_section: Sequence[int] = field(default_factory=tuple)
    final_streams: Optional[Any] = None
    prompt_bytes: int = 0  # memory that a chunk of a prompt needs beyond the headroom of every model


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
        if hasattr(inner, names.final) and all(hasattr(inner.layers[0], n) for n in names.inputs):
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


def read_layout(
    model: nn.Module, cfg: Any, layer_types: Sequence[str], sliding_window: int, device: torch.device, dtype: torch.dtype
) -> DecoderLayout:
    """Describe `model`, or raise `UnsupportedArchitecture` naming the first part that has no kernel."""
    inner, head, names = _backbone(model)
    scales = {n: getattr(cfg, n) for n in _SCALES if getattr(cfg, n, None) not in (None, 1, 1.0)}
    if scales:
        raise UnsupportedArchitecture(f"config scales {scales} are not applied by the decoder")
    act = str(getattr(cfg, "hidden_act", None) or getattr(cfg, "hidden_activation", "silu")).lower()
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
    out_eps = float(getattr(cfg, "post_norm_eps", None) or eps)
    thetas = getattr(cfg, "layer_rope_theta", None) or [True] * len(layer_types)  # zero for a layer without positions
    if len({float(t) for t in thetas if t}) > 1:
        raise UnsupportedArchitecture("layers of one kind have different rotary frequencies")

    def factor(parent: nn.Module, name: Optional[str], eps: float = eps) -> Optional[torch.Tensor]:
        return None if name is None else norm_weight(getattr(parent, name), eps, name)[0].to(device, dtype)

    layers = []
    for i, (layer, kind) in enumerate(zip(inner.layers, layer_types)):
        if kind not in MIXERS:
            raise UnsupportedArchitecture(f"layer {i} is a {kind!r} layer, which no kernel computes")
        mixer_name, mixer_parts = MIXERS[kind]
        out_norms = {n for n in (names.mixer_out_norm, names.mlp_out_norm) if n}
        _check_parts(layer, {*names.inputs, names.mlp, mixer_name}, out_norms | ({names.memory} - {None}), f"layer {i}")
        mlp, mixer = getattr(layer, names.mlp), getattr(layer, mixer_name)
        routed = "experts" in _children(mlp)
        if routed:
            _check_parts(mlp, EXPERT_PARTS, set(), f"layer {i} {names.mlp}")
        _check_parts(mlp.shared_expert if routed else mlp, {names.gate, names.up, names.down}, set(), f"layer {i} {names.mlp}")
        _check_parts(mixer, set(), mixer_parts, f"layer {i} {mixer_name}")
        has_out_norms = [n for n in sorted(out_norms) if n in _children(layer) and hasattr(getattr(layer, n), "weight")]
        if has_out_norms and len(has_out_norms) != 2:
            raise UnsupportedArchitecture(f"layer {i} normalizes only one of its two outputs")
        parts = LayerParts(
            kind, mixer, mlp, factor(layer, names.norm), factor(layer, names.mlp_norm), rotated=bool(thetas[i]),
            **{role: getattr(layer, name, None) for role in ("mixer_streams", "mlp_streams", "memory") if (name := getattr(names, role))},
        )
        if has_out_norms:
            parts.mixer_out_norm = factor(layer, names.mixer_out_norm, out_eps)
            parts.mlp_out_norm = factor(layer, names.mlp_out_norm, out_eps)
        layers.append(parts)

    attention_kinds = {k for k in layer_types if k.endswith("attention") and k != "linear_attention"}
    rope = getattr(cfg, "rope_parameters", None) or {}
    embed = Embedding(inner.embed_tokens, device, dtype)
    # The loader also sets the weight of a packed head, which its kernels do not read.
    if embed.packed and not isinstance(head, Trellis2DLinear) and getattr(cfg, "tie_word_embeddings", False):
        raise UnsupportedArchitecture("packed embeddings: this model's output head is the same matrix, and the pack has no head of its own")
    if embed.in_host_memory and not embed.packed and not isinstance(head, Trellis2DLinear) and getattr(head, "weight", None) is inner.embed_tokens.weight:
        raise UnsupportedArchitecture("embeddings in host memory: this model's output head is the same matrix, which the GPU needs")
    return DecoderLayout(
        names=names, embed=embed,
        lm_head=Head(head, float(getattr(cfg, "output_multiplier", 1.0)), float(getattr(cfg, "final_logit_softcapping", None) or 0.0)),
        final_norm=factor(inner, names.final_norm),
        layers=layers, hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim, eps=eps, out_eps=out_eps, act=act,
        sliding_window=int(sliding_window or 0), inv_freq=_frequencies(inner.rotary_emb, attention_kinds),
        mrope_section=tuple(int(x) for x in rope.get("mrope_section") or ()),
        final_streams=getattr(inner, names.final_streams) if names.final_streams else None,
    )


__all__ = ["DecoderLayout", "LAYOUTS", "LayerParts", "Layout", "UnsupportedArchitecture", "norm_weight", "read_layout"]

"""Reads a NemoChonk pack, which has a `params.json` and no transformers classes, as a list of decoder layers."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List

import torch
import torch.nn as nn
from safetensors import safe_open

from water.codecs.trellis2d.experts import ExpertMatrix
from water.codecs.trellis2d.linear import Trellis2DLinear
from water.decoder.head import Int8Head
from water.decoder.layout import DecoderLayout, Embedding, LayerParts, Layout, UnsupportedArchitecture
from water.decoder.wide import Connection

PACK_FORMAT = "water_trellis2d_mistral_mxfp4"
_PROMPT_BYTES = 512 << 20  # that a chunk of 2,048 tokens takes with 512 experts
_NAMES = Layout("attention_norm", None, "ffn_norm", None, "ffn", None, "w1", "w2", "norm")


@dataclass
class NemoChonkConfig:
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    vocab_size: int
    norm_eps: float
    pattern: str  # one letter per layer: M recurrence, * attention, - feed-forward, E experts of the layer before
    gdp_n_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    moe_num_experts: int
    moe_top_k: int
    moe_routed_scale: float
    moe_latent_dim: int
    moe_expert_hidden_dim: int
    dsa_top_k: int
    dsa_norm_eps: float

    @classmethod
    def from_params(cls, path: str) -> "NemoChonkConfig":
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
        g, m, a = p["gdp"], p["moe"], p["dsa"]
        whole = ("dim", "n_heads", "n_kv_heads", "head_dim", "hidden_dim", "vocab_size")
        return cls(
            **{name: int(p[name]) for name in whole}, norm_eps=float(p["norm_eps"]), pattern=str(p["hybrid_layer_pattern"]),
            gdp_n_heads=int(g["n_qk_heads"]), gdp_qk_dim=int(g["qk_head_dim"]), gdp_v_dim=int(g["v_head_dim"]),
            moe_num_experts=int(m["num_experts"]), moe_top_k=int(m["num_experts_per_tok"]), moe_routed_scale=float(m["routed_scale"]),
            moe_latent_dim=int(m["expert_latent_dim"]), moe_expert_hidden_dim=int(m["expert_hidden_dim"]),
            dsa_top_k=int(a["topk"]), dsa_norm_eps=float(a["norm_eps"]),
        )


def is_nemochonk_pack(model_dir: str) -> bool:
    path = os.path.join(model_dir, "trellis2d_manifest.json")
    if not os.path.isfile(path) or not os.path.isfile(os.path.join(model_dir, "params.json")):
        return False
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("format") == PACK_FORMAT


def _read_ahead(path: str) -> None:
    """Ask the kernel to bring the file into the page cache."""
    if not hasattr(os, "posix_fadvise"):
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        size, step = os.fstat(fd).st_size, 32 << 20
        for start in range(0, size, step):
            os.posix_fadvise(fd, start, step, os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)


class _Pack:
    """The tensors of a pack by the names of its checkpoint."""

    def __init__(self, model_dir: str, device: torch.device) -> None:
        self.device = device
        with open(os.path.join(model_dir, "trellis2d_manifest.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        shards = [os.path.join(model_dir, name) for name in sorted(os.listdir(model_dir)) if name.endswith(".safetensors")]
        self._reading = ThreadPoolExecutor(max_workers=len(shards), thread_name_prefix="read-ahead")
        for path in shards:
            self._reading.submit(_read_ahead, path)
        self._file_of: Dict[str, object] = {}
        for path in shards:
            f = safe_open(path, framework="pt", device="cpu")
            self._file_of.update(dict.fromkeys(f.keys(), f))

    def close(self) -> None:
        self._reading.shutdown(wait=False, cancel_futures=True)
        self._file_of.clear()

    def raw(self, name: str) -> torch.Tensor:
        return self._file_of[name].get_tensor(name)

    def plain(self, name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.raw(name).to(dtype).to(self.device, non_blocking=True).contiguous()

    def _packed(self, group: str, name: str) -> Dict[str, torch.Tensor]:
        return {part: self.raw(key) for part, key in self.manifest[group][name]["keys"].items()}

    def linear(self, name: str) -> Trellis2DLinear:
        return Trellis2DLinear(self._packed("quantized", f"{name}.weight"), bias=None, dtype=torch.bfloat16, device=self.device)

    def experts(self, name: str) -> ExpertMatrix:
        return ExpertMatrix(self._packed("moe_quantized", f"{name}.weight"), self.device)


def _connection(pack: _Pack, name: str) -> Connection:
    parts = ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")
    return Connection(*(pack.plain(f"{name}.{part}") for part in parts))


def _recurrence(pack: _Pack, p: str) -> SimpleNamespace:
    plain = {
        "q_conv": "q_conv1d.weight", "k_conv": "k_conv1d.weight", "v_conv": "v_conv1d.weight", "w_beta": "w_beta.weight",
        "w_decay": "w_decay.weight", "a_log": "decay.A_log", "dt_bias": "decay.dt_bias", "o_norm": "o_norm.weight",
    }
    return SimpleNamespace(
        **{name: pack.linear(f"{p}.{name}") for name in ("wq", "wk", "wv", "wo_gate", "wo")},
        **{name: pack.plain(f"{p}.{key}") for name, key in plain.items()},
    )


def _attention(pack: _Pack, p: str, cfg: NemoChonkConfig) -> SimpleNamespace:
    norm = lambda name: tuple(pack.plain(f"{p}.indexer.{name}.{part}", torch.float32) for part in ("weight", "bias"))  # noqa: E731
    indexer = SimpleNamespace(
        wk=pack.linear(f"{p}.indexer.wk"), wq=pack.linear(f"{p}.indexer.wq_b"), head_weights=pack.plain(f"{p}.indexer.weights_proj.weight"),
        k_norm=norm("k_norm"), q_norm=norm("q_input_norm"), eps=cfg.dsa_norm_eps, top_k=cfg.dsa_top_k,
    )
    names = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo"}
    return SimpleNamespace(indexer=indexer, **{name: pack.linear(f"{p}.{key}") for name, key in names.items()})


def _experts(pack: _Pack, p: str, cfg: NemoChonkConfig) -> SimpleNamespace:
    return SimpleNamespace(
        connection=Connection(pack.plain(f"{p}.shortcut_moe_reader.read_logit")), norm=pack.plain(f"{p}.shortcut_moe_pre_norm.weight"),
        gate=pack.linear(f"{p}.gate"), down=pack.linear(f"{p}.routed_expert_down_proj"), up=pack.linear(f"{p}.routed_expert_up_proj"),
        bias=pack.plain(f"{p}.router_biases", torch.float32), latent_norm=pack.plain(f"{p}.routed_expert_norm.weight"),
        w1=pack.experts(f"{p}.experts.w1"), w2=pack.experts(f"{p}.experts.w2"), chosen=cfg.moe_top_k, scale=cfg.moe_routed_scale,
    )


def _layer(pack: _Pack, i: int, cfg: NemoChonkConfig) -> LayerParts:
    """The mixer at `i` and the feed-forward part that follows it, if any."""
    letter, after = cfg.pattern[i], cfg.pattern[i + 1 : i + 2]
    p, mlp = f"layers.{i}", None
    if letter not in "M*":
        raise UnsupportedArchitecture(f"layer {i} of {cfg.pattern} follows no mixer")
    if after == "E":  # stored with its mixer
        mlp = (p, f"{p}.shared_experts")
    elif after == "-":
        mlp = (f"layers.{i + 1}", f"layers.{i + 1}.ffn.ffn")
    attends = letter == "*"
    mixer = _attention(pack, f"{p}.attention", cfg) if attends else _recurrence(pack, f"{p}.attention")
    return LayerParts(
        "full_attention" if attends else "householder", mixer,
        mlp=mlp and SimpleNamespace(w1=pack.linear(f"{mlp[1]}.w1"), w2=pack.linear(f"{mlp[1]}.w2")),
        norm=pack.plain(f"{p}.attention_norm.weight"), mlp_norm=mlp and pack.plain(f"{mlp[0]}.ffn_norm.weight"), rotated=False,
        mixer_streams=_connection(pack, f"{p}.attention_connection"), mlp_streams=mlp and _connection(pack, f"{mlp[0]}.ffn_connection"),
        experts=_experts(pack, p, cfg) if after == "E" else None,
    )


def read_nemochonk_layout(model_dir: str, device: torch.device) -> DecoderLayout:
    """Load the pack in `model_dir`. The embeddings stay in the mapped file, which saves 1.5 GiB of GPU memory."""
    cfg = NemoChonkConfig.from_params(os.path.join(model_dir, "params.json"))
    pack = _Pack(model_dir, device)
    try:
        embed = nn.Embedding.from_pretrained(pack.raw("tok_embeddings.weight").to(torch.bfloat16))
        layers: List[LayerParts] = [_layer(pack, i, cfg) for i, letter in enumerate(cfg.pattern) if letter not in "E-"]
        return DecoderLayout(
            names=_NAMES, embed=Embedding(embed, device, torch.bfloat16), lm_head=Int8Head(pack.raw("output.weight"), device),
            final_norm=pack.plain("norm.weight"), layers=layers, hidden=cfg.dim, heads=cfg.n_heads, kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim, eps=cfg.norm_eps, out_eps=cfg.norm_eps, act="clamped_relu2", sliding_window=0, inv_freq={},
            final_streams=Connection(pack.plain("wide_residual_readout.read_logit")), prompt_bytes=_PROMPT_BYTES,
        )
    finally:
        pack.close()


__all__ = ["NemoChonkConfig", "is_nemochonk_pack", "read_nemochonk_layout"]

"""Float32 CPU reference for mode-4 Water packs: the oracle every accelerator backend is tested against.

Decodes the packed bytes with plain integer arithmetic (no kernel source is shared with any target)
and runs a RMSNorm + RoPE + GQA + gated-SiLU decoder one layer at a time, so a pack larger than RAM
in float32 still fits.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from safetensors import safe_open

from water.codecs.emit import CODEC_SPECS
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_fwd

CODEBOOK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "artifacts", "water", "trellis2d_codebooks.pt"
)


def load_codebooks() -> Dict[float, np.ndarray]:
    raw = torch.load(CODEBOOK_PATH, map_location="cpu", weights_only=True)
    return {float(k): v.numpy() for k, v in raw.items()}


def lane_rows_cols() -> Tuple[np.ndarray, np.ndarray]:
    """(lane, step) -> row in 0..15 and column pair in 0..63 of a 16 x 128 half tile."""
    lane, step = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    sub, ia = step >> 2, step & 3
    return (lane >> 2) + 8 * (ia & 1), 8 * sub + (lane & 3) + 4 * (ia >> 1)


def unpack_symbols(packed: np.ndarray, rate: float) -> np.ndarray:
    """Packed words -> (n_m32, n_k128, 2 half tiles, 32 lanes, 32 steps) symbols."""
    bits = CODEC_SPECS[rate].bits_per_pair
    if rate == 2.0:
        words = packed
    elif rate == 4.0:  # (m, k, halves, half tiles, lanes, 4) -> (m, k, half tiles, lanes, 8)
        words = packed.transpose(0, 1, 3, 4, 2, 5).reshape(*packed.shape[:2], 2, 32, 8)
    else:
        words = packed.swapaxes(-1, -2)
    words = np.concatenate([words, np.zeros_like(words[..., :1])], axis=-1).astype(np.uint64)
    pos = np.arange(32) * bits
    pair = words[..., pos >> 5] | (words[..., (pos >> 5) + 1] << np.uint64(32))
    return ((pair >> (pos & 31).astype(np.uint64)) & np.uint64((1 << bits) - 1)).astype(np.int64)


def decode_tiles(packed: np.ndarray, rate: float, codebook: Optional[np.ndarray]) -> np.ndarray:
    """Packed words -> (N_pad, K_pad) float32 weights in the transformed domain, before the row scale."""
    spec = CODEC_SPECS[rate]
    sym = unpack_symbols(packed, rate)
    if spec.codec == "trellis2d":
        prev = np.concatenate([np.zeros_like(sym[..., :1]), sym[..., :-1]], axis=-1)
        pairs = codebook.astype(np.float32)[(prev & (spec.n_states - 1)) * spec.n_branches + sym]
    else:
        b = spec.bits_per_weight
        q = np.stack([sym & ((1 << b) - 1), sym >> b], axis=-1)
        q = np.where(q >= 1 << (b - 1), q - (1 << b), q)
        pairs = q.astype(np.float32) / float(1 << (b - 1))
    n_m, n_k = sym.shape[:2]
    rows, cols = lane_rows_cols()
    tiles = np.empty((n_m, n_k, 2, 16, 64, 2), dtype=np.float32)
    tiles[:, :, :, rows, cols] = pairs
    return tiles.transpose(0, 2, 3, 1, 4, 5).reshape(n_m * 32, n_k * 128)


class PackReader:
    """Tensor access for a `trellis2d_manifest.json` directory."""

    def __init__(self, pack_dir: str) -> None:
        self.dir = pack_dir
        with open(os.path.join(pack_dir, "trellis2d_manifest.json")) as f:
            self.manifest = json.load(f)
        with open(os.path.join(pack_dir, "config.json")) as f:
            self.config = json.load(f)
        self._files: Dict[str, object] = {}

    def _file(self, shard: str):
        if shard not in self._files:
            self._files[shard] = safe_open(os.path.join(self.dir, shard), framework="pt", device="cpu")
        return self._files[shard]

    def passthrough(self, name: str) -> torch.Tensor:
        return self._file(self.manifest["passthrough"][name]).get_tensor(name)

    def embedding(self, name: str) -> torch.Tensor:
        """The whole table of token embeddings, BF16 where it was packed."""
        if name not in self.manifest["quantized"]:
            return self.passthrough(name)
        from water.codecs.trellis2d.embedding import PackedEmbedding

        packed = PackedEmbedding(self.packed(name), torch.bfloat16, torch.device("cpu"))
        return torch.cat([packed.rows(ids) for ids in torch.arange(packed.num_embeddings).split(4096)])

    def packed(self, name: str) -> Dict[str, torch.Tensor]:
        entry = self.manifest["quantized"][name]
        f = self._file(entry["shard"])
        return {k: f.get_tensor(full) for k, full in entry["keys"].items()}

    def linear(self, name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        """The layer `name` as a float32 map of row vectors."""
        if name not in self.manifest["quantized"]:
            return DenseLinear(self.passthrough(name))
        return ReferenceLinear(self.packed(name), load_codebooks())


class DenseReader:
    """The same access for an unquantized Hugging Face directory."""

    def __init__(self, model_dir: str) -> None:
        with open(os.path.join(model_dir, "config.json")) as f:
            self.config = json.load(f)
        self._where = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            shard = safe_open(path, framework="pt", device="cpu")
            self._where.update({name: shard for name in shard.keys()})

    def passthrough(self, name: str) -> torch.Tensor:
        return self._where[name].get_tensor(name)

    def linear(self, name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        return DenseLinear(self.passthrough(name))


class DenseLinear:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight.float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class ReferenceLinear:
    """y = row_eff_scale * (W_code @ RHT(x[perm] / col_scale)), all in float32."""

    def __init__(self, packed: Dict[str, torch.Tensor], codebooks: Dict[float, np.ndarray]) -> None:
        if int(packed["mode"]) != 4:
            raise NotImplementedError(f"pack mode {int(packed['mode'])}")
        self.N, self.K, self.seed = (int(v) for v in packed["shape"].tolist())
        self.rate = float(packed["rate"])
        self.b_k = largest_pow2_divisor(self.K)
        self.perm = get_rht_perm(self.K, torch.device("cpu"), self.seed + 31)[0]
        self.col_inv = 1.0 / packed["col_scale"].float() if "col_scale" in packed else None
        code = decode_tiles(packed["W_packed"].numpy(), self.rate, codebooks.get(self.rate))
        self.code = torch.from_numpy(code[: self.N, : self.K])
        self.row_scale = packed["row_eff_scale"].float()

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        x = x if self.col_inv is None else x * self.col_inv
        return rht_fwd(x.index_select(-1, self.perm).contiguous(), self.b_k, self.seed)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (self.transform(x) @ self.code.T) * self.row_scale

    def dense(self) -> torch.Tensor:
        """Reconstructed (N, K) weight in the original basis."""
        return self(torch.eye(self.K)).T


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


def rope_tables(config: dict, n_pos: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if config.get("rope_scaling"):
        raise NotImplementedError(f"rope_scaling {config['rope_scaling']}")
    d = int(config["head_dim"])
    inv = 1.0 / (float(config["rope_theta"]) ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
    ang = torch.outer(torch.arange(n_pos, dtype=torch.float64), inv)
    return ang.cos().float(), ang.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


@torch.no_grad()
def reference_logits(pack_dir: str, ids: List[int], progress: bool = False) -> torch.Tensor:
    """(T, V) float32 logits of a full causal pass over `ids`."""
    return model_logits(PackReader(pack_dir), torch.tensor([ids]), progress)[0]


@torch.no_grad()
def model_logits(pack: Union[PackReader, DenseReader], ids: torch.Tensor, progress: bool = False) -> torch.Tensor:
    """(B, T, V) float32 logits of a full causal pass over the (B, T) token batch `ids`."""
    cfg = pack.config
    n_h, n_kv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, (n_b, t) = float(cfg["rms_norm_eps"]), ids.shape
    cos, sin = rope_tables(cfg, t)
    h = pack.passthrough("model.embed_tokens.weight")[ids].float()
    for li in range(cfg["num_hidden_layers"]):
        pre = f"model.layers.{li}."

        def lin(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
            return pack.linear(pre + name + ".weight")

        r = rms_norm(h, pack.passthrough(pre + "input_layernorm.weight"), eps)
        q = lin("self_attn.q_proj")(r).view(n_b, t, n_h, d).transpose(1, 2)
        k = lin("self_attn.k_proj")(r).view(n_b, t, n_kv, d).transpose(1, 2)
        v = lin("self_attn.v_proj")(r).view(n_b, t, n_kv, d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = (z.repeat_interleave(n_h // n_kv, dim=1) for z in (k, v))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + lin("self_attn.o_proj")(a.transpose(1, 2).reshape(n_b, t, n_h * d))
        r = rms_norm(h, pack.passthrough(pre + "post_attention_layernorm.weight"), eps)
        gu = torch.nn.functional.silu(lin("mlp.gate_proj")(r)) * lin("mlp.up_proj")(r)
        h = h + lin("mlp.down_proj")(gu)
        if progress:
            print(f"reference layer {li + 1}/{cfg['num_hidden_layers']}", flush=True)
    h = rms_norm(h, pack.passthrough("model.norm.weight"), eps)
    return pack.linear("lm_head.weight")(h)

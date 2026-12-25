"""Water decode on Apple GPUs: a flat launch list for RMSNorm + RoPE + GQA + gated-SiLU decoders.

Loading builds the static buffers and captures the launch list once. Each step then replays it from the
native host, and the GPU itself feeds the sampled token and position to the next step, so the decode
loop runs neither torch nor per-launch Python.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from water.codecs.emit import CODEC_SPECS
from water.codecs.cpu_reference import PackReader, load_codebooks, rope_tables
from water.metal.prefill import MetalPrefill
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor
from water.targets.base import Buffer, Graph, Launch, Size3
from water.targets.metal import MetalBackend
from water.targets.metal_prefill_synth import ATTENTION_TOKENS, KEY_BLOCK, GemmShape
from water.targets.metal_synth import (
    AttentionShape,
    GemvShape,
    gemv_name,
    rht_name,
    synthesize_attention,
    synthesize_decoder,
    synthesize_gemv,
    synthesize_rht,
)

_u32, _f32 = ctypes.c_uint32, ctypes.c_float


@dataclass(frozen=True)
class MetalTuning:
    """Launch shapes that depend on the GPU. `scripts/bench/bench_metal.py --tune` measures them."""

    gemv: Mapping[float, GemvShape]
    attention: AttentionShape
    head_simdgroups: int
    argmax_parts: int
    prefill: GemmShape


@dataclass(frozen=True)
class Layer:
    """The buffers of one decoder layer, shared by the decode and prefill graphs."""

    norm1: Buffer
    norm2: Buffer
    k_cache: Buffer
    v_cache: Buffer
    attn_in: Tuple["PackedLinear", ...]  # q, k, v
    attn_out: "PackedLinear"
    mlp_in: Tuple["PackedLinear", ...]  # gate, up
    mlp_out: Union["PackedLinear", Buffer]  # a BF16 matrix where the pack keeps one


@dataclass(frozen=True)
class PackedLinear:
    rate: float
    n: int
    k: int
    block: int
    seed: int
    words: Buffer
    row_scale: Buffer
    col_inv: Optional[torch.Tensor]

    @property
    def input_key(self) -> Tuple[int, int, bytes]:
        """Layers with equal keys see the same transformed input and may share one RHT launch."""
        return self.k, self.seed, b"" if self.col_inv is None else self.col_inv.numpy().tobytes()


class MetalDecoder:
    def __init__(self, pack_dir: str, max_seq_len: int, tuning: MetalTuning, fuse: bool) -> None:
        """`fuse` times the fusions of `water/targets/metal_fusion.py` and keeps those that win on this device."""
        self.pack = PackReader(pack_dir)
        self.cfg = self.pack.config
        self._validate(max_seq_len)
        self.be, self.tuning, self.cap = MetalBackend(), tuning, int(max_seq_len)
        # Prefill pads its last chunk and reads whole key blocks, so every per-position buffer has this many rows.
        self.room = -(-(self.cap + ATTENTION_TOKENS - 1) // KEY_BLOCK) * KEY_BLOCK
        self.weight_bytes_per_step = 0
        self.layers: List[Layer] = []
        self._codebooks: Dict[float, Buffer] = {}
        self._raw_codebooks = load_codebooks()
        self._rht: Dict[Tuple[int, int, bytes], Tuple[Buffer, Buffer, Buffer]] = {}
        launches = self._build()
        self.fusion: Optional[dict] = None
        if fuse:
            from water.targets.metal_fusion import select_fusions

            launches, self.fusion = select_fusions(self, launches)
        self.launches = launches  # one step without the sampler, for profiling
        self._forced: Graph = self.be.capture(launches)
        self._greedy: Graph = self.be.capture(launches + self._sampler())
        self.launch_count = len(launches) + 2
        self._prefill = MetalPrefill(self)

    def _validate(self, max_seq_len: int) -> None:
        c = self.cfg
        if c["hidden_act"] not in ("silu", "swish") or c["model_type"] != "llama":
            raise NotImplementedError(f"the Metal decoder covers llama-style SiLU models, not {c['model_type']}")
        if any(k.endswith(".bias") for k in self.pack.manifest["passthrough"]):
            raise NotImplementedError("biased projections")
        if not 0 < max_seq_len <= c["max_position_embeddings"]:
            raise ValueError(f"max_seq_len {max_seq_len} outside 1..{c['max_position_embeddings']}")

    # -- loading -----------------------------------------------------------------------------------
    def _put(self, t: Any) -> Buffer:
        if isinstance(t, torch.Tensor):
            t = (t.contiguous().view(torch.uint16) if t.dtype == torch.bfloat16 else t.contiguous()).numpy()
        arr = np.ascontiguousarray(t)
        buf = self.be.alloc(arr.nbytes)
        self.be.write(buf, arr.reshape(-1).view(np.uint8))
        return buf

    def _linear(self, name: str) -> PackedLinear:
        p = self.pack.packed(name + ".weight")
        if int(p["mode"]) != 4:
            raise NotImplementedError(f"{name}: pack mode {int(p['mode'])}")
        n, k, seed = (int(v) for v in p["shape"].tolist())
        words, scale = self._put(p["W_packed"]), self._put(p["row_eff_scale"].float())
        self.weight_bytes_per_step += words.nbytes + scale.nbytes
        col_inv = 1.0 / p["col_scale"].float() if "col_scale" in p else None
        return PackedLinear(float(p["rate"]), n, k, largest_pow2_divisor(k), seed, words, scale, col_inv)

    def _codebook(self, rate: float) -> Buffer:
        if rate not in self._codebooks:
            self._codebooks[rate] = self._put(self._raw_codebooks.get(rate, np.zeros((1, 2), np.float16)))
        return self._codebooks[rate]

    def _rht_tables(self, m: PackedLinear) -> Tuple[Buffer, Buffer, Buffer]:
        if m.input_key not in self._rht:
            cpu = torch.device("cpu")
            perm = get_rht_perm(m.k, cpu, m.seed + 31)[0]
            s1, s2 = get_rht_signs(m.block, cpu, m.seed)
            pre = s1.repeat(m.k // m.block)
            pre = pre if m.col_inv is None else pre * m.col_inv[perm]
            self._rht[m.input_key] = (self._put(perm.int()), self._put(pre), self._put(s2 / m.block))
        return self._rht[m.input_key]

    # -- launches ----------------------------------------------------------------------------------
    def _rht_launch(self, m: PackedLinear, source: str, out: Buffer, inputs: Sequence[Any], wait: bool) -> Launch:
        if source == "rmsnorm" and m.k != m.block:
            raise NotImplementedError(f"fused RMSNorm needs one RHT block, got {m.k} / {m.block}")
        kernel = self.be.kernel(self.be.compile(synthesize_rht(source, m.block)), rht_name(source, m.block))
        return Launch(kernel, (*self._rht_tables(m), out, *inputs), (m.k // m.block, 1, 1), (m.block // 16, 1, 1),
                      shared_bytes=4 * m.block, wait=wait)

    def _gemv(self, m: PackedLinear, x: Buffer, y: Buffer, wait: bool, residual: Optional[Buffer] = None) -> Launch:
        shape = self.tuning.gemv[m.rate]
        kernel = self.be.kernel(self.be.compile(synthesize_gemv(m.rate, shape)), gemv_name(m.rate, residual is not None))
        cb = self._codebook(m.rate)
        local = shape.codebook_space == "threadgroup" and CODEC_SPECS[m.rate].codec == "trellis2d"
        bufs = (m.words, cb, x, m.row_scale, y) + (() if residual is None else (residual,))
        return Launch(kernel, (*bufs, _u32(m.n), _u32(-(-m.k // 128))),
                      (-(-m.n // (16 * shape.simdgroups)), 1, 1), (32 * shape.simdgroups, 1, 1),
                      shared_bytes=cb.nbytes if local else 0, wait=wait)

    def _project(self, mods: Sequence[PackedLinear], source: str, inputs: Sequence[Any], outs: Sequence[Buffer],
                 residual: Optional[Buffer] = None) -> List[Launch]:
        """RHT launches for the distinct inputs of `mods`, then their GEMVs, overlapping within each stage."""
        transformed: Dict[Any, Buffer] = {}
        rht: List[Launch] = []
        for m in mods:
            if m.input_key not in transformed:
                transformed[m.input_key] = self._x[len(transformed)].view(0, 2 * m.k)
                rht.append(self._rht_launch(m, source, transformed[m.input_key], inputs, wait=not rht))
        return rht + [
            self._gemv(m, transformed[m.input_key], y, wait=i == 0, residual=residual)
            for i, (m, y) in enumerate(zip(mods, outs))
        ]

    def _build(self) -> List[Launch]:
        c, be, t = self.cfg, self.be, self.tuning
        hidden, inner, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
        n_h, n_kv, eps = c["num_attention_heads"], c["num_key_value_heads"], _f32(c["rms_norm_eps"])
        mod = be.compile(synthesize_decoder(d))
        attend, ts = be.kernel(be.compile(synthesize_attention(d, t.attention)), "attention"), t.attention
        if n_h // n_kv % ts.heads:
            raise ValueError(f"{ts} does not divide {n_h // n_kv} query heads per KV head: tune this model")

        def kernel(name: str) -> int:
            return be.kernel(mod, name)

        def go(name: str, args: Sequence[Any], groups: Size3, size: Size3, wait: bool = True) -> Launch:
            return Launch(kernel(name), tuple(args), groups, size, wait=wait)

        self.state = be.alloc(8)
        self.history = be.alloc(4 * self.room)
        self.logits = be.alloc(4 * c["vocab_size"])
        self.rope = cos, sin = tuple(self._put(z) for z in rope_tables(c, self.room))
        width = max(hidden, inner, n_h * d)
        self._x = [be.alloc(2 * width) for _ in range(3)]
        h, attn, q = be.alloc(4 * hidden), be.alloc(4 * n_h * d), be.alloc(4 * n_h * d)
        qkv, gu, normed = be.alloc(4 * (n_h + 2 * n_kv) * d), be.alloc(8 * inner), be.alloc(4 * hidden)
        q_y, k_y = qkv.view(0, 4 * n_h * d), qkv.view(4 * n_h * d, 4 * n_kv * d)
        v_y = qkv.view(4 * (n_h + n_kv) * d, 4 * n_kv * d)
        gated = be.alloc(4 * inner)
        g_y, u_y = gu.view(0, 4 * inner), gu.view(4 * inner, 4 * inner)
        self.kv_bytes = 2 * c["num_hidden_layers"] * 2 * n_kv * self.room * d

        self.embed = embed = self._put(self.pack.passthrough("model.embed_tokens.weight"))
        out = [go("embed_token", (embed, self.state, h, _u32(hidden)), (-(-hidden // 32), 1, 1), (32, 1, 1))]
        for li in range(c["num_hidden_layers"]):
            pre = f"model.layers.{li}."
            norm1 = self._put(self.pack.passthrough(pre + "input_layernorm.weight"))
            norm2 = self._put(self.pack.passthrough(pre + "post_attention_layernorm.weight"))
            k_cache, v_cache = be.alloc(self.kv_bytes // (2 * c["num_hidden_layers"])), be.alloc(
                self.kv_bytes // (2 * c["num_hidden_layers"]))
            down = pre + "mlp.down_proj"
            packed_down = down + ".weight" in self.pack.manifest["quantized"]
            layer = Layer(
                norm1, norm2, k_cache, v_cache,
                attn_in=tuple(self._linear(f"{pre}self_attn.{n}_proj") for n in "qkv"),
                attn_out=self._linear(pre + "self_attn.o_proj"),
                mlp_in=tuple(self._linear(f"{pre}mlp.{n}_proj") for n in ("gate", "up")),
                mlp_out=self._linear(down) if packed_down else self._put(self.pack.passthrough(down + ".weight")),
            )
            self.layers.append(layer)
            out += self._project(layer.attn_in, "rmsnorm", (h, norm1, eps), (q_y, k_y, v_y))
            out.append(go("rope_kv", (qkv, cos, sin, self.state, q, k_cache, v_cache,
                                      _u32(n_h), _u32(n_kv), _u32(self.room), _u32(0)),
                          (n_h + 2 * n_kv, 1, 1), (d // 2, 1, 1)))
            out.append(Launch(attend, (q, k_cache, v_cache, self.state, attn, _u32(n_h // n_kv), _u32(self.room)),
                              (n_h // ts.heads, 1, 1), (32 * ts.simdgroups, 1, 1)))
            out += self._project([layer.attn_out], "plain", (attn,), (h,), residual=h)
            out += self._project(layer.mlp_in, "rmsnorm", (h, norm2, eps), (g_y, u_y))
            if isinstance(layer.mlp_out, PackedLinear):
                out += self._project([layer.mlp_out], "silu_mul", (g_y, u_y), (h,), residual=h)
            else:  # high-rate packs keep a few down projections in BF16
                self.weight_bytes_per_step += layer.mlp_out.nbytes
                out.append(go("silu_mul", (g_y, u_y, gated), (-(-inner // 32), 1, 1), (32, 1, 1)))
                out.append(go("dense_add_bf16", (layer.mlp_out, gated, h, _u32(hidden), _u32(inner // 4)),
                              (-(-hidden // (4 * t.head_simdgroups)), 1, 1), (32 * t.head_simdgroups, 1, 1)))

        norm = self._put(self.pack.passthrough("model.norm.weight"))
        if "lm_head.weight" in self.pack.manifest["quantized"]:
            return out + self._project([self._linear("lm_head")], "rmsnorm", (h, norm, eps), (self.logits,))
        head = self._put(self.pack.passthrough("lm_head.weight"))
        self.weight_bytes_per_step += head.nbytes
        out.append(go("rmsnorm", (h, norm, normed, _u32(hidden), eps), (1, 1, 1), (32, 1, 1)))
        out.append(go("head_bf16", (head, normed, self.logits, _u32(c["vocab_size"]), _u32(hidden // 4)),
                      (-(-c["vocab_size"] // (4 * t.head_simdgroups)), 1, 1), (32 * t.head_simdgroups, 1, 1)))
        return out

    def _sampler(self) -> List[Launch]:
        v, parts = self.cfg["vocab_size"], self.tuning.argmax_parts
        mod = self.be.compile(synthesize_decoder(self.cfg["head_dim"]))
        part = self.be.alloc(4 * parts)
        return [
            Launch(self.be.kernel(mod, "argmax_part"), (self.logits, part, _u32(v), _u32(parts)), (parts, 1, 1), (32, 1, 1)),
            Launch(self.be.kernel(mod, "argmax_advance"), (self.logits, part, self.state, self.history, _u32(v), _u32(parts)),
                   (1, 1, 1), (1, 1, 1)),
        ]

    # -- decoding ----------------------------------------------------------------------------------
    def _set_state(self, pos: int, token: int) -> None:
        if not 0 <= pos < self.cap:
            raise ValueError(f"position {pos} outside the {self.cap}-token cache")
        self.be.write(self.state, np.array([pos, token], np.uint32))

    def prefill(self, tokens: Sequence[int], pos: int) -> None:
        """Write the cache entries of `tokens` at positions `pos`, ... without computing logits."""
        if pos < 0 or pos + len(tokens) > self.cap:
            raise ValueError(f"positions {pos}..{pos + len(tokens)} outside the {self.cap}-token cache")
        self._prefill.run(tokens, pos)

    def step(self, token: int, pos: int) -> np.ndarray:
        """Decode one given token; returns a live view of the logits, valid until the next step."""
        self._set_state(pos, token)
        self._forced.replay()
        self.be.synchronize()
        return np.frombuffer(self.be.host_view(self.logits), dtype=np.float32)

    def generate(self, token: int, pos: int, steps: int) -> List[int]:
        """Greedy decode of `steps` tokens starting with `token` at `pos`, sampled on the GPU."""
        if pos + steps > self.cap:
            raise ValueError(f"{pos} + {steps} tokens exceed the {self.cap}-token cache")
        self._set_state(pos, token)
        self._greedy.replay(steps)
        self.be.synchronize()
        return np.frombuffer(self.be.read(self.history), dtype=np.uint32)[pos : pos + steps].tolist()

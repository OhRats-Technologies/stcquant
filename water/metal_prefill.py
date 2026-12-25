"""Prompt processing on Apple GPUs: fixed-size chunk graphs over the buffers of a `MetalDecoder`.

A chunk of T tokens runs the layers once with T-row activations. A prompt is a sequence of replays from the
largest chunk to the smallest, and the GPU advances the position between them. The last chunk is padded: the
rows after the prompt hold unused cache entries, which causal attention never reads and later tokens overwrite.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Any, Dict, List, Sequence

import numpy as np

from water.targets.base import Buffer, Graph, Launch, Size3
from water.targets.metal_prefill_synth import (
    ATTENTION_TOKENS,
    TILE_ROWS,
    gemm_name,
    synthesize_gemm,
    synthesize_prefill,
)
from water.targets.metal_synth import rht_name, synthesize_rht

if TYPE_CHECKING:
    from water.metal_decoder import MetalDecoder, PackedLinear

_u32, _f32 = ctypes.c_uint32, ctypes.c_float


class MetalPrefill:
    def __init__(self, dec: "MetalDecoder") -> None:
        self.dec, self.be, c = dec, dec.be, dec.cfg
        self.prompt = self.be.alloc(4 * dec.room)
        self.largest = 2 * dec.tuning.prefill.group_tokens
        t, d = self.largest, c["head_dim"]
        n_h, n_kv, hidden, inner = c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"], c["intermediate_size"]
        width = max(hidden, inner, n_h * d)
        self._x = [self.be.alloc(2 * t * width) for _ in range(3)]
        self._h = self.be.alloc(4 * t * hidden)
        self._q, self._k, self._v = (self.be.alloc(2 * t * n * d) for n in (n_h, n_kv, n_kv))
        self._rotated, self._attn = self.be.alloc(2 * t * n_h * d), self.be.alloc(4 * t * n_h * d)
        self._gate, self._up = self.be.alloc(2 * t * inner), self.be.alloc(2 * t * inner)
        self._gated = self.be.alloc(4 * t * inner)
        self._module = self.be.compile(synthesize_prefill(d))
        self._graphs: Dict[int, Graph] = {}
        while t >= ATTENTION_TOKENS:
            self._graphs[t] = self.be.capture(self.launches(t))
            t //= 2

    def _go(self, name: str, args: Sequence[Any], groups: Size3, size: Size3, wait: bool = True) -> Launch:
        return Launch(self.be.kernel(self._module, name), tuple(args), groups, size, wait=wait)

    def _project(self, mods: Sequence["PackedLinear"], source: str, inputs: Sequence[Any], outs: Sequence[Buffer],
                 t: int, residual: bool = False) -> List[Launch]:
        """Batched RHTs of the distinct inputs of `mods`, then their GEMMs, overlapping within each stage."""
        be, shape = self.be, self.dec.tuning.prefill
        transformed: Dict[Any, Buffer] = {}
        out: List[Launch] = []
        for m in mods:
            if m.input_key not in transformed:
                x = transformed[m.input_key] = self._x[len(transformed)]
                blocks = m.k // m.block
                kernel = be.kernel(be.compile(synthesize_rht(source, m.block, blocks)), rht_name(source, m.block))
                out.append(Launch(kernel, (*self.dec._rht_tables(m), x, *inputs), (t * blocks, 1, 1), (m.block // 16, 1, 1),
                                  shared_bytes=4 * m.block, wait=not out))
        for i, (m, y) in enumerate(zip(mods, outs)):
            kernel = be.kernel(be.compile(synthesize_gemm(m.rate, shape)), gemm_name(m.rate, residual))
            args = (m.words, self.dec._codebook(m.rate), transformed[m.input_key], m.row_scale, y,
                    _u32(m.n), _u32(-(-m.k // 128)), _u32(t))
            out.append(Launch(kernel, args, (-(-t // shape.group_tokens), -(-m.n // TILE_ROWS), 1),
                              (32 * shape.simdgroups, 1, 1), wait=i == 0))
        return out

    def launches(self, t: int) -> List[Launch]:
        """The launch list of one chunk of `t` tokens."""
        dec, c, h = self.dec, self.dec.cfg, self._h
        hidden, inner, d = c["hidden_size"], c["intermediate_size"], c["head_dim"]
        n_h, n_kv, eps = c["num_attention_heads"], c["num_key_value_heads"], _f32(c["rms_norm_eps"])
        blocks = t // ATTENTION_TOKENS
        out = [self._go("embed_tokens", (dec.embed, dec.state, self.prompt, h, _u32(hidden)),
                        (-(-hidden // 32), t, 1), (32, 1, 1))]
        for layer in dec.layers:
            out += self._project(layer.attn_in, "rmsnorm", (h, layer.norm1, eps), (self._q, self._k, self._v), t)
            out.append(self._go("rope_kv_batch", (self._q, self._k, self._v, *dec.rope, dec.state, self._rotated,
                                                  layer.k_cache, layer.v_cache, _u32(n_h), _u32(n_kv), _u32(dec.room), _u32(t)),
                                (n_h + 2 * n_kv, t, 1), (d // 2, 1, 1)))
            out.append(self._go("attention_batch", (self._rotated, layer.k_cache, layer.v_cache, dec.state, self._attn,
                                                    _u32(n_h), _u32(n_h // n_kv), _u32(dec.room), _u32(t)),
                                (n_h, blocks, 1), (32, 1, 1)))
            out += self._project([layer.attn_out], "plain", (self._attn,), (h,), t, residual=True)
            out += self._project(layer.mlp_in, "rmsnorm", (h, layer.norm2, eps), (self._gate, self._up), t)
            if isinstance(layer.mlp_out, Buffer):
                out.append(self._go("silu_mul_batch", (self._gate, self._up, self._gated), (t * inner // 32, 1, 1), (32, 1, 1)))
                out.append(self._go("dense_add_batch", (layer.mlp_out, self._gated, h, _u32(hidden), _u32(inner), _u32(t)),
                                    (blocks, -(-hidden // TILE_ROWS), 1), (32, 1, 1)))
            else:
                out += self._project([layer.mlp_out], "silu_mul", (self._gate, self._up), (h,), t, residual=True)
        return out + [self._go("advance_state", (dec.state, _u32(t)), (1, 1, 1), (1, 1, 1))]

    def run(self, tokens: Sequence[int], pos: int) -> None:
        if not len(tokens):
            return
        self.be.write(self.prompt.view(4 * pos, 4 * len(tokens)), np.asarray(tokens, np.uint32))
        self.dec._set_state(pos, 0)
        left = -(-len(tokens) // ATTENTION_TOKENS) * ATTENTION_TOKENS
        for t, graph in self._graphs.items():
            graph.replay(left // t)
            left %= t
        self.be.synchronize()

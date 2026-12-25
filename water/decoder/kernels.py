"""NVRTC build and launch of the shared decoder kernels (`kernels/decoder.cu`).

Pointers are raw device addresses. `tokens` consecutive tokens are computed in one launch, and a
`*_stride` is the distance between two tokens of an input, in elements.
"""

from __future__ import annotations

from ctypes import c_float, c_int32, c_uint64
from pathlib import Path
from typing import Optional, Tuple

import torch

from water.targets.cuda_load import get_source_fn, launch

_SOURCE = Path(__file__).resolve().parent.parent.parent / "kernels" / "decoder.cu"
_GDN_DIM = 128
_CONV_SEGMENT = 16  # as in the kernel source

# Activations of gated MLPs, as CUDA expressions of a float.
ACTIVATIONS = {
    "silu": "(x) / (1.0f + expf(-(x)))",
    "swish": "(x) / (1.0f + expf(-(x)))",
    "relu": "fmaxf((x), 0.0f)",
    "gelu": "0.5f * (x) * erfcf(-(x) * 0.70710678f)",
    "gelu_pytorch_tanh": "0.5f * (x) * (1.0f + tanhf(0.79788456f * ((x) + 0.044715f * (x) * (x) * (x))))",
}
ACTIVATIONS["clamped_relu2"] = "((x) > 0.0f ? 256.0f * tanhf((x) * 0.0625f) * tanhf((x) * 0.0625f) : 0.0f)"
ACTIVATIONS["gelu_new"] = ACTIVATIONS["gelu_pytorch_tanh"]


class DecoderKernels:
    """The kernels for one set of sizes. A size the model does not use may be anything valid."""

    def __init__(self, device: torch.device, head_dim: int, rope_dim: int, short_conv_width: int, act: str,
                 index: Optional[Tuple[int, int]] = None) -> None:
        """`index` is the head size and the tokens per group of a sparse attention index."""
        self.device = device
        self.head_dim = head_dim
        self._short_segment = max(short_conv_width, _CONV_SEGMENT)
        source = (
            f"#define HEAD_DIM {head_dim}\n#define ROPE_DIM {rope_dim}\n#define SHORT_CONV_W {short_conv_width}\n"
            f"#define ACT(x) ({ACTIVATIONS[act]})\n"
            + (f"#define INDEX_DIM {index[0]}\n#define INDEX_GROUP {index[1]}\n" if index else "") + _SOURCE.read_text(encoding="utf-8")
        )

        def kernel(name: str):
            return get_source_fn(source, "decoder", f"{name}_kernel", device, fast_math=False)

        self._ab_proj = kernel("gdn_ab_proj")
        self._conv_gate = kernel("gdn_conv_gate")
        self._conv_state = kernel("gdn_conv_state")
        self._recurrent = kernel("gdn_recurrent")
        self._prep = kernel("gdn_prep")
        self._scan = kernel("gdn_scan")
        self._norm = kernel("gdn_norm")
        self._qkv = kernel("attn_qkv")
        self._head_gate = kernel("attn_head_gate")
        self._short_conv = kernel("short_conv")
        self._residual_norms = kernel("residual_norms")
        self._gated_act = kernel("gated_act")
        self._conv_gate_draft = kernel("gdn_conv_gate_draft")
        self._recurrent_draft = kernel("gdn_recurrent_draft")
        if index:
            self.index_dim = index[0]
            self._index = {name: kernel(f"index_{name}") for name in ("tokens", "groups", "scores", "rows")}

    def gdn_ab_proj(self, x: int, w: int, out: int, k: int, out_cols: int, tokens: int) -> None:
        args = [c_uint64(x), c_uint64(w), c_uint64(out), c_int32(k), c_int32(out_cols)]
        launch(self._ab_proj, tokens * ((out_cols + 1) // 2), 64, args, self.device)

    def gdn_conv_gate(self, qkv: int, ab: int, conv_state: int, weight: int, q: int, k: int, v: int, a_log: int,
                      dt_bias: int, beta: int, g: int, hk: int, hv: int, tokens: int, qkv_stride: int) -> None:
        ptrs = (qkv, ab, conv_state, weight, q, k, v, a_log, dt_bias, beta, g)
        channels = (2 * hk + hv) * _GDN_DIM
        args = [c_uint64(p) for p in ptrs] + [c_int32(i) for i in (hk, hv, tokens, qkv_stride)]
        blocks = (channels + 255) // 256
        launch(self._conv_gate, (blocks + 1) * -(-tokens // _CONV_SEGMENT), 256, args, self.device)
        if tokens > _CONV_SEGMENT:
            args = [c_uint64(qkv), c_uint64(conv_state), c_int32(channels), c_int32(tokens), c_int32(qkv_stride)]
            launch(self._conv_state, blocks, 256, args, self.device)

    def gdn_recurrent(self, q: int, k: int, v: int, z: int, g: int, beta: int, state: int, norm_w: int,
                      eps: float, out: int, q_scale: float, hk: int, hv: int, tokens: int, z_stride: int,
                      prep: int, sigmoid_gate: bool) -> None:
        """`prep` is scratch of `(tokens, hk, 4)` floats, unused for one token."""
        if tokens > 1:
            self._gdn_prompt(q, k, v, z, g, beta, state, norm_w, eps, out, q_scale, hk, hv, tokens, z_stride, prep, sigmoid_gate)
            return
        args = [c_uint64(p) for p in (q, k, v, z, g, beta, state, norm_w)]
        args += [c_float(eps), c_uint64(out), c_float(q_scale)] + [c_int32(i) for i in (hk, hv, tokens, z_stride, sigmoid_gate)]
        launch(self._recurrent, hv, 256, args, self.device)

    def _gdn_prompt(self, q: int, k: int, v: int, z: int, g: int, beta: int, state: int, norm_w: int,
                   eps: float, out: int, q_scale: float, hk: int, hv: int, tokens: int, z_stride: int,
                   prep: int, sigmoid_gate: bool) -> None:
        """The recurrence over many tokens, one warp per state column."""
        args = [c_uint64(q), c_uint64(k), c_uint64(prep), c_float(q_scale), c_int32(hk), c_int32(tokens)]
        launch(self._prep, (tokens * hk + 3) // 4, 128, args, self.device)
        args = [c_uint64(p) for p in (q, k, v, prep, g, beta, state, out)] + [c_int32(i) for i in (hk, hv, tokens)]
        launch(self._scan, hv * _GDN_DIM // 8, 256, args, self.device)
        args = [c_uint64(out), c_uint64(z), c_uint64(norm_w), c_float(eps)]
        args += [c_int32(i) for i in (hv, tokens, z_stride, int(sigmoid_gate))]
        launch(self._norm, (tokens * hv + 3) // 4, 128, args, self.device)

    def gdn_draft(self, qkv, ab, z, conv_state, inputs, accepted, weight, a_log, dt_bias, q, now, last, state, norm_w, eps, out,
                  q_scale, hk, hv, tokens, qkv_stride, z_stride, sigmoid_gate) -> None:
        """Convolution and recurrence of a drafted block. `now` and `last` are keys, values, log decays and betas of a block."""
        k, v, g, beta = now
        args = [qkv, ab, conv_state, inputs, accepted, weight, q, k, v, a_log, dt_bias, beta, g, hk, hv, tokens, qkv_stride]
        launch(self._conv_gate_draft, ((2 * hk + hv) * _GDN_DIM + 255) // 256 + 1, 256, args, self.device)
        args = [q, k, v, z, g, beta, *last, accepted, state, norm_w, eps, out, q_scale, hk, hv, tokens, z_stride, int(sigmoid_gate)]
        launch(self._recurrent_draft, hv, 256, args, self.device)

    # The index of sparse attention, on tensors. `first` is the row of the first token.
    def index_tokens(self, qk, q_norm, k_norm, cos, sin, first, queries, keys, eps, heads, tokens) -> None:
        args = [qk, q_norm, cos, sin, first, queries, keys, eps, heads, qk.stride(1)]
        launch(self._index["tokens"], tokens * (heads + 1), self.index_dim, args, self.device)
        launch(self._index["groups"], tokens, self.index_dim, [k_norm, cos, sin, first, keys, eps], self.device)

    def index_scores(self, queries, keys, first, scores, tokens, scale, blocks) -> None:
        args = [queries, keys, first, scores, tokens, scores.shape[1], scale]
        launch(self._index["scores"], blocks, 128, args, self.device, rows=(tokens + 3) // 4)

    def index_rows(self, chosen, first, rows) -> None:
        launch(self._index["rows"], len(rows), 128, [chosen, first, rows, chosen.shape[1], rows.shape[1]], self.device)

    def attn_qkv(self, q: int, k: int, v: int, q_norm: int, k_norm: int, cos: int, sin: int, first_row: int,
                 angle_rows: int, q_out: int, gate_out: int, k_cache: int, v_cache: int, eps: float, cap: int, is_ring: bool, heads: int,
                 kv_heads: int, tokens: int, q_stride: int, kv_stride: int, round_norm: bool) -> None:
        ptrs = (q, k, v, q_norm, k_norm, cos, sin, first_row, angle_rows, q_out, gate_out, k_cache, v_cache)
        ints = (cap, int(is_ring), heads, kv_heads, tokens, q_stride, kv_stride, int(round_norm))
        args = [c_uint64(p) for p in ptrs] + [c_float(eps)] + [c_int32(i) for i in ints]
        launch(self._qkv, tokens * (heads + 2 * kv_heads), self.head_dim, args, self.device)

    def attn_head_gate(self, attn: int, x: int, w: int, out: int, heads: int, hidden: int, tokens: int) -> None:
        args = [c_uint64(p) for p in (attn, x, w, out)] + [c_int32(heads), c_int32(hidden)]
        launch(self._head_gate, tokens * heads, 128, args, self.device)

    def short_conv(self, bcx: int, state: int, weight: int, bias: int, out: int, hidden: int, tokens: int) -> None:
        columns, segments = (hidden + 255) // 256, -(-tokens // self._short_segment)
        for state_only, blocks in ((0, columns * segments), (1, columns if segments > 1 else 0)):
            if blocks:
                args = [c_uint64(p) for p in (bcx, state, weight, bias, out)] + [c_int32(i) for i in (hidden, tokens, state_only)]
                launch(self._short_conv, blocks, 256, args, self.device)

    def residual_norms(self, h: int, x: int, post_w: int, next_w: int, next_out: int, hidden: int, post_eps: float,
                       next_eps: float, tokens: int) -> None:
        args = [c_uint64(p) for p in (h, x, post_w, next_w, next_out)] + [c_int32(hidden), c_float(post_eps), c_float(next_eps)]
        launch(self._residual_norms, tokens, 256, args, self.device)

    def gated_act(self, gu: int, out: int, width: int, tokens: int) -> None:
        args = [c_uint64(gu), c_uint64(out), c_int32(width), c_int32(tokens)]
        launch(self._gated_act, (tokens * width + 255) // 256, 256, args, self.device)


__all__ = ["ACTIVATIONS", "DecoderKernels"]

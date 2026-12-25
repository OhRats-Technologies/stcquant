"""Mixers whose state is overwritten by every token: gated delta and the short convolution."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Tuple

import torch

from water.codecs.trellis2d.linear import Trellis2DLinear
from water.codecs.trellis2d.ops import fused_rmsnorm_bf16
from water.decoder.layout import LayerParts, UnsupportedArchitecture
from water.decoder.parts import Projections, Span, apply_linear, row_stride, width_of

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder


class GatedDelta:
    """Gated delta recurrence: causal convolution, then one 128 x 128 state per value head."""

    SIZE, WIDTH = 128, 4  # fixed in kernels/decoder.cu

    def __init__(self, dec: "Decoder", index: int, parts: LayerParts) -> None:
        m, size = parts.mixer, self.SIZE
        self.dec = dec
        self.hv = m.in_proj_a.weight.shape[0]
        self.hk = (width_of(m.in_proj_qkv) // size - self.hv) // 2
        conv = m.conv1d.weight.data
        self.channels = (2 * self.hk + self.hv) * size
        if conv.shape != (self.channels, 1, self.WIDTH) or m.conv1d.bias is not None or width_of(m.in_proj_z) != self.hv * size:
            raise UnsupportedArchitecture(f"gated delta layer with convolution {tuple(conv.shape)}")
        self.ab = torch.cat([m.in_proj_a.weight.data, m.in_proj_b.weight.data]).to(dec.device, dtype=dec.dtype).contiguous()
        self.conv = conv.squeeze(1).to(dec.device, dtype=dec.dtype).contiguous()
        self.a_log, self.dt_bias, self.norm = (
            t.data.to(dec.device, dtype=torch.float32).contiguous() for t in (m.A_log, m.dt_bias, m.norm.weight)
        )
        self.qkvz = Projections(m, ("in_proj_qkv", "in_proj_z"))
        self.out = m.out_proj
        gate = getattr(m.norm, "activation", "silu")
        if gate not in ("silu", "sigmoid"):
            raise UnsupportedArchitecture(f"gated delta with an output gate of {gate!r}")
        self.sigmoid_gate = gate == "sigmoid"

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {
            "gdn_conv": ((self.channels, self.WIDTH), self.dec.dtype),
            "gdn": ((self.hv, self.SIZE, self.SIZE), torch.float32),
        }

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        self.conv_state, self.state = state["gdn_conv"], state["gdn"]

    def allow_drafts(self, tokens: int) -> None:
        """Buffers for blocks of `tokens` tokens that the state reads once they are accepted."""
        new = lambda width, dtype: torch.zeros((tokens, width), device=self.dec.device, dtype=dtype)  # noqa: E731
        bf16 = self.dec.dtype
        self._drafted_inputs = new(self.channels, bf16)
        self._drafted = [
            (new(self.hk * self.SIZE, bf16), new(self.hv * self.SIZE, bf16), new(self.hv, torch.float32), new(self.hv, bf16)) for _ in range(2)
        ]

    def __call__(self, h, normed, norm, span: Span, residual) -> torch.Tensor:
        dec, lay, ws, n = self.dec, self.dec.layout, span.ws, span.n
        x = fused_rmsnorm_bf16(h, norm, lay.eps) if normed is None else normed
        qkv, z = self.qkvz.split(h, x, norm, lay.eps)
        hk, hv, size = self.hk, self.hv, self.SIZE
        ab = ws("ab", n, 2 * hv, dtype=dec.dtype).data_ptr()
        dec.kernels.gdn_ab_proj(x.data_ptr(), self.ab.data_ptr(), ab, lay.hidden, 2 * hv, n)
        if span.draft is not None:
            return apply_linear(self.out, self._draft(qkv, z, ab, span), residual)
        q, k, v = (ws(name, n, w * size, dtype=dec.dtype).data_ptr() for name, w in (("gdn_q", hk), ("gdn_k", hk), ("gdn_v", hv)))
        beta = ws("beta", n, hv, dtype=dec.dtype).data_ptr()
        g = ws("g", n, hv, dtype=torch.float32).data_ptr()
        out = ws("gdn_out", 1, n, hv * size, dtype=dec.dtype)
        dec.kernels.gdn_conv_gate(
            qkv.data_ptr(), ab, self.conv_state.data_ptr(), self.conv.data_ptr(), q, k, v,
            self.a_log.data_ptr(), self.dt_bias.data_ptr(), beta, g, hk, hv, n, row_stride(qkv),
        )
        dec.kernels.gdn_recurrent(
            q, k, v, z.data_ptr(), g, beta, self.state.data_ptr(), self.norm.data_ptr(), lay.eps, out.data_ptr(),
            1.0 / math.sqrt(size), hk, hv, n, row_stride(z), ws("prep", n, hk, 4, dtype=torch.float32).data_ptr(), self.sigmoid_gate,
        )
        return apply_linear(self.out, out, residual)

    def _draft(self, qkv: torch.Tensor, z: torch.Tensor, ab: int, span: Span) -> torch.Tensor:
        """The outputs of a drafted block. The state first reads the accepted tokens of the last one and no others."""
        dec, ws, n, draft = self.dec, span.ws, span.n, span.draft
        q = ws("gdn_q", n, self.hk * self.SIZE, dtype=dec.dtype)
        out = ws("gdn_out", 1, n, self.hv * self.SIZE, dtype=dec.dtype)
        now, last = self._drafted[draft.phase], self._drafted[1 - draft.phase]
        dec.kernels.gdn_draft(
            qkv, ab, z, self.conv_state, self._drafted_inputs, draft.accepted, self.conv, self.a_log, self.dt_bias, q, now, last,
            self.state, self.norm, dec.layout.eps, out, 1.0 / math.sqrt(self.SIZE), self.hk, self.hv, n, row_stride(qkv), row_stride(z), self.sigmoid_gate,
        )
        return out


class ShortConv:
    """Gated depthwise causal convolution."""

    def __init__(self, dec: "Decoder", index: int, parts: LayerParts) -> None:
        m = parts.mixer
        self.dec = dec
        self.into, self.out = m.in_proj, m.out_proj
        self.weight = m.conv.weight.data.squeeze(1).to(dec.device, dtype=dec.dtype).contiguous()
        bias = m.conv.bias
        self.bias = None if bias is None else bias.data.to(dec.device, dtype=dec.dtype).contiguous()

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {"conv": ((self.dec.layout.hidden, self.weight.shape[1] - 1), self.dec.dtype)}

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        self.state = state["conv"]

    def __call__(self, h, normed, norm, span: Span, residual) -> torch.Tensor:
        dec, lay, ws = self.dec, self.dec.layout, span.ws
        if normed is None and isinstance(self.into, Trellis2DLinear):
            bcx = self.into.forward_from_rmsnorm(h, norm, lay.eps)
        else:
            bcx = self.into(fused_rmsnorm_bf16(h, norm, lay.eps) if normed is None else normed)
        y = ws("conv_out", 1, ws.n, lay.hidden, dtype=dec.dtype)
        dec.kernels.short_conv(
            bcx.data_ptr(), self.state.data_ptr(), self.weight.data_ptr(), self.bias.data_ptr() if self.bias is not None else 0,
            y.data_ptr(), lay.hidden, ws.n,
        )
        return apply_linear(self.out, y, residual)

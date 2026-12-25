"""A recurrent mixer that applies three Householder-like updates per token to one matrix per head."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import torch
import torch.nn.functional as F

from water.decoder.layout import LayerParts, UnsupportedArchitecture
from water.decoder.parts import Projections, Span, apply_linear, row_stride, width_of
from water.targets.cuda_load import file_kernels, launch

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder


class HouseholderRecurrence:
    """Causal convolutions of queries, keys and values, the recurrence over one `(V, K)` state per head, and a gated norm."""

    HEADS, K, V, UPDATES = 24, 128, 64, 3  # fixed in kernels/householder.cu
    CONV = 4  # tokens that a filter sees
    _SEGMENT = 16  # tokens per block of the convolution of a prompt

    def __init__(self, dec: "Decoder", index: int, parts: LayerParts) -> None:
        m = parts.mixer
        self.dec = dec
        self.widths = (self.HEADS * self.K, self.UPDATES * self.HEADS * self.K, self.UPDATES * self.HEADS * self.V)
        self.gate_width = self.HEADS * self.V
        found = tuple(width_of(p) for p in (m.wq, m.wk, m.wv, m.wo_gate))
        if found != (*self.widths, self.gate_width):
            raise UnsupportedArchitecture(f"a Householder recurrence with projections to {found}; the kernels take {(*self.widths, self.gate_width)}")
        filters = [m.q_conv, m.k_conv, m.v_conv]
        if any(f.numel() != width * self.CONV for f, width in zip(filters, self.widths)):
            raise UnsupportedArchitecture(f"convolutions of {[tuple(f.shape) for f in filters]}; the kernels take {self.CONV} tokens")
        self.filters = filters
        self.beta_decay = torch.cat([m.w_beta, m.w_decay]).contiguous()  # of each update, then of each head
        self.a_log, self.dt_bias, self.norm = m.a_log, m.dt_bias, m.o_norm
        self.qkvg, self.out = Projections(m, ("wq", "wk", "wv", "wo_gate")), m.wo
        self._fns = file_kernels("householder", dec.device)

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {
            "householder": ((self.HEADS, self.V, self.K), torch.float32),
            "householder_conv": (((self.CONV - 1) * sum(self.widths),), self.dec.dtype),
        }

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        rows = self.CONV - 1
        self.state = state["householder"]
        self.last = [part.view(rows, -1) for part in state["householder_conv"].split([rows * w for w in self.widths])]

    def __call__(self, h, normed, norm, span: Span, residual) -> torch.Tensor:
        dec, n = self.dec, span.n
        if normed is None:
            raise UnsupportedArchitecture("the Householder recurrence takes a normalized input")
        with dec.side.fork(span):
            beta, decay = (part.contiguous() for part in F.linear(normed[0], self.beta_decay).split([self.UPDATES * self.HEADS, self.HEADS], dim=-1))
        *qkv, gate = self.qkvg.split(normed, normed, None, dec.layout.eps)
        gate = gate[0].contiguous()
        out = span.ws("householder_out", 1, n, self.gate_width, dtype=dec.dtype)
        (self._step if n == 1 else self._prompt)(qkv, beta, decay, out, span)
        self._launch("gate_norm", n * self.HEADS, self.V, [out, gate, self.norm, n, self.HEADS, self.V])
        return apply_linear(self.out, out, residual)

    def _launch(self, name: str, blocks: int, threads: int, args, rows: int = 1) -> None:
        launch(self._fns[name], blocks, threads, args, self.dec.device, rows=rows)

    def _step(self, qkv, beta, decay, out, span: Span) -> None:
        qkv = [t.contiguous() for t in qkv]
        self._launch("conv_step", sum(self.widths) // 256, 256, [t for part in zip(qkv, self.filters, self.last) for t in part])
        self.dec.side.join(span)
        args = [*qkv, beta, decay, self.a_log, self.dt_bias, self.state, out, 1, self.HEADS, self.V]
        self._launch("householder_step", self.V // 8, 256, args, rows=self.HEADS)

    def _prompt(self, qkv, beta, decay, out, span: Span) -> None:
        n, dtype = span.n, self.dec.dtype
        stride = row_stride(qkv[0]) if self.qkvg.fused else 0  # zero for projections apart, whose rows are dense
        mixed = [span.ws(f"householder_{name}", n, width, dtype=dtype) for name, width in zip("qkv", self.widths)]
        args = [t for part in zip(qkv, self.filters, self.last, mixed) for t in part]
        self._launch("conv_prompt", sum(self.widths) // 256, 256, [*args, n, stride], rows=-(-n // self._SEGMENT))
        keep = self.CONV - 1
        for last, new in zip(self.last, qkv):
            last.copy_(new[0, -keep:] if n >= keep else torch.cat([last, new[0]])[-keep:])
        self.dec.side.join(span)
        prepared = span.ws("householder_prep", n * self.HEADS, 16, dtype=torch.float32)
        q, k, v = mixed
        self._launch("householder_prep", n, 32 * self.HEADS, [q, k, beta, decay, self.a_log, self.dt_bias, prepared, n, self.HEADS])
        self._launch("householder_scan", self.V // 4, 128, [q, k, v, prepared, self.state, out, n, self.HEADS, self.V], rows=self.HEADS)

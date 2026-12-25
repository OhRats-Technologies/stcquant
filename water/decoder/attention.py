"""Grouped-query attention with norms, rotary angles, output gates and a cache of the caller's choice."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from water.codecs.trellis2d.linear import Trellis2DLinear
from water.codecs.trellis2d.ops import fused_rmsnorm_bf16, fused_sigmoid_mul_bf16
from water.decoder.caches import RowCache
from water.decoder.layout import LayerParts, UnsupportedArchitecture, norm_weight
from water.decoder.sparse import IndexedRows, index_type
from water.decoder.parts import Projections, Span, apply_linear, row_stride, width_of
from water.planning.kv_math import RING_EXTRA

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder


class Rope:
    """Rotary angles, one row per cache position. The decode graph holds the address, so rows change in place."""

    def __init__(self, inv_freq: torch.Tensor, scale: float, mrope_section: Sequence[int], rows: int, device: torch.device) -> None:
        self.inv_freq = inv_freq.to(device)
        self.scale = scale
        self.section = mrope_section
        self.cos = torch.empty((rows, inv_freq.numel()), device=device, dtype=torch.float32)
        self.sin = torch.empty_like(self.cos)
        self._text = False
        self.set_positions(None)

    def set_positions(self, positions: Optional[torch.Tensor]) -> None:
        """Positions `(3, n)` of the first `n` rows; later rows continue as text. None is text only."""
        if positions is None and self._text:
            return
        rows = torch.arange(self.cos.shape[0], device=self.cos.device)
        if positions is not None:
            if not self.section:
                raise ValueError("This model has no multimodal rotary positions.")
            n = positions.shape[1]
            rows = rows.expand(3, -1).clone()
            rows[:, n:] += int(positions.max()) + 1 - n
            rows[:, :n] = positions.to(rows.device)
        time = rows if positions is None else rows[0]
        angles = time.float().unsqueeze(1) * self.inv_freq
        if positions is not None:
            for axis in (1, 2):  # interleaved as time, height, width, time, ...
                idx = slice(axis, 3 * self.section[axis], 3)
                angles[:, idx] = rows[axis].float().unsqueeze(1) * self.inv_freq[idx]
        torch.cos(angles, out=self.cos).mul_(self.scale)
        torch.sin(angles, out=self.sin).mul_(self.scale)
        self._text = positions is None


class Attention:
    """Projections, norms, rotation and gate of one layer. `cache` holds the keys and computes the attention."""

    def __init__(self, dec: "Decoder", index: int, parts: LayerParts) -> None:
        m, lay = parts.mixer, dec.layout
        self.dec, self.index = dec, index
        self.window = lay.sliding_window if parts.kind == "sliding_attention" else 0
        self.kind = parts.kind if parts.rotated else None
        self.rope = None
        self.scale = float(getattr(m, "scaling", 1.0 / math.sqrt(lay.head_dim)))
        self.cache = None  # of `target` and `attend`, in caches.py
        self._read_norms(m)
        self.sparse = index_type(m.indexer)(dec, m.indexer) if getattr(m, "indexer", None) is not None else None
        width = lay.heads * lay.head_dim
        q_width = width_of(m.q_proj)
        self.interleaved_gate = q_width == 2 * width  # each query head is followed by its output gate
        if not self.interleaved_gate and q_width != width:
            raise UnsupportedArchitecture(f"q_proj has {q_width} outputs for {lay.heads} heads of {lay.head_dim}")
        names, self.head_gate = ["q_proj", "k_proj", "v_proj"], None
        gate = getattr(m, "gate_proj", None) or getattr(m, "g_proj", None)
        self.full_gate = gate is not None and width_of(gate) == width  # one gate per output, projected beside q, k and v
        if self.full_gate:
            names.append("gate_proj" if getattr(m, "gate_proj", None) is not None else "g_proj")
        elif gate is not None:
            if type(gate) is not nn.Linear or gate.bias is not None or width_of(gate) != lay.heads:
                raise UnsupportedArchitecture("an attention gate per head must be a plain matrix")
            self.head_gate = gate.weight.data.to(dec.device, dtype=dec.dtype).contiguous()
        self.qkv, self.out = Projections(m, names), m.o_proj
        # A kernel gates 32 heads of 128 while it transforms the input of the output projection.
        self.gate_in_out = (self.full_gate or self.interleaved_gate) and lay.head_dim == 128 and isinstance(self.out, Trellis2DLinear) and self.out.takes_gated_heads

    def _read_norms(self, m: nn.Module) -> None:
        lay, dev = self.dec.layout, self.dec.device
        self.q_norm = self.k_norm = None
        self.round_norm = True
        if getattr(m, "qk_norm", None) is not None:
            shared = m.qk_norm
            ones = torch.ones(lay.head_dim, dtype=torch.float32)
            self.k_norm = (ones if getattr(shared, "weight", None) is None else norm_weight(shared, lay.eps, "qk_norm")[0]).to(dev)
            self.q_norm = self.k_norm * float(getattr(m, "qk_scale_factor", 1.0))
        elif getattr(m, "q_norm", None) is not None:
            self.q_norm, centered = norm_weight(m.q_norm, lay.eps, "q_norm")
            self.k_norm, _ = norm_weight(m.k_norm, lay.eps, "k_norm")
            self.round_norm = not centered

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        lay, limit = self.dec.layout, self.dec.max_seq_len
        self.is_ring = 0 < self.window < limit
        rows = min(limit, self.window + RING_EXTRA) if self.is_ring else limit
        shapes = {"ring" if self.is_ring else "rows": ((2 * lay.kv_heads, rows, lay.head_dim), self.dec.dtype)}
        if self.sparse is not None:
            if self.window:
                raise UnsupportedArchitecture("sparse attention inside a window")
            shapes["index"] = self.sparse.state_shape(limit)
        return shapes

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        both = state["ring" if self.is_ring else "rows"]
        rows = [half.unsqueeze(0) for half in both.split(both.shape[0] // 2)]
        if self.sparse is not None:
            self.sparse.bind(state["index"], self.rope)
            self.cache = IndexedRows(*rows, self.sparse)
        else:
            self.cache = RowCache(*rows, self.window, self.is_ring)

    def __call__(self, h, normed, norm, span: Span, residual) -> torch.Tensor:
        dec, lay, ws, n = self.dec, self.dec.layout, span.ws, span.n
        if normed is None and (self.head_gate is not None or self.sparse is not None):
            normed = fused_rmsnorm_bf16(h, norm, lay.eps)
        if self.sparse is not None:
            self.sparse.read(normed, span)
        q, k, v, *gate = self.qkv.split(h, normed, norm, lay.eps)
        heads, width = (lay.heads, lay.head_dim), lay.heads * lay.head_dim
        queries = ws("q", n, *heads, dtype=dec.dtype)
        gate = gate[0] if gate else ws("gate", 1, n, width, dtype=dec.dtype) if self.interleaved_gate else None
        cache = span.caches.get(self.index, self.cache)
        new = cache.target(span)
        address = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
        dec.kernels.attn_qkv(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), address(self.q_norm), address(self.k_norm),
            address(self.rope and self.rope.cos), address(self.rope and self.rope.sin),
            new.first.data_ptr(), (span.rows if span.angles is None else span.angles).data_ptr(),
            queries.data_ptr(), address(gate) if self.interleaved_gate else 0, new.keys.data_ptr(), new.values.data_ptr(),
            lay.eps, new.keys.shape[2], new.is_ring, lay.heads, lay.kv_heads, n, row_stride(q), row_stride(k), self.round_norm,
        )
        if self.gate_in_out:
            attn = ws("heads", 1, lay.heads, n, lay.head_dim, dtype=dec.dtype)
            cache.attend(queries.transpose(0, 1).unsqueeze(0), new, span, self.scale, attn)
            return self.out.forward_from_gated_heads(attn, gate, row_stride(gate), residual=residual)
        attn = ws("attention", n, *heads, dtype=dec.dtype)
        cache.attend(queries.transpose(0, 1).unsqueeze(0), new, span, self.scale, attn.transpose(0, 1).unsqueeze(0))
        flat = attn.view(1, n, width)
        if self.head_gate is not None:
            flat = ws("gated", 1, n, width, dtype=dec.dtype)
            dec.kernels.attn_head_gate(
                attn.data_ptr(), normed.data_ptr(), self.head_gate.data_ptr(), flat.data_ptr(), lay.heads, lay.hidden, n
            )
        elif gate is not None:
            flat = fused_sigmoid_mul_bf16(flat, gate)
        return apply_linear(self.out, flat, residual)

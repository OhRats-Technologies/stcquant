"""Where attention layers keep their keys and values.

The attention layer writes the keys and values of a span to `target(span)` and then calls `attend`. A cache
whose rows are the positions themselves is its own target; the others receive new rows in a buffer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from water.decoder.parts import Span
from water.kv.flash_decode import block_splits, causal_attention, flash_decode_bf16, flash_decode_k4v2
from water.kv.kv_cache import SlotKVCache, StaticKVCache
from water.kv.quant_kv import QuantFullLayer


@dataclass
class Target:
    """Keys and values `(1, heads, rows, head_dim)`, and the row of the first token `(1,)`, modulo the rows of a ring."""

    keys: torch.Tensor
    values: torch.Tensor
    first: torch.Tensor
    is_ring: bool = False


def attend_rows(q, keys, values, span: Span, scale: float, window: int, is_ring: bool, out) -> None:
    """Attention of the span over cached rows that already hold its own keys."""
    if span.mask is None:
        causal_attention(q, keys, values, span.rows, scale, sliding_window=window, is_ring=is_ring, out=out)
        return
    positions = span.rows if span.angles is None else span.angles
    flash_decode_bf16(
        q, keys, values, span.rows[:1], positions, span.mask, scale, sliding_window=window, is_ring=is_ring,
        num_splits=block_splits(q.device, keys.shape[1], span.n, bool(window)), out=out,
    )


class RowCache:
    """BF16 rows, one per position, or a ring that holds the window and one chunk."""

    def __init__(self, keys: torch.Tensor, values: torch.Tensor, window: int = 0, is_ring: bool = False) -> None:
        self.keys, self.values, self.window, self.is_ring = keys, values, window, is_ring

    def target(self, span: Span) -> Target:
        return Target(self.keys, self.values, span.rows, self.is_ring)

    def attend(self, q: torch.Tensor, new: Target, span: Span, scale: float, out: torch.Tensor) -> None:
        attend_rows(q, self.keys, self.values, span, scale, self.window, self.is_ring, out)


class PackedCache:
    """Full attention over packed bit-plane blocks. A drafted block waits in `layer.pending_k` until it is accepted."""

    def __init__(self, kv: StaticKVCache, index: int) -> None:
        self.kv, self.index = kv, index
        self.layer: QuantFullLayer = kv.quant_layers[index]
        self._zero = torch.zeros(1, device=kv.device, dtype=torch.int32)
        self._blocks: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}  # of each captured block size

    def _buffers(self, n: int, keep: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        def pair() -> Tuple[torch.Tensor, torch.Tensor]:
            shape = (1, self.layer.H, n, self.layer.D)
            return tuple(torch.zeros(shape, device=self.kv.device, dtype=self.kv.dtype) for _ in range(2))

        if not keep:
            return pair()
        if n not in self._blocks:
            self._blocks[n] = pair()
        return self._blocks[n]

    def target(self, span: Span) -> Target:
        return Target(*self._buffers(span.n, keep=span.mask is not None), self._zero)

    def set_pending(self, n: int) -> None:
        """Name the keys and values that the graph for `n` tokens has just written."""
        self.layer.pending_k, self.layer.pending_v = self._blocks[n]

    def attend(self, q: torch.Tensor, new: Target, span: Span, scale: float, out: torch.Tensor) -> None:
        kv, n = self.kv, span.n
        if span.mask is not None:
            per_block, splits = packed_splits(q.device, self.layer.H, n)
            out.copy_(flash_decode_k4v2(
                q, self.layer, new.keys, new.values, span.rows[:1], kv.packed_blocks, kv.packed_end, span.mask, scale=scale,
                total_splits=splits, q_per_cta=per_block,
            ))
            return
        start = kv.seq_len
        if start == 0:
            causal_attention(q, new.keys, new.values, span.rows, scale, out=out)
            self.layer.prefill_store(new.keys, new.values, n)
            return
        rows = [torch.cat(pair, dim=2) for pair in zip(kv.decode_full_layer(self.index, start), (new.keys, new.values))]
        causal_attention(q, *rows, span.rows, scale, out=out)
        self.layer.prefill_append(new.keys, new.values, start)


class SlotRows:
    """One layer of several requests: consecutive parts of the span belong to different slots."""

    def __init__(self, index: int, slots: Sequence[SlotKVCache], lengths: Sequence[int], shared: Optional[Dict]) -> None:
        self.index, self.slots, self.lengths, self.shared = index, slots, lengths, shared
        self._zero = torch.zeros(1, device=slots[0].device, dtype=torch.int32)

    def target(self, span: Span) -> Target:
        slot = self.slots[0]
        shape = (1, slot.num_kv_heads, span.n, slot.head_dim)
        return Target(*(torch.empty(shape, device=slot.device, dtype=slot.dtype) for _ in range(2)), self._zero)

    def attend(self, q: torch.Tensor, new: Target, span: Span, scale: float, out: torch.Tensor) -> None:
        done = 0
        for slot, n in zip(self.slots, self.lengths):
            part, start, end = slice(done, done + n), slot.seq_len, slot.seq_len + n
            slot.write_layer(self.index, new.keys[:, :, part], new.values[:, :, part], start)
            ring = slot.is_ring[self.index]
            keys, values = slot.read_sliding_kv(self.index, end, start) if ring else slot.read_full_kv(self.index, end, self.shared)
            rows = torch.arange(keys.shape[2] - n, keys.shape[2], device=q.device, dtype=torch.int32)
            causal_attention(q[:, :, part], keys, values, rows, scale, sliding_window=slot.sliding_window if ring else 0, out=out[:, :, part])
            done += n


class LaneRows:
    """One layer of several requests for a captured step: token `j` of the span is the next one of slot `j`.

    The graph reads the positions from `starts` `(slots, 4)`, whose rows are 16 bytes apart because Triton compiles
    again for other addresses, and the keys from the slots' own buffers.
    """

    def __init__(self, index: int, slots: Sequence[SlotKVCache], starts: torch.Tensor) -> None:
        self.starts, self.lanes = starts, []
        for slot in slots:
            ring = slot.is_ring[index]
            self.lanes.append((*slot.rows(index), slot.sliding_window if ring else 0, ring))
        self._shape = (slots[0].num_kv_heads, len(slots), slots[0].head_dim)
        self._zero = torch.zeros(1, device=starts.device, dtype=torch.int32)

    def target(self, span: Span) -> Target:
        keys = self.lanes[0][0]
        return Target(*(torch.empty((1, *self._shape), device=keys.device, dtype=keys.dtype) for _ in range(2)), self._zero)

    def attend(self, q: torch.Tensor, new: Target, span: Span, scale: float, out: torch.Tensor) -> None:
        for j, (keys, values, window, ring) in enumerate(self.lanes):
            part, position = slice(j, j + 1), self.starts[j, :1]
            row = position.long() % keys.shape[2]
            keys.index_copy_(2, row, new.keys[:, :, part])
            values.index_copy_(2, row, new.values[:, :, part])
            causal_attention(q[:, :, part], keys, values, position, scale, sliding_window=window, is_ring=ring, out=out[:, :, part])


def packed_splits(device: torch.device, kv_heads: int, n: int) -> Tuple[int, int]:
    """Query tokens per block, and parts of the packed keys, for a drafted block of `n` tokens."""
    from water.kv.k4v2_cuda import supports_w16

    processors = torch.cuda.get_device_properties(device).multi_processor_count
    if n == 16 and supports_w16():
        # One block per processor. The reduction joins at most 128 parts, of which one is not packed.
        return 16, max(8, min(127, -(-processors // max(1, kv_heads)))) + 1
    per_block = 8 if n >= 8 else 1
    groups = max(1, kv_heads * max(1, n // per_block))
    splits = 8
    while splits < 64 and splits < 1.2 * processors / groups + 1.0:
        splits *= 2
    return per_block, splits


def caches_of(kv: StaticKVCache) -> List[object]:
    """The cache of each layer of `kv`."""
    return [
        PackedCache(kv, i) if kv.is_quant[i]
        else RowCache(kv.k[i], kv.v[i], kv.sliding_window if kv.is_windowed[i] else 0, kv.is_ring[i])
        for i in range(len(kv.k))
    ]

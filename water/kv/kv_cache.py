"""Preallocated static KV caches: BF16 rings for sliding layers, packed Water bit-plane blocks for full layers."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch

from water.planning.kv_math import BLOCK_B, RING_CAP, RING_EXTRA, SINK
from water.kv.kv_fused import fused_decode_side
from water.kv.quant_kv import QuantFullLayer, encode_kv_blocks_multi


class StaticKVCache:
    """Static KV cache with optional packed bit-plane storage for full-attention layers."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        sliding_window: int = 0,
        layer_types: Optional[List[str]] = None,
        ring_extra: int = 2048,
        quantize_full: bool = False,
        kv_bits_k: int = 4,
        kv_bits_v: int = 2,
    ):
        self.max_seq_len = max_seq_len
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.device = device
        self.dtype = dtype
        self.sliding_window = int(sliding_window or 0)
        self.is_ring: List[bool] = []
        self.is_windowed: List[bool] = []
        self.is_quant: List[bool] = []
        self.cache_len: List[int] = []
        self.ring_cap = 0
        self.ring_chunk = max(1, int(ring_extra))
        if self.sliding_window > 0 and max_seq_len > self.sliding_window:
            self.ring_cap = min(max_seq_len, self.sliding_window + max(16, int(ring_extra)))
            self.ring_chunk = max(1, min(int(ring_extra), self.ring_cap - self.sliding_window))
        self.k: List[Optional[torch.Tensor]] = []
        self.v: List[Optional[torch.Tensor]] = []
        self.quant_layers: Dict[int, QuantFullLayer] = {}
        for i in range(num_layers):
            sliding = bool(layer_types and i < len(layer_types) and layer_types[i] == "sliding_attention")
            ring = sliding and self.ring_cap > 0
            quant = bool(quantize_full and not sliding and kv_bits_k > 0 and kv_bits_v > 0)
            size = self.ring_cap if ring else max_seq_len
            self.is_ring.append(ring)
            self.is_windowed.append(sliding and self.sliding_window > 0)
            self.is_quant.append(quant)
            self.cache_len.append(size)
            if quant:
                self.quant_layers[i] = QuantFullLayer(
                    num_kv_heads, head_dim, max_seq_len, kv_bits_k, kv_bits_v, device, dtype
                )
                self.k.append(None)
                self.v.append(None)
            else:
                self.k.append(torch.zeros((1, num_kv_heads, size, head_dim), device=device, dtype=dtype))
                self.v.append(torch.zeros((1, num_kv_heads, size, head_dim), device=device, dtype=dtype))
        self.has_quantized_full = bool(self.quant_layers)
        self.seq_len = 0
        # Of the packed layers, for captured graphs: sealed blocks, and the position after them.
        self.packed_blocks = torch.zeros(1, device=device, dtype=torch.int32)
        self.packed_end = torch.zeros(1, device=device, dtype=torch.int32)

    def publish(self) -> None:
        """Write the size of the packed part to the GPU, where a captured graph reads it."""
        layer = next(iter(self.quant_layers.values()))
        self.packed_blocks.fill_(layer.n_blocks)
        self.packed_end.fill_(layer.sealed_end)

    # -- the interface of PrefixSession ----------------------------------------------------------
    @property
    def slack(self) -> Optional[int]:
        """Tokens that can be cut off the end: all without rings, else those that a ring keeps beside its window."""
        return self.ring_cap - self.sliding_window if self.ring_cap else None

    def rows_bytes(self, n: int) -> int:
        rows = sum(2 * t[:, :, : min(n, size)].nbytes for t, size in zip(self.k, self.cache_len) if t is not None)
        return rows + sum(layer.bytes_allocated for layer in self.quant_layers.values()) * n // self.max_seq_len

    def copy_rows(self, n: int) -> Dict[str, object]:
        return self.snapshot_cpu()

    def load_rows(self, rows: Dict[str, object], n: int) -> None:
        self.restore_cpu(rows)

    def cut(self, n: int, state=None) -> int:
        return self.truncate_prefix(n)

    def reset(self) -> None:
        self.seq_len = 0
        for ql in self.quant_layers.values():
            ql.reset()

    def truncate_prefix(self, target_len: int) -> int:
        """Rollback cache to a valid prefix <= target_len across both BF16 and packed QuantFullLayers."""
        if target_len <= 0:
            self.reset()
            return 0
        eff = int(target_len)
        if self.has_quantized_full:
            for ql in self.quant_layers.values():
                eff = min(eff, ql.truncate(eff))
        self.seq_len = eff
        return eff

    def memory_bytes(self) -> Tuple[int, int]:
        """Return (total bytes, packed-quantization bytes)."""
        bf16 = 0
        for t in self.k + self.v:
            if t is not None:
                bf16 += t.numel() * t.element_size()
        quant = sum(ql.bytes_allocated for ql in self.quant_layers.values())
        return bf16 + quant, quant

    def decode_full_layer(self, layer_idx: int, pos0: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode one quantized full layer on demand so only 1 layer of BF16 KV is live at a time."""
        ql = self.quant_layers[layer_idx]
        n_sink = min(pos0, SINK)
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        if n_sink > 0:
            ks.append(ql.sink_k[:, :, :n_sink, :])
            vs.append(ql.sink_v[:, :, :n_sink, :])
        if pos0 > SINK:
            if ql.n_blocks > 0:
                ks.append(fused_decode_side(
                    ql.packed_k, ql.alpha_k, ql.m_k, ql.u_k, ql.n_blocks, ql.H, ql.rate_k
                ))
                vs.append(fused_decode_side(
                    ql.packed_v, ql.alpha_v, ql.m_v, ql.u_v, ql.n_blocks, ql.H, ql.rate_v
                ))
            if pos0 > ql.sealed_end:
                positions = torch.arange(ql.sealed_end, pos0, device=ql.device, dtype=torch.long)
                slots = positions % RING_CAP
                ks.append(ql.window_k.index_select(2, slots))
                vs.append(ql.window_v.index_select(2, slots))
        if len(ks) == 1:
            return ks[0], vs[0]
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def predecode_full_layers(self, pos0: int) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """The first `pos0` rows of every packed layer, decoded once for all requests that share them."""
        return {i: self.decode_full_layer(i, pos0) for i in sorted(self.quant_layers)} if pos0 > 0 else {}

    def _commit_pending_tokens(self, selected: List[int], pos0: int) -> None:
        if not self.has_quantized_full or not selected:
            return
        m = len(selected)
        staged = []
        for i in sorted(self.quant_layers):
            ql = self.quant_layers[i]
            if ql.pending_k is None or ql.pending_v is None:
                continue
            if selected == list(range(m)):
                k = ql.pending_k[:, :, :m, :]
                v = ql.pending_v[:, :, :m, :]
            else:
                idx = torch.tensor(selected, device=ql.device, dtype=torch.long)
                k = ql.pending_k.index_select(2, idx)
                v = ql.pending_v.index_select(2, idx)
            ql.pending_k = None
            ql.pending_v = None
            bk, bv, nblk, _ = ql.stage_append(k, v, pos0, m)
            staged.append((i, ql, bk, bv, nblk))
        for side, attr in (("k", "rate_k"), ("v", "rate_v")):
            groups: Dict[int, List[tuple]] = {}
            for entry in staged:
                i, ql, bk, bv, nblk = entry
                blocks = bk if side == "k" else bv
                if nblk <= 0 or blocks is None:
                    continue
                groups.setdefault(int(getattr(ql, attr)), []).append((i, blocks, nblk))
            for rate, items in groups.items():
                encs = encode_kv_blocks_multi([x[1] for x in items], rate)
                for (i, _blocks, _nblk), enc in zip(items, encs):
                    ql = self.quant_layers[i]
                    ql.store_side(side, enc, ql.n_rows, ql.n_blocks)
        for _i, ql, _bk, _bv, nblk in staged:
            if nblk <= 0:
                continue
            ql.n_blocks += nblk
            ql.n_rows += nblk * ql.H * BLOCK_B
            ql.sealed_end += nblk * BLOCK_B
            assert ql.n_blocks <= ql.max_blocks

    def compact_accepted(self, pos0: int, accepted_nodes: List[int]) -> None:
        """Keep these tokens of the block written at `pos0`, moved together."""
        m = len(accepted_nodes)
        if self.has_quantized_full:
            self._commit_pending_tokens(list(accepted_nodes), pos0)
        if accepted_nodes != list(range(m)):
            for i in range(len(self.k)):
                if self.is_quant[i] or self.k[i] is None or self.v[i] is None:
                    continue
                if self.is_ring[i]:
                    cap = self.cache_len[i]
                    dev = self.k[i].device
                    src = torch.tensor([(pos0 + idx) % cap for idx in accepted_nodes], device=dev, dtype=torch.long)
                    dst = torch.arange(pos0, pos0 + m, device=dev, dtype=torch.long) % cap
                    gk = self.k[i].index_select(2, src)
                    gv = self.v[i].index_select(2, src)
                    self.k[i].index_copy_(2, dst, gk)
                    self.v[i].index_copy_(2, dst, gv)
                else:
                    dev = self.k[i].device
                    src = torch.tensor([pos0 + idx for idx in accepted_nodes], device=dev, dtype=torch.long)
                    self.k[i][:, :, pos0 : pos0 + m, :] = self.k[i].index_select(2, src)
                    self.v[i][:, :, pos0 : pos0 + m, :] = self.v[i].index_select(2, src)
        self.seq_len = pos0 + m

    def snapshot_cpu(self) -> Dict[str, object]:
        """Snapshot occupied GPU KV slices to CPU RAM (zero extra VRAM)."""
        seq = int(self.seq_len)
        k_snaps: List[Optional[torch.Tensor]] = []
        v_snaps: List[Optional[torch.Tensor]] = []
        for i in range(len(self.k)):
            if self.k[i] is None:
                k_snaps.append(None)
                v_snaps.append(None)
            else:
                n = min(seq, self.cache_len[i])
                k_snaps.append(self.k[i][:, :, :n, :].to("cpu"))
                v_snaps.append(self.v[i][:, :, :n, :].to("cpu"))
        q_snaps = {li: ql.snapshot_cpu() for li, ql in self.quant_layers.items()}
        torch.cuda.synchronize(self.device)
        return {"seq_len": seq, "k": k_snaps, "v": v_snaps, "quant": q_snaps}

    def restore_cpu(self, snap: Dict[str, object]) -> None:
        """Restore CPU KV snapshot in-place into GPU buffers (preserves CUDA Graph pointers)."""
        for i, (ks, vs) in enumerate(zip(snap["k"], snap["v"])):
            if ks is not None and self.k[i] is not None:
                n = ks.shape[2]
                if n > 0:
                    self.k[i][:, :, :n, :].copy_(ks, non_blocking=True)
                    self.v[i][:, :, :n, :].copy_(vs, non_blocking=True)
        for li, qsnap in snap["quant"].items():
            self.quant_layers[li].restore_cpu(qsnap)
        self.seq_len = int(snap["seq_len"])
        torch.cuda.synchronize(self.device)


SLOT_RING_EXTRA = max(RING_EXTRA, int(os.environ.get("WATER_SLOT_RING_EXTRA", RING_EXTRA)))


class SlotKVCache:
    """Lightweight per-request KV slot for concurrent multi-agent batching (B >= 2).

    - Sliding-window layers keep a ring buffer of `min(max_seq_len, sliding_window + SLOT_RING_EXTRA)`. The
      extra must cover one prefill chunk, or the chunk overwrites keys its first queries still need.
    - Full-attention layers reference a read-only shared prefix in `StaticKVCache` (0 extra VRAM)
      and store only the request's private suffix in dynamically growing BF16 buffers.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        is_ring: List[bool],
        sliding_window: int = 0,
        init_priv_cap: int = 512,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.is_ring = list(is_ring)
        self.sliding_window = int(sliding_window or 0)
        self.sw_cap = (
            min(max_seq_len, self.sliding_window + SLOT_RING_EXTRA)
            if self.sliding_window > 0
            else max_seq_len
        )
        self.shared_static: Optional[StaticKVCache] = None
        self.shared_len: int = 0
        self.seq_len: int = 0

        self.sw_k: List[Optional[torch.Tensor]] = []
        self.sw_v: List[Optional[torch.Tensor]] = []
        self.priv_k: List[Optional[torch.Tensor]] = []
        self.priv_v: List[Optional[torch.Tensor]] = []
        self._priv_cap = max(256, int(init_priv_cap))

        for i in range(num_layers):
            if self.is_ring[i]:
                self.sw_k.append(torch.empty((1, num_kv_heads, self.sw_cap, head_dim), device=device, dtype=dtype))
                self.sw_v.append(torch.empty((1, num_kv_heads, self.sw_cap, head_dim), device=device, dtype=dtype))
                self.priv_k.append(None)
                self.priv_v.append(None)
            else:
                self.sw_k.append(None)
                self.sw_v.append(None)
                self.priv_k.append(torch.empty((1, num_kv_heads, self._priv_cap, head_dim), device=device, dtype=dtype))
                self.priv_v.append(torch.empty((1, num_kv_heads, self._priv_cap, head_dim), device=device, dtype=dtype))

    @classmethod
    def fork_from_static(
        cls,
        static_kv: StaticKVCache,
        shared_len: int,
        init_priv_cap: int = 512,
    ) -> "SlotKVCache":
        """Fork a lightweight slot sharing `[0, shared_len)` full-layer KV with `static_kv`."""
        num_layers = len(static_kv.is_ring)
        slot = cls(
            num_layers=num_layers,
            num_kv_heads=static_kv.num_kv_heads,
            head_dim=static_kv.head_dim,
            max_seq_len=static_kv.max_seq_len,
            device=static_kv.device,
            dtype=static_kv.dtype,
            is_ring=static_kv.is_ring,
            sliding_window=static_kv.sliding_window,
            init_priv_cap=init_priv_cap,
        )
        shared_len = max(0, min(int(shared_len), int(static_kv.seq_len)))
        slot.shared_static = static_kv if shared_len > 0 else None
        slot.shared_len = shared_len
        slot.seq_len = shared_len

        if shared_len > 0:
            sw_win = slot.sliding_window if slot.sliding_window > 0 else shared_len
            start = max(0, shared_len - sw_win)
            n_copy = shared_len - start
            dev = static_kv.device
            pos = torch.arange(start, shared_len, device=dev, dtype=torch.long)
            dst_slots = pos % slot.sw_cap
            for i in range(num_layers):
                if slot.is_ring[i] and static_kv.k[i] is not None:
                    src_cap = static_kv.cache_len[i]
                    src_slots = pos % src_cap
                    slot.sw_k[i].index_copy_(2, dst_slots, static_kv.k[i].index_select(2, src_slots))
                    slot.sw_v[i].index_copy_(2, dst_slots, static_kv.v[i].index_select(2, src_slots))
        return slot

    def _capacity_for(self, need: int) -> int:
        if need > self.max_seq_len:
            raise ValueError(f"{need} tokens exceed the {self.max_seq_len}-token KV capacity")
        capacity = self._priv_cap
        while capacity < need:
            capacity = min(self.max_seq_len, capacity * 2)
        return capacity

    def _ensure_priv_cap(self, need: int) -> None:
        if need <= self._priv_cap:
            return
        new_cap = self._capacity_for(need)
        cur_priv = max(0, self.seq_len - self.shared_len)
        for i in range(self.num_layers):
            if not self.is_ring[i] and self.priv_k[i] is not None:
                nk = torch.empty((1, self.num_kv_heads, new_cap, self.head_dim), device=self.device, dtype=self.dtype)
                nv = torch.empty((1, self.num_kv_heads, new_cap, self.head_dim), device=self.device, dtype=self.dtype)
                if cur_priv > 0:
                    nk[:, :, :cur_priv, :].copy_(self.priv_k[i][:, :, :cur_priv, :])
                    nv[:, :, :cur_priv, :].copy_(self.priv_v[i][:, :, :cur_priv, :])
                self.priv_k[i] = nk
                self.priv_v[i] = nv
        self._priv_cap = new_cap

    def rows(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The whole buffers of a layer. A ring holds position `p` in row `p % sw_cap`; without a shared prefix the others in row `p`."""
        if self.is_ring[layer_idx]:
            return self.sw_k[layer_idx], self.sw_v[layer_idx]
        return self.priv_k[layer_idx], self.priv_v[layer_idx]

    def make_room(self, tokens: int) -> int:
        """Grow the buffers for `tokens` more tokens where needed. Returns their capacity, which changes when they move."""
        self._ensure_priv_cap(self.seq_len + tokens - self.shared_len)
        return self._priv_cap

    def own_prefix_bytes(self) -> int:
        """Memory that `own_prefix` allocates."""
        layers = sum(not ring for ring in self.is_ring)
        return 0 if self.shared_len <= 0 else 4 * layers * self.num_kv_heads * self.head_dim * self._capacity_for(self.seq_len + 1)

    def own_prefix(self, shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None) -> None:
        """Copy the shared prefix into the slot's own buffers, so that a captured graph can read all rows in one place."""
        if self.shared_len <= 0:
            return
        capacity = self._capacity_for(self.seq_len + 1)
        for i in range(self.num_layers):
            if self.is_ring[i]:
                continue
            own = []
            for rows in self.read_full_kv(i, self.seq_len, shared_prefix_cache):
                buffer = torch.empty((1, self.num_kv_heads, capacity, self.head_dim), device=self.device, dtype=self.dtype)
                buffer[:, :, : self.seq_len].copy_(rows)
                own.append(buffer)
            self.priv_k[i], self.priv_v[i] = own
        self._priv_cap, self.shared_len, self.shared_static = capacity, 0, None

    def write_layer(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, pos0: int) -> None:
        """Write `k_new, v_new` of shape `(1, H_kv, L, D)` starting at absolute position `pos0`."""
        L = k_new.shape[2]
        if self.is_ring[layer_idx]:
            cap = self.sw_cap
            s = pos0 % cap
            if s + L <= cap:
                self.sw_k[layer_idx][:, :, s : s + L, :].copy_(k_new)
                self.sw_v[layer_idx][:, :, s : s + L, :].copy_(v_new)
            else:
                first = cap - s
                self.sw_k[layer_idx][:, :, s:, :].copy_(k_new[:, :, :first, :])
                self.sw_v[layer_idx][:, :, s:, :].copy_(v_new[:, :, :first, :])
                self.sw_k[layer_idx][:, :, : L - first, :].copy_(k_new[:, :, first:, :])
                self.sw_v[layer_idx][:, :, : L - first, :].copy_(v_new[:, :, first:, :])
        else:
            p0 = pos0 - self.shared_len
            if p0 < 0:
                raise RuntimeError(f"SlotKVCache write at pos0={pos0} before shared_len={self.shared_len}")
            self._ensure_priv_cap(p0 + L)
            self.priv_k[layer_idx][:, :, p0 : p0 + L, :].copy_(k_new)
            self.priv_v[layer_idx][:, :, p0 : p0 + L, :].copy_(v_new)

    def read_sliding_kv(
        self, layer_idx: int, pos1: int, pos0: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return contiguous `(k, v)` up to `pos1`, from the first key the query at `pos0` attends to.

        `pos0` defaults to `pos1 - 1` (a single decode query).
        """
        first_q = pos1 - 1 if pos0 is None else pos0
        start = max(0, first_q + 1 - self.sliding_window) if self.sliding_window > 0 else 0
        cap = self.sw_cap
        s = start % cap
        e = pos1 % cap
        n = pos1 - start
        if n == 0:
            return self.sw_k[layer_idx][:, :, :0, :], self.sw_v[layer_idx][:, :, :0, :]
        if s + n <= cap:
            return self.sw_k[layer_idx][:, :, s : s + n, :], self.sw_v[layer_idx][:, :, s : s + n, :]
        k_out = torch.cat([self.sw_k[layer_idx][:, :, s:, :], self.sw_k[layer_idx][:, :, :e, :]], dim=2)
        v_out = torch.cat([self.sw_v[layer_idx][:, :, s:, :], self.sw_v[layer_idx][:, :, :e, :]], dim=2)
        return k_out, v_out

    def read_full_kv(
        self,
        layer_idx: int,
        pos1: int,
        shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(k, v)` covering `[0, pos1)` for a full-attention layer."""
        priv_len = max(0, pos1 - self.shared_len)
        pk = self.priv_k[layer_idx][:, :, :priv_len, :]
        pv = self.priv_v[layer_idx][:, :, :priv_len, :]
        if self.shared_len <= 0 or self.shared_static is None:
            return pk, pv
        if shared_prefix_cache is not None and layer_idx in shared_prefix_cache:
            sk, sv = shared_prefix_cache[layer_idx]
        elif self.shared_static.is_quant[layer_idx]:
            sk, sv = self.shared_static.decode_full_layer(layer_idx, self.shared_len)
        else:
            sk = self.shared_static.k[layer_idx][:, :, : self.shared_len, :]
            sv = self.shared_static.v[layer_idx][:, :, : self.shared_len, :]
        if priv_len == 0:
            return sk, sv
        return torch.cat([sk, pk], dim=2), torch.cat([sv, pv], dim=2)

    def release(self) -> None:
        self.sw_k.clear()
        self.sw_v.clear()
        self.priv_k.clear()
        self.priv_v.clear()
        self.shared_static = None

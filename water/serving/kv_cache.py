"""Preallocated static KV caches: BF16 rings for sliding layers, packed Water bit-plane blocks for full layers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from water.kv_math import BLOCK_B, RING_CAP, SINK
from water.serving.kv_fused import fused_decode_side
from water.serving.quant_kv import QuantFullLayer, encode_kv_blocks_multi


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
        self.device = device
        self.dtype = dtype
        self.sliding_window = int(sliding_window or 0)
        self.is_ring: List[bool] = []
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

    def reset(self) -> None:
        self.seq_len = 0
        for ql in self.quant_layers.values():
            ql.reset()

    def get_seq_length(self) -> int:
        return self.seq_len

    def crop(self, delta: int) -> None:
        if delta < 0:
            self.seq_len = max(0, self.seq_len + delta)
        else:
            self.seq_len = min(self.seq_len, delta)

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

    def prefill_full_layer(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, L: int) -> None:
        self.quant_layers[layer_idx].prefill_store(k, v, L)

    def prefill_append_full_layer(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, pos0: int) -> None:
        self.quant_layers[layer_idx].prefill_append(k, v, pos0)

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

    def materialize_full_layer(self, layer_idx: int, pos0: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.quant_layers[layer_idx].materialize(pos0)

    def predecode_full_layers(self, pos0: int) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """Batch-decode sealed KV for all quantized full layers for one forward step."""
        if not self.has_quantized_full or pos0 <= 0:
            return {}
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        n_sink = min(pos0, SINK)
        for i in sorted(self.quant_layers):
            ql = self.quant_layers[i]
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
                out[i] = (ks[0], vs[0])
            else:
                out[i] = (torch.cat(ks, dim=2), torch.cat(vs, dim=2))
        return out

    def set_pending_full_layer(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        ql = self.quant_layers[layer_idx]
        ql.pending_k = k
        ql.pending_v = v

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

    def commit_pending(self, accepted: int) -> None:
        """Commit the first `accepted` pending tokens of the latest verify step."""
        if not self.has_quantized_full or accepted <= 0:
            return
        self._commit_pending_tokens(list(range(accepted)), self.seq_len - accepted)

    def compact_accepted(self, pos0: int, accepted_nodes: List[int]) -> None:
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

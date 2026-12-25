"""Packed Water bit-plane KV cache for full-attention layers.

Frame: 128-token BF16 sink, 256-token BF16 recent window, and B=16 sealed blocks.
Sealed blocks use RHT-128, INT4 block-mean subtraction (SealKV Eq. 10), and the
packed bit-plane trellis codec in ``water.kv.bitplane``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from water.kv.bitplane import (
    decode_stage_codes,
    encode_packed_bitplane,
    stage_plan_for_rate,
)
from water.planning.kv_math import BLOCK_B, RING_CAP, SINK, WINDOW
from water.codecs.rht import get_rht_signs, rht_fwd, rht_inv

SEED_RHT = 424242


_MAT_CACHE: Dict[object, torch.Tensor] = {}


def _rht_matrix(b: int, device: torch.device, seed_offset: int, inverse: bool) -> torch.Tensor:
    key = (b, str(device), int(seed_offset), bool(inverse))
    m = _MAT_CACHE.get(key)
    if m is not None:
        return m
    idx = torch.arange(b, dtype=torch.int64)
    v = idx[:, None] & idx[None, :]
    par = torch.zeros_like(v)
    for bit in range(8):
        par ^= (v >> bit) & 1
    h = (1.0 - 2.0 * par.float()) / (b ** 0.5)
    s1, s2 = get_rht_signs(b, torch.device("cpu"), int(seed_offset))
    s1 = s1.float()
    s2 = s2.float()
    if inverse:
        m = ((h * s2[None, :]) @ h) * s1[None, :]
    else:
        m = (((h * s1[:, None]) * s2[None, :]) @ h)
    m = m.to(device).contiguous()
    _MAT_CACHE[key] = m
    return m


def _fast_rht_fwd(x: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    mat = _rht_matrix(b, x.device, seed_offset, False)
    return (x.reshape(-1, b).float() @ mat).reshape_as(x)


def _fast_rht_inv(y: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    mat = _rht_matrix(b, y.device, seed_offset, True)
    return (y.reshape(-1, b).float() @ mat).reshape_as(y)


_DEC_MAT_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def decode_matrix(rate_bits: int, device: torch.device, D: int) -> torch.Tensor:
    key = (int(rate_bits), str(device))
    m = _DEC_MAT_CACHE.get(key)
    if m is not None:
        return m
    plan = stage_plan_for_rate(rate_bits)
    m_bms = _rht_matrix(D, device, SEED_RHT, True)
    parts = []
    for j in range(len(plan)):
        mj = _rht_matrix(D, device, 100003 * (j + 1), True)
        parts.append(mj @ m_bms)
    parts.append(m_bms)
    m = torch.cat(parts, dim=0).contiguous()
    _DEC_MAT_CACHE[key] = m
    return m


ALT_ROW_SIGN = False


def _pack_u4(u: torch.Tensor) -> torch.Tensor:
    """Pack (n, H, D) uint8 values 0..15 into (n, H, D/2) bytes, low nibble first."""
    return (u[..., 0::2] | (u[..., 1::2] << 4)).to(torch.uint8)


def _unpack_u4(packed: torch.Tensor, D: int) -> torch.Tensor:
    """Inverse of _pack_u4: (n, H, D/2) bytes -> (n, H, D) uint8."""
    out = torch.empty((*packed.shape[:-1], D), dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = (packed >> 4) & 0x0F
    return out


@torch.no_grad()
def encode_kv_blocks_multi(kv_list: List[torch.Tensor], rate_bits: int) -> List[Dict[str, object]]:
    """Compress a list of (1, H, nblk*B, D) BF16 KV tensors in one batched codec call."""
    if not kv_list:
        return []
    L = len(kv_list)
    stacked = torch.stack([kv[0] for kv in kv_list], dim=0)  # (L, H, T, D)
    _, H, T, D = stacked.shape
    assert T % BLOCK_B == 0 and D == 128
    nblk = T // BLOCK_B
    x = stacked.reshape(L, H, nblk, BLOCK_B, D).permute(0, 2, 1, 3, 4).contiguous()
    rows = x.reshape(L * nblk * H * BLOCK_B, D).float()
    rot = _fast_rht_fwd(rows, D, SEED_RHT)
    xb = rot.reshape(L, nblk, H, BLOCK_B, D)
    mu = xb.mean(dim=3)
    m = (mu.abs().amax(dim=-1) / 7.0).to(torch.bfloat16)
    mf = m.float().unsqueeze(-1)
    u = torch.where(
        mf > 0,
        torch.clamp(torch.round(mu / mf.clamp_min(1e-30) + 8.0), 0.0, 15.0),
        torch.full_like(mu, 8.0),
    ).to(torch.uint8)
    mu_hat = mf * (u.float() - 8.0)
    e = rot - mu_hat.unsqueeze(3).expand(L, nblk, H, BLOCK_B, D).reshape(rows.shape[0], D)
    packed_all, alphas_all = encode_packed_bitplane(
        e, rate_bits, b_rht=128, D_c=128, balanced=True, alt_row_sign=ALT_ROW_SIGN,
        rht_fwd_fn=_fast_rht_fwd, rht_inv_fn=_fast_rht_inv,
    )
    u_packed = _pack_u4(u)
    rows_per_layer = nblk * H * BLOCK_B
    out: List[Dict[str, object]] = []
    for li in range(L):
        off = li * rows_per_layer
        end = off + rows_per_layer
        out.append({
            "packed": [p[off:end] for p in packed_all],
            "alphas": [a[off:end] for a in alphas_all],
            "m": m[li],
            "u": u_packed[li],
            "nblk": nblk,
            "rows": rows_per_layer,
        })
    return out


@torch.no_grad()
def encode_kv_blocks(kv: torch.Tensor, rate_bits: int) -> Dict[str, object]:
    return encode_kv_blocks_multi([kv], rate_bits)[0]


@torch.no_grad()
def decode_kv_blocks(
    packed_list: List[torch.Tensor],
    alphas: List[torch.Tensor],
    m_buf: torch.Tensor,
    u_buf: torch.Tensor,
    nblk: int,
    H: int,
    D: int,
    rate_bits: int,
    bf16: bool = True,
) -> torch.Tensor:
    """Reconstruct (1, H, nblk*B, D) from packed blocks using dense combined linear transforms."""
    if nblk <= 0:
        return torch.empty((1, H, 0, D), dtype=torch.bfloat16 if bf16 else torch.float32, device=m_buf.device)
    n_rows = nblk * H * BLOCK_B
    plan = stage_plan_for_rate(rate_bits)
    feats: List[torch.Tensor] = []
    for j, bits in enumerate(plan):
        uj = decode_stage_codes(packed_list[j][:n_rows], bits, D)
        uj.mul_(alphas[j][:n_rows].float().unsqueeze(1))
        feats.append(uj)
    u_vals = _unpack_u4(u_buf[:nblk], D).float()
    m = m_buf[:nblk].float().unsqueeze(-1)
    mu_hat = m * (u_vals - 8.0)
    mu_rows = mu_hat.unsqueeze(2).expand(nblk, H, BLOCK_B, D).reshape(n_rows, D)
    feats.append(mu_rows)
    feat = torch.cat(feats, dim=1)
    mat = decode_matrix(rate_bits, m_buf.device, D)
    rec = feat @ mat
    rec = rec.reshape(nblk, H, BLOCK_B, D).permute(1, 0, 2, 3).reshape(1, H, nblk * BLOCK_B, D)
    return rec.to(torch.bfloat16 if bf16 else torch.float32)


@torch.no_grad()
def decode_kv_blocks_multi(
    layer_specs: List[Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor]],
    nblk: int,
    H: int,
    D: int,
    rate_bits: int,
    bf16: bool = True,
) -> List[torch.Tensor]:
    """Decode the same block range for many layers in one batched codec pass."""
    L = len(layer_specs)
    if L == 0:
        return []
    dev = layer_specs[0][2].device
    if nblk <= 0:
        return [torch.empty((1, H, 0, D), dtype=torch.bfloat16 if bf16 else torch.float32, device=dev) for _ in range(L)]
    rows_per = nblk * H * BLOCK_B
    n_rows = L * rows_per
    plan = stage_plan_for_rate(rate_bits)
    feats: List[torch.Tensor] = []
    for j, bits in enumerate(plan):
        packed_cat = torch.cat([spec[0][j][:rows_per] for spec in layer_specs], dim=0)
        alpha_cat = torch.cat([spec[1][j][:rows_per] for spec in layer_specs], dim=0)
        uj = decode_stage_codes(packed_cat, bits, D)
        uj.mul_(alpha_cat.float().unsqueeze(1))
        feats.append(uj)
    m_cat = torch.cat([spec[2][:nblk] for spec in layer_specs], dim=0)  # (L*nblk, H)
    u_cat = torch.cat([spec[3][:nblk] for spec in layer_specs], dim=0)
    u_vals = _unpack_u4(u_cat, D).float()
    m_f = m_cat.float().unsqueeze(-1)
    mu_hat = m_f * (u_vals - 8.0)  # (L*nblk, H, D)
    mu_rows = mu_hat.unsqueeze(2).expand(L * nblk, H, BLOCK_B, D).reshape(n_rows, D)
    feats.append(mu_rows)
    feat = torch.cat(feats, dim=1)
    mat = decode_matrix(rate_bits, dev, D)
    rec = feat @ mat
    rec = rec.reshape(L, nblk, H, BLOCK_B, D)
    out: List[torch.Tensor] = []
    dt = torch.bfloat16 if bf16 else torch.float32
    for li in range(L):
        out.append(rec[li].permute(1, 0, 2, 3).reshape(1, H, nblk * BLOCK_B, D).to(dt))
    return out


class QuantFullLayer:
    """Packed KV storage for one full-attention layer."""

    def __init__(
        self,
        H: int,
        D: int,
        max_seq_len: int,
        rate_k: int,
        rate_v: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        assert D == 128, "Water KV bit-plane codec requires head_dim=128"
        self.H = int(H)
        self.D = int(D)
        self.device = device
        self.dtype = dtype
        self.rate_k = int(rate_k)
        self.rate_v = int(rate_v)
        self.max_blocks = max(0, (max_seq_len - SINK) // BLOCK_B)
        self.max_rows = self.max_blocks * self.H * BLOCK_B
        self.sink_k = torch.zeros((1, self.H, SINK, self.D), device=device, dtype=dtype)
        self.sink_v = torch.zeros((1, self.H, SINK, self.D), device=device, dtype=dtype)
        self.window_k = torch.zeros((1, self.H, RING_CAP, self.D), device=device, dtype=dtype)
        self.window_v = torch.zeros((1, self.H, RING_CAP, self.D), device=device, dtype=dtype)
        self.packed_k: List[torch.Tensor] = []
        self.alpha_k: List[torch.Tensor] = []
        self.m_k = torch.empty((self.max_blocks, self.H), device=device, dtype=torch.bfloat16)
        self.u_k = torch.empty((self.max_blocks, self.H, self.D // 2), device=device, dtype=torch.uint8)
        self.packed_v: List[torch.Tensor] = []
        self.alpha_v: List[torch.Tensor] = []
        self.m_v = torch.empty((self.max_blocks, self.H), device=device, dtype=torch.bfloat16)
        self.u_v = torch.empty((self.max_blocks, self.H, self.D // 2), device=device, dtype=torch.uint8)
        self._alloc_codec(self.rate_k, self.packed_k, self.alpha_k)
        self._alloc_codec(self.rate_v, self.packed_v, self.alpha_v)
        self.n_blocks = 0
        self.n_rows = 0
        self.sealed_end = SINK
        self.pending_k: Optional[torch.Tensor] = None
        self.pending_v: Optional[torch.Tensor] = None
        self.bytes_allocated = self._byte_count()

    def _alloc_codec(self, rate_bits: int, packed: List[torch.Tensor], alpha: List[torch.Tensor]) -> None:
        for bits in stage_plan_for_rate(rate_bits):
            row_bytes = self.D * bits // 8
            packed.append(torch.empty((self.max_rows, row_bytes), device=self.device, dtype=torch.uint8))
            alpha.append(torch.empty((self.max_rows,), device=self.device, dtype=torch.float16))

    def _byte_count(self) -> int:
        total = 0
        for t in [self.sink_k, self.sink_v, self.window_k, self.window_v, self.m_k, self.u_k, self.m_v, self.u_v]:
            total += t.numel() * t.element_size()
        for t in self.packed_k + self.alpha_k + self.packed_v + self.alpha_v:
            total += t.numel() * t.element_size()
        return total

    def reset(self) -> None:
        self.n_blocks = 0
        self.n_rows = 0
        self.sealed_end = SINK
        self.pending_k = None
        self.pending_v = None

    def truncate(self, target_len: int) -> int:
        """O(1) rollback to <= target_len on an exact sealed-block boundary. Returns new valid length."""
        self.pending_k = None
        self.pending_v = None
        if target_len <= 0:
            self.reset()
            return 0
        if target_len <= SINK:
            self.n_blocks = 0
            self.n_rows = 0
            self.sealed_end = SINK
            return target_len
        if target_len <= self.sealed_end:
            nblk = (target_len - SINK) // BLOCK_B
            self.n_blocks = nblk
            self.n_rows = nblk * self.H * BLOCK_B
            self.sealed_end = SINK + nblk * BLOCK_B
            return self.sealed_end
        # target_len is inside the unsealed BF16 recent window; all window slots [sealed_end, target_len) remain valid
        return target_len

    def _store_encoded(self, side: str, enc: Dict[str, object], row_off: int, blk_off: int) -> None:
        nblk = int(enc["nblk"])
        if nblk <= 0:
            return
        nnew = int(enc["rows"])
        packed_dst = self.packed_k if side == "k" else self.packed_v
        alpha_dst = self.alpha_k if side == "k" else self.alpha_v
        m_dst = self.m_k if side == "k" else self.m_v
        u_dst = self.u_k if side == "k" else self.u_v
        for dst, src in zip(packed_dst, enc["packed"]):
            dst[row_off : row_off + nnew].copy_(src)
        for dst, src in zip(alpha_dst, enc["alphas"]):
            dst[row_off : row_off + nnew].copy_(src)
        m_dst[blk_off : blk_off + nblk].copy_(enc["m"])
        u_dst[blk_off : blk_off + nblk].copy_(enc["u"])

    def store_side(self, side: str, enc: Dict[str, object], roff: int, boff: int) -> None:
        self._store_encoded(side, enc, roff, boff)

    def stage_append(
        self, k: torch.Tensor, v: torch.Tensor, pos0: int, n_new: int
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
        """Write new tokens to sink/window and return raw blocks ready for batched encoding."""
        if n_new <= 0:
            return None, None, 0, self.sealed_end
        end_pos = pos0 + n_new
        for p in range(pos0, end_pos):
            if p < SINK:
                self.sink_k[:, :, p, :].copy_(k[:, :, p - pos0, :])
                self.sink_v[:, :, p, :].copy_(v[:, :, p - pos0, :])
            else:
                slot = p % RING_CAP
                self.window_k[:, :, slot, :].copy_(k[:, :, p - pos0, :])
                self.window_v[:, :, slot, :].copy_(v[:, :, p - pos0, :])
        avail = end_pos - WINDOW - self.sealed_end
        nblk = max(0, avail // BLOCK_B)
        if nblk <= 0:
            return None, None, 0, self.sealed_end
        pos = torch.arange(self.sealed_end, self.sealed_end + nblk * BLOCK_B, device=self.device, dtype=torch.long)
        slots = pos % RING_CAP
        return self.window_k.index_select(2, slots), self.window_v.index_select(2, slots), nblk, self.sealed_end

    def commit_encoded(self, k_enc: Dict[str, object], v_enc: Dict[str, object], nblk: int) -> None:
        if nblk <= 0:
            return
        roff, boff = self.n_rows, self.n_blocks
        self._store_encoded("k", k_enc, roff, boff)
        self._store_encoded("v", v_enc, roff, boff)
        self.n_blocks += nblk
        self.n_rows += nblk * self.H * BLOCK_B
        self.sealed_end += nblk * BLOCK_B
        assert self.n_blocks <= self.max_blocks

    def _encode_and_commit_range(self, k_seg: torch.Tensor, v_seg: torch.Tensor, max_blocks_per_batch: int = 128) -> None:
        """Encode and commit (1, H, nblk*BLOCK_B, D) segments in bounded sub-batches to cap scratch VRAM."""
        total_toks = int(k_seg.shape[2])
        total_blks = total_toks // BLOCK_B
        if total_blks <= 0:
            return
        step_toks = max_blocks_per_batch * BLOCK_B
        for off in range(0, total_blks * BLOCK_B, step_toks):
            end = min(total_blks * BLOCK_B, off + step_toks)
            nb = (end - off) // BLOCK_B
            ks = k_seg[:, :, off:end, :]
            vs = v_seg[:, :, off:end, :]
            if self.rate_k == self.rate_v:
                ek, ev = encode_kv_blocks_multi([ks, vs], self.rate_k)
                self.commit_encoded(ek, ev, nb)
            else:
                enc_k = encode_kv_blocks(ks, self.rate_k)
                enc_v = encode_kv_blocks(vs, self.rate_v)
                self.commit_encoded(enc_k, enc_v, nb)

    @torch.no_grad()
    def prefill_store(self, k: torch.Tensor, v: torch.Tensor, L: int) -> None:
        """Store KV for positions 0..L-1: sink BF16, sealed blocks packed, recent window BF16."""
        self.reset()
        self.prefill_append(k[:, :, :L, :], v[:, :, :L, :], 0)

    @torch.no_grad()
    def prefill_append(self, k: torch.Tensor, v: torch.Tensor, pos0: int) -> None:
        """Append an arbitrary-length prefill chunk at absolute positions pos0..pos0+L-1."""
        L = int(k.shape[2])
        if L <= 0:
            return
        end_pos = pos0 + L
        # 1. Copy any tokens belonging to the BF16 sink [0, SINK)
        if pos0 < SINK:
            sink_end = min(end_pos, SINK)
            n_s = sink_end - pos0
            self.sink_k[:, :, pos0:sink_end, :].copy_(k[:, :, :n_s, :])
            self.sink_v[:, :, pos0:sink_end, :].copy_(v[:, :, :n_s, :])
        if end_pos <= SINK:
            return

        # 2. Gather existing unsealed window tokens [sealed_end, max(pos0, SINK)) + new post-sink tokens
        post_start = max(pos0, SINK)
        new_k = k[:, :, post_start - pos0 :, :]
        new_v = v[:, :, post_start - pos0 :, :]
        if post_start > self.sealed_end:
            old_pos = torch.arange(self.sealed_end, post_start, device=self.device, dtype=torch.long)
            old_slots = old_pos % RING_CAP
            comb_k = torch.cat([self.window_k.index_select(2, old_slots), new_k], dim=2)
            comb_v = torch.cat([self.window_v.index_select(2, old_slots), new_v], dim=2)
        else:
            comb_k = new_k
            comb_v = new_v

        # 3. Seal complete 16-token blocks older than recent WINDOW
        nblk = max(0, (end_pos - WINDOW - self.sealed_end) // BLOCK_B)
        if nblk > 0:
            seal_toks = nblk * BLOCK_B
            self._encode_and_commit_range(comb_k[:, :, :seal_toks, :], comb_v[:, :, :seal_toks, :])
            tail_k = comb_k[:, :, seal_toks:, :]
            tail_v = comb_v[:, :, seal_toks:, :]
        else:
            tail_k = comb_k
            tail_v = comb_v

        # 4. Write remaining recent window tokens [sealed_end, end_pos) into ring
        if end_pos > self.sealed_end:
            positions = torch.arange(self.sealed_end, end_pos, device=self.device, dtype=torch.long)
            slots = positions % RING_CAP
            self.window_k.index_copy_(2, slots, tail_k)
            self.window_v.index_copy_(2, slots, tail_v)

    @torch.no_grad()
    def append_tokens(self, k: torch.Tensor, v: torch.Tensor, pos0: int, n_new: int) -> None:
        """Commit accepted new tokens at absolute positions pos0..pos0+n_new-1."""
        if n_new <= 0:
            return
        end_pos = pos0 + n_new
        # Write full new tokens into the BF16 sink/window area first.
        for p in range(pos0, end_pos):
            if p < SINK:
                self.sink_k[:, :, p, :].copy_(k[:, :, p - pos0, :])
                self.sink_v[:, :, p, :].copy_(v[:, :, p - pos0, :])
            else:
                slot = p % RING_CAP
                self.window_k[:, :, slot, :].copy_(k[:, :, p - pos0, :])
                self.window_v[:, :, slot, :].copy_(v[:, :, p - pos0, :])
        # Seal every full 16-token block that has aged past the recent window.
        bk, bv, nblk, _ = self.stage_append(k, v, pos0, n_new)
        if nblk > 0:
            enc_k = encode_kv_blocks(bk, self.rate_k)
            enc_v = encode_kv_blocks(bv, self.rate_v)
            self.commit_encoded(enc_k, enc_v, nblk)
        self.seq_end = end_pos

    def _decode_side(self, side: str) -> torch.Tensor:
        if side == "k":
            packed, alpha, m_buf, u_buf, rate = self.packed_k, self.alpha_k, self.m_k, self.u_k, self.rate_k
        else:
            packed, alpha, m_buf, u_buf, rate = self.packed_v, self.alpha_v, self.m_v, self.u_v, self.rate_v
        if self.device.type == "cuda":
            from water.kv.kv_fused import fused_decode_side
            return fused_decode_side(packed, alpha, m_buf, u_buf, self.n_blocks, self.H, rate)
        return decode_kv_blocks(
            packed, alpha, m_buf, u_buf, self.n_blocks, self.H, self.D, rate, bf16=True
        )

    @torch.no_grad()
    def materialize(self, pos0: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Materialize BF16 K/V for committed positions 0..pos0-1."""
        if pos0 <= 0:
            empty = torch.empty((1, self.H, 0, self.D), device=self.device, dtype=self.dtype)
            return empty, empty
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        n_sink = min(pos0, SINK)
        if n_sink > 0:
            ks.append(self.sink_k[:, :, :n_sink, :])
            vs.append(self.sink_v[:, :, :n_sink, :])
        if pos0 > SINK:
            if self.n_blocks > 0:
                ks.append(self._decode_side("k"))
                vs.append(self._decode_side("v"))
            if pos0 > self.sealed_end:
                positions = torch.arange(self.sealed_end, pos0, device=self.device, dtype=torch.long)
                slots = positions % RING_CAP
                ks.append(self.window_k.index_select(2, slots))
                vs.append(self.window_v.index_select(2, slots))
        if len(ks) == 1:
            return ks[0], vs[0]
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    def snapshot_cpu(self) -> Dict[str, object]:
        """Copy only occupied K4V2 slices to CPU RAM (zero extra VRAM)."""
        nb = self.n_blocks
        nr = self.n_rows
        return {
            "n_blocks": nb,
            "n_rows": nr,
            "sealed_end": self.sealed_end,
            "sink_k": self.sink_k.to("cpu"),
            "sink_v": self.sink_v.to("cpu"),
            "window_k": self.window_k.to("cpu"),
            "window_v": self.window_v.to("cpu"),
            "m_k": self.m_k[:nb].to("cpu"),
            "u_k": self.u_k[:nb].to("cpu"),
            "m_v": self.m_v[:nb].to("cpu"),
            "u_v": self.u_v[:nb].to("cpu"),
            "packed_k": [p[:nr].to("cpu") for p in self.packed_k],
            "alpha_k": [a[:nr].to("cpu") for a in self.alpha_k],
            "packed_v": [p[:nr].to("cpu") for p in self.packed_v],
            "alpha_v": [a[:nr].to("cpu") for a in self.alpha_v],
        }

    def restore_cpu(self, snap: Dict[str, object]) -> None:
        """Restore occupied K4V2 slices in-place into GPU buffers (CUDA-Graph pointer safe)."""
        nb = int(snap["n_blocks"])
        nr = int(snap["n_rows"])
        self.sink_k.copy_(snap["sink_k"], non_blocking=True)
        self.sink_v.copy_(snap["sink_v"], non_blocking=True)
        self.window_k.copy_(snap["window_k"], non_blocking=True)
        self.window_v.copy_(snap["window_v"], non_blocking=True)
        if nb > 0:
            self.m_k[:nb].copy_(snap["m_k"], non_blocking=True)
            self.u_k[:nb].copy_(snap["u_k"], non_blocking=True)
            self.m_v[:nb].copy_(snap["m_v"], non_blocking=True)
            self.u_v[:nb].copy_(snap["u_v"], non_blocking=True)
        if nr > 0:
            for dst, src in zip(self.packed_k, snap["packed_k"]):
                dst[:nr].copy_(src, non_blocking=True)
            for dst, src in zip(self.alpha_k, snap["alpha_k"]):
                dst[:nr].copy_(src, non_blocking=True)
            for dst, src in zip(self.packed_v, snap["packed_v"]):
                dst[:nr].copy_(src, non_blocking=True)
            for dst, src in zip(self.alpha_v, snap["alpha_v"]):
                dst[:nr].copy_(src, non_blocking=True)
        self.n_blocks = nb
        self.n_rows = nr
        self.sealed_end = int(snap["sealed_end"])
        self.pending_k = None
        self.pending_v = None

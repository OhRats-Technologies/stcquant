"""Lossless load-time transcode of Gibbs-rANS weights to fixed-width codes, and GEMV/GEMM on them.

A rANS block decodes to u = 0.5 * scale * v (rotated domain) with v an odd integer. Two layouts:

- ``total_bits=4``: sign bit plus a 3-bit magnitude index for |v| in {1,3,...,15}; rarer
  values are clamped in the codes and the remainder is kept in an exact escape list.
- ``total_bits=2``: sign bit plus a 1-bit magnitude index for |v| in {1,3}, for the low-rate
  expert codes where |v| > 3 occurs about 1 percent of the time. Escapes are stored as
  int16 row, int16 column and int8 delta/2 (delta is even), valid for shapes within int16
  range and |delta| <= 254; anything else must use the 4-bit layout.

Products follow STCQuant.PackedExecution.packed_gemv: with z = T x per input block,
y_i = sum_b 0.5 * scale_ib * <v_ib, z_b>. The model computed is bit-identical in its codes
to the rANS file.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .conformal import apply_inverse_transform, apply_transform

D = 256


class FixedCodes:
    """Packed codes, per-block fp16 scales, exact escapes. ``nbytes`` counts every resident byte."""

    def __init__(self, codes, scale, esc_row, esc_col, esc_delta, shape, signs, total_bits=4):
        self.codes, self.scale = codes, scale
        self.esc_row, self.esc_col, self.esc_delta = esc_row, esc_col, esc_delta
        self.shape, self.signs = shape, signs
        self.total_bits = total_bits
        self.esc_ptr = None
        self.esc_ptr_cpu = None
        if total_bits == 4 and esc_row.numel():
            m, n = shape
            self.esc_coef = 0.5 * scale.float()[esc_row.long(), esc_col.long() // D] * esc_delta.float()
        else:
            self.esc_coef = None

    @property
    def nbytes(self):
        total = (self.codes.numel() + self.scale.numel() * 2
                 + self.esc_row.numel() * self.esc_row.element_size()
                 + self.esc_col.numel() * self.esc_col.element_size()
                 + self.esc_delta.numel() * self.esc_delta.element_size())
        if self.esc_coef is not None:
            total += self.esc_coef.numel() * 4
        if self.esc_ptr is not None:
            total += self.esc_ptr.numel() * 4
        return total

    @classmethod
    @torch.no_grad()
    def from_rans(cls, codec, slots, scale, shape, signs, chunk_blocks: int = 1 << 16, total_bits: int = 4):
        if total_bits not in (2, 4):
            raise ValueError("total_bits must be 2 or 4")
        mag_bits = total_bits - 1
        max_mag = (1 << mag_bits) * 2 - 1
        epb = 8 // total_bits
        m, n = shape
        if n % epb or n % D:
            raise ValueError(f"shape {shape} not divisible by {epb} and {D}")
        if total_bits == 2 and (m > 32767 or n > 32767):
            raise ValueError("2-bit layout requires shape within int16 range; use total_bits=4")
        dev = slots.device
        N = slots.shape[0]
        bpr = n // D
        ones = torch.ones((min(chunk_blocks, N),), dtype=torch.int8, device=dev)
        scf = scale.float()
        code_chunks, esc_row_l, esc_col_l, esc_delta_l = [], [], [], []
        for st in range(0, N, chunk_blocks):
            en = min(st + chunk_blocks, N)
            u = codec.decode_reconstruct_gpu(slots[st:en], ones[: en - st], scf[st:en])
            v = torch.round(u / (0.5 * scf[st:en, None])).to(torch.int16)
            del u
            vc = torch.clamp(v, -max_mag, max_mag)
            big = v.abs() > max_mag
            if bool(big.any()):
                loc = big.nonzero()
                blk = loc[:, 0] + st
                delta = (v[big] - vc[big]).to(torch.int32)
                if total_bits == 4:
                    if int(delta.abs().max()) > 127:
                        raise ValueError("escape delta exceeds int8 range; 4-bit layout not applicable")
                    esc_delta_l.append(delta.to(torch.int8))
                else:
                    if bool((delta % 2).any()):
                        raise ValueError("escape delta is not even; 2-bit layout not applicable")
                    half = delta // 2
                    if int(half.abs().max()) > 127:
                        raise ValueError("escape delta exceeds int8 range; use total_bits=4")
                    esc_delta_l.append(half.to(torch.int8))
                esc_row_l.append((blk // bpr).to(torch.int32))
                esc_col_l.append(((blk % bpr) * D + loc[:, 1]).to(torch.int32))
            idx = ((vc.abs() - 1) >> 1).to(torch.uint8)
            code_val = idx | ((vc < 0).to(torch.uint8) << mag_bits)
            del v, vc, idx
            cv = code_val.reshape(en - st, D // epb, epb)
            packed = torch.zeros((en - st, D // epb), dtype=torch.uint8, device=dev)
            for e in range(epb):
                packed |= cv[:, :, e] << (e * total_bits)
            del code_val, cv
            code_chunks.append(packed)
        codes = torch.cat(code_chunks, 0).view(m, n // epb).contiguous()
        del code_chunks
        if esc_row_l:
            esc_row = torch.cat(esc_row_l).contiguous()
            esc_col = torch.cat(esc_col_l).contiguous()
            esc_delta = torch.cat(esc_delta_l).contiguous()
        else:
            esc_row = torch.empty((0,), dtype=torch.int32, device=dev)
            esc_col = torch.empty((0,), dtype=torch.int32, device=dev)
            esc_delta = torch.empty((0,), dtype=torch.int8, device=dev)
        if total_bits == 2:
            esc_row = esc_row.to(torch.int16)
            esc_col = esc_col.to(torch.int16)
        return cls(codes, scale.to(torch.float16).view(m, n // D).contiguous(),
                   esc_row, esc_col, esc_delta, shape, signs, total_bits=total_bits)

    def rotate_input(self, x2):
        """z = T x per D-block of the input dimension; x2 has shape (T, n)."""
        t, n = x2.shape
        return apply_transform(x2.float().reshape(t, n // D, D), self.signs).reshape(t, n)

    def _escape(self, z, y):
        if self.esc_row.numel() == 0:
            return y
        rows = self.esc_row.long()
        cols = self.esc_col.long()
        if self.total_bits == 4:
            y.index_add_(1, rows, z[:, cols] * self.esc_coef)
        else:
            coef = 0.5 * self.scale.float()[rows, cols // D] * (self.esc_delta.float() * 2.0)
            y.index_add_(1, rows, z[:, cols] * coef)
        return y

    @torch.no_grad()
    def decode_rows(self, ids):
        """Original-domain weight rows for token ids, as BF16. 4-bit layout only (embedding use)."""
        if self.total_bits != 4:
            raise ValueError("decode_rows supports the 4-bit layout only")
        m, n = self.shape
        ids = ids.reshape(-1).long()
        c = self.codes[ids]
        lo, hi = c & 15, c >> 4
        idx = torch.stack([lo & 7, hi & 7], dim=-1).reshape(-1, n)
        sgn = torch.stack([lo >> 3, hi >> 3], dim=-1).reshape(-1, n)
        v = ((idx.float() * 2.0 + 1.0) * (1.0 - 2.0 * sgn.float()))
        rot = v * (0.5 * self.scale.float()[ids].repeat_interleave(D, dim=1))
        if self.esc_row.numel():
            if self.esc_ptr is None:
                counts = torch.bincount(self.esc_row.long(), minlength=m)
                ptr = torch.zeros(m + 1, dtype=torch.int64, device=rot.device)
                torch.cumsum(counts, 0, out=ptr[1:])
                self.esc_ptr = ptr.to(torch.int32)
                self.esc_ptr_cpu = ptr.tolist()
            for t, row in enumerate(ids.tolist()):
                s, e = self.esc_ptr_cpu[row], self.esc_ptr_cpu[row + 1]
                if e > s:
                    rot[t].index_add_(0, self.esc_col[s:e].long(), self.esc_coef[s:e])
        rot = rot.reshape(-1, n // D, D)
        return apply_inverse_transform(rot, self.signs).reshape(-1, n).to(torch.bfloat16)

    @torch.no_grad()
    def matmul(self, x):
        """y = x W^T for x of shape (..., n); returns float32 (..., m)."""
        m, n = self.shape
        lead = x.shape[:-1]
        x2 = x.reshape(-1, n)
        z = self.rotate_input(x2)
        if x2.shape[0] <= 4:
            fn = gemv4 if self.total_bits == 4 else gemv2
            y = torch.stack([fn(self.codes, self.scale, z[i], m, n) for i in range(x2.shape[0])])
        else:
            fn = gemm4 if self.total_bits == 4 else gemm2
            y = fn(self.codes, self.scale, z.contiguous(), m, n)
        return self._escape(z, y).reshape(*lead, m)

    @torch.no_grad()
    def unpack_bf16(self):
        """Rotated-domain weights 0.5 * scale * v (clamped codes) as BF16, for batched products."""
        m, n = self.shape
        out = torch.empty((m, n), dtype=torch.bfloat16, device=self.codes.device)
        BM = 16
        if self.total_bits == 4:
            _unpack4_kernel[(triton.cdiv(m, BM), n // D)](self.codes, self.scale, out, m, n,
                                                          NB=n // D, BM=BM, BK=D, num_warps=4)
        else:
            _unpack2_kernel[(triton.cdiv(m, BM), n // D)](self.codes, self.scale, out, m, n,
                                                          NB=n // D, BM=BM, BK=D, num_warps=4)
        return out


@triton.jit
def _gemv4_kernel(C_ptr, S_ptr, Z_ptr, Y_ptr, M, N, NB, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    j = tl.arange(0, BK // 2)
    acc = tl.zeros([BM], dtype=tl.float32)
    for b in range(0, NB):
        c = tl.load(C_ptr + rows[:, None] * (N // 2) + b * (BK // 2) + j[None, :], mask=rmask[:, None], other=0)
        c = c.to(tl.int32)
        lo = c & 15
        hi = c >> 4
        vlo = ((lo & 7) * 2 + 1) * (1 - 2 * (lo >> 3))
        vhi = ((hi & 7) * 2 + 1) * (1 - 2 * (hi >> 3))
        ze = tl.load(Z_ptr + b * BK + 2 * j)
        zo = tl.load(Z_ptr + b * BK + 2 * j + 1)
        part = tl.sum(vlo.to(tl.float32) * ze[None, :] + vhi.to(tl.float32) * zo[None, :], axis=1)
        sc = tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
        acc += sc * part
    tl.store(Y_ptr + rows, 0.5 * acc, mask=rmask)


def gemv4(codes, scale, z, m, n, BM: int = 16):
    y = torch.empty((m,), dtype=torch.float32, device=codes.device)
    _gemv4_kernel[(triton.cdiv(m, BM),)](codes, scale, z.contiguous(), y, m, n, n // D,
                                         BM=BM, BK=D, num_warps=4)
    return y


@triton.jit
def _gemv2_kernel(C_ptr, S_ptr, Z_ptr, Y_ptr, M, N, NB, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    j = tl.arange(0, BK // 4)
    acc = tl.zeros([BM], dtype=tl.float32)
    for b in range(0, NB):
        c = tl.load(C_ptr + rows[:, None] * (N // 4) + b * (BK // 4) + j[None, :], mask=rmask[:, None], other=0)
        c = c.to(tl.int32)
        c0 = c & 3
        c1 = (c >> 2) & 3
        c2 = (c >> 4) & 3
        c3 = c >> 6
        v0 = ((c0 & 1) * 2 + 1) * (1 - 2 * (c0 >> 1))
        v1 = ((c1 & 1) * 2 + 1) * (1 - 2 * (c1 >> 1))
        v2 = ((c2 & 1) * 2 + 1) * (1 - 2 * (c2 >> 1))
        v3 = ((c3 & 1) * 2 + 1) * (1 - 2 * (c3 >> 1))
        z0 = tl.load(Z_ptr + b * BK + 4 * j)
        z1 = tl.load(Z_ptr + b * BK + 4 * j + 1)
        z2 = tl.load(Z_ptr + b * BK + 4 * j + 2)
        z3 = tl.load(Z_ptr + b * BK + 4 * j + 3)
        part = tl.sum(v0.to(tl.float32) * z0[None, :] + v1.to(tl.float32) * z1[None, :]
                      + v2.to(tl.float32) * z2[None, :] + v3.to(tl.float32) * z3[None, :], axis=1)
        sc = tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
        acc += sc * part
    tl.store(Y_ptr + rows, 0.5 * acc, mask=rmask)


def gemv2(codes, scale, z, m, n, BM: int = 16):
    y = torch.empty((m,), dtype=torch.float32, device=codes.device)
    _gemv2_kernel[(triton.cdiv(m, BM),)](codes, scale, z.contiguous(), y, m, n, n // D,
                                         BM=BM, BK=D, num_warps=4)
    return y


@triton.jit
def _gemm4_kernel(C_ptr, S_ptr, Z_ptr, Y_ptr, M, N, T, NB,
                  BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rmask = rows < M
    ts = pid_t * BT + tl.arange(0, BT)
    tmask = ts < T
    j = tl.arange(0, BK // 2)
    acc = tl.zeros([BM, BT], dtype=tl.float32)
    for b in range(0, NB):
        c = tl.load(C_ptr + rows[:, None] * (N // 2) + b * (BK // 2) + j[None, :], mask=rmask[:, None], other=0)
        c = c.to(tl.int32)
        lo = c & 15
        hi = c >> 4
        vlo = (((lo & 7) * 2 + 1) * (1 - 2 * (lo >> 3))).to(tl.float32)
        vhi = (((hi & 7) * 2 + 1) * (1 - 2 * (hi >> 3))).to(tl.float32)
        ze = tl.load(Z_ptr + ts[:, None] * N + b * BK + 2 * j[None, :], mask=tmask[:, None], other=0.0)
        zo = tl.load(Z_ptr + ts[:, None] * N + b * BK + 2 * j[None, :] + 1, mask=tmask[:, None], other=0.0)
        sc = tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
        acc += sc[:, None] * (tl.dot(vlo, tl.trans(ze), input_precision="ieee")
                              + tl.dot(vhi, tl.trans(zo), input_precision="ieee"))
    tl.store(Y_ptr + ts[:, None] * M + rows[None, :], tl.trans(acc) * 0.5,
             mask=tmask[:, None] & rmask[None, :])


def gemm4(codes, scale, z, m, n, BM: int = 16, BT: int = 32):
    t = z.shape[0]
    y = torch.empty((t, m), dtype=torch.float32, device=codes.device)
    _gemm4_kernel[(triton.cdiv(m, BM), triton.cdiv(t, BT))](codes, scale, z, y, m, n, t, n // D,
                                                            BM=BM, BT=BT, BK=D, num_warps=4, num_stages=1)
    return y


@triton.jit
def _gemm2_kernel(C_ptr, S_ptr, Z_ptr, Y_ptr, M, N, T, NB,
                  BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rmask = rows < M
    ts = pid_t * BT + tl.arange(0, BT)
    tmask = ts < T
    j = tl.arange(0, BK // 4)
    acc = tl.zeros([BM, BT], dtype=tl.float32)
    for b in range(0, NB):
        c = tl.load(C_ptr + rows[:, None] * (N // 4) + b * (BK // 4) + j[None, :], mask=rmask[:, None], other=0)
        c = c.to(tl.int32)
        c0 = c & 3
        c1 = (c >> 2) & 3
        c2 = (c >> 4) & 3
        c3 = c >> 6
        v0 = (((c0 & 1) * 2 + 1) * (1 - 2 * (c0 >> 1))).to(tl.float32)
        v1 = (((c1 & 1) * 2 + 1) * (1 - 2 * (c1 >> 1))).to(tl.float32)
        v2 = (((c2 & 1) * 2 + 1) * (1 - 2 * (c2 >> 1))).to(tl.float32)
        v3 = (((c3 & 1) * 2 + 1) * (1 - 2 * (c3 >> 1))).to(tl.float32)
        z0 = tl.load(Z_ptr + ts[:, None] * N + b * BK + 4 * j[None, :], mask=tmask[:, None], other=0.0)
        z1 = tl.load(Z_ptr + ts[:, None] * N + b * BK + 4 * j[None, :] + 1, mask=tmask[:, None], other=0.0)
        z2 = tl.load(Z_ptr + ts[:, None] * N + b * BK + 4 * j[None, :] + 2, mask=tmask[:, None], other=0.0)
        z3 = tl.load(Z_ptr + ts[:, None] * N + b * BK + 4 * j[None, :] + 3, mask=tmask[:, None], other=0.0)
        sc = tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
        acc += sc[:, None] * (tl.dot(v0, tl.trans(z0), input_precision="ieee")
                              + tl.dot(v1, tl.trans(z1), input_precision="ieee")
                              + tl.dot(v2, tl.trans(z2), input_precision="ieee")
                              + tl.dot(v3, tl.trans(z3), input_precision="ieee"))
    tl.store(Y_ptr + ts[:, None] * M + rows[None, :], tl.trans(acc) * 0.5,
             mask=tmask[:, None] & rmask[None, :])


def gemm2(codes, scale, z, m, n, BM: int = 16, BT: int = 32):
    t = z.shape[0]
    y = torch.empty((t, m), dtype=torch.float32, device=codes.device)
    _gemm2_kernel[(triton.cdiv(m, BM), triton.cdiv(t, BT))](codes, scale, z, y, m, n, t, n // D,
                                                            BM=BM, BT=BT, BK=D, num_warps=4, num_stages=1)
    return y


@triton.jit
def _unpack4_kernel(C_ptr, S_ptr, O_ptr, M, N, NB: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    j = tl.arange(0, BK // 2)
    c = tl.load(C_ptr + rows[:, None] * (N // 2) + b * (BK // 2) + j[None, :], mask=rmask[:, None], other=0).to(tl.int32)
    lo = c & 15
    hi = c >> 4
    sc = 0.5 * tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
    vlo = (((lo & 7) * 2 + 1) * (1 - 2 * (lo >> 3))).to(tl.float32) * sc[:, None]
    vhi = (((hi & 7) * 2 + 1) * (1 - 2 * (hi >> 3))).to(tl.float32) * sc[:, None]
    base = O_ptr + rows[:, None] * N + b * BK + 2 * j[None, :]
    tl.store(base, vlo.to(tl.bfloat16), mask=rmask[:, None])
    tl.store(base + 1, vhi.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _unpack2_kernel(C_ptr, S_ptr, O_ptr, M, N, NB: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    j = tl.arange(0, BK // 4)
    c = tl.load(C_ptr + rows[:, None] * (N // 4) + b * (BK // 4) + j[None, :], mask=rmask[:, None], other=0).to(tl.int32)
    sc = 0.5 * tl.load(S_ptr + rows * NB + b, mask=rmask, other=0.0).to(tl.float32)
    base = O_ptr + rows[:, None] * N + b * BK + 4 * j[None, :]
    for e in tl.static_range(4):
        ce = (c >> (e * 2)) & 3
        ve = (((ce & 1) * 2 + 1) * (1 - 2 * (ce >> 1))).to(tl.float32) * sc[:, None]
        tl.store(base + e, ve.to(tl.bfloat16), mask=rmask[:, None])

"""Matrix-vector products directly on Gibbs-rANS packed weights (no dequantization).

Contract (STCQuant/PackedExecution.lean, `packed_gemv`): a packed matrix of shape (m, n)
stores N = m * n / D blocks; block j covers row j // nb, input block j % nb (nb = n / D),
and decodes as w = T^-1 (0.5 * scale * v) with v an odd-integer code vector. Since T is
orthonormal, <w, x_b> = 0.5 * scale * <v, T x_b>. The kernel computes z = T x once per
input block, then streams each block's code and accumulates v_t * z_t. No weight block
is written to memory.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .conformal import apply_transform


@triton.jit
def _rans_packed_dot_kernel(
    SLOT_ptr, SCALE_ptr, Z_ptr, OUT_ptr, START_ptr,
    F_ptr, C_ptr, LUT_ptr, NEXT_S_ptr, NEXT_C_ptr, INV_ROW_ptr,
    N, NB, D,
    NU: tl.constexpr, SLOT_STRIDE: tl.constexpr, HDR_BYTES: tl.constexpr,
    Q_BITS: tl.constexpr, L_VAL: tl.constexpr, BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,  # 0: two passes, 1: write start states only, 2: one pass from stored starts
):
    pid = tl.program_id(0)
    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = row < N
    Q_MASK: tl.constexpr = (1 << Q_BITS) - 1
    base = row * SLOT_STRIDE
    zb = (row % NB) * D

    x0 = tl.load(SLOT_ptr + base + 0, mask=mask, other=0).to(tl.uint32)
    x1 = tl.load(SLOT_ptr + base + 1, mask=mask, other=0).to(tl.uint32)
    x2 = tl.load(SLOT_ptr + base + 2, mask=mask, other=0).to(tl.uint32)
    x3 = tl.load(SLOT_ptr + base + 3, mask=mask, other=0).to(tl.uint32)
    x_init = x0 | (x1 << 8) | (x2 << 16) | (x3 << 24)
    n_bytes = tl.load(SLOT_ptr + base + 4, mask=mask, other=0).to(tl.int32)
    if HDR_BYTES == 6:
        n_bytes = n_bytes | (tl.load(SLOT_ptr + base + 5, mask=mask, other=0).to(tl.int32) << 8)

    if MODE == 2:
        s = tl.load(START_ptr + row, mask=mask, other=0).to(tl.int32)
    else:
        s = _start_state(SLOT_ptr, base, x_init, n_bytes, mask, F_ptr, C_ptr, LUT_ptr, NEXT_S_ptr,
                         INV_ROW_ptr, D, NU, HDR_BYTES, Q_BITS, L_VAL, BLOCK_N)
    if MODE == 1:
        tl.store(START_ptr + row, s.to(tl.uint8), mask=mask)
        return
    # Pass 2: signed codes, accumulated against the shared vector z.
    x = x_init
    ptr = n_bytes
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for t in range(0, D):
        slot = (x & Q_MASK).to(tl.int32)
        sym = tl.load(LUT_ptr + slot, mask=mask, other=0).to(tl.int32)
        f = tl.load(F_ptr + sym, mask=mask, other=1).to(tl.uint32)
        c = tl.load(C_ptr + sym, mask=mask, other=0).to(tl.uint32)
        x = f * (x >> Q_BITS) + (slot.to(tl.uint32) - c)
        for _ in tl.static_range(2):
            need = x < L_VAL
            ptr = tl.where(need, ptr - 1, ptr)
            b8 = tl.load(SLOT_ptr + base + HDR_BYTES + tl.maximum(ptr, 0), mask=mask & need, other=0).to(tl.uint32)
            x = tl.where(need, (x << 8) | b8, x)
        v_abs = 2 * sym + 1
        r8 = v_abs & 7
        tau = tl.where((r8 == 3) | (r8 == 5), 1, 0)
        b = (s & 1) ^ tau
        idx = s * 2 + b
        coset = tl.load(NEXT_C_ptr + idx, mask=mask, other=0)
        s = tl.load(NEXT_S_ptr + idx, mask=mask, other=0)
        tmod = 2 * coset + 1
        v = tl.where(r8 == tmod, v_abs, -v_abs).to(tl.float32)
        z = tl.load(Z_ptr + zb + t, mask=mask, other=0.0)
        acc += v * z

    sc = tl.load(SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + row, 0.5 * sc * acc, mask=mask)


@triton.jit
def _start_state(SLOT_ptr, base, x_init, n_bytes, mask, F_ptr, C_ptr, LUT_ptr, NEXT_S_ptr,
                 INV_ROW_ptr, D, NU: tl.constexpr, HDR_BYTES: tl.constexpr,
                 Q_BITS: tl.constexpr, L_VAL: tl.constexpr, BLOCK_N: tl.constexpr):
    Q_MASK: tl.constexpr = (1 << Q_BITS) - 1
    x = x_init
    ptr = n_bytes
    s_z = tl.zeros([BLOCK_N], dtype=tl.int32)
    for t in range(0, D):
        slot = (x & Q_MASK).to(tl.int32)
        sym = tl.load(LUT_ptr + slot, mask=mask, other=0).to(tl.int32)
        f = tl.load(F_ptr + sym, mask=mask, other=1).to(tl.uint32)
        c = tl.load(C_ptr + sym, mask=mask, other=0).to(tl.uint32)
        x = f * (x >> Q_BITS) + (slot.to(tl.uint32) - c)
        for _ in tl.static_range(2):
            need = x < L_VAL
            ptr = tl.where(need, ptr - 1, ptr)
            b8 = tl.load(SLOT_ptr + base + HDR_BYTES + tl.maximum(ptr, 0), mask=mask & need, other=0).to(tl.uint32)
            x = tl.where(need, (x << 8) | b8, x)
        v_abs = 2 * sym + 1
        r8 = v_abs & 7
        tau = tl.where((r8 == 3) | (r8 == 5), 1, 0)
        b = (s_z & 1) ^ tau
        s_z = tl.load(NEXT_S_ptr + s_z * 2 + b, mask=mask, other=0)

    s = tl.zeros([BLOCK_N], dtype=tl.int32)
    for j in range(0, NU):
        rmask = tl.load(INV_ROW_ptr + j)
        prod = s_z & rmask
        p = prod ^ (prod >> 4)
        p = p ^ (p >> 2)
        p = (p ^ (p >> 1)) & 1
        s = s | (p << j)
    return s


def start_states(codec, slots: torch.Tensor, block_n: int = 128) -> torch.Tensor:
    """Tail-biting start state per block (one byte), computed once at load."""
    N = slots.shape[0]
    st = torch.empty(N, dtype=torch.uint8, device=slots.device)
    _launch(codec, slots, slots.new_zeros(N, dtype=torch.float16), slots.new_zeros(1, dtype=torch.float32),
            torch.empty(1, device=slots.device), st, 1, 1, block_n)
    return st


def _launch(codec, slots, scale, z, out, start, nb, mode, block_n):
    N = slots.shape[0]
    _rans_packed_dot_kernel[(triton.cdiv(N, block_n),)](
        slots, scale, z, out, start,
        codec.f_t, codec.C_t, codec.lut_t, codec.next_s_t, codec.next_c_t, codec.inv_rows_t,
        N, nb, codec.D,
        NU=codec.nu, SLOT_STRIDE=codec.slot_bytes, HDR_BYTES=codec.hdr_bytes,
        Q_BITS=codec.q_bits, L_VAL=codec.L, BLOCK_N=block_n, MODE=mode, num_warps=4,
    )


def packed_gemv(codec, slots: torch.Tensor, scale: torch.Tensor, signs, x: torch.Tensor,
                shape: tuple[int, int], start: torch.Tensor | None = None,
                block_n: int = 128) -> torch.Tensor:
    """y = W x for one input vector x (length n), W packed as (slots, scale)."""
    m, n = shape
    D = codec.D
    nb = n // D
    z = apply_transform(x.float().reshape(nb, D), signs).contiguous()
    N = slots.shape[0]
    out = torch.empty(N, dtype=torch.float32, device=x.device)
    mode = 0 if start is None else 2
    _launch(codec, slots, scale, z, out, start if start is not None else out, nb, mode, block_n)
    return out.view(m, nb).sum(1)


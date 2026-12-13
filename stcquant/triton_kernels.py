"""
Fused Triton GPU Kernels for Spherical Tail-Biting Trellis Quantization
=======================================================================
Isolated GPU kernels backing the formally verified morphisms in OPQ:
  1. Fused Butterfly Orthonormal Transforms (`OPQ/FastMorphisms.lean`):
     - Single-kernel register/SRAM FWHT and 2-stage RHT for D = 2^k (D <= 512)
     - Fused Kronecker reflector H_3 (x) FWHT_B for D = 3 * 2^k (e.g. D = 1536)
  2. Dimension-Generic Dual-Split Tail-Biting Viterbi (S = 16, 64) (`OPQ/TailBiting.lean`):
     - `tb_split_s{S}_kernel`, `tb_cost_s{S}_kernel`, `tb_trace_s{S}_kernel`
  3. Fused O(D) Tail-Biting Trellis Reconstruction & 32-Bit Fixed-Slot Gibbs-rANS
     (`OPQ/FastMorphisms.lean`):
     - `tb_reconstruct_kernel`: O(D) forward Phi_T^TB(m) without Viterbi
     - `gibbs_rans_byte_enc_kernel`: 32-bit fixed-slot byte-renormalized Gibbs-rANS
     - `gibbs_rans_byte_dec_reconstruct_kernel`: single-kernel 32-bit rANS decode
       fused directly into O(D) tail-biting trellis reconstruction (zero scratch DRAM)
"""
from __future__ import annotations

import importlib.util
import math
import tempfile
from pathlib import Path

import torch

from .trellis import build_trellis_tables

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_KERNEL_CACHE: dict[int, tuple[object, object, object]] = {}


# ==============================================================================
# 1. Fused Butterfly Orthonormal Transform Kernels (FWHT, 2-RHT, H_3 x FWHT)
# ==============================================================================

if HAS_TRITON:
    @triton.jit
    def _fwht_2rht_kernel(
        X_ptr, OUT_ptr, S1_ptr, S2_ptr,
        N,
        D: tl.constexpr,
        LOG2_D: tl.constexpr,
        HAS_S1: tl.constexpr,
        HAS_S2: tl.constexpr,
        IS_INV: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, D)
        mask = rows[:, None] < N
        offs = rows[:, None] * D + cols[None, :]
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        inv_sqrt_d = 1.0 / tl.sqrt(float(D))

        if HAS_S1 and not IS_INV:
            s1 = tl.load(S1_ptr + cols).to(tl.float32)
            x = x * s1[None, :]

        for _ in tl.static_range(LOG2_D):
            x2 = tl.reshape(x, (BLOCK_M, 2, D // 2))
            x2_t = tl.trans(x2, (0, 2, 1))
            a, b = tl.split(x2_t)
            x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, D))
        x = x * inv_sqrt_d

        if HAS_S2:
            s2 = tl.load(S2_ptr + cols).to(tl.float32)
            x = x * s2[None, :]
            for _ in tl.static_range(LOG2_D):
                x2 = tl.reshape(x, (BLOCK_M, 2, D // 2))
                x2_t = tl.trans(x2, (0, 2, 1))
                a, b = tl.split(x2_t)
                x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, D))
            x = x * inv_sqrt_d

        if HAS_S1 and IS_INV:
            s1 = tl.load(S1_ptr + cols).to(tl.float32)
            x = x * s1[None, :]

        tl.store(OUT_ptr + offs, x, mask=mask)

    @triton.jit
    def _h3_fwht_stage_kernel(
        X_ptr, OUT_ptr, S_ptr,
        N,
        B: tl.constexpr,
        LOG2_B: tl.constexpr,
        PRE_SIGN: tl.constexpr,
        POST_SIGN: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, B)
        mask = rows[:, None] < N
        D = 3 * B
        off0 = rows[:, None] * D + cols[None, :]
        off1 = off0 + B
        off2 = off0 + 2 * B
        x0 = tl.load(X_ptr + off0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(X_ptr + off1, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(X_ptr + off2, mask=mask, other=0.0).to(tl.float32)

        if PRE_SIGN:
            x0 = x0 * tl.load(S_ptr + cols).to(tl.float32)[None, :]
            x1 = x1 * tl.load(S_ptr + B + cols).to(tl.float32)[None, :]
            x2 = x2 * tl.load(S_ptr + 2 * B + cols).to(tl.float32)[None, :]

        s3 = (x0 + x1 + x2) * (2.0 / 3.0)
        x0 = x0 - s3
        x1 = x1 - s3
        x2 = x2 - s3

        inv_sqrt_b = 1.0 / tl.sqrt(float(B))
        for _ in tl.static_range(LOG2_B):
            t0 = tl.trans(tl.reshape(x0, (BLOCK_M, 2, B // 2)), (0, 2, 1))
            a0, b0 = tl.split(t0)
            x0 = tl.reshape(tl.join(a0 + b0, a0 - b0), (BLOCK_M, B))
            t1 = tl.trans(tl.reshape(x1, (BLOCK_M, 2, B // 2)), (0, 2, 1))
            a1, b1 = tl.split(t1)
            x1 = tl.reshape(tl.join(a1 + b1, a1 - b1), (BLOCK_M, B))
            t2 = tl.trans(tl.reshape(x2, (BLOCK_M, 2, B // 2)), (0, 2, 1))
            a2, b2 = tl.split(t2)
            x2 = tl.reshape(tl.join(a2 + b2, a2 - b2), (BLOCK_M, B))

        x0 = x0 * inv_sqrt_b
        x1 = x1 * inv_sqrt_b
        x2 = x2 * inv_sqrt_b

        if POST_SIGN:
            x0 = x0 * tl.load(S_ptr + cols).to(tl.float32)[None, :]
            x1 = x1 * tl.load(S_ptr + B + cols).to(tl.float32)[None, :]
            x2 = x2 * tl.load(S_ptr + 2 * B + cols).to(tl.float32)[None, :]

        tl.store(OUT_ptr + off0, x0, mask=mask)
        tl.store(OUT_ptr + off1, x1, mask=mask)
        tl.store(OUT_ptr + off2, x2, mask=mask)

    @triton.jit
    def tb_reconstruct_kernel(
        M_ptr, SIGN_ptr, SCALE_ptr, U_ptr,
        NEXT_S_ptr, NEXT_C_ptr, INV_ROW_ptr,
        N, D, NU: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Fused O(D) forward tail-biting trellis map u = scale * sign * Phi_T^TB(m)."""
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N

        s_z = tl.zeros([BLOCK_N], dtype=tl.int32)
        for t in range(0, D):
            m_t = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            v_abs = 2 * m_t + 1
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

        sgn = tl.load(SIGN_ptr + row, mask=mask, other=1.0).to(tl.float32)
        sc = tl.load(SCALE_ptr + row, mask=mask, other=1.0).to(tl.float32) * sgn
        for t in range(0, D):
            m_t = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            v_abs = 2 * m_t + 1
            r8 = v_abs & 7
            tau = tl.where((r8 == 3) | (r8 == 5), 1, 0)
            b = (s & 1) ^ tau
            idx = s * 2 + b
            coset = tl.load(NEXT_C_ptr + idx, mask=mask, other=0)
            s = tl.load(NEXT_S_ptr + idx, mask=mask, other=0)
            tmod = 2 * coset + 1
            v = tl.where(r8 == tmod, v_abs, -v_abs).to(tl.float32)
            tl.store(U_ptr + row * D + t, (0.5 * v) * sc, mask=mask)

    @triton.jit
    def gibbs_rans_byte_enc_kernel(
        M_ptr, SLOT_ptr, F_ptr, C_ptr,
        N, D,
        SLOT_STRIDE: tl.constexpr,
        HDR_BYTES: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """32-bit fixed-slot byte-renormalized Gibbs-rANS encoder (zero big integers)."""
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N
        x = tl.full([BLOCK_N], L_VAL, dtype=tl.uint32)
        b_cnt = tl.zeros([BLOCK_N], dtype=tl.int32)
        base = row * SLOT_STRIDE

        for step in range(0, D):
            t = D - 1 - step
            sym = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            f = tl.load(F_ptr + sym, mask=mask, other=1).to(tl.uint32)
            c = tl.load(C_ptr + sym, mask=mask, other=0).to(tl.uint32)
            x_max = (f * (L_VAL >> Q_BITS)) << 8
            for _ in tl.static_range(2):
                need = x >= x_max
                tl.store(SLOT_ptr + base + HDR_BYTES + b_cnt, (x & 0xFF).to(tl.uint8), mask=mask & need)
                b_cnt = tl.where(need, b_cnt + 1, b_cnt)
                x = tl.where(need, x >> 8, x)
            q_div = x // f
            rem = x - q_div * f
            x = (q_div << Q_BITS) + c + rem

        tl.store(SLOT_ptr + base + 0, (x & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_ptr + base + 1, ((x >> 8) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_ptr + base + 2, ((x >> 16) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_ptr + base + 3, ((x >> 24) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_ptr + base + 4, (b_cnt & 0xFF).to(tl.uint8), mask=mask)
        if HDR_BYTES == 6:
            tl.store(SLOT_ptr + base + 5, ((b_cnt >> 8) & 0xFF).to(tl.uint8), mask=mask)

    @triton.jit
    def gibbs_rans_byte_dec_reconstruct_kernel(
        SLOT_ptr, SIGN_ptr, SCALE_ptr, U_ptr,
        F_ptr, C_ptr, LUT_ptr,
        NEXT_S_ptr, NEXT_C_ptr, INV_ROW_ptr,
        N, D,
        NU: tl.constexpr,
        SLOT_STRIDE: tl.constexpr,
        HDR_BYTES: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused single-kernel 32-bit Gibbs-rANS decode + O(D) Phi_T^TB(m) reconstruction."""
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N
        Q_MASK: tl.constexpr = (1 << Q_BITS) - 1
        base = row * SLOT_STRIDE

        x0 = tl.load(SLOT_ptr + base + 0, mask=mask, other=0).to(tl.uint32)
        x1 = tl.load(SLOT_ptr + base + 1, mask=mask, other=0).to(tl.uint32)
        x2 = tl.load(SLOT_ptr + base + 2, mask=mask, other=0).to(tl.uint32)
        x3 = tl.load(SLOT_ptr + base + 3, mask=mask, other=0).to(tl.uint32)
        x_init = x0 | (x1 << 8) | (x2 << 16) | (x3 << 24)
        n_bytes = tl.load(SLOT_ptr + base + 4, mask=mask, other=0).to(tl.int32)
        if HDR_BYTES == 6:
            n_bytes = n_bytes | (tl.load(SLOT_ptr + base + 5, mask=mask, other=0).to(tl.int32) << 8)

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

        x = x_init
        ptr = n_bytes
        sgn = tl.load(SIGN_ptr + row, mask=mask, other=1.0).to(tl.float32)
        sc = tl.load(SCALE_ptr + row, mask=mask, other=1.0).to(tl.float32) * sgn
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
            tl.store(U_ptr + row * D + t, (0.5 * v) * sc, mask=mask)



    @triton.jit
    def gibbs_rans_soa_enc_kernel(
        M_ptr, SLOT_T_ptr, F_ptr, C_ptr, INV_ROW_ptr,
        N, D: tl.constexpr,
        NU: tl.constexpr,
        A_TAP: tl.constexpr,
        B_TAP: tl.constexpr,
        HDR_BYTES: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Coalesced SoA 24-bit (Q_BITS=8, L_VAL=65536) single-renorm Gibbs-rANS encoder
        that also computes the tail-biting start state s0 via ALU trellis + F_2 inverse
        and packs s0 into header byte 4 (zero extra bytes, enabling single-pass decode).
        SLOT_T layout: (slot_bytes, N) uint8.
        """
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N

        # Pass 1: ALU trellis state from 0 to recover tail-biting start state s0
        s_z = tl.zeros([BLOCK_N], dtype=tl.int32)
        for t in range(0, D):
            m_t = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            v_abs = 2 * m_t + 1
            r8 = v_abs & 7
            tau = ((r8 == 3) | (r8 == 5)).to(tl.int32)
            y0 = s_z & 1
            b = y0 ^ tau
            s_z = (s_z >> 1) ^ (y0 * A_TAP) ^ (b * B_TAP)

        s0 = tl.zeros([BLOCK_N], dtype=tl.int32)
        for j in range(0, NU):
            rmask = tl.load(INV_ROW_ptr + j)
            prod = s_z & rmask
            p = prod ^ (prod >> 4)
            p = p ^ (p >> 2)
            p = (p ^ (p >> 1)) & 1
            s0 = s0 | (p << j)

        # Pass 2: Reverse single-step byte-renorm Gibbs-rANS encode into coalesced SoA
        x = tl.full([BLOCK_N], L_VAL, dtype=tl.uint32)
        b_cnt = tl.zeros([BLOCK_N], dtype=tl.int32)
        for step in range(0, D):
            t = D - 1 - step
            sym = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            f = tl.load(F_ptr + sym, mask=mask, other=1).to(tl.uint32)
            c = tl.load(C_ptr + sym, mask=mask, other=0).to(tl.uint32)
            x_max = (f * (L_VAL >> Q_BITS)) << 8
            need = x >= x_max
            tl.store(
                SLOT_T_ptr + (HDR_BYTES + b_cnt) * N + row,
                (x & 0xFF).to(tl.uint8),
                mask=mask & need,
            )
            b_cnt = tl.where(need, b_cnt + 1, b_cnt)
            x = tl.where(need, x >> 8, x)
            q_div = x // f
            rem = x - q_div * f
            x = (q_div << Q_BITS) + c + rem

        # Store 5-byte (or 6-byte) coalesced SoA header: x[0..2], b_cnt, s0
        tl.store(SLOT_T_ptr + 0 * N + row, (x & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_T_ptr + 1 * N + row, ((x >> 8) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_T_ptr + 2 * N + row, ((x >> 16) & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_T_ptr + 3 * N + row, (b_cnt & 0xFF).to(tl.uint8), mask=mask)
        tl.store(SLOT_T_ptr + 4 * N + row, (s0 & 0xFF).to(tl.uint8), mask=mask)
        if HDR_BYTES == 6:
            tl.store(SLOT_T_ptr + 5 * N + row, ((b_cnt >> 8) & 0xFF).to(tl.uint8), mask=mask)

    @triton.jit
    def gibbs_rans_soa_dec_reconstruct_kernel(
        SLOT_T_ptr, SCALE_ptr, U_ptr,
        LUT_PACKED_ptr,
        N, D: tl.constexpr,
        A_TAP: tl.constexpr,
        B_TAP: tl.constexpr,
        HDR_BYTES: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Single-pass, 100% coalesced SoA Gibbs-rANS decode + ALU tail-biting trellis
        reconstruction. Uses a 1 KB packed LUT (sym|f|c), zero trellis table loads,
        guaranteed 1-byte renormalization (Q_BITS=8, L_VAL=65536), header-stored s0,
        and evict_first FP16/BF16/FP32 writes to U_T of shape (D, N).
        """
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N
        Q_MASK: tl.constexpr = (1 << Q_BITS) - 1

        x0 = tl.load(SLOT_T_ptr + 0 * N + row, mask=mask, other=0).to(tl.uint32)
        x1 = tl.load(SLOT_T_ptr + 1 * N + row, mask=mask, other=0).to(tl.uint32)
        x2 = tl.load(SLOT_T_ptr + 2 * N + row, mask=mask, other=0).to(tl.uint32)
        x = x0 | (x1 << 8) | (x2 << 16)
        ptr = tl.load(SLOT_T_ptr + 3 * N + row, mask=mask, other=0).to(tl.int32)
        s = tl.load(SLOT_T_ptr + 4 * N + row, mask=mask, other=0).to(tl.int32)
        if HDR_BYTES == 6:
            ptr = ptr | (tl.load(SLOT_T_ptr + 5 * N + row, mask=mask, other=0).to(tl.int32) << 8)

        sc = tl.load(SCALE_ptr + row, mask=mask, other=1.0).to(tl.float32) * 0.5

        for t in range(0, D):
            slot = (x & Q_MASK).to(tl.int32)
            pk = tl.load(LUT_PACKED_ptr + slot, mask=mask, other=0)
            sym = (pk >> 16).to(tl.int32)
            f = (pk >> 8) & 0xFF
            c = pk & 0xFF
            x = f * (x >> Q_BITS) + (slot.to(tl.uint32) - c)
            need = x < L_VAL
            ptr = tl.where(need, ptr - 1, ptr)
            b8 = tl.load(
                SLOT_T_ptr + (HDR_BYTES + tl.maximum(ptr, 0)) * N + row,
                mask=mask & need,
                other=0,
            ).to(tl.uint32)
            x = tl.where(need, (x << 8) | b8, x)

            v_abs = 2 * sym + 1
            r8 = v_abs & 7
            tau = ((r8 == 3) | (r8 == 5)).to(tl.int32)
            y0 = s & 1
            b = y0 ^ tau
            coset = (b << 1) | y0
            s = (s >> 1) ^ (y0 * A_TAP) ^ (b * B_TAP)
            tmod = (coset << 1) | 1
            v = tl.where(r8 == tmod, v_abs, -v_abs).to(tl.float32) * sc
            if OUT_IS_FP16:
                tl.store(U_ptr + t * N + row, v.to(tl.float16), mask=mask, eviction_policy="evict_first")
            elif OUT_IS_BF16:
                tl.store(U_ptr + t * N + row, v.to(tl.bfloat16), mask=mask, eviction_policy="evict_first")
            else:
                tl.store(U_ptr + t * N + row, v, mask=mask, eviction_policy="evict_first")


def fused_orthonormal_triton(
    x: torch.Tensor,
    signs: list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    *,
    inverse: bool = False,
) -> torch.Tensor | None:
    """
    Execute fused Triton FWHT / 2-stage RHT / H_3 (x) FWHT_B on CUDA when supported.
    Returns None if CPU or unsupported dimension so `opq.conformal` falls back cleanly.
    """
    if not HAS_TRITON or not x.is_cuda:
        return None
    orig_shape = x.shape
    orig_dtype = x.dtype
    D = orig_shape[-1]
    is_pow2 = D > 0 and (D & (D - 1)) == 0
    is_3pow2 = (D % 3 == 0) and (D // 3 > 0) and ((D // 3) & ((D // 3) - 1)) == 0
    if is_pow2 and 2 <= D <= 512:
        if signs is not None and len(signs) not in (0, 1, 2):
            return None
        X = x.contiguous().float().reshape(-1, D)
        N = X.shape[0]
        if N == 0:
            return x.clone()
        out = torch.empty_like(X)
        log2_d = int(round(math.log2(D)))
        BLOCK_M = 32 if D <= 128 else (16 if D <= 256 else 4)
        has_s1 = signs is not None and len(signs) >= 1
        has_s2 = signs is not None and len(signs) >= 2
        s1 = signs[0].to(X.device, torch.float32).contiguous() if has_s1 else X
        s2 = signs[1].to(X.device, torch.float32).contiguous() if has_s2 else X
        _fwht_2rht_kernel[(triton.cdiv(N, BLOCK_M),)](
            X, out, s1, s2, N,
            D=D, LOG2_D=log2_d, HAS_S1=has_s1, HAS_S2=has_s2, IS_INV=inverse,
            BLOCK_M=BLOCK_M, num_warps=4,
        )
        return out.reshape(orig_shape).to(orig_dtype)
    if is_3pow2 and 2 <= (D // 3) <= 512:
        if signs is not None and len(signs) not in (0, 2):
            return None
        B = D // 3
        X = x.contiguous().float().reshape(-1, D)
        N = X.shape[0]
        if N == 0:
            return x.clone()
        out = torch.empty_like(X)
        log2_b = int(round(math.log2(B)))
        BLOCK_M = 2 if B >= 512 else (4 if B >= 256 else 8)
        if not signs:
            _h3_fwht_stage_kernel[(triton.cdiv(N, BLOCK_M),)](
                X, out, X, N, B=B, LOG2_B=log2_b,
                PRE_SIGN=False, POST_SIGN=False, BLOCK_M=BLOCK_M, num_warps=4,
            )
            return out.reshape(orig_shape).to(orig_dtype)
        s0 = signs[0].to(X.device, torch.float32).contiguous()
        s1 = signs[1].to(X.device, torch.float32).contiguous()
        tmp = torch.empty_like(X)
        if not inverse:
            _h3_fwht_stage_kernel[(triton.cdiv(N, BLOCK_M),)](
                X, tmp, s0, N, B=B, LOG2_B=log2_b,
                PRE_SIGN=True, POST_SIGN=False, BLOCK_M=BLOCK_M, num_warps=4,
            )
            _h3_fwht_stage_kernel[(triton.cdiv(N, BLOCK_M),)](
                tmp, out, s1, N, B=B, LOG2_B=log2_b,
                PRE_SIGN=True, POST_SIGN=False, BLOCK_M=BLOCK_M, num_warps=4,
            )
        else:
            _h3_fwht_stage_kernel[(triton.cdiv(N, BLOCK_M),)](
                X, tmp, s1, N, B=B, LOG2_B=log2_b,
                PRE_SIGN=False, POST_SIGN=True, BLOCK_M=BLOCK_M, num_warps=4,
            )
            _h3_fwht_stage_kernel[(triton.cdiv(N, BLOCK_M),)](
                tmp, out, s0, N, B=B, LOG2_B=log2_b,
                PRE_SIGN=False, POST_SIGN=True, BLOCK_M=BLOCK_M, num_warps=4,
            )
        return out.reshape(orig_shape).to(orig_dtype)
    return None


# ==============================================================================
# 2. Dual-Split Tail-Biting Viterbi Kernels (S = 16, 64)
# ==============================================================================

def _load_generated_triton_module(name: str, filename: str, src: str):
    cache_dir = Path(tempfile.gettempdir()) / "opq_triton_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fpath = cache_dir / filename
    if not fpath.exists() or fpath.read_text() != src:
        fpath.write_text(src)
    spec = importlib.util.spec_from_file_location(name, str(fpath))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def get_triton_tb_kernels(nu: int):
    """Return cached (k_split, k_cost, k_trace) Triton kernels for nu in {4, 6}, else None."""
    if nu in _KERNEL_CACHE:
        return _KERNEL_CACHE[nu]
    if not HAS_TRITON or nu not in (4, 6):
        return None
    S = 1 << nu
    use_hi = S > 32
    prev_s, prev_c, next_s, next_c = build_trellis_tables(nu)

    def emit_coset_dists(indent: str) -> list[str]:
        return [
            f"{indent}z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
            f"{indent}u0 = 4.0 * tl.floor((z - 0.5) * 0.25 + 0.5) + 0.5",
            f"{indent}u1 = 4.0 * tl.floor((z - 1.5) * 0.25 + 0.5) + 1.5",
            f"{indent}u2 = 4.0 * tl.floor((z - 2.5) * 0.25 + 0.5) + 2.5",
            f"{indent}u3 = 4.0 * tl.floor((z - 3.5) * 0.25 + 0.5) + 3.5",
            f"{indent}d0 = (z - u0) * (z - u0)",
            f"{indent}d1 = (z - u1) * (z - u1)",
            f"{indent}d2 = (z - u2) * (z - u2)",
            f"{indent}d3 = (z - u3) * (z - u3)",
        ]

    def emit_bp_extract(indent: str, cur_var: str, lo_ptr: str, hi_ptr: str, bp_offs: str) -> list[str]:
        if not use_hi:
            return [
                f"{indent}bp = tl.load({lo_ptr} + {bp_offs}, mask=mask, other=0)",
                f"{indent}b = ((bp >> {cur_var}.to(tl.uint32)) & 1).to(tl.int32)",
            ]
        return [
            f"{indent}b_lo = tl.load({lo_ptr} + {bp_offs}, mask=mask, other=0)",
            f"{indent}b_hi = tl.load({hi_ptr} + {bp_offs}, mask=mask, other=0)",
            f"{indent}is_hi = {cur_var} >= 32",
            f"{indent}sh = tl.where(is_hi, {cur_var} - 32, {cur_var}).to(tl.uint32)",
            f"{indent}bp = tl.where(is_hi, b_hi, b_lo)",
            f"{indent}b = ((bp >> sh) & 1).to(tl.int32)",
        ]

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def tb_split_s{S}_kernel(",
        "    Z_ptr, L_ptr, U_ptr, K_ptr, DONE_ptr, SSTAR_ptr,",
        "    FM_ptr, PHI_ptr, B1_ptr, BP1_lo_ptr, BP1_hi_ptr, BP2_lo_ptr, BP2_hi_ptr,",
        "    PREV_S_ptr, PREV_C_ptr, NEXT_S_ptr, NEXT_C_ptr,",
        "    N, D, M, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = row < N",
        "    INF = 1e30",
        "    DM = D - M",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.zeros([BLOCK_N], dtype=tl.float32)")
    lines += [
        "    for t in range(0, M):",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ps0} + d{pc0}, c{ps1} + d{pc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    for s in range(S):
        lines.append(f"    tl.store(FM_ptr + row * {S} + {s}, c{s}, mask=mask)")
    for s in range(S):
        lines.append(f"    c{s} = tl.zeros([BLOCK_N], dtype=tl.float32)")
    lines += [
        "    for step in range(0, DM):",
        "        t = D - 1 - step",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ns0, ns1 = int(next_s[s, 0]), int(next_s[s, 1])
        nc0, nc1 = int(next_c[s, 0]), int(next_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ns0} + d{nc0}, c{ns1} + d{nc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    for s in range(S):
        lines.append(f"    c{s} = 0.5 * (c{s} - tl.load(FM_ptr + row * {S} + {s}, mask=mask, other=0.0))")
        lines.append(f"    tl.store(PHI_ptr + row * {S} + {s}, c{s}, mask=mask)")
    lines += [
        "    for step in range(0, M):",
        "        t = M - 1 - step",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ns0, ns1 = int(next_s[s, 0]), int(next_s[s, 1])
        nc0, nc1 = int(next_c[s, 0]), int(next_c[s, 1])
        lines.append(f"        a0 = c{ns0} + d{nc0}")
        lines.append(f"        a1 = c{ns1} + d{nc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = row * M + t")
    lines.append("        tl.store(BP1_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP1_hi_ptr + bp_offs, bp_hi, mask=mask)")
    for s in range(S):
        lines.append(f"    tl.store(B1_ptr + row * {S} + {s}, c{s}, mask=mask)")
    for s in range(S):
        lines.append(f"    c{s} = -tl.load(PHI_ptr + row * {S} + {s}, mask=mask, other=0.0)")
    lines += [
        "    for t in range(M, D):",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        a0 = c{ps0} + d{pc0}")
        lines.append(f"        a1 = c{ps1} + d{pc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = row * DM + (t - M)")
    lines.append("        tl.store(BP2_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP2_hi_ptr + bp_offs, bp_hi, mask=mask)")
    lines.append("    best_l = tl.full([BLOCK_N], INF, dtype=tl.float32)")
    lines.append("    s_star = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for s in range(S):
        lines.append(f"    lv = tl.load(B1_ptr + row * {S} + {s}, mask=mask, other=0.0) + c{s}")
        lines.append(f"    tl.store(L_ptr + row * {S} + {s}, lv, mask=mask)")
        lines.append("    lt = lv < best_l")
        lines.append("    best_l = tl.where(lt, lv, best_l)")
        lines.append(f"    s_star = tl.where(lt, {s}, s_star)")
    lines += [
        "    tl.store(SSTAR_ptr + row, s_star, mask=mask)",
        "    cur1 = s_star",
        "    K_acc = tl.zeros([BLOCK_N], dtype=tl.int64)",
        "    for t in range(0, M):",
        "        bp_offs = row * M + t",
        *emit_bp_extract("        ", "cur1", "BP1_lo_ptr", "BP1_hi_ptr", "bp_offs"),
        "        idx = cur1 * 2 + b",
        "        coset = tl.load(NEXT_C_ptr + idx, mask=mask, other=0)",
        "        cur1 = tl.load(NEXT_S_ptr + idx, mask=mask, other=0)",
        "        offs = row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        tl.store(U_ptr + offs, u, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    cur2 = s_star",
        "    for step in range(0, DM):",
        "        t = D - 1 - step",
        "        bp_offs = row * DM + (t - M)",
        *emit_bp_extract("        ", "cur2", "BP2_lo_ptr", "BP2_hi_ptr", "bp_offs"),
        "        idx = cur2 * 2 + b",
        "        coset = tl.load(PREV_C_ptr + idx, mask=mask, other=0)",
        "        cur2 = tl.load(PREV_S_ptr + idx, mask=mask, other=0)",
        "        offs = row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        tl.store(U_ptr + offs, u, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    tl.store(K_ptr + row, K_acc, mask=mask)",
        "    done = (cur1 == cur2).to(tl.int8)",
        "    tl.store(DONE_ptr + row, done, mask=mask)",
        "",
        "@triton.jit",
        f"def tb_cost_s{S}_kernel(",
        "    Z_ptr, VEC_ptr, S0_ptr, COST_ptr,",
        "    N_items, D, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    item = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = item < N_items",
        "    v_row = tl.load(VEC_ptr + item, mask=mask, other=0)",
        "    s0 = tl.load(S0_ptr + item, mask=mask, other=0)",
        "    INF = 1e30",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.where(s0 == {s}, 0.0, INF)")
    lines += [
        "    for t in range(0, D):",
        "        offs = v_row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ps0} + d{pc0}, c{ps1} + d{pc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("    out_c = tl.full([BLOCK_N], INF, dtype=tl.float32)")
    for s in range(S):
        lines.append(f"    out_c = tl.where(s0 == {s}, c{s}, out_c)")
    lines += [
        "    tl.store(COST_ptr + item, out_c, mask=mask)",
        "",
        "@triton.jit",
        f"def tb_trace_s{S}_kernel(",
        "    Z_ptr, SRC_ptr, DST_ptr, S0_ptr, FLIP_ptr, U_ptr, K_ptr, BP_lo_ptr, BP_hi_ptr,",
        "    PREV_S_ptr, PREV_C_ptr,",
        "    N_items, D, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    item = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = item < N_items",
        "    src_row = tl.load(SRC_ptr + item, mask=mask, other=0)",
        "    dst_row = tl.load(DST_ptr + item, mask=mask, other=0)",
        "    s0 = tl.load(S0_ptr + item, mask=mask, other=0)",
        "    flip = tl.load(FLIP_ptr + item, mask=mask, other=0) != 0",
        "    INF = 1e30",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.where(s0 == {s}, 0.0, INF)")
    lines += [
        "    for t in range(0, D):",
        "        offs = src_row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        a0 = c{ps0} + d{pc0}")
        lines.append(f"        a1 = c{ps1} + d{pc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = item * D + t")
    lines.append("        tl.store(BP_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP_hi_ptr + bp_offs, bp_hi, mask=mask)")
    lines += [
        "    cur_s = s0",
        "    K_acc = tl.zeros([BLOCK_N], dtype=tl.int64)",
        "    for step in range(0, D):",
        "        t = D - 1 - step",
        "        bp_offs = item * D + t",
        *emit_bp_extract("        ", "cur_s", "BP_lo_ptr", "BP_hi_ptr", "bp_offs"),
        "        idx = cur_s * 2 + b",
        "        coset = tl.load(PREV_C_ptr + idx, mask=mask, other=0)",
        "        cur_s = tl.load(PREV_S_ptr + idx, mask=mask, other=0)",
        "        offs = src_row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        u_out = tl.where(flip, -u, u)",
        "        tl.store(U_ptr + dst_row * D + t, u_out, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    tl.store(K_ptr + dst_row, K_acc, mask=mask)",
    ]

    mod = _load_generated_triton_module(
        f"opq_tb_rt_s{S}", f"tb_rt_s{S}.py", "\n".join(lines) + "\n"
    )
    kerns = (
        getattr(mod, f"tb_split_s{S}_kernel"),
        getattr(mod, f"tb_cost_s{S}_kernel"),
        getattr(mod, f"tb_trace_s{S}_kernel"),
    )
    _KERNEL_CACHE[nu] = kerns
    return kerns

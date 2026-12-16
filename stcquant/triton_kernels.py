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
    def _emit_bitplanes(qi, rows, N, XP_ptr, XS_ptr, BLOCK_M: tl.constexpr):
        # Two's complement bit planes of int8 block values for the binary tensor-core GEMV
        # (patches/stc2_bitplane_mma.cu): XP[row, 4 k + w] bit t = bit k of q[32 w + t];
        # XS[row] = sum q.
        # Disjoint single-bit terms: the int32 sum is an OR (bit 31 wraps to the sign bit).
        q3 = tl.reshape(qi & 0xFF, (BLOCK_M, 4, 32))
        sh = tl.arange(0, 32)
        rmask = rows < N
        w_idx = tl.arange(0, 4)
        for k in tl.static_range(8):
            word = tl.sum(((q3 >> k) & 1) << sh[None, None, :], axis=2)
            tl.store(XP_ptr + rows[:, None] * 32 + k * 4 + w_idx[None, :], word,
                     mask=rmask[:, None])
        tl.store(XS_ptr + rows, tl.sum(qi, axis=1), mask=rmask)

    @triton.jit
    def _rht128_quantize_kernel(
        X_ptr, Q_ptr, SC_ptr, S1_ptr, S2_ptr, XS_ptr,
        N,
        HAS_S1: tl.constexpr,
        HAS_S2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        PLANES: tl.constexpr = False,
    ):
        # One program handles BLOCK_M rows of D=128: forward 2-stage RHT, then per-row
        # int8 quantization (scale = max|x|/127) packed 4-per-int32 in element order.
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, 128)
        mask = rows[:, None] < N
        offs = rows[:, None] * 128 + cols[None, :]
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_sqrt_d = 1.0 / tl.sqrt(128.0)
        if HAS_S1:
            s1 = tl.load(S1_ptr + cols).to(tl.float32)
            x = x * s1[None, :]
        for _ in tl.static_range(7):
            x2 = tl.reshape(x, (BLOCK_M, 2, 64))
            x2_t = tl.trans(x2, (0, 2, 1))
            a, b = tl.split(x2_t)
            x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, 128))
        x = x * inv_sqrt_d
        if HAS_S2:
            s2 = tl.load(S2_ptr + cols).to(tl.float32)
            x = x * s2[None, :]
            for _ in tl.static_range(7):
                x2 = tl.reshape(x, (BLOCK_M, 2, 64))
                x2_t = tl.trans(x2, (0, 2, 1))
                a, b = tl.split(x2_t)
                x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, 128))
            x = x * inv_sqrt_d
        s = tl.max(tl.abs(x), axis=1) / 127.0
        s = tl.maximum(s, 1e-12)
        q = tl.floor(x / s[:, None] + 0.5)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        if PLANES:
            _emit_bitplanes(q.to(tl.int32), rows, N, Q_ptr, XS_ptr, BLOCK_M)
        else:
            qu = (q.to(tl.int32) & 0xFF).to(tl.int32)
            qu4 = tl.reshape(qu, (BLOCK_M, 32, 4))
            wts = (1 << (8 * tl.arange(0, 4))).to(tl.int32)
            packed = tl.sum(qu4 * wts[None, None, :], axis=2)
            tl.store(Q_ptr + rows[:, None] * 32 + tl.arange(0, 32)[None, :], packed, mask=mask)
        tl.store(SC_ptr + rows, s, mask=rows < N)

    @triton.jit
    def _stc2_decode_kernel(
        W_ptr, SC_ptr, S0_ptr, HS_ptr, HT_ptr, MAG_ptr, OUT_ptr,
        N,
        BLOCK_M: tl.constexpr,
    ):
        # One program decodes BLOCK_M STC2 blocks (8 words each) to (BLOCK_M, 128) float32
        # in rotated domain, matching `_decode_stc2_block_vectorized` semantics exactly:
        # per chunk of 8 elements the trellis state advances once; sign = (m2&1) XOR ym bit.
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < N
        cols8 = tl.arange(0, 8)
        sc = tl.load(SC_ptr + rows, mask=rmask, other=0.0).to(tl.float32)
        st = (tl.load(S0_ptr + rows, mask=rmask, other=0).to(tl.int32)) & 15
        for c in tl.static_range(16):
            wi = c // 2
            half = c % 2
            word = tl.load(W_ptr + rows * 8 + wi, mask=rmask, other=0).to(tl.uint32)
            h16 = ((word >> (16 * half)) & 0xFFFF).to(tl.int32)
            gray = (h16 ^ (h16 >> 1)) & 0x5555
            t = (gray | (gray >> 1)) & 0x3333
            t = (t | (t >> 2)) & 0x0F0F
            tau8 = (t | (t >> 4)) & 0xFF
            comb = tl.load(HS_ptr + st, mask=rmask, other=0) ^ tl.load(HT_ptr + tau8, mask=rmask, other=0)
            ym = ((comb >> 8) & 0xFF).to(tl.int32)
            st = comb & 15
            m2 = ((h16[:, None] >> (2 * cols8[None, :])) & 3).to(tl.int32)
            mag = tl.load(MAG_ptr + m2)
            neg = ((m2 & 1) ^ ((ym[:, None] >> cols8[None, :]) & 1)) != 0
            vals = tl.where(neg, -mag, mag) * sc[:, None]
            tl.store(OUT_ptr + rows[:, None] * 128 + (c * 8 + cols8)[None, :], vals,
                     mask=rmask[:, None])

    @triton.jit
    def _silu_mul_rht128_quantize_kernel(
        G_ptr, U_ptr, Q_ptr, SC_ptr, S1_ptr, S2_ptr, XS_ptr,
        N,
        HAS_S1: tl.constexpr,
        HAS_S2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        PLANES: tl.constexpr = False,
    ):
        # x = silu(gate) * up per element, then the identical forward RHT-128 + int8
        # quantization epilogue as `_rht128_quantize_kernel`.
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, 128)
        mask = rows[:, None] < N
        offs = rows[:, None] * 128 + cols[None, :]
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = (g / (1.0 + tl.exp(-g))) * u
        inv_sqrt_d = 1.0 / tl.sqrt(128.0)
        if HAS_S1:
            s1 = tl.load(S1_ptr + cols).to(tl.float32)
            x = x * s1[None, :]
        for _ in tl.static_range(7):
            x2 = tl.reshape(x, (BLOCK_M, 2, 64))
            x2_t = tl.trans(x2, (0, 2, 1))
            a, b = tl.split(x2_t)
            x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, 128))
        x = x * inv_sqrt_d
        if HAS_S2:
            s2 = tl.load(S2_ptr + cols).to(tl.float32)
            x = x * s2[None, :]
            for _ in tl.static_range(7):
                x2 = tl.reshape(x, (BLOCK_M, 2, 64))
                x2_t = tl.trans(x2, (0, 2, 1))
                a, b = tl.split(x2_t)
                x = tl.reshape(tl.join(a + b, a - b), (BLOCK_M, 128))
            x = x * inv_sqrt_d
        s = tl.max(tl.abs(x), axis=1) / 127.0
        s = tl.maximum(s, 1e-12)
        q = tl.floor(x / s[:, None] + 0.5)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        if PLANES:
            _emit_bitplanes(q.to(tl.int32), rows, N, Q_ptr, XS_ptr, BLOCK_M)
        else:
            qu = (q.to(tl.int32) & 0xFF).to(tl.int32)
            qu4 = tl.reshape(qu, (BLOCK_M, 32, 4))
            wts = (1 << (8 * tl.arange(0, 4))).to(tl.int32)
            packed = tl.sum(qu4 * wts[None, None, :], axis=2)
            tl.store(Q_ptr + rows[:, None] * 32 + tl.arange(0, 32)[None, :], packed, mask=mask)
        tl.store(SC_ptr + rows, s, mask=rows < N)

    @triton.jit
    def _stc2_repack_kernel(
        W_ptr, SC_ptr, S0_ptr, A_ptr, B_ptr, H_ptr,
        M, KB,
        BLOCK_M: tl.constexpr,
    ):
        # One program handles BLOCK_M rows for a single block-column kb (pid1):
        # loads the 8 stc2 words per row-block, extracts 2-bit magnitude indices for
        # 128 elements, and packs a/b plane bits into kernel A/B words (4 per block).
        pid_m = tl.program_id(0)
        kb = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < M
        blk = rows * KB + kb
        lanes = tl.arange(0, 128)
        wi = lanes // 16
        word = tl.load(W_ptr + blk[:, None] * 8 + wi[None, :], mask=rmask[:, None], other=0).to(tl.uint32)
        shift = (16 * ((lanes // 8) % 2) + 2 * (lanes % 8)).to(tl.uint32)
        m2 = ((word >> shift[None, :]) & 3).to(tl.int32)
        a_bits = (m2 & 1).reshape(BLOCK_M, 4, 32)
        b_bits = ((m2 >> 1) & 1).reshape(BLOCK_M, 4, 32)
        wts = (1 << tl.arange(0, 32).to(tl.int64)).to(tl.int64)
        packed_a = tl.sum(a_bits.to(tl.int64) * wts[None, None, :], axis=2)
        packed_b = tl.sum(b_bits.to(tl.int64) * wts[None, None, :], axis=2)
        w_idx = tl.arange(0, 4)
        tl.store(A_ptr + ((kb * 4 + w_idx)[None, :] * M + rows[:, None]), packed_a.to(tl.int32),
                 mask=rmask[:, None])
        tl.store(B_ptr + ((kb * 4 + w_idx)[None, :] * M + rows[:, None]), packed_b.to(tl.int32),
                 mask=rmask[:, None])
        sc_bits = tl.load(SC_ptr + blk, mask=rmask, other=0).to(tl.uint16, bitcast=True).to(tl.int32) & 0xFFFF
        s0v = (tl.load(S0_ptr + blk, mask=rmask, other=0).to(tl.int32) & 15) << 16
        tl.store(H_ptr + kb * M + rows, sc_bits | s0v, mask=rmask)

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



    @triton.jit
    def fused_gqa_soa_stage1_kernel(
        Q_ptr,
        K_SLOT_T_ptr,
        K_SCALE_ptr,
        V_SLOT_T_ptr,
        V_SCALE_ptr,
        LUT_PK_ptr,
        HOM_S8_ptr,
        HOM_T8_ptr,
        O_PART_ptr,
        M_PART_ptr,
        L_PART_ptr,
        N_tok, Total_N,
        SM_SCALE,
        NUM_SPLITS: tl.constexpr,
        G_REP: tl.constexpr,
        D: tl.constexpr,
        HDR_BYTES: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Zero-materialization fused GQA FlashDecode (Stage 1: Split-K over N_tok).
        Decodes SoA 24-bit Gibbs-rANS K and V streams directly into registers via the
        proved K=8 F_2-superposition homomorphism (Hom_S8[s] ^ Hom_T8[tau8] yielding
        both s_{t+8} and y0_mask8), computes Q @ K^T, online softmax, and P @ V
        without ever materializing decompressed K or V to HBM.
        """
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)

        t_offs = pid_s * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = t_offs < N_tok
        row = pid_bh * N_tok + t_offs
        Q_MASK: tl.constexpr = (1 << Q_BITS) - 1

        # Pass A: Zero-materialization K decode + Q @ K^T
        kx0 = tl.load(K_SLOT_T_ptr + 0 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        kx1 = tl.load(K_SLOT_T_ptr + 1 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        kx2 = tl.load(K_SLOT_T_ptr + 2 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        kx = kx0 | (kx1 << 8) | (kx2 << 16)
        kptr = tl.load(K_SLOT_T_ptr + 3 * Total_N + row, mask=mask, other=0).to(tl.int32)
        ks = tl.load(K_SLOT_T_ptr + 4 * Total_N + row, mask=mask, other=0).to(tl.int32)
        if HDR_BYTES == 6:
            kptr = kptr | (tl.load(K_SLOT_T_ptr + 5 * Total_N + row, mask=mask, other=0).to(tl.int32) << 8)
        ksc = tl.load(K_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32) * 0.5 * SM_SCALE

        g_offs = tl.arange(0, G_REP)
        acc = tl.zeros([G_REP, BLOCK_N], dtype=tl.float32)
        q_base = pid_bh * G_REP * D

        for blk in range(0, D // 8):
            tau8 = tl.zeros([BLOCK_N], dtype=tl.int32)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va0 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_0 = va0 & 7; tau8 = tau8 | ((((r8_0 == 3) | (r8_0 == 5)).to(tl.int32)) << 0)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va1 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_1 = va1 & 7; tau8 = tau8 | ((((r8_1 == 3) | (r8_1 == 5)).to(tl.int32)) << 1)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va2 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_2 = va2 & 7; tau8 = tau8 | ((((r8_2 == 3) | (r8_2 == 5)).to(tl.int32)) << 2)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va3 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_3 = va3 & 7; tau8 = tau8 | ((((r8_3 == 3) | (r8_3 == 5)).to(tl.int32)) << 3)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va4 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_4 = va4 & 7; tau8 = tau8 | ((((r8_4 == 3) | (r8_4 == 5)).to(tl.int32)) << 4)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va5 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_5 = va5 & 7; tau8 = tau8 | ((((r8_5 == 3) | (r8_5 == 5)).to(tl.int32)) << 5)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va6 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_6 = va6 & 7; tau8 = tau8 | ((((r8_6 == 3) | (r8_6 == 5)).to(tl.int32)) << 6)

            sl = (kx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va7 = 2 * (pk >> 16).to(tl.int32) + 1
            kx = ((pk >> 8) & 0xFF) * (kx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = kx < L_VAL; kptr = tl.where(nd, kptr - 1, kptr)
            kx = tl.where(nd, (kx << 8) | tl.load(K_SLOT_T_ptr + (HDR_BYTES + tl.maximum(kptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), kx)
            r8_7 = va7 & 7; tau8 = tau8 | ((((r8_7 == 3) | (r8_7 == 5)).to(tl.int32)) << 7)

            comb = tl.load(HOM_S8_ptr + ks, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
            ks = comb & 0xFF
            ym = comb >> 8

            d0 = blk * 8
            y0 = (ym >> 0) & 1; t0 = (tau8 >> 0) & 1; v0 = tl.where(r8_0 == (((((y0 ^ t0) << 1) | y0) << 1) | 1), va0, -va0).to(tl.float32)
            y1 = (ym >> 1) & 1; t1 = (tau8 >> 1) & 1; v1 = tl.where(r8_1 == (((((y1 ^ t1) << 1) | y1) << 1) | 1), va1, -va1).to(tl.float32)
            y2 = (ym >> 2) & 1; t2 = (tau8 >> 2) & 1; v2 = tl.where(r8_2 == (((((y2 ^ t2) << 1) | y2) << 1) | 1), va2, -va2).to(tl.float32)
            y3 = (ym >> 3) & 1; t3 = (tau8 >> 3) & 1; v3 = tl.where(r8_3 == (((((y3 ^ t3) << 1) | y3) << 1) | 1), va3, -va3).to(tl.float32)
            y4 = (ym >> 4) & 1; t4 = (tau8 >> 4) & 1; v4 = tl.where(r8_4 == (((((y4 ^ t4) << 1) | y4) << 1) | 1), va4, -va4).to(tl.float32)
            y5 = (ym >> 5) & 1; t5 = (tau8 >> 5) & 1; v5 = tl.where(r8_5 == (((((y5 ^ t5) << 1) | y5) << 1) | 1), va5, -va5).to(tl.float32)
            y6 = (ym >> 6) & 1; t6 = (tau8 >> 6) & 1; v6 = tl.where(r8_6 == (((((y6 ^ t6) << 1) | y6) << 1) | 1), va6, -va6).to(tl.float32)
            y7 = (ym >> 7) & 1; t7 = (tau8 >> 7) & 1; v7 = tl.where(r8_7 == (((((y7 ^ t7) << 1) | y7) << 1) | 1), va7, -va7).to(tl.float32)

            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 0))[:, None] * v0[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 1))[:, None] * v1[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 2))[:, None] * v2[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 3))[:, None] * v3[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 4))[:, None] * v4[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 5))[:, None] * v5[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 6))[:, None] * v6[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 7))[:, None] * v7[None, :]

        logits = tl.where(mask[None, :], acc * ksc[None, :], -1e30)
        m_g = tl.max(logits, axis=1)
        p_g = tl.exp(logits - m_g[:, None])
        p_g = tl.where(mask[None, :], p_g, 0.0)
        l_g = tl.sum(p_g, axis=1)

        ml_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP + g_offs
        tl.store(M_PART_ptr + ml_base, m_g)
        tl.store(L_PART_ptr + ml_base, l_g)

        # Pass B: Zero-materialization V decode + P @ V
        vx0 = tl.load(V_SLOT_T_ptr + 0 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        vx1 = tl.load(V_SLOT_T_ptr + 1 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        vx2 = tl.load(V_SLOT_T_ptr + 2 * Total_N + row, mask=mask, other=0).to(tl.uint32)
        vx = vx0 | (vx1 << 8) | (vx2 << 16)
        vptr = tl.load(V_SLOT_T_ptr + 3 * Total_N + row, mask=mask, other=0).to(tl.int32)
        vs = tl.load(V_SLOT_T_ptr + 4 * Total_N + row, mask=mask, other=0).to(tl.int32)
        if HDR_BYTES == 6:
            vptr = vptr | (tl.load(V_SLOT_T_ptr + 5 * Total_N + row, mask=mask, other=0).to(tl.int32) << 8)
        vsc = tl.load(V_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32) * 0.5
        p_scaled = p_g * vsc[None, :]
        o_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP * D

        for blk in range(0, D // 8):
            tau8 = tl.zeros([BLOCK_N], dtype=tl.int32)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va0 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_0 = va0 & 7; tau8 = tau8 | ((((r8_0 == 3) | (r8_0 == 5)).to(tl.int32)) << 0)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va1 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_1 = va1 & 7; tau8 = tau8 | ((((r8_1 == 3) | (r8_1 == 5)).to(tl.int32)) << 1)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va2 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_2 = va2 & 7; tau8 = tau8 | ((((r8_2 == 3) | (r8_2 == 5)).to(tl.int32)) << 2)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va3 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_3 = va3 & 7; tau8 = tau8 | ((((r8_3 == 3) | (r8_3 == 5)).to(tl.int32)) << 3)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va4 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_4 = va4 & 7; tau8 = tau8 | ((((r8_4 == 3) | (r8_4 == 5)).to(tl.int32)) << 4)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va5 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_5 = va5 & 7; tau8 = tau8 | ((((r8_5 == 3) | (r8_5 == 5)).to(tl.int32)) << 5)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va6 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_6 = va6 & 7; tau8 = tau8 | ((((r8_6 == 3) | (r8_6 == 5)).to(tl.int32)) << 6)

            sl = (vx & Q_MASK).to(tl.int32); pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
            va7 = 2 * (pk >> 16).to(tl.int32) + 1
            vx = ((pk >> 8) & 0xFF) * (vx >> Q_BITS) + (sl.to(tl.uint32) - (pk & 0xFF))
            nd = vx < L_VAL; vptr = tl.where(nd, vptr - 1, vptr)
            vx = tl.where(nd, (vx << 8) | tl.load(V_SLOT_T_ptr + (HDR_BYTES + tl.maximum(vptr, 0)) * Total_N + row, mask=mask & nd, other=0).to(tl.uint32), vx)
            r8_7 = va7 & 7; tau8 = tau8 | ((((r8_7 == 3) | (r8_7 == 5)).to(tl.int32)) << 7)

            comb = tl.load(HOM_S8_ptr + vs, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
            vs = comb & 0xFF
            ym = comb >> 8

            d0 = blk * 8
            y0 = (ym >> 0) & 1; t0 = (tau8 >> 0) & 1; v0 = tl.where(r8_0 == (((((y0 ^ t0) << 1) | y0) << 1) | 1), va0, -va0).to(tl.float32)
            y1 = (ym >> 1) & 1; t1 = (tau8 >> 1) & 1; v1 = tl.where(r8_1 == (((((y1 ^ t1) << 1) | y1) << 1) | 1), va1, -va1).to(tl.float32)
            y2 = (ym >> 2) & 1; t2 = (tau8 >> 2) & 1; v2 = tl.where(r8_2 == (((((y2 ^ t2) << 1) | y2) << 1) | 1), va2, -va2).to(tl.float32)
            y3 = (ym >> 3) & 1; t3 = (tau8 >> 3) & 1; v3 = tl.where(r8_3 == (((((y3 ^ t3) << 1) | y3) << 1) | 1), va3, -va3).to(tl.float32)
            y4 = (ym >> 4) & 1; t4 = (tau8 >> 4) & 1; v4 = tl.where(r8_4 == (((((y4 ^ t4) << 1) | y4) << 1) | 1), va4, -va4).to(tl.float32)
            y5 = (ym >> 5) & 1; t5 = (tau8 >> 5) & 1; v5 = tl.where(r8_5 == (((((y5 ^ t5) << 1) | y5) << 1) | 1), va5, -va5).to(tl.float32)
            y6 = (ym >> 6) & 1; t6 = (tau8 >> 6) & 1; v6 = tl.where(r8_6 == (((((y6 ^ t6) << 1) | y6) << 1) | 1), va6, -va6).to(tl.float32)
            y7 = (ym >> 7) & 1; t7 = (tau8 >> 7) & 1; v7 = tl.where(r8_7 == (((((y7 ^ t7) << 1) | y7) << 1) | 1), va7, -va7).to(tl.float32)

            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 0), tl.sum(p_scaled * v0[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 1), tl.sum(p_scaled * v1[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 2), tl.sum(p_scaled * v2[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 3), tl.sum(p_scaled * v3[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 4), tl.sum(p_scaled * v4[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 5), tl.sum(p_scaled * v5[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 6), tl.sum(p_scaled * v6[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 7), tl.sum(p_scaled * v7[None, :], axis=1))

    @triton.jit
    def fused_gqa_soa_stage2_kernel(
        O_PART_ptr, M_PART_ptr, L_PART_ptr, OUT_ptr,
        NUM_SPLITS: tl.constexpr,
        G_REP: tl.constexpr,
        D: tl.constexpr,
        S_PAD: tl.constexpr,
        OUT_IS_FP16: tl.constexpr,
        OUT_IS_BF16: tl.constexpr,
    ):
        """FlashDecode Stage-2 log-sum-exp reduction over NUM_SPLITS."""
        pid_bh = tl.program_id(0)
        pid_g = tl.program_id(1)
        s_offs = tl.arange(0, S_PAD)
        s_mask = s_offs < NUM_SPLITS
        d_offs = tl.arange(0, D)

        ml_offs = (pid_bh * NUM_SPLITS + s_offs) * G_REP + pid_g
        m = tl.load(M_PART_ptr + ml_offs, mask=s_mask, other=-1e30)
        l = tl.load(L_PART_ptr + ml_offs, mask=s_mask, other=0.0)
        m_max = tl.max(m, axis=0)
        w = tl.where(s_mask, tl.exp(m - m_max), 0.0)
        l_sum = tl.sum(w * l, axis=0)
        inv_l = 1.0 / tl.maximum(l_sum, 1e-30)

        o_offs = ((pid_bh * NUM_SPLITS + s_offs[:, None]) * G_REP + pid_g) * D + d_offs[None, :]
        o_part = tl.load(O_PART_ptr + o_offs, mask=s_mask[:, None], other=0.0)
        o_final = tl.sum(o_part * w[:, None], axis=0) * inv_l
        out_offs = (pid_bh * G_REP + pid_g) * D + d_offs
        if OUT_IS_FP16:
            tl.store(OUT_ptr + out_offs, o_final.to(tl.float16))
        elif OUT_IS_BF16:
            tl.store(OUT_ptr + out_offs, o_final.to(tl.bfloat16))
        else:
            tl.store(OUT_ptr + out_offs, o_final)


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


def rotate128_quantize_int8(x: torch.Tensor, signs, planes: bool = False):
    """Fused forward RHT-128 + per-block int8 quantization for SWAR activation staging.

    x: (N, K) float tensor with K divisible by 128. signs: 1 or 2 sign tensors of length 128
    (forward transform order, matching `apply_transform`). Returns (X int32 (N, KB, 32),
    Xsc float32 (N, KB)) with Xsc = max|z|/127 clamped below at 1e-12 and quantization by
    round-half-up (differs from torch round-half-to-even only at exact .5 ties).
    planes=True returns (XP int32 (N, KB, 32) activation bit planes, XS int32 (N, KB) block
    sums, Xsc) for the bit-plane GEMV instead of packed bytes.
    Returns None when Triton/CUDA is unavailable or the shape is unsupported.
    """
    if not HAS_TRITON or not x.is_cuda or x.ndim != 2:
        return None
    N, K = x.shape
    if K % 128 or N == 0:
        return None
    if signs is None or len(signs) not in (1, 2):
        return None
    KB = K // 128
    X = x.contiguous().float().reshape(N * KB, 128)
    out_q = torch.empty((N * KB, 32), dtype=torch.int32, device=x.device)
    out_s = torch.empty((N * KB,), dtype=torch.float32, device=x.device)
    has_s1 = len(signs) >= 1
    has_s2 = len(signs) >= 2
    s1 = signs[0].to(x.device, torch.float32).contiguous() if has_s1 else X
    s2 = signs[1].to(x.device, torch.float32).contiguous() if has_s2 else X
    BLOCK_M = 2 if planes else 32  # decode-sized inputs: spread blocks over SMs
    out_xs = torch.empty((N * KB,), dtype=torch.int32, device=x.device) if planes else out_s
    _rht128_quantize_kernel[(triton.cdiv(N * KB, BLOCK_M),)](
        X, out_q, out_s, s1, s2, out_xs, N * KB,
        HAS_S1=has_s1, HAS_S2=has_s2, BLOCK_M=BLOCK_M, PLANES=planes,
        num_warps=1 if planes else 4,
    )
    if planes:
        return out_q.reshape(N, KB, 32), out_xs.reshape(N, KB), out_s.reshape(N, KB)
    return out_q.reshape(N, KB, 32), out_s.reshape(N, KB)


def stc2_repack_gpu(words: torch.Tensor, scales: torch.Tensor, s0: torch.Tensor,
                    rows: int, kb: int):
    """Repack safetensors STC2 words to SWAR A/B/H on GPU.

    words: (rows*kb, 8) int32, scales: (rows*kb,) fp16, s0: (rows*kb,) uint8.
    Returns (A, B, H) int32 tensors with shapes (kb, 4, rows), (kb, 4, rows), (kb, rows),
    or None if Triton/CUDA is unavailable. Matches `stc2_repack.repack_stc2` exactly."""
    if not HAS_TRITON or not words.is_cuda:
        return None
    A = torch.empty((kb, 4, rows), dtype=torch.int32, device=words.device)
    B = torch.empty((kb, 4, rows), dtype=torch.int32, device=words.device)
    H = torch.empty((kb, rows), dtype=torch.int32, device=words.device)
    BLOCK_M = 32
    _stc2_repack_kernel[(triton.cdiv(rows, BLOCK_M), kb)](
        words.contiguous(), scales.contiguous(), s0.contiguous(), A, B, H, rows, kb,
        BLOCK_M=BLOCK_M, num_warps=4,
    )
    return A, B, H


_STC2_TABLES: dict = {}


def _stc2_tables(device):
    if device not in _STC2_TABLES:
        def rollout(s0, tau8):
            s, m = s0, 0
            for j in range(8):
                y0 = s & 1
                m |= y0 << j
                tau = (tau8 >> j) & 1
                s = (s >> 1) ^ (12 if y0 else 0) ^ (7 if tau else 0)
            return s, m
        hs = torch.tensor([rollout(s, 0)[0] | (rollout(s, 0)[1] << 8) for s in range(16)],
                          dtype=torch.int32, device=device)
        ht = torch.tensor([rollout(0, t)[0] | (rollout(0, t)[1] << 8) for t in range(256)],
                          dtype=torch.int32, device=device)
        mags = torch.tensor([0.17669999599456787, 0.6035000085830688,
                             1.055799961090088, 1.8524999618530273],
                            dtype=torch.float32, device=device)
        _STC2_TABLES[device] = (hs, ht, mags)
    return _STC2_TABLES[device]


def stc2_decode_blocks(words: torch.Tensor, scales: torch.Tensor, s0: torch.Tensor):
    """Single-launch STC2 Turbo decode: words (N, 8) int32, scales (N,) fp16, s0 (N,) uint8
    -> (N, 128) float32 rotated-domain values. Semantics match
    `auto_compress._decode_stc2_block_vectorized` exactly. Returns None if unavailable."""
    if not HAS_TRITON or not words.is_cuda or words.ndim != 2 or words.shape[1] != 8:
        return None
    N = words.shape[0]
    if N == 0:
        return torch.empty((0, 128), dtype=torch.float32, device=words.device)
    hs, ht, mags = _stc2_tables(words.device)
    out = torch.empty((N, 128), dtype=torch.float32, device=words.device)
    BLOCK_M = 32
    _stc2_decode_kernel[(triton.cdiv(N, BLOCK_M),)](
        words.contiguous(), scales.contiguous(), s0.contiguous(), hs, ht, mags, out, N,
        BLOCK_M=BLOCK_M, num_warps=4,
    )
    return out


def silu_mul_rotate128_quantize_int8(gate: torch.Tensor, up: torch.Tensor, signs, planes: bool = False):
    """Fused silu(gate)*up, forward RHT-128, and per-block int8 quantization.

    gate/up: (N, K) same shape, K divisible by 128. Returns (X int32 (N, KB, 32),
    Xsc float32 (N, KB)) like `rotate128_quantize_int8`, or None if unavailable."""
    if not HAS_TRITON or not gate.is_cuda or gate.shape != up.shape or gate.ndim != 2:
        return None
    N, K = gate.shape
    if K % 128 or N == 0 or signs is None or len(signs) not in (1, 2):
        return None
    KB = K // 128
    G = gate.contiguous().float().reshape(N * KB, 128)
    U = up.contiguous().float().reshape(N * KB, 128)
    out_q = torch.empty((N * KB, 32), dtype=torch.int32, device=gate.device)
    out_s = torch.empty((N * KB,), dtype=torch.float32, device=gate.device)
    has_s1 = len(signs) >= 1
    has_s2 = len(signs) >= 2
    s1 = signs[0].to(gate.device, torch.float32).contiguous() if has_s1 else G
    s2 = signs[1].to(gate.device, torch.float32).contiguous() if has_s2 else G
    BLOCK_M = 2 if planes else 32
    out_xs = torch.empty((N * KB,), dtype=torch.int32, device=gate.device) if planes else out_s
    _silu_mul_rht128_quantize_kernel[(triton.cdiv(N * KB, BLOCK_M),)](
        G, U, out_q, out_s, s1, s2, out_xs, N * KB,
        HAS_S1=has_s1, HAS_S2=has_s2, BLOCK_M=BLOCK_M, PLANES=planes,
        num_warps=1 if planes else 4,
    )
    if planes:
        return out_q.reshape(N, KB, 32), out_xs.reshape(N, KB), out_s.reshape(N, KB)
    return out_q.reshape(N, KB, 32), out_s.reshape(N, KB)

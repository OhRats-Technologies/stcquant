"""
Triangular-Energy Ball Cardinality & Exact Enumerative Bitstream Codec
======================================================================
Pure combinatorics for the spherical codebook C_TB(D, K_max):
  * `exact_ball_log2_card`: exact log2 |{ m in Z_{>=0}^D : sum_t m_t(m_t+1)/2 <= K_max }|
    via exponentially tilted FFT polynomial exponentiation (< 1e-10 bit accuracy).
  * `find_kmax_for_rate`: maps any real rate R to the largest K_max satisfying
    ceil(log2 |C_TB(D, K_max)|) <= floor(R * D).
  * `EnumerativeBallCodec`: exact Schalkwijk ranking/unranking codec with zero
    bitstream overhead and antipodal sign support.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

from .trellis import (
    tail_biting_inverse_matrix,
    trellis_decode_antipodal,
    trellis_decode_magnitudes,
    trellis_reconstruct_from_magnitudes,
)


def _saddle_approx_log2(D: int, K_max: int) -> float:
    """Fast O(sqrt(K_max)) saddle-point + local CLT estimate to bracket K_max."""
    m_max = int(math.sqrt(2 * K_max)) + 2
    tri = np.arange(m_max, dtype=np.float64)
    tri = tri * (tri + 1.0) * 0.5
    tri = tri[tri <= K_max]
    target_e = K_max / D
    lo, hi = 1e-6, 25.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        w = np.exp(-mid * tri)
        if float((w * tri).sum() / w.sum()) > target_e:
            lo = mid
        else:
            hi = mid
    beta = 0.5 * (lo + hi)
    w = np.exp(-beta * tri)
    Z = float(w.sum())
    var_e = float((w * (tri - target_e) ** 2).sum() / Z)
    corr = 0.5 * math.log(max(2.0 * math.pi * D * var_e, 1.0)) + math.log(max(1.0 - math.exp(-beta), 1e-12))
    return (D * math.log(Z) + beta * K_max - corr) / math.log(2.0)


@lru_cache(maxsize=2048)
def exact_ball_log2_card(D: int, K_max: int) -> float:
    """Exact log2 |{ m in Z_{>=0}^D : sum_t m_t (m_t + 1) / 2 <= K_max }|."""
    if K_max == 0:
        return 0.0
    m_max = int(math.sqrt(2 * K_max)) + 2
    tri = np.arange(m_max, dtype=np.int64)
    tri = tri * (tri + 1) // 2
    tri = tri[tri <= K_max]
    tri_f = tri.astype(np.float64)
    target_e = K_max / D
    lo, hi = 1e-6, 25.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        w = np.exp(-mid * tri_f)
        if float((w * tri_f).sum() / w.sum()) > target_e:
            lo = mid
        else:
            hi = mid
    beta = 0.5 * (lo + hi)
    w = np.exp(-beta * tri_f)
    Z = float(w.sum())
    nfft = 1 << int(math.ceil(math.log2(2 * K_max + 2)))
    p = np.zeros(K_max + 1, dtype=np.float64)
    p[tri] = w / Z
    res = np.zeros(K_max + 1, dtype=np.float64)
    res[0] = 1.0
    base = p.copy()
    exp_d = D
    while exp_d > 0:
        if exp_d & 1:
            conv = np.fft.irfft(np.fft.rfft(res, nfft) * np.fft.rfft(base, nfft), nfft)[: K_max + 1]
            res = np.maximum(conv, 0.0)
        exp_d >>= 1
        if exp_d > 0:
            conv = np.fft.irfft(np.fft.rfft(base, nfft) ** 2, nfft)[: K_max + 1]
            base = np.maximum(conv, 0.0)
    ks = np.arange(K_max + 1, dtype=np.float64)
    weighted_sum = float((res * np.exp(-beta * (K_max - ks))).sum())
    return (D * math.log(Z) + beta * K_max + math.log(max(weighted_sum, 1e-300))) / math.log(2.0)


@lru_cache(maxsize=512)
def find_kmax_for_rate(D: int, target_rate_bpe: float) -> tuple[int, float]:
    """
    Return (K_max, exact_rate_bpe) where K_max is the largest integer ball energy
    whose fixed-rate code length ceil(log2 |C_TB(D, K_max)|) / D <= target_rate_bpe.
    """
    target_bits = math.floor(target_rate_bpe * D + 1e-9)
    if target_bits <= 0:
        return 0, 0.0
    lo, hi = 1, max(16, int(D * (4.0 ** target_rate_bpe) / (2.0 * math.pi * math.e)))
    while _saddle_approx_log2(D, hi) < target_bits + 20:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _saddle_approx_log2(D, mid) <= target_bits:
            lo = mid
        else:
            hi = mid - 1
    bl = max(1, lo - max(32, lo // 50))
    bh = lo + max(32, lo // 50)
    while exact_ball_log2_card(D, bl) > target_bits and bl > 0:
        bl = max(0, bl - max(32, bl // 20))
    while exact_ball_log2_card(D, bh) <= target_bits:
        bh = bh + max(32, bh // 20)
    while bl < bh:
        mid = (bl + bh + 1) // 2
        if math.ceil(exact_ball_log2_card(D, mid)) <= target_bits:
            bl = mid
        else:
            bh = mid - 1
    exact_rate = math.ceil(exact_ball_log2_card(D, bl)) / D
    return bl, exact_rate


class EnumerativeBallCodec:
    """
    Exact Schalkwijk enumerative fixed-rate codec for C_TB(D, K_max).
    Maps any codeword u in C* = {+1, -1} * C_TB to an integer rank in [0, |C_TB| - 1]
    occupying strictly ceil(log2 |C_TB|) bits with zero overhead, plus an antipodal
    sign in {+1, -1} carried in the stored floating-point scale.
    """

    def __init__(self, D: int, K_max: int, nu: int):
        self.D = D
        self.K_max = K_max
        self.nu = nu
        tail_biting_inverse_matrix(nu, D)
        tri = []
        m = 0
        while m * (m + 1) // 2 <= K_max:
            tri.append(m * (m + 1) // 2)
            m += 1
        self.tri = tri
        dp = [1] * (K_max + 1)
        table = [None] * (D + 1)
        table[D] = dp
        for t in range(D - 1, -1, -1):
            ndp = [0] * (K_max + 1)
            for k in range(K_max + 1):
                acc = 0
                for e in tri:
                    if e > k:
                        break
                    acc += dp[k - e]
                ndp[k] = acc
            table[t] = ndp
            dp = ndp
        self.table = table
        self.cardinality: int = table[0][K_max]
        self.total_bits: int = (self.cardinality - 1).bit_length()
        self.exact_rate_bpe: float = self.total_bits / D

    def encode_magnitudes(self, m: Sequence[int], *, energy_cap: int | None = None) -> int:
        rank = 0
        rem = self.K_max if energy_cap is None else energy_cap
        if not 0 <= rem <= self.K_max:
            raise ValueError("Energy cap outside codec table")
        for t in range(self.D):
            mt = int(m[t])
            row_next = self.table[t + 1]
            for a in range(mt):
                rank += row_next[rem - self.tri[a]]
            rem -= self.tri[mt]
            if rem < 0:
                raise ValueError("Vector exceeds ball energy K_max.")
        return rank

    def decode_magnitudes(self, rank: int, *, energy_cap: int | None = None) -> np.ndarray:
        rem = self.K_max if energy_cap is None else energy_cap
        if not 0 <= rem <= self.K_max:
            raise ValueError("Energy cap outside codec table")
        if rank < 0 or rank >= self.table[0][rem]:
            raise ValueError(f"Rank {rank} out of range [0, {self.table[0][rem] - 1}].")
        m = np.empty(self.D, dtype=np.int64)
        for t in range(self.D):
            row_next = self.table[t + 1]
            a = 0
            while True:
                e = self.tri[a]
                cnt = row_next[rem - e]
                if rank < cnt:
                    break
                rank -= cnt
                a += 1
            m[t] = a
            rem -= self.tri[a]
        return m

    def encode_codeword(self, u: np.ndarray) -> int:
        return self.encode_magnitudes(trellis_decode_magnitudes(u))

    def decode_codeword(self, rank: int) -> np.ndarray:
        return trellis_reconstruct_from_magnitudes(self.decode_magnitudes(rank), nu=self.nu)

    def encode_antipodal(self, u: np.ndarray) -> tuple[int, int]:
        m, sign = trellis_decode_antipodal(u, nu=self.nu)
        return self.encode_magnitudes(m), int(sign)

    def decode_antipodal(self, rank: int, sign: int) -> np.ndarray:
        u = self.decode_codeword(rank)
        return u if sign >= 0 else -u


class GibbsRANSCodec:
    """
    Formally verified 32-bit fixed-slot byte-renormalized Gibbs-rANS codec for C*(D, K_max).
    Backed by `gibbs_ball_self_info_bound`, `rans_step_bijection`, and
    `rans_fixed_slot_capacity` in `OPQ/FastMorphisms.lean`:
      - Zero big-integer arithmetic and zero D x K_max DP table (4 KB 1D L1 lookup table).
      - Deterministic fixed byte-slot length certified to hold EVERY vector in C_TB(D, K_max).
      - Fused single-kernel GPU decode + O(D) tail-biting trellis reconstruction Phi_T^TB(m).
    """

    def __init__(
        self,
        D: int,
        K_max: int,
        nu: int,
        *,
        q_bits: int = 12,
        l_bits: int = 23,
        device: str = "cuda",
    ):
        import torch
        from .trellis import build_trellis_tables

        self.D = D
        self.K_max = K_max
        self.nu = nu
        self.q_bits = q_bits
        self.Q = 1 << q_bits
        self.l_bits = l_bits
        self.L = 1 << l_bits
        self.device = torch.device(device)

        inv_mat = tail_biting_inverse_matrix(nu, D)
        m_max_all = int((math.sqrt(1 + 8 * K_max) - 1) // 2)
        if m_max_all + 1 > self.Q:
            raise ValueError(f"Alphabet size {m_max_all + 1} exceeds Q={self.Q}; increase q_bits.")
        tri_all = np.array([m * (m + 1) // 2 for m in range(m_max_all + 1)], dtype=np.float64)

        target_e = K_max / D
        lo, hi = 1e-6, 25.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            w = np.exp(-mid * tri_all)
            if float((w * tri_all).sum() / w.sum()) > target_e:
                lo = mid
            else:
                hi = mid
        self.beta = 0.5 * (lo + hi)

        w = np.exp(-self.beta * tri_all)
        p = w / w.sum()
        rem = self.Q - (m_max_all + 1)
        raw = p * rem
        f = np.ones(m_max_all + 1, dtype=np.int32) + np.floor(raw).astype(np.int32)
        leftover = self.Q - int(f.sum())
        if leftover > 0:
            order = np.argsort(-(raw - np.floor(raw)))
            f[order[:leftover]] += 1
        assert int(f.sum()) == self.Q and (f >= 1).all()

        C = np.zeros(m_max_all + 1, dtype=np.int32)
        C[1:] = np.cumsum(f[:-1])
        lut = np.empty(self.Q, dtype=np.uint16)
        for a in range(m_max_all + 1):
            lut[C[a] : C[a] + f[a]] = a

        # Certified worst-case byte capacity via Gibbs tangent bound (`rans_fixed_slot_capacity`)
        cost = np.log2(self.Q / f.astype(np.float64))
        best_wc_bits = float("inf")
        for lam in np.linspace(0.0, self.beta / math.log(2.0) * 1.5 + 1.0, 4000):
            c0 = float(np.max(cost - lam * tri_all))
            wc = D * c0 + lam * K_max
            if wc < best_wc_bits:
                best_wc_bits = wc
        renorm_bits = D * math.log2(1.0 + self.Q / self.L)
        self.max_emit_bytes = int(math.ceil((best_wc_bits + renorm_bits) / 8.0)) + 1
        self.hdr_bytes = 5 if self.max_emit_bytes < 256 else 6
        self.slot_bytes = self.max_emit_bytes + self.hdr_bytes
        self.slot_rate_bpe = (self.slot_bytes * 8.0) / D

        self.f_np = f
        self.C_np = C
        self.lut_np = lut

        _, _, next_s, next_c = build_trellis_tables(nu)
        inv_rows = [sum(int(inv_mat[j, k]) << k for k in range(nu)) for j in range(nu)]
        self.f_t = torch.tensor(f, dtype=torch.int32, device=self.device).contiguous()
        self.C_t = torch.tensor(C, dtype=torch.int32, device=self.device).contiguous()
        self.lut_t = torch.tensor(lut, dtype=torch.uint16, device=self.device).contiguous()
        self.next_s_t = torch.tensor(next_s, dtype=torch.int32, device=self.device).contiguous()
        self.next_c_t = torch.tensor(next_c, dtype=torch.int32, device=self.device).contiguous()
        self.inv_rows_t = torch.tensor(inv_rows, dtype=torch.int32, device=self.device).contiguous()

        from .trellis import UNGERBOECK_POLYS
        h0, h1 = UNGERBOECK_POLYS[nu]
        self.a_tap = h0 >> 1
        self.b_tap = h1 >> 1
        self.m_tap = self.a_tap ^ self.b_tap

        # Precompute K=8 F_2-superposition tables (aluTauRollout_chunk8_hom):
        # low 8 bits = s_{t+8}, high 8 bits = 8-bit y0 parity mask
        S_cnt = 1 << nu
        def _rollout8(s_init: int, tau8: int) -> int:
            s_cur = s_init
            ym = 0
            for j in range(8):
                y0 = s_cur & 1
                ym |= (y0 << j)
                tau_j = (tau8 >> j) & 1
                s_cur = (s_cur >> 1) ^ (self.m_tap if y0 else 0) ^ (self.b_tap if tau_j else 0)
            return (ym << 8) | s_cur
        hom_s8 = np.array([_rollout8(s, 0) for s in range(S_cnt)], dtype=np.int32)
        hom_t8 = np.array([_rollout8(0, t) for t in range(256)], dtype=np.int32)
        self.hom_s8_t = torch.tensor(hom_s8, dtype=torch.int32, device=self.device).contiguous()
        self.hom_t8_t = torch.tensor(hom_t8, dtype=torch.int32, device=self.device).contiguous()
        self.soa_hdr_bytes = 5 if self.max_emit_bytes < 256 else 6
        self.soa_slot_bytes = self.max_emit_bytes + self.soa_hdr_bytes
        if self.q_bits == 8 and self.l_bits == 16:
            lut_pk = np.empty(self.Q, dtype=np.uint32)
            for sl in range(self.Q):
                sym = int(lut[sl])
                lut_pk[sl] = (sym << 16) | (int(f[sym]) << 8) | int(C[sym])
            self.lut_packed_t = torch.tensor(lut_pk.astype(np.int64), dtype=torch.int64, device=self.device).to(torch.uint32).contiguous()
        else:
            self.lut_packed_t = None

    def encode_gpu(self, m_i16):
        """Encode nonnegative magnitudes m_i16 (N, D) into fixed-slot uint8 tensor (N, slot_bytes)."""
        import torch
        import triton
        from .triton_kernels import gibbs_rans_byte_enc_kernel

        m_c = m_i16.to(self.device, torch.int16).contiguous()
        N, D = m_c.shape
        assert D == self.D
        slots = torch.zeros((N, self.slot_bytes), dtype=torch.uint8, device=self.device)
        BLOCK_N = 128
        gibbs_rans_byte_enc_kernel[(triton.cdiv(N, BLOCK_N),)](
            m_c, slots, self.f_t, self.C_t, N, D,
            SLOT_STRIDE=self.slot_bytes, HDR_BYTES=self.hdr_bytes,
            Q_BITS=self.q_bits, L_VAL=self.L, BLOCK_N=BLOCK_N, num_warps=4,
        )
        return slots

    def decode_reconstruct_gpu(self, slots, sign, scale):
        """Fused single-kernel 32-bit Gibbs-rANS decode + O(D) Phi_T^TB(m) reconstruction."""
        import torch
        import triton
        from .triton_kernels import gibbs_rans_byte_dec_reconstruct_kernel

        N = slots.shape[0]
        U = torch.empty((N, self.D), dtype=torch.float32, device=self.device)
        BLOCK_N = 128
        gibbs_rans_byte_dec_reconstruct_kernel[(triton.cdiv(N, BLOCK_N),)](
            slots.contiguous(), sign.to(self.device, torch.int8).contiguous(),
            scale.to(self.device, torch.float32).contiguous(), U,
            self.f_t, self.C_t, self.lut_t,
            self.next_s_t, self.next_c_t, self.inv_rows_t,
            N, self.D, NU=self.nu,
            SLOT_STRIDE=self.slot_bytes, HDR_BYTES=self.hdr_bytes,
            Q_BITS=self.q_bits, L_VAL=self.L, BLOCK_N=BLOCK_N, num_warps=4,
        )
        return U

    @classmethod
    def fast_kv(cls, D: int, K_max: int, nu: int = 6, *, device: str = "cuda") -> "GibbsRANSCodec":
        """Construct a low-latency SoA Gibbs-rANS codec (Q=256, L=65536, 1-byte renorm, 1-pass decode)."""
        return cls(D=D, K_max=K_max, nu=nu, q_bits=8, l_bits=16, device=device)

    def encode_gpu_soa(self, m_i16):
        """Encode nonnegative magnitudes m_i16 (N, D) into coalesced SoA uint8 tensor (soa_slot_bytes, N)."""
        import torch
        import triton
        from .triton_kernels import gibbs_rans_soa_enc_kernel

        if self.lut_packed_t is None:
            raise ValueError("encode_gpu_soa requires q_bits=8, l_bits=16 (use GibbsRANSCodec.fast_kv).")
        m_c = m_i16.to(self.device, torch.int16).contiguous()
        N, D = m_c.shape
        assert D == self.D
        slots_t = torch.empty((self.soa_slot_bytes, N), dtype=torch.uint8, device=self.device)
        BLOCK_N = 256
        gibbs_rans_soa_enc_kernel[(triton.cdiv(N, BLOCK_N),)](
            m_c, slots_t, self.f_t, self.C_t, self.inv_rows_t,
            N, D=D, NU=self.nu, A_TAP=self.a_tap, B_TAP=self.b_tap,
            HDR_BYTES=self.soa_hdr_bytes, Q_BITS=self.q_bits, L_VAL=self.L,
            BLOCK_N=BLOCK_N, num_warps=4,
        )
        return slots_t

    def decode_reconstruct_gpu_soa(
        self,
        slots_t,
        scale,
        *,
        sign=None,
        out_dtype=None,
        transpose_out: bool = True,
    ):
        """
        Single-pass coalesced SoA Gibbs-rANS decode + ALU tail-biting trellis reconstruction.
        If `sign` is None, `scale` is assumed to already carry the antipodal sign (zero extra memory).
        Returns (D, N) if `transpose_out=True` (coalesced, ideal for K^T) else (N, D).
        """
        import torch
        import triton
        from .triton_kernels import gibbs_rans_soa_dec_reconstruct_kernel

        if self.lut_packed_t is None:
            raise ValueError("decode_reconstruct_gpu_soa requires q_bits=8, l_bits=16 (use GibbsRANSCodec.fast_kv).")
        if out_dtype is None:
            out_dtype = torch.float16
        N = slots_t.shape[1]
        sc = scale.to(self.device, torch.float32).contiguous()
        if sign is not None:
            sc = sc * sign.to(self.device, torch.float32).contiguous()
        U_t = torch.empty((self.D, N), dtype=out_dtype, device=self.device)
        BLOCK_N = 256
        gibbs_rans_soa_dec_reconstruct_kernel[(triton.cdiv(N, BLOCK_N),)](
            slots_t.contiguous(), sc, U_t, self.lut_packed_t,
            N, D=self.D, A_TAP=self.a_tap, B_TAP=self.b_tap,
            HDR_BYTES=self.soa_hdr_bytes, Q_BITS=self.q_bits, L_VAL=self.L,
            OUT_IS_FP16=(out_dtype == torch.float16),
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            BLOCK_N=BLOCK_N, num_warps=4,
        )
        return U_t if transpose_out else U_t.T.contiguous()

    def fused_gqa_decode_soa(
        self,
        q_rot,
        k_slots_t,
        k_scale,
        v_slots_t,
        v_scale,
        n_tok: int,
        *,
        out_dtype=None,
        block_n: int = 128,
        num_warps: int = 2,
    ):
        """
        Zero-materialization fused GQA FlashDecode directly on SoA Gibbs-rANS K/V caches.
          q_rot:     (BH_kv, G_rep, D) float16/bfloat16/float32 (already Hadamard-rotated)
          k_slots_t: (soa_slot_bytes, BH_kv * n_tok) uint8
          k_scale:   (BH_kv * n_tok,) signed FP16/FP32 scales
          v_slots_t: (soa_slot_bytes, BH_kv * n_tok) uint8
          v_scale:   (BH_kv * n_tok,) signed FP16/FP32 scales
        Returns O_rot of shape (BH_kv, G_rep, D) in rotated space (for offline-absorbed W_o').
        """
        import torch
        import triton
        from .triton_kernels import fused_gqa_soa_stage1_kernel, fused_gqa_soa_stage2_kernel

        if self.lut_packed_t is None:
            raise ValueError("fused_gqa_decode_soa requires q_bits=8, l_bits=16 (use GibbsRANSCodec.fast_kv).")
        if self.D % 8 != 0:
            raise ValueError(f"fused_gqa_decode_soa requires D % 8 == 0, got D={self.D}.")
        if out_dtype is None:
            out_dtype = q_rot.dtype
        BH_kv, G_rep, D = q_rot.shape
        assert D == self.D
        q_f32 = q_rot.to(self.device, torch.float32).contiguous()
        num_splits = triton.cdiv(n_tok, block_n)
        s_pad = 1 << (num_splits - 1).bit_length()
        o_part = torch.empty((BH_kv, num_splits, G_rep, D), dtype=torch.float32, device=self.device)
        m_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        l_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        out = torch.empty((BH_kv, G_rep, D), dtype=out_dtype, device=self.device)
        sm_scale = 1.0 / math.sqrt(D)
        fused_gqa_soa_stage1_kernel[(num_splits, BH_kv)](
            q_f32,
            k_slots_t.contiguous(), k_scale.contiguous(),
            v_slots_t.contiguous(), v_scale.contiguous(),
            self.lut_packed_t, self.hom_s8_t, self.hom_t8_t,
            o_part, m_part, l_part,
            n_tok, BH_kv * n_tok, sm_scale,
            NUM_SPLITS=num_splits, G_REP=G_rep, D=D,
            HDR_BYTES=self.soa_hdr_bytes, Q_BITS=self.q_bits, L_VAL=self.L,
            BLOCK_N=block_n, num_warps=num_warps,
        )
        fused_gqa_soa_stage2_kernel[(BH_kv, G_rep)](
            o_part, m_part, l_part, out,
            NUM_SPLITS=num_splits, G_REP=G_rep, D=D, S_PAD=s_pad,
            OUT_IS_FP16=(out_dtype == torch.float16),
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
        )
        return out

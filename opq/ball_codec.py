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

    def encode_magnitudes(self, m: Sequence[int]) -> int:
        rank = 0
        rem = self.K_max
        for t in range(self.D):
            mt = int(m[t])
            row_next = self.table[t + 1]
            for a in range(mt):
                rank += row_next[rem - self.tri[a]]
            rem -= self.tri[mt]
            if rem < 0:
                raise ValueError("Vector exceeds ball energy K_max.")
        return rank

    def decode_magnitudes(self, rank: int) -> np.ndarray:
        if rank < 0 or rank >= self.cardinality:
            raise ValueError(f"Rank {rank} out of range [0, {self.cardinality - 1}].")
        m = np.empty(self.D, dtype=np.int64)
        rem = self.K_max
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

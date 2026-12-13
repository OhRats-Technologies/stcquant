"""
Spherically-Shaped Conformal Trellis-Coded Quantization (SS-TCQ)
================================================================
Zero-LUT, zero-calibration, continuous-rate vector quantizer on the canonical
antipodal tail-biting Euclidean ball codebook:

    C*(D, K_max) = {+1, -1} * C_TB(D, K_max),
    C_TB(D, K_max) = { u in T_TB : ||u||_2^2 <= (D + 8 K_max) / 4 }.

All algebraic bijections, F_2 invertibility across D in {2^k, 3 * 2^k}, antipodal
disjointness C_TB cap (-C_TB) = empty, coset-reversal duality, and the continuous
(1 + tol_delta)-certified Dual-Split Pareto pruning theorems are machine-checked
in `OPQ/LatticePacking.lean` and `OPQ/TailBiting.lean`.

Core design (zero boolean mode switches, zero heuristic radius constants):
  * Half-integer Ungerboeck cosets 4*Z + {0.5, 1.5, 2.5, 3.5} (odd integers v = 2u).
  * Full-rank F_2 tail-biting trellises for nu in {4, 6, 8} (both 1 + M and
    1 + M + M^2 are units over F_2, certifying unique closed-loop bijections
    Phi_T^TB : Z_{>=0}^D <-> T_TB for every D = 2^k and D = 3 * 2^k).
  * Dimension-generic fused Dual-Split Triton kernels (S = 16, 64, compiled once
    per S for all D) plus exact Dual-Split PyTorch engine (arbitrary nu / CPU),
    parameterized solely by the continuous certified optimality tolerance
    `tol_delta >= 0.0` (`0.0` = provably globally exact; `float("inf")` skips Stage 2b).
  * Pure Theorem-2 boundary bisection on [0, sqrt((D + 8 K_max) / 4) / ||y||_2]
    with independent antipodal sign brackets and exact Schalkwijk enumerative
    bitstream coding (`EnumerativeBallCodec`).
"""
from __future__ import annotations

import importlib.util
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .core import apply_inverse_transform, apply_scale_invariant, apply_transform

try:
    import triton
    import triton.language as tl  # noqa: F401

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


# Rate-1/2 systematic feedback trellis polynomials (octal), as (h0, h1) with
# tap masks a = (h0 >> 1), b = (h1 >> 1) in build_trellis_tables.
# Every deployed entry nu in {4, 6, 8} satisfies IsUnit(1 + M) and IsUnit(1 + M + M^2)
# over F_2 (certified in OPQ/TailBiting.lean), guaranteeing exact tail-biting
# bijections at every D = 2^k and D = 3 * 2^k:
#   - nu=4: (a=11, b=7)  -> (0o27, 0o16)  full-rank searched taps (beats Ungerboeck 0o23/0o04)
#   - nu=6: (a=33, b=10) -> (0o103, 0o24) Ungerboeck polynomial (already full-rank)
#   - nu=8: (a=161, b=26)-> (0o503, 0o64) packing-searched taps (full-rank)
UNGERBOECK_POLYS: dict[int, tuple[int, int]] = {
    2: (0o5, 0o2),
    4: (0o27, 0o16),
    6: (0o103, 0o24),
    8: (0o503, 0o64),
}


@lru_cache(maxsize=8)
def build_trellis_tables(nu: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (prev_s, prev_c, next_s, next_c) tables for an S = 2^nu Ungerboeck trellis."""
    if nu not in UNGERBOECK_POLYS:
        raise ValueError(f"Unsupported trellis memory nu={nu}; expected one of {sorted(UNGERBOECK_POLYS)}.")
    h0, h1 = UNGERBOECK_POLYS[nu]
    S = 1 << nu
    next_s = np.zeros((S, 2), dtype=np.int32)
    next_c = np.zeros((S, 2), dtype=np.int32)
    prev_lists: list[list[tuple[int, int]]] = [[] for _ in range(S)]
    for s in range(S):
        y0 = s & 1
        for b in (0, 1):
            ns = (s >> 1) ^ (y0 * (h0 >> 1)) ^ (b * (h1 >> 1))
            c = (b << 1) | y0
            next_s[s, b] = ns
            next_c[s, b] = c
            prev_lists[ns].append((s, c))
    assert all(len(lst) == 2 for lst in prev_lists)
    prev_s = np.array([[lst[0][0], lst[1][0]] for lst in prev_lists], dtype=np.int32)
    prev_c = np.array([[lst[0][1], lst[1][1]] for lst in prev_lists], dtype=np.int32)
    return prev_s, prev_c, next_s, next_c


def _gf2_matpow(mat: np.ndarray, power: int) -> np.ndarray:
    n = mat.shape[0]
    res = np.eye(n, dtype=np.int64)
    base = mat.copy() & 1
    p = power
    while p > 0:
        if p & 1:
            res = (res @ base) & 1
        base = (base @ base) & 1
        p >>= 1
    return res


def _gf2_inv(mat: np.ndarray) -> np.ndarray:
    n = mat.shape[0]
    aug = np.hstack([mat.copy() & 1, np.eye(n, dtype=np.int64)])
    for col in range(n):
        piv = None
        for row in range(col, n):
            if aug[row, col]:
                piv = row
                break
        if piv is None:
            raise ValueError("Matrix (I + M^D) is singular over F_2; tail-biting bijection does not exist.")
        aug[[col, piv]] = aug[[piv, col]]
        for row in range(n):
            if row != col and aug[row, col]:
                aug[row] ^= aug[col]
    return aug[:, n:]


@lru_cache(maxsize=64)
def tail_biting_inverse_matrix(nu: int, D: int) -> np.ndarray:
    """Return (I + M^D)^(-1) over F_2 for the magnitude-driven affine state matrix M."""
    if nu not in UNGERBOECK_POLYS:
        raise ValueError(f"Unsupported trellis memory nu={nu}; expected one of {sorted(UNGERBOECK_POLYS)}.")
    h0, h1 = UNGERBOECK_POLYS[nu]
    ab = (h0 >> 1) ^ (h1 >> 1)
    M = np.zeros((nu, nu), dtype=np.int64)
    for j in range(nu):
        e = 1 << j
        ns = (e >> 1) ^ ((e & 1) * ab)
        for i in range(nu):
            M[i, j] = (ns >> i) & 1
    ImMD = (np.eye(nu, dtype=np.int64) ^ _gf2_matpow(M, D)) & 1
    return _gf2_inv(ImMD)


# ==============================================================================
# 1. Exact Triangular-Energy Ball Cardinality & Rate-to-K_max Mapping
# ==============================================================================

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
    """
    Exact log2 |{ m in Z_{>=0}^D : sum_t m_t (m_t + 1) / 2 <= K_max }| via
    exponentially tilted saddle-point polynomial exponentiation (exact to <1e-10 bits;
    verified bit-for-bit against arbitrary-precision integer DP).
    """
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


# ==============================================================================
# 2. Exact Canonical Tail-Biting Bijection & Enumerative Fixed-Rate Bitstream Codec
# ==============================================================================

def trellis_decode_magnitudes(u: np.ndarray) -> np.ndarray:
    """Exact left-inverse Phi_T^{-1}(u) = (|2 u| - 1) / 2 in Z_{>=0}^D (sign-invariant)."""
    v = np.rint(2.0 * u).astype(np.int64)
    return (np.abs(v) - 1) // 2


def trellis_reconstruct_from_magnitudes(m: np.ndarray, nu: int) -> np.ndarray:
    """
    Exact canonical tail-biting forward bijection Phi_T^TB(m) in (Z + 1/2)^D
    with unique closed-loop initial state s_0 = (I + M^D)^(-1) s_zero(m).
    """
    _, _, next_s, next_c = build_trellis_tables(nu)
    m_arr = np.asarray(m, dtype=np.int64)
    orig_shape = m_arr.shape
    M_in = m_arr.reshape(-1, orig_shape[-1])
    N, D = M_in.shape
    inv_ImMD = tail_biting_inverse_matrix(nu, D)
    out = np.empty((N, D), dtype=np.float32)
    for i in range(N):
        s_z = 0
        for t in range(D):
            v_abs = 2 * int(M_in[i, t]) + 1
            tau = 0 if (v_abs & 7) in (1, 7) else 1
            s_z = int(next_s[s_z, (s_z & 1) ^ tau])
        sz_vec = np.array([(s_z >> j) & 1 for j in range(nu)], dtype=np.int64)
        s0_vec = (inv_ImMD @ sz_vec) & 1
        s = sum(int(s0_vec[j]) << j for j in range(nu))
        for t in range(D):
            v_abs = 2 * int(M_in[i, t]) + 1
            y0 = s & 1
            is_type_a = (v_abs & 7) in (1, 7)
            b = (0 if is_type_a else 1) if (y0 == 0) else (1 if is_type_a else 0)
            c = int(next_c[s, b])
            tmod = 2 * c + 1
            v = v_abs if ((v_abs & 7) == tmod) else -v_abs
            out[i, t] = 0.5 * v
            s = int(next_s[s, b])
    return out.reshape(orig_shape)


def trellis_decode_antipodal(u: np.ndarray, nu: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact inverse on C* = {+1, -1} * C_TB:
    returns (m, sign) where sign in {+1, -1} (absorbed into stored FP scale) and
    sign * Phi_T^TB(m) == u identically.
    """
    u_arr = np.asarray(u, dtype=np.float32)
    orig_shape = u_arr.shape
    U = u_arr.reshape(-1, orig_shape[-1])
    m = trellis_decode_magnitudes(U)
    u_pos = trellis_reconstruct_from_magnitudes(m, nu=nu)
    is_pos = np.all(U == u_pos, axis=-1)
    is_neg = np.all(U == -u_pos, axis=-1)
    if not np.all(is_pos | is_neg):
        raise ValueError("Input codeword does not lie in C* = {+1, -1} * C_TB.")
    signs = np.where(is_pos, 1, -1).astype(np.int8)
    return m.reshape(orig_shape), signs.reshape(orig_shape[:-1])


class EnumerativeBallCodec:
    """
    Exact Schalkwijk enumerative fixed-rate codec for the canonical triangular-energy
    ball C_TB(D, K_max) = { m in Z_{>=0}^D : sum_t tri(m_t) <= K_max }.
    Encodes any valid codeword u in C* = {+1, -1} * C_TB into an exact integer rank
    in [0, |C_TB|-1] occupying strictly ceil(log2 |C_TB|) bits with zero overhead,
    plus an antipodal sign in {+1, -1} carried in the stored floating-point scale.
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


# ==============================================================================
# 3. Dimension-Generic Fused Dual-Split Triton Kernels (S = 16, 64)
# ==============================================================================

_TRITON_TB_CACHE: dict[int, tuple[object, object, object]] = {}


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


def _get_triton_tb_kernels(nu: int):
    """
    Generate and cache dimension-generic (runtime D, M) Dual-Split Triton kernels
    for S = 16 (nu=4) and S = 64 (nu=6). Compiles once per S for all dimensions D.
    """
    if nu in _TRITON_TB_CACHE:
        return _TRITON_TB_CACHE[nu]
    if not _HAS_TRITON or nu not in (4, 6):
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
    _TRITON_TB_CACHE[nu] = kerns
    return kerns


# ==============================================================================
# 4. Unified Zero-LUT Spherically-Shaped Conformal TCQ Quantizer
# ==============================================================================

def _cosine_sq_score(y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    dot = (y * u).sum(dim=-1)
    un2 = (u * u).sum(dim=-1).clamp(min=1e-30)
    return (dot * dot) / un2


class SSTCQQuantizer:
    """
    Unified Platonic SS-TCQ quantizer on the canonical codebook C* = {+1, -1} * C_TB:
      1. Optional Conformal Symmetry transform (`apply_transform` / `apply_inverse_transform`)
      2. Dimension-generic Dual-Split Viterbi (`S = 2^nu`, Triton for S=16/64,
         exact Dual-Split PyTorch engine for arbitrary nu / CPU), parameterized solely
         by the continuous certified optimality tolerance `tol_delta >= 0.0`
      3. Pure Theorem-2 boundary bisection on [0, sqrt((D + 8 K_max) / 4) / ||y||_2]
         with independent antipodal brackets
      4. Exact rational conformal scaling `s*(mu)` (`optimal_scale_rational`)
    """

    def __init__(
        self,
        nu: int,
        device: torch.device | str = "cuda",
        *,
        tol_delta: float = 0.0,
    ):
        if tol_delta < 0.0 or math.isnan(tol_delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {tol_delta}.")
        self.nu = nu
        self.S = 1 << nu
        self.tol_delta = float(tol_delta)
        self.device = torch.device(device)
        prev_s, prev_c, next_s, next_c = build_trellis_tables(nu)
        self.prev_s_i32 = torch.tensor(prev_s, dtype=torch.int32, device=self.device).contiguous()
        self.prev_c_i32 = torch.tensor(prev_c, dtype=torch.int32, device=self.device).contiguous()
        self.next_s_i32 = torch.tensor(next_s, dtype=torch.int32, device=self.device).contiguous()
        self.next_c_i32 = torch.tensor(next_c, dtype=torch.int32, device=self.device).contiguous()
        self.prev_s_i64 = self.prev_s_i32.long()
        self.prev_c_i64 = self.prev_c_i32.long()
        self.next_s_i64 = self.next_s_i32.long()
        self.next_c_i64 = self.next_c_i32.long()
        self.offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=self.device).view(1, 1, 4)
        self._triton_tb = _get_triton_tb_kernels(nu) if self.device.type == "cuda" else None

    @torch.no_grad()
    def _split_pass_triton(
        self, Z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._triton_tb is not None
        k_split, _, _ = self._triton_tb
        N, D = Z.shape
        M = D // 2
        S = self.S
        use_hi = S > 32
        BLOCK_N = 64

        L = torch.empty((N, S), dtype=torch.float32, device=Z.device)
        U = torch.empty_like(Z)
        K = torch.empty(N, dtype=torch.int64, device=Z.device)
        DONE = torch.empty(N, dtype=torch.int8, device=Z.device)
        SSTAR = torch.empty(N, dtype=torch.int32, device=Z.device)
        FM = torch.empty((N, S), dtype=torch.float32, device=Z.device)
        PHI = torch.empty((N, S), dtype=torch.float32, device=Z.device)
        B1 = torch.empty((N, S), dtype=torch.float32, device=Z.device)
        BP1_lo = torch.empty((N, M), dtype=torch.uint32, device=Z.device)
        BP2_lo = torch.empty((N, D - M), dtype=torch.uint32, device=Z.device)
        BP1_hi = torch.empty((N, M) if use_hi else (1,), dtype=torch.uint32, device=Z.device)
        BP2_hi = torch.empty((N, D - M) if use_hi else (1,), dtype=torch.uint32, device=Z.device)

        k_split[(triton.cdiv(N, BLOCK_N),)](
            Z, L, U, K, DONE, SSTAR,
            FM, PHI, B1, BP1_lo, BP1_hi, BP2_lo, BP2_hi,
            self.prev_s_i32, self.prev_c_i32, self.next_s_i32, self.next_c_i32,
            N, D, M, Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )
        return L, U, K, DONE == 1, SSTAR

    @torch.no_grad()
    def _eval_cost_triton(self, Z: torch.Tensor, src_idx: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        assert self._triton_tb is not None
        _, k_cost, _ = self._triton_tb
        n_items = int(src_idx.numel())
        out = torch.empty(n_items, dtype=torch.float32, device=Z.device)
        BLOCK_N = 64
        k_cost[(triton.cdiv(n_items, BLOCK_N),)](
            Z, src_idx.to(torch.int32).contiguous(), s0.to(torch.int32).contiguous(), out,
            n_items, Z.shape[1], Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )
        return out

    @torch.no_grad()
    def _trace_triton(
        self,
        Z: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        s0: torch.Tensor,
        flip: torch.Tensor,
        U: torch.Tensor,
        K: torch.Tensor,
    ) -> None:
        assert self._triton_tb is not None
        _, _, k_trace = self._triton_tb
        n_items = int(src_idx.numel())
        D = Z.shape[1]
        use_hi = self.S > 32
        BLOCK_N = 64
        BP_lo = torch.empty((n_items, D), dtype=torch.uint32, device=Z.device)
        BP_hi = torch.empty((n_items, D) if use_hi else (1,), dtype=torch.uint32, device=Z.device)
        k_trace[(triton.cdiv(n_items, BLOCK_N),)](
            Z,
            src_idx.to(torch.int32).contiguous(),
            dst_idx.to(torch.int32).contiguous(),
            s0.to(torch.int32).contiguous(),
            flip.to(torch.int8).contiguous(),
            U, K, BP_lo, BP_hi,
            self.prev_s_i32, self.prev_c_i32,
            n_items, D, Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )

    @torch.no_grad()
    def _split_pass_torch(
        self, Z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, D = Z.shape
        S = self.S
        M = D // 2
        ps, pc = self.prev_s_i64, self.prev_c_i64
        ns, nc = self.next_s_i64, self.next_c_i64
        dev = Z.device

        u_near = 4.0 * torch.floor((Z.unsqueeze(-1) - self.offsets) * 0.25 + 0.5) + self.offsets
        d = (Z.unsqueeze(-1) - u_near) ** 2

        Fm = torch.zeros((N, S), dtype=torch.float32, device=dev)
        for t in range(M):
            Fm = (Fm[:, ps] + d[:, t][:, pc]).min(dim=2).values
        Bm = torch.zeros((N, S), dtype=torch.float32, device=dev)
        for t in range(D - 1, M - 1, -1):
            Bm = (Bm[:, ns] + d[:, t][:, nc]).min(dim=2).values
        phi = 0.5 * (Bm - Fm)

        B1 = phi.clone()
        bp1 = torch.empty((M, N, S), dtype=torch.uint8, device=dev)
        for t in range(M - 1, -1, -1):
            B1, ch = (B1[:, ns] + d[:, t][:, nc]).min(dim=2)
            bp1[t] = ch.to(torch.uint8)
        F2 = -phi.clone()
        bp2 = torch.empty((D - M, N, S), dtype=torch.uint8, device=dev)
        for t in range(M, D):
            F2, ch = (F2[:, ps] + d[:, t][:, pc]).min(dim=2)
            bp2[t - M] = ch.to(torch.uint8)

        L = B1 + F2
        _, sstar = L.min(dim=1)
        ar = torch.arange(N, device=dev)
        U = torch.empty((N, D), dtype=torch.float32, device=dev)
        cur1 = sstar.clone()
        for t in range(M):
            b = bp1[t, ar, cur1].long()
            U[:, t] = u_near[ar, t, nc[cur1, b]]
            cur1 = ns[cur1, b]
        cur2 = sstar.clone()
        for t in range(D - 1, M - 1, -1):
            b = bp2[t - M, ar, cur2].long()
            U[:, t] = u_near[ar, t, pc[cur2, b]]
            cur2 = ps[cur2, b]
        done = cur1 == cur2
        v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
        K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        return L, U, K, done, sstar.to(torch.int32), u_near, d

    @torch.no_grad()
    def _eval_cost_torch(self, d: torch.Tensor, src_idx: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        n_items = int(src_idx.numel())
        D = d.shape[1]
        S = self.S
        ps, pc = self.prev_s_i64, self.prev_c_i64
        dev = d.device
        out = torch.empty(n_items, dtype=torch.float32, device=dev)
        blk = 4096
        for st in range(0, n_items, blk):
            en = min(st + blk, n_items)
            nb = en - st
            sl = src_idx[st:en].long()
            s0_b = s0[st:en].long()
            cost = torch.full((nb, S), 1e30, dtype=torch.float32, device=dev)
            cost[torch.arange(nb, device=dev), s0_b] = 0.0
            d_sub = d[sl]
            for t in range(D):
                cost = (cost[:, ps] + d_sub[:, t][:, pc]).min(dim=2).values
            out[st:en] = cost[torch.arange(nb, device=dev), s0_b]
        return out

    @torch.no_grad()
    def _trace_torch(
        self,
        u_near: torch.Tensor,
        d: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        s0: torch.Tensor,
        flip: torch.Tensor,
        U: torch.Tensor,
        K: torch.Tensor,
    ) -> None:
        n_items = int(src_idx.numel())
        D = d.shape[1]
        S = self.S
        ps, pc = self.prev_s_i64, self.prev_c_i64
        dev = d.device
        sl = src_idx.long()
        s0_l = s0.long()
        cost = torch.full((n_items, S), 1e30, dtype=torch.float32, device=dev)
        ar = torch.arange(n_items, device=dev)
        cost[ar, s0_l] = 0.0
        d_sub = d[sl]
        bp = torch.empty((D, n_items, S), dtype=torch.uint8, device=dev)
        for t in range(D):
            cost, ch = (cost[:, ps] + d_sub[:, t][:, pc]).min(dim=2)
            bp[t] = ch.to(torch.uint8)
        cur = s0_l.clone()
        U_tr = torch.empty((n_items, D), dtype=torch.float32, device=dev)
        u_sub = u_near[sl]
        for t in range(D - 1, -1, -1):
            b = bp[t, ar, cur].long()
            U_tr[:, t] = u_sub[ar, t, pc[cur, b]]
            cur = ps[cur, b]
        v_abs = torch.floor(2.0 * U_tr.abs() + 0.5).long()
        K_tr = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        U_tr = torch.where(flip.bool().unsqueeze(-1), -U_tr, U_tr)
        U[dst_idx.long()] = U_tr
        K[dst_idx.long()] = K_tr

    @torch.no_grad()
    def _viterbi_tb_single(self, Z: torch.Tensor, tol_delta: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact / (1 + tol_delta)-certified single-sign tail-biting Viterbi on C_TB."""
        Z = Z.contiguous().float()
        N, D = Z.shape
        S = self.S
        dev = Z.device
        eps_f32 = torch.finfo(torch.float32).eps
        use_triton = self._triton_tb is not None and Z.is_cuda and D >= 2

        if use_triton:
            L, U, K, done, sstar = self._split_pass_triton(Z)
            eval_cost = lambda src, s0: self._eval_cost_triton(Z, src, s0)
            do_trace = lambda src, dst, s0, fl: self._trace_triton(Z, src, dst, s0, fl, U, K)
        else:
            L, U, K, done, sstar, u_near, d_mat = self._split_pass_torch(Z)
            eval_cost = lambda src, s0: self._eval_cost_torch(d_mat, src, s0)
            do_trace = lambda src, dst, s0, fl: self._trace_torch(u_near, d_mat, src, dst, s0, fl, U, K)

        uncert = ~done
        if not uncert.any():
            return U, K

        v_2a = uncert.nonzero(as_tuple=True)[0]
        s0_2a = sstar[v_2a]
        best_cost = eval_cost(v_2a, s0_2a)
        best_s0 = s0_2a.clone()

        if not math.isinf(tol_delta):
            L_u = L[v_2a]
            ar_u = torch.arange(v_2a.numel(), device=dev)
            tol_b = 8.0 * eps_f32 * best_cost.clamp(min=1.0)
            mask_2b = (1.0 + tol_delta) * L_u < (best_cost - tol_b).unsqueeze(1)
            mask_2b[ar_u, s0_2a.long()] = False
            if mask_2b.any():
                u_loc, s_cand = mask_2b.nonzero(as_tuple=True)
                cost_2b = eval_cost(v_2a[u_loc], s_cand)
                min_2b = torch.full((v_2a.numel(),), float("inf"), dtype=torch.float32, device=dev)
                min_2b.scatter_reduce_(0, u_loc, cost_2b, reduce="amin", include_self=True)
                tol_w = 4.0 * eps_f32 * best_cost[u_loc].clamp(min=1.0)
                is_win = (cost_2b <= min_2b[u_loc] + tol_w) & (cost_2b < best_cost[u_loc] - tol_w)
                if is_win.any():
                    wu = u_loc[is_win]
                    best_cost[wu] = cost_2b[is_win]
                    best_s0[wu] = s_cand[is_win].to(torch.int32)

        zeros = torch.zeros(v_2a.numel(), dtype=torch.int8, device=dev)
        do_trace(v_2a, v_2a, best_s0, zeros)
        return U, K

    @torch.no_grad()
    def viterbi(self, Z: torch.Tensor, *, tol_delta: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Joint Antipodal Dual-Split Viterbi on C* = {+1, -1} * C_TB.
        Uses cross-sign global pruning over all 2*S closed loops with provable
        worst-case optimality ratio <= (1 + tol_delta) (0.0 = globally exact).
        """
        Z = Z.contiguous().float()
        N, D = Z.shape
        S = self.S
        tail_biting_inverse_matrix(self.nu, D)
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        if delta < 0.0 or math.isnan(delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {delta}.")

        dev = Z.device
        eps_f32 = torch.finfo(torch.float32).eps
        Z2 = torch.cat([Z, -Z], dim=0).contiguous()
        use_triton = self._triton_tb is not None and Z.is_cuda and D >= 2

        if use_triton:
            L2, U2, K2, done2, sstar2 = self._split_pass_triton(Z2)
            eval_cost = lambda src, s0: self._eval_cost_triton(Z2, src, s0)
        else:
            L2, U2, K2, done2, sstar2, u_near2, d2 = self._split_pass_torch(Z2)
            eval_cost = lambda src, s0: self._eval_cost_torch(d2, src, s0)

        ar = torch.arange(N, device=dev)
        L_pos, L_neg = L2[:N], L2[N:]
        done_pos, done_neg = done2[:N], done2[N:]
        ss_pos, ss_neg = sstar2[:N], sstar2[N:]

        c0_cert = torch.where(done_pos, L_pos[ar, ss_pos.long()], torch.full((N,), float("inf"), device=dev))
        c1_cert = torch.where(done_neg, L_neg[ar, ss_neg.long()], torch.full((N,), float("inf"), device=dev))
        best_cost = torch.minimum(c0_cert, c1_cert)
        best_sgn = torch.where(c1_cert < c0_cert, torch.ones(N, dtype=torch.long, device=dev),
                               torch.zeros(N, dtype=torch.long, device=dev))
        best_s0 = torch.where(c1_cert < c0_cert, ss_neg, ss_pos)
        win_from_k1 = done_pos | done_neg

        L_flat = torch.cat([L_pos, L_neg], dim=1)  # [N, 2*S]
        L_min, k_star = L_flat.min(dim=1)
        sgn_star = k_star // S
        s0_star = (k_star % S).to(torch.int32)
        star_is_done = torch.where(sgn_star == 0, done_pos & (s0_star == ss_pos), done_neg & (s0_star == ss_neg))

        if math.isinf(delta):
            need_2a = ~win_from_k1
        else:
            tol_0 = 8.0 * eps_f32 * best_cost.clamp(min=1.0)
            need_2a = (~star_is_done) & ((1.0 + delta) * L_min < best_cost - tol_0)

        if need_2a.any():
            v_2a = need_2a.nonzero(as_tuple=True)[0]
            src_2a = sgn_star[v_2a] * N + v_2a
            c_2a = eval_cost(src_2a, s0_star[v_2a])
            imp = c_2a < best_cost[v_2a]
            if imp.any():
                vi = v_2a[imp]
                best_cost[vi] = c_2a[imp]
                best_sgn[vi] = sgn_star[vi]
                best_s0[vi] = s0_star[vi]
                win_from_k1[vi] = False

        if not math.isinf(delta):
            tol_b = 8.0 * eps_f32 * best_cost.clamp(min=1.0)
            mask_2b = (1.0 + delta) * L_flat < (best_cost - tol_b).unsqueeze(1)
            if done_pos.any():
                d0 = done_pos.nonzero(as_tuple=True)[0]
                mask_2b[d0, ss_pos[d0].long()] = False
            if done_neg.any():
                d1 = done_neg.nonzero(as_tuple=True)[0]
                mask_2b[d1, S + ss_neg[d1].long()] = False
            if need_2a.any():
                v2a = need_2a.nonzero(as_tuple=True)[0]
                mask_2b[v2a, k_star[v2a]] = False
            if mask_2b.any():
                v_2b, k_2b = mask_2b.nonzero(as_tuple=True)
                sgn_2b = k_2b // S
                s0_2b = (k_2b % S).to(torch.int32)
                c_2b = eval_cost(sgn_2b * N + v_2b, s0_2b)
                min_2b = torch.full((N,), float("inf"), dtype=torch.float32, device=dev)
                min_2b.scatter_reduce_(0, v_2b, c_2b, reduce="amin", include_self=True)
                tol_w = 4.0 * eps_f32 * best_cost[v_2b].clamp(min=1.0)
                is_win = (c_2b <= min_2b[v_2b] + tol_w) & (c_2b < best_cost[v_2b] - tol_w)
                if is_win.any():
                    wv = v_2b[is_win]
                    best_cost[wv] = c_2b[is_win]
                    best_sgn[wv] = sgn_2b[is_win]
                    best_s0[wv] = s0_2b[is_win]
                    win_from_k1[wv] = False

        U = torch.where((best_sgn == 1).unsqueeze(-1), -U2[N:], U2[:N])
        K = torch.where(best_sgn == 1, K2[N:], K2[:N])
        need_trace = ~win_from_k1
        if need_trace.any():
            v_tr = need_trace.nonzero(as_tuple=True)[0]
            sgn_tr = best_sgn[v_tr]
            src_tr = sgn_tr * N + v_tr
            if use_triton:
                self._trace_triton(Z2, src_tr, v_tr, best_s0[v_tr], sgn_tr, U, K)
            else:
                self._trace_torch(u_near2, d2, src_tr, v_tr, best_s0[v_tr], sgn_tr, U, K)
        return U, K

    def _auto_chunk(self, N: int, D: int) -> int:
        """Compute workspace-bounded batch size internally from (D, S) (~256 MiB cap)."""
        use_triton = self._triton_tb is not None and self.device.type == "cuda"
        if use_triton:
            bytes_per_vec = 32 * self.S + (32 if self.S > 32 else 24) * D
        else:
            bytes_per_vec = max(2 * D * self.S + 48 * D, 1)
        return max(1024, min(N, (256 * 1024 * 1024) // max(bytes_per_vec, 1)))

    @torch.no_grad()
    def _encode_ball(
        self,
        yb: torch.Tensor,
        K_max: int,
        tol_delta: float,
    ) -> torch.Tensor:
        """
        Pure Theorem-2 Euclidean ball boundary solver on C* = {+1, -1} * C_TB:
          1. Stack [+yb, -yb] so each antipodal sign bisects independently to its own
             exact boundary radius alpha*(+/-y) in [0, sqrt((D + 8 K_max) / 4) / ||y||_2]
             with zero cross-sign overflow interference.
          2. Resolve the bracket to half a lattice unit (0.5) AND half-ULP BF16 relative
             radial precision (ceil(log2(max(2 * R_max, 2 / eps_bf16))) steps), retaining
             the highest cosine-alignment valid codeword (K <= K_max) on each sign.
          3. Pick the better of (u_+, -u_-) by exact cosine alignment.
        """
        N, D = yb.shape
        Y2 = torch.cat([yb, -yb], dim=0).contiguous()
        ynorm = torch.linalg.norm(Y2, dim=-1, keepdim=True).clamp(min=1e-12)
        r_max = math.sqrt((D + 8.0 * K_max) / 4.0)
        alpha = r_max / ynorm
        u, K = self._viterbi_tb_single(Y2 * alpha, tol_delta)
        ov = K > K_max
        if ov.any():
            y_ov = Y2[ov]
            hi = alpha[ov].clone()
            lo = torch.zeros_like(hi)
            n_steps = math.ceil(math.log2(max(2.0 * r_max, 2.0 / torch.finfo(torch.bfloat16).eps)))
            best_u = torch.empty_like(y_ov)
            best_sc = torch.full((y_ov.shape[0],), -1.0, device=yb.device)
            for _ in range(n_steps):
                mid = 0.5 * (lo + hi)
                u_m, K_m = self._viterbi_tb_single(y_ov * mid, tol_delta)
                ok = K_m <= K_max
                sc = _cosine_sq_score(y_ov, u_m)
                take = ok & (sc > best_sc)
                best_u = torch.where(take.unsqueeze(-1), u_m, best_u)
                best_sc = torch.where(take, sc, best_sc)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            missing = best_sc < 0.0
            if missing.any():
                u_zero, _ = self._viterbi_tb_single(torch.zeros_like(y_ov[missing]), tol_delta)
                best_u[missing] = u_zero
            u = u.clone()
            u[ov] = best_u
        u_pos, u_neg = u[:N], -u[N:]
        take_neg = _cosine_sq_score(yb, u_neg) > _cosine_sq_score(yb, u_pos)
        return torch.where(take_neg.unsqueeze(-1), u_neg, u_pos)

    @torch.no_grad()
    def quantize_rotated(
        self,
        y: torch.Tensor,
        rate_bpe: float,
        *,
        mu: float = 0.0,
        tol_delta: float | None = None,
    ) -> torch.Tensor:
        """
        Quantize already-rotated vectors y of arbitrary last dimension D into
        C*(D, K_max) = {+1, -1} * C_TB(D, K_max) at exact fixed rate <= rate_bpe,
        with hard energy guarantee K <= K_max and exact rational conformal scale
        s*(mu) (`optimal_scale_rational`: mu=0 -> s_mse, mu=+inf -> zero-bias s_ip).
        """
        orig_shape = y.shape
        orig_dtype = y.dtype
        D = orig_shape[-1]
        K_max, _ = find_kmax_for_rate(D, rate_bpe)
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        if delta < 0.0 or math.isnan(delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {delta}.")

        Y = y.float().reshape(-1, D)
        N = Y.shape[0]
        chunk = self._auto_chunk(N, D)
        out = torch.empty_like(Y)
        for st in range(0, N, chunk):
            yb = Y[st : st + chunk]
            u = self._encode_ball(yb, K_max, delta)
            out[st : st + chunk] = apply_scale_invariant(yb, u, mu=mu)
        return out.reshape(orig_shape).to(orig_dtype)

    @torch.no_grad()
    def quantize(
        self,
        x: torch.Tensor,
        rate_bpe: float,
        *,
        mu: float = 0.0,
        signs: Sequence[torch.Tensor] | None = None,
        tol_delta: float | None = None,
    ) -> torch.Tensor:
        """End-to-end Conformal SS-TCQ: rotate -> quantize_rotated -> inverse rotate."""
        y = apply_transform(x.float(), signs=signs)
        y_hat = self.quantize_rotated(y, rate_bpe, mu=mu, tol_delta=tol_delta)
        return apply_inverse_transform(y_hat, signs=signs).to(x.dtype)

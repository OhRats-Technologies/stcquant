"""
Tail-Biting Trellis Algebra & Exact Triangular-Energy Bijection
===============================================================
Pure discrete mathematics over F_2 and Z + 1/2:
  * Full-rank rate-1/2 systematic feedback Ungerboeck trellises (`UNGERBOECK_POLYS`)
    where both (I + M) and (I + M + M^2) are invertible over F_2 for nu in {4, 6, 8},
    guaranteeing unique closed-loop bijections at every D in {2^k, 3 * 2^k}.
  * Exact forward bijection Phi_T^TB : Z_{>=0}^D -> T_TB preserving Euclidean ball
    energy ||u||_2^2 = (D + 8 * sum_t m_t(m_t + 1) / 2) / 4.
  * Exact inverse on the canonical antipodal codebook C* = {+1, -1} * C_TB.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


# Rate-1/2 systematic feedback trellis polynomials (octal), stored as (h0, h1)
# with tap masks a = h0 >> 1, b = h1 >> 1.
# For nu in {4, 6, 8}, both (I + M) and (I + M + M^2) are units over F_2:
#   - nu = 4: (a=11, b=7)   -> (0o27, 0o16)
#   - nu = 6: (a=33, b=10)  -> (0o103, 0o24)
#   - nu = 8: (a=161, b=26) -> (0o503, 0o64)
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
        piv = next((r for r in range(col, n) if aug[r, col]), None)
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


def trellis_decode_magnitudes(u: np.ndarray) -> np.ndarray:
    """Exact left-inverse Phi_T^{-1}(u) = (|2 u| - 1) / 2 in Z_{>=0}^D (sign-invariant)."""
    v = np.rint(2.0 * u).astype(np.int64)
    return (np.abs(v) - 1) // 2


def trellis_reconstruct_from_magnitudes(m: np.ndarray, nu: int) -> np.ndarray:
    """
    Exact tail-biting forward bijection Phi_T^TB(m) in (Z + 1/2)^D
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
    returns (m, sign) where sign in {+1, -1} and sign * Phi_T^TB(m) == u identically.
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

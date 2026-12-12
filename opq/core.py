"""
OPQuant Canonical Unified Library (Smooth 6-Axis Parameterized Operator)
========================================================================
Implements the single unified operator Q_OPQ(T, q, g, lambda, m):
  - Axis 1 (Transform T):
      * Power-of-2 D = 2^k: exact register-level FWHT (max|H_ij| = 1/sqrt(D))
      * Non-power-of-2 D = 3 * 2^k (e.g., 96, 192, 384, 768, 1536):
        exact global Kronecker-Householder H_3 (x) H_{2^k} (max|H_ij| = 2/sqrt(3D),
        formally proven O(3)-minimax optimal in OPQ/OptimalAxisTheory.lean).
      * Optional k-stage RHT (sign flips + global transform) for unbiased inner products.
  - Axis 2 & 6 (Rate Allocation & Decoupled Water-Filling):
      * Smooth mixed-radix grid q in {2, 3, 4, 5, 6, 8, 12, 16, 32} (worst-case
        rate-rounding penalty < 1.021x vs. 1.25x for integer bit-widths).
      * Exact decoupled Axis-2 (global gamma) + Axis-6 (intra-Key / intra-Value Fisher)
        KKT solver matching `decoupled_axis2_axis6_factorization`.
  - Axis 3 (Decoupled Scale Invariant lambda in [0, 1]):
      * s(lambda) = s_mse^(1-lambda) * s_ip^lambda interpolating MSE (0), norm (0.5),
        and zero-bias inner product (1) at zero extra bits.
  - Axis 4 & 5 (Packing & Shaping Dimension m in {1, 8}):
      * m=1: Scalar Gaussian Lloyd-Max / exact integer-ratio {-10, -3, +3, +10} * d at b=2.
      * m=8: Strict bijective Conway-Sloane Deep-Hole E8/qE8 nested Voronoi lattice +
        power-law radial companding (zero LUTs, exact q^8 codewords, O(1) random access).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

# Standard E8 unimodular generator matrix (det B = 1)
E8_BASIS_NP = np.array([
    [ 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [ 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
], dtype=np.float64)
E8_BASIS_INV_NP = np.linalg.inv(E8_BASIS_NP)

# Gaussian-calibrated smooth mixed-radix E8/qE8 table: q -> (mode, beta, gamma_rad, use_deep_hole)
E8_RADIX_TABLE = {
    2:  ("shell1",  1.00, 1.00, False),  # 1.000 b/dim (240 roots <= 256)
    3:  ("voronoi", 0.71, 1.00, True),   # 1.585 b/dim
    4:  ("voronoi", 1.06, 0.90, True),   # 2.000 b/dim
    5:  ("voronoi", 1.47, 0.80, True),   # 2.322 b/dim
    6:  ("voronoi", 1.76, 0.80, True),   # 2.585 b/dim
    8:  ("voronoi", 2.55, 0.72, True),   # 3.000 b/dim
    12: ("voronoi", 3.60, 0.70, True),   # 3.585 b/dim
    16: ("voronoi", 4.71, 0.68, False),  # 4.000 b/dim
    32: ("voronoi", 9.20, 0.62, False),  # 5.000 b/dim
}

SCALAR_LM_CENTROIDS = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041760, -0.45312528, 0.45312528, 1.51041760),  # exact {-10,-3,+3,+10} * 0.15104176
    3: (-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457),
    4: (
        -2.7325934, -2.0690159, -1.6180492, -1.2562313, -0.9423415, -0.6567565, -0.3880477, -0.1283952,
         0.1283952,  0.3880477,  0.6567565,  0.9423415,  1.2562313,  1.6180492,  2.0690159,  2.7325934,
    ),
}


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht_pow2(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal FWHT along last dimension (power of 2)."""
    D = x.shape[-1]
    h = x
    step = 1
    while step < D:
        h = h.reshape(*x.shape[:-1], -1, 2, step)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.cat([a + b, a - b], dim=-1)
        step *= 2
    return h.reshape_as(x) / math.sqrt(D)


def apply_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """
    Axis 1 unified O(D log D) global orthonormal transform (zero matrix storage):
      - D = 2^k:       exact FWHT_D (max|H_ij| = 1/sqrt(D))
      - D = 3 * 2^k:   exact Kronecker-Householder H_3 (x) FWHT_{D/3} (max|H_ij| = 2/sqrt(3D))
    Both are symmetric and involutive (H^T = H, H^2 = I). If `signs` is provided, applies
    k-stage randomized Hadamard transform H Sigma_k ... H Sigma_1.
    """
    D = x.shape[-1]

    def _base(t: torch.Tensor) -> torch.Tensor:
        if _is_pow2(D):
            return fwht_pow2(t)
        if D % 3 == 0 and _is_pow2(D // 3):
            *batch, _ = t.shape
            h = fwht_pow2(t.reshape(*batch, 3, D // 3))
            h = h - h.sum(dim=-2, keepdim=True) * (2.0 / 3.0)
            return h.reshape(*batch, D)
        raise ValueError(f"Unsupported dimension D={D}; expected 2^k or 3*2^k.")

    if not signs:
        return _base(x)
    cur = x
    for s in signs:
        cur = _base(cur * s)
    return cur


def decode_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in D_8 = {z in Z^8 : sum(z) even}."""
    z = torch.round(x)
    odd = (z.sum(dim=-1).long() & 1).bool()
    if odd.any():
        diff = x - z
        idx = diff.abs().argmax(dim=-1)
        step = torch.where(diff.gather(-1, idx.unsqueeze(-1)).squeeze(-1) >= 0, 1.0, -1.0)
        z = z.clone()
        z[odd, idx[odd]] += step[odd]
    return z


def decode_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in E_8 = D_8 U (D_8 + 1/2)."""
    z0 = decode_d8(x)
    z1 = decode_d8(x - 0.5) + 0.5
    d0 = ((x - z0) ** 2).sum(dim=-1)
    d1 = ((x - z1) ** 2).sum(dim=-1)
    return torch.where((d0 <= d1).unsqueeze(-1), z0, z1)


def decode_e8_shell1(y: torch.Tensor) -> torch.Tensor:
    """Exact nearest root in E_8 Shell-1 (240 roots <= 256 -> 1.0 bit/dim, zero LUT)."""
    _, idx = y.abs().topk(2, dim=-1)
    cA = torch.zeros_like(y)
    cA.scatter_(-1, idx, torch.sign(y.gather(-1, idx)))
    dotA = (y * cA).sum(dim=-1)
    cB = torch.where(y >= 0, 0.5, -0.5)
    odd = ((cB < 0).sum(dim=-1) & 1).bool()
    if odd.any():
        min_idx = y.abs().argmin(dim=-1)
        cB = cB.clone()
        cB[odd, min_idx[odd]] *= -1.0
    dotB = (y * cB).sum(dim=-1)
    return torch.where((dotA >= dotB).unsqueeze(-1), cA, cB)


@dataclass(frozen=True)
class OPQConfig:
    radix: int = 4          # q in {2,3,4,5,6,8,12,16,32} -> rate log2(q) bits/coord
    lattice_dim: int = 8    # m=8 (E8/qE8) or m=1 (scalar Gaussian Lloyd-Max)
    group_size: int = 0     # 0 => full vector/head; else block size g (e.g., 32, 64, 128)
    lam: float = 0.0        # Axis 3 scale invariant: 0=s_mse, 0.5=s_norm, 1=s_ip


class OPQuantizer:
    """Single smooth parameterized OPQuant operator Q_OPQ(T, q, g, lambda, m)."""

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.B = torch.tensor(E8_BASIS_NP, dtype=torch.float32, device=self.device)
        self.B_inv = torch.tensor(E8_BASIS_INV_NP, dtype=torch.float32, device=self.device)
        self.deep_hole = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.zero = torch.zeros(8, dtype=torch.float32, device=self.device)
        self.eps = torch.tensor([0.13, 0.07, 0.05, 0.03, 0.02, 0.011, 0.007, 0.003], dtype=torch.float32, device=self.device) * 1e-2

    def _apply_scale(self, x: torch.Tensor, c: torch.Tensor, lam: float) -> torch.Tensor:
        """Axis 3 continuous scale invariant s(lambda) = s_mse^(1-lambda) * s_ip^lambda."""
        xc = (x * c).sum(dim=-1, keepdim=True)
        c2 = (c ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        if lam == 0.0:
            s = xc / c2
        elif lam == 1.0:
            x2 = (x ** 2).sum(dim=-1, keepdim=True)
            s = x2 / xc.clamp(min=1e-12)
        else:
            x2 = (x ** 2).sum(dim=-1, keepdim=True)
            s_mse = (xc / c2).clamp(min=1e-12)
            s_ip = (x2 / xc.clamp(min=1e-12)).clamp(min=1e-12)
            s = (s_mse ** (1.0 - lam)) * (s_ip ** lam)
        return s * c

    def quantize_rotated(self, y: torch.Tensor, cfg: OPQConfig) -> torch.Tensor:
        """Quantize already-rotated tensor y (..., D) with strict bijective codewords."""
        orig_shape = y.shape
        D = orig_shape[-1]
        g = D if cfg.group_size <= 0 else cfg.group_size
        assert D % g == 0, f"D={D} must be divisible by group_size={g}"
        y2d = y.float().reshape(-1, g)
        rms = torch.sqrt((y2d ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
        yn = y2d / rms

        if cfg.lattice_dim == 1:
            bits = int(round(math.log2(cfg.radix)))
            cents = torch.tensor(SCALAR_LM_CENTROIDS[bits], dtype=torch.float32, device=y.device)
            mids = 0.5 * (cents[:-1] + cents[1:])
            c = cents[torch.bucketize(yn, mids)]
        elif cfg.lattice_dim == 8:
            assert g % 8 == 0, f"group_size={g} must be divisible by 8 for E8"
            mode, beta, g_rad, use_hole = E8_RADIX_TABLE[cfg.radix]
            yn8 = yn.reshape(-1, 8)
            if mode == "shell1":
                c8 = decode_e8_shell1(yn8)
            else:
                q = cfg.radix
                a_vec = (self.deep_hole if use_hole else self.zero).to(y.device)
                eps = self.eps.to(y.device)
                B = self.B.to(y.device)
                B_inv = self.B_inv.to(y.device)
                r = torch.linalg.norm(yn8, dim=-1, keepdim=True).clamp(min=1e-8)
                z = (beta * (r ** (g_rad - 1.0))) * yn8
                c_s = decode_e8(z + a_vec) - a_vec
                ov = (decode_e8((c_s - eps) / q).abs().sum(dim=-1) > 1e-5)
                if ov.any():
                    zo = z[ov]
                    lo = torch.zeros(zo.shape[0], 1, device=y.device)
                    hi = torch.ones(zo.shape[0], 1, device=y.device)
                    best = decode_e8(a_vec.unsqueeze(0)).expand_as(zo) - a_vec
                    for _ in range(7):
                        mid = 0.5 * (lo + hi)
                        cm = decode_e8(zo * mid + a_vec) - a_vec
                        ok = (decode_e8((cm - eps) / q).abs().sum(dim=-1) < 1e-5)
                        best = torch.where(ok.unsqueeze(-1), cm, best)
                        lo = torch.where(ok.unsqueeze(-1), mid, lo)
                        hi = torch.where(ok.unsqueeze(-1), hi, mid)
                    c_s = c_s.clone()
                    c_s[ov] = best
                # Exact bijective q^8 integer index roundtrip
                k = torch.remainder(torch.round((c_s + a_vec) @ B_inv).long(), q)
                x_dec = k.float() @ B - a_vec
                c_dec = x_dec - q * decode_e8((x_dec - eps) / q)
                rc = torch.linalg.norm(c_dec, dim=-1, keepdim=True)
                c8 = torch.where(rc > 1e-8, (rc.clamp(min=1e-8) ** (1.0 / g_rad - 1.0)) * c_dec, torch.zeros_like(c_dec))
            c = c8.reshape(-1, g)
        else:
            raise ValueError(f"Unsupported lattice_dim={cfg.lattice_dim}; use 1 or 8.")

        rec = self._apply_scale(y2d, c, cfg.lam)
        return rec.reshape(orig_shape).to(y.dtype)


def solve_decoupled_kkt(
    gamma_global: float,
    gK_layers: Sequence[float],
    gV_layers: Sequence[float],
    target_avg_payload_bits: float,
    fisher_power: float = 0.5,
    allowed_radices: Iterable[int] = (2, 3, 4, 5, 6, 8, 12, 16, 32),
) -> tuple[list[int], list[int], float]:
    """
    Exact Decoupled Axis-2 + Axis-6 KKT Solver (`decoupled_axis2_axis6_factorization`):
      gamma_tilde_{K,l} = gamma_global * (gK_l / GM(gK))^fisher_power
      gamma_tilde_{V,l} = (gV_l / GM(gV))^fisher_power
    Snaps continuous KKT bit-widths onto smooth mixed-radix E8/qE8 levels via greedy
    marginal-distortion-per-bit optimization.
    """
    L = len(gK_layers)
    assert len(gV_layers) == L and L > 0
    gK = np.maximum(np.asarray(gK_layers, dtype=np.float64), 1e-30)
    gV = np.maximum(np.asarray(gV_layers, dtype=np.float64), 1e-30)
    gmK = math.exp(float(np.mean(np.log(gK))))
    gmV = math.exp(float(np.mean(np.log(gV))))
    gamma_all = np.concatenate([gamma_global * ((gK / gmK) ** fisher_power), (gV / gmV) ** fisher_power])

    M = 2 * L
    q_arr = sorted(allowed_radices)
    b_arr = [math.log2(q) for q in q_arr]
    gm_all = math.exp(float(np.mean(np.log(gamma_all))))
    b_cont = target_avg_payload_bits + 0.5 * np.log2(gamma_all / gm_all)
    idx = np.array([int(np.argmin([abs(bc - bv) for bv in b_arr])) for bc in b_cont], dtype=int)
    target_sum = target_avg_payload_bits * M

    for _ in range(M * len(q_arr)):
        cur_sum = sum(b_arr[i] for i in idx)
        if cur_sum > target_sum + 0.12:
            best_u, best_cost = -1, 1e30
            for u in range(M):
                if idx[u] > 0:
                    db = b_arr[idx[u]] - b_arr[idx[u] - 1]
                    dd = gamma_all[u] * (4.0 ** (-b_arr[idx[u] - 1]) - 4.0 ** (-b_arr[idx[u]]))
                    if dd / db < best_cost:
                        best_cost, best_u = dd / db, u
            if best_u < 0:
                break
            idx[best_u] -= 1
        elif cur_sum < target_sum - 0.12:
            best_u, best_gain = -1, -1.0
            for u in range(M):
                if idx[u] < len(q_arr) - 1:
                    db = b_arr[idx[u] + 1] - b_arr[idx[u]]
                    dd = gamma_all[u] * (4.0 ** (-b_arr[idx[u]]) - 4.0 ** (-b_arr[idx[u] + 1]))
                    if dd / db > best_gain:
                        best_gain, best_u = dd / db, u
            if best_u < 0:
                break
            idx[best_u] += 1
        else:
            break

    qs = [q_arr[i] for i in idx]
    avg_b = sum(b_arr[i] for i in idx) / M
    return qs[:L], qs[L:], round(avg_b, 4)

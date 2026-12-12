"""
OPQuant Unified Library: Six-Axis Decoupled Online Quantization
===============================================================
Implements the parameterized operator Q_OPQ(transform, radix, group_size, lam, lattice_dim):

  - Axis 1 (Basis): Zero-storage O(D log D) global orthonormal transforms:
      * D = 2^k:     Fast Walsh-Hadamard Transform (FWHT), max|H_ij| = 1 / sqrt(D).
      * D = 3 * 2^k: Kronecker-Householder H_3 (x) FWHT_{D/3}, max|H_ij| = 2 / sqrt(3D).
      * Optional k-stage RHT (random +/-1 sign flips) for unbiased inner products.
  - Axis 2 & 6 (Rate Allocation & Water-Filling):
      * Smooth mixed-radix grid q in {2, 3, 4, 5, 6, 8, 12, 16, 32} (rounding loss < 1.021x).
      * Exact decoupled Axis-2 (global gamma) + Axis-6 (intra-K / intra-V Fisher) KKT solver.
  - Axis 3 (Rescaling):
      * Continuous scale invariant s(lam) = s_mse^(1 - lam) * s_ip^lam for lam in [0, 1].
  - Axes 4 & 5 (Packing & Shaping):
      * lattice_dim = 1: Gaussian Lloyd-Max (computed analytically; integer-ratio snap at b=2).
      * lattice_dim = 8: Bijective Conway-Sloane nested Voronoi lattice E_8 / q E_8 with
        power-law radial companding (zero lookup tables, exact q^8 codewords, O(1) access).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
import torch


# ==============================================================================
# 1. Mathematical Generators (E8 Basis, Voronoi Tie-Breaker, 1D Lloyd-Max)
# ==============================================================================

def build_e8_basis() -> tuple[np.ndarray, np.ndarray]:
    """
    Construct Conway & Sloane's standard unimodular generator matrix B for E_8 (det B = 1)
    and its exact inverse B^{-1}:
      - Row 0:     (2, 0, ..., 0)
      - Rows 1..6: e_i - e_{i-1}   (together with Row 0, these span the D_8 sublattice)
      - Row 7:     (1/2, ..., 1/2) (adds the shifted half-integer coset D_8 + 1/2)
    Any unimodular transform U B (U in GL_8(Z)) generates the exact same E_8 lattice.
    """
    basis = np.eye(8, dtype=np.float64)
    basis[0, 0] = 2.0
    for row in range(1, 7):
        basis[row, row - 1] = -1.0
    basis[7, :] = 0.5
    return basis, np.linalg.inv(basis)


def build_voronoi_tie_breaker(scale: float = 1e-3) -> np.ndarray:
    """
    Construct a deterministic, irrationally proportioned offset vector epsilon in R^8
    used to break ties on the boundary of the coarse Voronoi cell q * V(E_8).

    Why this is needed:
      Points on opposite boundary faces of q * V(E_8) belong to the same coset mod q*E_8.
      Without a tie-breaker, floating-point rounding in decode_e8(x / q) can map two
      distinct indices onto the same face. Shifting the cell by `scale / sqrt(p_i)` over
      the first 8 primes ensures no lattice point of E_8 (which lies in 0.5 * Z^8) can
      satisfy a boundary hyperplane equation, guaranteeing an exact q^8 bijection while
      staying far below half the minimum lattice spacing (1 / sqrt(2) ~ 0.707) and well
      above FP32 rounding noise (~1e-6).
    """
    first_eight_primes = np.array([2, 3, 5, 7, 11, 13, 17, 19], dtype=np.float64)
    return scale / np.sqrt(first_eight_primes)


@lru_cache(maxsize=16)
def compute_gaussian_lloyd_max(
    num_bits: int,
    integer_ratio_2bit: bool = True,
    max_iters: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Compute the unique optimal 2^num_bits Gaussian Lloyd-Max centroids for N(0, 1) via
    exact closed-form truncated Gaussian expectations:
        c_k = (phi(t_{k-1}) - phi(t_k)) / (Phi(t_k) - Phi(t_{k-1})),  t_k = (c_k + c_{k+1}) / 2.

    When `integer_ratio_2bit=True` and `num_bits == 2`, returns OPQuant's register-constant
    integer-ratio centroids {-10, -3, +3, +10} * 0.15104176 (<0.00011% excess MSE).
    """
    if num_bits == 2 and integer_ratio_2bit:
        return np.array([-10.0, -3.0, 3.0, 10.0], dtype=np.float64) * 0.15104176

    num_levels = 1 << num_bits
    # Symmetric uniform initialization spanning roughly +/- (1.5 + 0.5 * num_bits)
    span = 1.5 + 0.5 * num_bits
    centroids = np.linspace(-span, span, num_levels, dtype=np.float64)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)

    def normal_pdf(x: np.ndarray) -> np.ndarray:
        return inv_sqrt_2pi * np.exp(-0.5 * x * x)

    def normal_cdf(x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + np.vectorize(math.erf)(x * inv_sqrt_2))

    for _ in range(max_iters):
        midpoints = 0.5 * (centroids[:-1] + centroids[1:])
        cdf_mid = normal_cdf(midpoints)
        pdf_mid = normal_pdf(midpoints)

        cdf_lo = np.concatenate(([0.0], cdf_mid))
        cdf_hi = np.concatenate((cdf_mid, [1.0]))
        pdf_lo = np.concatenate(([0.0], pdf_mid))
        pdf_hi = np.concatenate((pdf_mid, [0.0]))

        mass = np.maximum(cdf_hi - cdf_lo, 1e-15)
        updated = (pdf_lo - pdf_hi) / mass
        if np.max(np.abs(updated - centroids)) < tol:
            centroids = updated
            break
        centroids = updated
    return centroids


# Cached Gaussian-calibrated radial compander parameters for E_8 / q E_8:
#   radix q -> (mode, scale_beta, radial_power, use_deep_hole)
# Note: `use_deep_hole=True` shifts E_8 by the deep hole a = (1, 0, ..., 0) to center
# even-q shells away from the origin (where 8D Gaussian radial density vanishes as r^7).
# Any radix not in this cache can be calibrated on demand via `calibrate_e8_radix(q)`.
DEFAULT_E8_RADIX_PARAMS: dict[int, tuple[str, float, float, bool]] = {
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

E8_BASIS_NP, E8_BASIS_INV_NP = build_e8_basis()
VORONOI_TIE_BREAKER_NP = build_voronoi_tie_breaker()


# ==============================================================================
# 2. Axis 1: Zero-Storage Global Orthonormal Transforms
# ==============================================================================

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht_power_of_two(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (D = 2^k)."""
    dim = x.shape[-1]
    transformed = x
    butterfly_stride = 1
    while butterfly_stride < dim:
        transformed = transformed.reshape(*x.shape[:-1], -1, 2, butterfly_stride)
        left, right = transformed[..., 0, :], transformed[..., 1, :]
        transformed = torch.cat([left + right, left - right], dim=-1)
        butterfly_stride *= 2
    return transformed.reshape_as(x) / math.sqrt(dim)


def apply_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """
    Axis 1 unified O(D log D) global orthonormal transform (zero matrix storage):
      - D = 2^k:     exact FWHT_D (max|H_ij| = 1 / sqrt(D)).
      - D = 3 * 2^k: exact Kronecker-Householder H_3 (x) FWHT_{D/3}, where
                     H_3 = I_3 - (2/3) 1 1^T saturates the O(3) minimax bound 2/3.
    Both are symmetric and involutive (H^T = H, H^2 = I). If `signs` is provided,
    applies a k-stage randomized Hadamard transform H Sigma_k ... H Sigma_1.
    """
    dim = x.shape[-1]

    def _apply_base(tensor: torch.Tensor) -> torch.Tensor:
        if _is_power_of_two(dim):
            return fwht_power_of_two(tensor)
        if dim % 3 == 0 and _is_power_of_two(dim // 3):
            *batch_shape, _ = tensor.shape
            # Stage 1: FWHT along each of the 3 blocks of size D / 3
            block_transformed = fwht_power_of_two(tensor.reshape(*batch_shape, 3, dim // 3))
            # Stage 2: Exact symmetric reflector H_3 = I_3 - (2/3) 1 1^T across the 3 blocks
            block_transformed = block_transformed - block_transformed.sum(dim=-2, keepdim=True) * (2.0 / 3.0)
            return block_transformed.reshape(*batch_shape, dim)
        raise ValueError(f"Unsupported dimension D={dim}; expected 2^k or 3 * 2^k.")

    if not signs:
        return _apply_base(x)
    current = x
    for sign_vec in signs:
        current = _apply_base(current * sign_vec)
    return current


# ==============================================================================
# 3. Axes 4 & 5: Conway-Sloane E_8 Lattice Decoders (Zero LUT)
# ==============================================================================

def decode_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in D_8 = {z in Z^8 : sum(z) is even}."""
    rounded = torch.round(x)
    has_odd_sum = (rounded.sum(dim=-1).long() & 1).bool()
    if has_odd_sum.any():
        residual = x - rounded
        worst_coord = residual.abs().argmax(dim=-1)
        # Flip the coordinate with the largest rounding residual to restore even parity
        worst_residual = residual.gather(-1, worst_coord.unsqueeze(-1)).squeeze(-1)
        parity_step = torch.where(worst_residual >= 0, 1.0, -1.0)
        rounded = rounded.clone()
        rounded[has_odd_sum, worst_coord[has_odd_sum]] += parity_step[has_odd_sum]
    return rounded


def decode_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in E_8 = D_8 U (D_8 + 1/2)."""
    cand_int = decode_d8(x)
    cand_half = decode_d8(x - 0.5) + 0.5
    dist_int = ((x - cand_int) ** 2).sum(dim=-1)
    dist_half = ((x - cand_half) ** 2).sum(dim=-1)
    return torch.where((dist_int <= dist_half).unsqueeze(-1), cand_int, cand_half)


def decode_e8_shell1(y: torch.Tensor) -> torch.Tensor:
    """
    Exact nearest root on E_8 Shell-1 (240 roots of norm^2 = 2, fitting in 1 byte/8 dims = 1.0 b/dim):
      - Type A (112 roots): +/-1 on the two largest-magnitude coordinates, 0 elsewhere.
      - Type B (128 roots): +/-0.5 on all 8 coordinates with an even number of minus signs.
    """
    _, top2_idx = y.abs().topk(2, dim=-1)
    cand_type_a = torch.zeros_like(y)
    cand_type_a.scatter_(-1, top2_idx, torch.sign(y.gather(-1, top2_idx)))
    dot_a = (y * cand_type_a).sum(dim=-1)

    cand_type_b = torch.where(y >= 0, 0.5, -0.5)
    has_odd_neg = ((cand_type_b < 0).sum(dim=-1) & 1).bool()
    if has_odd_neg.any():
        smallest_coord = y.abs().argmin(dim=-1)
        cand_type_b = cand_type_b.clone()
        cand_type_b[has_odd_neg, smallest_coord[has_odd_neg]] *= -1.0
    dot_b = (y * cand_type_b).sum(dim=-1)

    return torch.where((dot_a >= dot_b).unsqueeze(-1), cand_type_a, cand_type_b)


# ==============================================================================
# 4. Unified OPQuant Operator Q_OPQ(transform, radix, group_size, lam, lattice_dim)
# ==============================================================================

@dataclass(frozen=True)
class OPQConfig:
    radix: int = 4          # Alphabet size q (rate log2(q) bits/coord)
    lattice_dim: int = 8    # 8 for E_8 / q E_8 nested lattice; 1 for 1D Gaussian Lloyd-Max
    group_size: int = 0     # 0 => full vector/head; otherwise block size g (e.g., 32, 64, 128)
    lam: float = 0.0        # Axis 3 scale invariant: 0=s_mse, 0.5=s_norm, 1=s_ip


class OPQuantizer:
    """Single smooth parameterized OPQuant operator across all six axes."""

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.basis = torch.tensor(E8_BASIS_NP, dtype=torch.float32, device=self.device)
        self.basis_inv = torch.tensor(E8_BASIS_INV_NP, dtype=torch.float32, device=self.device)
        self.deep_hole_shift = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.zero_shift = torch.zeros(8, dtype=torch.float32, device=self.device)
        self.voronoi_tie_breaker = torch.tensor(VORONOI_TIE_BREAKER_NP, dtype=torch.float32, device=self.device)

    def _apply_scale_invariant(self, target: torch.Tensor, code: torch.Tensor, lam: float) -> torch.Tensor:
        """Axis 3 continuous scale invariant s(lam) = s_mse^(1 - lam) * s_ip^lam."""
        inner_prod = (target * code).sum(dim=-1, keepdim=True)
        code_norm_sq = (code ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        if lam == 0.0:
            scale = inner_prod / code_norm_sq
        elif lam == 1.0:
            target_norm_sq = (target ** 2).sum(dim=-1, keepdim=True)
            scale = target_norm_sq / inner_prod.clamp(min=1e-12)
        else:
            target_norm_sq = (target ** 2).sum(dim=-1, keepdim=True)
            s_mse = (inner_prod / code_norm_sq).clamp(min=1e-12)
            s_ip = (target_norm_sq / inner_prod.clamp(min=1e-12)).clamp(min=1e-12)
            scale = (s_mse ** (1.0 - lam)) * (s_ip ** lam)
        return scale * code

    def _quantize_e8_blocks(
        self,
        unit_blocks: torch.Tensor,
        radix: int,
        mode: str,
        scale_beta: float,
        radial_power: float,
        use_deep_hole: bool,
    ) -> torch.Tensor:
        """
        Quantize N x 8 unit-variance Gaussian blocks through a strictly bijective E_8 / q E_8
        codebook (passing through integer indices k in {0..q-1}^8 on every call).
        """
        if mode == "shell1":
            return decode_e8_shell1(unit_blocks)

        shift = (self.deep_hole_shift if use_deep_hole else self.zero_shift).to(unit_blocks.device)
        tie_breaker = self.voronoi_tie_breaker.to(unit_blocks.device)
        basis = self.basis.to(unit_blocks.device)
        basis_inv = self.basis_inv.to(unit_blocks.device)

        # Forward radial power-law companding: r -> beta * r^radial_power
        radius = torch.linalg.norm(unit_blocks, dim=-1, keepdim=True).clamp(min=1e-8)
        companded = (scale_beta * (radius ** (radial_power - 1.0))) * unit_blocks

        # Snap to shifted lattice (E_8 - shift)
        snapped = decode_e8(companded + shift) - shift

        # Boundary overload check: a point lies inside the origin's coarse cell q * V(E_8) + tie_breaker
        # iff decode_e8((snapped - tie_breaker) / radix) == 0. Pull any overload points radially inward.
        is_overload = decode_e8((snapped - tie_breaker) / radix).abs().sum(dim=-1) > 1e-5
        if is_overload.any():
            overload_vecs = companded[is_overload]
            lo_factor = torch.zeros(overload_vecs.shape[0], 1, device=unit_blocks.device)
            hi_factor = torch.ones(overload_vecs.shape[0], 1, device=unit_blocks.device)
            # Safe interior fallback (nearest shifted lattice point to the origin)
            best_interior = decode_e8(shift.unsqueeze(0)).expand_as(overload_vecs) - shift
            for _ in range(7):
                mid_factor = 0.5 * (lo_factor + hi_factor)
                candidate = decode_e8(overload_vecs * mid_factor + shift) - shift
                inside_cell = decode_e8((candidate - tie_breaker) / radix).abs().sum(dim=-1) < 1e-5
                best_interior = torch.where(inside_cell.unsqueeze(-1), candidate, best_interior)
                lo_factor = torch.where(inside_cell.unsqueeze(-1), mid_factor, lo_factor)
                hi_factor = torch.where(inside_cell.unsqueeze(-1), hi_factor, mid_factor)
            snapped = snapped.clone()
            snapped[is_overload] = best_interior

        # Encode to exact mod-q coset indices k in {0..q-1}^8 and decode via Conway-Sloane folding
        coset_indices = torch.remainder(torch.round((snapped + shift) @ basis_inv).long(), radix)
        unfolded = coset_indices.float() @ basis - shift
        decoded_lattice = unfolded - radix * decode_e8((unfolded - tie_breaker) / radix)

        # Inverse radial power-law companding
        decoded_radius = torch.linalg.norm(decoded_lattice, dim=-1, keepdim=True)
        return torch.where(
            decoded_radius > 1e-8,
            (decoded_radius.clamp(min=1e-8) ** (1.0 / radial_power - 1.0)) * decoded_lattice,
            torch.zeros_like(decoded_lattice),
        )

    def quantize_rotated(self, rotated_tensor: torch.Tensor, cfg: OPQConfig) -> torch.Tensor:
        """Quantize an already-rotated tensor (..., D) and apply the Axis 3 scale invariant."""
        orig_shape = rotated_tensor.shape
        dim = orig_shape[-1]
        group_size = dim if cfg.group_size <= 0 else cfg.group_size
        if dim % group_size != 0:
            raise ValueError(f"Dimension D={dim} must be divisible by group_size={group_size}.")

        groups = rotated_tensor.float().reshape(-1, group_size)
        rms = torch.sqrt((groups ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
        normalized = groups / rms

        if cfg.lattice_dim == 1:
            num_bits = int(round(math.log2(cfg.radix)))
            centroids_np = compute_gaussian_lloyd_max(num_bits, integer_ratio_2bit=(num_bits == 2))
            centroids = torch.tensor(centroids_np, dtype=torch.float32, device=rotated_tensor.device)
            midpoints = 0.5 * (centroids[:-1] + centroids[1:])
            code = centroids[torch.bucketize(normalized, midpoints)]
        elif cfg.lattice_dim == 8:
            if group_size % 8 != 0:
                raise ValueError(f"group_size={group_size} must be divisible by 8 for E_8 lattices.")
            params = DEFAULT_E8_RADIX_PARAMS.get(cfg.radix)
            if params is None:
                params = calibrate_e8_radix(cfg.radix, device=rotated_tensor.device)
            mode, scale_beta, radial_power, use_deep_hole = params
            code_blocks = self._quantize_e8_blocks(
                normalized.reshape(-1, 8), cfg.radix, mode, scale_beta, radial_power, use_deep_hole
            )
            code = code_blocks.reshape(-1, group_size)
        else:
            raise ValueError(f"Unsupported lattice_dim={cfg.lattice_dim}; use 1 or 8.")

        reconstructed = self._apply_scale_invariant(groups, code, cfg.lam)
        return reconstructed.reshape(orig_shape).to(rotated_tensor.dtype)


@torch.no_grad()
def calibrate_e8_radix(
    radix: int,
    num_samples: int = 32_768,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[str, float, float, bool]:
    """
    Calibrate optimal E_8 / q E_8 radial compander parameters (mode, scale_beta, radial_power,
    use_deep_hole) on synthetic N(0, I_8) draws for any integer radix q >= 2.
    """
    if radix == 2:
        return ("shell1", 1.0, 1.0, False)

    dev = torch.device(device)
    quant = OPQuantizer(dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    samples = torch.randn(num_samples, 8, generator=gen, device=dev)
    energy = (samples ** 2).sum()

    best_nmse = math.inf
    best_params = ("voronoi", 0.34 * radix, 0.80, True)
    for use_deep_hole in (True, False):
        for radial_power in (0.60, 0.68, 0.72, 0.80, 0.90, 1.00):
            base_beta = (0.34 * radix) / (math.sqrt(8.0) ** (radial_power - 1.0))
            for mult in (0.75, 0.90, 1.05, 1.25):
                beta = float(base_beta * mult)
                rec = quant._quantize_e8_blocks(samples, radix, "voronoi", beta, radial_power, use_deep_hole)
                global_scale = (samples * rec).sum() / (rec ** 2).sum().clamp(min=1e-12)
                nmse = (((samples - global_scale * rec) ** 2).sum() / energy).item()
                if nmse < best_nmse:
                    best_nmse = nmse
                    best_params = ("voronoi", round(beta, 3), radial_power, use_deep_hole)
    return best_params


# ==============================================================================
# 5. Axes 2 & 6: Decoupled KKT Mixed-Radix Rate Allocation
# ==============================================================================

def solve_decoupled_kkt(
    gamma_global: float,
    key_sensitivities: Sequence[float],
    value_sensitivities: Sequence[float],
    target_avg_payload_bits: float,
    fisher_power: float = 0.5,
    allowed_radices: Iterable[int] = (2, 3, 4, 5, 6, 8, 12, 16, 32),
) -> tuple[list[int], list[int], float]:
    """
    Decoupled Axis-2 + Axis-6 KKT Rate Allocator (`decoupled_axis2_axis6_factorization`):
      1. Normalizes intra-Key and intra-Value per-layer sensitivities by their geometric means
         so the global K-vs-V ratio stays anchored to the nonlinear two-probe estimate `gamma_global`:
             gamma_tilde_{K, l} = gamma_global * (gK_l / GM(gK))^fisher_power
             gamma_tilde_{V, l} =                (gV_l / GM(gV))^fisher_power
      2. Computes the continuous water-filling optimum b_u* = b_bar + 0.5 * log2(gamma_u / GM(gamma)).
      3. Snaps to `allowed_radices` and greedily adjusts one tensor at a time by exact marginal
         distortion-per-bit until no single step can move closer to the target total bit budget.
    """
    num_layers = len(key_sensitivities)
    if len(value_sensitivities) != num_layers or num_layers == 0:
        raise ValueError("key_sensitivities and value_sensitivities must be non-empty and equal length.")

    key_gamma = np.maximum(np.asarray(key_sensitivities, dtype=np.float64), 1e-30)
    val_gamma = np.maximum(np.asarray(value_sensitivities, dtype=np.float64), 1e-30)
    key_geom_mean = math.exp(float(np.mean(np.log(key_gamma))))
    val_geom_mean = math.exp(float(np.mean(np.log(val_gamma))))

    combined_gamma = np.concatenate([
        gamma_global * ((key_gamma / key_geom_mean) ** fisher_power),
        (val_gamma / val_geom_mean) ** fisher_power,
    ])

    num_tensors = 2 * num_layers
    radices = sorted(allowed_radices)
    bit_levels = [math.log2(q) for q in radices]

    # Continuous KKT solution followed by nearest mixed-radix rounding
    global_geom_mean = math.exp(float(np.mean(np.log(combined_gamma))))
    continuous_bits = target_avg_payload_bits + 0.5 * np.log2(combined_gamma / global_geom_mean)
    level_indices = np.array(
        [int(np.argmin([abs(b_star - b_lvl) for b_lvl in bit_levels])) for b_star in continuous_bits],
        dtype=int,
    )
    target_total_bits = target_avg_payload_bits * num_tensors

    # Parameter-free greedy budget matching: stop when no single step strictly reduces budget error
    for _ in range(num_tensors * len(radices)):
        current_total_bits = sum(bit_levels[i] for i in level_indices)
        current_error = abs(current_total_bits - target_total_bits)
        if current_total_bits > target_total_bits:
            # Step down the tensor with minimum distortion increase per bit saved
            best_unit, best_cost_per_bit = -1, math.inf
            for unit in range(num_tensors):
                lvl = level_indices[unit]
                if lvl > 0:
                    bits_saved = bit_levels[lvl] - bit_levels[lvl - 1]
                    if abs((current_total_bits - bits_saved) - target_total_bits) < current_error:
                        delta_dist = combined_gamma[unit] * (4.0 ** (-bit_levels[lvl - 1]) - 4.0 ** (-bit_levels[lvl]))
                        cost_per_bit = delta_dist / bits_saved
                        if cost_per_bit < best_cost_per_bit:
                            best_cost_per_bit, best_unit = cost_per_bit, unit
            if best_unit < 0:
                break
            level_indices[best_unit] -= 1
        elif current_total_bits < target_total_bits:
            # Step up the tensor with maximum distortion reduction per bit spent
            best_unit, best_gain_per_bit = -1, -math.inf
            for unit in range(num_tensors):
                lvl = level_indices[unit]
                if lvl < len(radices) - 1:
                    bits_added = bit_levels[lvl + 1] - bit_levels[lvl]
                    if abs((current_total_bits + bits_added) - target_total_bits) < current_error:
                        delta_dist = combined_gamma[unit] * (4.0 ** (-bit_levels[lvl]) - 4.0 ** (-bit_levels[lvl + 1]))
                        gain_per_bit = delta_dist / bits_added
                        if gain_per_bit > best_gain_per_bit:
                            best_gain_per_bit, best_unit = gain_per_bit, unit
            if best_unit < 0:
                break
            level_indices[best_unit] += 1
        else:
            break

    chosen_radices = [radices[i] for i in level_indices]
    achieved_avg_bits = sum(bit_levels[i] for i in level_indices) / num_tensors
    return chosen_radices[:num_layers], chosen_radices[num_layers:], round(achieved_avg_bits, 4)

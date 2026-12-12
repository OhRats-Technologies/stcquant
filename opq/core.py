"""
OPQuant Core: Conformal Symmetry CO(D) & Continuous Spectral Water-Filling
==========================================================================
Minimal, zero-LUT, zero-calibration foundation for Platonic OPQuant:

  1. Conformal Symmetry CO(D) = O(D) x R_{>0} (Axes 1 & 3):
     * Zero-storage O(D log D) global orthonormal transforms:
         - D = 2^k:     Fast Walsh-Hadamard Transform (FWHT), max|H_ij| = 1 / sqrt(D).
         - D = 3 * 2^k: Kronecker-Householder H_3 (x) FWHT_{D/3}, max|H_ij| = 2 / sqrt(3D).
         - 2-stage RHT (H Sigma_2 H Sigma_1): matches dense Haar fourth-moment block-norm
           variance to 1 + 2/D even on single-channel spike layers.
     * Affine-conformal Key gauge centering (`center_keys_prefix`, zero extra bits).
     * Continuous ray-scaling invariant s(lam) = s_mse^(1 - lam) * s_ip^lam for lam in [0, 1]
       (lam = 0: global MSE optimum; lam = 1/2: norm-preserving; lam = 1: exact zero-bias IP).

  2. Continuous Spectral Water-Filling (Axes 2 & 6):
     * Exact two-probe global K/V sensitivity estimator (`estimate_gamma_two_probe`).
     * Exact continuous-rate hierarchical water-filling (`solve_waterfilling_rates`)
       with zero mixed-radix snapping loss when paired with SS-TCQ (1/D-bit granularity).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


# ==============================================================================
# 1. Conformal Symmetry CO(D) = O(D) x R_{>0} (Axes 1 & 3)
# ==============================================================================

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht_power_of_two(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (D = 2^k)."""
    dim = x.shape[-1]
    transformed = x
    stride = 1
    while stride < dim:
        transformed = transformed.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = transformed[..., 0, :], transformed[..., 1, :]
        transformed = torch.cat([left + right, left - right], dim=-1)
        stride *= 2
    return transformed.reshape_as(x) / math.sqrt(dim)


def make_rht_signs(
    dim: int,
    stages: int = 2,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """Generate deterministic Rademacher +/-1 sign vectors for a k-stage RHT (default k=2)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    return [
        torch.where(torch.rand(dim, generator=gen, device=device) < 0.5, -1.0, 1.0)
        for _ in range(stages)
    ]


def _apply_base_transform(tensor: torch.Tensor) -> torch.Tensor:
    dim = tensor.shape[-1]
    if _is_power_of_two(dim):
        return fwht_power_of_two(tensor)
    if dim % 3 == 0 and _is_power_of_two(dim // 3):
        *batch_shape, _ = tensor.shape
        blocks = fwht_power_of_two(tensor.reshape(*batch_shape, 3, dim // 3))
        blocks = blocks - blocks.sum(dim=-2, keepdim=True) * (2.0 / 3.0)
        return blocks.reshape(*batch_shape, dim)
    raise ValueError(f"Unsupported dimension D={dim}; expected 2^k or 3 * 2^k.")


def apply_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """
    Forward Axis-1 global orthonormal transform (zero matrix storage):
      - signs=None: symmetric involutive FWHT (D=2^k) or H_3 (x) FWHT (D=3*2^k).
      - signs=[s_1, ..., s_k]: k-stage RHT  H Sigma_k ... H Sigma_1.
    """
    if not signs:
        return _apply_base_transform(x)
    cur = x
    for s in signs:
        cur = _apply_base_transform(cur * s.to(cur.device, cur.dtype))
    return cur


def apply_inverse_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """Exact inverse of `apply_transform`: Sigma_1 H ... Sigma_k H."""
    if not signs:
        return _apply_base_transform(x)
    cur = x
    for s in reversed(signs):
        cur = _apply_base_transform(cur) * s.to(cur.device, cur.dtype)
    return cur


def center_keys_prefix(
    keys: torch.Tensor,
    skip_sinks: int = 4,
    window: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Affine-conformal Key gauge centering (`affine_conformal_key_gauge_symmetry`):
    subtracts a constant per-head mean vector c_K estimated from the prefix window,
    which leaves attention softmax probabilities strictly invariant while removing
    common-mode DC offset before quantization.
    """
    seq_len = keys.shape[-2]
    if seq_len > skip_sinks + 4:
        sl = keys[..., skip_sinks : min(seq_len, skip_sinks + window), :]
    else:
        sl = keys
    c_k = sl.float().mean(dim=-2, keepdim=True)
    return keys.float() - c_k, c_k


def apply_scale_invariant(target: torch.Tensor, code: torch.Tensor, lam: float = 0.0) -> torch.Tensor:
    """
    Axis-3 continuous conformal ray-scaling invariant (`conformal_test_channel_manifold`):
      s(lam) = s_mse^(1 - lam) * s_ip^lam,   lam in [0, 1].
      - lam = 0.0: s_mse = <y, c> / ||c||^2       (unique global MSE minimum)
      - lam = 0.5: s_norm = ||y|| / ||c||         (exact Euclidean norm preservation)
      - lam = 1.0: s_ip = ||y||^2 / <y, c>        (unique zero-bias self-IP optimum)
    """
    inner_prod = (target * code).sum(dim=-1, keepdim=True)
    code_norm_sq = (code * code).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    if lam == 0.0:
        scale = inner_prod / code_norm_sq
    elif lam == 1.0:
        target_norm_sq = (target * target).sum(dim=-1, keepdim=True)
        scale = target_norm_sq / inner_prod.clamp(min=1e-12)
    else:
        target_norm_sq = (target * target).sum(dim=-1, keepdim=True)
        s_mse = (inner_prod / code_norm_sq).clamp(min=1e-12)
        s_ip = (target_norm_sq / inner_prod.clamp(min=1e-12)).clamp(min=1e-12)
        scale = (s_mse ** (1.0 - lam)) * (s_ip ** lam)
    return scale * code


# ==============================================================================
# 2. Continuous Spectral Water-Filling (Axes 2 & 6)
# ==============================================================================

def estimate_gamma_two_probe(
    loss_a: float,
    loss_b: float,
    bK_a: float,
    bV_a: float,
    bK_b: float,
    bV_b: float,
) -> float:
    """
    Exact two-probe recovery of global Key/Value sensitivity ratio gamma = A_K / A_V
    (`two_probe_gamma_exact_recovery`) from two validation probes (bK_a, bV_a) and (bK_b, bV_b).
    """
    dKa, dVa = 4.0 ** (-bK_a), 4.0 ** (-bV_a)
    dKb, dVb = 4.0 ** (-bK_b), 4.0 ** (-bV_b)
    det = dKa * dVb - dKb * dVa
    if abs(det) < 1e-18:
        raise ValueError("Two probes are collinear in (4^-bK, 4^-bV) space.")
    ak = (loss_a * dVb - loss_b * dVa) / det
    av = (dKa * loss_b - dKb * loss_a) / det
    if ak <= 0.0 or av <= 0.0:
        raise ValueError(f"Non-positive recovered sensitivities: A_K={ak}, A_V={av}.")
    return float(ak / av)


def solve_waterfilling_rates(
    target_avg_bits: float,
    gamma_global: float = 1.0,
    key_sensitivities: Sequence[float] | None = None,
    value_sensitivities: Sequence[float] | None = None,
    fisher_power: float = 0.5,
    min_rate: float = 0.75,
    max_rate: float = 6.0,
) -> tuple[list[float], list[float]]:
    """
    Continuous-rate Meso + Macro Hierarchical Water-Filling (`hierarchical_waterfilling_master`
    & `exact_all_rate_reverse_waterfilling`):
      - Decouples global K/V split `b_K - b_V = (1/2) log2(gamma_global)` (Axis 2) from
        zero-sum per-layer Fisher offsets (Axis 6).
      - Returns exact continuous per-layer bit rates (r_K, r_V) directly consumable by
        `find_kmax_for_rate(D, r)` at 1/D-bit granularity (zero mixed-radix snapping loss).
    """
    if key_sensitivities is None or value_sensitivities is None:
        delta = 0.25 * math.log2(max(gamma_global, 1e-12))
        rk = float(np.clip(target_avg_bits + delta, min_rate, max_rate))
        rv = float(np.clip(target_avg_bits - delta, min_rate, max_rate))
        return [rk], [rv]

    num_layers = len(key_sensitivities)
    if len(value_sensitivities) != num_layers or num_layers == 0:
        raise ValueError("key_sensitivities and value_sensitivities must have the same non-zero length.")

    key_g = np.maximum(np.asarray(key_sensitivities, dtype=np.float64), 1e-30) ** fisher_power
    val_g = np.maximum(np.asarray(value_sensitivities, dtype=np.float64), 1e-30) ** fisher_power
    key_gm = math.exp(float(np.mean(np.log(key_g))))
    val_gm = math.exp(float(np.mean(np.log(val_g))))

    delta = 0.25 * math.log2(max(gamma_global, 1e-12))
    rK_bar = target_avg_bits + delta
    rV_bar = target_avg_bits - delta

    rK = np.clip(rK_bar + 0.5 * np.log2(key_g / key_gm), min_rate, max_rate)
    rV = np.clip(rV_bar + 0.5 * np.log2(val_g / val_gm), min_rate, max_rate)
    # Exact budget projection onto mean(rK) + mean(rV) = 2 * target_avg_bits
    all_r = np.concatenate([rK, rV])
    for _ in range(16):
        diff = float(np.mean(all_r)) - target_avg_bits
        if abs(diff) < 1e-9:
            break
        all_r = np.clip(all_r - diff, min_rate, max_rate)
    return all_r[:num_layers].tolist(), all_r[num_layers:].tolist()

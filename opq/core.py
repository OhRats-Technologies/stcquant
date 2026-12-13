"""
OPQuant Core: Conformal Symmetry CO(D) & Exact Reverse Water-Filling
====================================================================
Minimal, zero-LUT, zero-calibration foundation for Platonic OPQuant:

  1. Conformal Symmetry CO(D) = O(D) x R^x (Axes 1 & 3):
     * Zero-storage O(D log D) global orthonormal transforms:
         - D = 2^k:     Fast Walsh-Hadamard Transform (FWHT), max|H_ij| = 1 / sqrt(D).
         - D = 3 * 2^k: Kronecker-Householder H_3 (x) FWHT_{D/3}, max|H_ij| = 2 / sqrt(3D).
         - 2-stage RHT (H Sigma_2 H Sigma_1): provably minimal stage count matching
           dense Haar fourth-moment block-norm variance to 1 + 2/D on single-channel
           spikes (`two_stage_rht_spike_fourth_moment`).
     * Affine-conformal Key gauge centering (`center_keys_prefix`, zero extra bits).
     * Exact rational conformal scale (`apply_scale_invariant`, `optimal_scale_rational`):
         s*(mu) = <y, c> (1 + mu) / (||c||^2 + mu <y, c>^2 / ||y||^2),   mu in [0, inf],
       attaining the unique global optimum of NMSE(s) + mu * Bias(s)^2 and the exact
       Joint Pareto Wall W(R, mu) (mu = 0: s_mse; mu = inf: exact zero-bias s_ip).

  2. Exact All-Rate Spectral Water-Filling (Axes 2 & 6):
     * Exact two-probe global K/V sensitivity estimator (`estimate_gamma_two_probe`).
     * Exact O(L log L) all-rate KKT reverse water-filling (`solve_waterfilling_rates`,
       `exact_all_rate_reverse_waterfilling`) with zero arbitrary rate-clipping bounds.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


# ==============================================================================
# 1. Conformal Symmetry CO(D) = O(D) x R^x (Axes 1 & 3)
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
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> list[torch.Tensor]:
    """
    Generate deterministic Rademacher +/-1 sign vectors for the provably minimal
    2-stage RHT (H Sigma_2 H Sigma_1, `two_stage_rht_spike_fourth_moment`).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    return [
        torch.where(torch.rand(dim, generator=gen, device=device) < 0.5, -1.0, 1.0)
        for _ in range(2)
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
      - signs=[s_1, s_2]: 2-stage RHT  H Sigma_2 H Sigma_1.
    """
    if not signs:
        return _apply_base_transform(x)
    cur = x
    for s in signs:
        cur = _apply_base_transform(cur * s.to(cur.device, cur.dtype))
    return cur


def apply_inverse_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """Exact inverse of `apply_transform`: Sigma_1 H Sigma_2 H."""
    if not signs:
        return _apply_base_transform(x)
    cur = x
    for s in reversed(signs):
        cur = _apply_base_transform(cur) * s.to(cur.device, cur.dtype)
    return cur


def center_keys_prefix(
    keys: torch.Tensor,
    skip_sinks: int,
    window: int,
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


def apply_scale_invariant(target: torch.Tensor, code: torch.Tensor, mu: float = 0.0) -> torch.Tensor:
    """
    Exact rational conformal scale (`optimal_scale_rational`, `joint_pareto_wall`):
      s*(mu) = argmin_s [ NMSE(y, s c) + mu * Bias(y, s c)^2 ]
             = <y, c> (1 + mu) / (||c||^2 + mu * <y, c>^2 / ||y||^2),   mu in [0, inf].
      - mu = 0.0:          s_mse = <y, c> / ||c||^2     (unique global MSE minimum)
      - 0 < mu < inf:      exact interior Joint Pareto Wall optimum W(R, mu)
      - mu = float("inf"): s_ip  = ||y||^2 / <y, c>     (unique zero-bias self-IP optimum)
    """
    if mu < 0.0 or math.isnan(mu):
        raise ValueError(f"mu must be >= 0.0 (or +inf), got {mu}.")
    inner_prod = (target * code).sum(dim=-1, keepdim=True)
    code_norm_sq = (code * code).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    if mu == 0.0:
        scale = inner_prod / code_norm_sq
    elif math.isinf(mu):
        target_norm_sq = (target * target).sum(dim=-1, keepdim=True)
        denom = torch.where(inner_prod >= 0.0, inner_prod.clamp(min=1e-12), inner_prod.clamp(max=-1e-12))
        scale = target_norm_sq / denom
    else:
        target_norm_sq = (target * target).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        denom = (code_norm_sq + mu * (inner_prod * inner_prod) / target_norm_sq).clamp(min=1e-12)
        scale = inner_prod * (1.0 + mu) / denom
    return scale * code


# ==============================================================================
# 2. Exact All-Rate Spectral Water-Filling (Axes 2 & 6)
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


def _exact_kkt_reverse_waterfilling(log2_lam: np.ndarray, total_bits: float) -> np.ndarray:
    """
    Exact O(n log n) KKT solution to `exact_all_rate_reverse_waterfilling`:
      r_i*(theta) = max(0, (1/2) * (log2(lam_i) - log2(theta))),   sum_i r_i* = total_bits.
    Zero iterations and zero arbitrary min/max clipping bounds.
    """
    n = log2_lam.size
    if total_bits <= 0.0:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(log2_lam)
    s_lam = log2_lam[order]
    # Suffix sums of sorted log2(lam)
    suffix_sum = np.cumsum(s_lam[::-1])[::-1]
    log2_theta = float(s_lam[0]) - 2.0 * total_bits / n
    for k in range(n):
        m = n - k
        cand = float(suffix_sum[k] - 2.0 * total_bits) / m
        if cand < float(s_lam[k]) and (k == 0 or float(s_lam[k - 1]) <= cand + 1e-15):
            log2_theta = cand
            break
    return np.maximum(0.0, 0.5 * (log2_lam - log2_theta))


def solve_waterfilling_rates(
    target_avg_bits: float,
    gamma_global: float,
    key_sensitivities: Sequence[float] | None = None,
    value_sensitivities: Sequence[float] | None = None,
    *,
    fisher_power: float = 1.0,
) -> tuple[list[float], list[float]]:
    """
    Exact all-rate Meso + Macro Hierarchical Reverse Water-Filling
    (`hierarchical_waterfilling_master` & `exact_all_rate_reverse_waterfilling`):
      - Decouples global K/V sensitivity ratio `gamma_global` (Axis 2) from normalized
        per-layer sensitivities (Axis 6), forming effective mode variances:
          lam_{K,l} = sqrt(gamma_global) * (g_{K,l}^p / GM(g_K^p)),
          lam_{V,l} = (1 / sqrt(gamma_global)) * (g_{V,l}^p / GM(g_V^p)).
      - Solves the exact KKT water-level theta in O(L log L) time:
          r_i*(theta) = max(0, (1/2) log2(lam_i / theta)),   mean(r) = target_avg_bits.
        Inactive modes naturally prune to 0.0 bits with no arbitrary min/max rate clips.
      - `fisher_power = 1.0` is the noiseless theorem optimum; pass `fisher_power < 1`
        for Wiener shrinkage under noisy gradient proxies (`OPQ/Shrinkage.lean`).
    """
    if target_avg_bits < 0.0:
        raise ValueError(f"target_avg_bits must be >= 0.0, got {target_avg_bits}.")
    log2_sqrt_gamma = 0.5 * math.log2(max(gamma_global, 1e-30))
    if key_sensitivities is None or value_sensitivities is None:
        log2_lam = np.array([log2_sqrt_gamma, -log2_sqrt_gamma], dtype=np.float64)
        r = _exact_kkt_reverse_waterfilling(log2_lam, 2.0 * float(target_avg_bits))
        return [float(r[0])], [float(r[1])]

    num_layers = len(key_sensitivities)
    if len(value_sensitivities) != num_layers or num_layers == 0:
        raise ValueError("key_sensitivities and value_sensitivities must have the same non-zero length.")

    log2_gK = fisher_power * np.log2(np.maximum(np.asarray(key_sensitivities, dtype=np.float64), 1e-30))
    log2_gV = fisher_power * np.log2(np.maximum(np.asarray(value_sensitivities, dtype=np.float64), 1e-30))
    log2_lamK = log2_sqrt_gamma + (log2_gK - float(np.mean(log2_gK)))
    log2_lamV = -log2_sqrt_gamma + (log2_gV - float(np.mean(log2_gV)))
    log2_all = np.concatenate([log2_lamK, log2_lamV])

    all_r = _exact_kkt_reverse_waterfilling(log2_all, float(target_avg_bits) * log2_all.size)
    return all_r[:num_layers].tolist(), all_r[num_layers:].tolist()

"""
Conformal Transforms, Rational Optimal Scaling, and All-Rate Reverse Water-Filling
==================================================================================
Pure mathematical operators for online quantization:
  * Zero-storage O(D log D) orthonormal transforms:
      - Fast Walsh-Hadamard Transform (FWHT) for D = 2^k
      - Kronecker Householder-Hadamard H_3 (x) FWHT_{D/3} for D = 3 * 2^k
      - Minimal 2-stage Randomized Hadamard Transform (H Sigma_2 H Sigma_1)
  * Softmax-invariant per-head key centering (`center_keys_prefix`).
  * Rational optimal scale s*(mu) minimizing NMSE(s) + mu * Bias(s)^2
    (`apply_scale_invariant`): mu = 0 gives s_mse; mu = +inf gives unbiased s_ip.
  * Two-probe sensitivity ratio recovery (`estimate_gamma_two_probe`) and exact
    O(L log L) all-rate KKT reverse water-filling (`solve_waterfilling_rates`).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch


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
    """Generate deterministic Rademacher +/-1 sign vectors for the 2-stage RHT."""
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
    Forward zero-storage orthonormal transform:
      - signs=None: symmetric involutive FWHT (D = 2^k) or H_3 (x) FWHT (D = 3 * 2^k).
      - signs=[s_1, s_2]: 2-stage RHT  H Sigma_2 H Sigma_1.
    Uses the fused single-kernel Triton butterfly implementation on CUDA when available.
    """
    if x.is_cuda:
        from .triton_kernels import fused_orthonormal_triton
        out = fused_orthonormal_triton(x, signs, inverse=False)
        if out is not None:
            return out
    if not signs:
        return _apply_base_transform(x)
    cur = x
    for s in signs:
        cur = _apply_base_transform(cur * s.to(cur.device, cur.dtype))
    return cur


def apply_inverse_transform(x: torch.Tensor, signs: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """Exact inverse of `apply_transform`: Sigma_1 H Sigma_2 H."""
    if x.is_cuda:
        from .triton_kernels import fused_orthonormal_triton
        out = fused_orthonormal_triton(x, signs, inverse=True)
        if out is not None:
            return out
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
    Subtract a constant per-head prefix mean c_K from key vectors.
    Because shifting every key by a constant vector adds a constant to all query-key
    logits, softmax attention weights remain strictly invariant while DC energy is removed.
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
    Rational optimal scale minimizing NMSE(y, s c) + mu * Bias(y, s c)^2:
      s*(mu) = <y, c> (1 + mu) / (||c||^2 + mu * <y, c>^2 / ||y||^2),   mu in [0, inf].
      - mu = 0.0:          s_mse = <y, c> / ||c||^2  (unique global MSE optimum)
      - 0 < mu < inf:      unique interior optimum on the Joint Pareto Wall W(R, mu)
      - mu = float("inf"): s_ip  = ||y||^2 / <y, c>  (unique zero-bias self-IP optimum)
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


def estimate_gamma_two_probe(
    loss_a: float,
    loss_b: float,
    bK_a: float,
    bV_a: float,
    bK_b: float,
    bV_b: float,
) -> float:
    """
    Recover the global Key/Value sensitivity ratio gamma = A_K / A_V from two
    validation probes (bK_a, bV_a) and (bK_b, bV_b) under D(bK, bV) = A_K 4^-bK + A_V 4^-bV.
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
    Exact O(n log n) KKT solution to reverse water-filling:
      r_i*(theta) = max(0, (1/2) * (log2(lam_i) - log2(theta))),   sum_i r_i* = total_bits.
    """
    n = log2_lam.size
    if total_bits <= 0.0:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(log2_lam)
    s_lam = log2_lam[order]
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
    Exact all-rate KKT reverse water-filling across Key/Value tensors and layers:
      lam_{K,l} = sqrt(gamma_global) * (g_{K,l}^p / GM(g_K^p)),
      lam_{V,l} = (1 / sqrt(gamma_global)) * (g_{V,l}^p / GM(g_V^p)).
    Returns continuous per-layer rates (r_K, r_V) with mean equal to `target_avg_bits`
    and natural zero-bit pruning for inactive modes (no arbitrary rate clips).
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


@torch.no_grad()
def absorb_hadamard_wv_wo(
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Offline head-wise Hadamard absorption into attention projection weights (QuaRot / KVarN Fig. 7):
      - W_v' = (I_{H_kv} (x) H_{head_dim}) W_v   so V = x W_v'^T is already Hadamard-rotated
      - W_o' = W_o (I_{H_q} (x) H_{head_dim})    so attention output in rotated space maps directly back
    Because H is orthonormal and involutive (H^{-1} = H^T = H), V requires zero online transforms
    and attention executes directly in rotated space with zero inverse transforms on K or V.
    Assumes standard PyTorch Linear weight shapes:
      w_v: (H_kv * head_dim, hidden_dim), w_o: (hidden_dim, H_q * head_dim).
    """
    if not _is_power_of_two(head_dim):
        raise ValueError(f"head_dim must be a power of two for FWHT absorption, got {head_dim}.")
    n_kv = w_v.shape[0] // head_dim
    n_q = w_o.shape[1] // head_dim
    # W_v' = H @ W_v along each head's output rows: transpose -> apply FWHT on last dim -> transpose back
    wv_rot = (
        fwht_power_of_two(w_v.float().view(n_kv, head_dim, -1).transpose(1, 2))
        .transpose(1, 2)
        .reshape_as(w_v)
        .to(w_v.dtype)
    )
    # W_o' = W_o @ H along each head's input columns: apply FWHT directly on head_dim
    wo_rot = (
        fwht_power_of_two(w_o.float().view(w_o.shape[0], n_q, head_dim))
        .reshape_as(w_o)
        .to(w_o.dtype)
    )
    return wv_rot, wo_rot

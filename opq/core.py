"""
OPQuant Unified Library: Three Orthogonal Pillars Covering All Six Quantization Axes
====================================================================================
Implements the unified operator Q_OPQ governed by three mathematical mechanisms:

  Pillar I — Isotropy & Projection Geometry (Axes 1 & 3):
    * Zero-storage O(D log D) global orthonormal transforms:
        - D = 2^k:     Fast Walsh-Hadamard Transform (FWHT), max|H_ij| = 1 / sqrt(D).
        - D = 3 * 2^k: Kronecker-Householder H_3 (x) FWHT_{D/3}, max|H_ij| = 2 / sqrt(3D).
        - 2-stage RHT (H Sigma_2 H Sigma_1): guarantees universal chi_8 block-norm
          concentration even on single-channel spike layers (zero data calibration).
    * Continuous ray-scaling invariant s(lam) = s_mse^(1 - lam) * s_ip^lam for lam in [0, 1].

  Pillar II — Conformal Lattice Packing (Axis 4 + Conformal Obstruction):
    * Pure conformal Conway-Sloane nested Voronoi codes E_8 / q E_8 (zero LUT, zero radial
      cell squashing, exact q^8 bijection for any integer radix q >= 2) plus Shell-1 at q = 2.
    * Scalar m = 1 Gaussian Lloyd-Max fallback (with exact integer-ratio snap at b = 2).

  Pillar III — Hierarchical Water-Filling (Axes 2, 5 & 6 Unified):
    * Micro-scale (Axis 5): Rank-Partitioned Water-Filled E_8 (fixed-Delta variable-radix
      across M = D / 8 blocks per head/vector; 100% fixed-rate, zero zstd, 1x E_8 decode
      per block, calibrated once on synthetic N(0, I_D)).
    * Meso + Macro scale (Axes 2 & 6): Decoupled global K/V split (two-probe gamma) +
      zero-sum per-layer Fisher water-filling under the same weighted AM-GM / KKT law.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
import torch


# ==============================================================================
# PILLAR I: Isotropy & Projection Geometry (Axes 1 & 3)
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
      - signs=[s_1, ..., s_k]: k-stage RHT  H Sigma_k ... H Sigma_1 (2-stage default
        ensures universal chi_8 block norms even on single-channel spike outliers).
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


def apply_scale_invariant(target: torch.Tensor, code: torch.Tensor, lam: float = 0.0) -> torch.Tensor:
    """Axis 3 continuous ray-scaling invariant s(lam) = s_mse^(1 - lam) * s_ip^lam."""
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


# ==============================================================================
# PILLAR II: Conformal Lattice Packing (Axis 4 + Conformal Obstruction)
# ==============================================================================

def build_e8_basis() -> tuple[np.ndarray, np.ndarray]:
    """Unimodular generator matrix B for E_8 (det B = 1) and its exact inverse B^{-1}."""
    basis = np.eye(8, dtype=np.float64)
    basis[0, 0] = 2.0
    for row in range(1, 7):
        basis[row, row - 1] = -1.0
    basis[7, :] = 0.5
    return basis, np.linalg.inv(basis)


def build_voronoi_tie_breaker(scale: float = 1e-3) -> np.ndarray:
    """Irrationally proportioned tie-breaker ensuring exact q^8 bijection on q * V(E_8)."""
    primes = np.array([2, 3, 5, 7, 11, 13, 17, 19], dtype=np.float64)
    return scale / np.sqrt(primes)


E8_BASIS_NP, E8_BASIS_INV_NP = build_e8_basis()
VORONOI_TIE_BREAKER_NP = build_voronoi_tie_breaker()


def decode_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in D_8 = {z in Z^8 : sum(z) is even}."""
    rounded = torch.round(x)
    odd = (rounded.sum(dim=-1).long() & 1).bool()
    if odd.any():
        residual = x - rounded
        worst = residual.abs().argmax(dim=-1)
        worst_res = residual.gather(-1, worst.unsqueeze(-1)).squeeze(-1)
        step = torch.where(worst_res >= 0, 1.0, -1.0)
        rounded = rounded.clone()
        rounded[odd, worst[odd]] += step[odd]
    return rounded


def decode_e8(x: torch.Tensor) -> torch.Tensor:
    """Exact Conway-Sloane nearest point in E_8 = D_8 U (D_8 + 1/2)."""
    cand_int = decode_d8(x)
    cand_half = decode_d8(x - 0.5) + 0.5
    dist_int = ((x - cand_int) ** 2).sum(dim=-1)
    dist_half = ((x - cand_half) ** 2).sum(dim=-1)
    return torch.where((dist_int <= dist_half).unsqueeze(-1), cand_int, cand_half)


def decode_e8_shell1(y: torch.Tensor) -> torch.Tensor:
    """Exact nearest root on E_8 Shell-1 (240 roots of norm^2 = 2, 1.0 b/dim)."""
    _, top2_idx = y.abs().topk(2, dim=-1)
    cand_a = torch.zeros_like(y)
    cand_a.scatter_(-1, top2_idx, torch.sign(y.gather(-1, top2_idx)))
    dot_a = (y * cand_a).sum(dim=-1)

    cand_b = torch.where(y >= 0, 0.5, -0.5)
    odd_neg = ((cand_b < 0).sum(dim=-1) & 1).bool()
    if odd_neg.any():
        smallest = y.abs().argmin(dim=-1)
        cand_b = cand_b.clone()
        cand_b[odd_neg, smallest[odd_neg]] *= -1.0
    dot_b = (y * cand_b).sum(dim=-1)
    return torch.where((dot_a >= dot_b).unsqueeze(-1), cand_a, cand_b)


@lru_cache(maxsize=16)
def compute_gaussian_lloyd_max(
    num_bits: int,
    integer_ratio_2bit: bool = True,
    max_iters: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Optimal 2^num_bits 1D Gaussian Lloyd-Max centroids (integer-ratio snap at b=2)."""
    if num_bits == 2 and integer_ratio_2bit:
        return np.array([-10.0, -3.0, 3.0, 10.0], dtype=np.float64) * 0.15104176
    num_levels = 1 << num_bits
    centroids = np.linspace(-(1.5 + 0.5 * num_bits), 1.5 + 0.5 * num_bits, num_levels, dtype=np.float64)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    inv_sqrt_2 = 1.0 / math.sqrt(2.0)
    for _ in range(max_iters):
        mid = 0.5 * (centroids[:-1] + centroids[1:])
        cdf_m = 0.5 * (1.0 + np.vectorize(math.erf)(mid * inv_sqrt_2))
        pdf_m = inv_sqrt_2pi * np.exp(-0.5 * mid * mid)
        mass = np.maximum(np.concatenate((cdf_m, [1.0])) - np.concatenate(([0.0], cdf_m)), 1e-15)
        updated = (np.concatenate(([0.0], pdf_m)) - np.concatenate((pdf_m, [0.0]))) / mass
        if np.max(np.abs(updated - centroids)) < tol:
            return updated
        centroids = updated
    return centroids


# ==============================================================================
# PILLAR III: Hierarchical Water-Filling (Axes 2, 5 & 6 Unified)
# ==============================================================================

@dataclass(frozen=True)
class RankPartitionSpec:
    """
    Micro-scale (Axis 5) fixed-rate Rank-Partitioned Water-Filled E_8 specification:
      - `counts`: fixed number of 8D blocks in each norm-rank shell (sum == D // 8)
      - `radices`: increasing integer radices q_1 <= ... <= q_k (water-filled to block norm)
      - `deltas`: conformal lattice step per shell (near-constant by Theorem 4 duality),
                  calibrated strictly on synthetic N(0, I_D) with zero data peeking.
    """
    counts: tuple[int, ...]
    radices: tuple[int, ...]
    deltas: tuple[float, ...]

    def exact_bpe(self, include_fp16_row_scale: bool = False) -> float:
        nb = sum(self.counts)
        dim = 8 * nb
        lat_bits = sum(c * math.log2(q) for c, q in zip(self.counts, self.radices)) / nb
        log2_multinom = math.lgamma(nb + 1) / math.log(2) - sum(
            math.lgamma(c + 1) / math.log(2) for c in self.counts
        )
        comb_bits = math.ceil(log2_multinom) / dim
        return lat_bits + comb_bits + ((16.0 / dim) if include_fp16_row_scale else 0.0)


# Pre-calibrated zero-data synthetic N(0, I_128) Rank-WF E_8 presets for D=128 LLM heads
DEFAULT_RANK_WF_128: dict[str, RankPartitionSpec] = {
    "r20": RankPartitionSpec((10, 6),      (3, 5),          (1.07282, 0.98716)),
    "r22": RankPartitionSpec((6, 6, 4),    (3, 4, 5),       (0.97987, 0.96303, 1.00842)),
    "r26": RankPartitionSpec((6, 6, 4),    (4, 6, 8),       (0.73490, 0.64202, 0.63026)),
    "r29": RankPartitionSpec((5, 6, 4, 1), (5, 7, 9, 12),   (0.59366, 0.54896, 0.52691, 0.46698)),
    "r32": RankPartitionSpec((5, 6, 4, 1), (6, 8, 10, 14),  (0.47410, 0.46112, 0.47422, 0.41767)),
    "r35": RankPartitionSpec((5, 6, 4, 1), (8, 10, 12, 16), (0.37104, 0.36890, 0.39518, 0.36546)),
    "r38": RankPartitionSpec((5, 6, 4, 1), (9, 12, 16, 22), (0.32981, 0.32022, 0.29639, 0.26579)),
    "r40": RankPartitionSpec((5, 6, 4, 1), (10, 14, 18, 24),(0.29683, 0.27448, 0.26345, 0.25379)),
    "r42": RankPartitionSpec((4, 6, 5, 1), (12, 16, 20, 26),(0.23892, 0.23086, 0.23533, 0.23427)),
    "r46": RankPartitionSpec((5, 6, 4, 1), (15, 21, 28, 36),(0.20613, 0.18299, 0.17642, 0.16920)),
    "r50": RankPartitionSpec((5, 6, 4, 1), (20, 28, 36, 48),(0.15460, 0.14273, 0.13722, 0.13197)),
}


@dataclass(frozen=True)
class OPQConfig:
    """Unified 3-pillar quantization configuration."""
    radix: int = 8
    lattice_dim: int = 8                             # 8 for conformal E_8; 1 for scalar Lloyd-Max
    group_size: int = 0                              # 0 => full vector/head; else block size g
    lam: float = 0.0                                 # Pillar I Axis-3 scale: 0=s_mse, 0.5=s_norm, 1=s_ip
    rank_partition: RankPartitionSpec | None = None  # Pillar III micro-scale Rank-WF E_8


class OPQuantizer:
    """Unified OPQuant operator combining all three orthogonal pillars."""

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.basis = torch.tensor(E8_BASIS_NP, dtype=torch.float32, device=self.device)
        self.basis_inv = torch.tensor(E8_BASIS_INV_NP, dtype=torch.float32, device=self.device)
        self.deep_hole = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.zero_shift = torch.zeros(8, dtype=torch.float32, device=self.device)
        self.tie_breaker = torch.tensor(VORONOI_TIE_BREAKER_NP, dtype=torch.float32, device=self.device)

    def voronoi_e8_conformal(self, u: torch.Tensor, radix: int) -> torch.Tensor:
        """
        Pillar II: Pure conformal Conway-Sloane nested Voronoi quantizer E_8 / q E_8.
        Zero radial cell squashing, zero LUT, exact mod-q integer bijection.
        """
        if radix == 2:
            return decode_e8_shell1(u)
        dev = u.device
        shift = (self.deep_hole if (radix % 2 == 0) else self.zero_shift).to(dev)
        tie = self.tie_breaker.to(dev)
        B = self.basis.to(dev)
        B_inv = self.basis_inv.to(dev)

        snapped = decode_e8(u + shift) - shift
        is_ov = decode_e8((snapped - tie) / radix).abs().sum(dim=-1) > 1e-5
        if is_ov.any():
            uo = u[is_ov]
            lo = torch.zeros(uo.shape[0], 1, device=dev)
            hi = torch.ones(uo.shape[0], 1, device=dev)
            best = decode_e8(shift.unsqueeze(0)).expand_as(uo) - shift
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                cand = decode_e8(uo * mid + shift) - shift
                ok = decode_e8((cand - tie) / radix).abs().sum(dim=-1) < 1e-5
                best = torch.where(ok.unsqueeze(-1), cand, best)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            snapped = snapped.clone()
            snapped[is_ov] = best

        coset = torch.remainder(torch.round((snapped + shift) @ B_inv).long(), radix)
        unfolded = coset.float() @ B - shift
        return unfolded - radix * decode_e8((unfolded - tie) / radix)

    def quantize_rank_wf_e8(
        self,
        rotated_tensor: torch.Tensor,
        spec: RankPartitionSpec,
        lam: float = 0.0,
    ) -> torch.Tensor:
        """
        Pillars II + III: Conformal E_8 + Micro-Scale Rank-Partitioned Water-Filling.
        Sorts the M = D/8 blocks by 8D norm, quantizes each block ONCE on its conformal
        lattice step delta_t with radix q_t, and applies Pillar I scale s(lam).
        """
        orig_shape = rotated_tensor.shape
        dim = orig_shape[-1]
        nb = dim // 8
        if sum(spec.counts) != nb:
            raise ValueError(f"RankPartitionSpec counts sum ({sum(spec.counts)}) != D/8 ({nb}).")

        y = rotated_tensor.float().reshape(-1, dim)
        n = y.shape[0]
        rms = torch.sqrt((y ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
        yb = (y / rms).reshape(n, nb, 8)
        _, sort_idx = torch.sort(torch.linalg.norm(yb, dim=-1), dim=-1)
        ys = torch.gather(yb, 1, sort_idx.unsqueeze(-1).expand(-1, -1, 8))

        cs = torch.empty_like(ys)
        pos = 0
        for cnt, q, delta in zip(spec.counts, spec.radices, spec.deltas):
            sub = ys[:, pos : pos + cnt, :].reshape(-1, 8)
            cs[:, pos : pos + cnt, :] = (delta * self.voronoi_e8_conformal(sub / delta, q)).reshape(n, cnt, 8)
            pos += cnt

        c_blk = torch.empty_like(cs)
        c_blk.scatter_(1, sort_idx.unsqueeze(-1).expand(-1, -1, 8), cs)
        code = c_blk.reshape(n, dim)
        return apply_scale_invariant(y, code, lam).reshape(orig_shape).to(rotated_tensor.dtype)

    def quantize_rotated(self, rotated_tensor: torch.Tensor, cfg: OPQConfig) -> torch.Tensor:
        """Quantize an already-rotated tensor (..., D) across all three pillars."""
        if cfg.rank_partition is not None:
            return self.quantize_rank_wf_e8(rotated_tensor, cfg.rank_partition, lam=cfg.lam)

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
            centroids = torch.tensor(
                compute_gaussian_lloyd_max(num_bits, integer_ratio_2bit=(num_bits == 2)),
                dtype=torch.float32,
                device=rotated_tensor.device,
            )
            midpoints = 0.5 * (centroids[:-1] + centroids[1:])
            code = centroids[torch.bucketize(normalized, midpoints)]
        elif cfg.lattice_dim == 8:
            if group_size % 8 != 0:
                raise ValueError(f"group_size={group_size} must be divisible by 8 for E_8.")
            # Single-shell conformal E_8 fallback (e.g., q=2 Shell-1 or uniform conformal q)
            delta = 1.0 if cfg.radix == 2 else (4.4 / (0.84 * cfg.radix))
            code = (delta * self.voronoi_e8_conformal(normalized.reshape(-1, 8) / delta, cfg.radix)).reshape(-1, group_size)
        else:
            raise ValueError(f"Unsupported lattice_dim={cfg.lattice_dim}; use 1 or 8.")

        return apply_scale_invariant(groups, code, cfg.lam).reshape(orig_shape).to(rotated_tensor.dtype)


@torch.no_grad()
def calibrate_rank_wf_e8(
    dim: int,
    counts: tuple[int, ...],
    radices: tuple[int, ...],
    num_vectors: int = 16_000,
    device: torch.device | str = "cpu",
    seed: int = 2026,
) -> RankPartitionSpec:
    """
    Zero-data synthetic N(0, I_D) calibration of conformal steps `deltas` for any
    Rank-Partitioned Water-Filled E_8 configuration (counts, radices).
    """
    nb = dim // 8
    if sum(counts) != nb:
        raise ValueError(f"sum(counts)={sum(counts)} must equal D/8={nb}.")
    dev = torch.device(device)
    quant = OPQuantizer(dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(num_vectors, dim, generator=gen, device=dev)
    x = x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True))
    xb = x.reshape(num_vectors, nb, 8)
    _, sidx = torch.sort(torch.linalg.norm(xb, dim=-1), dim=-1)
    xs = torch.gather(xb, 1, sidx.unsqueeze(-1).expand(-1, -1, 8))

    deltas: list[float] = []
    pos = 0
    for cnt, q in zip(counts, radices):
        sub = xs[:, pos : pos + cnt, :].reshape(-1, 8)
        r_ref = torch.quantile(torch.linalg.norm(sub, dim=-1), 0.992).item()
        d0 = r_ref / (0.84 * q)
        best_e, best_d = math.inf, d0
        for mult in np.linspace(0.76, 1.16, 11):
            dv = float(d0 * mult)
            rec = dv * quant.voronoi_e8_conformal(sub / dv, q)
            err = ((sub - rec) ** 2).mean().item()
            if err < best_e:
                best_e, best_d = err, dv
        deltas.append(round(best_d, 5))
        pos += cnt
    return RankPartitionSpec(tuple(counts), tuple(radices), tuple(deltas))


def solve_hierarchical_waterfilling(
    gamma_global: float,
    key_sensitivities: Sequence[float],
    value_sensitivities: Sequence[float],
    target_avg_payload_bits: float,
    fisher_power: float = 0.5,
    allowed_rates: Sequence[float] | None = None,
    allowed_radices: Iterable[int] = (2, 3, 4, 5, 6, 8, 12, 16, 32),
) -> tuple[list[int], list[int], float]:
    """
    Pillar III Meso + Macro Water-Filling Allocator (`hierarchical_waterfilling_master`):
      Decouples global K/V sensitivity `gamma_global` (Axis 2) from zero-sum per-layer
      offsets (Axis 6) and snaps onto either discrete bit rates `allowed_rates` (returning
      level indices) or discrete radices `allowed_radices` (returning radix values).
    """
    num_layers = len(key_sensitivities)
    if len(value_sensitivities) != num_layers or num_layers == 0:
        raise ValueError("key_sensitivities and value_sensitivities must be non-empty and equal length.")

    key_g = np.maximum(np.asarray(key_sensitivities, dtype=np.float64), 1e-30)
    val_g = np.maximum(np.asarray(value_sensitivities, dtype=np.float64), 1e-30)
    key_gm = math.exp(float(np.mean(np.log(key_g))))
    val_gm = math.exp(float(np.mean(np.log(val_g))))

    combined_g = np.concatenate([
        gamma_global * ((key_g / key_gm) ** fisher_power),
        (val_g / val_gm) ** fisher_power,
    ])
    global_gm = math.exp(float(np.mean(np.log(combined_g))))
    cont_bits = target_avg_payload_bits + 0.5 * np.log2(combined_g / global_gm)

    if allowed_rates is not None:
        bit_levels = sorted(float(b) for b in allowed_rates)
        labels = list(range(len(bit_levels)))
    else:
        radices = sorted(allowed_radices)
        bit_levels = [math.log2(q) for q in radices]
        labels = radices

    idx = np.array([int(np.argmin([abs(b - lvl) for lvl in bit_levels])) for b in cont_bits], dtype=int)
    num_tensors = 2 * num_layers
    target_total = num_tensors * target_avg_payload_bits

    for _ in range(4 * num_tensors):
        cur_total = sum(bit_levels[i] for i in idx)
        if abs(cur_total - target_total) < 0.05:
            break
        if cur_total > target_total:
            best = None
            for u in range(num_tensors):
                if idx[u] > 0:
                    db = bit_levels[idx[u]] - bit_levels[idx[u] - 1]
                    dd = combined_g[u] * (4.0 ** (-bit_levels[idx[u] - 1]) - 4.0 ** (-bit_levels[idx[u]]))
                    score = dd / max(db, 1e-9)
                    if best is None or score < best[0]:
                        best = (score, u)
            if best is None:
                break
            idx[best[1]] -= 1
        else:
            best = None
            for u in range(num_tensors):
                if idx[u] + 1 < len(bit_levels):
                    db = bit_levels[idx[u] + 1] - bit_levels[idx[u]]
                    dd = combined_g[u] * (4.0 ** (-bit_levels[idx[u]]) - 4.0 ** (-bit_levels[idx[u] + 1]))
                    score = dd / max(db, 1e-9)
                    if best is None or score > best[0]:
                        best = (score, u)
            if best is None:
                break
            idx[best[1]] += 1

    avg_b = float(sum(bit_levels[i] for i in idx) / num_tensors)
    return [labels[i] for i in idx[:num_layers]], [labels[i] for i in idx[num_layers:]], avg_b


# Backwards-compatible alias
solve_decoupled_kkt = solve_hierarchical_waterfilling

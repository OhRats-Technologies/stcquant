"""Pure functional Rate-Distortion & Everett allocation formulas (single source of truth).

Every function here is stateless, side-effect-free, and directly mirrors our
Lean 4 proofs (`lean/Water/Codec/OperatingPoints.lean`, `lean/Water/Allocation/Lagrangian.lean`,
`lean/Water/Allocation/EnergyDensity.lean`). All callers (`water/planning/size_math.py`,
`water/codecs/ectcq.py`, `water_server/analyze.py`) import from this module so formulas
are never duplicated or allowed to drift.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence, Tuple

from water.codecs.codegen import CODEC_SPECS, PACKABLE_DENSE_RATES

RATE_MSE: Mapping[float, float] = {r: spec.mse for r, spec in CODEC_SPECS.items()}


def gaussian_shannon_mse(rate_bpw: float) -> float:
    """Gaussian rate-distortion lower bound D_Shannon(R) = 4^(-R) (0.0 at lossless 16b)."""
    if rate_bpw >= 16.0:
        return 0.0
    return 4.0 ** (-float(rate_bpw))


def mse_to_snr_db(mse: float, lossless_cap_db: float = 60.0) -> float:
    """Convert normalized MSE to Signal-to-Noise Ratio in dB: -10 * log10(MSE)."""
    return (-10.0 * math.log10(mse)) if mse > 1e-12 else lossless_cap_db


def shannon_gap_db(actual_mse: float, shannon_mse: float) -> float:
    """Codec overhead above the Gaussian rate-distortion limit in dB: 10 * log10(D / D_Shannon)."""
    if actual_mse <= 1e-12 or shannon_mse <= 1e-12:
        return 0.0
    return max(0.0, 10.0 * math.log10(actual_mse / shannon_mse))


def weighted_shannon_gap_db(
    unit_rates_energies: Iterable[Tuple[float, float]],
    rate_mse: Mapping[float, float] = RATE_MSE,
) -> float:
    """Exact per-unit energy-weighted Shannon gap across quantized (<16.0b) units.

    Computes 10 * log10(sum_u E_u * D(r_u) / sum_u E_u * 4^(-r_u)).
    Strictly positive whenever any unit is quantized; 0.0 dB only at lossless 16.0b.
    """
    q_dist = 0.0
    q_shannon = 0.0
    for r, energy in unit_rates_energies:
        if r < 16.0:
            q_dist += energy * rate_mse[r]
            q_shannon += energy * gaussian_shannon_mse(r)
    return shannon_gap_db(q_dist, q_shannon)


def interp_operating_point_mse(
    rate_bpw: float,
    rates: Sequence[float] = PACKABLE_DENSE_RATES,
    rate_mse: Mapping[float, float] = RATE_MSE,
) -> float:
    """Achievable discrete uniform time-sharing MSE (linear convex hull of operating points)."""
    if rate_bpw <= rates[0]:
        return rate_mse[rates[0]]
    if rate_bpw >= rates[-1]:
        return rate_mse[rates[-1]]
    for r0, r1 in zip(rates, rates[1:]):
        if r0 <= rate_bpw <= r1:
            t = (rate_bpw - r0) / max(1e-9, r1 - r0)
            return (1.0 - t) * rate_mse[r0] + t * rate_mse[r1]
    return rate_mse[rates[0]]


def codec_mse_for_rate(rate_bpw: float) -> float:
    """Exact MSE from CODEC_SPECS if rate is a discrete operating point, else convex-hull linear interp."""
    if rate_bpw in RATE_MSE:
        return RATE_MSE[rate_bpw]
    return interp_operating_point_mse(rate_bpw)


def everett_uniform_gain_pct(allocated_mse: float, uniform_mse: float) -> float:
    """Percentage of weight MSE saved by Everett allocation vs uniform rate at the same byte budget."""
    if uniform_mse <= 1e-12 or allocated_mse < 0.0:
        return 0.0
    return max(0.0, (1.0 - allocated_mse / uniform_mse) * 100.0)


def kkt_moe_dense_rate_gap(num_experts: int, num_experts_per_tok: int) -> float:
    """Exact KKT gap from lean/Water/Allocation/EnergyDensity.lean (moe_dense_rate_gap):
    r*_dense - r*_moe = 0.5 * log2(E_exp / k_act) at equal active block energy and code factor.
    """
    if num_experts <= 0 or num_experts_per_tok <= 0 or num_experts <= num_experts_per_tok:
        return 0.0
    return 0.5 * math.log2(float(num_experts) / float(num_experts_per_tok))


def pinsker_top1_lower_bound(kl_nats: float) -> float:
    """Rigorous Pinsker lower bound on Top-1 token agreement: 1 - sqrt(KL / 2), in [0, 1]."""
    if kl_nats <= 0.0:
        return 1.0
    return max(0.0, 1.0 - math.sqrt(0.5 * float(kl_nats)))


def predict_decode_tok_s(
    active_weight_bytes: float,
    n_layers: int,
    hbm_gb_s: float,
    per_layer_ms: float = 0.155,
    bw_efficiency: float = 0.95,
) -> float:
    """Roofline + per-layer fixed-overhead decode speed model (tok/s).

    t_tok = n_layers * per_layer_ms + (active_weight_bytes / 1e9) / (bw_efficiency * hbm_gb_s) * 1000.
    Calibrated on RTX 3090 CUDA-graphed Qwen3-4B decode (2.0..6.0 bpw + BF16, <5% error).
    """
    if hbm_gb_s <= 0.0:
        return 0.0
    eff_bw_bytes_per_ms = bw_efficiency * hbm_gb_s * 1e6
    weight_ms = max(0.0, float(active_weight_bytes)) / eff_bw_bytes_per_ms
    fixed_ms = max(0, int(n_layers)) * max(0.0, float(per_layer_ms))
    total_ms = weight_ms + fixed_ms
    return (1000.0 / total_ms) if total_ms > 1e-6 else 0.0


__all__ = [
    "RATE_MSE",
    "codec_mse_for_rate",
    "everett_uniform_gain_pct",
    "gaussian_shannon_mse",
    "interp_operating_point_mse",
    "kkt_moe_dense_rate_gap",
    "mse_to_snr_db",
    "pinsker_top1_lower_bound",
    "predict_decode_tok_s",
    "shannon_gap_db",
    "weighted_shannon_gap_db",
]

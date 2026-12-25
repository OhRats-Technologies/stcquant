"""Water: Fisher-weighted reverse water-filling allocation with ECTCQ-rANS coding."""
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # read when a Triton kernel compiles

from water.planning.rd_math import (
    RATE_MSE,
    codec_mse_for_rate,
    everett_uniform_gain_pct,
    gaussian_shannon_mse,
    interp_operating_point_mse,
    kkt_moe_dense_rate_gap,
    mse_to_snr_db,
    pinsker_top1_lower_bound,
    predict_decode_tok_s,
    shannon_gap_db,
    weighted_shannon_gap_db,
)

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

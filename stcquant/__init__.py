"""Spherical Tail-Biting Trellis Quantization (`opq`)."""
from .ball_codec import EnumerativeBallCodec, GibbsRANSCodec, exact_ball_log2_card, find_kmax_for_rate
from .conformal import (
    absorb_hadamard_wv_wo,
    apply_inverse_transform,
    apply_scale_invariant,
    apply_transform,
    center_keys_prefix,
    estimate_gamma_two_probe,
    fwht_power_of_two,
    make_rht_signs,
    solve_waterfilling_rates,
)
from .quantizer import SSTCQQuantizer, SphericalTrellisQuantizer
from .trellis import (
    UNGERBOECK_POLYS,
    build_trellis_tables,
    tail_biting_inverse_matrix,
    trellis_decode_antipodal,
    trellis_decode_magnitudes,
    trellis_reconstruct_from_magnitudes,
)

OPQuantizer = SphericalTrellisQuantizer

__all__ = [
    "EnumerativeBallCodec",
    "GibbsRANSCodec",
    "OPQuantizer",
    "SSTCQQuantizer",
    "SphericalTrellisQuantizer",
    "UNGERBOECK_POLYS",
    "absorb_hadamard_wv_wo",
    "apply_inverse_transform",
    "apply_scale_invariant",
    "apply_transform",
    "build_trellis_tables",
    "center_keys_prefix",
    "estimate_gamma_two_probe",
    "exact_ball_log2_card",
    "find_kmax_for_rate",
    "fwht_power_of_two",
    "make_rht_signs",
    "solve_waterfilling_rates",
    "tail_biting_inverse_matrix",
    "trellis_decode_antipodal",
    "trellis_decode_magnitudes",
    "trellis_reconstruct_from_magnitudes",
]

from .fused_attention import (
    STCQuant2SymCodec,
    STCQuantTurboCodec,
    TURBO_UNIVERSAL_MAGS_2B,
    build_minimax_2sym_table,
)
from .auto_compress import (
    STC2WalshLinear,
    absorb_residual_q_butterfly,
    apply_q_butterfly,
    auto_compress_causal_lm,
    ldlq_pack_stc2_walsh,
    solve_global_kl_waterfilling,
)

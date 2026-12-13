"""Compatibility re-export of trellis algebra, ball codec, and quantizer."""
from .ball_codec import EnumerativeBallCodec, GibbsRANSCodec, exact_ball_log2_card, find_kmax_for_rate
from .quantizer import SSTCQQuantizer, SphericalTrellisQuantizer
from .trellis import (
    UNGERBOECK_POLYS,
    build_trellis_tables,
    tail_biting_inverse_matrix,
    trellis_decode_antipodal,
    trellis_decode_magnitudes,
    trellis_reconstruct_from_magnitudes,
)

__all__ = [
    "EnumerativeBallCodec",
    "GibbsRANSCodec",
    "SSTCQQuantizer",
    "SphericalTrellisQuantizer",
    "UNGERBOECK_POLYS",
    "build_trellis_tables",
    "exact_ball_log2_card",
    "find_kmax_for_rate",
    "tail_biting_inverse_matrix",
    "trellis_decode_antipodal",
    "trellis_decode_magnitudes",
    "trellis_reconstruct_from_magnitudes",
]

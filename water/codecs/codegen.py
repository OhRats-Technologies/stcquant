"""Parametric CUDA Kernel Synthesizer for Water (0.0 to 16.0 bpw, Dense + 3D MoE).

Replaces hand-duplicated per-rate CUDA kernels with one unified `SHF.R` bit-stream
synthesizer compiled on-demand via NVRTC and disk-cached per (sm_arch, signature):
  - Low-rate 2D Bitshift-Trellis LUT: 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw
    (2..8 uint32 words/lane, 1-4 KB SMEM half2 LUT, zero materialization Tensor Core MMA)
  - High-rate Scalar RHT: 5.0, 6.0, 8.0 bpw
    (10, 12, 16 uint32 words/lane, zero SMEM LUT, 1-cycle sign-extend + half2 MMA)
  - Exact Lossless: 16.0 bpw (native BF16 passthrough)
  - Supports both Dense (2D) and 3D MoE routed expert kernels from the same unified
    coalesced `(..., 2, B, 32)` uint32 bit-stream layout.

Import surface kept for existing callers. The code lives in `water/codecs/emit.py` (codec ladder, pack
layout, bit-stream emission; shared by all targets) and `water/targets/` (one backend per platform).
"""

from water.codecs.emit import (  # noqa: F401
    ALL_DENSE_RATES,
    ALL_MOE_RATES,
    CODEC_SPECS,
    PACKABLE_DENSE_RATES,
    PACKABLE_MOE_RATES,
    SCALAR_CLIP_SIGMA,
    CodecSpec,
    pack_scalar_rht_pairs,
    pack_symbols_u32,
)
from water.targets.cuda_load import (  # noqa: F401
    choose_k_splits,
    compile_rate_module,
    get_moe_grouped_prefill_fn,
    get_moe_grouped_prefill_i8_fn,
    get_synthesized_fn,
    quantize_codebook_i8,
)
from water.targets.cuda_synth import GROUPED_I8_TOKENS, synthesize_rate_cuda  # noqa: F401

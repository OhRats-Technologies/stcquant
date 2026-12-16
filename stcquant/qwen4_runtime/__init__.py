"""Modular Qwen4-35B-A3B STC2 local inference runtime."""
from . import state
from .state import (
    DENSE_INT8,
    FUSE,
    HC_NORM_FUSED,
    INJECT_CHECK,
    QSA_FAST,
    ROUTER_CHECK,
    ROUTER_FUSED,
    _build_lib,
    _nvcc_bin,
    load_swar_lib,
)
from .experts import (
    _expert_planes,
    _is_silu,
    _off_tensor,
    _signs_f32,
    _to_gpu_abh,
    bitplane_linear,
    expert_linear,
    expert_linear_silu,
    make_experts_forward,
    repack_stack_u,
)
from .engram import (
    ResidentNGramEmbedding,
    StreamedNGramEmbedding,
    TieredNGramEmbedding,
    build_resident_engram,
    build_tiered_engram,
)
from .patches_core import (
    _inject,
    _qsa_prefix_mask,
    patch_hyper,
    patch_inject,
    patch_moe,
    patch_norms,
    patch_qsa,
    patch_router,
)
from .patches_dense import (
    _spherical_kmeans,
    _stack_int8,
    _step_mask,
    build_lmhead_cells,
    dense_int8_gemv,
    patch_attn_decode,
    patch_dense_int8,
    patch_gdn,
    patch_hyper_int8,
    patch_lmhead_cells,
    patch_shared_expert,
    quant_rows_int8,
)
from .loader import _entry, load_model, shard_files
from .session import (
    BENCH_TEXT,
    GraphDecodeSession,
    _cache_tensors,
    _decode_loop,
    _make_static_cache,
    _prefill_static,
    bench,
    generate,
    main,
)

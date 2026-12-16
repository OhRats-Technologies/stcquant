#!/usr/bin/env python3
"""Local runner for the Qwen4-35B-A3B STC2-2.19 checkpoint (OhRats/Qwen4-35B-A3B-STCQuant).

Implementation lives in `stcquant.qwen4_runtime`. This script provides the CLI entry
point and a live attribute proxy so existing benchmarks importing `run_qwen4_stc2_local`
read and mutate shared runtime state (`SIGNS`, `FUSE`, `LMHEAD_CELLS`, `QSA_FAST`, etc.)
identically.

Usage:
  PYTHONPATH=. .venv-exl3/bin/python scripts/run_qwen4_stc2_local.py \
      --model-dir ~/models/Qwen4-35B-A3B-STCQuant \
      --prompt "What is the capital of France? Give the full answer and your reasoning." \
      --max-new-tokens 64
  ... --bench    # prefill 512 / decode 128 timing
"""
import os
import sys
import types

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from stcquant import bitplane  # noqa: E402,F401
from stcquant.conformal import apply_inverse_transform, make_rht_signs  # noqa: E402,F401
from stcquant.fused_attention import STCQuantTurboCodec  # noqa: E402,F401
from stcquant.triton_kernels import (  # noqa: E402,F401
    rotate128_quantize_int8,
    silu_mul_rotate128_quantize_int8,
    stc2_decode_blocks,
)
import stcquant.qwen4_runtime as _rt  # noqa: E402
from stcquant.qwen4_runtime import *  # noqa: E402,F401,F403
from stcquant.qwen4_runtime import state as _state  # noqa: E402
from stcquant.qwen4_runtime.session import main  # noqa: E402

_STATE_ATTRS = frozenset({
    'SIGNS', 'LIBE', 'LIBR', 'LIBROUT', 'LIBH', 'LIBMA', 'LIBD', 'LIBS', 'LIBG', 'LIBA',
    'LIBAP', 'LIBEQ', 'LIBME', 'LIBHS', 'LIBF3', 'LIBHTC', 'LIBAV', '_MOE_STREAM', 'CODEC128',
    'ENG_HS', 'ENG_HT', 'ENG_MAGS', '_OFF_CACHE', '_SIGNS_F32', '_MASK_MEMO',
    'ROUTER_FUSED', 'ROUTER_CHECK', 'INJECT_CHECK', 'DENSE_INT8', 'LMHEAD_CELLS',
    'HC_NORM_FUSED', 'FUSE', 'ENGRAM_HOT', 'QSA_FAST',
})


class _RunnerProxy(types.ModuleType):
    def __getattr__(self, name):
        if name in _STATE_ATTRS:
            return getattr(_state, name)
        if hasattr(_rt, name):
            return getattr(_rt, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in _STATE_ATTRS:
            setattr(_state, name, value)
        else:
            super().__setattr__(name, value)


if __name__ != '__main__':
    _self = sys.modules[__name__]
    _proxy = _RunnerProxy(__name__, __doc__)
    for _k, _v in list(_self.__dict__.items()):
        if _k not in _STATE_ATTRS:
            super(_RunnerProxy, _proxy).__setattr__(_k, _v)
    sys.modules[__name__] = _proxy
else:
    main()

"""Content-hashed nvcc CUDA C++ kernel wrapper for Qwen4-35B-A3B fast inference."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from typing import Optional

import torch

_LIB: Optional[ctypes.CDLL] = None


def _find_nvcc() -> str:
    for cand in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc", "nvcc"):
        if os.path.isfile(cand) or cand == "nvcc":
            return cand
    return "nvcc"


def get_qwen4_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    cu_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "kernels", "qwen4_fast.cu")
    with open(cu_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:10]
    so_path = f"/tmp/libwater_qwen4_fast_{sha}.so"
    if not os.path.isfile(so_path):
        nvcc = _find_nvcc()
        maj, min_ = torch.cuda.get_device_capability()
        arch = f"sm_{maj}{min_}"
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        subprocess.run(
            [nvcc, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", cu_path, "-o", tmp_so],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(so_path)

    u64 = ctypes.c_uint64
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    vp = ctypes.c_void_p

    lib.launch_qwen4_hc_norm.argtypes = [u64, u64, u64, c_f32, c_i32, vp]
    lib.launch_qwen4_hc_mix.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_hc_inj_proj.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_hc_inject.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_gdn_conv_gate_deferred.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        c_i32, c_i32, vp,
    ]
    lib.launch_qwen4_gdn_recurrent_deferred_fusednorm.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        c_f32, u64, c_f32, c_i32, c_i32, vp,
    ]
    lib.launch_qwen4_attn_qkv_prep.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
        c_f32, c_i32, c_i32, c_i32, vp,
    ]
    lib.launch_qwen4_attn_gate_out.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_ple_conv_deferred.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, c_i32, c_i32, vp,
    ]
    lib.launch_qwen4_moe_accum_shared.argtypes = [u64, u64, u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_gdn_ab_proj.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_router_top8.argtypes = [u64, u64, u64, c_i32, c_i32, vp]
    lib.launch_qwen4_hc_prep_tc.argtypes = [u64, u64, u64, u64, u64, u64, u64, c_i32, c_i32, vp]
    lib.launch_qwen4_hc_up_mixed_tc.argtypes = [u64, u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_hc_inject_preact.argtypes = [u64, u64, u64, c_i32, vp]
    lib.launch_qwen4_hc_prep_i8tc.argtypes = [u64, u64, u64, u64, u64, u64, u64, u64, c_i32, c_i32, vp]
    lib.launch_qwen4_hc_up_mixed_i8tc.argtypes = [u64, u64, u64, u64, u64, c_i32, vp]

    _LIB = lib
    return lib

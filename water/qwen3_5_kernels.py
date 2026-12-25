"""NVRTC build and launchers of the four Qwen3.5 kernels in `kernels/qwen3_5_fast.cu`.

Pointers are raw device addresses. `tokens` consecutive tokens are computed in one launch, and a
`*_stride` is the distance between two tokens of an input, in elements.
"""

from __future__ import annotations

from ctypes import c_float, c_int32, c_uint64
from pathlib import Path

import torch

from water.targets.cuda_load import get_source_fn, launch

_SOURCE = Path(__file__).resolve().parent.parent / "kernels" / "qwen3_5_fast.cu"
_GDN_D = 128  # head dimension the kernels are written for


class Qwen35Kernels:
    def __init__(self, device: torch.device) -> None:
        src = _SOURCE.read_text(encoding="utf-8")

        def fn(name: str):
            # Precise math: the published quality numbers were measured on a build without fast math.
            return get_source_fn(src, "qwen35", name, device, fast_math=False)

        self.device = device
        self._ab_proj = fn("qwen35_gdn_ab_proj_kernel")
        self._conv_gate = fn("qwen35_gdn_conv_gate_kernel")
        self._recurrent = fn("qwen35_gdn_recurrent_silu_norm_kernel")
        self._qkv_prep = fn("qwen35_attn_qkv_prep_kernel")

    def gdn_ab_proj(self, x: int, w: int, out: int, k: int, out_cols: int, tokens: int) -> None:
        args = [c_uint64(x), c_uint64(w), c_uint64(out), c_int32(k), c_int32(out_cols)]
        launch(self._ab_proj, tokens * ((out_cols + 1) // 2), 64, args, self.device)

    def gdn_conv_gate(self, qkv: int, ab: int, conv_state: int, weight: int, q: int, k: int, v: int, a_log: int,
                      dt_bias: int, beta: int, g: int, hk: int, hv: int, tokens: int, qkv_stride: int) -> None:
        ptrs = (qkv, ab, conv_state, weight, q, k, v, a_log, dt_bias, beta, g)
        channels = (2 * hk + hv) * _GDN_D
        args = [c_uint64(p) for p in ptrs] + [c_int32(i) for i in (hk, hv, tokens, qkv_stride)]
        launch(self._conv_gate, (channels + 255) // 256 + 1, 256, args, self.device)

    def gdn_recurrent(self, q: int, k: int, v: int, z: int, g: int, beta: int, state: int, norm_w: int,
                      eps: float, out: int, q_scale: float, hk: int, hv: int, tokens: int, z_stride: int) -> None:
        args = [c_uint64(p) for p in (q, k, v, z, g, beta, state, norm_w)]
        args += [c_float(eps), c_uint64(out), c_float(q_scale)] + [c_int32(i) for i in (hk, hv, tokens, z_stride)]
        launch(self._recurrent, hv, 256, args, self.device)

    def attn_qkv_prep(self, qg: int, k: int, v: int, q_norm: int, k_norm: int, cos: int, sin: int, pos: int, q_out: int,
                      gate_out: int, k_cache: int, v_cache: int, eps: float, max_seq: int, heads: int, kv_heads: int,
                      tokens: int, qg_stride: int, kv_stride: int) -> None:
        ptrs = (qg, k, v, q_norm, k_norm, cos, sin, pos, q_out, gate_out, k_cache, v_cache)
        args = [c_uint64(p) for p in ptrs] + [c_float(eps)]
        args += [c_int32(i) for i in (max_seq, heads, kv_heads, kv_stride, qg_stride)]
        launch(self._qkv_prep, tokens * (heads + 2 * kv_heads), 256, args, self.device)

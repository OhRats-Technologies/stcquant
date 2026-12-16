"""Bit-plane STC2 expert GEMV shared by the Qwen4 and DeepSeek-V4.1 runners.

Representation: v6 SWAR layout (A, B, H), stacked per expert or per arena slot,
A/B words at ((kb * 4 + w) * M + row) and H at (kb * M + row) from a per-expert word
offset OFF[e] (H offset OFF[e] / 4). `repack_u` relabels B in place to the controller-form
plane U and the header start state to the start window (STCQuant.ControllerForm
`ff_eq_fb`); decoded weights are unchanged. `linear` evaluates the routed expert matmul
on int8 activations quantized per rotated 128-block, with activation bit planes emitted by
the fused Triton quantizer and the dot product on binary tensor cores
(STCQuant.BitplaneDot `bitplane_dot`; patches/stc2_bitplane_mma.cu).
"""
import ctypes
import os
import subprocess

import torch

from stcquant.triton_kernels import rotate128_quantize_int8, silu_mul_rotate128_quantize_int8

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                                     'patches', 'stc2_bitplane_mma.cu'))
_SO = os.path.expanduser('~/.cache/stc2_swar/libstc2_bitplane.so')
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(_SRC):
            os.makedirs(os.path.dirname(_SO), exist_ok=True)
            subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                            '-gencode', 'arch=compute_86,code=sm_86', _SRC, '-o', _SO],
                           check=True)
        L = ctypes.CDLL(_SO)
        L.launch_stc2_bitplane_u.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.launch_repack_u.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        _LIB = L
    return _LIB


def repack_u(A, B, H, E, KB, M):
    """In place on contiguous int32 tensors laid out (E, KB, 4, M) / (E, KB, M)."""
    assert A.is_contiguous() and B.is_contiguous() and H.is_contiguous()
    lib().launch_repack_u(A.data_ptr(), B.data_ptr(), H.data_ptr(), E, KB, M,
                          torch.cuda.current_stream().cuda_stream)


def gemv(XP, XS, Xsc, A, U, H, OFF, eid, shape, expand=1):
    """(W, M) float32: item i uses expert eid[i] and activation row i // expand."""
    M, K = shape
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device)
    lib().launch_stc2_bitplane_u(A.data_ptr(), U.data_ptr(), H.data_ptr(), OFF.data_ptr(),
                                 eid.data_ptr(), XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(),
                                 Y.data_ptr(), M, K // 128, W, expand,
                                 torch.cuda.current_stream().cuda_stream)
    return Y


def linear(x, signs, A, U, H, OFF, eid, shape, expand=1):
    """Routed expert linear of rows x (N, K); with expand > 1 item i reads row i // expand."""
    XP, XS, Xsc = rotate128_quantize_int8(x.float(), signs, planes=True)
    return gemv(XP, XS, Xsc, A, U, H, OFF, eid, shape, expand)


def linear_silu(gate, up, signs, A, U, H, OFF, eid, shape):
    """Down projection of silu(gate) * up, SwiGLU fused into the quantizer."""
    XP, XS, Xsc = silu_mul_rotate128_quantize_int8(gate, up, signs, planes=True)
    return gemv(XP, XS, Xsc, A, U, H, OFF, eid, shape)

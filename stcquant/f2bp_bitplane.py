"""Lookup-free F2BP (nu=6, D_c=512) mma.b1 runtime for Qwen4-35B-A3B.

Fully fused CUDA execution (zero eager PyTorch FWHT or bit-plane loops):
  - Single-launch RHT-{128, 256, 512, 1024, 2048} + int8 quant + bit-plane emission
  - Fused silu(gate) * up + RHT-512 + int8 bit-plane emission for MoE down_proj
  - Routed MoE experts (1-stage, 2.008 bpw, 6 mma.b1 planes, zero-carry D_c=512)
  - Dense linears (2-stage residual, 4.015 bpw, 12 mma.b1 planes, zero-carry D_c=512)
  - Engram n-gram lookup (1-stage, 2.125 bpw, zero-copy pinned host arena)
"""
import ctypes
import os
import subprocess

import torch
import torch.nn.functional as F

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                     "patches", "f2bp_bitplane_mma.cu"))
_SO = os.path.expanduser("~/.cache/stc2_swar/libf2bp_bitplane.so")
_LIB = None
_RHT_SIGNS = {}
_OFF_CACHE = {}
_SCRATCH_CACHE = {}


def _nvcc_bin() -> str:
    for cand in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc", "nvcc"):
        if os.path.exists(cand) or cand == "nvcc":
            return cand
    return "nvcc"


def lib():
    global _LIB
    if _LIB is None:
        if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(_SRC):
            os.makedirs(os.path.dirname(_SO), exist_ok=True)
            subprocess.run(
                [_nvcc_bin(), "-O3", "-shared", "-Xcompiler", "-fPIC",
                 "-gencode", "arch=compute_86,code=sm_86", _SRC, "-o", _SO],
                check=True,
            )
        L = ctypes.CDLL(_SO)
        L.launch_f2bp_bitplane_routed.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.launch_f2bp_bitplane_dense2.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_engram_lookup.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_decode_dense2_rot.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_rht_quant_bf16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_rht_quant_fp32.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_silu_rht_quant_fp32.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_silu_rht_quant_bf16.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_rht_quant_bf16_gate.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_bitplane_dense2_multi.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.launch_f2bp_rht_quant_bf16_gate_multi.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.launch_f2bp_rht_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_silu_rht_bf16.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_rht_dual_gate_multi.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.launch_f2bp_dense2_bf16mma.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.launch_f2bp_rht_f16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.launch_f2bp_silu_rht_f16.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_rht_dual_f16_gate_multi.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.launch_f2bp_dense2_f16mma.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.launch_f2bp_group_experts.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.launch_f2bp_bitplane_routed_grouped.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.launch_f2bp_bitplane_routed_v2.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
        L.launch_f2bp_bitplane_routed_r1.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
        _LIB = L
    return _LIB


def largest_pow2_divisor(n: int, cap: int = 2048) -> int:
    b = n & -n
    while b > cap:
        b //= 2
    return b


def get_rht_signs(n: int, device: torch.device):
    key = (n, str(device))
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device="cpu").manual_seed(7 + n)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device).contiguous()
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device).contiguous()
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]


def _get_planes_scratch(N: int, KB: int, device: torch.device, scratch_id: int = 0):
    """Reusable CUDA-graph-safe scratch buffers for (XP, XS, Xsc)."""
    key = (N, KB, str(device), scratch_id)
    buf = _SCRATCH_CACHE.get(key)
    if buf is None:
        buf = (
            torch.empty((N, KB, 32), dtype=torch.int32, device=device),
            torch.empty((N, KB), dtype=torch.int32, device=device),
            torch.empty((N, KB), dtype=torch.float32, device=device),
        )
        _SCRATCH_CACHE[key] = buf
    return buf


@torch.no_grad()
def rht_quant_cuda(x: torch.Tensor):
    """Single-launch fused CUDA RHT-B + int8 quantization + bit-plane emission."""
    N, K = x.shape
    KB = K >> 7
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x.device)
    XP, XS, Xsc = _get_planes_scratch(N, KB, x.device)
    stream = torch.cuda.current_stream().cuda_stream
    if x.dtype == torch.bfloat16:
        xc = x.contiguous()
        lib().launch_f2bp_rht_quant_bf16(
            xc.data_ptr(), s1.data_ptr(), s2.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), N, K, b, stream,
        )
    else:
        xc = x.float().contiguous()
        lib().launch_f2bp_rht_quant_fp32(
            xc.data_ptr(), s1.data_ptr(), s2.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), N, K, b, stream,
        )
    return XP, XS, Xsc


@torch.no_grad()
def silu_rht_quant_cuda(gate: torch.Tensor, up: torch.Tensor):
    """Single-launch fused CUDA silu(gate) * up + RHT-B + int8 bit-planes (no contiguous copy)."""
    N, K = gate.shape
    KB = K >> 7
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, gate.device)
    XP, XS, Xsc = _get_planes_scratch(N, KB, gate.device)
    stream = torch.cuda.current_stream().cuda_stream
    if gate.dtype == torch.float32 and up.dtype == torch.float32 and gate.stride(-1) == 1 and up.stride(-1) == 1 and gate.stride(0) == up.stride(0):
        lib().launch_f2bp_silu_rht_quant_fp32(
            gate.data_ptr(), up.data_ptr(), gate.stride(0),
            s1.data_ptr(), s2.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), N, K, b, stream,
        )
    else:
        act = (F.silu(gate.float()) * up.float()).contiguous()
        lib().launch_f2bp_rht_quant_fp32(
            act.data_ptr(), s1.data_ptr(), s2.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), N, K, b, stream,
        )
    return XP, XS, Xsc


@torch.no_grad()
def fwht(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)


@torch.no_grad()
def rht_fwd(x: torch.Tensor, b: int) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, x.device)
    y = x.reshape(-1, b)
    y = fwht(y * s1)
    y = fwht(y * s2)
    return y.reshape_as(x)


def _off_tensor(E: int, KB: int, M: int, device: torch.device) -> torch.Tensor:
    key = (E, KB, M, str(device))
    if key not in _OFF_CACHE:
        _OFF_CACHE[key] = torch.arange(E, dtype=torch.int32, device=device) * (KB * 4 * M)
    return _OFF_CACHE[key]


def routed_linear(x: torch.Tensor, acs_stack, eid: torch.Tensor, shape, expand: int = 1, chunk_blocks: int = 4):
    """Routed F2BP expert GEMV with single-launch fused CUDA RHT + quant (reusing shared_expert planes if identical)."""
    global _LAST_RHT_KEY
    A, C, S = acs_stack
    M, K = shape
    KB = K >> 7
    if x.shape[0] == 1 and _LAST_RHT_KEY == (x.data_ptr(), K):
        XP, XS, Xsc = _get_planes_scratch(1, KB, x.device)
        _LAST_RHT_KEY = None
    else:
        XP, XS, Xsc = rht_quant_cuda(x)
        _LAST_RHT_KEY = None
    OFF = _off_tensor(A.shape[0], KB, M, x.device)
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=x.device)
    lib().launch_f2bp_bitplane_routed(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, expand, chunk_blocks, torch.cuda.current_stream().cuda_stream,
    )
    return Y


def routed_linear_silu(gate: torch.Tensor, up: torch.Tensor, acs_stack, eid: torch.Tensor, shape, chunk_blocks: int = 4):
    """Routed F2BP expert down_proj with single-launch fused CUDA silu*up + RHT + quant."""
    A, C, S = acs_stack
    M, K = shape
    KB = K >> 7
    XP, XS, Xsc = silu_rht_quant_cuda(gate, up)
    OFF = _off_tensor(A.shape[0], KB, M, gate.device)
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=gate.device)
    lib().launch_f2bp_bitplane_routed(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, 1, chunk_blocks, torch.cuda.current_stream().cuda_stream,
    )
    return Y


def dense2_linear(x: torch.Tensor, stack2, shape, bias=None, chunk_blocks: int = 4):
    """2-stage residual F2BP dense linear.
    T=1 decode: 2 fused CUDA launches (rht_quant_cuda + f2bp_bitplane_dense2).
    T>1 prefill/verify: rotated-domain BF16 GEMM."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    orig_shape = x.shape[:-1]
    x2 = x.reshape(-1, K)
    N = x2.shape[0]
    if N == 1:
        XP, XS, Xsc = rht_quant_cuda(x2)
        Y = torch.empty((1, M), dtype=torch.bfloat16, device=x.device)
        lib().launch_f2bp_bitplane_dense2(
            A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
            A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
            XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
            M, KB, chunk_blocks, torch.cuda.current_stream().cuda_stream,
        )
        if bias is not None:
            Y = Y + bias
        return Y.view(*orig_shape, M)
    b = largest_pow2_divisor(K, cap=2048)
    x_rot = rht_fwd(x2.float(), b)
    W_rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    lib().launch_f2bp_decode_dense2_rot(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        W_rot.data_ptr(), M, KB, chunk_blocks, torch.cuda.current_stream().cuda_stream,
    )
    Y = F.linear(x_rot.to(torch.bfloat16), W_rot, bias)
    return Y.view(*orig_shape, M)


def engram_lookup(A, C, S, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Zero-copy CUDA-graph-safe PLE n-gram lookup from pinned F2BP arenas."""
    shape = ids.shape
    flat = ids.reshape(-1).contiguous()
    out = torch.empty((flat.numel(), 128), dtype=torch.bfloat16, device=device)
    s1, s2 = get_rht_signs(128, device)
    lib().launch_f2bp_engram_lookup(
        A.data_ptr(), C.data_ptr(), S.data_ptr(),
        s1.data_ptr(), s2.data_ptr(), flat.data_ptr(), out.data_ptr(),
        flat.numel(), torch.cuda.current_stream().cuda_stream,
    )
    return out.view(*shape, 128)


def stack_f2bp2(mods):
    """Concatenate _f2bp2_stack of linears sharing an input along M (dim=2 for A/C, dim=0 for S).
    Returns (stacked_tuple, (M_tot, K))."""
    A0 = torch.cat([m._f2bp2_stack[0] for m in mods], dim=2).contiguous()
    C0 = torch.cat([m._f2bp2_stack[1] for m in mods], dim=2).contiguous()
    S0 = torch.cat([m._f2bp2_stack[2] for m in mods], dim=0).contiguous()
    A1 = torch.cat([m._f2bp2_stack[3] for m in mods], dim=2).contiguous()
    C1 = torch.cat([m._f2bp2_stack[4] for m in mods], dim=2).contiguous()
    S1 = torch.cat([m._f2bp2_stack[5] for m in mods], dim=0).contiguous()
    M_tot = int(S0.shape[0])
    K = int(A0.shape[0]) * 128
    return (A0, C0, S0, A1, C1, S1), (M_tot, K)


def dense2_gemv_t1(x_1d: torch.Tensor, stack2, shape, out: torch.Tensor = None, chunk_blocks: int = 4, stream=None) -> torch.Tensor:
    """Fast T=1 fused 2-stage F2BP GEMV (2 CUDA launches: rht_quant_cuda + f2bp_bitplane_dense2)."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_1d.device)
    XP, XS, Xsc = _get_planes_scratch(1, KB, x_1d.device)
    lib().launch_f2bp_rht_quant_bf16(
        x_1d.data_ptr(), s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), 1, K, b, st,
    )
    Y = out if out is not None else torch.empty((M,), dtype=torch.bfloat16, device=x_1d.device)
    lib().launch_f2bp_bitplane_dense2(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, chunk_blocks, st,
    )
    return Y


def dense2_silu_gemv_t1(gu_1d: torch.Tensor, stack2, shape, out: torch.Tensor = None, chunk_blocks: int = 4, stream=None) -> torch.Tensor:
    """Fast T=1 fused silu(gu[:K])*gu[K:] + RHT + 2-stage F2BP GEMV (2 CUDA launches)."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, gu_1d.device)
    XP, XS, Xsc = _get_planes_scratch(1, KB, gu_1d.device)
    lib().launch_f2bp_silu_rht_quant_bf16(
        gu_1d.data_ptr(), 1, K, s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), b, st,
    )
    Y = out if out is not None else torch.empty((M,), dtype=torch.bfloat16, device=gu_1d.device)
    lib().launch_f2bp_bitplane_dense2(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, chunk_blocks, st,
    )
    return Y

_LAST_RHT_KEY = None


def dense2_gemv_t1_with_gate(x_1d: torch.Tensor, wg: torch.Tensor, stack2, shape,
                             out: torch.Tensor, gate_out: torch.Tensor,
                             chunk_blocks: int = 4, stream=None):
    """Fused RHT-B + int8 bit-planes + 1-row BF16 gate dot + 2-stage F2BP GEMV.
    Also records the (x_ptr, K) so routed_linear on the exact same activation skips RHT."""
    global _LAST_RHT_KEY
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_1d.device)
    XP, XS, Xsc = _get_planes_scratch(1, KB, x_1d.device)
    lib().launch_f2bp_rht_quant_bf16_gate(
        x_1d.data_ptr(), wg.data_ptr(), s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), gate_out.data_ptr(), b, st,
    )
    _LAST_RHT_KEY = (x_1d.data_ptr(), K)
    lib().launch_f2bp_bitplane_dense2(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), out.data_ptr(),
        M, KB, chunk_blocks, st,
    )
    return out


def dense2_multi_bf16(x_2d: torch.Tensor, stack2, shape, out: torch.Tensor,
                      T: int, chunk_blocks: int = 4, stream=None, scratch_id: int = 0) -> torch.Tensor:
    """Batched T=1..8 fused RHT-B + 2-stage F2BP dense verify GEMM (2 CUDA launches)."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_2d.device)
    XP, XS, Xsc = _get_planes_scratch(T, KB, x_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_rht_quant_bf16(
        x_2d.data_ptr(), s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), T, K, b, st,
    )
    lib().launch_f2bp_bitplane_dense2_multi(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), out.data_ptr(),
        M, KB, T, chunk_blocks, st,
    )
    return out


def rht_quant_bf16_gate_multi(x_2d: torch.Tensor, wg: torch.Tensor, gate_out: torch.Tensor,
                              T: int, K: int, stream=None, scratch_id: int = 0):
    """Batched T=1..8 fused RHT-B + int8 bit-planes + 1-row BF16 gate dot product."""
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_2d.device)
    XP, XS, Xsc = _get_planes_scratch(T, KB, x_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_rht_quant_bf16_gate_multi(
        x_2d.data_ptr(), wg.data_ptr(), s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), gate_out.data_ptr(), T, b, st,
    )
    return XP, XS, Xsc


def dense2_multi_from_planes(XP: torch.Tensor, XS: torch.Tensor, Xsc: torch.Tensor,
                             stack2, shape, out: torch.Tensor, T: int,
                             chunk_blocks: int = 4, stream=None) -> torch.Tensor:
    """Batched T=1..8 2-stage F2BP dense GEMM from pre-computed bit-planes (1 CUDA launch)."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_dense2_multi(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), out.data_ptr(),
        M, KB, T, chunk_blocks, st,
    )
    return out


def dense2_silu_multi_bf16(gu_2d: torch.Tensor, stack2, shape, out: torch.Tensor,
                           T: int, chunk_blocks: int = 4, stream=None, scratch_id: int = 1) -> torch.Tensor:
    """Batched T=1..8 fused silu(gate)*up + RHT-B + 2-stage F2BP dense GEMM (2 CUDA launches)."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, gu_2d.device)
    XP, XS, Xsc = _get_planes_scratch(T, KB, gu_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_silu_rht_quant_bf16(
        gu_2d.data_ptr(), T, K, s1.data_ptr(), s2.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), b, st,
    )
    lib().launch_f2bp_bitplane_dense2_multi(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), out.data_ptr(),
        M, KB, T, chunk_blocks, st,
    )
    return out


def routed_linear_from_planes(XP: torch.Tensor, XS: torch.Tensor, Xsc: torch.Tensor,
                              acs_stack, eid: torch.Tensor, shape, expand: int = 1,
                              chunk_blocks: int = 4, stream=None):
    """Routed F2BP expert GEMV reusing pre-computed bit-planes (1 CUDA launch, zero RHT)."""
    A, C, S = acs_stack
    M, K = shape
    KB = K >> 7
    OFF = _off_tensor(A.shape[0], KB, M, XP.device)
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device)
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_routed(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, expand, chunk_blocks, st,
    )
    return Y

_XROT_SCRATCH = {}


def _get_xrot_scratch(T: int, K: int, device: torch.device, scratch_id: int = 0) -> torch.Tensor:
    key = (T, K, str(device), scratch_id)
    buf = _XROT_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((T, K), dtype=torch.float16, device=device)
        _XROT_SCRATCH[key] = buf
    return buf


def dense2_bf16mma_multi(x_2d: torch.Tensor, stack2, shape, out: torch.Tensor,
                         T: int, chunk_blocks: int = 4, splitk: int = 4,
                         stream=None, scratch_id: int = 0) -> torch.Tensor:
    """Zero-carry chunk-parallel Split-K F2BP -> BF16 TC (mma.m16n8k16) GEMM for T=1..8."""
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_2d.device)
    x_rot = _get_xrot_scratch(T, K, x_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_rht_f16(
        x_2d.data_ptr(), s1.data_ptr(), s2.data_ptr(), x_rot.data_ptr(), T, K, b, st,
    )
    lib().launch_f2bp_dense2_f16mma(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        x_rot.data_ptr(), out.data_ptr(), M, KB, T, chunk_blocks, splitk, st,
    )
    return out


def rht_dual_gate_multi(x_2d: torch.Tensor, wg: torch.Tensor, gate_out: torch.Tensor,
                        T: int, K: int, stream=None, scratch_id: int = 0):
    """Single-launch RHT-B -> BOTH x_rot (BF16) + (XP, XS, Xsc) (int8 planes) + gate dot."""
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, x_2d.device)
    x_rot = _get_xrot_scratch(T, K, x_2d.device, scratch_id=scratch_id)
    XP, XS, Xsc = _get_planes_scratch(T, KB, x_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_rht_dual_f16_gate_multi(
        x_2d.data_ptr(), wg.data_ptr(), s1.data_ptr(), s2.data_ptr(),
        x_rot.data_ptr(), XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(),
        gate_out.data_ptr(), T, b, st,
    )
    return x_rot, XP, XS, Xsc


def dense2_bf16mma_from_xrot(x_rot: torch.Tensor, stack2, shape, out: torch.Tensor,
                             T: int, chunk_blocks: int = 4, splitk: int = 4, stream=None) -> torch.Tensor:
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_dense2_f16mma(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        x_rot.data_ptr(), out.data_ptr(), M, KB, T, chunk_blocks, splitk, st,
    )
    return out


def dense2_silu_bf16mma_multi(gu_2d: torch.Tensor, stack2, shape, out: torch.Tensor,
                              T: int, chunk_blocks: int = 4, splitk: int = 1,
                              stream=None, scratch_id: int = 1) -> torch.Tensor:
    A0, C0, S0, A1, C1, S1 = stack2
    M, K = shape
    KB = K >> 7
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    b = largest_pow2_divisor(K, cap=2048)
    s1, s2 = get_rht_signs(b, gu_2d.device)
    x_rot = _get_xrot_scratch(T, K, gu_2d.device, scratch_id=scratch_id)
    lib().launch_f2bp_silu_rht_f16(
        gu_2d.data_ptr(), T, K, s1.data_ptr(), s2.data_ptr(), x_rot.data_ptr(), b, st,
    )
    lib().launch_f2bp_dense2_f16mma(
        A0.data_ptr(), C0.data_ptr(), S0.data_ptr(),
        A1.data_ptr(), C1.data_ptr(), S1.data_ptr(),
        x_rot.data_ptr(), out.data_ptr(), M, KB, T, chunk_blocks, splitk, st,
    )
    return out

_GRP_SCRATCH = {}


def _get_group_scratch(W: int, device: torch.device):
    key = (W, str(device))
    buf = _GRP_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((W,), dtype=torch.int32, device=device),      # UEID
            torch.empty((W + 1,), dtype=torch.int32, device=device),  # UOFF
            torch.empty((W,), dtype=torch.int32, device=device),      # USLOT
            torch.empty((1,), dtype=torch.int32, device=device),      # N_UNIQ
        )
        _GRP_SCRATCH[key] = buf
    return buf


def group_experts(eid64: torch.Tensor, E: int = 256, stream=None):
    """Parallel 8-warp ballot prefix-sum bucketing of W <= 64 expert IDs."""
    W = eid64.numel()
    UEID, UOFF, USLOT, N_UNIQ = _get_group_scratch(W, eid64.device)
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_group_experts(
        eid64.data_ptr(), UEID.data_ptr(), UOFF.data_ptr(),
        USLOT.data_ptr(), N_UNIQ.data_ptr(), W, E, st,
    )
    return UEID, UOFF, USLOT, N_UNIQ


def routed_linear_grouped_from_planes(XP: torch.Tensor, XS: torch.Tensor, Xsc: torch.Tensor,
                                      acs_stack, grp, shape, W: int, expand: int = 1,
                                      chunk_blocks: int = 4, stream=None):
    """Zero-spill unique-expert grouped F2BP routed GEMV reusing pre-computed bit-planes."""
    A, C, S = acs_stack
    UEID, UOFF, USLOT, N_UNIQ = grp
    M, K = shape
    KB = K >> 7
    OFF = _off_tensor(A.shape[0], KB, M, XP.device)
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device)
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_routed_grouped(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(),
        UEID.data_ptr(), UOFF.data_ptr(), USLOT.data_ptr(), N_UNIQ.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, expand, chunk_blocks, st,
    )
    return Y


def routed_linear_silu_grouped(gate: torch.Tensor, up: torch.Tensor, acs_stack, grp, shape,
                               W: int, chunk_blocks: int = 4, stream=None):
    """Zero-spill unique-expert grouped F2BP down_proj with fused silu*up + RHT + quant."""
    A, C, S = acs_stack
    UEID, UOFF, USLOT, N_UNIQ = grp
    M, K = shape
    KB = K >> 7
    XP, XS, Xsc = silu_rht_quant_cuda(gate, up)
    OFF = _off_tensor(A.shape[0], KB, M, gate.device)
    Y = torch.empty((W, M), dtype=torch.float32, device=gate.device)
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_routed_grouped(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(),
        UEID.data_ptr(), UOFF.data_ptr(), USLOT.data_ptr(), N_UNIQ.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, 1, chunk_blocks, st,
    )
    return Y


F2BP2_PREV_INIT_BALANCED = 0xC0000000  # __brev(3): s_init=3 for nu6_400
F2BP1_PREV_INIT_BALANCED = 0x80000000  # __brev(1): s_init=1 for F2BP-1


def routed_linear_v2_from_planes(
    XP: torch.Tensor, XS: torch.Tensor, Xsc: torch.Tensor,
    acs_stack, eid: torch.Tensor, shape, expand: int = 1,
    chunk_blocks: int = 4, prev_init: int = F2BP2_PREV_INIT_BALANCED,
    out: torch.Tensor = None, accum: bool = False, stream=None,
) -> torch.Tensor:
    """Balanced-start F2BP-2 routed GEMV with optional additive accumulation for multi-stage fresh-RHT execution."""
    A, C, S = acs_stack
    M, K = shape
    KB = K >> 7
    OFF = _off_tensor(A.shape[0], KB, M, XP.device)
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device) if out is None else out
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_routed_v2(
        A.data_ptr(), C.data_ptr(), S.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, expand, chunk_blocks, int(prev_init), 1 if accum else 0, st,
    )
    return Y


def routed_linear_r1_from_planes(
    XP: torch.Tensor, XS: torch.Tensor, Xsc: torch.Tensor,
    cs_stack, eid: torch.Tensor, shape, expand: int = 1,
    chunk_blocks: int = 4, prev_init: int = F2BP1_PREV_INIT_BALANCED,
    out: torch.Tensor = None, accum: bool = False, stream=None,
) -> torch.Tensor:
    """Balanced-start 1-bit F2BP-1 routed GEMV (1.0078 bpw, 6 mma.b1 planes) with optional accumulation."""
    C, S = cs_stack
    M, K = shape
    KB = K >> 7
    OFF = _off_tensor(C.shape[0], KB, M, XP.device)
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device) if out is None else out
    st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
    lib().launch_f2bp_bitplane_routed_r1(
        C.data_ptr(), S.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(),
        M, KB, W, expand, chunk_blocks, int(prev_init), 1 if accum else 0, st,
    )
    return Y

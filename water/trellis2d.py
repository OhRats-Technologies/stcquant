"""Unified Water 2D Bitshift-Trellis LUT codec and Tensor Core runtime.

Supports both dense transformers (Muse-Glimmer-1.5-30B + DFlash-2 drafter) and
MoE models (Qwen4-35B-A3B) via a single zero-materialization `Trellis2DLinear`
drop-in module backed by `kernels/trellis2d.cu`.

Rates:
  - 2.0 bpw: 16 states x 16 branches -> 256-entry half2 LUT (1 KB SMEM)
  - 2.5 bpw: 32 states x 32 branches -> 1024-entry half2 LUT (4 KB SMEM)
  - 3.0 bpw: 16 states x 64 branches -> 1024-entry half2 LUT (4 KB SMEM)
"""
from __future__ import annotations

import ctypes
import glob
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from water.engine import _solve_kfac_scales
from water.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor, rht2_fwd, rht_fwd, rht_inv

RATE_SPECS = {
    2.0: {"n_states": 16, "n_branches": 16, "bits_per_step": 4, "u32_per_lane": 4, "mse": 0.08551},
    2.5: {"n_states": 32, "n_branches": 32, "bits_per_step": 5, "u32_per_lane": 5, "mse": 0.04394},
    3.0: {"n_states": 16, "n_branches": 64, "bits_per_step": 6, "u32_per_lane": 6, "mse": 0.02424},
}

_CUDA_MOD = None
_CUDA_FNS: Dict[str, object] = {}
_CODEBOOK_CACHE: Dict[str, Dict[float, torch.Tensor]] = {}
_LANE_IDX_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

_DISPATCH_LIB = None
_SCRATCH_XP: Dict[str, torch.Tensor] = {}
_SCRATCH_YF: Dict[str, torch.Tensor] = {}

_DISPATCH_CPP = r"""
#include <stdint.h>
#include <dlfcn.h>

typedef int CUresult;
typedef void* CUfunction;
typedef void* CUstream;
typedef CUresult (*cuLaunchKernel_t)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**
);
typedef CUresult (*cuMemsetD32Async_t)(uint64_t, unsigned int, size_t, CUstream);

static cuLaunchKernel_t g_launch = nullptr;
static cuMemsetD32Async_t g_memset32 = nullptr;

static void ensure_cuda_syms() {
    if (g_launch) return;
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
    g_launch = (cuLaunchKernel_t)dlsym(h, "cuLaunchKernel");
    g_memset32 = (cuMemsetD32Async_t)dlsym(h, "cuMemsetD32Async");
}

extern "C" void trellis2d_fused_bf16(
    void* fn_pre, void* fn_gemm8, void* fn_gemm16, void* fn_post,
    uint64_t x_in, uint64_t col_inv, uint64_t perm_k, uint64_t s1_k, uint64_t s2_k,
    uint64_t w_packed, uint64_t cb_u32,
    uint64_t s1_n, uint64_t s2_n, uint64_t perm_n, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t y_out,
    int B, int N, int K, int K_pad, int b_k, int b_n,
    int mode, int blocks, int k_splits, float scale,
    void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;

    // 1. Fused RHT pre-GEMM
    int n_blks_k = K / b_k;
    int nt_k = b_k / 2;
    if (nt_k > 256) nt_k = 256;
    if (nt_k < 32) nt_k = 32;
    void* pre_args[10] = {&x_in, &col_inv, &perm_k, &s1_k, &s2_k, &xp_scratch, &B, &K, &K_pad, &b_k};
    g_launch((CUfunction)fn_pre, (unsigned)(B * n_blks_k), 1, 1, (unsigned)nt_k, 1, 1, (unsigned)(b_k * 4), st, pre_args, nullptr);

    // 2. Zero yf_scratch if k_splits > 1
    if (k_splits > 1) {
        g_memset32(yf_scratch, 0u, (size_t)B * (size_t)N, st);
    }

    // 3. Tensor Core 2D Bitshift-Trellis LUT GEMM in chunks of <= 8 or <= 16
    int off = 0;
    while (off < B) {
        int rem = B - off;
        int n_act = (rem <= 8) ? rem : (rem < 16 ? rem : 16);
        void* fn_g = (rem <= 8) ? fn_gemm8 : fn_gemm16;
        uint64_t x_ptr = xp_scratch + (uint64_t)off * (uint64_t)K_pad * 2ULL;
        uint64_t y_ptr = yf_scratch + (uint64_t)off * (uint64_t)N * 4ULL;
        void* g_args[9] = {&w_packed, &cb_u32, &x_ptr, &y_ptr, &N, &K_pad, &n_act, &k_splits, &scale};
        g_launch((CUfunction)fn_g, (unsigned)blocks, 1, 1, 128, 1, 1, 0, st, g_args, nullptr);
        off += n_act;
    }

    // 4. Fused RHT post-GEMM
    if (mode == 3) {
        int n_blks_n = N / b_n;
        int nt_n = b_n / 2;
        if (nt_n > 256) nt_n = 256;
        if (nt_n < 32) nt_n = 32;
        void* post_args[10] = {&yf_scratch, &s1_n, &s2_n, &perm_n, &row_inv, &bias, &y_out, &B, &N, &b_n};
        g_launch((CUfunction)fn_post, (unsigned)(B * n_blks_n), 1, 1, (unsigned)nt_n, 1, 1, (unsigned)(b_n * 4), st, post_args, nullptr);
    } else {
        size_t tot = (size_t)B * (size_t)N;
        unsigned grid = (unsigned)((tot + 255) / 256);
        void* post_args[6] = {&yf_scratch, &row_inv, &bias, &y_out, &B, &N};
        g_launch((CUfunction)fn_post, grid, 1, 1, 256, 1, 1, 0, st, post_args, nullptr);
    }
}
"""

def _get_dispatch_lib():
    global _DISPATCH_LIB
    if _DISPATCH_LIB is not None:
        return _DISPATCH_LIB
    import subprocess, tempfile
    cache_dir = os.path.join(tempfile.gettempdir(), "water_trellis2d_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cpp_path = os.path.join(cache_dir, "trellis2d_dispatch.cpp")
    so_path = os.path.join(cache_dir, "libtrellis2d_dispatch.so")
    if not os.path.isfile(so_path):
        with open(cpp_path, "w") as f:
            f.write(_DISPATCH_CPP)
        subprocess.check_call(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-ldl", "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.trellis2d_fused_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.trellis2d_fused_bf16.restype = None
    _DISPATCH_LIB = lib
    return lib


def _get_scratch(dev: torch.device, need_xp: int, need_yf: int) -> Tuple[int, int]:
    key = str(dev)
    xp = _SCRATCH_XP.get(key)
    if xp is None or xp.numel() < need_xp:
        xp = torch.empty(max(need_xp, 16 * 33280), device=dev, dtype=torch.float16)
        _SCRATCH_XP[key] = xp
    yf = _SCRATCH_YF.get(key)
    if yf is None or yf.numel() < need_yf:
        yf = torch.empty(max(need_yf, 16 * 202048), device=dev, dtype=torch.float32)
        _SCRATCH_YF[key] = yf
    return xp.data_ptr(), yf.data_ptr()



def _get_cuda_fns():
    global _CUDA_MOD, _CUDA_FNS
    if _CUDA_FNS:
        return _CUDA_FNS
    from cuda.bindings import driver, nvrtc

    cu_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "kernels",
        "trellis2d.cu",
    )
    with open(cu_path, "r") as f:
        src = f.read()

    venv_inc = glob.glob(
        os.path.join(os.path.dirname(os.path.dirname(torch.__file__)), "nvidia", "*", "include")
    )
    inc_dirs = ["/usr/local/cuda/include", "/usr/include"] + venv_inc
    inc_opts = [f"-I{d}".encode() for d in inc_dirs if os.path.isdir(d)]

    maj, minor = torch.cuda.get_device_capability()
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"trellis2d.cu", 0, [], [])
    opts = [f"--gpu-architecture=compute_{maj}{minor}".encode(), b"--use_fast_math"] + inc_opts
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
        buf = bytearray(sz)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        raise RuntimeError(f"NVRTC compile error in trellis2d.cu:\n{buf.decode()}")
    _, sz = nvrtc.nvrtcGetPTXSize(prog)
    ptx = bytearray(sz)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(prog)
    err, mod = driver.cuModuleLoadData(bytes(ptx))
    assert err == driver.CUresult.CUDA_SUCCESS
    _CUDA_MOD = mod

    for name in (
        "trellis2d_r2_n8", "trellis2d_r2_n16",
        "trellis2d_r25_n8", "trellis2d_r25_n16",
        "trellis2d_r3_n8", "trellis2d_r3_n16",
        "rht_pre_gemm_bf16", "rht_post_gemm_mode3_bf16", "rht_post_gemm_mode2_bf16",
    ):
        e, fn = driver.cuModuleGetFunction(mod, name.encode())
        assert e == driver.CUresult.CUDA_SUCCESS, name
        _CUDA_FNS[name] = fn
    return _CUDA_FNS


@torch.no_grad()
def _viterbi_encode_2d_chunk(
    X: torch.Tensor, cb: torch.Tensor, cb_norm2: torch.Tensor, n_states: int, n_branches: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = X.device
    B, T, _ = X.shape
    x_norm2 = (X * X).sum(dim=-1, keepdim=True)  # (B, T, 1)
    dist = (x_norm2 + cb_norm2[None, None, :] - 2.0 * (X @ cb.T)).reshape(
        B, T, n_states, n_branches
    )

    dp = torch.full((B, n_states), 1e9, device=dev, dtype=torch.float32)
    dp[:, 0] = 0.0
    back_s = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)
    back_br = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)

    k_per_next = n_branches // n_states
    s_arange = torch.arange(n_states, device=dev)[None, :]
    for t in range(T):
        cost = dp[:, :, None] + dist[:, t]
        cost_g = cost.reshape(B, n_states, k_per_next, n_states).reshape(
            B, n_states * k_per_next, n_states
        )
        dp, arg = cost_g.min(dim=1)
        prev_s = arg // k_per_next
        q_idx = arg - prev_s * k_per_next
        br_idx = q_idx * n_states + s_arange
        back_s[t] = prev_s.to(torch.int16)
        back_br[t] = br_idx.to(torch.int16)

    cur_s = dp.argmin(dim=1)
    b_idx = torch.arange(B, device=dev)
    branches = torch.empty((B, T), device=dev, dtype=torch.int32)
    chosen_idx = torch.empty((B, T), device=dev, dtype=torch.int32)
    for t in range(T - 1, -1, -1):
        ps = back_s[t, b_idx, cur_s].long()
        br = back_br[t, b_idx, cur_s].long()
        branches[:, t] = br.to(torch.int32)
        chosen_idx[:, t] = (ps * n_branches + br).to(torch.int32)
        cur_s = ps
    return branches, chosen_idx


@torch.no_grad()
def viterbi_encode_2d(
    X: torch.Tensor, cb: torch.Tensor, n_states: int, n_branches: int, chunk_size: int = 32768
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU Viterbi encoder for batched 2D sequences with automatic batch chunking."""
    B, T, _ = X.shape
    cb_norm2 = (cb * cb).sum(dim=-1)
    if B <= chunk_size:
        return _viterbi_encode_2d_chunk(X, cb, cb_norm2, n_states, n_branches)
    branches = torch.empty((B, T), device=X.device, dtype=torch.int32)
    chosen_idx = torch.empty((B, T), device=X.device, dtype=torch.int32)
    for b0 in range(0, B, chunk_size):
        b1 = min(B, b0 + chunk_size)
        br, ci = _viterbi_encode_2d_chunk(X[b0:b1], cb, cb_norm2, n_states, n_branches)
        branches[b0:b1] = br
        chosen_idx[b0:b1] = ci
    return branches, chosen_idx


@torch.no_grad()
def get_universal_codebooks(device: torch.device, cache_path: Optional[str] = None) -> Dict[float, torch.Tensor]:
    """Return FP16 (S*Br, 2) N(0,1) 2D Trellis codebooks for rates {2.0, 2.5, 3.0}."""
    key = str(device)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]

    default_cache = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "artifacts",
        "water",
        "trellis2d_codebooks.pt",
    )
    cpath = cache_path or default_cache
    if os.path.isfile(cpath):
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
        cbs = {float(k): v.to(device=device, dtype=torch.float16).contiguous() for k, v in raw.items()}
        _CODEBOOK_CACHE[key] = cbs
        return cbs

    # Train universal N(0, 1) codebooks deterministically once (~2s on GPU)
    gen = torch.Generator(device="cpu").manual_seed(20261219)
    X_tr = torch.randn(1024, 32, 2, generator=gen, dtype=torch.float32).to(device)
    cbs_cpu: Dict[str, torch.Tensor] = {}
    cbs: Dict[float, torch.Tensor] = {}
    for rate, spec in RATE_SPECS.items():
        n_s, n_br = spec["n_states"], spec["n_branches"]
        cb = (torch.randn(n_s * n_br, 2, generator=gen, dtype=torch.float32) * 0.9).to(device)
        x_flat = X_tr.reshape(-1, 2)
        ones = torch.ones(x_flat.shape[0], 1, device=device, dtype=torch.float32)
        for _ in range(18):
            _, idx = viterbi_encode_2d(X_tr, cb, n_s, n_br)
            idx_f = idx.reshape(-1).long()
            sums = torch.zeros_like(cb)
            cnts = torch.zeros(n_s * n_br, 1, device=device, dtype=torch.float32)
            sums.index_add_(0, idx_f, x_flat)
            cnts.index_add_(0, idx_f, ones)
            mask = cnts.squeeze(-1) > 0
            cb[mask] = sums[mask] / cnts[mask]
        cb_f16 = cb.to(torch.float16).contiguous()
        cbs[rate] = cb_f16
        cbs_cpu[str(rate)] = cb_f16.cpu()

    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    torch.save(cbs_cpu, cpath)
    _CODEBOOK_CACHE[key] = cbs
    return cbs


def _get_mma_lane_indices(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute (row_idx, col_idx) of shape (32, 32) mapping (lane, step_t) -> (r in 0..15, c_pair in 0..63).

    For each 16x128 tile (8 K-tiles of 16x16), lane `l` owns 32 half2 pairs:
      sub in 0..7 (K-tile offset = sub * 16), ia in 0..3 (MMA fragment a0..a3):
        a0: (gid,     tid_g*2)
        a1: (gid + 8, tid_g*2)
        a2: (gid,     tid_g*2 + 8)
        a3: (gid + 8, tid_g*2 + 8)
    """
    key = str(device)
    if key in _LANE_IDX_CACHE:
        return _LANE_IDX_CACHE[key]
    rows = np.zeros((32, 32), dtype=np.int64)
    cols = np.zeros((32, 32), dtype=np.int64)
    for lane in range(32):
        gid, tid_g = lane >> 2, lane & 3
        for sub in range(8):
            c_base = sub * 8  # in half2 units (128 cols = 64 pairs)
            for ia, (dr, dc_pair) in enumerate(
                [(gid, tid_g), (gid + 8, tid_g), (gid, tid_g + 4), (gid + 8, tid_g + 4)]
            ):
                rows[lane, sub * 4 + ia] = dr
                cols[lane, sub * 4 + ia] = c_base + dc_pair
    out = (torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device))
    _LANE_IDX_CACHE[key] = out
    return out


@torch.no_grad()
def _pack_branches_to_u32(branches: torch.Tensor, rate: float) -> torch.Tensor:
    """Pack branches (n_m32, n_k128, 2, 32, 32) int32 -> coalesced uint32 layout for trellis2d.cu."""
    # branches shape: (n_m32, n_k128, 2, lane=32, step=32)
    b = branches.to(torch.int64)
    if rate == 2.0:
        # 32 x 4-bit = 4 uint32_t per lane -> (n_m32, n_k128, 2, 32, 4) uint32 (uint4 per lane!)
        b8 = b.reshape(*b.shape[:-1], 4, 8)
        shifts = torch.arange(0, 32, 4, device=b.device, dtype=torch.int64)
        words = (b8 << shifts).sum(dim=-1)  # (n_m32, n_k128, 2, 32, 4)
        return words.to(torch.uint32).contiguous()
    elif rate == 2.5:
        # 32 x 5-bit = 8 x 20-bit chunks -> 5 uint32_t per lane, layout (n_m32, n_k128, 2, 5, 32)
        b4 = b.reshape(*b.shape[:-1], 8, 4)
        shifts = torch.arange(0, 20, 5, device=b.device, dtype=torch.int64)
        ch = (b4 << shifts).sum(dim=-1)  # (..., 8) each 20-bit
        w0 = ch[..., 0] | ((ch[..., 1] & 0xFFF) << 20)
        w1 = (ch[..., 1] >> 12) | (ch[..., 2] << 8) | ((ch[..., 3] & 0xF) << 28)
        w2 = (ch[..., 3] >> 4) | ((ch[..., 4] & 0xFFFF) << 16)
        w3 = (ch[..., 4] >> 16) | (ch[..., 5] << 4) | ((ch[..., 6] & 0xFF) << 24)
        w4 = (ch[..., 6] >> 8) | (ch[..., 7] << 12)
        words = torch.stack([w0, w1, w2, w3, w4], dim=-2)  # (n_m32, n_k128, 2, 5, 32)
        return words.to(torch.uint32).contiguous()
    elif rate == 3.0:
        # 32 x 6-bit = 8 x 24-bit chunks -> 6 uint32_t per lane, layout (n_m32, n_k128, 2, 6, 32)
        b4 = b.reshape(*b.shape[:-1], 8, 4)
        shifts = torch.arange(0, 24, 6, device=b.device, dtype=torch.int64)
        ch = (b4 << shifts).sum(dim=-1)  # (..., 8) each 24-bit
        w0 = ch[..., 0] | ((ch[..., 1] & 0xFF) << 24)
        w1 = (ch[..., 1] >> 8) | ((ch[..., 2] & 0xFFFF) << 16)
        w2 = (ch[..., 2] >> 16) | (ch[..., 3] << 8)
        w3 = ch[..., 4] | ((ch[..., 5] & 0xFF) << 24)
        w4 = (ch[..., 5] >> 8) | ((ch[..., 6] & 0xFFFF) << 16)
        w5 = (ch[..., 6] >> 16) | (ch[..., 7] << 8)
        words = torch.stack([w0, w1, w2, w3, w4, w5], dim=-2)  # (n_m32, n_k128, 2, 6, 32)
        return words.to(torch.uint32).contiguous()
    raise ValueError(f"Unsupported rate: {rate}")


@torch.no_grad()
def pack_tensor_trellis2d(
    W: torch.Tensor,
    rate: float,
    dev: torch.device,
    col_rms: Optional[np.ndarray] = None,
    row_rms: Optional[np.ndarray] = None,
    seed_offset: int = 100003,
) -> Dict[str, torch.Tensor]:
    """Pack a 2D weight matrix (N, K) with Water K-FAC + RHT + 2D Bitshift-Trellis LUT."""
    assert rate in RATE_SPECS, f"Unsupported rate {rate}"
    spec = RATE_SPECS[rate]
    n_s, n_br = spec["n_states"], spec["n_branches"]

    N, K = W.shape
    Wf = W.to(dev, dtype=torch.float32, non_blocking=True)

    # 1. Exact K-FAC Cauchy-Schwarz diagonal preconditioning
    row_fp16, col_fp16, _ = _solve_kfac_scales(Wf, col_rms, row_rms)
    row_scale_cpu = None
    col_scale_cpu = None
    if row_fp16 is not None:
        r_f32 = row_fp16.to(torch.float32)[:, None]
        for r0 in range(0, N, 16384):
            Wf[r0 : r0 + 16384].mul_(r_f32[r0 : r0 + 16384])
        row_scale_cpu = row_fp16.cpu()
        del row_fp16, r_f32
    if col_fp16 is not None:
        c_f32 = col_fp16.to(torch.float32)[None, :]
        for r0 in range(0, N, 16384):
            Wf[r0 : r0 + 16384].mul_(c_f32)
        col_scale_cpu = col_fp16.cpu()
        del col_fp16, c_f32

    energy = 0.0
    for r0 in range(0, N, 16384):
        energy += float(Wf[r0 : r0 + 16384].double().pow(2).sum().item())
    sigma2 = energy / float(N * K)
    if sigma2 <= 0.0:
        del Wf
        return {
            "mode": torch.tensor(0, dtype=torch.int32),
            "shape": torch.tensor([N, K, seed_offset], dtype=torch.int64),
            "rate": torch.tensor(rate, dtype=torch.float32),
            "scale": torch.tensor(0.0, dtype=torch.float32),
        }
    global_rms = math.sqrt(sigma2)

    # 2. Exact 2-sided permuted RHT (or 1-sided for >65536 vocab matrices)
    b_k = largest_pow2_divisor(K)
    b_n = largest_pow2_divisor(N)
    use_two_sided = (N < 65536 and K < 65536 and b_n >= 16)

    cbs = get_universal_codebooks(dev)
    cb_f32 = cbs[rate].float()
    r_idx, c_idx = _get_mma_lane_indices(dev)

    N_pad = ((N + 31) // 32) * 32
    K_pad = ((K + 127) // 128) * 128
    n_m32 = N_pad // 32
    n_k128 = K_pad // 128

    if use_two_sided:
        mode = 3
        X_mat = rht2_fwd(Wf, b_n, b_k, seed_offset)
        del Wf
        X_mat.div_(global_rms)
    else:
        mode = 2
        row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
        # Process in-place in 4096-row chunks to keep VRAM low on 202048x6656 lm_head
        for r0 in range(0, N, 4096):
            r1 = min(N, r0 + 4096)
            blk = Wf[r0:r1].mul(row_sign[r0:r1])
            Wf[r0:r1] = rht_fwd(blk, b_k, seed_offset).div_(global_rms)
            del blk
        X_mat = Wf

    # 3. Chunked GPU Viterbi encoding directly in MMA lane layout!
    u32_per_lane = spec["u32_per_lane"]
    if rate == 2.0:
        packed_cpu = torch.empty((n_m32, n_k128, 2, 32, 4), dtype=torch.uint32)
    else:
        packed_cpu = torch.empty((n_m32, n_k128, 2, u32_per_lane, 32), dtype=torch.uint32)

    # Encode in row chunks of 32 * 16 = 512 rows (peak VRAM < 400 MB even on 202048x6656!)
    m32_chunk = 16
    for m0 in range(0, n_m32, m32_chunk):
        m1 = min(n_m32, m0 + m32_chunk)
        r_start, r_end = m0 * 32, min(N, m1 * 32)
        chunk_rows = (m1 - m0) * 32
        sub = torch.zeros((chunk_rows, K_pad), device=dev, dtype=torch.float32)
        sub[: r_end - r_start, :K] = X_mat[r_start:r_end]
        # Reshape into (chunk_m32, 2, 16, n_k128, 64, 2) -> (chunk_m32, n_k128, 2, 16, 64, 2)
        tiles = sub.view(m1 - m0, 2, 16, n_k128, 64, 2).permute(0, 3, 1, 2, 4, 5)
        # Gather lane sequences: (chunk_m32, n_k128, 2, 32, 32, 2)
        seqs = tiles[:, :, :, r_idx, c_idx, :]
        B_seq = seqs.shape[0] * seqs.shape[1] * 2 * 32
        br, _ = viterbi_encode_2d(seqs.reshape(B_seq, 32, 2), cb_f32, n_s, n_br)
        br = br.reshape(m1 - m0, n_k128, 2, 32, 32)
        packed_cpu[m0:m1] = _pack_branches_to_u32(br, rate).cpu()
        del sub, tiles, seqs, br

    del X_mat

    out = {
        "mode": torch.tensor(mode, dtype=torch.int32),
        "shape": torch.tensor([N, K, seed_offset], dtype=torch.int64),
        "rate": torch.tensor(rate, dtype=torch.float32),
        "scale": torch.tensor(global_rms, dtype=torch.float32),
        "W_packed": packed_cpu,
    }
    if col_scale_cpu is not None:
        out["col_scale"] = col_scale_cpu
    if row_scale_cpu is not None:
        out["row_scale"] = row_scale_cpu
    return out


class Trellis2DLinear(nn.Module):
    """Zero-materialization 2D Bitshift-Trellis LUT linear layer for Tensor Core inference."""

    def __init__(
        self,
        packed: Dict[str, torch.Tensor],
        bias: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.dtype = dtype
        self.dev = device
        self.mode = int(packed["mode"].item())
        self.N, self.K, self.seed_offset = [int(x) for x in packed["shape"].tolist()]
        self.in_features = self.K
        self.out_features = self.N
        self.rate = float(packed["rate"].item())
        self.scale = float(packed["scale"].item())
        self.b_k = largest_pow2_divisor(self.K)
        self.b_n = largest_pow2_divisor(self.N)
        self.N_pad = ((self.N + 31) // 32) * 32
        self.K_pad = ((self.K + 127) // 128) * 128

        if bias is not None:
            self.register_buffer("bias", bias.to(device=device, dtype=dtype), persistent=False)
        else:
            self.bias = None

        if self.mode == 0:
            return

        self.register_buffer("W_packed", packed["W_packed"].to(device), persistent=False)
        cbs = get_universal_codebooks(device)
        cb_u32 = cbs[self.rate].view(torch.uint32).squeeze(-1).contiguous()
        self.register_buffer("cb_u32", cb_u32, persistent=False)

        if "col_scale" in packed:
            self.register_buffer(
                "col_inv", (1.0 / packed["col_scale"].to(device, dtype=torch.float32)), persistent=False
            )
        else:
            self.col_inv = None

        if "row_scale" in packed:
            self.register_buffer(
                "row_inv", (1.0 / packed["row_scale"].to(device, dtype=torch.float32)), persistent=False
            )
        else:
            self.row_inv = None

        s1_k, s2_k = get_rht_signs(self.b_k, device, self.seed_offset)
        self.register_buffer("s1_k", s1_k.contiguous(), persistent=False)
        self.register_buffer("s2_k", s2_k.contiguous(), persistent=False)

        if self.mode == 3:
            perm_k, _ = get_rht_perm(self.K, device, self.seed_offset + 31)
            perm_n, inv_n = get_rht_perm(self.N, device, self.seed_offset + 17)
            s1_n, s2_n = get_rht_signs(self.b_n, device, self.seed_offset + 1)
            self.register_buffer("perm_k", perm_k.contiguous(), persistent=False)
            self.register_buffer("perm_n", perm_n.contiguous(), persistent=False)
            self.register_buffer("inv_n", inv_n.contiguous(), persistent=False)
            self.register_buffer("s1_n", s1_n.contiguous(), persistent=False)
            self.register_buffer("s2_n", s2_n.contiguous(), persistent=False)
            self.row_sign = None
        else:
            self.perm_k = None
            self.perm_n = None
            self.inv_n = None
            self.s1_n = None
            self.s2_n = None
            rs = torch.where((torch.arange(self.N, device=device) & 1) == 0, 1.0, -1.0)
            self.register_buffer("row_sign", rs, persistent=False)

        # Precompute optimal k_splits for 82 SMs (saturate >= 164 blocks)
        n_m32 = self.N_pad // 32
        n_m_blks = (n_m32 + 3) // 4
        n_kt = self.K_pad // 128
        ks = 1
        if n_m_blks < 164:
            need = (164 + n_m_blks - 1) // n_m_blks
            divs = [d for d in range(1, n_kt + 1) if n_kt % d == 0]
            ks = next((d for d in divs if d >= need), divs[-1])
        self.k_splits = ks
        self.blocks = n_m_blks * ks

        fns = _get_cuda_fns()
        key_r = {2.0: "r2", 2.5: "r25", 3.0: "r3"}[self.rate]
        self._fn8 = fns[f"trellis2d_{key_r}_n8"]
        self._fn16 = fns[f"trellis2d_{key_r}_n16"]
        self._fn_pre = fns["rht_pre_gemm_bf16"]
        self._fn_post3 = fns["rht_post_gemm_mode3_bf16"]
        self._fn_post2 = fns["rht_post_gemm_mode2_bf16"]
        self._use_fused_rht = (
            self.dtype == torch.bfloat16
            and self.b_k <= 4096
            and (self.mode != 3 or self.b_n <= 4096)
        )
        self._dispatch = _get_dispatch_lib()
        self._fn_pre_p = int(self._fn_pre)
        self._fn8_p = int(self._fn8)
        self._fn16_p = int(self._fn16)
        self._fn_post_p = int(self._fn_post3 if self.mode == 3 else self._fn_post2)
        self._col_inv_p = self.col_inv.data_ptr() if self.col_inv is not None else 0
        self._perm_k_p = self.perm_k.data_ptr() if self.perm_k is not None else 0
        self._s1_k_p = self.s1_k.data_ptr()
        self._s2_k_p = self.s2_k.data_ptr()
        self._w_p = self.W_packed.data_ptr()
        self._cb_p = self.cb_u32.data_ptr()
        self._s1_n_p = self.s1_n.data_ptr() if self.s1_n is not None else 0
        self._s2_n_p = self.s2_n.data_ptr() if self.s2_n is not None else 0
        self._perm_n_p = self.perm_n.data_ptr() if self.perm_n is not None else 0
        self._row_inv_p = self.row_inv.data_ptr() if self.row_inv is not None else 0
        self._bias_p = self.bias.data_ptr() if self.bias is not None else 0

    def _run_gemm(self, x_f16: torch.Tensor) -> torch.Tensor:
        """Run Tensor Core Trellis2D GEMM on x_f16: (B, K_pad) -> (B, N) float32."""
        from cuda.bindings import driver

        B = x_f16.shape[0]
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        if self.k_splits == 1:
            y_all = torch.empty((B, self.N), device=self.dev, dtype=torch.float32)
        else:
            y_all = torch.zeros((B, self.N), device=self.dev, dtype=torch.float32)

        off = 0
        while off < B:
            rem = B - off
            if rem <= 8:
                n_act = rem
                fn = self._fn8
            else:
                n_act = min(16, rem)
                fn = self._fn16
            x_chunk = x_f16[off : off + n_act]
            y_chunk = y_all[off : off + n_act]
            c_args = [
                ctypes.c_uint64(self.W_packed.data_ptr()),
                ctypes.c_uint64(self.cb_u32.data_ptr()),
                ctypes.c_uint64(x_chunk.data_ptr()),
                ctypes.c_uint64(y_chunk.data_ptr()),
                ctypes.c_int32(self.N),
                ctypes.c_int32(self.K_pad),
                ctypes.c_int32(n_act),
                ctypes.c_int32(self.k_splits),
                ctypes.c_float(self.scale),
            ]
            ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            driver.cuLaunchKernel(fn, self.blocks, 1, 1, 128, 1, 1, 0, stream, ptrs, 0)
            off += n_act
        return y_all

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.K)
        if self.mode == 0:
            y = torch.zeros((x2.shape[0], self.N), device=self.dev, dtype=self.dtype)
            if self.bias is not None:
                y = y + self.bias
            return y.reshape(*orig_shape[:-1], self.N)

        if self._use_fused_rht and x2.dtype == torch.bfloat16:
            x2c = x2 if x2.is_contiguous() else x2.contiguous()
            B = x2c.shape[0]
            xp_p, yf_p = _get_scratch(self.dev, B * self.K_pad, B * self.N)
            y = torch.empty((B, self.N), device=self.dev, dtype=torch.bfloat16)
            stream = torch.cuda.current_stream(self.dev).cuda_stream
            self._dispatch.trellis2d_fused_bf16(
                self._fn_pre_p, self._fn8_p, self._fn16_p, self._fn_post_p,
                x2c.data_ptr(), self._col_inv_p, self._perm_k_p, self._s1_k_p, self._s2_k_p,
                self._w_p, self._cb_p,
                self._s1_n_p, self._s2_n_p, self._perm_n_p, self._row_inv_p, self._bias_p,
                xp_p, yf_p, y.data_ptr(),
                B, self.N, self.K, self.K_pad, self.b_k, self.b_n,
                self.mode, self.blocks, self.k_splits, self.scale,
                stream,
            )
            return y.reshape(*orig_shape[:-1], self.N)

        xf = x2.to(torch.float32)
        if self.col_inv is not None:
            xf = xf * self.col_inv

        if self.mode == 3:
            xf = xf.index_select(1, self.perm_k)
        xf = rht_fwd(xf, self.b_k, self.seed_offset)

        if self.K_pad != self.K:
            xp = torch.zeros((xf.shape[0], self.K_pad), device=self.dev, dtype=torch.float16)
            xp[:, : self.K] = xf.to(torch.float16)
        else:
            xp = xf.to(torch.float16).contiguous()

        yf = self._run_gemm(xp)

        if self.mode == 3:
            yf = rht_inv(yf, self.b_n, self.seed_offset + 1)
            yf = yf.index_select(1, self.inv_n)
        else:
            yf = yf * self.row_sign

        if self.row_inv is not None:
            yf = yf * self.row_inv

        y = yf.to(self.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.N)


def allocate_trellis2d_rates(
    names: List[str],
    rows: np.ndarray,
    cols: np.ndarray,
    w_sens: np.ndarray,
    mean_sq: np.ndarray,
    target_bytes: int,
    precond_gains: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], int]:
    """Greedy-optimal Fisher allocator over {2.0, 2.5, 3.0} bpw for 2D Bitshift-Trellis LUT."""
    gains = precond_gains or {}
    rates = {n: 2.0 for n in names}
    overhead = int(np.sum((rows + cols) * 2))
    numels = (rows.astype(np.int64) * cols.astype(np.int64))
    cur_bytes = overhead + int(np.sum((numels * 2) // 8))

    candidates = []
    for i, name in enumerate(names):
        g = float(gains.get(name, 1.0))
        eff_w = float(w_sens[i]) * float(mean_sq[i]) / max(g, 1e-12)
        add_bytes = int(numels[i]) // 16  # +0.5 bpw = numel / 16 bytes
        for r_from, r_to in ((2.0, 2.5), (2.5, 3.0)):
            dd = RATE_SPECS[r_from]["mse"] - RATE_SPECS[r_to]["mse"]
            candidates.append((eff_w * dd, name, r_from, r_to, add_bytes))

    candidates.sort(key=lambda x: -x[0])
    for score, name, r_from, r_to, add_bytes in candidates:
        if cur_bytes + add_bytes <= target_bytes and rates[name] == r_from:
            rates[name] = r_to
            cur_bytes += add_bytes

    return rates, cur_bytes


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


def _get_submodule_or_none(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


@torch.no_grad()
def load_trellis2d_into_model(
    model: nn.Module,
    packed_dir: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    key_prefix_strip: Optional[str] = None,
) -> Dict[str, int]:
    """Load a packed `trellis2d_manifest.json` checkpoint directly into any nn.Module on GPU.

    Replaces quantized `nn.Linear` modules with `Trellis2DLinear` and copies passthrough
    parameters/buffers (embeddings, norms, conv kernels, codebooks, router weights) directly
    to `device` without ever materializing full BF16 weights.
    """
    import json
    from safetensors import safe_open

    manifest_path = os.path.join(packed_dir, "trellis2d_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    def _norm_key(k: str) -> str:
        if key_prefix_strip and k.startswith(key_prefix_strip):
            return k[len(key_prefix_strip):]
        return k

    # Group passthrough and quantized entries by shard to open each shard once
    shard_passthrough: Dict[str, List[str]] = {}
    for orig_k, shard in manifest.get("passthrough", {}).items():
        shard_passthrough.setdefault(shard, []).append(orig_k)

    shard_quant: Dict[str, List[Tuple[str, dict]]] = {}
    for orig_k, entry in manifest.get("quantized", {}).items():
        shard_quant.setdefault(entry["shard"], []).append((orig_k, entry))

    all_shards = sorted(set(shard_passthrough.keys()) | set(shard_quant.keys()))
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())

    # First collect any biases belonging to quantized linears
    bias_cache: Dict[str, torch.Tensor] = {}
    n_quant = 0
    n_pass = 0

    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k in shard_passthrough.get(shard, []):
                nk = _norm_key(orig_k)
                t = f.get_tensor(orig_k)
                if nk.endswith(".bias"):
                    mod_name = nk[:-5]
                    if any(_norm_key(qk) == mod_name + ".weight" for qk in manifest.get("quantized", {})):
                        bias_cache[mod_name] = t
                        continue
                if nk in param_map:
                    p = param_map[nk]
                    p_parent_name, p_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, p_parent_name) if p_parent_name else model
                    if parent is not None:
                        setattr(parent, p_attr, nn.Parameter(t.to(device=device, dtype=dtype), requires_grad=False))
                        n_pass += 1
                elif nk in buf_map:
                    b_parent_name, b_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
                    if parent is not None:
                        parent.register_buffer(b_attr, t.to(device=device, dtype=t.dtype), persistent=False)
                        n_pass += 1

    # Now instantiate Trellis2DLinear modules shard by shard
    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k, entry in shard_quant.get(shard, []):
                nk = _norm_key(orig_k)
                if not nk.endswith(".weight"):
                    continue
                mod_name = nk[:-7]
                if _get_submodule_or_none(model, mod_name) is None:
                    continue
                packed = {pk: f.get_tensor(full_k) for pk, full_k in entry["keys"].items()}
                bias = bias_cache.get(mod_name)
                lin = Trellis2DLinear(packed, bias=bias, dtype=dtype, device=device)
                _set_submodule(model, mod_name, lin)
                n_quant += 1

    # Ensure any remaining uninitialized buffers (like rotary inv_freq) are on device
    for name, buf in list(model.named_buffers()):
        if buf.device != device and not buf.is_meta:
            b_parent_name, b_attr = (name.rsplit(".", 1) if "." in name else ("", name))
            parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
            if parent is not None:
                parent.register_buffer(b_attr, buf.to(device=device), persistent=False)

    return {"quantized": n_quant, "passthrough": n_pass}

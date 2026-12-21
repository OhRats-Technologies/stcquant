"""First-party NVRTC CUDA kernels for LFM3-Omni-2B and d1-Omni-2B decode & prefill.

All decode kernels are 100% CUDA-Graph-safe: zero host-device syncs, zero dynamic
allocations, GPU-resident `pos0_i32` scalar, and register-safe in-place state shifts.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_CACHE_DIR = Path.home() / ".cache" / "water" / "lfm3_kernels"
_MOD_CACHE: Dict[str, object] = {}
_FN_CACHE: Dict[Tuple[str, str], object] = {}

_CUDA_SRC = r"""
#include <cuda_bf16.h>

typedef __nv_bfloat16 B;
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) smem[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (tid < 8) ? smem[tid] : 0.0f;
        x = warp_sum(x);
        if (tid == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Fused LFM3 ShortConv decode step (K=7 depthwise, state_len=6):
//    - Reads BCx = [B(D) | C(D) | x(D)] BF16
//    - Computes u = B * x in FP32
//    - Loads all 6 old state taps into registers (zero RAW race)
//    - Computes width-7 depthwise conv in FP32 (optional bias)
//    - Shifts state in-place: state[0..4] = old[1..5], state[5] = u_bf16
//    - Writes y = C * conv_out BF16
// Grid: (ceil(D / 256),), Block: (256,)
// ---------------------------------------------------------------------------
extern "C" __global__ void lfm3_short_conv_step_bf16(
    const B* __restrict__ bcx,       // (1, 1, 3*D)
    B* __restrict__ state,           // (D, 6) contiguous
    const B* __restrict__ weight,    // (D, 7) contiguous
    const B* __restrict__ bias,      // (D,) or nullptr
    B* __restrict__ y_out,           // (1, 1, D)
    int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    float b_val = bf16_f(bcx[d]);
    float c_val = bf16_f(bcx[D + d]);
    float x_val = bf16_f(bcx[2 * D + d]);
    B u_bf = f_bf16(b_val * x_val);
    float u = bf16_f(u_bf);

    B* st = state + d * 6;
    B s0 = st[0];
    B s1 = st[1];
    B s2 = st[2];
    B s3 = st[3];
    B s4 = st[4];
    B s5 = st[5];

    // Shift window in-place after reading all 6 prior taps
    st[0] = s1;
    st[1] = s2;
    st[2] = s3;
    st[3] = s4;
    st[4] = s5;
    st[5] = u_bf;

    const B* w = weight + d * 7;
    float acc = bf16_f(s0) * bf16_f(w[0]);
    acc = fmaf(bf16_f(s1), bf16_f(w[1]), acc);
    acc = fmaf(bf16_f(s2), bf16_f(w[2]), acc);
    acc = fmaf(bf16_f(s3), bf16_f(w[3]), acc);
    acc = fmaf(bf16_f(s4), bf16_f(w[4]), acc);
    acc = fmaf(bf16_f(s5), bf16_f(w[5]), acc);
    acc = fmaf(u,          bf16_f(w[6]), acc);
    if (bias != nullptr) acc += bf16_f(bias[d]);

    // Match HF dtype round-trip: conv_out cast to BF16 before multiplying by C
    float conv_bf = bf16_f(f_bf16(acc));
    y_out[d] = f_bf16(c_val * conv_bf);
}

// ---------------------------------------------------------------------------
// 2. Fused LFM3 ShortConv prefill/eval (K=7 depthwise, full sequence T):
//    - Reads BCx (T, 3*D) BF16
//    - Computes y[t, d] = C[t, d] * sum_{k=0..6} (B*x)[t+k-6, d] * w[d, k]
// Grid: (ceil(T / 64), ceil(D / 32)) — wait, simpler: (D, ceil(T / 256))
// ---------------------------------------------------------------------------
extern "C" __global__ void lfm3_short_conv_prefill_bf16(
    const B* __restrict__ bcx,       // (T, 3*D) contiguous
    const B* __restrict__ weight,    // (D, 7) contiguous
    const B* __restrict__ bias,      // (D,) or nullptr
    B* __restrict__ y_out,           // (T, D) contiguous
    int T, int D
) {
    int d = blockIdx.x * 4 + threadIdx.y;
    int t = blockIdx.y * 64 + threadIdx.x;
    if (d >= D || t >= T) return;

    const B* w = weight + d * 7;
    float w_reg[7];
    #pragma unroll
    for (int k = 0; k < 7; ++k) w_reg[k] = bf16_f(w[k]);
    float bias_v = (bias != nullptr) ? bf16_f(bias[d]) : 0.0f;

    float acc = bias_v;
    int stride = 3 * D;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int pos = t + k - 6;
        if (pos >= 0) {
            const B* row = bcx + (size_t)pos * stride;
            float u = bf16_f(f_bf16(bf16_f(row[d]) * bf16_f(row[2 * D + d])));
            acc = fmaf(u, w_reg[k], acc);
        }
    }
    float c_val = bf16_f(bcx[(size_t)t * stride + D + d]);
    y_out[(size_t)t * D + d] = f_bf16(c_val * bf16_f(f_bf16(acc)));
}

// ---------------------------------------------------------------------------
// 3. Fused QKV split + QK-RMSNorm + FP32 RoPE + KV-cache scatter (single tok)
//    - Supports both fused QKV buffer and separate q/k/v pointers
//    - Supports exact zero-tail partial RoPE via precomputed cos/sin tables
//    - Supports both linear and modulo-ring KV caches
// Grid: (H_q + 2 * H_kv,), Block: (D,) (D <= 256, LFM3 uses D=128)
// ---------------------------------------------------------------------------
extern "C" __global__ void lfm3_qkv_norm_rope_kv_bf16(
    const B* __restrict__ q_src,     // (H_q*D,)
    const B* __restrict__ k_src,     // (H_kv*D,)
    const B* __restrict__ v_src,     // (H_kv*D,)
    const B* __restrict__ q_norm_w,  // (D,)
    const B* __restrict__ k_norm_w,  // (D,)
    const float* __restrict__ cos_t, // (max_seq, D) float32
    const float* __restrict__ sin_t, // (max_seq, D) float32
    const int* __restrict__ pos_ptr, // (1,) int32 on GPU
    B* __restrict__ q_out,           // (H_q, D) == (1, H_q, 1, D)
    B* __restrict__ k_cache,         // (H_kv, cap, D)
    B* __restrict__ v_cache,         // (H_kv, cap, D)
    int H_q, int H_kv, int D, int cap, int is_ring, float eps
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int pos = *pos_ptr;
    int slot = is_ring ? (pos % cap) : pos;

    // Value heads: plain copy into v_cache[h_kv, slot, :]
    if (bid >= H_q + H_kv) {
        int h = bid - (H_q + H_kv);
        if (tid < D) {
            v_cache[((size_t)h * cap + slot) * D + tid] = v_src[h * D + tid];
        }
        return;
    }

    bool is_q = (bid < H_q);
    int h = is_q ? bid : (bid - H_q);
    const B* src = is_q ? (q_src + h * D) : (k_src + h * D);
    const B* nw = is_q ? q_norm_w : k_norm_w;

    __shared__ float s_x[256];
    __shared__ float s_sum[8];

    float val = (tid < D) ? bf16_f(src[tid]) : 0.0f;
    float sq = val * val;
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        int n_warps = (D + 31) >> 5;
        for (int i = 0; i < n_warps; ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();

    if (tid < D) {
        // Match HF: norm result rounded to BF16 before FP32 RoPE
        float normed = bf16_f(f_bf16(val * s_sum[0])) * bf16_f(nw[tid]);
        s_x[tid] = bf16_f(f_bf16(normed));
    }
    __syncthreads();

    if (tid < D) {
        int half = D >> 1;
        float x_i = s_x[tid];
        float x_rot = (tid < half) ? (-s_x[tid + half]) : s_x[tid - half];
        const float* cp = cos_t + (size_t)pos * D;
        const float* sp = sin_t + (size_t)pos * D;
        float out_f = x_i * cp[tid] + x_rot * sp[tid];
        B out_b = f_bf16(out_f);
        if (is_q) {
            q_out[h * D + tid] = out_b;
        } else {
            k_cache[((size_t)h * cap + slot) * D + tid] = out_b;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused gate_proj dot product + sigmoid * attn_out (single token)
//    - attn_out: (H_q, D) BF16 straight from flash_decode_bf16
//    - gate_w:   (H_q, H) BF16
//    - h_norm:   (H,) BF16
//    - out:      (H_q * D,) BF16
// Grid: (H_q,), Block: (128,)
// ---------------------------------------------------------------------------
extern "C" __global__ void lfm3_attn_gate_dot_bf16(
    const B* __restrict__ attn_out,  // (H_q, D)
    const B* __restrict__ h_norm,    // (H,)
    const B* __restrict__ gate_w,    // (H_q, H)
    B* __restrict__ out,             // (H_q * D,)
    int H, int D
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    const B* gw = gate_w + (size_t)h * H;

    float acc = 0.0f;
    if ((H & 7) == 0 && ((((size_t)gw | (size_t)h_norm) & 15u) == 0)) {
        const uint4* gw4 = reinterpret_cast<const uint4*>(gw);
        const uint4* hn4 = reinterpret_cast<const uint4*>(h_norm);
        int n4 = H >> 3;
        for (int i = tid; i < n4; i += blockDim.x) {
            uint4 gv = gw4[i];
            uint4 hv = hn4[i];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = __bfloat1622float2(g2[k]);
                float2 hf = __bfloat1622float2(h2[k]);
                acc = fmaf(gf.x, hf.x, acc);
                acc = fmaf(gf.y, hf.y, acc);
            }
        }
    } else {
        for (int i = tid; i < H; i += blockDim.x) {
            acc = fmaf(bf16_f(gw[i]), bf16_f(h_norm[i]), acc);
        }
    }
    __shared__ float s_sum[4];
    __shared__ float s_gate;
    acc = warp_sum(acc);
    if ((tid & 31) == 0) s_sum[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        // Match HF BF16 linear output before sigmoid
        float g_bf = bf16_f(f_bf16(tot));
        s_gate = bf16_f(f_bf16(1.0f / (1.0f + expf(-g_bf))));
    }
    __syncthreads();

    float g = s_gate;
    const B* ao = attn_out + h * D;
    B* dst = out + h * D;
    for (int i = tid; i < D; i += blockDim.x) {
        dst[i] = f_bf16(bf16_f(ao[i]) * g);
    }
}

// ---------------------------------------------------------------------------
// 5. Fused sandwich post-RMSNorm + residual add + next pre-RMSNorm (1 token)
//    res_io = res_io + rmsnorm(x, post_w, eps)
//    norm_out = rmsnorm(res_io, next_w, eps)    (if next_w != nullptr)
//    H=2048 -> 256 threads * 8 elements in registers (zero extra HBM trips!)
// Grid: (1,), Block: (256,)
// ---------------------------------------------------------------------------
extern "C" __global__ void lfm3_post_norm_add_pre_norm_bf16(
    B* __restrict__ res_io,          // (H,) updated in-place
    const B* __restrict__ x,         // (H,) operator or ffn output
    const B* __restrict__ post_w,    // (H,)
    const B* __restrict__ next_w,    // (H,) or nullptr
    B* __restrict__ norm_out,        // (H,) or nullptr
    int H, float eps
) {
    int tid = threadIdx.x;
    if (H == 2048) {
        float xv[8], rv[8];
        float sq_x = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;
            float xi = bf16_f(x[idx]);
            xv[i] = xi;
            sq_x += xi * xi;
        }
        float inv_x = rsqrtf(block_sum_256(sq_x) / 2048.0f + eps);

        float sq_r = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int idx = tid + i * 256;
            float pn = bf16_f(f_bf16(bf16_f(f_bf16(xv[i] * inv_x)) * bf16_f(post_w[idx])));
            float ri = bf16_f(f_bf16(bf16_f(res_io[idx]) + pn));
            rv[i] = ri;
            res_io[idx] = f_bf16(ri);
            sq_r += ri * ri;
        }
        if (next_w != nullptr && norm_out != nullptr) {
            float inv_r = rsqrtf(block_sum_256(sq_r) / 2048.0f + eps);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = tid + i * 256;
                norm_out[idx] = f_bf16(bf16_f(f_bf16(rv[i] * inv_r)) * bf16_f(next_w[idx]));
            }
        }
        return;
    }

    // Generic fallback for any H
    float sq_x = 0.0f;
    for (int idx = tid; idx < H; idx += 256) {
        float xi = bf16_f(x[idx]);
        sq_x += xi * xi;
    }
    float inv_x = rsqrtf(block_sum_256(sq_x) / (float)H + eps);
    float sq_r = 0.0f;
    for (int idx = tid; idx < H; idx += 256) {
        float xi = bf16_f(x[idx]);
        float pn = bf16_f(f_bf16(bf16_f(f_bf16(xi * inv_x)) * bf16_f(post_w[idx])));
        float ri = bf16_f(f_bf16(bf16_f(res_io[idx]) + pn));
        res_io[idx] = f_bf16(ri);
        sq_r += ri * ri;
    }
    if (next_w != nullptr && norm_out != nullptr) {
        float inv_r = rsqrtf(block_sum_256(sq_r) / (float)H + eps);
        for (int idx = tid; idx < H; idx += 256) {
            float ri = bf16_f(res_io[idx]);
            norm_out[idx] = f_bf16(bf16_f(f_bf16(ri * inv_r)) * bf16_f(next_w[idx]));
        }
    }
}
"""


def _compile_cubin(device: torch.device) -> Path:
    maj, min_ = torch.cuda.get_device_capability(device)
    sha = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cubin_path = _CACHE_DIR / f"lfm3_kernels_sm{maj}{min_}_{sha}.cubin"
    if cubin_path.is_file():
        return cubin_path

    from cuda.bindings import nvrtc

    def _ok(res):
        if isinstance(res, tuple):
            err = res[0]
            rest = res[1:]
        else:
            err, rest = res, ()
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC failed: {err}")
        return rest[0] if len(rest) == 1 else rest

    inc_dirs = ["/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"]
    opts = [
        f"--gpu-architecture=sm_{maj}{min_}".encode(),
        b"--std=c++17",
    ]
    for d in inc_dirs:
        if Path(d).is_dir():
            opts.append(f"-I{d}".encode())

    prog = _ok(nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode("utf-8"), b"lfm3_kernels.cu", 0, [], []))
    err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if isinstance(err, tuple):
        err = err[0]
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        log_sz = _ok(nvrtc.nvrtcGetProgramLogSize(prog))
        log = bytearray(log_sz)
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"NVRTC compile error:\n{log.decode('utf-8', errors='replace')}")

    cubin_sz = _ok(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = bytearray(cubin_sz)
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    nvrtc.nvrtcDestroyProgram(prog)
    cubin_path.write_bytes(cubin)
    return cubin_path


def _get_fn(name: str, device: torch.device):
    dev_key = str(device)
    cache_key = (dev_key, name)
    if cache_key in _FN_CACHE:
        return _FN_CACHE[cache_key]
    from cuda.bindings import driver

    if dev_key not in _MOD_CACHE:
        cubin_path = _compile_cubin(device)
        data = cubin_path.read_bytes()
        e, mod = driver.cuModuleLoadData(data)
        if e != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {e}")
        _MOD_CACHE[dev_key] = mod

    e, fn = driver.cuModuleGetFunction(_MOD_CACHE[dev_key], name.encode("ascii"))
    if e != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuModuleGetFunction({name}) failed: {e}")
    _FN_CACHE[cache_key] = fn
    return fn


def _launch(fn, grid: Tuple[int, int, int], block: Tuple[int, int, int], args, device: torch.device) -> None:
    from cuda.bindings import driver

    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream(device).cuda_stream
    e = driver.cuLaunchKernel(
        fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, stream, ptrs, 0
    )
    if isinstance(e, tuple):
        e = e[0]
    if e != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel failed: {e}")


def lfm3_short_conv_step(
    bcx: torch.Tensor,
    state: torch.Tensor,
    weight: torch.Tensor,
    y_out: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> None:
    """Single-token fused LFM3 gated short-conv step (updates `state` in-place)."""
    D = weight.shape[0]
    fn = _get_fn("lfm3_short_conv_step_bf16", bcx.device)
    bias_p = bias.data_ptr() if bias is not None else 0
    args = [
        ctypes.c_uint64(bcx.data_ptr()),
        ctypes.c_uint64(state.data_ptr()),
        ctypes.c_uint64(weight.data_ptr()),
        ctypes.c_uint64(bias_p),
        ctypes.c_uint64(y_out.data_ptr()),
        ctypes.c_int32(D),
    ]
    _launch(fn, ((D + 255) // 256, 1, 1), (256, 1, 1), args, bcx.device)


def lfm3_short_conv_prefill(
    bcx: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Full-sequence fused LFM3 gated short-conv for prefill/eval (`bcx`: `(T, 3*D)`)."""
    T = bcx.shape[0]
    D = weight.shape[0]
    y_out = torch.empty((T, D), device=bcx.device, dtype=bcx.dtype)
    fn = _get_fn("lfm3_short_conv_prefill_bf16", bcx.device)
    bias_p = bias.data_ptr() if bias is not None else 0
    args = [
        ctypes.c_uint64(bcx.data_ptr()),
        ctypes.c_uint64(weight.data_ptr()),
        ctypes.c_uint64(bias_p),
        ctypes.c_uint64(y_out.data_ptr()),
        ctypes.c_int32(T),
        ctypes.c_int32(D),
    ]
    _launch(fn, ((D + 3) // 4, (T + 63) // 64, 1), (64, 4, 1), args, bcx.device)
    return y_out


def lfm3_qkv_norm_rope_kv(
    q_ptr: int,
    k_ptr: int,
    v_ptr: int,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    pos_i32: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    is_ring: bool,
    eps: float,
) -> None:
    """Single-token QKV split + QK-RMSNorm + FP32 RoPE + KV-cache scatter."""
    H_q = q_out.shape[1]
    H_kv = k_cache.shape[1]
    cap = k_cache.shape[2]
    D = k_cache.shape[3]
    fn = _get_fn("lfm3_qkv_norm_rope_kv_bf16", q_out.device)
    args = [
        ctypes.c_uint64(q_ptr),
        ctypes.c_uint64(k_ptr),
        ctypes.c_uint64(v_ptr),
        ctypes.c_uint64(q_norm_w.data_ptr()),
        ctypes.c_uint64(k_norm_w.data_ptr()),
        ctypes.c_uint64(cos_t.data_ptr()),
        ctypes.c_uint64(sin_t.data_ptr()),
        ctypes.c_uint64(pos_i32.data_ptr()),
        ctypes.c_uint64(q_out.data_ptr()),
        ctypes.c_uint64(k_cache.data_ptr()),
        ctypes.c_uint64(v_cache.data_ptr()),
        ctypes.c_int32(H_q),
        ctypes.c_int32(H_kv),
        ctypes.c_int32(D),
        ctypes.c_int32(cap),
        ctypes.c_int32(1 if is_ring else 0),
        ctypes.c_float(eps),
    ]
    _launch(fn, (H_q + 2 * H_kv, 1, 1), (max(32, D), 1, 1), args, q_out.device)


def lfm3_attn_gate_dot(
    attn_out: torch.Tensor,
    h_norm: torch.Tensor,
    gate_w: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Fused per-head sigmoid(gate_w @ h_norm) * attn_out -> flat `(1, 1, H_q*D)`."""
    H_q = attn_out.shape[1]
    D = attn_out.shape[3]
    H = h_norm.shape[-1]
    fn = _get_fn("lfm3_attn_gate_dot_bf16", attn_out.device)
    args = [
        ctypes.c_uint64(attn_out.data_ptr()),
        ctypes.c_uint64(h_norm.data_ptr()),
        ctypes.c_uint64(gate_w.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(H),
        ctypes.c_int32(D),
    ]
    _launch(fn, (H_q, 1, 1), (128, 1, 1), args, attn_out.device)


def lfm3_post_norm_add_pre_norm(
    res_io: torch.Tensor,
    x: torch.Tensor,
    post_w: torch.Tensor,
    next_w: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    eps: float,
) -> None:
    """Fused `res += rmsnorm(x, post_w); norm_out = rmsnorm(res, next_w)`."""
    H = res_io.shape[-1]
    fn = _get_fn("lfm3_post_norm_add_pre_norm_bf16", res_io.device)
    nw_p = next_w.data_ptr() if next_w is not None else 0
    no_p = norm_out.data_ptr() if norm_out is not None else 0
    args = [
        ctypes.c_uint64(res_io.data_ptr()),
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_uint64(post_w.data_ptr()),
        ctypes.c_uint64(nw_p),
        ctypes.c_uint64(no_p),
        ctypes.c_int32(H),
        ctypes.c_float(eps),
    ]
    _launch(fn, (1, 1, 1), (256, 1, 1), args, res_io.device)


__all__ = [
    "lfm3_short_conv_step",
    "lfm3_short_conv_prefill",
    "lfm3_qkv_norm_rope_kv",
    "lfm3_attn_gate_dot",
    "lfm3_post_norm_add_pre_norm",
]

"""First-party NVRTC CUDA kernels for NemoChonk-Nano-95B (GDP, DSA, wide residual, MoE).

CUDA-Graph-safe: zero host-device syncs, zero dynamic allocations, GPU-resident pos_buf.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
from pathlib import Path
from typing import Dict, Optional

import torch

_CACHE_DIR = Path.home() / ".cache" / "water" / "nemochonk_kernels"
_MOD_CACHE: Dict[str, object] = {}
_FN_CACHE: Dict[tuple, object] = {}

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>

typedef __nv_bfloat16 B;
typedef unsigned int u32;

static __device__ __forceinline__ float bf16_f(B x) { return __bfloat162float(x); }
static __device__ __forceinline__ B f_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float softplus_exact(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }
static __device__ __forceinline__ float relu2_clamped(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float a = 16.0f * tanhf(x * (1.0f / 16.0f));
    return a * a;
}
static __device__ __forceinline__ float expert_relu2_exact(float x) {
    float xb = bf16_f(f_bf16(x));
    if (!(xb > 0.0f)) return 0.0f;
    float a = bf16_f(f_bf16(16.0f * tanhf(xb * (1.0f / 16.0f))));
    return a * a;
}
static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s[8];
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) s[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (tid < 8) ? s[tid] : 0.0f;
        x = warp_sum(x);
        if (tid == 0) s[0] = x;
    }
    __syncthreads();
    return s[0];
}
static __device__ __forceinline__ void fwht_smem(float* s, int n, int tid, int nt) {
    int half_n = n >> 1;
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int p = tid; p < half_n; p += nt) {
            int g = p / len;
            int j = p - g * len;
            int i0 = g * step + j;
            int i1 = i0 + len;
            float a = s[i0], b = s[i1];
            s[i0] = a + b; s[i1] = a - b;
        }
        __syncthreads();
    }
}

extern "C" __global__ void wide_init_bf16(const B* __restrict__ emb, float* __restrict__ r, int T, int H) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= H) return;
    float v = bf16_f(emb[(size_t)t * H + i]);
    size_t base = (size_t)t * 3 * H + i;
    r[base] = v; r[base + H] = v; r[base + 2 * H] = v;
}

extern "C" __global__ void wide_write_read_bf16(
    float* __restrict__ r, const B* __restrict__ w_logit, const B* __restrict__ ret_logit,
    const B* __restrict__ upd, const B* __restrict__ extra,
    const B* __restrict__ r1_logit, const B* __restrict__ r1_norm, B* __restrict__ r1_out,
    const B* __restrict__ r2_logit, const B* __restrict__ r2_norm, B* __restrict__ r2_out,
    int has_write, int n_reads, int T, int H
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T) return;
    float* base = r + (size_t)t * 3 * H;
    size_t row = (size_t)t * H;
    if (has_write) {
        float a0 = 1.0f - 0.1f * sigm(-bf16_f(ret_logit[0]));
        float a1 = 1.0f - 0.1f * sigm(-bf16_f(ret_logit[1]));
        float a2 = 1.0f - 0.1f * sigm(-bf16_f(ret_logit[2]));
        float b0 = 2.0f * sigm(bf16_f(w_logit[0]));
        float b1 = 2.0f * sigm(bf16_f(w_logit[1]));
        float b2 = 2.0f * sigm(bf16_f(w_logit[2]));
        for (int i = tid; i < H; i += 256) {
            float u = bf16_f(upd[row + i]) + (extra ? bf16_f(extra[row + i]) : 0.0f);
            base[i] = fmaf(b0, u, a0 * base[i]);
            base[H + i] = fmaf(b1, u, a1 * base[H + i]);
            base[2 * H + i] = fmaf(b2, u, a2 * base[2 * H + i]);
        }
    }
    if (n_reads >= 1) {
        float w0 = sigm(bf16_f(r1_logit[0])), w1 = sigm(bf16_f(r1_logit[1])), w2 = sigm(bf16_f(r1_logit[2]));
        float sq = 0.0f;
        for (int i = tid; i < H; i += 256) {
            float z = w0 * base[i] + w1 * base[H + i] + w2 * base[2 * H + i];
            sq += z * z;
        }
        float inv = rsqrtf(block_sum_256(sq) / (float)H + 1e-5f);
        for (int i = tid; i < H; i += 256) {
            float z = w0 * base[i] + w1 * base[H + i] + w2 * base[2 * H + i];
            r1_out[row + i] = f_bf16(z * inv * bf16_f(r1_norm[i]));
        }
    }
    if (n_reads >= 2) {
        float w0 = sigm(bf16_f(r2_logit[0])), w1 = sigm(bf16_f(r2_logit[1])), w2 = sigm(bf16_f(r2_logit[2]));
        float sq = 0.0f;
        for (int i = tid; i < H; i += 256) {
            float z = w0 * base[i] + w1 * base[H + i] + w2 * base[2 * H + i];
            sq += z * z;
        }
        float inv = rsqrtf(block_sum_256(sq) / (float)H + 1e-5f);
        for (int i = tid; i < H; i += 256) {
            float z = w0 * base[i] + w1 * base[H + i] + w2 * base[2 * H + i];
            r2_out[row + i] = f_bf16(z * inv * bf16_f(r2_norm[i]));
        }
    }
}

extern "C" __global__ void relu2_clamp_bf16(B* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f_bf16(relu2_clamped(bf16_f(x[i])));
}

// Compatible with water_moe_dn_silu_r3_bf16 launcher signature (7 args).
extern "C" __global__ void expert_relu2_rht_bf16(
    const B* __restrict__ x_in, const float* __restrict__ s1, const float* __restrict__ s2,
    half* __restrict__ x_out, int n_pairs, int K, int b_k
) {
    extern __shared__ float smem[];
    int n_blks = K / b_k;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= n_pairs) return;
    int tid = threadIdx.x, nt = blockDim.x, col_base = blk * b_k;
    float inv_sqrt = rsqrtf((float)b_k);
    const B* xr = x_in + (size_t)row * K + col_base;
    for (int i = tid; i < b_k; i += nt) smem[i] = expert_relu2_exact(bf16_f(xr[i])) * s1[i];
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) smem[i] = smem[i] * inv_sqrt * s2[i];
    __syncthreads();
    fwht_smem(smem, b_k, tid, nt);
    for (int i = tid; i < b_k; i += nt) x_out[(size_t)row * K + col_base + i] = __float2half(smem[i] * inv_sqrt);
}

extern "C" __global__ void route_norm_sigmoid_top10(
    const B* __restrict__ logits, const float* __restrict__ bias,
    int* __restrict__ ids, float* __restrict__ weights, int T, float routed_scale
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    float p = sigm(bf16_f(logits[(size_t)t * 512 + i]));
    float rank = p + bias[i];
    __shared__ float wv[16][10], wp[16][10];
    __shared__ int wi[16][10];
    for (int k = 0; k < 10; ++k) {
        float bv = rank; int bi = i;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float bp = __shfl_sync(0xffffffffu, p, bi & 31);
        if (lane == 0) { wv[warp][k] = bv; wp[warp][k] = bp; wi[warp][k] = bi; }
        if (i == bi) rank = -1e38f;
    }
    __syncthreads();
    if (warp == 0) {
        int pos = 0; float prob[10];
        for (int k = 0; k < 10; ++k) {
            float bv = (lane < 16) ? wv[lane][pos] : -1e38f;
            float bp = (lane < 16) ? wp[lane][pos] : 0.0f;
            int bi = (lane < 16) ? wi[lane][pos] : 512, bw = lane;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, d);
                float op = __shfl_xor_sync(0xffffffffu, bp, d);
                int oi = __shfl_xor_sync(0xffffffffu, bi, d);
                int ow = __shfl_xor_sync(0xffffffffu, bw, d);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bp = op; bi = oi; bw = ow; }
            }
            if (lane == 0) { ids[t * 10 + k] = bi; prob[k] = bp; }
            if (lane == bw) pos++;
        }
        if (lane == 0) {
            float sum = 0.0f;
            for (int k = 0; k < 10; ++k) sum += prob[k];
            float sc = routed_scale / fmaxf(sum, 1.17549435e-38f);
            for (int k = 0; k < 10; ++k) weights[t * 10 + k] = prob[k] * sc;
        }
    }
}

extern "C" __global__ void combine_latent_rmsnorm_bf16(
    const B* __restrict__ products, const float* __restrict__ weights,
    const B* __restrict__ norm, B* __restrict__ y, int T, int top_k, int latent
) {
    int t = blockIdx.x, tid = threadIdx.x;
    if (t >= T) return;
    float sq = 0.0f;
    for (int i = tid; i < latent; i += 256) {
        float z = 0.0f;
        for (int k = 0; k < top_k; ++k) z += weights[t * top_k + k] * bf16_f(products[(size_t)(t * top_k + k) * latent + i]);
        sq += z * z;
    }
    float inv = rsqrtf(block_sum_256(sq) / (float)latent + 1e-5f);
    for (int i = tid; i < latent; i += 256) {
        float z = 0.0f;
        for (int k = 0; k < top_k; ++k) z += weights[t * top_k + k] * bf16_f(products[(size_t)(t * top_k + k) * latent + i]);
        y[(size_t)t * latent + i] = f_bf16(z * inv * bf16_f(norm[i]));
    }
}

// Fused single-token causal conv1d (k=4) + SiLU for Q(3072), K(9216), V(4608). Grid: (66,1,1), Block: (256,1,1).
extern "C" __global__ void causal_conv1d_qkv_silu_t1_bf16(
    B* __restrict__ q, const B* __restrict__ qw, B* __restrict__ qp,
    B* __restrict__ k, const B* __restrict__ kw, B* __restrict__ kp,
    B* __restrict__ v, const B* __restrict__ vw, B* __restrict__ vp
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    B* x; const B* w; B* p; int dim, c;
    if (idx < 3072) { x = q; w = qw; p = qp; dim = 3072; c = idx; }
    else if (idx < 12288) { x = k; w = kw; p = kp; dim = 9216; c = idx - 3072; }
    else if (idx < 16896) { x = v; w = vw; p = vp; dim = 4608; c = idx - 12288; }
    else return;
    float u = bf16_f(p[c]), vv = bf16_f(p[c + dim]), z0 = bf16_f(p[c + 2 * dim]), cur = bf16_f(x[c]);
    float s = bf16_f(w[4 * c]) * u + bf16_f(w[4 * c + 1]) * vv + bf16_f(w[4 * c + 2]) * z0 + bf16_f(w[4 * c + 3]) * cur;
    x[c] = f_bf16(s * sigm(s));
    p[c] = f_bf16(vv); p[c + dim] = f_bf16(z0); p[c + 2 * dim] = f_bf16(cur);
}

extern "C" __global__ void gdp_step_bf16(
    const B* __restrict__ q, const B* __restrict__ k, const B* __restrict__ v,
    const B* __restrict__ beta_raw, const B* __restrict__ decay_raw,
    const B* __restrict__ a_log, const B* __restrict__ dt_bias,
    float* __restrict__ state, B* __restrict__ out, int T, int H, int V
) {
    constexpr int K = 128, R = 3;
    int h = blockIdx.y, j = 8 * blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= V) return;
    float* sp = state + ((size_t)h * V + j) * K + lane;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = sp[i * 32];
    float neg_exp_a = -expf(bf16_f(a_log[h])), bias = bf16_f(dt_bias[h]);
    for (int t = 0; t < T; ++t) {
        int th = t * H + h;
        float decay = expf(neg_exp_a * softplus_exact(bf16_f(decay_raw[th]) + bias));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= decay;
        #pragma unroll
        for (int u = 0; u < R; ++u) {
            int sub = th * R + u;
            float kr[4], sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kr[i] = bf16_f(k[(size_t)sub * K + i * 32 + lane]);
                sq += kr[i] * kr[i]; dot += s[i] * kr[i];
            }
            float inv = rsqrtf(warp_sum(sq) + 1e-6f);
            float err = bf16_f(v[(size_t)sub * V + j]) - warp_sum(dot) * inv;
            float sc = sigm(bf16_f(beta_raw[sub])) * err * inv;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = fmaf(sc, kr[i], s[i]);
        }
        float q_sq = 0.0f, q_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qv = bf16_f(q[(size_t)th * K + i * 32 + lane]);
            q_sq += qv * qv; q_dot += qv * s[i];
        }
        float z = warp_sum(q_dot) * rsqrtf((float)K * (warp_sum(q_sq) + 1e-6f));
        if (lane == 0) out[(size_t)th * V + j] = f_bf16(z);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sp[i * 32] = s[i];
}

extern "C" __global__ void mamba2_gate_rmsnorm_bf16(
    B* __restrict__ out, const B* __restrict__ gate, const B* __restrict__ norm, int T, int H, int V
) {
    int th = blockIdx.x, i = threadIdx.x;
    if (th >= T * H) return;
    int h = th % H;
    size_t idx = (size_t)th * V + i;
    float g = bf16_f(gate[idx]), x = bf16_f(out[idx]) * (g * sigm(g));
    __shared__ float s[2];
    float sq = warp_sum(x * x);
    if ((i & 31) == 0) s[i >> 5] = sq;
    __syncthreads();
    out[idx] = f_bf16(x * rsqrtf((s[0] + s[1]) / (float)V + 1e-5f) * bf16_f(norm[h * V + i]));
}

extern "C" __global__ void dsa_store_kv_bf16(
    const B* __restrict__ k, const B* __restrict__ v, const B* __restrict__ idx_k,
    B* __restrict__ cache, const int* __restrict__ pos_buf, int offset, int max_seq, int cache_w
) {
    int t = blockIdx.x, i = threadIdx.x, pos = pos_buf[0] + t + offset;
    if (pos < 0 || pos >= max_seq) return;
    B* row = cache + (size_t)pos * cache_w;
    row[i] = k[(size_t)t * 256 + i];
    row[256 + i] = v[(size_t)t * 256 + i];
    if (idx_k && i < 128) row[512 + i] = idx_k[(size_t)t * 128 + i];
}

extern "C" __global__ void dsa_decode_full_bf16(
    const B* __restrict__ q, const B* __restrict__ cache,
    const int* __restrict__ pos_buf, B* __restrict__ out, int cache_w
) {
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int end = pos_buf[0] + 1;
    float qv[8];
    const B* qh = q + h * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = bf16_f(qh[i]);
    float m = -1e38f, l = 0.0f, acc[8] = {0,0,0,0,0,0,0,0};
    for (int p = warp; p < end; p += 4) {
        const B* kr = cache + (size_t)p * cache_w + lane * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += qv[i] * bf16_f(kr[i]);
        dot = warp_sum(dot) * 0.0625f;
        float nm = fmaxf(m, dot), alpha = expf(m - nm), w = expf(dot - nm);
        l = l * alpha + w;
        const B* vr = cache + (size_t)p * cache_w + 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + w * bf16_f(vr[i]);
        m = nm;
    }
    __shared__ float sm[4], sl[4], sacc[4][256];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float a0 = expf(sm[0] - gm), a1 = expf(sm[1] - gm), a2 = expf(sm[2] - gm), a3 = expf(sm[3] - gm);
    float inv_l = 1.0f / fmaxf(sl[0] * a0 + sl[1] * a1 + sl[2] * a2 + sl[3] * a3, 1e-38f);
    for (int d = tid; d < 256; d += 128) {
        out[h * 256 + d] = f_bf16((sacc[0][d] * a0 + sacc[1][d] * a1 + sacc[2][d] * a2 + sacc[3][d] * a3) * inv_l);
    }
}
"""

_KERNEL_NAMES = (
    "wide_init_bf16", "wide_write_read_bf16", "relu2_clamp_bf16",
    "expert_relu2_rht_bf16",
    "route_norm_sigmoid_top10", "combine_latent_rmsnorm_bf16",
    "causal_conv1d_qkv_silu_t1_bf16", "gdp_step_bf16",
    "mamba2_gate_rmsnorm_bf16", "dsa_store_kv_bf16", "dsa_decode_full_bf16",
)


def _find_cuda_include() -> list[str]:
    import sys
    out = []
    for sp in sys.path:
        if sp and os.path.isdir(sp):
            out.extend(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "include")), reverse=True))
    out.extend(("/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"))
    return [d for d in out if os.path.isdir(d)]


def get_kernels(device: Optional[torch.device] = None) -> Dict[str, object]:
    from cuda.bindings import driver, nvrtc

    dev = device or torch.device("cuda")
    maj, minr = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{minr}"
    key = hashlib.sha1(f"{arch}|{_CUDA_SRC}".encode("utf-8")).hexdigest()[:16]
    if key in _FN_CACHE:
        return _FN_CACHE[key]  # type: ignore[return-value]

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ptx_path = _CACHE_DIR / f"nemochonk_{arch}_{key}.ptx"
    if ptx_path.is_file():
        ptx_bytes = ptx_path.read_bytes()
    else:
        inc_opts = [f"-I{d}".encode("utf-8") for d in _find_cuda_include()]
        err, prog = nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode("utf-8"), b"nemochonk.cu", 0, [], [])
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
        opts = [f"--gpu-architecture={arch}".encode("utf-8")] + inc_opts
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(sz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile error in nemochonk.cu:\n{buf.decode('utf-8', 'replace')}")
        _, sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)
        ptx_bytes = bytes(ptx)
        try:
            ptx_path.write_bytes(ptx_bytes)
        except OSError:
            pass

    torch.empty(1, device=dev)
    err, mod = driver.cuModuleLoadData(ptx_bytes)
    assert err == driver.CUresult.CUDA_SUCCESS, f"cuModuleLoadData failed: {err}"
    _MOD_CACHE[key] = mod
    fns: Dict[str, object] = {}
    for name in _KERNEL_NAMES:
        err, fn = driver.cuModuleGetFunction(mod, name.encode("utf-8"))
        assert err == driver.CUresult.CUDA_SUCCESS, f"Missing kernel {name}: {err}"
        fns[name] = fn
    _FN_CACHE[key] = fns
    return fns


def launch(fn, grid: tuple, block: tuple, args: tuple, smem: int = 0, stream: int = 0) -> None:
    from cuda.bindings import driver

    c_args = []
    for a in args:
        if isinstance(a, ctypes._SimpleCData):
            c_args.append(a)
        elif isinstance(a, torch.Tensor):
            c_args.append(ctypes.c_uint64(a.data_ptr()))
        elif isinstance(a, float):
            c_args.append(ctypes.c_float(a))
        elif isinstance(a, int):
            c_args.append(ctypes.c_int32(a))
        elif a is None:
            c_args.append(ctypes.c_uint64(0))
        else:
            raise TypeError(f"Unsupported kernel arg type: {type(a)}")
    ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(x) for x in c_args])
    err = driver.cuLaunchKernel(
        fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
        smem, stream, ctypes.addressof(ptrs), 0,
    )
    if err[0] != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel failed: {err}")

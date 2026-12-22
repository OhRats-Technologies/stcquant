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
typedef unsigned int uint32_t;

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
static __device__ __forceinline__ float expert_relu2_fast(float x) {
    float xb = bf16_f(f_bf16(x));
    if (!(xb > 0.0f)) return 0.0f;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(xb * 0.0625f));
    float a = bf16_f(f_bf16(16.0f * t));
    return a * a;
}
static __device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1)
    );
}
static __device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
static __device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n"); }
static __device__ __forceinline__ void cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n"); }
static __device__ __forceinline__ uint32_t funnel_extract(uint32_t lo, uint32_t hi, int bo, uint32_t mask) {
    return __funnelshift_r(lo, hi, bo) & mask;
}
static __device__ __forceinline__ void fwht8_reg(float v[8]) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i+2]; v[i] = a0 + b0; v[i+2] = a0 - b0;
        float a1 = v[i+1], b1 = v[i+3]; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float a = v[j], b = v[j+4]; v[j] = a + b; v[j+4] = a - b; }
}
static __device__ __forceinline__ void fwht16_reg(float r[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = r[i], b = r[i+1]; r[i] = a + b; r[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = r[i], b0 = r[i+2]; r[i] = a0 + b0; r[i+2] = a0 - b0;
        float a1 = r[i+1], b1 = r[i+3]; r[i+1] = a1 + b1; r[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float a = r[i+j], b = r[i+j+4]; r[i+j] = a + b; r[i+j+4] = a - b; }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float a = r[j], b = r[j+8]; r[j] = a + b; r[j+8] = a - b; }
}
static __device__ __forceinline__ void fwht32_warp_16(float r[16], int lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = r[i];
        #pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, h);
            v = (lane & h) ? (o - v) : (v + o);
        }
        r[i] = v;
    }
}
static __device__ __forceinline__ void r15_tile_acc_smem(
    const uint32_t* __restrict__ s_cb,
    const uint32_t* __restrict__ xp,
    uint32_t mw_0, uint32_t mw_1, uint32_t mw_2,
    __half2 &h_r0, __half2 &h_r1
) {
    uint32_t prev = 0u;
    #define SUB_R15(CH_EXPR, S) { \
        uint32_t ch = (CH_EXPR); \
        uint32_t x0 = ch & 7u, x1 = (ch >> 3) & 7u, x2 = (ch >> 6) & 7u, x3 = (ch >> 9) & 7u; \
        uint32_t wa0 = s_cb[((prev & 7u) << 3) | x0]; \
        uint32_t wa1 = s_cb[(x0 << 3) | x1]; \
        uint32_t wa2 = s_cb[(x1 << 3) | x2]; \
        uint32_t wa3 = s_cb[(x2 << 3) | x3]; \
        prev = x3; \
        uint32_t xv0 = __ldg(xp + ((S) << 3)); \
        uint32_t xv1 = __ldg(xp + ((S) << 3) + 4); \
        h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa0), *reinterpret_cast<const __half2*>(&xv0), h_r0); \
        h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa2), *reinterpret_cast<const __half2*>(&xv1), h_r0); \
        h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa1), *reinterpret_cast<const __half2*>(&xv0), h_r1); \
        h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa3), *reinterpret_cast<const __half2*>(&xv1), h_r1); \
    }
    SUB_R15(mw_0 & 4095u, 0)
    SUB_R15(funnel_extract(mw_0, mw_1, 12, 4095u), 1)
    SUB_R15(funnel_extract(mw_0, mw_1, 24, 4095u), 2)
    SUB_R15(funnel_extract(mw_1, mw_2, 4, 4095u), 3)
    SUB_R15(funnel_extract(mw_1, mw_2, 16, 4095u), 4)
    SUB_R15(funnel_extract(mw_1, mw_2, 28, 4095u), 5)
    SUB_R15(funnel_extract(mw_2, 0u, 8, 4095u), 6)
    SUB_R15(funnel_extract(mw_2, 0u, 20, 4095u), 7)
    #undef SUB_R15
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
// Fast path for b_k == 4096, nt == 256: 8 warps x 32 lanes x 16 regs, bank-conflict-free
// transposed SMEM, 4 __syncthreads() total (vs 24 in naive fwht_smem), vectorized IO.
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
    if (b_k == 4096 && nt == 256) {
        int warp = tid >> 5;
        int lane = tid & 31;
        int local_base = (warp << 9) + (lane << 4);
        int wbase = warp << 9;
        const uint4* xr4 = reinterpret_cast<const uint4*>(x_in + (size_t)row * K + col_base + local_base);
        uint4 v0 = xr4[0], v1 = xr4[1];
        const B* b0 = reinterpret_cast<const B*>(&v0);
        const B* b1 = reinterpret_cast<const B*>(&v1);
        const float4* s1_4 = reinterpret_cast<const float4*>(s1 + local_base);
        float4 p0 = s1_4[0], p1 = s1_4[1], p2 = s1_4[2], p3 = s1_4[3];
        float r[16];
        r[0]  = expert_relu2_fast(bf16_f(b0[0])) * p0.x; r[1]  = expert_relu2_fast(bf16_f(b0[1])) * p0.y;
        r[2]  = expert_relu2_fast(bf16_f(b0[2])) * p0.z; r[3]  = expert_relu2_fast(bf16_f(b0[3])) * p0.w;
        r[4]  = expert_relu2_fast(bf16_f(b0[4])) * p1.x; r[5]  = expert_relu2_fast(bf16_f(b0[5])) * p1.y;
        r[6]  = expert_relu2_fast(bf16_f(b0[6])) * p1.z; r[7]  = expert_relu2_fast(bf16_f(b0[7])) * p1.w;
        r[8]  = expert_relu2_fast(bf16_f(b1[0])) * p2.x; r[9]  = expert_relu2_fast(bf16_f(b1[1])) * p2.y;
        r[10] = expert_relu2_fast(bf16_f(b1[2])) * p2.z; r[11] = expert_relu2_fast(bf16_f(b1[3])) * p2.w;
        r[12] = expert_relu2_fast(bf16_f(b1[4])) * p3.x; r[13] = expert_relu2_fast(bf16_f(b1[5])) * p3.y;
        r[14] = expert_relu2_fast(bf16_f(b1[6])) * p3.z; r[15] = expert_relu2_fast(bf16_f(b1[7])) * p3.w;

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        const float4* s2_4 = reinterpret_cast<const float4*>(s2 + local_base);
        float4 q0 = s2_4[0], q1 = s2_4[1], q2 = s2_4[2], q3 = s2_4[3];
        const float inv_s = 0.015625f;
        r[0]  = smem[wbase + (0  << 5) + lane] * (q0.x * inv_s);
        r[1]  = smem[wbase + (1  << 5) + lane] * (q0.y * inv_s);
        r[2]  = smem[wbase + (2  << 5) + lane] * (q0.z * inv_s);
        r[3]  = smem[wbase + (3  << 5) + lane] * (q0.w * inv_s);
        r[4]  = smem[wbase + (4  << 5) + lane] * (q1.x * inv_s);
        r[5]  = smem[wbase + (5  << 5) + lane] * (q1.y * inv_s);
        r[6]  = smem[wbase + (6  << 5) + lane] * (q1.z * inv_s);
        r[7]  = smem[wbase + (7  << 5) + lane] * (q1.w * inv_s);
        r[8]  = smem[wbase + (8  << 5) + lane] * (q2.x * inv_s);
        r[9]  = smem[wbase + (9  << 5) + lane] * (q2.y * inv_s);
        r[10] = smem[wbase + (10 << 5) + lane] * (q2.z * inv_s);
        r[11] = smem[wbase + (11 << 5) + lane] * (q2.w * inv_s);
        r[12] = smem[wbase + (12 << 5) + lane] * (q3.x * inv_s);
        r[13] = smem[wbase + (13 << 5) + lane] * (q3.y * inv_s);
        r[14] = smem[wbase + (14 << 5) + lane] * (q3.z * inv_s);
        r[15] = smem[wbase + (15 << 5) + lane] * (q3.w * inv_s);

        fwht16_reg(r);
        fwht32_warp_16(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) smem[wbase + (i << 5) + lane] = r[i];
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int col = tid + (pass << 8);
            float v[8];
            #pragma unroll
            for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
            fwht8_reg(v);
            #pragma unroll
            for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
        }
        __syncthreads();

        uint4 o0, o1;
        half2* h0 = reinterpret_cast<half2*>(&o0);
        half2* h1 = reinterpret_cast<half2*>(&o1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h0[i] = __floats2half2_rn(smem[wbase + ((2 * i) << 5) + lane] * inv_s,
                                      smem[wbase + ((2 * i + 1) << 5) + lane] * inv_s);
            h1[i] = __floats2half2_rn(smem[wbase + ((8 + 2 * i) << 5) + lane] * inv_s,
                                      smem[wbase + ((8 + 2 * i + 1) << 5) + lane] * inv_s);
        }
        uint4* out4 = reinterpret_cast<uint4*>(x_out + (size_t)row * K + col_base + local_base);
        out4[0] = o0;
        out4[1] = o1;
        return;
    }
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

// Wave-aware Split-K 1.5 bpw routed MoE w2 with kt+1 software prefetch, FP32 per-kt
// accumulation, and fused row_scale * expert_wts * atomicAdd into self-zeroed Z_f32[N].
extern "C" __global__ void water_moe_r15_splitk_f32(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ X_h2,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    float* __restrict__ Z_f32,
    int n_pairs, int N, int K, int k_splits
) {
    __shared__ uint32_t s_cb[64];
    int tid = threadIdx.x;
    if (tid < 64) s_cb[tid] = cb_u32[tid];
    __syncthreads();

    int n_m32 = (N + 31) >> 5;
    int n_m_blks = (n_m32 + 3) >> 2;
    int bid = blockIdx.x;
    int total_m_ks = n_m_blks * k_splits;
    int p = bid / total_m_ks;
    int rem = bid - p * total_m_ks;
    int m_blk = rem / k_splits;
    int ks = rem - m_blk * k_splits;
    if (p >= n_pairs) return;

    int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid_g = lane & 3;
    int m32 = (m_blk << 2) + wid;
    if (m32 >= n_m32) return;
    int m0 = m32 << 5;
    int e = expert_ids[p];
    int n_k128 = K >> 7;
    int K_h2 = K >> 1;
    int k0 = (ks * n_k128) / k_splits;
    int k1 = ((ks + 1) * n_k128) / k_splits;
    const uint32_t* x_row = X_h2 + (size_t)p * (size_t)K_h2;
    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * 192u;
    const uint32_t* w_base = W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * 192u + lane;

    float acc0_0 = 0.0f, acc1_0 = 0.0f, acc0_1 = 0.0f, acc1_1 = 0.0f;
    uint32_t m0w0 = 0u, m0w1 = 0u, m0w2 = 0u, m1w0 = 0u, m1w1 = 0u, m1w2 = 0u;
    if (k0 < k1) {
        const uint32_t* wp = w_base + (size_t)k0 * 192u;
        m0w0 = __ldg(wp + 0);  m0w1 = __ldg(wp + 32);  m0w2 = __ldg(wp + 64);
        m1w0 = __ldg(wp + 96); m1w1 = __ldg(wp + 128); m1w2 = __ldg(wp + 160);
    }
    for (int kt = k0; kt < k1; ++kt) {
        uint32_t n0w0 = 0u, n0w1 = 0u, n0w2 = 0u, n1w0 = 0u, n1w1 = 0u, n1w2 = 0u;
        if (kt + 1 < k1) {
            const uint32_t* wp_n = w_base + (size_t)(kt + 1) * 192u;
            n0w0 = __ldg(wp_n + 0);  n0w1 = __ldg(wp_n + 32);  n0w2 = __ldg(wp_n + 64);
            n1w0 = __ldg(wp_n + 96); n1w1 = __ldg(wp_n + 128); n1w2 = __ldg(wp_n + 160);
        }
        const uint32_t* xp = x_row + (kt << 6) + tid_g;
        __half2 h0_0 = __float2half2_rn(0.0f), h1_0 = __float2half2_rn(0.0f);
        __half2 h0_1 = __float2half2_rn(0.0f), h1_1 = __float2half2_rn(0.0f);
        r15_tile_acc_smem(s_cb, xp, m0w0, m0w1, m0w2, h0_0, h1_0);
        r15_tile_acc_smem(s_cb, xp, m1w0, m1w1, m1w2, h0_1, h1_1);
        float2 f0 = __half22float2(h0_0), f1 = __half22float2(h1_0);
        float2 g0 = __half22float2(h0_1), g1 = __half22float2(h1_1);
        acc0_0 += f0.x + f0.y; acc1_0 += f1.x + f1.y;
        acc0_1 += g0.x + g0.y; acc1_1 += g1.x + g1.y;
        m0w0 = n0w0; m0w1 = n0w1; m0w2 = n0w2;
        m1w0 = n1w0; m1w1 = n1w1; m1w2 = n1w2;
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0_0 += __shfl_xor_sync(0xffffffffu, acc0_0, off);
        acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, off);
        acc0_1 += __shfl_xor_sync(0xffffffffu, acc0_1, off);
        acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, off);
    }
    if (tid_g == 0) {
        const float* rs = row_scale + (size_t)e * N;
        float w = expert_wts[p];
        int r0 = m0 + gid, r1 = r0 + 8;
        int r2 = m0 + 16 + gid, r3 = r2 + 8;
        if (r0 < N) atomicAdd(Z_f32 + r0, acc0_0 * (rs[r0] * w));
        if (r1 < N) atomicAdd(Z_f32 + r1, acc1_0 * (rs[r1] * w));
        if (r2 < N) atomicAdd(Z_f32 + r2, acc0_1 * (rs[r2] * w));
        if (r3 < N) atomicAdd(Z_f32 + r3, acc1_1 * (rs[r3] * w));
    }
}

// Single-CTA RMSNorm over FP32 Split-K latent accumulator + in-place zeroing for CUDA Graph reuse.
extern "C" __global__ void combine_latent_rmsnorm_f32_bf16(
    float* __restrict__ z_f32, const B* __restrict__ norm, B* __restrict__ y, int latent
) {
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int i = tid; i < latent; i += 256) {
        float z = z_f32[i];
        sq += z * z;
    }
    float inv = rsqrtf(block_sum_256(sq) / (float)latent + 1e-5f);
    for (int i = tid; i < latent; i += 256) {
        float z = z_f32[i];
        z_f32[i] = 0.0f;
        y[i] = f_bf16(z * inv * bf16_f(norm[i]));
    }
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

// Fused multi-token causal conv1d (k=4) + SiLU for Q(3072), K(9216), V(4608). Grid: (66,1,1), Block: (256,1,1).
extern "C" __global__ void causal_conv1d_qkv_silu_prefill_bf16(
    B* __restrict__ q, const B* __restrict__ qw, B* __restrict__ qp,
    B* __restrict__ k, const B* __restrict__ kw, B* __restrict__ kp,
    B* __restrict__ v, const B* __restrict__ vw, B* __restrict__ vp,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    B* x; const B* w; B* p; int dim, c;
    if (idx < 3072) { x = q; w = qw; p = qp; dim = 3072; c = idx; }
    else if (idx < 12288) { x = k; w = kw; p = kp; dim = 9216; c = idx - 3072; }
    else if (idx < 16896) { x = v; w = vw; p = vp; dim = 4608; c = idx - 12288; }
    else return;
    float w0 = bf16_f(w[4 * c]), w1 = bf16_f(w[4 * c + 1]), w2 = bf16_f(w[4 * c + 2]), w3 = bf16_f(w[4 * c + 3]);
    float u = bf16_f(p[c]), vv = bf16_f(p[c + dim]), z0 = bf16_f(p[c + 2 * dim]);
    for (int t = 0; t < T; ++t) {
        size_t off = (size_t)t * dim + c;
        float cur = bf16_f(x[off]);
        float s = w0 * u + w1 * vv + w2 * z0 + w3 * cur;
        x[off] = f_bf16(s * sigm(s));
        u = vv; vv = z0; z0 = cur;
    }
    p[c] = f_bf16(u); p[c + dim] = f_bf16(vv); p[c + 2 * dim] = f_bf16(z0);
}

// Grouped 1.5 bpw Tensor Core (mma.sync.m16n8k16 f16->f16->f32) MoE GEMM for batched prefill.
// Grid: (n_m_blks, E, 1), Block: (128, 1, 1). Reads W_packed[e] once per 32-token tile.
extern "C" __global__ void water_moe_r15_grouped_tc_bf16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    const half* __restrict__ X_h,
    const int* __restrict__ sorted_tok_ids,
    const int* __restrict__ sorted_out_ids,
    const int* __restrict__ expert_offsets,
    B* __restrict__ Y_out,
    int N, int K, int E
) {
    int e = blockIdx.y;
    if (e >= E) return;
    int start = expert_offsets[e];
    int end = expert_offsets[e + 1];
    int count = end - start;
    if (count <= 0) return;

    __shared__ uint32_t s_cb[64];
    __shared__ half s_X[2][32][136];
    int tid = threadIdx.x;
    if (tid < 64) s_cb[tid] = cb_u32[tid];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_g = lane & 3;
    int n_m32 = (N + 31) >> 5;
    int m32 = (blockIdx.x << 2) + wid;
    bool valid_warp = (m32 < n_m32);
    int n_k128 = K >> 7;
    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * 192u;
    const uint32_t* w_base = valid_warp
        ? (W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * 192u + lane)
        : nullptr;
    const float* rs = row_scale + (size_t)e * N;
    int m0 = m32 << 5;
    int r0 = m0 + group_id, r1 = r0 + 8;
    int r2 = m0 + 16 + group_id, r3 = r2 + 8;
    float s0 = (valid_warp && r0 < N) ? rs[r0] : 0.0f;
    float s1 = (valid_warp && r1 < N) ? rs[r1] : 0.0f;
    float s2 = (valid_warp && r2 < N) ? rs[r2] : 0.0f;
    float s3 = (valid_warp && r3 < N) ? rs[r3] : 0.0f;

    for (int t_off = 0; t_off < count; t_off += 32) {
        int n_act = count - t_off;
        if (n_act > 32) n_act = 32;

        // Preload kt = 0 into s_X[0]
        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            int tok = idx >> 4;
            int vec = idx & 15;
            if (tok < n_act) {
                int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                cp_async_cg_16(&s_X[0][tok][vec << 3], X_h + (size_t)src * K + (vec << 3));
            } else {
                *reinterpret_cast<uint4*>(&s_X[0][tok][vec << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();

        float f0[4] = {0.f, 0.f, 0.f, 0.f}, f1[4] = {0.f, 0.f, 0.f, 0.f};
        float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
        float h0[4] = {0.f, 0.f, 0.f, 0.f}, h1[4] = {0.f, 0.f, 0.f, 0.f};
        float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};

        int buf = 0;
        for (int kt = 0; kt < n_k128; ++kt) {
            int next_buf = buf ^ 1;
            if (kt + 1 < n_k128) {
                int col_base = (kt + 1) << 7;
                #pragma unroll
                for (int idx = tid; idx < 512; idx += 128) {
                    int tok = idx >> 4;
                    int vec = idx & 15;
                    if (tok < n_act) {
                        int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                        cp_async_cg_16(&s_X[next_buf][tok][vec << 3], X_h + (size_t)src * K + col_base + (vec << 3));
                    } else {
                        *reinterpret_cast<uint4*>(&s_X[next_buf][tok][vec << 3]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();

            if (valid_warp) {
                const uint32_t* wp = w_base + (size_t)kt * 192u;
                uint32_t m0w0 = __ldg(wp + 0),  m0w1 = __ldg(wp + 32),  m0w2 = __ldg(wp + 64);
                uint32_t m1w0 = __ldg(wp + 96), m1w1 = __ldg(wp + 128), m1w2 = __ldg(wp + 160);
                uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
                uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
                uint32_t u0_0 = 0u, u0_1 = 0u, u1_0 = 0u, u1_1 = 0u;
                uint32_t v0_0 = 0u, v0_1 = 0u, v1_0 = 0u, v1_1 = 0u;
                uint32_t prev0 = 0u, prev1 = 0u;

                #define TC_SUB_R15(CH0, CH1, S) { \
                    int off = ((S) << 4) + (tid_g << 1); \
                    uint32_t ch0 = (CH0); \
                    uint32_t x0 = ch0 & 7u, x1 = (ch0 >> 3) & 7u, x2 = (ch0 >> 6) & 7u, x3 = (ch0 >> 9) & 7u; \
                    uint32_t a0 = s_cb[((prev0 & 7u) << 3) | x0]; \
                    uint32_t a1 = s_cb[(x0 << 3) | x1]; \
                    uint32_t a2 = s_cb[(x1 << 3) | x2]; \
                    uint32_t a3 = s_cb[(x2 << 3) | x3]; \
                    prev0 = x3; \
                    uint32_t ch1 = (CH1); \
                    uint32_t y0 = ch1 & 7u, y1 = (ch1 >> 3) & 7u, y2 = (ch1 >> 6) & 7u, y3 = (ch1 >> 9) & 7u; \
                    uint32_t e0 = s_cb[((prev1 & 7u) << 3) | y0]; \
                    uint32_t e1 = s_cb[(y0 << 3) | y1]; \
                    uint32_t e2 = s_cb[(y1 << 3) | y2]; \
                    uint32_t e3 = s_cb[(y2 << 3) | y3]; \
                    prev1 = y3; \
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]); \
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]); \
                    mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1); \
                    mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1); \
                    if (n_act > 8) { \
                        uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]); \
                        uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]); \
                        mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1); \
                        mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1); \
                    } \
                    if (n_act > 16) { \
                        uint32_t b4 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 16][off]); \
                        uint32_t b5 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 16][off + 8]); \
                        mma_m16n8k16_f16_f16(u0_0, u0_1, a0, a1, a2, a3, b4, b5, u0_0, u0_1); \
                        mma_m16n8k16_f16_f16(u1_0, u1_1, e0, e1, e2, e3, b4, b5, u1_0, u1_1); \
                    } \
                    if (n_act > 24) { \
                        uint32_t b6 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 24][off]); \
                        uint32_t b7 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 24][off + 8]); \
                        mma_m16n8k16_f16_f16(v0_0, v0_1, a0, a1, a2, a3, b6, b7, v0_0, v0_1); \
                        mma_m16n8k16_f16_f16(v1_0, v1_1, e0, e1, e2, e3, b6, b7, v1_0, v1_1); \
                    } \
                }
                TC_SUB_R15(m0w0 & 4095u, m1w0 & 4095u, 0)
                TC_SUB_R15(funnel_extract(m0w0, m0w1, 12, 4095u), funnel_extract(m1w0, m1w1, 12, 4095u), 1)
                TC_SUB_R15(funnel_extract(m0w0, m0w1, 24, 4095u), funnel_extract(m1w0, m1w1, 24, 4095u), 2)
                TC_SUB_R15(funnel_extract(m0w1, m0w2, 4, 4095u),  funnel_extract(m1w1, m1w2, 4, 4095u),  3)
                TC_SUB_R15(funnel_extract(m0w1, m0w2, 16, 4095u), funnel_extract(m1w1, m1w2, 16, 4095u), 4)
                TC_SUB_R15(funnel_extract(m0w1, m0w2, 28, 4095u), funnel_extract(m1w1, m1w2, 28, 4095u), 5)
                TC_SUB_R15(funnel_extract(m0w2, 0u, 8, 4095u),    funnel_extract(m1w2, 0u, 8, 4095u),    6)
                TC_SUB_R15(funnel_extract(m0w2, 0u, 20, 4095u),   funnel_extract(m1w2, 0u, 20, 4095u),   7)
                #undef TC_SUB_R15

                #define FLUSH_H2(C0, C1, D0, D1, A0, A1) { \
                    float2 _a = __half22float2(*reinterpret_cast<const __half2*>(&(C0))); \
                    float2 _b = __half22float2(*reinterpret_cast<const __half2*>(&(C1))); \
                    float2 _c = __half22float2(*reinterpret_cast<const __half2*>(&(D0))); \
                    float2 _d = __half22float2(*reinterpret_cast<const __half2*>(&(D1))); \
                    (A0)[0] += _a.x; (A0)[1] += _a.y; (A0)[2] += _b.x; (A0)[3] += _b.y; \
                    (A1)[0] += _c.x; (A1)[1] += _c.y; (A1)[2] += _d.x; (A1)[3] += _d.y; \
                }
                FLUSH_H2(c0_0, c0_1, c1_0, c1_1, f0, f1);
                if (n_act > 8)  FLUSH_H2(d0_0, d0_1, d1_0, d1_1, g0, g1);
                if (n_act > 16) FLUSH_H2(u0_0, u0_1, u1_0, u1_1, h0, h1);
                if (n_act > 24) FLUSH_H2(v0_0, v0_1, v1_0, v1_1, p0, p1);
                #undef FLUSH_H2
            }
            __syncthreads();
            buf = next_buf;
        }

        if (valid_warp) {
            int t0 = tid_g << 1;
            #define STORE_PAIR(TB, A0, A1) { \
                if ((TB) < n_act) { \
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB)] : (start + t_off + (TB)); \
                    size_t base = (size_t)out_r * N; \
                    if (r0 < N) Y_out[base + r0] = f_bf16((A0)[0] * s0); \
                    if (r1 < N) Y_out[base + r1] = f_bf16((A0)[2] * s1); \
                    if (r2 < N) Y_out[base + r2] = f_bf16((A1)[0] * s2); \
                    if (r3 < N) Y_out[base + r3] = f_bf16((A1)[2] * s3); \
                } \
                if ((TB) + 1 < n_act) { \
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB) + 1] : (start + t_off + (TB) + 1); \
                    size_t base = (size_t)out_r * N; \
                    if (r0 < N) Y_out[base + r0] = f_bf16((A0)[1] * s0); \
                    if (r1 < N) Y_out[base + r1] = f_bf16((A0)[3] * s1); \
                    if (r2 < N) Y_out[base + r2] = f_bf16((A1)[1] * s2); \
                    if (r3 < N) Y_out[base + r3] = f_bf16((A1)[3] * s3); \
                } \
            }
            STORE_PAIR(t0,      f0, f1);
            STORE_PAIR(t0 + 8,  g0, g1);
            STORE_PAIR(t0 + 16, h0, h1);
            STORE_PAIR(t0 + 24, p0, p1);
            #undef STORE_PAIR
        }
        __syncthreads();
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
    "water_moe_r15_splitk_f32",
    "combine_latent_rmsnorm_f32_bf16",
    "route_norm_sigmoid_top10", "combine_latent_rmsnorm_bf16",
    "causal_conv1d_qkv_silu_prefill_bf16", "water_moe_r15_grouped_tc_bf16",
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

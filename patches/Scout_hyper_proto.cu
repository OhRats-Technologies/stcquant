#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Scout prototype: hyper-connection decode fusion for Qwen4 (R=256, G=4, Hd=2048, H=8192).
// Two launches replace three:
//   Scout_hc_prep: computes group norms once per block into shared HN, dot rows from shared HN,
//     writes M, INJ and (from block 0) HN.
//   Scout_hc_up_mixed: one warp per output index i; four 8-lane subwarps compute the G up rows
//     o = g*Hd + i, then lane 0 forms mixed[i] from the G in-register IW values and HN.
// Reduction order and every bf16 rounding point match patches/qwen_hyper.cu.

__device__ __forceinline__ float Scout_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float Scout_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float Scout_dot16_q8(uint4 wq, uint4 x0, uint4 x1, float acc) {
    const int8_t* wb = (const int8_t*)&wq;
    const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
    const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    return acc;
}

__device__ __forceinline__ float Scout_load_w(const void* w, int i, int w_f32) {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __nv_bfloat16*)w)[i]);
}

// Exact 256-thread group norm scale, bit-identical to qwen_rmsnorm_kernel at 256 threads.
// Only warps 0..7 participate in the reduction; other warps wait at the barrier.
__device__ void Scout_group_rs(const __nv_bfloat16* __restrict__ X, float* s_rs, int Hd, int G,
                               float eps) {
    __shared__ float red[8][8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    if (tid < 256) {
        float ss[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) ss[g] = 0.0f;
        for (int i = tid; i < Hd; i += 256) {
            #pragma unroll
            for (int g = 0; g < 8; ++g)
                if (g < G) { float v = __bfloat162float(X[(size_t)g * Hd + i]); ss[g] += v * v; }
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < G) {
                float v = Scout_warp_sum(ss[g]);
                if (lane == 0) red[g][wid] = v;
            }
        }
    }
    __syncthreads();
    if (wid < G && tid < 256) {
        float v = (lane < 8) ? red[wid][lane] : 0.0f;
        v = Scout_warp_sum(v);
        if (lane == 0) s_rs[wid] = rsqrtf(v / (float)Hd + eps);
    }
    __syncthreads();
}

// Vectorized HF compute: one 16-element chunk per thread; HN stored padded at 48 B/chunk.
__device__ __forceinline__ void Scout_fill_hn(const __nv_bfloat16* __restrict__ X,
                                              const void* __restrict__ NW, int w_f32,
                                              const float* s_rs, int K, int Hd,
                                              __nv_bfloat16* HN, __nv_bfloat16* HN_OUT,
                                              bool write_out) {
    const int chunks = K >> 4;
    if (w_f32 == 0) {
        const __nv_bfloat16* NB = (const __nv_bfloat16*)NW;
        for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
            const uint4 xa = __ldg((const uint4*)X + 2 * c);
            const uint4 xb = __ldg((const uint4*)X + 2 * c + 1);
            const uint4 wa = __ldg((const uint4*)NB + 2 * c);
            const uint4 wb = __ldg((const uint4*)NB + 2 * c + 1);
            const __nv_bfloat16* xab = (const __nv_bfloat16*)&xa;
            const __nv_bfloat16* xbb = (const __nv_bfloat16*)&xb;
            const __nv_bfloat16* wab = (const __nv_bfloat16*)&wa;
            const __nv_bfloat16* wbb = (const __nv_bfloat16*)&wb;
            const float rs = s_rs[(16 * c) / Hd];
            __nv_bfloat16* dst = HN + 24 * c;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xv = __bfloat162float(xab[j]);
                const float wv = __bfloat162float(wab[j]);
                const __nv_bfloat16 hv = __float2bfloat16((xv * rs) * (1.0f + wv));
                dst[j] = hv;
                if (write_out) HN_OUT[16 * c + j] = hv;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xv = __bfloat162float(xbb[j]);
                const float wv = __bfloat162float(wbb[j]);
                const __nv_bfloat16 hv = __float2bfloat16((xv * rs) * (1.0f + wv));
                dst[8 + j] = hv;
                if (write_out) HN_OUT[16 * c + 8 + j] = hv;
            }
        }
    } else {
        const float* NF = (const float*)NW;
        for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
            const uint4 xa = __ldg((const uint4*)X + 2 * c);
            const uint4 xb = __ldg((const uint4*)X + 2 * c + 1);
            const __nv_bfloat16* xab = (const __nv_bfloat16*)&xa;
            const __nv_bfloat16* xbb = (const __nv_bfloat16*)&xb;
            const float rs = s_rs[(16 * c) / Hd];
            __nv_bfloat16* dst = HN + 24 * c;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __nv_bfloat16 hv = __float2bfloat16(
                    (__bfloat162float(xab[j]) * rs) * (1.0f + NF[16 * c + j]));
                dst[j] = hv;
                if (write_out) HN_OUT[16 * c + j] = hv;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __nv_bfloat16 hv = __float2bfloat16(
                    (__bfloat162float(xbb[j]) * rs) * (1.0f + NF[16 * c + 8 + j]));
                dst[8 + j] = hv;
                if (write_out) HN_OUT[16 * c + 8 + j] = hv;
            }
        }
    }
}

template <int RPB>
__global__ void Scout_hc_prep_kernel(const __nv_bfloat16* __restrict__ X,
                                     const void* __restrict__ NW, int w_f32, float eps,
                                     const int8_t* __restrict__ WD, const float* __restrict__ SD,
                                     const int8_t* __restrict__ WI, const float* __restrict__ SI,
                                     __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
                                     __nv_bfloat16* __restrict__ HN_OUT, float* __restrict__ RS_OUT,
                                     int K, int R, int G, float inv_G) {
    __shared__ float s_rs[8];
    __shared__ float part[4 * RPB];
    // 16 bf16 (32 B) per chunk padded to 48 B (24 bf16): start bank 12*c mod 32
    // visits all eight 4-bank groups, so 16-byte lane loads have four-way spread
    // (the minimum for 32 lanes) instead of eight-way conflict on 32 B stride.
    __shared__ __align__(16) __nv_bfloat16 HN[512 * 24];
    const int Hd = K / G;
    Scout_group_rs(X, s_rs, Hd, G, eps);
    if (blockIdx.x == 0 && threadIdx.x < G) RS_OUT[threadIdx.x] = s_rs[threadIdx.x];
    Scout_fill_hn(X, NW, w_f32, s_rs, K, Hd, HN, HN_OUT, blockIdx.x == 0);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int rloc = wid / 4, slice = wid % 4;
    const int r = blockIdx.x * RPB + rloc;
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / 4;
    const uint4* row = (const uint4*)W;
    float acc = 0.0f;
    if (valid) {
        const int iters = per >> 5;
        if (iters == 4) {
            uint4 w0 = __ldg(&row[slice * 128 + lane]);
            uint4 w1 = __ldg(&row[slice * 128 + lane + 32]);
            uint4 w2 = __ldg(&row[slice * 128 + lane + 64]);
            uint4 w3 = __ldg(&row[slice * 128 + lane + 96]);
            const int i0 = slice * 128 + lane;
            acc = Scout_dot16_q8(w0, *(const uint4*)(HN + 24 * i0),
                                 *(const uint4*)(HN + 24 * i0 + 8), acc);
            acc = Scout_dot16_q8(w1, *(const uint4*)(HN + 24 * (i0 + 32)),
                                 *(const uint4*)(HN + 24 * (i0 + 32) + 8), acc);
            acc = Scout_dot16_q8(w2, *(const uint4*)(HN + 24 * (i0 + 64)),
                                 *(const uint4*)(HN + 24 * (i0 + 64) + 8), acc);
            acc = Scout_dot16_q8(w3, *(const uint4*)(HN + 24 * (i0 + 96)),
                                 *(const uint4*)(HN + 24 * (i0 + 96) + 8), acc);
        } else {
            for (int i = slice * per + lane; i < (slice + 1) * per; i += 32)
                acc = Scout_dot16_q8(__ldg(&row[i]),
                                     *(const uint4*)(HN + 24 * i),
                                     *(const uint4*)(HN + 24 * i + 8), acc);
        }
    }
    acc = Scout_warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) s += part[rloc * 4 + t];
        if (r < R) {
            const float q = Scout_bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = Scout_bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

__global__ void Scout_hc_up_mixed_kernel(const __nv_bfloat16* __restrict__ Mv,
                                         const int8_t* __restrict__ WU, const float* __restrict__ SU,
                                         const __nv_bfloat16* __restrict__ HN,
                                         __nv_bfloat16* __restrict__ OUT,
                                         int K, int Hd, int G, float inv_G) {
    const int lane = threadIdx.x & 31;
    const int warpid = threadIdx.x >> 5;
    const int i = blockIdx.x * (blockDim.x >> 5) + warpid;
    if (i >= Hd) return;
    const int sub = lane & 7;
    const int g = lane >> 3;                    // 0..3 for G = 4
    const int o = g * Hd + i;
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(WU + (size_t)o * K);
    const uint4* mv = (const uint4*)Mv;
    float acc = 0.0f;
    if (kv == 16) {
        const uint4 w0 = __ldg(&row[sub]);
        const uint4 w1 = __ldg(&row[sub + 8]);
        acc = Scout_dot16_q8(w0, __ldg(&mv[2 * sub]), __ldg(&mv[2 * sub + 1]), acc);
        acc = Scout_dot16_q8(w1, __ldg(&mv[2 * (sub + 8)]), __ldg(&mv[2 * (sub + 8) + 1]), acc);
    } else {
        for (int idx = sub; idx < kv; idx += 8)
            acc = Scout_dot16_q8(__ldg(&row[idx]), __ldg(&mv[2 * idx]), __ldg(&mv[2 * idx + 1]), acc);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 8);
    acc = __shfl_sync(0xffffffffu, acc, 0, 8);   // broadcast subwarp result
    const float q = Scout_bf16_round(acc * SU[o]);
    const float iw = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-q))));
    float s = 0.0f;
    #pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const float val = __shfl_sync(0xffffffffu, iw, 8 * g2);
        if (g2 < G && lane == 0) {
            const float hn = __bfloat162float(HN[g2 * Hd + i]);
            s += Scout_bf16_round(val * hn);
        }
    }
    if (lane == 0) OUT[i] = __float2bfloat16(s * inv_G);
}

// Fixed 82-block grid (one block per SM on RTX 3090), 512 threads = 4 rows per block,
// rows strided by 82 so all SMs are active for 260 rows (3 or 4 rows per block).
__global__ void Scout_hc_prep82_kernel(const __nv_bfloat16* __restrict__ X,
                                       const void* __restrict__ NW, int w_f32, float eps,
                                       const int8_t* __restrict__ WD, const float* __restrict__ SD,
                                       const int8_t* __restrict__ WI, const float* __restrict__ SI,
                                       __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
                                       __nv_bfloat16* __restrict__ HN_OUT, float* __restrict__ RS_OUT,
                                       int K, int R, int G, float inv_G) {
    __shared__ float s_rs[8];
    __shared__ float part[16];
    __shared__ __align__(16) __nv_bfloat16 HN[512 * 24];
    const int Hd = K / G;
    Scout_group_rs(X, s_rs, Hd, G, eps);
    if (blockIdx.x == 0 && threadIdx.x < G) RS_OUT[threadIdx.x] = s_rs[threadIdx.x];
    Scout_fill_hn(X, NW, w_f32, s_rs, K, Hd, HN, HN_OUT, blockIdx.x == 0);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int rloc = wid / 4, slice = wid % 4;
    const int r = blockIdx.x + rloc * 82;
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / 4;
    const uint4* row = (const uint4*)W;
    float acc = 0.0f;
    if (valid)
        for (int i = slice * per + lane; i < (slice + 1) * per; i += 32)
            acc = Scout_dot16_q8(__ldg(&row[i]),
                                 *(const uint4*)(HN + 24 * i),
                                 *(const uint4*)(HN + 24 * i + 8), acc);
    acc = Scout_warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) s += part[rloc * 4 + t];
        if (r < R) {
            const float q = Scout_bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = Scout_bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

extern "C" void launch_Scout_hc_prep82(const void* X, const void* NW, int w_f32, float eps,
                                       const void* WD, const void* SD, const void* WI,
                                       const void* SI, void* M, void* INJ, void* HN, void* RS,
                                       int K, int R, int G, float inv_G, cudaStream_t stream) {
    Scout_hc_prep82_kernel<<<82, 512, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        (__nv_bfloat16*)HN, (float*)RS, K, R, G, inv_G);
}

// Separate per-group norm kernel (G blocks of 256 threads, same reduction as qwen_rmsnorm).
__global__ void Scout_hc_norm_kernel(const __nv_bfloat16* __restrict__ X,
                                     const void* __restrict__ NW, int w_f32, float eps,
                                     __nv_bfloat16* __restrict__ HN, float* __restrict__ RS,
                                     int Hd, int G) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const __nv_bfloat16* xr = X + (size_t)g * Hd;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < Hd; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    ss = Scout_warp_sum(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        v = Scout_warp_sum(v);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)Hd + eps);
    if (tid == 0) RS[g] = rs;
    __nv_bfloat16* hr = HN + (size_t)g * Hd;
    for (int i = tid; i < Hd; i += blockDim.x) {
        const float xv = __bfloat162float(xr[i]);
        const float wv = Scout_load_w(NW, g * Hd + i, w_f32);
        hr[i] = __float2bfloat16((xv * rs) * (1.0f + wv));
    }
}

__global__ void Scout_hc_prep_rows_kernel(const __nv_bfloat16* __restrict__ HN,
                                          const int8_t* __restrict__ WD, const float* __restrict__ SD,
                                          const int8_t* __restrict__ WI, const float* __restrict__ SI,
                                          __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
                                          int K, int R, int G, float inv_G) {
    __shared__ float part[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int rloc = wid / 4, slice = wid % 4;
    const int r = blockIdx.x * 2 + rloc;
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / 4;
    const uint4* row = (const uint4*)W;
    const uint4* hn = (const uint4*)HN;
    float acc = 0.0f;
    if (valid) {
        const int i0 = slice * 128 + lane;
        if (per == 128) {
            const uint4 w0 = __ldg(&row[i0]);
            const uint4 w1 = __ldg(&row[i0 + 32]);
            const uint4 w2 = __ldg(&row[i0 + 64]);
            const uint4 w3 = __ldg(&row[i0 + 96]);
            acc = Scout_dot16_q8(w0, __ldg(&hn[2 * i0]), __ldg(&hn[2 * i0 + 1]), acc);
            acc = Scout_dot16_q8(w1, __ldg(&hn[2 * (i0 + 32)]), __ldg(&hn[2 * (i0 + 32) + 1]), acc);
            acc = Scout_dot16_q8(w2, __ldg(&hn[2 * (i0 + 64)]), __ldg(&hn[2 * (i0 + 64) + 1]), acc);
            acc = Scout_dot16_q8(w3, __ldg(&hn[2 * (i0 + 96)]), __ldg(&hn[2 * (i0 + 96) + 1]), acc);
        } else {
            for (int i = slice * per + lane; i < (slice + 1) * per; i += 32)
                acc = Scout_dot16_q8(__ldg(&row[i]), __ldg(&hn[2 * i]), __ldg(&hn[2 * i + 1]), acc);
        }
    }
    acc = Scout_warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < 4; ++t) s += part[rloc * 4 + t];
        if (r < R) {
            const float q = Scout_bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = Scout_bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

extern "C" void launch_Scout_hc_norm(const void* X, const void* NW, int w_f32, float eps,
                                     void* HN, void* RS, int Hd, int G, cudaStream_t stream) {
    Scout_hc_norm_kernel<<<G, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (__nv_bfloat16*)HN, (float*)RS, Hd, G);
}

extern "C" void launch_Scout_hc_prep_rows(const void* HN, const void* WD, const void* SD,
                                          const void* WI, const void* SI, void* M, void* INJ,
                                          int K, int R, int G, float inv_G, cudaStream_t stream) {
    Scout_hc_prep_rows_kernel<<<(R + G + 1) / 2, 256, 0, stream>>>(
        (const __nv_bfloat16*)HN, (const int8_t*)WD, (const float*)SD, (const int8_t*)WI,
        (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ, K, R, G, inv_G);
}

extern "C" void launch_Scout_hc_prep2(const void* X, const void* NW, int w_f32, float eps,
                                      const void* WD, const void* SD, const void* WI,
                                      const void* SI, void* M, void* INJ, void* HN, void* RS,
                                      int K, int R, int G, float inv_G, cudaStream_t stream) {
    const int rpb = 2;
    const int blocks = (R + G + rpb - 1) / rpb;
    Scout_hc_prep_kernel<2><<<blocks, rpb * 4 * 32, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        (__nv_bfloat16*)HN, (float*)RS, K, R, G, inv_G);
}

extern "C" void launch_Scout_hc_prep4(const void* X, const void* NW, int w_f32, float eps,
                                      const void* WD, const void* SD, const void* WI,
                                      const void* SI, void* M, void* INJ, void* HN, void* RS,
                                      int K, int R, int G, float inv_G, cudaStream_t stream) {
    const int rpb = 4;
    const int blocks = (R + G + rpb - 1) / rpb;
    Scout_hc_prep_kernel<4><<<blocks, rpb * 4 * 32, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        (__nv_bfloat16*)HN, (float*)RS, K, R, G, inv_G);
}

extern "C" void launch_Scout_hc_prep8(const void* X, const void* NW, int w_f32, float eps,
                                      const void* WD, const void* SD, const void* WI,
                                      const void* SI, void* M, void* INJ, void* HN, void* RS,
                                      int K, int R, int G, float inv_G, cudaStream_t stream) {
    const int rpb = 8;
    const int blocks = (R + G + rpb - 1) / rpb;
    Scout_hc_prep_kernel<8><<<blocks, rpb * 4 * 32, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        (__nv_bfloat16*)HN, (float*)RS, K, R, G, inv_G);
}

extern "C" void launch_Scout_hc_up_mixed(const void* M, const void* WU, const void* SU,
                                         const void* HN, void* OUT, int K, int Hd, int G,
                                         float inv_G, cudaStream_t stream) {
    const int warps = 8;
    Scout_hc_up_mixed_kernel<<<(Hd + warps - 1) / warps, warps * 32, 0, stream>>>(
        (const __nv_bfloat16*)M, (const int8_t*)WU, (const float*)SU, (const __nv_bfloat16*)HN,
        (__nv_bfloat16*)OUT, K, Hd, G, inv_G);
}

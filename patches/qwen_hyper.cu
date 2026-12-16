#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused hyper-connection for single-token decode.
//
// Reference chain per gated residual (hn = hc_norm(x), G = hc_count, R = hc_lowrank):
//   m   = silu(bf16(down(hn)) / G)
//   iw  = sigmoid(bf16(up(m)))
//   mix = mean_g(bf16(iw_g * hn_g))
//   inj = 2 * sigmoid(bf16(inject(hn)) / G)
//
// Every stage rounds to bf16 exactly where the reference does, so the fused path
// reproduces the reference numerics up to fp32 accumulation order inside the GEMVs.
// Three launches replace the reference's ten:
//   hc_prep  : down + silu/G  and  inject + 2*sigmoid/G
//   hc_up    : up + sigmoid
//   hc_mixed : grouped product mean over the four streams
// and hc_apply folds the residual injection into one pass.

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// One warp per output row: 32 lanes cover the row with uint4 loads.
__global__ void hc_prep_kernel(const __nv_bfloat16* __restrict__ HN,
                               const __nv_bfloat16* __restrict__ WD,
                               const __nv_bfloat16* __restrict__ WI,
                               __nv_bfloat16* __restrict__ M,
                               __nv_bfloat16* __restrict__ INJ,
                               int K, int R, int G, float inv_G) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int kv = K >> 3;
    const uint4* hn = (const uint4*)HN;
    const int r = blockIdx.x * (blockDim.x >> 5) + wid;

    if (blockIdx.x * (blockDim.x >> 5) + (blockDim.x >> 5) <= R) {
        const uint4* row = (const uint4*)(WD + (size_t)r * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            uint4 wv = __ldg(&row[i]);
            uint4 hv = __ldg(&hn[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float q = bf16_round(acc) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        }
    } else if (wid < G) {
        const uint4* row = (const uint4*)(WI + (size_t)wid * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            uint4 wv = __ldg(&row[i]);
            uint4 hv = __ldg(&hn[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float q = bf16_round(acc) * inv_G;
            INJ[wid] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

// Eight threads per output row of the 256 -> 8192 expansion.
__global__ void hc_up_kernel(const __nv_bfloat16* __restrict__ M,
                             const __nv_bfloat16* __restrict__ WU,
                             __nv_bfloat16* __restrict__ IW,
                             int K, int N) {
    const int sub = threadIdx.x & 7;
    const int o = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    if (o >= N) return;
    const int kv = K >> 3;
    const uint4* row = (const uint4*)(WU + (size_t)o * K);
    const uint4* mv = (const uint4*)M;
    float acc = 0.0f;
    for (int i = sub; i < kv; i += 8) {
        uint4 wv = __ldg(&row[i]);
        uint4 hv = __ldg(&mv[i]);
        const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
        const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 8);
    if (sub == 0) {
        float q = bf16_round(acc);
        IW[o] = __float2bfloat16(1.0f / (1.0f + expf(-q)));
    }
}

// mix[i] = mean_g(bf16(iw[g, i] * hn[g, i]))
__global__ void hc_mixed_kernel(const __nv_bfloat16* __restrict__ IW,
                                const __nv_bfloat16* __restrict__ HN,
                                __nv_bfloat16* __restrict__ OUT,
                                int H, int G, float inv_G) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float s = 0.0f;
    for (int g = 0; g < G; ++g) {
        float p = __bfloat162float(IW[(size_t)g * H + i]) * __bfloat162float(HN[(size_t)g * H + i]);
        s += bf16_round(p);
    }
    OUT[i] = __float2bfloat16(s * inv_G);
}

// out[g, i] = x[g, i] + bf16(hs[i] * iw[g, i])
__global__ void hc_apply_kernel(const __nv_bfloat16* __restrict__ X,
                                const __nv_bfloat16* __restrict__ HS,
                                const __nv_bfloat16* __restrict__ IW,
                                __nv_bfloat16* __restrict__ OUT,
                                int H, int G) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * G) return;
    const int g = idx / H;
    const int i = idx - g * H;
    float p = bf16_round(__bfloat162float(HS[i]) * __bfloat162float(IW[idx]));
    OUT[idx] = __float2bfloat16(__bfloat162float(X[idx]) + p);
}

// Residual injection, broadcast form: out[g, i] = x[g, i] + bf16(hs[i] * w[g]).
// Matches the reference `x + (hs.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)`:
// one bf16 rounding for the product, one for the sum. Replaces two torch launches.
__global__ void hc_inject_kernel(const __nv_bfloat16* __restrict__ X,
                                 const __nv_bfloat16* __restrict__ HS,
                                 const __nv_bfloat16* __restrict__ W,
                                 __nv_bfloat16* __restrict__ OUT,
                                 int H, int G) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * G) return;
    const int g = idx / H;
    const int i = idx - g * H;
    float p = bf16_round(__bfloat162float(HS[i]) * __bfloat162float(W[g]));
    OUT[idx] = __float2bfloat16(__bfloat162float(X[idx]) + p);
}

extern "C" void launch_hc_inject(const void* X, const void* HS, const void* W, void* OUT,
                                 int H, int G, cudaStream_t stream) {
    const int total = H * G;
    hc_inject_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)HS, (const __nv_bfloat16*)W,
        (__nv_bfloat16*)OUT, H, G);
}

extern "C" void launch_hc_prep(const void* HN, const void* WD, const void* WI, void* M, void* INJ,
                               int K, int R, int G, float inv_G, cudaStream_t stream) {
    const int per_block = 8;
    hc_prep_kernel<<<R / per_block + 1, 256, 0, stream>>>(
        (const __nv_bfloat16*)HN, (const __nv_bfloat16*)WD, (const __nv_bfloat16*)WI,
        (__nv_bfloat16*)M, (__nv_bfloat16*)INJ, K, R, G, inv_G);
}

extern "C" void launch_hc_up(const void* M, const void* WU, void* IW, int K, int N,
                             cudaStream_t stream) {
    const int per_block = 32;
    hc_up_kernel<<<(N + per_block - 1) / per_block, 256, 0, stream>>>(
        (const __nv_bfloat16*)M, (const __nv_bfloat16*)WU, (__nv_bfloat16*)IW, K, N);
}

extern "C" void launch_hc_mixed(const void* IW, const void* HN, void* OUT, int H, int G,
                                float inv_G, cudaStream_t stream) {
    hc_mixed_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
        (const __nv_bfloat16*)IW, (const __nv_bfloat16*)HN, (__nv_bfloat16*)OUT, H, G, inv_G);
}

extern "C" void launch_hc_apply(const void* X, const void* HS, const void* IW, void* OUT,
                                int H, int G, cudaStream_t stream) {
    const int total = H * G;
    hc_apply_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)HS, (const __nv_bfloat16*)IW,
        (__nv_bfloat16*)OUT, H, G);
}

// Per-row int8 weights (q, fp32 scale s = absmax / 127) for decode; same stage rounding as
// the bf16 kernels above, with the GEMV value s * sum(q * x) accumulated in fp32.
// Down / inject GEMV: four warps per row, a fixed-order block reduction, two rows per block.
constexpr int HC_WPR = 4;

__device__ __forceinline__ float dot16_q8(uint4 wq, uint4 x0, uint4 x1, float acc) {
    const int8_t* wb = (const int8_t*)&wq;
    const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
    const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    return acc;
}

__global__ void hc_prep_q8_kernel(const __nv_bfloat16* __restrict__ HN,
                                  const int8_t* __restrict__ WD, const float* __restrict__ SD,
                                  const int8_t* __restrict__ WI, const float* __restrict__ SI,
                                  __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
                                  int K, int R, int G, float inv_G) {
    __shared__ float part[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int rloc = wid / HC_WPR, slice = wid % HC_WPR;
    const int r = blockIdx.x * (8 / HC_WPR) + rloc;          // rows [0, R) then inject rows
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / HC_WPR;
    const uint4* row = (const uint4*)W;
    const uint4* hn = (const uint4*)HN;
    float acc = 0.0f;
    if (valid)
        for (int i = slice * per + lane; i < (slice + 1) * per; i += 32)
            acc = dot16_q8(__ldg(&row[i]), __ldg(&hn[2 * i]), __ldg(&hn[2 * i + 1]), acc);
    acc = warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < HC_WPR; ++t) s += part[rloc * HC_WPR + t];
        if (r < R) {
            const float q = bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

// Up GEMV 256 -> 8192: eight threads per output row, uint4 = 16 int8 weights per load.
__global__ void hc_up_q8_kernel(const __nv_bfloat16* __restrict__ Mv,
                                const int8_t* __restrict__ WU, const float* __restrict__ SU,
                                __nv_bfloat16* __restrict__ IW, int K, int N) {
    const int sub = threadIdx.x & 7;
    const int o = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    if (o >= N) return;
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(WU + (size_t)o * K);
    const uint4* mv = (const uint4*)Mv;
    float acc = 0.0f;
    for (int i = sub; i < kv; i += 8) acc = dot16_q8(__ldg(&row[i]), __ldg(&mv[2 * i]), __ldg(&mv[2 * i + 1]), acc);
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off, 8);
    if (sub == 0) {
        const float q = bf16_round(acc * SU[o]);
        IW[o] = __float2bfloat16(1.0f / (1.0f + expf(-q)));
    }
}

extern "C" void launch_hc_prep_q8(const void* HN, const void* WD, const void* SD, const void* WI,
                                  const void* SI, void* M, void* INJ, int K, int R, int G,
                                  float inv_G, cudaStream_t stream) {
    const int rows_per_block = 8 / HC_WPR;
    hc_prep_q8_kernel<<<(R + G + rows_per_block - 1) / rows_per_block, 256, 0, stream>>>(
        (const __nv_bfloat16*)HN, (const int8_t*)WD, (const float*)SD, (const int8_t*)WI,
        (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ, K, R, G, inv_G);
}

extern "C" void launch_hc_up_q8(const void* M, const void* WU, const void* SU, void* IW, int K,
                                int N, cudaStream_t stream) {
    hc_up_q8_kernel<<<(N + 31) / 32, 256, 0, stream>>>(
        (const __nv_bfloat16*)M, (const int8_t*)WU, (const float*)SU, (__nv_bfloat16*)IW, K, N);
}

// hc_norm folded into the int8 prep and mix kernels. Each block recomputes the G group
// scales rs[g] = rsqrt(mean(x_g^2) + eps) with the reduction order of
// qwen_rmsnorm_kernel at 256 threads (strided partial sums, shfl_down tree, warp 0
// combining eight partials), and forms hn = bf16((x * rs) * (1 + w)) where it is consumed,
// so results are bit-identical to running the norm kernel first. Removes one launch per
// gated residual.
__device__ __forceinline__ float hc_load_w(const void* w, int i, int w_f32) {
    return w_f32 ? ((const float*)w)[i] : __bfloat162float(((const __nv_bfloat16*)w)[i]);
}

// All G groups in one pass: thread t holds the same strided partial sum per group as the
// norm kernel, then G shfl_down trees run in parallel and warp 0 combines the 8 warps.
__device__ void hc_group_rs(const __nv_bfloat16* __restrict__ X, float* s_rs, int Hd, int G,
                            float eps) {
    __shared__ float red[8][8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float ss[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) ss[g] = 0.0f;
    for (int i = threadIdx.x; i < Hd; i += 256) {
        #pragma unroll
        for (int g = 0; g < 8; ++g)
            if (g < G) { float v = __bfloat162float(X[(size_t)g * Hd + i]); ss[g] += v * v; }
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        if (g < G) {
            float v = warp_sum(ss[g]);
            if (lane == 0) red[g][wid] = v;
        }
    }
    __syncthreads();
    if (wid < G) {
        float v = (lane < 8) ? red[wid][lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_rs[wid] = rsqrtf(v / (float)Hd + eps);
    }
    __syncthreads();
}

__global__ void hc_prep_q8n_kernel(const __nv_bfloat16* __restrict__ X, const void* __restrict__ NW,
                                   int w_f32, float eps, float* __restrict__ RS,
                                   const int8_t* __restrict__ WD, const float* __restrict__ SD,
                                   const int8_t* __restrict__ WI, const float* __restrict__ SI,
                                   __nv_bfloat16* __restrict__ M, __nv_bfloat16* __restrict__ INJ,
                                   int K, int R, int G, float inv_G) {
    __shared__ float part[8];
    __shared__ float s_rs[8];
    const int Hd = K / G;
    hc_group_rs(X, s_rs, Hd, G, eps);
    if (blockIdx.x == 0 && threadIdx.x < G) RS[threadIdx.x] = s_rs[threadIdx.x];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int rloc = wid / HC_WPR, slice = wid % HC_WPR;
    const int r = blockIdx.x * (8 / HC_WPR) + rloc;
    const bool valid = r < R + G;
    const int8_t* W = r < R ? WD + (size_t)r * K : WI + (size_t)(r - R) * K;
    const int kv = K >> 4, per = kv / HC_WPR;
    const uint4* row = (const uint4*)W;
    float acc = 0.0f;
    if (valid)
        for (int i = slice * per + lane; i < (slice + 1) * per; i += 32) {
            const uint4 wq = __ldg(&row[i]);
            const int8_t* wb = (const int8_t*)&wq;
            const uint4 x0 = __ldg((const uint4*)X + 2 * i), x1 = __ldg((const uint4*)X + 2 * i + 1);
            const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
            const float rs = s_rs[(16 * i) / Hd];
            float wv[16];
            if (w_f32) {
                const float4* w4 = (const float4*)NW + 4 * i;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 t = __ldg(w4 + q);
                    wv[4 * q] = t.x; wv[4 * q + 1] = t.y; wv[4 * q + 2] = t.z; wv[4 * q + 3] = t.w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) wv[j] = __bfloat162float(((const __nv_bfloat16*)NW)[16 * i + j]);
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float xv = __bfloat162float(j < 8 ? xa[j] : xb[j - 8]);
                acc = fmaf((float)wb[j], bf16_round((xv * rs) * (1.0f + wv[j])), acc);
            }
        }
    acc = warp_sum(acc);
    if (lane == 0) part[wid] = acc;
    __syncthreads();
    if (slice == 0 && lane == 0 && valid) {
        float s = 0.0f;
        #pragma unroll
        for (int t = 0; t < HC_WPR; ++t) s += part[rloc * HC_WPR + t];
        if (r < R) {
            const float q = bf16_round(s * SD[r]) * inv_G;
            M[r] = __float2bfloat16(q / (1.0f + expf(-q)));
        } else {
            const float q = bf16_round(s * SI[r - R]) * inv_G;
            INJ[r - R] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
        }
    }
}

// mix[i] = mean_g(bf16(iw[g, i] * hn[g, i])) with hn recomputed from x and rs.
__global__ void hc_mixed_n_kernel(const __nv_bfloat16* __restrict__ IW,
                                  const __nv_bfloat16* __restrict__ X, const void* __restrict__ NW,
                                  int w_f32, const float* __restrict__ RS,
                                  __nv_bfloat16* __restrict__ OUT, int H, int G, float inv_G) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float rs[8];
    for (int g = 0; g < G; ++g) rs[g] = RS[g];
    float s = 0.0f;
    for (int g = 0; g < G; ++g) {
        const int j = g * H + i;
        const float hn = bf16_round((__bfloat162float(X[j]) * rs[g]) * (1.0f + hc_load_w(NW, j, w_f32)));
        s += bf16_round(__bfloat162float(IW[j]) * hn);
    }
    OUT[i] = __float2bfloat16(s * inv_G);
}

extern "C" void launch_hc_prep_q8n(const void* X, const void* NW, int w_f32, float eps, void* RS,
                                   const void* WD, const void* SD, const void* WI, const void* SI,
                                   void* M, void* INJ, int K, int R, int G, float inv_G,
                                   cudaStream_t stream) {
    const int rows_per_block = 8 / HC_WPR;
    hc_prep_q8n_kernel<<<(R + G + rows_per_block - 1) / rows_per_block, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (float*)RS, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ, K, R, G, inv_G);
}

extern "C" void launch_hc_mixed_n(const void* IW, const void* X, const void* NW, int w_f32,
                                  const void* RS, void* OUT, int H, int G, float inv_G,
                                  cudaStream_t stream) {
    hc_mixed_n_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
        (const __nv_bfloat16*)IW, (const __nv_bfloat16*)X, NW, w_f32, (const float*)RS,
        (__nv_bfloat16*)OUT, H, G, inv_G);
}

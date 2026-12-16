#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Flat-cost multi-token (T = 1..8) hyper-connection kernels using exact BF16 tensor cores
// (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32; exact int8 -> bf16 in registers,
// STCQuant.TensorVerify.sym_int8_exact_bf16).
//
// 1. hyper_tc_prep_splitk: computes M[t, 0..R-1] = silu(bf16(WD @ HN[t]) / G) and
//    INJ[t, 0..G-1] = 2 * sigmoid(bf16(WI @ HN[t]) / G) for T = 1..8 tokens in ONE launch.
//    Grid = (ceil((R+G)/16), SK) where SK=4..5 gives 68..85 CTAs on RTX 3090 (full SM wave!),
//    avoiding the 17-CTA under-occupancy of non-split-K on (N=260, K=8192).
//    Each CTA writes its fp32 partial to scratch[sk, row, t]; the last CTA per row-block
//    (atomicAdd on a self-resetting per-rowblock counter, graph-safe) sums the SK partials
//    in fixed order sk = 0..SK-1 and emits M and INJ.
//
// 2. hyper_tc_up_mixed: computes OUT[t, i] = (1/G) * sum_g bf16(sigmoid(bf16(WU[g, i] @ M[t])) * HN[t, g, i])
//    for T = 1..8 tokens in ONE launch with ZERO IW global materialization.
//    Each warp processes 16 output indices i = i0..i0+15 across all G=4 streams (4 x m16n8k16
//    per 16-index tile), keeping all 4 streams' sigmoid weights in registers before mixing
//    with HN[t, g, i].

__device__ __forceinline__ uint32_t htc_i8x2_to_bf16x2(int8_t a, int8_t b) {
    uint32_t out;
    float fa = (float)a;
    float fb = (float)b;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ float htc_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ void htc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. Multi-token hc_norm (T*G blocks x 256 threads): exact 256-thread order
// ============================================================================
__global__ void hyper_tc_norm_multi_kernel(
    const __nv_bfloat16* __restrict__ X,   // (T, G, Hd)
    const void* __restrict__ NW, int w_f32, float eps,
    __nv_bfloat16* __restrict__ HN,        // (T, G, Hd)
    int Hd, int G)
{
    const int tg = blockIdx.x;
    const int t = tg / G;
    const int g = tg - t * G;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const __nv_bfloat16* xr = X + ((size_t)t * G + g) * Hd;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < Hd; i += 256) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? red[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) red[0] = v;
    }
    __syncthreads();
    const float rs = rsqrtf(red[0] / (float)Hd + eps);
    __nv_bfloat16* hr = HN + ((size_t)t * G + g) * Hd;
    for (int i = tid; i < Hd; i += 256) {
        const float xv = __bfloat162float(xr[i]);
        const float wv = w_f32 ? ((const float*)NW)[g * Hd + i]
                               : __bfloat162float(((const __nv_bfloat16*)NW)[g * Hd + i]);
        hr[i] = __float2bfloat16((xv * rs) * (1.0f + wv));
    }
}

// ============================================================================
// 2. Grid-Split-K BF16 Tensor-Core hc_prep (WD + WI stacked, T = 1..8)
//    Grid = (ceil((R+G)/16), SK), 128 threads (4 warps split this CTA's K-slice).
//    scratch shape: (SK, n_rb * 16, 8) float32; counter shape: (n_rb,) uint32 (zeroed).
// ============================================================================
__global__ void hyper_tc_prep_splitk_kernel(
    const __nv_bfloat16* __restrict__ HN,  // (T, K)
    const int8_t* __restrict__ WD, const float* __restrict__ SD,
    const int8_t* __restrict__ WI, const float* __restrict__ SI,
    __nv_bfloat16* __restrict__ M,         // (T, R)
    __nv_bfloat16* __restrict__ INJ,       // (T, G)
    float* __restrict__ scratch,           // (SK, N_pad, 8)
    unsigned int* __restrict__ counters,   // (n_rb,)
    int K, int R, int G, int T, float inv_G)
{
    const int rb = blockIdx.x;
    const int sk = blockIdx.y;
    const int SK = gridDim.y;
    const int N = R + G;
    const int r0 = rb * 16;
    if (r0 >= N) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // 0..3 intra-CTA split-K
    const int g = lane >> 2;           // 0..7
    const int lt = lane & 3;           // 0..3

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const int8_t* wptr0 = v0 ? (row0 < R ? WD + (size_t)row0 * K : WI + (size_t)(row0 - R) * K) : WD;
    const int8_t* wptr1 = v1 ? (row1 < R ? WD + (size_t)row1 * K : WI + (size_t)(row1 - R) * K) : WD;
    const uint4* wrow0 = (const uint4*)wptr0;
    const uint4* wrow1 = (const uint4*)wptr1;

    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(HN + (size_t)(vt ? g : 0) * K);

    const int kv64 = K >> 6;  // 128 chunks of 64 for K=8192
    const int total_slices = SK * 4;
    const int my_slice = sk * 4 + wid;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int c = my_slice; c < kv64; c += total_slices) {
        const int idx = c * 4 + lt;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;
        htc_mma_m16n8k16(d0, d1, d2, d3,
            htc_i8x2_to_bf16x2(p0[0], p0[1]), htc_i8x2_to_bf16x2(p1[0], p1[1]),
            htc_i8x2_to_bf16x2(p0[2], p0[3]), htc_i8x2_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        htc_mma_m16n8k16(d0, d1, d2, d3,
            htc_i8x2_to_bf16x2(p0[4], p0[5]), htc_i8x2_to_bf16x2(p1[4], p1[5]),
            htc_i8x2_to_bf16x2(p0[6], p0[7]), htc_i8x2_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        htc_mma_m16n8k16(d0, d1, d2, d3,
            htc_i8x2_to_bf16x2(p0[8], p0[9]), htc_i8x2_to_bf16x2(p1[8], p1[9]),
            htc_i8x2_to_bf16x2(p0[10], p0[11]), htc_i8x2_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        htc_mma_m16n8k16(d0, d1, d2, d3,
            htc_i8x2_to_bf16x2(p0[12], p0[13]), htc_i8x2_to_bf16x2(p1[12], p1[13]),
            htc_i8x2_to_bf16x2(p0[14], p0[15]), htc_i8x2_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    __shared__ float smem[4][16][8];
    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();

    const int n_pad = gridDim.x * 16;
    const size_t sk_stride = (size_t)n_pad * 8;

    if (SK == 1) {
        if (wid == 0) {
            auto emit = [&](int r, int col, float s) {
                if (r >= N || col >= T) return;
                if (r < R) {
                    const float q = htc_bf16_round(s * SD[r]) * inv_G;
                    M[(size_t)col * R + r] = __float2bfloat16(q / (1.0f + expf(-q)));
                } else {
                    const float q = htc_bf16_round(s * SI[r - R]) * inv_G;
                    INJ[(size_t)col * G + (r - R)] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
                }
            };
            emit(row0, col0, smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0]);
            emit(row0, col1, smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1]);
            emit(row1, col0, smem[0][g + 8][col0] + smem[1][g + 8][col0] + smem[2][g + 8][col0] + smem[3][g + 8][col0]);
            emit(row1, col1, smem[0][g + 8][col1] + smem[1][g + 8][col1] + smem[2][g + 8][col1] + smem[3][g + 8][col1]);
        }
        return;
    }

    // Write this CTA's summed 16x8 tile to global scratch
    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;  // 0..15
        const int col = threadIdx.x & 7;    // 0..7
        if (col < T && r0 + rloc < N) {
            float sum = smem[0][rloc][col] + smem[1][rloc][col] + smem[2][rloc][col] + smem[3][rloc][col];
            scratch[(size_t)sk * sk_stride + (size_t)(r0 + rloc) * 8 + col] = sum;
        }
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_last = (atomicAdd(&counters[rb], 1u) == (unsigned int)(SK - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < 128) {
        const int rloc = threadIdx.x >> 3;
        const int col = threadIdx.x & 7;
        const int r = r0 + rloc;
        if (col < T && r < N) {
            float s = 0.0f;
            for (int k = 0; k < SK; ++k) {
                s += __ldcg(&scratch[(size_t)k * sk_stride + (size_t)r * 8 + col]);
            }
            if (r < R) {
                const float q = htc_bf16_round(s * SD[r]) * inv_G;
                M[(size_t)col * R + r] = __float2bfloat16(q / (1.0f + expf(-q)));
            } else {
                const float q = htc_bf16_round(s * SI[r - R]) * inv_G;
                INJ[(size_t)col * G + (r - R)] = __float2bfloat16(2.0f / (1.0f + expf(-q)));
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) counters[rb] = 0u;
}

// ============================================================================
// 3. Fused Multi-Token BF16 Tensor-Core hc_up_mixed (T = 1..8, G = 4)
//    4 warps per block, 16 output indices i per warp (64 indices per block -> 32 blocks for Hd=2048;
//    with split-K=2 or 1 warp per 16 indices -> 128 blocks for Hd=2048, saturating 82 SMs!).
//    Here: 4 warps per block, each warp handles 1 stream g = wid for the same 16 indices i0..i0+15!
//    Block count = Hd / 16 = 128 blocks (1.56 waves on 82 SMs), zero IW global memory traffic!
//    Each warp streams M[0..T-1, 0..R-1] (only 4 KB for T=8, R=256 — 100% L1/shared resident!)
//    and computes WU[g, i0..i0+15] @ M^T via m16n8k16, applies sigmoid, multiplies by HN[t, g, i],
//    and reduces across the 4 warps in shared memory!
// ============================================================================
__global__ void hyper_tc_up_mixed_multi_kernel(
    const __nv_bfloat16* __restrict__ Mv,   // (T, R)
    const int8_t* __restrict__ WU,          // (G * Hd, R)
    const float* __restrict__ SU,           // (G * Hd)
    const __nv_bfloat16* __restrict__ HN,   // (T, G * Hd)
    __nv_bfloat16* __restrict__ OUT,        // (T, Hd)
    int R, int Hd, int G, int T, float inv_G)
{
    const int i0 = blockIdx.x * 16;
    if (i0 >= Hd) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // stream g = 0..3
    const int row_l = lane >> 2;       // 0..7
    const int lt = lane & 3;           // 0..3

    // Load M[0..T-1, 0..R-1] into shared memory once per block (max 8 * 256 * 2B = 4 KB)
    __shared__ __align__(16) __nv_bfloat16 s_M[8][256];
    const int total_m_u4 = (T * R) >> 3;
    const uint4* mg = (const uint4*)Mv;
    uint4* ms = (uint4*)&s_M[0][0];
    for (int idx = threadIdx.x; idx < total_m_u4; idx += blockDim.x) {
        ms[idx] = __ldg(&mg[idx]);
    }
    __syncthreads();

    __shared__ float s_prod[4][16][8];
    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;

    if (wid < G) {
        const int o0 = wid * Hd + i0 + row_l;
        const int o1 = wid * Hd + i0 + row_l + 8;
        const bool v0 = (i0 + row_l) < Hd;
        const bool v1 = (i0 + row_l + 8) < Hd;

        const uint4* wrow0 = (const uint4*)(WU + (size_t)(v0 ? o0 : 0) * R);
        const uint4* wrow1 = (const uint4*)(WU + (size_t)(v1 ? o1 : 0) * R);
        const bool vt = row_l < T;
        const uint4* xrow = (const uint4*)(&s_M[vt ? row_l : 0][0]);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int kv64 = R >> 6;  // 4 chunks for R=256
        #pragma unroll
        for (int c = 0; c < kv64; ++c) {
            const int idx = c * 4 + lt;
            const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
            const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
            const uint4 x0 = vt ? xrow[2 * idx] : make_uint4(0, 0, 0, 0);
            const uint4 x1 = vt ? xrow[2 * idx + 1] : make_uint4(0, 0, 0, 0);
            const int8_t* p0 = (const int8_t*)&wq0;
            const int8_t* p1 = (const int8_t*)&wq1;
            htc_mma_m16n8k16(d0, d1, d2, d3,
                htc_i8x2_to_bf16x2(p0[0], p0[1]), htc_i8x2_to_bf16x2(p1[0], p1[1]),
                htc_i8x2_to_bf16x2(p0[2], p0[3]), htc_i8x2_to_bf16x2(p1[2], p1[3]),
                x0.x, x0.y);
            htc_mma_m16n8k16(d0, d1, d2, d3,
                htc_i8x2_to_bf16x2(p0[4], p0[5]), htc_i8x2_to_bf16x2(p1[4], p1[5]),
                htc_i8x2_to_bf16x2(p0[6], p0[7]), htc_i8x2_to_bf16x2(p1[6], p1[7]),
                x0.z, x0.w);
            htc_mma_m16n8k16(d0, d1, d2, d3,
                htc_i8x2_to_bf16x2(p0[8], p0[9]), htc_i8x2_to_bf16x2(p1[8], p1[9]),
                htc_i8x2_to_bf16x2(p0[10], p0[11]), htc_i8x2_to_bf16x2(p1[10], p1[11]),
                x1.x, x1.y);
            htc_mma_m16n8k16(d0, d1, d2, d3,
                htc_i8x2_to_bf16x2(p0[12], p0[13]), htc_i8x2_to_bf16x2(p1[12], p1[13]),
                htc_i8x2_to_bf16x2(p0[14], p0[15]), htc_i8x2_to_bf16x2(p1[14], p1[15]),
                x1.z, x1.w);
        }

        const float su0 = v0 ? __ldg(&SU[o0]) : 0.0f;
        const float su1 = v1 ? __ldg(&SU[o1]) : 0.0f;

        auto store_prod = [&](int iloc, int o, int col, float d, float su, bool valid) {
            if (!valid || col >= T) {
                s_prod[wid][iloc][col] = 0.0f;
                return;
            }
            const float q = htc_bf16_round(d * su);
            const float iw = htc_bf16_round(1.0f / (1.0f + expf(-q)));
            const float hn = __bfloat162float(HN[(size_t)col * (G * Hd) + o]);
            s_prod[wid][iloc][col] = htc_bf16_round(iw * hn);
        };
        store_prod(row_l,     o0, col0, d0, su0, v0);
        store_prod(row_l,     o0, col1, d1, su0, v0);
        store_prod(row_l + 8, o1, col0, d2, su1, v1);
        store_prod(row_l + 8, o1, col1, d3, su1, v1);
    }
    __syncthreads();

    if (threadIdx.x < 128) {
        const int iloc = threadIdx.x >> 3;  // 0..15
        const int col = threadIdx.x & 7;    // 0..7
        const int i = i0 + iloc;
        if (i < Hd && col < T) {
            float s = 0.0f;
            #pragma unroll
            for (int g2 = 0; g2 < 4; ++g2) {
                if (g2 < G) s += s_prod[g2][iloc][col];
            }
            OUT[(size_t)col * Hd + i] = __float2bfloat16(s * inv_G);
        }
    }
}

extern "C" void launch_hyper_tc_norm_multi(
    const void* X, const void* NW, int w_f32, float eps, void* HN,
    int Hd, int G, int T, cudaStream_t stream)
{
    hyper_tc_norm_multi_kernel<<<T * G, 256, 0, stream>>>(
        (const __nv_bfloat16*)X, NW, w_f32, eps, (__nv_bfloat16*)HN, Hd, G);
}

extern "C" void launch_hyper_tc_prep_splitk(
    const void* HN, const void* WD, const void* SD, const void* WI, const void* SI,
    void* M, void* INJ, void* scratch, void* counters,
    int K, int R, int G, int T, int SK, float inv_G, cudaStream_t stream)
{
    const int n_rb = (R + G + 15) / 16;
    hyper_tc_prep_splitk_kernel<<<dim3(n_rb, SK), 128, 0, stream>>>(
        (const __nv_bfloat16*)HN, (const int8_t*)WD, (const float*)SD,
        (const int8_t*)WI, (const float*)SI, (__nv_bfloat16*)M, (__nv_bfloat16*)INJ,
        (float*)scratch, (unsigned int*)counters, K, R, G, T, inv_G);
}

extern "C" void launch_hyper_tc_up_mixed_multi(
    const void* M, const void* WU, const void* SU, const void* HN, void* OUT,
    int R, int Hd, int G, int T, float inv_G, cudaStream_t stream)
{
    hyper_tc_up_mixed_multi_kernel<<<(Hd + 15) / 16, 128, 0, stream>>>(
        (const __nv_bfloat16*)M, (const int8_t*)WU, (const float*)SU,
        (const __nv_bfloat16*)HN, (__nv_bfloat16*)OUT, R, Hd, G, T, inv_G);
}

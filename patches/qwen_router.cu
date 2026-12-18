#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Fused top-8 router, decode path.
//
// The reference chain is: bf16 GEMM (2048 -> 256), fp32 softmax, top-8 by value,
// optional renormalization over the top-8, then a bf16 cast of the scores.
//
// Prefill uses two kernels (A and B below); single-token decode uses one fused launch.
// Two kernels replace the four reference launches:
//   A. gemv: one CTA per 32 experts, eight threads per expert row, fp32 accumulate,
//      bf16-rounded logits (the GEMM output dtype).
//   B. top8: one CTA performs softmax in fp32, selects eight maxima by order
//      statistic instead of sorting, renormalizes in fp32 and casts once.
//
// Selection order among exactly equal probabilities is unspecified, as it is for
// torch.topk; the selected set and multiset of scores match.

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__global__ void qwen_router_gemv_kernel(const __nv_bfloat16* __restrict__ H,
                                        const __nv_bfloat16* __restrict__ W,
                                        __nv_bfloat16* __restrict__ LOGITS,
                                        int K, int E) {
    const int tid = threadIdx.x;
    const int e = blockIdx.x * 32 + (tid >> 3);
    const int sub = tid & 7;
    if (e >= E) return;
    const int kv = K / 8;
    const uint4* xv = (const uint4*)(H + (size_t)(blockIdx.y) * K);
    const uint4* row = (const uint4*)(W + (size_t)e * K);
    float acc = 0.0f;
    for (int i = sub; i < kv; i += 8) {
        uint4 wv = __ldg(&row[i]);
        uint4 hv = __ldg(&xv[i]);
        const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
        const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
    }
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o, 8);
    if (sub == 0)
        LOGITS[(size_t)blockIdx.y * E + e] = __float2bfloat16(acc);
}

// Softmax, top-8 and renormalization of token t; one block of 256 threads. Logits are
// read through L2 (__ldcg) so the fused kernel below can consume logits written by
// other blocks of the same launch.
__device__ __forceinline__ void top8_body(const __nv_bfloat16* LOGITS, __nv_bfloat16* SCORES,
                                          int64_t* IDX, int E, int norm, int t) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ float s_logit[256];
    __shared__ float s_red[8];
    __shared__ float s_topv[8];
    __shared__ int s_topi[8];

    float v = (tid < E) ? __bfloat162float(__ldcg(LOGITS + (size_t)t * E + tid)) : -INFINITY;
    s_logit[tid] = v;

    // softmax (max subtract, exp, sum) in fp32
    float m = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
    if (lane == 0) s_red[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) w = fmaxf(w, __shfl_down_sync(0xffffffffu, w, o));
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    m = s_red[0];
    float e = (tid < E) ? expf(v - m) : 0.0f;
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) s_red[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float w = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) w += __shfl_down_sync(0xffffffffu, w, o);
        if (lane == 0) s_red[0] = w;
    }
    __syncthreads();
    float inv = 1.0f / s_red[0];
    if (tid < E) s_logit[tid] = e * inv;
    __syncthreads();

    // eight order-statistic rounds over 256 probabilities; keep each lane's
    // eight values in registers so the rounds avoid shared-memory bank conflicts.
    if (wid == 0) {
        float lp[8];
        int li[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = lane * 8 + j;
            lp[j] = s_logit[idx];
            li[j] = idx;
        }
        unsigned used = 0u;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float best = -INFINITY;
            int bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((used & (1u << j)) == 0u) {
                    const float p = lp[j];
                    if (p > best || (p == best && li[j] < bi)) { best = p; bi = li[j]; }
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float op = __shfl_down_sync(0xffffffffu, best, o);
                const int oi = __shfl_down_sync(0xffffffffu, bi, o);
                if (op > best || (op == best && oi < bi)) { best = op; bi = oi; }
            }
            best = __shfl_sync(0xffffffffu, best, 0);
            bi = __shfl_sync(0xffffffffu, bi, 0);
            if (lane == 0) {
                s_topv[r] = best;
                s_topi[r] = bi;
            }
            if (lane == (bi >> 3)) used |= (1u << (bi & 7));
        }
    }
    __syncthreads();

    if (tid < 8) {
        float p = s_topv[tid];
        if (norm) {
            float s8 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s8 += s_topv[r];
            p = p / s8;
        }
        SCORES[(size_t)t * 8 + tid] = __float2bfloat16(p);
        IDX[(size_t)t * 8 + tid] = (int64_t)s_topi[tid];
    }
}

__global__ void qwen_router_top8_kernel(const __nv_bfloat16* __restrict__ LOGITS,
                                        __nv_bfloat16* __restrict__ SCORES,
                                        int64_t* __restrict__ IDX,
                                        int E, int norm) {
    top8_body(LOGITS, SCORES, IDX, E, norm, blockIdx.x);
}

// Single-token decode in one launch: one block per expert row, all eight warps
// split the K reduction, then the last block to finish runs top8_body.  One block
// per row fills all SMs instead of the old 32-block grid; the arrival counter
// returns to zero, so the launch can be replayed in a CUDA graph.
__global__ void qwen_router_fused_kernel(const __nv_bfloat16* __restrict__ H,
                                         const __nv_bfloat16* __restrict__ W,
                                         __nv_bfloat16* __restrict__ LOGITS,
                                         __nv_bfloat16* __restrict__ SCORES,
                                         int64_t* __restrict__ IDX,
                                         unsigned* __restrict__ counter,
                                         int K, int E, int norm) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int e = blockIdx.x;
    __shared__ float s_part[8];
    if (e < E) {
        const int kv = K / 8;
        const uint4* xv = (const uint4*)H;
        const uint4* row = (const uint4*)(W + (size_t)e * K);
        float acc = 0.0f;
        for (int i = tid; i < kv; i += blockDim.x) {
            uint4 wv = __ldg(&row[i]);
            uint4 hv = __ldg(&xv[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) s_part[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_part[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) LOGITS[e] = __float2bfloat16(v);
        }
    } else {
        __syncthreads();
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    top8_body(LOGITS, SCORES, IDX, E, norm, 0);
    if (threadIdx.x == 0) *counter = 0u;
}

extern "C" void launch_qwen_router_fused(const void* H, const void* W, void* LOGITS, void* SCORES,
                                         void* IDX, void* counter, int K, int E, int norm,
                                         cudaStream_t stream) {
    qwen_router_fused_kernel<<<E, 256, 0, stream>>>(
        (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS,
        (__nv_bfloat16*)SCORES, (int64_t*)IDX, (unsigned*)counter, K, E, norm);
}

__device__ float g_router_scratch[4 * 256 * 8];
__device__ unsigned g_router_rb_cnt[16];

__device__ __forceinline__ void rout_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 64-CTA (16 row-blocks x 4 split-K) BF16-MMA router GEMM for T=1..8, E=256.
// Reads W (256 x K) from HBM ONCE across all T tokens with 64 CTAs (full RTX 3090 wave).
__global__ void qwen_router_bf16mma_splitk_kernel(
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ LOGITS,
    int T, int K, int E)
{
    const int rb = blockIdx.x;   // 0..15 (16 experts per rb)
    const int sk = blockIdx.y;   // 0..3
    const int r0 = rb * 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;    // 0..3 (4 warps/CTA -> 16 total K-slices)
    const int g = lane >> 2;     // 0..7
    const int lt = lane & 3;     // 0..3

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool vt = g < T;

    const uint4* wrow0 = (const uint4*)(W + (size_t)row0 * K);
    const uint4* wrow1 = (const uint4*)(W + (size_t)row1 * K);
    const uint4* xrow  = (const uint4*)(H + (size_t)(vt ? g : 0) * K);

    const int kv64 = K >> 6; // 32 chunks of 64 for K=2048
    const int my_slice = sk * 4 + wid;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int c = my_slice; c < kv64; c += 16) {
        const int idx = (c * 4 + lt) * 2;
        const uint4 w0a = __ldg(&wrow0[idx]);
        const uint4 w0b = __ldg(&wrow0[idx + 1]);
        const uint4 w1a = __ldg(&wrow1[idx]);
        const uint4 w1b = __ldg(&wrow1[idx + 1]);
        const uint4 xa  = vt ? __ldg(&xrow[idx])     : make_uint4(0, 0, 0, 0);
        const uint4 xb  = vt ? __ldg(&xrow[idx + 1]) : make_uint4(0, 0, 0, 0);

        rout_mma_m16n8k16(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, xa.x, xa.y);
        rout_mma_m16n8k16(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, xa.z, xa.w);
        rout_mma_m16n8k16(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, xb.x, xb.y);
        rout_mma_m16n8k16(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, xb.z, xb.w);
    }

    __shared__ float smem[4][16][8];
    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();

    const int sk_off = sk * 256 * 8;
    if (tid < 128) {
        const int lr = tid >> 3;
        const int lc = tid & 7;
        const float sum = smem[0][lr][lc] + smem[1][lr][lc] + smem[2][lr][lc] + smem[3][lr][lc];
        g_router_scratch[sk_off + (r0 + lr) * 8 + lc] = sum;
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) s_last = (atomicAdd(&g_router_rb_cnt[rb], 1u) == 3u);
    __syncthreads();
    if (!s_last) return;

    if (tid < 128) {
        const int lr = tid >> 3;
        const int lc = tid & 7;
        if (lc < T) {
            const int base = (r0 + lr) * 8 + lc;
            const float tot = g_router_scratch[base]
                            + g_router_scratch[256 * 8 + base]
                            + g_router_scratch[2 * 256 * 8 + base]
                            + g_router_scratch[3 * 256 * 8 + base];
            LOGITS[(size_t)lc * E + (r0 + lr)] = __float2bfloat16(tot);
        }
    }
    if (tid == 0) g_router_rb_cnt[rb] = 0u;
}

// Warp-parallel top-8 softmax for E=256: 1 warp per token (zero shared memory, zero syncthreads).
__global__ void qwen_router_top8_warp_kernel(
    const __nv_bfloat16* __restrict__ LOGITS,
    __nv_bfloat16* __restrict__ SCORES,
    int64_t* __restrict__ IDX,
    int E, int norm)
{
    const int t = blockIdx.x;
    const int lane = threadIdx.x; // 0..31, 8 experts/lane
    const __nv_bfloat16* row = LOGITS + (size_t)t * E;
    const uint4 u = __ldg((const uint4*)(row + lane * 8));
    const __nv_bfloat16* vb = (const __nv_bfloat16*)&u;

    float lp[8];
    float m = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        lp[j] = __bfloat162float(vb[j]);
        m = fmaxf(m, lp[j]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));

    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        lp[j] = expf(lp[j] - m);
        s += lp[j];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float inv = 1.0f / s;
    #pragma unroll
    for (int j = 0; j < 8; ++j) lp[j] *= inv;

    float topv[8];
    int topi[8];
    unsigned used = 0u;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float best = -INFINITY;
        int bi = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if ((used & (1u << j)) == 0u) {
                const int idx = lane * 8 + j;
                const float p = lp[j];
                if (p > best || (p == best && idx < bi)) { best = p; bi = idx; }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (op > best || (op == best && oi < bi)) { best = op; bi = oi; }
        }
        topv[r] = best;
        topi[r] = bi;
        if (lane == (bi >> 3)) used |= (1u << (bi & 7));
    }

    if (lane < 8) {
        float p = topv[lane];
        if (norm) {
            float s8 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) s8 += topv[r];
            p = p / s8;
        }
        SCORES[(size_t)t * 8 + lane] = __float2bfloat16(p);
        IDX[(size_t)t * 8 + lane] = (int64_t)topi[lane];
    }
}

extern "C" void launch_qwen_router_top8(const void* H, const void* W, void* LOGITS, void* SCORES,
                                        void* IDX, int T, int K, int E, int norm,
                                        cudaStream_t stream) {
    if (T >= 1 && T <= 8 && E == 256 && (K & 63) == 0) {
        qwen_router_bf16mma_splitk_kernel<<<dim3(16, 4), 128, 0, stream>>>(
            (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS, T, K, E);
        qwen_router_top8_warp_kernel<<<T, 32, 0, stream>>>(
            (const __nv_bfloat16*)LOGITS, (__nv_bfloat16*)SCORES, (int64_t*)IDX, E, norm);
        return;
    }
    qwen_router_gemv_kernel<<<dim3(E / 32, T), 256, 0, stream>>>(
        (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS, K, E);
    qwen_router_top8_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)LOGITS, (__nv_bfloat16*)SCORES, (int64_t*)IDX, E, norm);
}

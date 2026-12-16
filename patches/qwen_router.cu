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

extern "C" void launch_qwen_router_top8(const void* H, const void* W, void* LOGITS, void* SCORES,
                                        void* IDX, int T, int K, int E, int norm,
                                        cudaStream_t stream) {
    qwen_router_gemv_kernel<<<dim3(E / 32, T), 256, 0, stream>>>(
        (const __nv_bfloat16*)H, (const __nv_bfloat16*)W, (__nv_bfloat16*)LOGITS, K, E);
    qwen_router_top8_kernel<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)LOGITS, (__nv_bfloat16*)SCORES, (int64_t*)IDX, E, norm);
}

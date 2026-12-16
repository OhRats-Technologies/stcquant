#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Shared expert of a Qwen4 MoE layer for single-token decode in two launches.
//
// shared_gu: one warp per row over [gate_proj; up_proj] (per-row int8, the arithmetic of
//   dense_int8_gemv_kernel, so bit-identical to it) plus one extra warp for the bf16
//   shared_expert_gate row (fp32 accumulate, one bf16 rounding; cuBLAS sums in another order).
// shared_down: each block forms p = bf16(bf16(silu(g)) * u) in shared memory, as torch's
//   act_fn(gate) * up rounds, then runs the dense_int8_gemv_kernel arithmetic on p.

__device__ __forceinline__ float dot16(uint4 wq, uint4 x0, uint4 x1, float acc) {
    const int8_t* wb = (const int8_t*)&wq;
    const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
    const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    return acc;
}

__device__ __forceinline__ float warp_tree(float acc) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    return acc;
}

__global__ void shared_gu_kernel(const int8_t* __restrict__ Q, const float* __restrict__ S,
                                 const __nv_bfloat16* __restrict__ WG,
                                 const __nv_bfloat16* __restrict__ X,
                                 __nv_bfloat16* __restrict__ Y, __nv_bfloat16* __restrict__ GATE,
                                 int K, int N) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint4* xv = (const uint4*)X;
    if (n < N) {
        const int kv = K >> 4;
        const uint4* row = (const uint4*)(Q + (size_t)n * K);
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) acc = dot16(__ldg(&row[i]), __ldg(&xv[2 * i]), __ldg(&xv[2 * i + 1]), acc);
        acc = warp_tree(acc);
        if (lane == 0) Y[n] = __float2bfloat16(acc * S[n]);
    } else if (n == N) {
        const int kv = K >> 3;
        const uint4* row = (const uint4*)WG;
        float acc = 0.0f;
        for (int i = lane; i < kv; i += 32) {
            const uint4 wv = __ldg(&row[i]), hv = __ldg(&xv[i]);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&wv;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&hv;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc = fmaf(__bfloat162float(wb[j]), __bfloat162float(xb[j]), acc);
        }
        acc = warp_tree(acc);
        if (lane == 0) GATE[0] = __float2bfloat16(acc);
    }
}

__global__ void shared_down_kernel(const int8_t* __restrict__ Q, const float* __restrict__ S,
                                   const __nv_bfloat16* __restrict__ GU,
                                   __nv_bfloat16* __restrict__ Y, int K, int N) {
    extern __shared__ __align__(16) __nv_bfloat16 p[];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float g = __bfloat162float(GU[k]);
        const float a = __bfloat162float(__float2bfloat16(g / (1.0f + expf(-g))));
        p[k] = __float2bfloat16(a * __bfloat162float(GU[K + k]));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(Q + (size_t)n * K);
    const uint4* pv = (const uint4*)p;
    float acc = 0.0f;
    for (int i = lane; i < kv; i += 32) acc = dot16(__ldg(&row[i]), pv[2 * i], pv[2 * i + 1], acc);
    acc = warp_tree(acc);
    if (lane == 0) Y[n] = __float2bfloat16(acc * S[n]);
}

extern "C" void launch_shared_expert(const void* QGU, const void* SGU, const void* WG,
                                     const void* QD, const void* SD, const void* X, void* GU,
                                     void* GATE, void* Y, int K, int NI, int H,
                                     cudaStream_t stream) {
    const int warps = 8;
    shared_gu_kernel<<<(2 * NI + 1 + warps - 1) / warps, warps * 32, 0, stream>>>(
        (const int8_t*)QGU, (const float*)SGU, (const __nv_bfloat16*)WG, (const __nv_bfloat16*)X,
        (__nv_bfloat16*)GU, (__nv_bfloat16*)GATE, K, 2 * NI);
    shared_down_kernel<<<(H + warps - 1) / warps, warps * 32, NI * sizeof(__nv_bfloat16), stream>>>(
        (const int8_t*)QD, (const float*)SD, (const __nv_bfloat16*)GU, (__nv_bfloat16*)Y, NI, H);
}

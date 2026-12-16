#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Dense int8 decode GEMV: y[n] = bf16(s[n] * sum_k q[n, k] * x[k]).
//
// q is per-row symmetric int8 (s = absmax / 127), x is the bf16 activation row.
// One warp per output row; each lane reads 16 int8 weights (one uint4) and the
// matching 16 bf16 activations (two uint4) per step, accumulating in fp32.
// Requires K % 16 == 0 and 16-byte aligned rows. Single-token decode only.

__global__ void dense_int8_gemv_kernel(const int8_t* __restrict__ Q,
                                       const float* __restrict__ S,
                                       const __nv_bfloat16* __restrict__ X,
                                       __nv_bfloat16* __restrict__ Y,
                                       int K, int N) {
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (n >= N) return;
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(Q + (size_t)n * K);
    const uint4* xv = (const uint4*)X;
    float acc = 0.0f;
    for (int i = lane; i < kv; i += 32) {
        uint4 wq = __ldg(&row[i]);
        uint4 x0 = __ldg(&xv[2 * i]);
        uint4 x1 = __ldg(&xv[2 * i + 1]);
        const int8_t* wb = (const int8_t*)&wq;
        const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
        const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) Y[n] = __float2bfloat16(acc * S[n]);
}

extern "C" void launch_dense_int8_gemv(const void* Q, const void* S, const void* X, void* Y,
                                       int K, int N, cudaStream_t stream) {
    const int warps = 8;
    dense_int8_gemv_kernel<<<(N + warps - 1) / warps, warps * 32, 0, stream>>>(
        (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, K, N);
}

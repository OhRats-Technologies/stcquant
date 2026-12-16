#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
template<int NR>
__global__ void dense_int8_proxy_gemm_kernel_t(const int8_t* __restrict__ Q,
    const float* __restrict__ S, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y, int K, int N) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= N) return;
    const int kv = K >> 4;
    float acc[NR];
    #pragma unroll
    for (int t = 0; t < NR; ++t) acc[t] = 0.0f;
    const uint4* wrow = (const uint4*)(Q + (size_t)row * K);
    for (int i = lane; i < kv; i += 32) {
        uint4 wq = __ldg(&wrow[i]);
        const int8_t* wb = (const int8_t*)&wq;
        #pragma unroll
        for (int t = 0; t < NR; ++t) {
            const uint4* xrow = (const uint4*)(X + (size_t)t * K);
            uint4 x0 = __ldg(&xrow[2 * i]);
            uint4 x1 = __ldg(&xrow[2 * i + 1]);
            const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
            const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
            float a = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf((float)wb[j], __bfloat162float(xa[j]), a);
            #pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), a);
            acc[t] += a;
        }
    }
    #pragma unroll
    for (int t = 0; t < NR; ++t) {
        float a = acc[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) Y[(size_t)t * N + row] = __float2bfloat16(a * S[row]);
    }
}
extern "C" void launch_dense_proxy2(const void* Q, const void* S, const void* X, void* Y,
                                    int K, int N, int n, cudaStream_t stream) {
    const int warps = 8;
    int grid = (N + warps - 1) / warps;
    switch (n) {
      case 1: dense_int8_proxy_gemm_kernel_t<1><<<grid, warps*32, 0, stream>>>((const int8_t*)Q,(const float*)S,(const __nv_bfloat16*)X,(__nv_bfloat16*)Y,K,N); break;
      case 2: dense_int8_proxy_gemm_kernel_t<2><<<grid, warps*32, 0, stream>>>((const int8_t*)Q,(const float*)S,(const __nv_bfloat16*)X,(__nv_bfloat16*)Y,K,N); break;
      case 3: dense_int8_proxy_gemm_kernel_t<3><<<grid, warps*32, 0, stream>>>((const int8_t*)Q,(const float*)S,(const __nv_bfloat16*)X,(__nv_bfloat16*)Y,K,N); break;
      case 4: dense_int8_proxy_gemm_kernel_t<4><<<grid, warps*32, 0, stream>>>((const int8_t*)Q,(const float*)S,(const __nv_bfloat16*)X,(__nv_bfloat16*)Y,K,N); break;
      case 5: dense_int8_proxy_gemm_kernel_t<5><<<grid, warps*32, 0, stream>>>((const int8_t*)Q,(const float*)S,(const __nv_bfloat16*)X,(__nv_bfloat16*)Y,K,N); break;
    }
}

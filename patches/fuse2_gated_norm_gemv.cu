#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// GDN output gated RMSNorm folded into the out_proj int8 GEMV prologue.
//
// Each GEMV block first forms the exact bf16 gated-normalized activation in
// shared memory using the same per-head warp reduction order as
// qwen_rmsnorm_gated_kernel, then runs the dense_int8_gemv_kernel arithmetic on
// the shared vector. Qwen4 GDN norm width is 128 (one warp per row), K = 4096,
// N = 2048.

__device__ __forceinline__ float warp_sum_fuse2(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_round_fuse2(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float norm_act_fuse2(float g, int silu) {
    if (silu) return g / (1.0f + expf(-g));
    return 1.0f / (1.0f + expf(-g));
}

__device__ __forceinline__ float dot16_fuse2(uint4 wq, uint4 x0, uint4 x1, float acc) {
    const int8_t* wb = (const int8_t*)&wq;
    const __nv_bfloat16* xa = (const __nv_bfloat16*)&x0;
    const __nv_bfloat16* xb = (const __nv_bfloat16*)&x1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[j], __bfloat162float(xa[j]), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc = fmaf((float)wb[8 + j], __bfloat162float(xb[j]), acc);
    return acc;
}

__global__ void fuse2_gated_norm_gemv_kernel(const int8_t* __restrict__ Q,
                                             const float* __restrict__ S,
                                             const __nv_bfloat16* __restrict__ X,
                                             const __nv_bfloat16* __restrict__ GATE,
                                             const void* __restrict__ W,
                                             __nv_bfloat16* __restrict__ Y,
                                             int K, int N, int w_f32, int silu, float eps) {
    extern __shared__ __align__(16) __nv_bfloat16 p[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warps = blockDim.x >> 5;
    const int rows = K / 128;

    for (int r = warp; r < rows; r += warps) {
        const __nv_bfloat16* xr = X + (size_t)r * 128;
        const __nv_bfloat16* gr = GATE + (size_t)r * 128;
        float ss = 0.0f;
        for (int i = lane; i < 128; i += 32) {
            const float v = __bfloat162float(xr[i]);
            ss += v * v;
        }
        ss = warp_sum_fuse2(ss);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float rs = rsqrtf(ss / 128.0f + eps);
        for (int i = lane; i < 128; i += 32) {
            const float xh = bf16_round_fuse2(__bfloat162float(xr[i]) * rs);
            const float w = w_f32 ? ((const float*)W)[i]
                                  : __bfloat162float(((const __nv_bfloat16*)W)[i]);
            const float h = w_f32 ? (w * xh) : bf16_round_fuse2(w * xh);
            const float g = __bfloat162float(gr[i]);
            p[r * 128 + i] = __float2bfloat16(h * norm_act_fuse2(g, silu));
        }
    }
    __syncthreads();

    const int n = blockIdx.x * warps + warp;
    if (n >= N) return;
    const int kv = K >> 4;
    const uint4* row = (const uint4*)(Q + (size_t)n * K);
    const uint4* xv = (const uint4*)p;
    float acc = 0.0f;
    for (int i = lane; i < kv; i += 32) {
        acc = dot16_fuse2(__ldg(&row[i]), xv[2 * i], xv[2 * i + 1], acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) Y[n] = __float2bfloat16(acc * S[n]);
}

extern "C" void launch_fuse2_gated_norm_gemv(const void* Q, const void* S, const void* X,
                                             const void* GATE, const void* W, void* Y,
                                             int K, int N, int w_f32, int silu, float eps,
                                             cudaStream_t stream) {
    const int warps = 8;
    fuse2_gated_norm_gemv_kernel<<<(N + warps - 1) / warps, warps * 32,
                                   (size_t)K * sizeof(__nv_bfloat16), stream>>>(
        (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X,
        (const __nv_bfloat16*)GATE, W, (__nv_bfloat16*)Y, K, N, w_f32, silu, eps);
}

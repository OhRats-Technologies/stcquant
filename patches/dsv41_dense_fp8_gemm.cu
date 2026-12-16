#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// DeepSeek-V4.1 dense FP8 E4M3FN block-scaled GEMM/GEMV for sm_86.
//
// W: uint8 [N, K] row-major, FP8 E4M3FN weights.
// S: float32 [ceil(N/32), ceil(K/32)] row-major block scales (already converted
//    from E8M0 to float32).
// X: __nv_bfloat16 [T, K] row-major activations.
// Y: __nv_bfloat16 [T, N] row-major output,
//    y[t*N + n] = bf16(sum_k (e4m3_to_float(W[n,k]) * S[n/32, k/32]) * float(X[t,k])).
//
// Requires K % 32 == 0, N >= 1, 1 <= T <= 8. One warp per output row: each lane
// reads one uint4 (16 FP8 weights) per chunk i = lane, lane + 32, ... and the
// matching 16 bf16 activations (two uint4) per token. Because 16 weights never
// straddle a 32-weight scale block, the scale index is kb = k0 / 32 = i / 2.

__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    float v;
    if (exp == 0) {
        // Subnormal: man * 2^-9.
        v = static_cast<float>(man) * (1.0f / 512.0f);
    } else if (exp == 15 && man == 7) {
        // E4M3FN NaN encoding.
        v = __int_as_float(0x7fc00000);
    } else {
        // Normal: 2^(exp-7) * (1 + man/8). exp=15, man<=6 is finite (448 max).
        const int bits = ((exp + 120) << 23) | (man << 20);
        v = __int_as_float(bits);
    }
    return sign ? -v : v;
}

template <int T_MAX>
__global__ void dsv41_dense_fp8_gemm_kernel(const uint8_t* __restrict__ W,
                                            const float* __restrict__ S,
                                            const __nv_bfloat16* __restrict__ X,
                                            __nv_bfloat16* __restrict__ Y,
                                            int K, int N, int T) {
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int n = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (n >= N) return;

    const int kv = K >> 4;   // number of 16-weight uint4 chunks per row
    const int nkb = K >> 5;  // number of 32-weight scale blocks per row
    const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)n * (size_t)K);
    const float* srow = S + (size_t)(n >> 5) * (size_t)nkb;
    const uint4* xrow = reinterpret_cast<const uint4*>(X);
    const size_t x_tok_stride = (size_t)(K >> 3);  // uint4 per token row

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int i = lane; i < kv; i += 32) {
        const uint4 wq = __ldg(&wrow[i]);
        const float s = __ldg(&srow[i >> 1]);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wq);
        float wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = e4m3_to_float(wb[j]);

        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const uint4* xp = xrow + (size_t)t * x_tok_stride + (size_t)2 * i;
                const uint4 x0 = __ldg(&xp[0]);
                const uint4 x1 = __ldg(&xp[1]);
                const __nv_bfloat16* xa = reinterpret_cast<const __nv_bfloat16*>(&x0);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x1);
                float part = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) part = fmaf(wf[j], __bfloat162float(xa[j]), part);
                #pragma unroll
                for (int j = 0; j < 8; ++j) part = fmaf(wf[8 + j], __bfloat162float(xb[j]), part);
                acc[t] = fmaf(s, part, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) Y[(size_t)t * (size_t)N + (size_t)n] = __float2bfloat16(v);
        }
    }
}

extern "C" void launch_dsv41_fp8_gemm(const void* W, const void* S, const void* X, void* Y,
                                      int K, int N, int T, cudaStream_t stream) {
    const int warps = 4;
    const dim3 grid((N + warps - 1) / warps);
    const dim3 block(warps * 32);
    const uint8_t* Wp = static_cast<const uint8_t*>(W);
    const float* Sp = static_cast<const float*>(S);
    const __nv_bfloat16* Xp = static_cast<const __nv_bfloat16*>(X);
    __nv_bfloat16* Yp = static_cast<__nv_bfloat16*>(Y);
    switch (T) {
        case 1: dsv41_dense_fp8_gemm_kernel<1><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 2: dsv41_dense_fp8_gemm_kernel<2><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 3: dsv41_dense_fp8_gemm_kernel<3><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 4: dsv41_dense_fp8_gemm_kernel<4><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 5: dsv41_dense_fp8_gemm_kernel<5><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 6: dsv41_dense_fp8_gemm_kernel<6><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 7: dsv41_dense_fp8_gemm_kernel<7><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        case 8: dsv41_dense_fp8_gemm_kernel<8><<<grid, block, 0, stream>>>(Wp, Sp, Xp, Yp, K, N, T); break;
        default: break;
    }
}

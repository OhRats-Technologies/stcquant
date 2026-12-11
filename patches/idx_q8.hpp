#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#define STRATA_IDXQ8_D __device__ __forceinline__
#else
#define STRATA_IDXQ8_D inline
#endif

namespace strata::kernels {

// Per-row Q8 quantized indexer pooled key: 4-byte FP32 scale + 128 int8 codes = 132 B (4-byte aligned).
inline constexpr std::size_t kIdxPooledRowBytes = 132;

struct IdxPooledQ8 {
    float scale;
    int8_t q[128];
};
static_assert(sizeof(IdxPooledQ8) == 132, "IdxPooledQ8 must be 132 bytes");

#if defined(__CUDACC__) || defined(__HIPCC__)
STRATA_IDXQ8_D float4 idx_q8_load4(const float* __restrict__ pooled, int64_t row, int c4) {
    const IdxPooledQ8* p = reinterpret_cast<const IdxPooledQ8*>(
        reinterpret_cast<const uint8_t*>(pooled) + (std::size_t) row * kIdxPooledRowBytes);
    const float sc = __ldg(&p->scale);
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(p->q + c4 * 4));
    const int8_t c0 = (int8_t) (u & 0xFFu);
    const int8_t c1 = (int8_t) ((u >> 8) & 0xFFu);
    const int8_t c2 = (int8_t) ((u >> 16) & 0xFFu);
    const int8_t c3 = (int8_t) ((u >> 24) & 0xFFu);
    return make_float4((float) c0 * sc, (float) c1 * sc, (float) c2 * sc, (float) c3 * sc);
}

STRATA_IDXQ8_D float idx_q8_load1(const float* __restrict__ pooled, int64_t row, int d) {
    const IdxPooledQ8* p = reinterpret_cast<const IdxPooledQ8*>(
        reinterpret_cast<const uint8_t*>(pooled) + (std::size_t) row * kIdxPooledRowBytes);
    return (float) __ldg(&p->q[d]) * __ldg(&p->scale);
}

// Quantize & store a 128-dim row `y` (held by threads d in 0..127; all threads in CTA must call!).
// Uses partials[0..7] in shared memory; works for blockDim.x == 128 or 256.
STRATA_IDXQ8_D void idx_q8_store_row(float* __restrict__ pooled, int64_t row, int d, float y,
                                     float* partials) {
    float am = (d < 128) ? fabsf(y) : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0 && warp < 8) partials[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 4) ? partials[lane] : 0.0f;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, o));
        if (lane == 0) partials[0] = w;
    }
    __syncthreads();
    const float amax = partials[0];
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    IdxPooledQ8* dst = reinterpret_cast<IdxPooledQ8*>(
        reinterpret_cast<uint8_t*>(pooled) + (std::size_t) row * kIdxPooledRowBytes);
    if (d == 0) dst->scale = sc;
    if (d < 128) {
        int q = __float2int_rn(y * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        dst->q[d] = (int8_t) q;
    }
    __syncthreads();
}
#endif

}  // namespace strata::kernels

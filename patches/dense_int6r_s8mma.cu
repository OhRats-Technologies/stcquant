#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Oracle-verified RHT-128 6-bit (6.125 bpw) Dense GEMM using Ampere INT8 Tensor Cores
// (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, 284 TOPS).
//
// Weight layout for (N, K) with K % 128 == 0:
//   - W_lo4: (N, K/128, 4, 4) uint32_t  -> per (row, group, lt=0..3): uint4 (4 chunks of 8 lo4 nibbles)
//   - W_hi2: (N, K/128, 4, 2) uint32_t  -> per (row, group, lt=0..3): uint2 (4 chunks of 8 hi2 pairs)
//   - W_s:   (N, K/128)       __half    -> per (row, group) fp16 scale
// Total: 6.125 bits/weight (23.4% less HBM & VRAM than INT8).
//
// Activation layout X_q8 for (T, K) with 1 <= T <= 8:
//   - X_q8: (T, K/128, 4, 8) uint32_t   -> per (t, group, lt=0..3): two uint4 (4 even/odd int8x4 pairs)
//   - X_s:  (T, K/128)       float      -> per (t, group) fp32 scale = amax / 127.0f

__device__ __forceinline__ float rht128_sign(int idx) {
    uint32_t h = (uint32_t)idx * 0x9E3779B1u ^ 0x2A5F1C3Du;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

// In-register 128-point normalized FWHT across 32 lanes (4 contiguous elements per lane)
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    // Within-lane 4-point FWHT
    float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
    float t0 = a0 + b0, t1 = a0 - b0, t2 = a1 + b1, t3 = a1 - b1;
    v[0] = t0 + t2; v[1] = t1 + t3; v[2] = t0 - t2; v[3] = t1 - t3;
    // Across-lane 32-point FWHT
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (sgn > 0.0f) ? (v[i] + o) : (o - v[i]);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sqrt128;
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((uint32_t)(uint8_t)a)
         | (((uint32_t)(uint8_t)b) << 8)
         | (((uint32_t)(uint8_t)c) << 16)
         | (((uint32_t)(uint8_t)d) << 24);
}

// ============================================================================
// 1. Pack Weight Matrix W (N, K) BF16 -> RHT-128 6-bit (W_lo4, W_hi2, W_s)
//    Grid: dim3(K/128, N), 32 threads (1 warp per 128-element group).
//    Runs on GPU at load time (~0.1s for all 311 dense linears + lm_head!).
// ============================================================================
__global__ void pack_w_int6r_kernel(
    const __nv_bfloat16* __restrict__ W,   // (N, K)
    uint32_t* __restrict__ W_lo4,          // (N, G, 4, 4)
    uint32_t* __restrict__ W_hi2,          // (N, G, 4, 2)
    __half* __restrict__ W_s,              // (N, G)
    int N, int K)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> elements lane*4 .. lane*4+3
    if (r >= N) return;
    const int G = K >> 7;

    const __nv_bfloat16* src = W + (size_t)r * K + (size_t)g * 128 + lane * 4;
    const uint2 u = *(const uint2*)src;
    const __nv_bfloat16* vb = (const __nv_bfloat16*)&u;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(vb[j]) * rht128_sign(lane * 4 + j);
    fwht128_warp(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh = __float2half(fmaxf(amax, 1e-12f) / 31.0f);
    const float sc = __half2float(sh);
    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    __shared__ uint8_t s_q[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(v[j] * inv_s);
        qi = max(-31, min(31, qi));
        s_q[lane * 4 + j] = (uint8_t)(qi + 32); // in [1, 63]
    }
    __syncwarp();

    if (lane == 0) W_s[(size_t)r * G + g] = sh;

    // Lanes 0..3 pack lt=0..3 (32 elements each -> 4 uint32 lo4 + 2 uint32 hi2)
    if (lane < 4) {
        const int lt = lane;
        const uint8_t* q32 = s_q + lt * 32;
        uint32_t lo[4];
        uint32_t hi[2] = {0u, 0u};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t lw = 0u;
            const int hi_idx = c >> 1;
            const int hi_sh_e = (c & 1) ? 4 : 0;
            const int hi_sh_o = (c & 1) ? 6 : 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ev = q32[c * 8 + 2 * i];
                const uint32_t od = q32[c * 8 + 2 * i + 1];
                lw |= (((ev & 0xFu) | ((od & 0xFu) << 4)) << (i * 8));
                hi[hi_idx] |= ((((ev >> 4) & 3u) << hi_sh_e) | (((od >> 4) & 3u) << hi_sh_o)) << (i * 8);
            }
            lo[c] = lw;
        }
        const size_t base = ((size_t)r * G + g) * 4 + lt;
        *(uint4*)(W_lo4 + base * 4) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *(uint2*)(W_hi2 + base * 2) = make_uint2(hi[0], hi[1]);
    }
}

// ============================================================================
// 2. Activation RHT-128 + Per-128 INT8 Quantization (into mma.s8 even/odd layout)
//    Grid: dim3(K/128, T), 32 threads (1 warp per 128-element group).
// ============================================================================
__global__ void rht128_quant_x_s8_kernel(
    const __nv_bfloat16* __restrict__ X,   // (T, K)
    uint32_t* __restrict__ X_q8,           // (T, G, 4, 8)
    float* __restrict__ X_s,               // (T, G)
    int T, int K)
{
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const int G = K >> 7;

    const __nv_bfloat16* src = X + (size_t)t * K + (size_t)g * 128 + lane * 4;
    const uint2 u = *(const uint2*)src;
    const __nv_bfloat16* vb = (const __nv_bfloat16*)&u;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(vb[j]) * rht128_sign(lane * 4 + j);
    fwht128_warp(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = fmaxf(amax, 1e-12f) / 127.0f;
    const float inv_s = 1.0f / sc;

    __shared__ int8_t s_x[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qi = __float2int_rn(v[j] * inv_s);
        s_x[lane * 4 + j] = (int8_t)max(-127, min(127, qi));
    }
    __syncwarp();

    if (lane == 0) X_s[(size_t)t * G + g] = sc;

    if (lane < 4) {
        const int lt = lane;
        const int8_t* x32 = s_x + lt * 32;
        uint32_t out8[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int8_t* p = x32 + c * 8;
            out8[2 * c]     = pack_s8x4(p[0], p[2], p[4], p[6]);
            out8[2 * c + 1] = pack_s8x4(p[1], p[3], p[5], p[7]);
        }
        const size_t base = ((size_t)t * G + g) * 4 + lt;
        *(uint4*)(X_q8 + base * 8)     = make_uint4(out8[0], out8[1], out8[2], out8[3]);
        *(uint4*)(X_q8 + base * 8 + 4) = make_uint4(out8[4], out8[5], out8[6], out8[7]);
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Unpack 4 unsigned 6-bit ints [0..63] in bytes -> 4 signed int8 [-32..31] with zero borrow!
__device__ __forceinline__ uint32_t u6x4_to_s8x4(uint32_t lo_nibbles, uint32_t hi_bits_shifted) {
    const uint32_t u = (lo_nibbles | hi_bits_shifted) | 0x80808080u;
    return (u - 0x20202020u) ^ 0x80808080u;
}

// ============================================================================
// 3. RHT-128 6-bit -> mma.s8 Dense GEMM (4 warps/CTA, split-K=4 or 2, 1 <= T <= 8)
// ============================================================================
template <int SPLIT_K>
__global__ void dense_int6r_s8mma_splitk_kernel(
    const uint32_t* __restrict__ W_lo4,   // (N, G, 4, 4)
    const uint32_t* __restrict__ W_hi2,   // (N, G, 4, 2)
    const __half* __restrict__ W_s,       // (N, G)
    const uint32_t* __restrict__ X_q8,    // (T, G, 4, 8)
    const float* __restrict__ X_s,        // (T, G)
    __nv_bfloat16* __restrict__ Y,        // (T, N)
    int K, int N, int T)
{
    constexpr int W_PER_BLOCK = 4 / SPLIT_K; // 1 for SK=4, 2 for SK=2
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g_idx = wid / SPLIT_K;
    const int sk = wid - g_idx * SPLIT_K;
    const int r0 = (blockIdx.x * W_PER_BLOCK + g_idx) * 16;
    if (r0 >= N) return;

    const int g = lane >> 2;  // 0..7
    const int lt = lane & 3;  // 0..3
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;
    const bool vt = g < T;
    const int G = K >> 7;     // K / 128
    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (int grp = sk; grp < G; grp += SPLIT_K) {
        const size_t wbase0 = ((size_t)(v0 ? row0 : 0) * G + grp) * 4 + lt;
        const size_t wbase1 = ((size_t)(v1 ? row1 : 0) * G + grp) * 4 + lt;
        const size_t xbase  = ((size_t)(vt ? g : 0) * G + grp) * 4 + lt;

        const uint4 lo0 = v0 ? __ldg((const uint4*)(W_lo4 + wbase0 * 4)) : make_uint4(0, 0, 0, 0);
        const uint2 hi0 = v0 ? __ldg((const uint2*)(W_hi2 + wbase0 * 2)) : make_uint2(0, 0);
        const uint4 lo1 = v1 ? __ldg((const uint4*)(W_lo4 + wbase1 * 4)) : make_uint4(0, 0, 0, 0);
        const uint2 hi1 = v1 ? __ldg((const uint2*)(W_hi2 + wbase1 * 2)) : make_uint2(0, 0);
        const uint4 xa  = vt ? __ldg((const uint4*)(X_q8 + xbase * 8))     : make_uint4(0, 0, 0, 0);
        const uint4 xb  = vt ? __ldg((const uint4*)(X_q8 + xbase * 8 + 4)) : make_uint4(0, 0, 0, 0);

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

        // c = 0
        mma_m16n8k32_s8(d0, d1, d2, d3,
            u6x4_to_s8x4(lo0.x & 0x0F0F0F0Fu, (hi0.x << 4) & 0x30303030u),
            u6x4_to_s8x4(lo1.x & 0x0F0F0F0Fu, (hi1.x << 4) & 0x30303030u),
            u6x4_to_s8x4((lo0.x >> 4) & 0x0F0F0F0Fu, (hi0.x << 2) & 0x30303030u),
            u6x4_to_s8x4((lo1.x >> 4) & 0x0F0F0F0Fu, (hi1.x << 2) & 0x30303030u),
            xa.x, xa.y);
        // c = 1
        mma_m16n8k32_s8(d0, d1, d2, d3,
            u6x4_to_s8x4(lo0.y & 0x0F0F0F0Fu, hi0.x & 0x30303030u),
            u6x4_to_s8x4(lo1.y & 0x0F0F0F0Fu, hi1.x & 0x30303030u),
            u6x4_to_s8x4((lo0.y >> 4) & 0x0F0F0F0Fu, (hi0.x >> 2) & 0x30303030u),
            u6x4_to_s8x4((lo1.y >> 4) & 0x0F0F0F0Fu, (hi1.x >> 2) & 0x30303030u),
            xa.z, xa.w);
        // c = 2
        mma_m16n8k32_s8(d0, d1, d2, d3,
            u6x4_to_s8x4(lo0.z & 0x0F0F0F0Fu, (hi0.y << 4) & 0x30303030u),
            u6x4_to_s8x4(lo1.z & 0x0F0F0F0Fu, (hi1.y << 4) & 0x30303030u),
            u6x4_to_s8x4((lo0.z >> 4) & 0x0F0F0F0Fu, (hi0.y << 2) & 0x30303030u),
            u6x4_to_s8x4((lo1.z >> 4) & 0x0F0F0F0Fu, (hi1.y << 2) & 0x30303030u),
            xb.x, xb.y);
        // c = 3
        mma_m16n8k32_s8(d0, d1, d2, d3,
            u6x4_to_s8x4(lo0.w & 0x0F0F0F0Fu, hi0.y & 0x30303030u),
            u6x4_to_s8x4(lo1.w & 0x0F0F0F0Fu, hi1.y & 0x30303030u),
            u6x4_to_s8x4((lo0.w >> 4) & 0x0F0F0F0Fu, (hi0.y >> 2) & 0x30303030u),
            u6x4_to_s8x4((lo1.w >> 4) & 0x0F0F0F0Fu, (hi1.y >> 2) & 0x30303030u),
            xb.z, xb.w);

        const float sw0 = v0 ? __half2float(__ldg(W_s + (size_t)row0 * G + grp)) : 0.0f;
        const float sw1 = v1 ? __half2float(__ldg(W_s + (size_t)row1 * G + grp)) : 0.0f;
        const float sx0 = (col0 < T) ? __ldg(X_s + (size_t)col0 * G + grp) : 0.0f;
        const float sx1 = (col1 < T) ? __ldg(X_s + (size_t)col1 * G + grp) : 0.0f;

        f0 = fmaf((float)d0, sw0 * sx0, f0);
        f1 = fmaf((float)d1, sw0 * sx1, f1);
        f2 = fmaf((float)d2, sw1 * sx0, f2);
        f3 = fmaf((float)d3, sw1 * sx1, f3);
    }

    __shared__ float smem[W_PER_BLOCK][SPLIT_K][16][8];
    smem[g_idx][sk][g][col0] = f0;
    smem[g_idx][sk][g][col1] = f1;
    smem[g_idx][sk][g + 8][col0] = f2;
    smem[g_idx][sk][g + 8][col1] = f3;
    __syncthreads();

    if (sk == 0) {
        auto finish = [&](int r, int col, int lr) {
            if (r < N && col < T) {
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < SPLIT_K; ++s) sum += smem[g_idx][s][lr][col];
                Y[(size_t)col * N + r] = __float2bfloat16(sum);
            }
        };
        finish(row0, col0, g);
        finish(row0, col1, g);
        finish(row1, col0, g + 8);
        finish(row1, col1, g + 8);
    }
}

extern "C" void launch_pack_w_int6r(
    const void* W, void* W_lo4, void* W_hi2, void* W_s,
    int N, int K, cudaStream_t stream)
{
    pack_w_int6r_kernel<<<dim3(N, K >> 7), 32, 0, stream>>>(
        (const __nv_bfloat16*)W, (uint32_t*)W_lo4, (uint32_t*)W_hi2, (__half*)W_s, N, K);
}

extern "C" void launch_rht128_quant_x_s8(
    const void* X, void* X_q8, void* X_s,
    int T, int K, cudaStream_t stream)
{
    rht128_quant_x_s8_kernel<<<dim3(K >> 7, T), 32, 0, stream>>>(
        (const __nv_bfloat16*)X, (uint32_t*)X_q8, (float*)X_s, T, K);
}

extern "C" void launch_dense_int6r_s8mma(
    const void* W_lo4, const void* W_hi2, const void* W_s,
    const void* X_q8, const void* X_s, void* Y,
    int K, int N, int T, int split_k, cudaStream_t stream)
{
    if (split_k == 4) {
        int blocks = (N + 15) / 16;
        dense_int6r_s8mma_splitk_kernel<4><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)W_lo4, (const uint32_t*)W_hi2, (const __half*)W_s,
            (const uint32_t*)X_q8, (const float*)X_s, (__nv_bfloat16*)Y, K, N, T);
    } else {
        int blocks = (N + 31) / 32;
        dense_int6r_s8mma_splitk_kernel<2><<<blocks, 128, 0, stream>>>(
            (const uint32_t*)W_lo4, (const uint32_t*)W_hi2, (const __half*)W_s,
            (const uint32_t*)X_q8, (const float*)X_s, (__nv_bfloat16*)Y, K, N, T);
    }
}

// ============================================================================
// 4. Dequantize RHT-128 6-bit Weight (W_lo4, W_hi2, W_s) -> BF16 (N, K)
//    Used for prefill F.linear so no duplicate BF16 weights need to live in VRAM!
//    Grid: dim3(N, K/128), 32 threads (1 warp per 128-element group).
// ============================================================================
__global__ void dequant_w_int6r_kernel(
    const uint32_t* __restrict__ W_lo4,   // (N, G, 4, 4)
    const uint32_t* __restrict__ W_hi2,   // (N, G, 4, 2)
    const __half* __restrict__ W_s,       // (N, G)
    __nv_bfloat16* __restrict__ W_out,    // (N, K)
    int N, int K)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 4 contiguous elements [lane*4 .. lane*4+3]
    if (r >= N) return;
    const int G = K >> 7;
    const float sc = __half2float(__ldg(W_s + (size_t)r * G + g));

    __shared__ int8_t s_q[128];
    if (lane < 4) {
        const int lt = lane;
        const size_t base = ((size_t)r * G + g) * 4 + lt;
        const uint4 lo = __ldg((const uint4*)(W_lo4 + base * 4));
        const uint2 hi = __ldg((const uint2*)(W_hi2 + base * 2));
        const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint32_t hw[2] = {hi.x, hi.y};
        int8_t* dst = s_q + lt * 32;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t l = lw[c];
            const uint32_t h = hw[c >> 1];
            const int hi_sh_e = (c & 1) ? 4 : 0;
            const int hi_sh_o = (c & 1) ? 6 : 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lb = (l >> (i * 8)) & 0xFFu;
                const uint32_t hb = (h >> (i * 8)) & 0xFFu;
                const int ev = (int)((lb & 0xFu) | (((hb >> hi_sh_e) & 3u) << 4)) - 32;
                const int od = (int)(((lb >> 4) & 0xFu) | (((hb >> hi_sh_o) & 3u) << 4)) - 32;
                dst[c * 8 + 2 * i]     = (int8_t)ev;
                dst[c * 8 + 2 * i + 1] = (int8_t)od;
            }
        }
    }
    __syncwarp();

    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = (float)s_q[lane * 4 + j] * sc;
    // Inverse RHT-128: FWHT (self-inverse) then multiply by rht128_sign!
    fwht128_warp(v, lane);
    __nv_bfloat16 buf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) buf[j] = __float2bfloat16(v[j] * rht128_sign(lane * 4 + j));
    *(uint2*)(W_out + (size_t)r * K + (size_t)g * 128 + lane * 4) = *(const uint2*)buf;
}

extern "C" void launch_dequant_w_int6r(
    const void* W_lo4, const void* W_hi2, const void* W_s, void* W_out,
    int N, int K, cudaStream_t stream)
{
    dequant_w_int6r_kernel<<<dim3(N, K >> 7), 32, 0, stream>>>(
        (const uint32_t*)W_lo4, (const uint32_t*)W_hi2, (const __half*)W_s,
        (__nv_bfloat16*)W_out, N, K);
}

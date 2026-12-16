#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// High-Bandwidth Exact BF16 Tensor-Core FP8 E4M3FN Block-Scaled GEMM (sm_86, T = 1..8)
// + Fused 8-Group Attention Output Projection (wo_a) in ONE launch.
//
// Zero-branch E4M3FN -> BF16 (exact for all 254 finite values including all 14 subnormals),
// exact E8M0 power-of-2 activation scaling in registers, coalesced uint4 loads, and
// 4-warp intra-CTA split-K (rows_per_cta = 16 -> full SM occupancy on all DSV41 shapes).
// ============================================================================

__device__ __forceinline__ uint32_t e4m3_to_bf16_branchless(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 8;
    const uint32_t mag  = (uint32_t)(b & 0x7Fu);
    const uint32_t norm = (mag << 4) + (120u << 7);
    const uint32_t sh   = (mag & 3u) << 4;
    const uint32_t sub0 = (uint32_t)(0x3BC03B803B000000ULL >> sh);
    const uint32_t sub1 = (uint32_t)(0x3C603C403C203C00ULL >> sh);
    const uint32_t sub  = ((mag & 4u) ? sub1 : sub0) & 0xFFFFu;
    return sign | ((mag >= 8u) ? norm : sub);
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint8_t a, uint8_t b) {
    return e4m3_to_bf16_branchless(a) | (e4m3_to_bf16_branchless(b) << 16);
}

__device__ __forceinline__ uint32_t bf16x2_mul_pow2(uint32_t x_bits, __nv_bfloat162 sc2) {
    __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(&x_bits);
    __nv_bfloat162 r = __hmul2(xv, sc2);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void fp8tc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int SK_WARPS>
__global__ void dsv41_fp8_tc_gemm_kernel(
    const uint8_t* __restrict__ W,         // [N, K] FP8 E4M3FN
    const float* __restrict__ S,           // [N/32, K/32] float32 power-of-2 scales
    const __nv_bfloat16* __restrict__ X,   // [T, K] bf16
    __nv_bfloat16* __restrict__ Y,         // [T, N] bf16
    int K, int N, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int lt = lane & 3;

    const int rows_per_cta = (SK_WARPS == 1) ? 64 : 16;
    const int r0 = blockIdx.x * rows_per_cta + ((SK_WARPS == 1) ? (wid * 16) : 0);
    if (r0 >= N) return;

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const int nkb = K >> 5;
    const int kv64 = K >> 6;
    const uint4* wrow0 = reinterpret_cast<const uint4*>(W + (size_t)(v0 ? row0 : 0) * K);
    const uint4* wrow1 = reinterpret_cast<const uint4*>(W + (size_t)(v1 ? row1 : 0) * K);
    const float* srow = S + (size_t)(r0 >> 5) * nkb;

    const bool vt = g < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(X + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int c_start = (SK_WARPS == 1) ? 0 : wid;
    const int c_step  = SK_WARPS;
    const int lt_blk  = lt >> 1;

    #pragma unroll 2
    for (int c = c_start; c < kv64; c += c_step) {
        const int idx = c * 4 + lt;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0  = vt ? __ldg(&xrow[2 * idx])     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1  = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const float sc  = __ldg(&srow[2 * c + lt_blk]);
        const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);

        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(&wq0);
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&wq1);

        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[0], p0[1]), e4m3x2_to_bf16x2(p1[0], p1[1]),
            e4m3x2_to_bf16x2(p0[2], p0[3]), e4m3x2_to_bf16x2(p1[2], p1[3]),
            bf16x2_mul_pow2(x0.x, sc2), bf16x2_mul_pow2(x0.y, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[4], p0[5]), e4m3x2_to_bf16x2(p1[4], p1[5]),
            e4m3x2_to_bf16x2(p0[6], p0[7]), e4m3x2_to_bf16x2(p1[6], p1[7]),
            bf16x2_mul_pow2(x0.z, sc2), bf16x2_mul_pow2(x0.w, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[8], p0[9]),   e4m3x2_to_bf16x2(p1[8], p1[9]),
            e4m3x2_to_bf16x2(p0[10], p0[11]), e4m3x2_to_bf16x2(p1[10], p1[11]),
            bf16x2_mul_pow2(x1.x, sc2), bf16x2_mul_pow2(x1.y, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[12], p0[13]), e4m3x2_to_bf16x2(p1[12], p1[13]),
            e4m3x2_to_bf16x2(p0[14], p0[15]), e4m3x2_to_bf16x2(p1[14], p1[15]),
            bf16x2_mul_pow2(x1.z, sc2), bf16x2_mul_pow2(x1.w, sc2));
    }

    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;

    if constexpr (SK_WARPS == 1) {
        if (v0) {
            if (col0 < T) Y[(size_t)col0 * N + row0] = __float2bfloat16(d0);
            if (col1 < T) Y[(size_t)col1 * N + row0] = __float2bfloat16(d1);
        }
        if (v1) {
            if (col0 < T) Y[(size_t)col0 * N + row1] = __float2bfloat16(d2);
            if (col1 < T) Y[(size_t)col1 * N + row1] = __float2bfloat16(d3);
        }
    } else {
        __shared__ float smem[4][16][8];
        smem[wid][g][col0] = d0;
        smem[wid][g][col1] = d1;
        smem[wid][g + 8][col0] = d2;
        smem[wid][g + 8][col1] = d3;
        __syncthreads();
        if (wid == 0) {
            if (v0) {
                if (col0 < T) Y[(size_t)col0 * N + row0] = __float2bfloat16(
                    smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0]);
                if (col1 < T) Y[(size_t)col1 * N + row0] = __float2bfloat16(
                    smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1]);
            }
            if (v1) {
                if (col0 < T) Y[(size_t)col0 * N + row1] = __float2bfloat16(
                    smem[0][g + 8][col0] + smem[1][g + 8][col0] + smem[2][g + 8][col0] + smem[3][g + 8][col0]);
                if (col1 < T) Y[(size_t)col1 * N + row1] = __float2bfloat16(
                    smem[0][g + 8][col1] + smem[1][g + 8][col1] + smem[2][g + 8][col1] + smem[3][g + 8][col1]);
            }
        }
    }
}

// Fused 8-group wo_a BF16-TC GEMM with 4-warp intra-CTA split-K (512 CTAs for N=8192!)
__global__ void dsv41_fp8_tc_grouped_wo_a_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int G, int R, int K, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int g_lane = lane >> 2;
    const int lt = lane & 3;

    const int N = G * R;
    const int r0 = blockIdx.x * 16;
    if (r0 >= N) return;

    const int grp = r0 / R;
    const int row0 = r0 + g_lane;
    const int row1 = r0 + g_lane + 8;

    const int nkb = K >> 5;
    const int kv64 = K >> 6;
    const uint4* wrow0 = reinterpret_cast<const uint4*>(W + (size_t)row0 * K);
    const uint4* wrow1 = reinterpret_cast<const uint4*>(W + (size_t)row1 * K);
    const float* srow = S + (size_t)(r0 >> 5) * nkb;

    const bool vt = g_lane < T;
    const uint4* xrow = reinterpret_cast<const uint4*>(
        X + ((size_t)(vt ? g_lane : 0) * G + grp) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int lt_blk = lt >> 1;

    #pragma unroll 2
    for (int c = wid; c < kv64; c += 4) {
        const int idx = c * 4 + lt;
        const uint4 wq0 = __ldg(&wrow0[idx]);
        const uint4 wq1 = __ldg(&wrow1[idx]);
        const uint4 x0  = vt ? __ldg(&xrow[2 * idx])     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1  = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const float sc  = __ldg(&srow[2 * c + lt_blk]);
        const __nv_bfloat162 sc2 = __float2bfloat162_rn(sc);

        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(&wq0);
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&wq1);

        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[0], p0[1]), e4m3x2_to_bf16x2(p1[0], p1[1]),
            e4m3x2_to_bf16x2(p0[2], p0[3]), e4m3x2_to_bf16x2(p1[2], p1[3]),
            bf16x2_mul_pow2(x0.x, sc2), bf16x2_mul_pow2(x0.y, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[4], p0[5]), e4m3x2_to_bf16x2(p1[4], p1[5]),
            e4m3x2_to_bf16x2(p0[6], p0[7]), e4m3x2_to_bf16x2(p1[6], p1[7]),
            bf16x2_mul_pow2(x0.z, sc2), bf16x2_mul_pow2(x0.w, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[8], p0[9]),   e4m3x2_to_bf16x2(p1[8], p1[9]),
            e4m3x2_to_bf16x2(p0[10], p0[11]), e4m3x2_to_bf16x2(p1[10], p1[11]),
            bf16x2_mul_pow2(x1.x, sc2), bf16x2_mul_pow2(x1.y, sc2));
        fp8tc_mma_m16n8k16(d0, d1, d2, d3,
            e4m3x2_to_bf16x2(p0[12], p0[13]), e4m3x2_to_bf16x2(p1[12], p1[13]),
            e4m3x2_to_bf16x2(p0[14], p0[15]), e4m3x2_to_bf16x2(p1[14], p1[15]),
            bf16x2_mul_pow2(x1.z, sc2), bf16x2_mul_pow2(x1.w, sc2));
    }

    const int col0 = 2 * lt;
    const int col1 = 2 * lt + 1;
    __shared__ float smem[4][16][8];
    smem[wid][g_lane][col0] = d0;
    smem[wid][g_lane][col1] = d1;
    smem[wid][g_lane + 8][col0] = d2;
    smem[wid][g_lane + 8][col1] = d3;
    __syncthreads();
    if (wid == 0) {
        if (col0 < T) Y[(size_t)col0 * N + row0] = __float2bfloat16(
            smem[0][g_lane][col0] + smem[1][g_lane][col0] + smem[2][g_lane][col0] + smem[3][g_lane][col0]);
        if (col1 < T) Y[(size_t)col1 * N + row0] = __float2bfloat16(
            smem[0][g_lane][col1] + smem[1][g_lane][col1] + smem[2][g_lane][col1] + smem[3][g_lane][col1]);
        if (col0 < T) Y[(size_t)col0 * N + row1] = __float2bfloat16(
            smem[0][g_lane + 8][col0] + smem[1][g_lane + 8][col0] + smem[2][g_lane + 8][col0] + smem[3][g_lane + 8][col0]);
        if (col1 < T) Y[(size_t)col1 * N + row1] = __float2bfloat16(
            smem[0][g_lane + 8][col1] + smem[1][g_lane + 8][col1] + smem[2][g_lane + 8][col1] + smem[3][g_lane + 8][col1]);
    }
}

extern "C" void launch_dsv41_fp8_tc_gemm(
    const void* W, const void* S, const void* X, void* Y,
    int K, int N, int T, cudaStream_t stream)
{
    if (N >= 16384) {
        dim3 grid((N + 63) / 64);
        dsv41_fp8_tc_gemm_kernel<1><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const float*)S, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, K, N, T);
    } else {
        dim3 grid((N + 15) / 16);
        dsv41_fp8_tc_gemm_kernel<4><<<grid, 128, 0, stream>>>(
            (const uint8_t*)W, (const float*)S, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, K, N, T);
    }
}

extern "C" void launch_dsv41_fp8_tc_grouped_wo_a(
    const void* W, const void* S, const void* X, void* Y,
    int G, int R, int K, int T, cudaStream_t stream)
{
    const int N = G * R;
    dim3 grid((N + 15) / 16);
    dsv41_fp8_tc_grouped_wo_a_kernel<<<grid, 128, 0, stream>>>(
        (const uint8_t*)W, (const float*)S, (const __nv_bfloat16*)X, (__nv_bfloat16*)Y, G, R, K, T);
}

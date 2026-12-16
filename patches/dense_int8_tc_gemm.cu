#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Exact multi-token dense int8 GEMM using BF16 tensor cores (sm_80+ mma.m16n8k16).
//
// Every int8 value in [-128, 127] has magnitude <= 2^7, so int8 -> bf16 is exact
// (zero rounding error; BF16 has 7 explicit + 1 implicit = 8 significand bits).
// Tensor core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 accumulates
// bf16(Q[n, k]) * bf16(X[t, k]) in fp32 for up to 8 tokens simultaneously while
// streaming the int8 weights Q from HBM exactly once (same layout as dense_int8_gemv.cu).
//
// K-index permutation invariance: each lane with t = lane & 3 loads 16 consecutive
// int8 weights (uint4) at k_base + 16*t for two rows (r0 + g and r0 + g + 8) and
// 16 consecutive bf16 activations (two uint4) at k_base + 16*t for token g.
// Four m16n8k16 instructions cover k_base .. k_base + 63 with zero shuffles and
// zero shared memory. Requires K % 64 == 0 and 16-byte aligned rows; 1 <= T <= 8.

__device__ __forceinline__ uint32_t i8_pair_to_bf16x2(int8_t a, int8_t b) {
    uint32_t out;
    float fa = (float)a;
    float fb = (float)b;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4 warps per block, 16 output rows per warp (64 rows per block).
// Supports arbitrary N (tail rows guarded) and 1 <= T <= 8.
template <int T_MAX>
__global__ void dense_int8_bf16mma_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int K, int N, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + wid) * 16;
    if (r0 >= N) return;

    const int g = lane >> 2;       // 0..7
    const int t = lane & 3;        // 0..3

    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const uint4* wrow0 = (const uint4*)(Q + (size_t)(v0 ? row0 : 0) * K);
    const uint4* wrow1 = (const uint4*)(Q + (size_t)(v1 ? row1 : 0) * K);
    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(X + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kv64 = K >> 6;  // chunks of 64 elements (4 uint4 per row across t=0..3)

    for (int c = 0; c < kv64; ++c) {
        const int idx = c * 4 + t;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);

        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;

        // 4 MMAs covering the 16 elements in this lane's uint4 (64 elements across t=0..3)
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[0], p0[1]), i8_pair_to_bf16x2(p1[0], p1[1]),
            i8_pair_to_bf16x2(p0[2], p0[3]), i8_pair_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[4], p0[5]), i8_pair_to_bf16x2(p1[4], p1[5]),
            i8_pair_to_bf16x2(p0[6], p0[7]), i8_pair_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[8], p0[9]), i8_pair_to_bf16x2(p1[8], p1[9]),
            i8_pair_to_bf16x2(p0[10], p0[11]), i8_pair_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[12], p0[13]), i8_pair_to_bf16x2(p1[12], p1[13]),
            i8_pair_to_bf16x2(p0[14], p0[15]), i8_pair_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    if (v0) {
        const float s0 = __ldg(&S[row0]);
        if (col0 < T) Y[(size_t)col0 * N + row0] = __float2bfloat16(d0 * s0);
        if (col1 < T) Y[(size_t)col1 * N + row0] = __float2bfloat16(d1 * s0);
    }
    if (v1) {
        const float s1 = __ldg(&S[row1]);
        if (col0 < T) Y[(size_t)col0 * N + row1] = __float2bfloat16(d2 * s1);
        if (col1 < T) Y[(size_t)col1 * N + row1] = __float2bfloat16(d3 * s1);
    }
}

// Split-K variant for shapes with smaller N (e.g. N <= 2048, K >= 2048) to saturate 82 SMs:
// 4 warps per block cooperate on 16 rows (each warp handles 1/4 of K), reducing via shared memory.
__global__ void dense_int8_bf16mma_splitk4_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int K, int N, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;  // 0..3 split-K slice
    const int r0 = blockIdx.x * 16;
    if (r0 >= N) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const uint4* wrow0 = (const uint4*)(Q + (size_t)(v0 ? row0 : 0) * K);
    const uint4* wrow1 = (const uint4*)(Q + (size_t)(v1 ? row1 : 0) * K);
    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(X + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kv64 = K >> 6;
    for (int c = wid; c < kv64; c += 4) {
        const int idx = c * 4 + t;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[0], p0[1]), i8_pair_to_bf16x2(p1[0], p1[1]),
            i8_pair_to_bf16x2(p0[2], p0[3]), i8_pair_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[4], p0[5]), i8_pair_to_bf16x2(p1[4], p1[5]),
            i8_pair_to_bf16x2(p0[6], p0[7]), i8_pair_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[8], p0[9]), i8_pair_to_bf16x2(p1[8], p1[9]),
            i8_pair_to_bf16x2(p0[10], p0[11]), i8_pair_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[12], p0[13]), i8_pair_to_bf16x2(p1[12], p1[13]),
            i8_pair_to_bf16x2(p0[14], p0[15]), i8_pair_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    __shared__ float smem[4][16][8];
    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    smem[wid][g][col0] = d0;
    smem[wid][g][col1] = d1;
    smem[wid][g + 8][col0] = d2;
    smem[wid][g + 8][col1] = d3;
    __syncthreads();

    if (wid == 0) {
        const float s0 = v0 ? __ldg(&S[row0]) : 0.0f;
        const float s1 = v1 ? __ldg(&S[row1]) : 0.0f;
        if (v0) {
            if (col0 < T) {
                float sum = smem[0][g][col0] + smem[1][g][col0] + smem[2][g][col0] + smem[3][g][col0];
                Y[(size_t)col0 * N + row0] = __float2bfloat16(sum * s0);
            }
            if (col1 < T) {
                float sum = smem[0][g][col1] + smem[1][g][col1] + smem[2][g][col1] + smem[3][g][col1];
                Y[(size_t)col1 * N + row0] = __float2bfloat16(sum * s0);
            }
        }
        if (v1) {
            if (col0 < T) {
                float sum = smem[0][g + 8][col0] + smem[1][g + 8][col0] + smem[2][g + 8][col0] + smem[3][g + 8][col0];
                Y[(size_t)col0 * N + row1] = __float2bfloat16(sum * s1);
            }
            if (col1 < T) {
                float sum = smem[0][g + 8][col1] + smem[1][g + 8][col1] + smem[2][g + 8][col1] + smem[3][g + 8][col1];
                Y[(size_t)col1 * N + row1] = __float2bfloat16(sum * s1);
            }
        }
    }
}

// 2-warp split-K (2 warps per 16 rows, 4 warps = 32 rows per block) for mid-sized N.
__global__ void dense_int8_bf16mma_splitk2_kernel(
    const int8_t* __restrict__ Q,
    const float* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int K, int N, int T)
{
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int rloc = wid >> 1;      // 0 or 1
    const int slice = wid & 1;      // 0 or 1
    const int r0 = (blockIdx.x * 2 + rloc) * 16;
    if (r0 >= N) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = r0 + g;
    const int row1 = r0 + g + 8;
    const bool v0 = row0 < N;
    const bool v1 = row1 < N;

    const uint4* wrow0 = (const uint4*)(Q + (size_t)(v0 ? row0 : 0) * K);
    const uint4* wrow1 = (const uint4*)(Q + (size_t)(v1 ? row1 : 0) * K);
    const bool vt = g < T;
    const uint4* xrow = (const uint4*)(X + (size_t)(vt ? g : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int kv64 = K >> 6;
    for (int c = slice; c < kv64; c += 2) {
        const int idx = c * 4 + t;
        const uint4 wq0 = v0 ? __ldg(&wrow0[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = v1 ? __ldg(&wrow1[idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x0 = vt ? __ldg(&xrow[2 * idx]) : make_uint4(0, 0, 0, 0);
        const uint4 x1 = vt ? __ldg(&xrow[2 * idx + 1]) : make_uint4(0, 0, 0, 0);
        const int8_t* p0 = (const int8_t*)&wq0;
        const int8_t* p1 = (const int8_t*)&wq1;
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[0], p0[1]), i8_pair_to_bf16x2(p1[0], p1[1]),
            i8_pair_to_bf16x2(p0[2], p0[3]), i8_pair_to_bf16x2(p1[2], p1[3]),
            x0.x, x0.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[4], p0[5]), i8_pair_to_bf16x2(p1[4], p1[5]),
            i8_pair_to_bf16x2(p0[6], p0[7]), i8_pair_to_bf16x2(p1[6], p1[7]),
            x0.z, x0.w);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[8], p0[9]), i8_pair_to_bf16x2(p1[8], p1[9]),
            i8_pair_to_bf16x2(p0[10], p0[11]), i8_pair_to_bf16x2(p1[10], p1[11]),
            x1.x, x1.y);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            i8_pair_to_bf16x2(p0[12], p0[13]), i8_pair_to_bf16x2(p1[12], p1[13]),
            i8_pair_to_bf16x2(p0[14], p0[15]), i8_pair_to_bf16x2(p1[14], p1[15]),
            x1.z, x1.w);
    }

    __shared__ float smem[2][16][8];
    const int col0 = 2 * t;
    const int col1 = 2 * t + 1;
    if (slice == 1) {
        smem[rloc][g][col0] = d0;
        smem[rloc][g][col1] = d1;
        smem[rloc][g + 8][col0] = d2;
        smem[rloc][g + 8][col1] = d3;
    }
    __syncthreads();
    if (slice == 0) {
        if (v0) {
            const float s0 = __ldg(&S[row0]);
            if (col0 < T) Y[(size_t)col0 * N + row0] = __float2bfloat16((d0 + smem[rloc][g][col0]) * s0);
            if (col1 < T) Y[(size_t)col1 * N + row0] = __float2bfloat16((d1 + smem[rloc][g][col1]) * s0);
        }
        if (v1) {
            const float s1 = __ldg(&S[row1]);
            if (col0 < T) Y[(size_t)col0 * N + row1] = __float2bfloat16((d2 + smem[rloc][g + 8][col0]) * s1);
            if (col1 < T) Y[(size_t)col1 * N + row1] = __float2bfloat16((d3 + smem[rloc][g + 8][col1]) * s1);
        }
    }
}

extern "C" void launch_dense_int8_bf16mma(
    const void* Q, const void* S, const void* X, void* Y,
    int K, int N, int T, int splitk, cudaStream_t stream)
{
    if (splitk == 4) {
        int blocks = (N + 15) / 16;
        dense_int8_bf16mma_splitk4_kernel<<<blocks, 128, 0, stream>>>(
            (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X,
            (__nv_bfloat16*)Y, K, N, T);
    } else if (splitk == 2) {
        int blocks = (N + 31) / 32;
        dense_int8_bf16mma_splitk2_kernel<<<blocks, 128, 0, stream>>>(
            (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X,
            (__nv_bfloat16*)Y, K, N, T);
    } else {
        const int warps = 4;
        int blocks = (N + warps * 16 - 1) / (warps * 16);
        dense_int8_bf16mma_kernel<8><<<blocks, warps * 32, 0, stream>>>(
            (const int8_t*)Q, (const float*)S, (const __nv_bfloat16*)X,
            (__nv_bfloat16*)Y, K, N, T);
    }
}

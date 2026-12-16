#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// STC2 bit-plane GEMV on binary tensor cores for additive four-level tables.
//
// The deployed table L(a, b) = 12 + 29 a + 60 b + 26 a b needs seven planes
// {a, b, ab, s, sa, sb, sab}. An additive table L = c0 + c1 a + c2 b has cross
// coefficient c3 = L00 - L10 - L01 + L11 = 0 (STCQuant.AdditiveLevels
// `cross_eq_zero_iff_additive`) and signed weight
//   (1 - 2 s)(c0 + c1 a + c2 b)
//     = c0 + c1 a + c2 b - 2 c0 s - 2 c1 (s AND a) - 2 c2 (s AND b)
// (STCQuant.AdditiveLevels `additive_dot_coeffs`). Both kernels below use the
// same controller-form plane decode (STCQuant.ControllerForm `ff_eq_fb`) as
// patches/stc2_bitplane_mma.cu and the same 35 B / 128-weight packing.
//
// Two additive tables were measured in benchmarks/bench_additive_levels.py:
//   LUT4 = (0, 49, 78, 127): c0 = 0, c1 = 49, c2 = 78. Four planes
//          {a, b, sa, sb}, coefficients {49, 78, -98, -156}, no constant term.
//   LUT5 = (1, 49, 79, 127): c0 = 1, c1 = 48, c2 = 78. Five planes
//          {a, b, s, sa, sb}, coefficients {48, 78, -2, -96, -156}, plus
//          c0 * sum(x).
// Both use absolute maximum 1.8525 * 0.96 = 1.7784 so the header scale multiplier
// is 1.7784 / 127. The integer block sums are exact; only fp32 accumulation
// differs from the integer oracle, as in the deployed kernel.
// ============================================================================

__device__ __forceinline__ void mma_and_popc(uint32_t a, uint32_t b, int& d0, int& d1) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(0), "r"(0));
}

__global__ void stc2_bitplane_additive4_kernel(
    const uint32_t* __restrict__ A_all, const uint32_t* __restrict__ U_all,
    const uint32_t* __restrict__ H_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const int* __restrict__ XS, const float* __restrict__ XSC,
    float* __restrict__ Y, int M, int KB, int expand)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;
    const int item = blockIdx.y;
    const int xrow = item / expand;
    const int off = OFF[EID[item]];
    const uint32_t* A_u32 = A_all + (size_t)off;
    const uint32_t* U_u32 = U_all + (size_t)off;
    const uint32_t* H_u32 = H_all + (size_t)(off >> 2);
    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
    const float* xsc = XSC + (size_t)xrow * KB;
    (void)XS;

    float acc = 0.0f;
    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t uw = __ldg(&U_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t hdr = __ldg(&H_u32[(size_t)kb * M + row]);
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const uint32_t up = __shfl_up_sync(0xffffffffu, uw, 1);
        const uint32_t prev = (q == 0) ? ((hdr >> 16) & 15u) << 28 : up;
        const uint32_t u1 = __funnelshift_l(prev, uw, 1);
        const uint32_t u2 = __funnelshift_l(prev, uw, 2);
        const uint32_t u3 = __funnelshift_l(prev, uw, 3);
        const uint32_t u4 = __funnelshift_l(prev, uw, 4);
        const uint32_t bw = aw ^ uw ^ u3 ^ u4;
        const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
        const uint32_t planes[4] = {aw, bw, sw & aw, sw & bw};
        const int coef[4] = {49, 78, -98, -156};
        int t = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int d0, d1;
            mma_and_popc(planes[p], xb, d0, d1);
            t += coef[p] * (w0 * d0 + w1 * d1);
        }
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        const float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.7784f / 127.0f);
        acc += w_sc * __ldg(&xsc[kb]) * (float)t;
    }
    if (q == 0) Y[(size_t)item * M + row] = acc;
}

__global__ void stc2_bitplane_additive5_kernel(
    const uint32_t* __restrict__ A_all, const uint32_t* __restrict__ U_all,
    const uint32_t* __restrict__ H_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const int* __restrict__ XS, const float* __restrict__ XSC,
    float* __restrict__ Y, int M, int KB, int expand)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int r0 = warp * 8;
    if (r0 >= M) return;
    const int item = blockIdx.y;
    const int xrow = item / expand;
    const int off = OFF[EID[item]];
    const uint32_t* A_u32 = A_all + (size_t)off;
    const uint32_t* U_u32 = U_all + (size_t)off;
    const uint32_t* H_u32 = H_all + (size_t)(off >> 2);
    const int q = lane & 3;
    const int row = r0 + (lane >> 2);
    const int w0 = 1 << (2 * q);
    const int w1 = (q == 3) ? -128 : (1 << (2 * q + 1));
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
    const int* xs = XS + (size_t)xrow * KB;
    const float* xsc = XSC + (size_t)xrow * KB;

    float acc = 0.0f;
    #pragma unroll 2
    for (int kb = 0; kb < KB; ++kb) {
        const uint32_t aw = __ldg(&A_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t uw = __ldg(&U_u32[((size_t)kb * 4 + q) * M + row]);
        const uint32_t hdr = __ldg(&H_u32[(size_t)kb * M + row]);
        const uint32_t xb = __ldg(&xp[(size_t)kb * 32]);
        const uint32_t up = __shfl_up_sync(0xffffffffu, uw, 1);
        const uint32_t prev = (q == 0) ? ((hdr >> 16) & 15u) << 28 : up;
        const uint32_t u1 = __funnelshift_l(prev, uw, 1);
        const uint32_t u2 = __funnelshift_l(prev, uw, 2);
        const uint32_t u3 = __funnelshift_l(prev, uw, 3);
        const uint32_t u4 = __funnelshift_l(prev, uw, 4);
        const uint32_t bw = aw ^ uw ^ u3 ^ u4;
        const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
        const uint32_t planes[5] = {aw, bw, sw, sw & aw, sw & bw};
        const int coef[5] = {48, 78, -2, -96, -156};
        int t = 0;
        #pragma unroll
        for (int p = 0; p < 5; ++p) {
            int d0, d1;
            mma_and_popc(planes[p], xb, d0, d1);
            t += coef[p] * (w0 * d0 + w1 * d1);
        }
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __ldg(&xs[kb]);
        const float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.7784f / 127.0f);
        acc += w_sc * __ldg(&xsc[kb]) * (float)t;
    }
    if (q == 0) Y[(size_t)item * M + row] = acc;
}

extern "C" void launch_stc2_bitplane_additive4(
    const void* A, const void* U, const void* H, const void* OFF,
    const void* EID, const void* XP, const void* XS, const void* XSC,
    void* Y, int M, int KB, int W, int expand, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    stc2_bitplane_additive4_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)U, (const uint32_t*)H, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand);
}

extern "C" void launch_stc2_bitplane_additive5(
    const void* A, const void* U, const void* H, const void* OFF,
    const void* EID, const void* XP, const void* XS, const void* XSC,
    void* Y, int M, int KB, int W, int expand, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    stc2_bitplane_additive5_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)U, (const uint32_t*)H, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand);
}

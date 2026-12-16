#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// STC2 signed-digit bit-plane GEMV on binary tensor cores (sm_80+
// `mma ... b1 ... xor.popc`).
//
// Weights use the v6 SWAR layout relabelled to controller form (A, U, H), so the
// sign and magnitude bits of each weight are
//   a_t = A_t,  b = a XOR u XOR u_{t-3} XOR u_{t-4},
//   s = a XOR u_{t-1} XOR u_{t-2} XOR u_{t-3}.
// With bipolar characters S = (-1)^s, A = (-1)^a, B = (-1)^b the STC2 weight
// satisfies (STCQuant.SignedDigitDot `two_mul_weight`)
//   2 w = 126 S - 42 SA - 73 SB + 13 SAB,
// where the four character planes P = {s, s^a, s^b, s^a^b} are binary words.
//
// Activations are odd 8-digit signed-digit integers
//   q = sum_{j=0..7} 2^j (-1)^(X_j)
// with sign-bit planes X_j stored in the same word layout as the int8 quantizer
// planes: XP[row, kb, 4*j + w] bit t is X_j[32*w + t]. The block dot product is
// exact (STCQuant.SignedDigitDot `signed_digit_dot_xorpopc`, k = 8):
//   sum_i w_i q_i = 12*128*255
//       - sum_{r=0..3} c_r sum_{j=0..7} 2^j popc(P_r XOR X_j),
// c = {126, -42, -73, 13}, with no activation-dependent correction plane.
// One m8n8k128 xor.popc multiply evaluates all 8 weight rows of a block against
// all 8 activation planes for one character plane, so 4 mma products per block
// replace the 7 and.popc products plus block-sum term of the int8 kernel.
// ============================================================================

__device__ __forceinline__ void mma_xor_popc(uint32_t a, uint32_t b, int& d0, int& d1) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(0), "r"(0));
}

__global__ void stc2_bitplane_xorpopc_kernel(
    const uint32_t* __restrict__ A_all, const uint32_t* __restrict__ U_all,
    const uint32_t* __restrict__ H_all, const int32_t* __restrict__ OFF,
    const int32_t* __restrict__ EID, const uint32_t* __restrict__ XP,
    const float* __restrict__ XSC, float* __restrict__ Y,
    int M, int KB, int expand)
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
    // Signed-digit activation plane weights 2^j for all j=0..7 (all positive).
    const int w0 = 1 << (2 * q);
    const int w1 = 1 << (2 * q + 1);
    const uint32_t* xp = XP + (size_t)xrow * KB * 32 + (lane >> 2) * 4 + q;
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
        const uint32_t planes[4] = {sw, sw ^ aw, sw ^ bw, sw ^ aw ^ bw};
        const int coef[4] = {126, -42, -73, 13};
        int wsum = 0;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int d0, d1;
            mma_xor_popc(planes[p], xb, d0, d1);
            wsum += coef[p] * (w0 * d0 + w1 * d1);
        }
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
        wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
        const int t = 391680 - wsum;
        const float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.8525f / 127.0f);
        acc += w_sc * __ldg(&xsc[kb]) * (float)t;
    }
    if (q == 0) Y[(size_t)item * M + row] = acc;
}

extern "C" void launch_stc2_bitplane_xorpopc(
    const void* A, const void* U, const void* H, const void* OFF,
    const void* EID, const void* XP, const void* XSC, void* Y,
    int M, int KB, int W, int expand, cudaStream_t stream)
{
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    stc2_bitplane_xorpopc_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)U, (const uint32_t*)H,
        (const int32_t*)OFF, (const int32_t*)EID, (const uint32_t*)XP,
        (const float*)XSC, (float*)Y, M, KB, expand);
}

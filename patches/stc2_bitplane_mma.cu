#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// STC2 bit-plane GEMV on binary tensor cores (sm_80+ `mma ... b1 ... and.popc`).
//
// Weights use the v6 SWAR layout with the B plane relabelled to the controller form
// (STCQuant.ControllerForm `ff_eq_fb`): stored planes A (a bits) and U (u bits), header
// H = fp16 scale | prev4 << 16. With sign bit s and magnitude bits a, b the weight is
//   (1 - 2 s) (12 + 29 a + 60 b + 26 a b),
// and an int8 activation is sum_k w_k x_k over its two's complement bit planes
// (w_k = 2^k, w_7 = -128). The block dot product is therefore (STCQuant.BitplaneDot
// `bitplane_dot`)
//   12 sum(x) + sum_p c_p sum_k w_k popc(P_p AND X_k)
// over the seven 0/1 planes P = {a, b, ab, s, sa, sb, sab} with
// c = {29, 60, 26, -24, -58, -120, -52}. One m8n8k128 and.popc multiply gives all
// 8 rows x 8 activation planes of one weight plane for a 128-weight block.
//
// Activation planes XP[row][kb][4 k + w] (bit t = bit k of x[32 w + t]), block sums XS and
// scales XSC come from the fused Triton RHT quantizer (`rotate128_quantize_int8(...,
// planes=True)`). The integer block sums are exact; the float result is
// sum_kb w_sc x_sc T_kb.
// ============================================================================

__device__ __forceinline__ void mma_and_popc(uint32_t a, uint32_t b, int& d0, int& d1) {
    asm volatile(
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(0), "r"(0));
}

// Controller form (STCQuant.ControllerForm `ff_eq_fb`): plane U replaces B, with
// u_t = parity(s_{t+1} AND 0b1010). With Ue = (U << 4) | prev4 (prev4 bit i = u_{t0-4+i}):
//   tau = u_t ^ u_{t-3} ^ u_{t-4},  b = a ^ tau,  sign = (u_{t-1} ^ u_{t-2} ^ u_{t-3}) ^ a.
// prev4 is header bits 16..19 for the first word, else the top 4 bits of the row's previous
// word. No tables, no serial chain.
__global__ void stc2_bitplane_u_kernel(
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
        // Ue >> k, low 32 bits, is u_{t+4-k}: funnel the previous word's top bits in.
        const uint32_t u1 = __funnelshift_l(prev, uw, 1);   // u_{t-1}
        const uint32_t u2 = __funnelshift_l(prev, uw, 2);   // u_{t-2}
        const uint32_t u3 = __funnelshift_l(prev, uw, 3);   // u_{t-3}
        const uint32_t u4 = __funnelshift_l(prev, uw, 4);   // u_{t-4}
        const uint32_t bw = aw ^ uw ^ u3 ^ u4;
        const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
        const uint32_t ab = aw & bw;
        const uint32_t planes[7] = {aw, bw, ab, sw, sw & aw, sw & bw, sw & ab};
        const int coef[7] = {29, 60, 26, -24, -58, -120, -52};
        int t = 0;
        #pragma unroll
        for (int p = 0; p < 7; ++p) {
            int d0, d1;
            mma_and_popc(planes[p], xb, d0, d1);
            t += coef[p] * (w0 * d0 + w1 * d1);
        }
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += 12 * __ldg(&xs[kb]);
        const float w_sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu))) * (1.8525f / 127.0f);
        acc += w_sc * __ldg(&xsc[kb]) * (float)t;
    }
    if (q == 0) Y[(size_t)item * M + row] = acc;
}

extern "C" void launch_stc2_bitplane_u(const void* A, const void* U, const void* H, const void* OFF,
                                       const void* EID, const void* XP, const void* XS, const void* XSC,
                                       void* Y, int M, int KB, int W, int expand,
                                       cudaStream_t stream) {
    const int warps_per_cta = 4;
    dim3 grid((M / 8 + warps_per_cta - 1) / warps_per_cta, W);
    stc2_bitplane_u_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        (const uint32_t*)A, (const uint32_t*)U, (const uint32_t*)H, (const int32_t*)OFF,
        (const int32_t*)EID, (const uint32_t*)XP, (const int*)XS, (const float*)XSC,
        (float*)Y, M, KB, expand);
}

// In-place (a, b) -> (a, u) relabelling of a stacked v6 layout (E, KB, 4, M) / (E, KB, M):
// B becomes U, header bits 16..19 become the natural-order start window (prev4).
__constant__ uint8_t c_prev4[16] = {0, 5, 11, 14, 6, 3, 13, 8, 12, 9, 7, 2, 10, 15, 1, 4};

__global__ void repack_u_kernel(const uint32_t* __restrict__ A, uint32_t* __restrict__ B,
                                uint32_t* __restrict__ H, long long n, int KB, int M) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = (int)(i % M);
    const long long ek = i / M;                 // e * KB + kb
    const size_t base = (size_t)ek * 4 * M + row;
    const uint32_t h = H[i];
    uint32_t s = (h >> 16) & 15u;
    const uint32_t p4 = c_prev4[s];
    for (int q = 0; q < 4; ++q) {
        const uint32_t tw = A[base + (size_t)q * M] ^ B[base + (size_t)q * M];
        uint32_t word = 0;
        for (int j = 0; j < 32; ++j) {
            s = (s >> 1) ^ ((s & 1u) ? 12u : 0u) ^ (((tw >> j) & 1u) ? 7u : 0u);
            word |= (((s >> 1) ^ (s >> 3)) & 1u) << j;
        }
        B[base + (size_t)q * M] = word;
    }
    H[i] = (h & ~(15u << 16)) | (p4 << 16);
}

extern "C" void launch_repack_u(const void* A, void* B, void* H, int E, int KB, int M,
                                cudaStream_t stream) {
    const long long n = (long long)E * KB * M;
    repack_u_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
        (const uint32_t*)A, (uint32_t*)B, (uint32_t*)H, n, KB, M);
}

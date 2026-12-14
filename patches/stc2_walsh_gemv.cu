#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__constant__ uint16_t c_hom_s8[16];
__constant__ uint16_t c_hom_t8[256];
__constant__ float    c_mags[4];
__constant__ float    c_walsh[4]; // exact Walsh-Hadamard coefficients [c0, c1, c2, c3] for c_mags[0..3]

extern "C" void stc2_init_tables(const uint16_t * h_s8, const uint16_t * h_t8, const float * h_mags) {
    cudaMemcpyToSymbol(c_hom_s8, h_s8, 16 * sizeof(uint16_t));
    cudaMemcpyToSymbol(c_hom_t8, h_t8, 256 * sizeof(uint16_t));
    cudaMemcpyToSymbol(c_mags, h_mags, 4 * sizeof(float));
    // Exact 4-point Walsh-Hadamard transform of [m0, m1, m2, m3] where
    // a = (bit0 == 0) ? +1 : -1, b = (bit1 == 0) ? +1 : -1:
    //   m(a,b) = c0 + c1*a + c2*b + c3*(a*b)
    //   m0 = m(+1,+1), m1 = m(-1,+1), m2 = m(+1,-1), m3 = m(-1,-1)
    float w[4];
    w[0] = 0.25f * ( h_mags[0] + h_mags[1] + h_mags[2] + h_mags[3]);
    w[1] = 0.25f * ( h_mags[0] - h_mags[1] + h_mags[2] - h_mags[3]);
    w[2] = 0.25f * ( h_mags[0] + h_mags[1] - h_mags[2] - h_mags[3]);
    w[3] = 0.25f * ( h_mags[0] - h_mags[1] - h_mags[2] + h_mags[3]);
    cudaMemcpyToSymbol(c_walsh, w, 4 * sizeof(float));
}

// ============================================================================
// 1. Native CUDA q4_0 GEMV (4.50 bpw baseline, 1 warp = 1 row)
// ============================================================================
__global__ void q4_0_gemv_cuda_kernel(
    const uint4 * __restrict__ Q_u128,
    const half  * __restrict__ S_f16,
    const half  * __restrict__ X_f16,
    half        * __restrict__ Y_f16,
    int M, int K_blk32
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= M) return;
    int lane = threadIdx.x;
    float acc = 0.0f;
    const uint4 * q_row = Q_u128 + (size_t)row * K_blk32;
    const half  * s_row = S_f16  + (size_t)row * K_blk32;

    for (int kb = lane; kb < K_blk32; kb += 32) {
        uint4 qv = __ldg(&q_row[kb]);
        float sc = __half2float(__ldg(&s_row[kb]));
        const half2 * x2 = reinterpret_cast<const half2 *>(X_f16 + kb * 32);
        uint32_t words[4] = { qv.x, qv.y, qv.z, qv.w };
        float blk = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wd = words[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t byte = (wd >> (b * 8)) & 0xFFu;
                float lo = (float)((int)(byte & 0xFu) - 8);
                float hi = (float)((int)(byte >> 4) - 8);
                float2 xv = __half22float2(__ldg(&x2[w * 4 + b]));
                blk = fmaf(lo, xv.x, blk);
                blk = fmaf(hi, xv.y, blk);
            }
        }
        acc = fmaf(blk, sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) Y_f16[row] = __float2half(acc);
}

// ============================================================================
// 2. 100% Coalesced STC2-ALU GEMV (Layout: W_u32 (K_blk128, 8, M), HDR_u32 (K_blk128, M))
//    1 thread = 1 output row -> 32 adjacent lanes read 32 contiguous uint32s = 128-byte
//    perfectly coalesced HBM cache-line transactions! Plus split-K across blocks via atomicAdd
//    when M is small (e.g., k/v_proj M=1024, down_proj M=2560)!
// ============================================================================
__global__ void stc2_coalesced_gemv_kernel(
    const uint32_t * __restrict__ W_u32,    // (K_blk128, 8, M) coalesced along M!
    const uint32_t * __restrict__ HDR_u32,  // (K_blk128, M)    coalesced along M!
    const half     * __restrict__ X_f16,    // (K,)
    float          * __restrict__ Y_f32,    // (M,) zeroed before launch if split_k > 1
    int M, int K_blk128, int split_k
) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float    s_x[128];

    int tid = threadIdx.x; // 0..127 (128 rows per block!)
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int sk = blockIdx.y;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    const float m_0 = c_mags[0], m_1 = c_mags[1], m_2 = c_mags[2], m_3 = c_mags[3];
    float acc = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        // Cooperatively load 128 floats of X into shared memory (1 load per thread!)
        s_x[tid] = __half2float(__ldg(&X_f16[kb * 128 + tid]));
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&HDR_u32[(size_t)kb * M + row]);
            float sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu)));
            int st = (int)((hdr >> 16) & 15u);
            const uint32_t * w_blk = W_u32 + ((size_t)kb * 8) * M + row;
            float blk = 0.0f;

            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t wd = __ldg(&w_blk[(size_t)w * M]);
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    uint32_t h16 = (wd >> (half_i * 16)) & 0xFFFFu;
                    uint32_t p_word =
                        (h16 & 1u)
                        | ((h16 >> 1) & 2u)
                        | ((h16 >> 2) & 4u)
                        | ((h16 >> 3) & 8u)
                        | ((h16 >> 4) & 16u)
                        | ((h16 >> 5) & 32u)
                        | ((h16 >> 6) & 64u)
                        | ((h16 >> 7) & 128u);

                    // Repo convention (`_build_hom8_tables` / Triton decode):
                    // tau8 = Gray bits (bit0 XOR bit1); comb low byte = next state,
                    // high byte = ym sign bits; neg mask = ym XOR bit0 plane.
                    uint32_t b8 =
                        ((h16 >> 1) & 1u) | ((h16 >> 2) & 2u) | ((h16 >> 3) & 4u) | ((h16 >> 4) & 8u)
                        | ((h16 >> 5) & 16u) | ((h16 >> 6) & 32u) | ((h16 >> 7) & 64u) | ((h16 >> 8) & 128u);
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[p_word ^ b8]);
                    st = (int)(comb & 255u);
                    uint32_t smask = (comb >> 8) ^ p_word;
                    int xb = w * 16 + half_i * 8;

                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t cj = (h16 >> (2 * j)) & 3u;
                        float fv = (cj < 2u) ? ((cj == 0u) ? m_0 : m_1) : ((cj == 2u) ? m_2 : m_3);
                        if ((smask >> j) & 1u) fv = -fv;
                        blk = fmaf(fv, s_x[xb + j], blk);
                    }
                }
            }
            acc = fmaf(blk, sc, acc);
        }
        __syncthreads();
    }

    if (row < M) {
        if (split_k == 1) Y_f32[row] = acc;
        else atomicAdd(&Y_f32[row], acc);
    }
}

// ============================================================================
// 3. Exact 4-Plane Walsh Precomputed Activation-Sum LUT GEMV (ZERO float multiplies
//    in the inner weight loop! T-MAC style: precomputes all 16 signed sums of 4
//    consecutive x values once per block into s_xlut[32][16] = 2 KB shared mem!)
// ============================================================================
__global__ void stc2_walsh_lut_gemv_kernel(
    const uint32_t * __restrict__ W_u32,    // (K_blk128, 8, M) coalesced
    const uint32_t * __restrict__ HDR_u32,  // (K_blk128, M)    coalesced
    const half     * __restrict__ X_f16,    // (K,)
    float          * __restrict__ Y_f32,    // (M,)
    int M, int K_blk128, int split_k
) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float    s_xlut[32][16]; // 32 groups of 4 x values x 16 signed sums = 2 KB!

    int tid = threadIdx.x; // 0..127
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int sk = blockIdx.y;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    const float c0 = c_walsh[0], c1 = c_walsh[1], c2 = c_walsh[2], c3 = c_walsh[3];
    float acc = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        // Cooperatively build 32 x 16 = 512 LUT entries across 128 threads (4 entries/thread!)
        // Convention: bit j == 0 => +x_j, bit j == 1 => -x_j
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 128; // 0..511
            int g = idx >> 4;        // 0..31 (group of 4 coords)
            int mask = idx & 15;     // 0..15 (4 sign bits)
            float x0 = __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 0]));
            float x1 = __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 1]));
            float x2 = __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 2]));
            float x3 = __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 3]));
            float s = ((mask & 1) ? -x0 : x0)
                    + ((mask & 2) ? -x1 : x1)
                    + ((mask & 4) ? -x2 : x2)
                    + ((mask & 8) ? -x3 : x3);
            s_xlut[g][mask] = s;
        }
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&HDR_u32[(size_t)kb * M + row]);
            float sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu)));
            int st = (int)((hdr >> 16) & 15u);
            const uint32_t * w_blk = W_u32 + ((size_t)kb * 8) * M + row;

            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t wd = __ldg(&w_blk[(size_t)w * M]);
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    uint32_t h16 = (wd >> (half_i * 16)) & 0xFFFFu;
                    // Bit 0 of each 2-bit mag (a_bits: 0=>+1, 1=>-1)
                    uint32_t a8 =
                        (h16 & 1u) | ((h16 >> 1) & 2u) | ((h16 >> 2) & 4u) | ((h16 >> 3) & 8u)
                        | ((h16 >> 4) & 16u) | ((h16 >> 5) & 32u) | ((h16 >> 6) & 64u) | ((h16 >> 7) & 128u);
                    // Bit 1 of each 2-bit mag (b_bits: 0=>+1, 1=>-1)
                    uint32_t b8 =
                        ((h16 >> 1) & 1u) | ((h16 >> 2) & 2u) | ((h16 >> 3) & 4u) | ((h16 >> 4) & 8u)
                        | ((h16 >> 5) & 16u) | ((h16 >> 6) & 32u) | ((h16 >> 7) & 64u) | ((h16 >> 8) & 128u);

                    // Repo convention: tau8 = a8 XOR b8; next state = comb low byte;
                    // neg mask s8 = ym (comb high byte) XOR a8 (see walsh plane derivation).
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[a8 ^ b8]);
                    st = (int)(comb & 255u);
                    uint32_t s8 = (comb >> 8) ^ a8;

                    // 4 binary sign planes (computed in 3 XORs, ZERO multiplies!):
                    uint32_t pl0 = s8;
                    uint32_t pl1 = s8 ^ a8;
                    uint32_t pl2 = s8 ^ b8;
                    uint32_t pl3 = pl1 ^ b8;

                    int g0 = w * 4 + half_i * 2;
                    int g1 = g0 + 1;
                    // PURE ADDITIONS + SHARED LUT LOADS — ZERO MULTIPLICATIONS!
                    p0 += s_xlut[g0][pl0 & 15u] + s_xlut[g1][pl0 >> 4];
                    p1 += s_xlut[g0][pl1 & 15u] + s_xlut[g1][pl1 >> 4];
                    p2 += s_xlut[g0][pl2 & 15u] + s_xlut[g1][pl2 >> 4];
                    p3 += s_xlut[g0][pl3 & 15u] + s_xlut[g1][pl3 >> 4];
                }
            }
            float blk = c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3;
            acc = fmaf(blk, sc, acc);
        }
        __syncthreads();
    }

    if (row < M) {
        if (split_k == 1) Y_f32[row] = acc;
        else atomicAdd(&Y_f32[row], acc);
    }
}

extern "C" void launch_q4_0_gemv(const void * Q_u128, const void * S_f16, const void * X_f16, void * Y_f16, int M, int K_blk32) {
    dim3 block(32, 4);
    dim3 grid((M + 3) / 4);
    q4_0_gemv_cuda_kernel<<<grid, block>>>((const uint4 *)Q_u128, (const half *)S_f16, (const half *)X_f16, (half *)Y_f16, M, K_blk32);
}

extern "C" void launch_stc2_coalesced(const void * W_u32, const void * HDR_u32, const void * X_f16, void * Y_f32, int M, int K_blk128, int split_k) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, split_k);
    stc2_coalesced_gemv_kernel<<<grid, block>>>((const uint32_t *)W_u32, (const uint32_t *)HDR_u32, (const half *)X_f16, (float *)Y_f32, M, K_blk128, split_k);
}

extern "C" void launch_stc2_walsh_lut(const void * W_u32, const void * HDR_u32, const void * X_f16, void * Y_f32, int M, int K_blk128, int split_k) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, split_k);
    stc2_walsh_lut_gemv_kernel<<<grid, block>>>((const uint32_t *)W_u32, (const uint32_t *)HDR_u32, (const half *)X_f16, (float *)Y_f32, M, K_blk128, split_k);
}

// ============================================================================
// 4. Walsh-LUT GEMV with in-kernel block-128 RHT activation staging.
//    Folds the 2-stage randomized Hadamard transform (H S2 H S1, orthonormal,
//    decreasing-stride FWHT stages with 1/sqrt(128) after each stage, matching
//    `fused_orthonormal_triton`) into the LUT build, eliminating the separate
//    per-linear Triton transform launch on the batch-1 decode path.
//    Certified by `orthogonal_dot_invariance` (STCQuant/EnergyFlowMorphisms).
// ============================================================================
__global__ void stc2_walsh_lut_rht_gemv_kernel(
    const uint32_t * __restrict__ W_u32,
    const uint32_t * __restrict__ HDR_u32,
    const half     * __restrict__ X_f16,
    const float    * __restrict__ S1,
    const float    * __restrict__ S2,
    float          * __restrict__ Y_f32,
    int M, int K_blk128, int split_k
) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float    s_xlut[32][16];
    __shared__ float    s_xr[128];

    int tid = threadIdx.x;
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int sk = blockIdx.y;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    const float c0 = c_walsh[0], c1 = c_walsh[1], c2 = c_walsh[2], c3 = c_walsh[3];
    const float inv_sqrt128 = 0.08838834764831845f; // 1/sqrt(128)
    float acc = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        // --- In-kernel 2-stage RHT on this 128-block of activations ---
        s_xr[tid] = __half2float(__ldg(&X_f16[kb * 128 + tid]));
        s_xr[tid] *= __ldg(&S1[tid]);
        __syncthreads();
        #pragma unroll
        for (int stride = 64; stride >= 1; stride >>= 1) {
            if ((tid & stride) == 0) {
                float u = s_xr[tid];
                float v = s_xr[tid + stride];
                s_xr[tid] = u + v;
                s_xr[tid + stride] = u - v;
            }
            __syncthreads();
        }
        s_xr[tid] *= inv_sqrt128;
        s_xr[tid] *= __ldg(&S2[tid]);
        __syncthreads();
        #pragma unroll
        for (int stride = 64; stride >= 1; stride >>= 1) {
            if ((tid & stride) == 0) {
                float u = s_xr[tid];
                float v = s_xr[tid + stride];
                s_xr[tid] = u + v;
                s_xr[tid + stride] = u - v;
            }
            __syncthreads();
        }
        s_xr[tid] *= inv_sqrt128;
        __syncthreads();

        // --- Walsh LUT from rotated activations in shared memory ---
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 128;
            int g = idx >> 4;
            int mask = idx & 15;
            float x0 = s_xr[g * 4 + 0];
            float x1 = s_xr[g * 4 + 1];
            float x2 = s_xr[g * 4 + 2];
            float x3 = s_xr[g * 4 + 3];
            float s = ((mask & 1) ? -x0 : x0)
                    + ((mask & 2) ? -x1 : x1)
                    + ((mask & 4) ? -x2 : x2)
                    + ((mask & 8) ? -x3 : x3);
            s_xlut[g][mask] = s;
        }
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&HDR_u32[(size_t)kb * M + row]);
            float sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu)));
            int st = (int)((hdr >> 16) & 15u);
            const uint32_t * w_blk = W_u32 + ((size_t)kb * 8) * M + row;

            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t wd = __ldg(&w_blk[(size_t)w * M]);
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    uint32_t h16 = (wd >> (half_i * 16)) & 0xFFFFu;
                    uint32_t a8 =
                        (h16 & 1u) | ((h16 >> 1) & 2u) | ((h16 >> 2) & 4u) | ((h16 >> 3) & 8u)
                        | ((h16 >> 4) & 16u) | ((h16 >> 5) & 32u) | ((h16 >> 6) & 64u) | ((h16 >> 7) & 128u);
                    uint32_t b8 =
                        ((h16 >> 1) & 1u) | ((h16 >> 2) & 2u) | ((h16 >> 3) & 4u) | ((h16 >> 4) & 8u)
                        | ((h16 >> 5) & 16u) | ((h16 >> 6) & 32u) | ((h16 >> 7) & 64u) | ((h16 >> 8) & 128u);
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[a8 ^ b8]);
                    st = (int)(comb & 255u);
                    uint32_t s8 = (comb >> 8) ^ a8;

                    uint32_t pl0 = s8;
                    uint32_t pl1 = s8 ^ a8;
                    uint32_t pl2 = s8 ^ b8;
                    uint32_t pl3 = pl1 ^ b8;

                    int g0 = w * 4 + half_i * 2;
                    int g1 = g0 + 1;
                    p0 += s_xlut[g0][pl0 & 15u] + s_xlut[g1][pl0 >> 4];
                    p1 += s_xlut[g0][pl1 & 15u] + s_xlut[g1][pl1 >> 4];
                    p2 += s_xlut[g0][pl2 & 15u] + s_xlut[g1][pl2 >> 4];
                    p3 += s_xlut[g0][pl3 & 15u] + s_xlut[g1][pl3 >> 4];
                }
            }
            float blk = c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3;
            acc = fmaf(blk, sc, acc);
        }
        __syncthreads();
    }

    if (row < M) {
        if (split_k == 1) Y_f32[row] = acc;
        else atomicAdd(&Y_f32[row], acc);
    }
}

// ============================================================================
// 5. Row-Batched Walsh-LUT GEMM (prefill / batched decode).
//    Block = 128 output rows x BLOCK_S activation rows. Each packed weight word
//    is decoded once (Gray tau8 + F2-superposition sign planes) and applied to
//    BLOCK_S shared-memory Walsh LUTs (one per activation row), so packed
//    weights are streamed once per column-tile instead of once per row.
//    Correctness: `walsh_batched_gemm_eq` + `dot_sum_split` (split-K over
//    K-blocks). Traffic dominance: `packed_traffic_dominance` +
//    `weight_reuse_traffic_dominance` (STCQuant/EnergyFlowMorphisms Sec. 8).
//    X_f16 is (S, K) row-major, already in the block-128 RHT basis.
//    Y_f32 is (S, M) row-major, zeroed by the launcher when split_k > 1.
// ============================================================================
__global__ void stc2_walsh_lut_batched_kernel(
    const uint32_t * __restrict__ W_u32,
    const uint32_t * __restrict__ HDR_u32,
    const half     * __restrict__ X_f16,
    float          * __restrict__ Y_f32,
    int M, int K_blk128, int split_k, int S
) {
    const int BLOCK_S = 8;
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float    s_xlut[8][32][16];

    int tid = threadIdx.x;
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int col_tile = blockIdx.y / split_k;
    int sk = blockIdx.y % split_k;
    int s0 = col_tile * BLOCK_S;
    int s_count = min(BLOCK_S, S - s0);
    int K = K_blk128 * 128;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    const float c0 = c_walsh[0], c1 = c_walsh[1], c2 = c_walsh[2], c3 = c_walsh[3];
    float acc[8];
    #pragma unroll
    for (int c = 0; c < BLOCK_S; ++c) acc[c] = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        // Cooperatively build BLOCK_S x 32 x 16 LUT entries (4096 total).
        for (int idx = tid; idx < BLOCK_S * 512; idx += 128) {
            int c = idx >> 9;
            int rem = idx & 511;
            int g = rem >> 4;
            int mask = rem & 15;
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (c < s_count) {
                const half * xp = X_f16 + (size_t)(s0 + c) * K + kb * 128 + g * 4;
                x0 = __half2float(__ldg(xp + 0));
                x1 = __half2float(__ldg(xp + 1));
                x2 = __half2float(__ldg(xp + 2));
                x3 = __half2float(__ldg(xp + 3));
            }
            s_xlut[c][g][mask] = ((mask & 1) ? -x0 : x0)
                               + ((mask & 2) ? -x1 : x1)
                               + ((mask & 4) ? -x2 : x2)
                               + ((mask & 8) ? -x3 : x3);
        }
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&HDR_u32[(size_t)kb * M + row]);
            float sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu)));
            int st = (int)((hdr >> 16) & 15u);
            const uint32_t * w_blk = W_u32 + ((size_t)kb * 8) * M + row;

            float p[8][4];
            #pragma unroll
            for (int c = 0; c < BLOCK_S; ++c)
                #pragma unroll
                for (int q = 0; q < 4; ++q) p[c][q] = 0.0f;

            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t wd = __ldg(&w_blk[(size_t)w * M]);
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    uint32_t h16 = (wd >> (half_i * 16)) & 0xFFFFu;
                    uint32_t a8 =
                        (h16 & 1u) | ((h16 >> 1) & 2u) | ((h16 >> 2) & 4u) | ((h16 >> 3) & 8u)
                        | ((h16 >> 4) & 16u) | ((h16 >> 5) & 32u) | ((h16 >> 6) & 64u) | ((h16 >> 7) & 128u);
                    uint32_t b8 =
                        ((h16 >> 1) & 1u) | ((h16 >> 2) & 2u) | ((h16 >> 3) & 4u) | ((h16 >> 4) & 8u)
                        | ((h16 >> 5) & 16u) | ((h16 >> 6) & 32u) | ((h16 >> 7) & 64u) | ((h16 >> 8) & 128u);
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[a8 ^ b8]);
                    st = (int)(comb & 255u);
                    uint32_t s8 = (comb >> 8) ^ a8;

                    uint32_t pl0 = s8;
                    uint32_t pl1 = s8 ^ a8;
                    uint32_t pl2 = s8 ^ b8;
                    uint32_t pl3 = pl1 ^ b8;

                    int g0 = w * 4 + half_i * 2;
                    int g1 = g0 + 1;
                    #pragma unroll
                    for (int c = 0; c < BLOCK_S; ++c) {
                        p[c][0] += s_xlut[c][g0][pl0 & 15u] + s_xlut[c][g1][pl0 >> 4];
                        p[c][1] += s_xlut[c][g0][pl1 & 15u] + s_xlut[c][g1][pl1 >> 4];
                        p[c][2] += s_xlut[c][g0][pl2 & 15u] + s_xlut[c][g1][pl2 >> 4];
                        p[c][3] += s_xlut[c][g0][pl3 & 15u] + s_xlut[c][g1][pl3 >> 4];
                    }
                }
            }
            #pragma unroll
            for (int c = 0; c < BLOCK_S; ++c) {
                float blk = c0 * p[c][0] + c1 * p[c][1] + c2 * p[c][2] + c3 * p[c][3];
                acc[c] = fmaf(blk, sc, acc[c]);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        for (int c = 0; c < s_count; ++c) {
            float * yp = Y_f32 + (size_t)(s0 + c) * M + row;
            if (split_k == 1) *yp = acc[c];
            else atomicAdd(yp, acc[c]);
        }
    }
}

extern "C" void launch_stc2_walsh_lut_batched(
    const void * W_u32, const void * HDR_u32, const void * X_f16, void * Y_f32,
    int M, int K_blk128, int split_k, int S) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)S * M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, ((S + 7) / 8) * split_k);
    stc2_walsh_lut_batched_kernel<<<grid, block>>>(
        (const uint32_t *)W_u32, (const uint32_t *)HDR_u32, (const half *)X_f16,
        (float *)Y_f32, M, K_blk128, split_k, S);
}

// ============================================================================
// 6. Walsh-LUT GEMV, plane-SoA layout v2 (hyper-optimized decode kernel).
//    Same 36 B / 128 weights as v1, but bit0/bit1 mag planes are stored as
//    bytes (A_u32/B_u32: (K_blk128, 4, M) each, byte = 8 weights' bit plane),
//    eliminating the per-word bit-gather ALU (a8/b8 extraction) entirely:
//    tau8, sign planes, and LUT indices are byte ops. Target: bandwidth-bound
//    decode (v1 measured ~176 GB/s effective vs ~900 GB/s HBM peak).
//    X_f16 is in the block-128 RHT basis (same contract as the v1 kernels).
// ============================================================================
template<bool FOLD_RHT>
__global__ void stc2_walsh_lut_v2_kernel(
    const uint32_t * __restrict__ A_u32,
    const uint32_t * __restrict__ B_u32,
    const uint32_t * __restrict__ HDR_u32,
    const half     * __restrict__ X_f16,
    const float    * __restrict__ S1,
    const float    * __restrict__ S2,
    float          * __restrict__ Y_f32,
    int M, int K_blk128, int split_k
) {
    __shared__ uint16_t s_hom_s8[16];
    __shared__ uint16_t s_hom_t8[256];
    __shared__ float    s_xlut[32][16];
    __shared__ float    s_xr[128];

    int tid = threadIdx.x;
    if (tid < 16) s_hom_s8[tid] = c_hom_s8[tid];
    s_hom_t8[tid]       = c_hom_t8[tid];
    s_hom_t8[tid + 128] = c_hom_t8[tid + 128];

    int row = blockIdx.x * 128 + tid;
    int sk = blockIdx.y;
    int kb_start = (sk * K_blk128) / split_k;
    int kb_end   = ((sk + 1) * K_blk128) / split_k;

    const float c0 = c_walsh[0], c1 = c_walsh[1], c2 = c_walsh[2], c3 = c_walsh[3];
    float acc = 0.0f;

    for (int kb = kb_start; kb < kb_end; ++kb) {
        if constexpr (FOLD_RHT) {
            const float inv_sqrt128 = 0.08838834764831845f;
            s_xr[tid] = __half2float(__ldg(&X_f16[kb * 128 + tid]));
            s_xr[tid] *= __ldg(&S1[tid]);
            __syncthreads();
            #pragma unroll
            for (int stride = 64; stride >= 1; stride >>= 1) {
                if ((tid & stride) == 0) {
                    float u = s_xr[tid];
                    float v = s_xr[tid + stride];
                    s_xr[tid] = u + v;
                    s_xr[tid + stride] = u - v;
                }
                __syncthreads();
            }
            s_xr[tid] *= inv_sqrt128;
            s_xr[tid] *= __ldg(&S2[tid]);
            __syncthreads();
            #pragma unroll
            for (int stride = 64; stride >= 1; stride >>= 1) {
                if ((tid & stride) == 0) {
                    float u = s_xr[tid];
                    float v = s_xr[tid + stride];
                    s_xr[tid] = u + v;
                    s_xr[tid + stride] = u - v;
                }
                __syncthreads();
            }
            s_xr[tid] *= inv_sqrt128;
            __syncthreads();
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int idx = tid + u * 128;
            int g = idx >> 4;
            int mask = idx & 15;
            float x0 = FOLD_RHT ? s_xr[g * 4 + 0] : __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 0]));
            float x1 = FOLD_RHT ? s_xr[g * 4 + 1] : __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 1]));
            float x2 = FOLD_RHT ? s_xr[g * 4 + 2] : __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 2]));
            float x3 = FOLD_RHT ? s_xr[g * 4 + 3] : __half2float(__ldg(&X_f16[kb * 128 + g * 4 + 3]));
            float s = ((mask & 1) ? -x0 : x0)
                    + ((mask & 2) ? -x1 : x1)
                    + ((mask & 4) ? -x2 : x2)
                    + ((mask & 8) ? -x3 : x3);
            s_xlut[g][mask] = s;
        }
        __syncthreads();

        if (row < M) {
            uint32_t hdr = __ldg(&HDR_u32[(size_t)kb * M + row]);
            float sc = __half2float(__ushort_as_half((uint16_t)(hdr & 0xFFFFu)));
            int st = (int)((hdr >> 16) & 15u);
            const uint32_t * a_blk = A_u32 + ((size_t)kb * 4) * M + row;
            const uint32_t * b_blk = B_u32 + ((size_t)kb * 4) * M + row;

            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t aw = __ldg(&a_blk[(size_t)sub * M]);
                uint32_t bw = __ldg(&b_blk[(size_t)sub * M]);
                #pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint32_t a8 = (aw >> (chunk * 8)) & 0xFFu;
                    uint32_t b8 = (bw >> (chunk * 8)) & 0xFFu;
                    uint32_t comb = (uint32_t)(s_hom_s8[st] ^ s_hom_t8[a8 ^ b8]);
                    st = (int)(comb & 255u);
                    uint32_t s8 = (comb >> 8) ^ a8;

                    uint32_t pl0 = s8;
                    uint32_t pl1 = s8 ^ a8;
                    uint32_t pl2 = s8 ^ b8;
                    uint32_t pl3 = pl1 ^ b8;

                    int g0 = sub * 8 + chunk * 2;
                    int g1 = g0 + 1;
                    p0 += s_xlut[g0][pl0 & 15u] + s_xlut[g1][pl0 >> 4];
                    p1 += s_xlut[g0][pl1 & 15u] + s_xlut[g1][pl1 >> 4];
                    p2 += s_xlut[g0][pl2 & 15u] + s_xlut[g1][pl2 >> 4];
                    p3 += s_xlut[g0][pl3 & 15u] + s_xlut[g1][pl3 >> 4];
                }
            }
            float blk = c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3;
            acc = fmaf(blk, sc, acc);
        }
        __syncthreads();
    }

    if (row < M) {
        if (split_k == 1) Y_f32[row] = acc;
        else atomicAdd(&Y_f32[row], acc);
    }
}

extern "C" void launch_stc2_walsh_v2(
    const void * A_u32, const void * B_u32, const void * HDR_u32,
    const void * X_f16, void * Y_f32, int M, int K_blk128, int split_k) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, split_k);
    stc2_walsh_lut_v2_kernel<false><<<grid, block>>>(
        (const uint32_t *)A_u32, (const uint32_t *)B_u32, (const uint32_t *)HDR_u32,
        (const half *)X_f16, nullptr, nullptr, (float *)Y_f32, M, K_blk128, split_k);
}

extern "C" void launch_stc2_walsh_v2_rht(
    const void * A_u32, const void * B_u32, const void * HDR_u32,
    const void * X_f16, const void * S1, const void * S2, void * Y_f32,
    int M, int K_blk128, int split_k) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, split_k);
    stc2_walsh_lut_v2_kernel<true><<<grid, block>>>(
        (const uint32_t *)A_u32, (const uint32_t *)B_u32, (const uint32_t *)HDR_u32,
        (const half *)X_f16, (const float *)S1, (const float *)S2,
        (float *)Y_f32, M, K_blk128, split_k);
}

extern "C" void launch_stc2_walsh_lut_rht(
    const void * W_u32, const void * HDR_u32, const void * X_f16,
    const void * S1, const void * S2, void * Y_f32,
    int M, int K_blk128, int split_k) {
    if (split_k > 1) cudaMemsetAsync(Y_f32, 0, (size_t)M * sizeof(float));
    dim3 block(128);
    dim3 grid((M + 127) / 128, split_k);
    stc2_walsh_lut_rht_gemv_kernel<<<grid, block>>>(
        (const uint32_t *)W_u32, (const uint32_t *)HDR_u32, (const half *)X_f16,
        (const float *)S1, (const float *)S2, (float *)Y_f32, M, K_blk128, split_k);
}

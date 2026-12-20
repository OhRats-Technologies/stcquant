// Water 2D Bitshift-Trellis LUT Tensor Core MMA kernel (sm_80 / sm_86).
//
// Unified fixed-rate non-uniform trellis codec for both dense (Muse-Glimmer-1.5-30B,
// DFlash-2 drafter) and MoE (Qwen4-35B-A3B) models:
//   - R = 2.0 bpw: 16 states x 16 branches -> 256-entry half2 LUT (1 KB SMEM)
//   - R = 2.5 bpw: 32 states x 32 branches -> 1024-entry half2 LUT (4 KB SMEM)
//   - R = 3.0 bpw: 16 states x 64 branches -> 1024-entry half2 LUT (4 KB SMEM)
//
// Each warp computes 2 m_tiles (32 output rows) per K=128 tile using Ampere
// cp.async.cg.shared.global double-buffered X tiles (bank-conflict-free stride 136)
// and 142-TFLOPS FP16-accumulate mma.sync.aligned.m16n8k16 flushed to FP32 every
// 128 columns. Supports arbitrary batch sizes N_ACT via N_TOK in {8, 16} chunks.

#include <cuda_fp16.h>

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

static __device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1)
    );
}

static __device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
static __device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n"); }
static __device__ __forceinline__ void cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n"); }

// Helper to cooperatively load up to N_TOK rows of X[0..n_act-1, col_base..col_base+127]
template<int N_TOK>
static __device__ __forceinline__ void load_x_tile(
    half s_X[N_TOK][136], const half* __restrict__ X, int K, int n_act, int col_base, int tid
) {
    #pragma unroll
    for (int idx = tid; idx < (N_TOK * 16); idx += 128) {
        int tok = idx >> 4;
        int vec = idx & 15;
        if (tok < n_act) {
            cp_async_cg_16(&s_X[tok][vec << 3], X + (size_t)tok * K + col_base + (vec << 3));
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_X[tok][vec << 3]) = z;
        }
    }
    cp_async_commit();
}

template<int N_TOK>
static __device__ __forceinline__ void store_accum(
    float* __restrict__ Y, int M, int n_act, int k_splits, float scale,
    int m32, int group_id, int tid_g,
    float f0_0, float f0_1, float f0_2, float f0_3,
    float f1_0, float f1_1, float f1_2, float f1_3,
    float g0_0, float g0_1, float g0_2, float g0_3,
    float g1_0, float g1_1, float g1_2, float g1_3
) {
    int m0 = m32 << 5;
    int r0 = m0 + group_id, r1 = r0 + 8;
    int r2 = m0 + 16 + group_id, r3 = r2 + 8;
    int t0 = tid_g << 1, t1 = t0 + 1;

    f0_0 *= scale; f0_1 *= scale; f0_2 *= scale; f0_3 *= scale;
    f1_0 *= scale; f1_1 *= scale; f1_2 *= scale; f1_3 *= scale;

    if (t0 < n_act) {
        if (k_splits == 1) {
            if (r0 < M) Y[(size_t)t0 * M + r0] = f0_0;
            if (r1 < M) Y[(size_t)t0 * M + r1] = f0_2;
            if (r2 < M) Y[(size_t)t0 * M + r2] = f1_0;
            if (r3 < M) Y[(size_t)t0 * M + r3] = f1_2;
        } else {
            if (r0 < M) atomicAdd(Y + (size_t)t0 * M + r0, f0_0);
            if (r1 < M) atomicAdd(Y + (size_t)t0 * M + r1, f0_2);
            if (r2 < M) atomicAdd(Y + (size_t)t0 * M + r2, f1_0);
            if (r3 < M) atomicAdd(Y + (size_t)t0 * M + r3, f1_2);
        }
    }
    if (t1 < n_act) {
        if (k_splits == 1) {
            if (r0 < M) Y[(size_t)t1 * M + r0] = f0_1;
            if (r1 < M) Y[(size_t)t1 * M + r1] = f0_3;
            if (r2 < M) Y[(size_t)t1 * M + r2] = f1_1;
            if (r3 < M) Y[(size_t)t1 * M + r3] = f1_3;
        } else {
            if (r0 < M) atomicAdd(Y + (size_t)t1 * M + r0, f0_1);
            if (r1 < M) atomicAdd(Y + (size_t)t1 * M + r1, f0_3);
            if (r2 < M) atomicAdd(Y + (size_t)t1 * M + r2, f1_1);
            if (r3 < M) atomicAdd(Y + (size_t)t1 * M + r3, f1_3);
        }
    }
    if (N_TOK == 16) {
        g0_0 *= scale; g0_1 *= scale; g0_2 *= scale; g0_3 *= scale;
        g1_0 *= scale; g1_1 *= scale; g1_2 *= scale; g1_3 *= scale;
        int t2 = t0 + 8, t3 = t1 + 8;
        if (t2 < n_act) {
            if (k_splits == 1) {
                if (r0 < M) Y[(size_t)t2 * M + r0] = g0_0;
                if (r1 < M) Y[(size_t)t2 * M + r1] = g0_2;
                if (r2 < M) Y[(size_t)t2 * M + r2] = g1_0;
                if (r3 < M) Y[(size_t)t2 * M + r3] = g1_2;
            } else {
                if (r0 < M) atomicAdd(Y + (size_t)t2 * M + r0, g0_0);
                if (r1 < M) atomicAdd(Y + (size_t)t2 * M + r1, g0_2);
                if (r2 < M) atomicAdd(Y + (size_t)t2 * M + r2, g1_0);
                if (r3 < M) atomicAdd(Y + (size_t)t2 * M + r3, g1_2);
            }
        }
        if (t3 < n_act) {
            if (k_splits == 1) {
                if (r0 < M) Y[(size_t)t3 * M + r0] = g0_1;
                if (r1 < M) Y[(size_t)t3 * M + r1] = g0_3;
                if (r2 < M) Y[(size_t)t3 * M + r2] = g1_1;
                if (r3 < M) Y[(size_t)t3 * M + r3] = g1_3;
            } else {
                if (r0 < M) atomicAdd(Y + (size_t)t3 * M + r0, g0_1);
                if (r1 < M) atomicAdd(Y + (size_t)t3 * M + r1, g0_3);
                if (r2 < M) atomicAdd(Y + (size_t)t3 * M + r2, g1_1);
                if (r3 < M) atomicAdd(Y + (size_t)t3 * M + r3, g1_3);
            }
        }
    }
}

// ===========================================================================
// R = 2.0 bpw: 16 states x 16 branches -> 256-entry half2 LUT (1 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 4 bits/step = 128 bits = uint4):
//   step t (0..31) has 4-bit branch b[t] packed sequentially in bits [4t .. 4t+3].
//   state before step t is s[t] = (t == 0 ? 0 : b[t-1]).
//   LUT index for step t is (s[t] << 4) | b[t] in [0..255].
// ===========================================================================
template<int N_TOK>
__device__ __forceinline__ void trellis2d_r2_impl(
    const uint4* __restrict__ W_packed,    // (ceil(M/32), K/128, 2, 32) uint4
    const uint32_t* __restrict__ cb256,    // (256,) packed half2
    const half* __restrict__ X,            // (n_act, K)
    float* __restrict__ Y,                 // (n_act, M)
    int M, int K, int n_act, int k_splits, float scale
) {
    __shared__ half s_X[2][N_TOK][136];
    __shared__ uint32_t s_cb[256];

    int tid = threadIdx.x;
    s_cb[tid] = cb256[tid];
    s_cb[tid + 128] = cb256[tid + 128];

    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int n_m32 = (M + 31) >> 5;
    int m_blk = blockIdx.x / k_splits;
    int ks = blockIdx.x - m_blk * k_splits;
    int m32 = (m_blk << 2) + warp_in_blk;
    bool valid_warp = (m32 < n_m32);

    int n_k128 = K >> 7;
    int k0 = (ks * n_k128) / k_splits;
    int k1 = ((ks + 1) * n_k128) / k_splits;

    int group_id = lane >> 2;
    int tid_g = lane & 3;

    float f0_0 = 0.f, f0_1 = 0.f, f0_2 = 0.f, f0_3 = 0.f;
    float f1_0 = 0.f, f1_1 = 0.f, f1_2 = 0.f, f1_3 = 0.f;
    float g0_0 = 0.f, g0_1 = 0.f, g0_2 = 0.f, g0_3 = 0.f;
    float g1_0 = 0.f, g1_1 = 0.f, g1_2 = 0.f, g1_3 = 0.f;

    const uint4* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * 64u + lane) : nullptr;

    if (k0 < k1) load_x_tile<N_TOK>(s_X[0], X, K, n_act, k0 << 7, tid);

    int buf = 0;
    for (int kt = k0; kt < k1; ++kt) {
        int next_buf = buf ^ 1;
        if (kt + 1 < k1) {
            load_x_tile<N_TOK>(s_X[next_buf], X, K, n_act, (kt + 1) << 7, tid);
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        if (valid_warp) {
            uint4 wv0 = __ldg(w_ptr);
            uint4 wv1 = __ldg(w_ptr + 32);
            w_ptr += 64;

            uint32_t w0_arr[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            uint32_t w1_arr[4] = {wv1.x, wv1.y, wv1.z, wv1.w};

            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
            uint32_t prev0 = 0u, prev1 = 0u;

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t word0 = w0_arr[wi];
                uint32_t word1 = w1_arr[wi];
                int sub0 = wi << 1;

                // Sub-tile 0 (low 16 bits: b0=bits[3:0], b1=bits[7:4], b2=bits[11:8], b3=bits[15:12])
                // index = (prev_b << 4) | cur_b
                int off0 = (sub0 << 4) + (tid_g << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off0 + 8]);

                uint32_t a0 = s_cb[(prev0 << 4) | (word0 & 0xFu)];
                uint32_t a1 = s_cb[((word0 & 0xFu) << 4) | ((word0 >> 4) & 0xFu)];
                uint32_t a2 = s_cb[(((word0 >> 4) & 0xFu) << 4) | ((word0 >> 8) & 0xFu)];
                uint32_t a3 = s_cb[(((word0 >> 8) & 0xFu) << 4) | ((word0 >> 12) & 0xFu)];
                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                uint32_t e0 = s_cb[(prev1 << 4) | (word1 & 0xFu)];
                uint32_t e1 = s_cb[((word1 & 0xFu) << 4) | ((word1 >> 4) & 0xFu)];
                uint32_t e2 = s_cb[(((word1 >> 4) & 0xFu) << 4) | ((word1 >> 8) & 0xFu)];
                uint32_t e3 = s_cb[(((word1 >> 8) & 0xFu) << 4) | ((word1 >> 12) & 0xFu)];
                mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);

                if (N_TOK == 16) {
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off0]);
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off0 + 8]);
                    mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);
                    mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);
                }

                // Sub-tile 1 (high 16 bits)
                int off1 = ((sub0 + 1) << 4) + (tid_g << 1);
                b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off1]);
                b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off1 + 8]);

                a0 = s_cb[(((word0 >> 12) & 0xFu) << 4) | ((word0 >> 16) & 0xFu)];
                a1 = s_cb[(((word0 >> 16) & 0xFu) << 4) | ((word0 >> 20) & 0xFu)];
                a2 = s_cb[(((word0 >> 20) & 0xFu) << 4) | ((word0 >> 24) & 0xFu)];
                a3 = s_cb[(((word0 >> 24) & 0xFu) << 4) | ((word0 >> 28) & 0xFu)];
                prev0 = word0 >> 28;
                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                e0 = s_cb[(((word1 >> 12) & 0xFu) << 4) | ((word1 >> 16) & 0xFu)];
                e1 = s_cb[(((word1 >> 16) & 0xFu) << 4) | ((word1 >> 20) & 0xFu)];
                e2 = s_cb[(((word1 >> 20) & 0xFu) << 4) | ((word1 >> 24) & 0xFu)];
                e3 = s_cb[(((word1 >> 24) & 0xFu) << 4) | ((word1 >> 28) & 0xFu)];
                prev1 = word1 >> 28;
                mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);

                if (N_TOK == 16) {
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off1]);
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off1 + 8]);
                    mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);
                    mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);
                }
            }

            float2 h0 = __half22float2(*reinterpret_cast<__half2*>(&c0_0));
            float2 h1 = __half22float2(*reinterpret_cast<__half2*>(&c0_1));
            f0_0 += h0.x; f0_1 += h0.y; f0_2 += h1.x; f0_3 += h1.y;
            float2 h2 = __half22float2(*reinterpret_cast<__half2*>(&c1_0));
            float2 h3 = __half22float2(*reinterpret_cast<__half2*>(&c1_1));
            f1_0 += h2.x; f1_1 += h2.y; f1_2 += h3.x; f1_3 += h3.y;

            if (N_TOK == 16) {
                float2 q0 = __half22float2(*reinterpret_cast<__half2*>(&d0_0));
                float2 q1 = __half22float2(*reinterpret_cast<__half2*>(&d0_1));
                g0_0 += q0.x; g0_1 += q0.y; g0_2 += q1.x; g0_3 += q1.y;
                float2 q2 = __half22float2(*reinterpret_cast<__half2*>(&d1_0));
                float2 q3 = __half22float2(*reinterpret_cast<__half2*>(&d1_1));
                g1_0 += q2.x; g1_1 += q2.y; g1_2 += q3.x; g1_3 += q3.y;
            }
        }
        __syncthreads();
        buf = next_buf;
    }

    if (valid_warp) {
        store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
            g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
    }
}

// ===========================================================================
// R = 2.5 bpw: 32 states x 32 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 5 bits/step = 160 bits = 5 uint32_t):
//   step t (0..31) has 5-bit branch b[t]. state s[t] = (t == 0 ? 0 : b[t-1]).
//   LUT index = (s[t] << 5) | b[t] in [0..1023].
// ===========================================================================
template<int N_TOK>
__device__ __forceinline__ void trellis2d_r25_impl(
    const uint32_t* __restrict__ W_packed, // (ceil(M/32), K/128, 10, 32) uint32_t
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int n_act, int k_splits, float scale
) {
    __shared__ half s_X[2][N_TOK][136];
    __shared__ uint32_t s_cb[1024];

    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];

    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int n_m32 = (M + 31) >> 5;
    int m_blk = blockIdx.x / k_splits;
    int ks = blockIdx.x - m_blk * k_splits;
    int m32 = (m_blk << 2) + warp_in_blk;
    bool valid_warp = (m32 < n_m32);

    int n_k128 = K >> 7;
    int k0 = (ks * n_k128) / k_splits;
    int k1 = ((ks + 1) * n_k128) / k_splits;

    int group_id = lane >> 2;
    int tid_g = lane & 3;

    float f0_0 = 0.f, f0_1 = 0.f, f0_2 = 0.f, f0_3 = 0.f;
    float f1_0 = 0.f, f1_1 = 0.f, f1_2 = 0.f, f1_3 = 0.f;
    float g0_0 = 0.f, g0_1 = 0.f, g0_2 = 0.f, g0_3 = 0.f;
    float g1_0 = 0.f, g1_1 = 0.f, g1_2 = 0.f, g1_3 = 0.f;

    const uint32_t* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * 320u + lane) : nullptr;

    if (k0 < k1) load_x_tile<N_TOK>(s_X[0], X, K, n_act, k0 << 7, tid);

    int buf = 0;
    for (int kt = k0; kt < k1; ++kt) {
        int next_buf = buf ^ 1;
        if (kt + 1 < k1) {
            load_x_tile<N_TOK>(s_X[next_buf], X, K, n_act, (kt + 1) << 7, tid);
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        if (valid_warp) {
            uint32_t m0w[5], m1w[5];
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                m0w[i] = __ldg(w_ptr + i * 32);
                m1w[i] = __ldg(w_ptr + (5 + i) * 32);
            }
            w_ptr += 320;

            uint32_t ch0[8], ch1[8];
            ch0[0] = m0w[0] & 0xFFFFFu;
            ch0[1] = (m0w[0] >> 20) | ((m0w[1] & 0xFFu) << 12);
            ch0[2] = (m0w[1] >> 8) & 0xFFFFFu;
            ch0[3] = (m0w[1] >> 28) | ((m0w[2] & 0xFFFFu) << 4);
            ch0[4] = (m0w[2] >> 16) | ((m0w[3] & 0xFu) << 16);
            ch0[5] = (m0w[3] >> 4) & 0xFFFFFu;
            ch0[6] = (m0w[3] >> 24) | ((m0w[4] & 0xFFFu) << 8);
            ch0[7] = m0w[4] >> 12;

            ch1[0] = m1w[0] & 0xFFFFFu;
            ch1[1] = (m1w[0] >> 20) | ((m1w[1] & 0xFFu) << 12);
            ch1[2] = (m1w[1] >> 8) & 0xFFFFFu;
            ch1[3] = (m1w[1] >> 28) | ((m1w[2] & 0xFFFFu) << 4);
            ch1[4] = (m1w[2] >> 16) | ((m1w[3] & 0xFu) << 16);
            ch1[5] = (m1w[3] >> 4) & 0xFFFFFu;
            ch1[6] = (m1w[3] >> 24) | ((m1w[4] & 0xFFFu) << 8);
            ch1[7] = m1w[4] >> 12;

            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
            uint32_t prev0 = 0u, prev1 = 0u;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int off = (sub << 4) + (tid_g << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);

                uint32_t w0 = ch0[sub];
                uint32_t x0 = w0 & 31u, x1 = (w0 >> 5) & 31u, x2 = (w0 >> 10) & 31u, x3 = (w0 >> 15) & 31u;
                uint32_t a0 = s_cb[(prev0 << 5) | x0];
                uint32_t a1 = s_cb[(x0 << 5) | x1];
                uint32_t a2 = s_cb[(x1 << 5) | x2];
                uint32_t a3 = s_cb[(x2 << 5) | x3];
                prev0 = x3;
                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                uint32_t w1 = ch1[sub];
                uint32_t y0 = w1 & 31u, y1 = (w1 >> 5) & 31u, y2 = (w1 >> 10) & 31u, y3 = (w1 >> 15) & 31u;
                uint32_t e0 = s_cb[(prev1 << 5) | y0];
                uint32_t e1 = s_cb[(y0 << 5) | y1];
                uint32_t e2 = s_cb[(y1 << 5) | y2];
                uint32_t e3 = s_cb[(y2 << 5) | y3];
                prev1 = y3;
                mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);

                if (N_TOK == 16) {
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]);
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]);
                    mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);
                    mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);
                }
            }

            float2 h0 = __half22float2(*reinterpret_cast<__half2*>(&c0_0));
            float2 h1 = __half22float2(*reinterpret_cast<__half2*>(&c0_1));
            f0_0 += h0.x; f0_1 += h0.y; f0_2 += h1.x; f0_3 += h1.y;
            float2 h2 = __half22float2(*reinterpret_cast<__half2*>(&c1_0));
            float2 h3 = __half22float2(*reinterpret_cast<__half2*>(&c1_1));
            f1_0 += h2.x; f1_1 += h2.y; f1_2 += h3.x; f1_3 += h3.y;

            if (N_TOK == 16) {
                float2 q0 = __half22float2(*reinterpret_cast<__half2*>(&d0_0));
                float2 q1 = __half22float2(*reinterpret_cast<__half2*>(&d0_1));
                g0_0 += q0.x; g0_1 += q0.y; g0_2 += q1.x; g0_3 += q1.y;
                float2 q2 = __half22float2(*reinterpret_cast<__half2*>(&d1_0));
                float2 q3 = __half22float2(*reinterpret_cast<__half2*>(&d1_1));
                g1_0 += q2.x; g1_1 += q2.y; g1_2 += q3.x; g1_3 += q3.y;
            }
        }
        __syncthreads();
        buf = next_buf;
    }

    if (valid_warp) {
        store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
            g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
    }
}

// ===========================================================================
// R = 3.0 bpw: 16 states x 64 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 6 bits/step = 192 bits = 6 uint32_t):
//   step t (0..31) has 6-bit branch b[t]. state s[t] = (t == 0 ? 0 : (b[t-1] & 15)).
//   LUT index = (s[t] << 6) | b[t] in [0..1023].
// ===========================================================================
template<int N_TOK>
__device__ __forceinline__ void trellis2d_r3_impl(
    const uint32_t* __restrict__ W_packed, // (ceil(M/32), K/128, 12, 32) uint32_t
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int n_act, int k_splits, float scale
) {
    __shared__ half s_X[2][N_TOK][136];
    __shared__ uint32_t s_cb[1024];

    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];

    int warp_in_blk = tid >> 5;
    int lane = tid & 31;

    int n_m32 = (M + 31) >> 5;
    int m_blk = blockIdx.x / k_splits;
    int ks = blockIdx.x - m_blk * k_splits;
    int m32 = (m_blk << 2) + warp_in_blk;
    bool valid_warp = (m32 < n_m32);

    int n_k128 = K >> 7;
    int k0 = (ks * n_k128) / k_splits;
    int k1 = ((ks + 1) * n_k128) / k_splits;

    int group_id = lane >> 2;
    int tid_g = lane & 3;

    float f0_0 = 0.f, f0_1 = 0.f, f0_2 = 0.f, f0_3 = 0.f;
    float f1_0 = 0.f, f1_1 = 0.f, f1_2 = 0.f, f1_3 = 0.f;
    float g0_0 = 0.f, g0_1 = 0.f, g0_2 = 0.f, g0_3 = 0.f;
    float g1_0 = 0.f, g1_1 = 0.f, g1_2 = 0.f, g1_3 = 0.f;

    const uint32_t* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * 384u + lane) : nullptr;

    if (k0 < k1) load_x_tile<N_TOK>(s_X[0], X, K, n_act, k0 << 7, tid);

    int buf = 0;
    for (int kt = k0; kt < k1; ++kt) {
        int next_buf = buf ^ 1;
        if (kt + 1 < k1) {
            load_x_tile<N_TOK>(s_X[next_buf], X, K, n_act, (kt + 1) << 7, tid);
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
        __syncthreads();

        if (valid_warp) {
            uint32_t m0w[6], m1w[6];
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                m0w[i] = __ldg(w_ptr + i * 32);
                m1w[i] = __ldg(w_ptr + (6 + i) * 32);
            }
            w_ptr += 384;

            uint32_t ch0[8], ch1[8];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a = m0w[h*3 + 0], b = m0w[h*3 + 1], c = m0w[h*3 + 2];
                ch0[h*4 + 0] = a & 0xFFFFFFu;
                ch0[h*4 + 1] = (a >> 24) | ((b & 0xFFFFu) << 8);
                ch0[h*4 + 2] = (b >> 16) | ((c & 0xFFu) << 16);
                ch0[h*4 + 3] = c >> 8;

                uint32_t d = m1w[h*3 + 0], e = m1w[h*3 + 1], f = m1w[h*3 + 2];
                ch1[h*4 + 0] = d & 0xFFFFFFu;
                ch1[h*4 + 1] = (d >> 24) | ((e & 0xFFFFu) << 8);
                ch1[h*4 + 2] = (e >> 16) | ((f & 0xFFu) << 16);
                ch1[h*4 + 3] = f >> 8;
            }

            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
            uint32_t prev0 = 0u, prev1 = 0u;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int off = (sub << 4) + (tid_g << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);

                uint32_t w0 = ch0[sub];
                uint32_t x0 = w0 & 63u, x1 = (w0 >> 6) & 63u, x2 = (w0 >> 12) & 63u, x3 = (w0 >> 18) & 63u;
                uint32_t a0 = s_cb[((prev0 & 15u) << 6) | x0];
                uint32_t a1 = s_cb[((x0 & 15u) << 6) | x1];
                uint32_t a2 = s_cb[((x1 & 15u) << 6) | x2];
                uint32_t a3 = s_cb[((x2 & 15u) << 6) | x3];
                prev0 = x3;
                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                uint32_t w1 = ch1[sub];
                uint32_t y0 = w1 & 63u, y1 = (w1 >> 6) & 63u, y2 = (w1 >> 12) & 63u, y3 = (w1 >> 18) & 63u;
                uint32_t e0 = s_cb[((prev1 & 15u) << 6) | y0];
                uint32_t e1 = s_cb[((y0 & 15u) << 6) | y1];
                uint32_t e2 = s_cb[((y1 & 15u) << 6) | y2];
                uint32_t e3 = s_cb[((y2 & 15u) << 6) | y3];
                prev1 = y3;
                mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);

                if (N_TOK == 16) {
                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]);
                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]);
                    mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);
                    mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);
                }
            }

            float2 h0 = __half22float2(*reinterpret_cast<__half2*>(&c0_0));
            float2 h1 = __half22float2(*reinterpret_cast<__half2*>(&c0_1));
            f0_0 += h0.x; f0_1 += h0.y; f0_2 += h1.x; f0_3 += h1.y;
            float2 h2 = __half22float2(*reinterpret_cast<__half2*>(&c1_0));
            float2 h3 = __half22float2(*reinterpret_cast<__half2*>(&c1_1));
            f1_0 += h2.x; f1_1 += h2.y; f1_2 += h3.x; f1_3 += h3.y;

            if (N_TOK == 16) {
                float2 q0 = __half22float2(*reinterpret_cast<__half2*>(&d0_0));
                float2 q1 = __half22float2(*reinterpret_cast<__half2*>(&d0_1));
                g0_0 += q0.x; g0_1 += q0.y; g0_2 += q1.x; g0_3 += q1.y;
                float2 q2 = __half22float2(*reinterpret_cast<__half2*>(&d1_0));
                float2 q3 = __half22float2(*reinterpret_cast<__half2*>(&d1_1));
                g1_0 += q2.x; g1_1 += q2.y; g1_2 += q3.x; g1_3 += q3.y;
            }
        }
        __syncthreads();
        buf = next_buf;
    }

    if (valid_warp) {
        store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
            g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
    }
}

extern "C" __global__ void trellis2d_r2_n8(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r2_impl<8>(W, C, X, Y, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r2_n16(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r2_impl<16>(W, C, X, Y, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r25_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r25_impl<8>(W, C, X, Y, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r25_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r25_impl<16>(W, C, X, Y, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r3_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r3_impl<8>(W, C, X, Y, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r3_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r3_impl<16>(W, C, X, Y, M, K, n_act, ks, sc);
}

// ===========================================================================
// FUSED SHARED-MEMORY RHT PRE-GEMM & POST-GEMM KERNELS (b <= 4096)
// Eliminates ~20,000 tiny PyTorch FWHT/permute/scale kernel launches per step.
// ===========================================================================
#include <cuda_bf16.h>

static __device__ __forceinline__ void fwht_smem(float* s, int b, int tid, int nthreads) {
    for (int h = 1; h < b; h <<= 1) {
        int half_b = b >> 1;
        for (int idx = tid; idx < half_b; idx += nthreads) {
            int blk = idx / h;
            int off = idx - blk * h;
            int i0 = (blk * 2) * h + off;
            int i1 = i0 + h;
            float a = s[i0];
            float c = s[i1];
            s[i0] = a + c;
            s[i1] = a - c;
        }
        __syncthreads();
    }
}

extern "C" __global__ void rht_pre_gemm_bf16(
    const __nv_bfloat16* __restrict__ X_in,   // (B, K)
    const float* __restrict__ col_inv,        // (K,) or nullptr
    const long long* __restrict__ perm_k,       // (K,) or nullptr
    const float* __restrict__ s1,             // (b_k,)
    const float* __restrict__ s2,             // (b_k,)
    half* __restrict__ X_out,                 // (B, K_pad)
    int B, int K, int K_pad, int b_k
) {
    extern __shared__ float smem[];
    int n_blks = K / b_k;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= B) return;

    int tid = threadIdx.x;
    int nt = blockDim.x;
    int col_base = blk * b_k;
    float inv_sqrt = rsqrtf((float)b_k);

    for (int i = tid; i < b_k; i += nt) {
        int col = col_base + i;
        int src = (perm_k != nullptr) ? (int)perm_k[col] : col;
        float v = __bfloat162float(X_in[(size_t)row * K + src]);
        if (col_inv != nullptr) v *= col_inv[src];
        smem[i] = v * s1[i];
    }
    __syncthreads();

    fwht_smem(smem, b_k, tid, nt);

    for (int i = tid; i < b_k; i += nt) {
        smem[i] = smem[i] * inv_sqrt * s2[i];
    }
    __syncthreads();

    fwht_smem(smem, b_k, tid, nt);

    for (int i = tid; i < b_k; i += nt) {
        X_out[(size_t)row * K_pad + col_base + i] = __float2half(smem[i] * inv_sqrt);
    }
    if (blk == n_blks - 1 && K_pad > K) {
        for (int c = K + tid; c < K_pad; c += nt) {
            X_out[(size_t)row * K_pad + c] = __float2half(0.0f);
        }
    }
}

extern "C" __global__ void rht_post_gemm_mode3_bf16(
    const float* __restrict__ Y_in,           // (B, N)
    const float* __restrict__ s1,             // (b_n,)
    const float* __restrict__ s2,             // (b_n,)
    const long long* __restrict__ perm_n,       // (N,) scatter target: out[perm_n[src]] = val
    const float* __restrict__ row_inv,        // (N,) or nullptr
    const __nv_bfloat16* __restrict__ bias,   // (N,) or nullptr
    __nv_bfloat16* __restrict__ Y_out,        // (B, N)
    int B, int N, int b_n
) {
    extern __shared__ float smem[];
    int n_blks = N / b_n;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= B) return;

    int tid = threadIdx.x;
    int nt = blockDim.x;
    int col_base = blk * b_n;
    float inv_sqrt = rsqrtf((float)b_n);

    for (int i = tid; i < b_n; i += nt) {
        smem[i] = Y_in[(size_t)row * N + col_base + i];
    }
    __syncthreads();

    fwht_smem(smem, b_n, tid, nt);

    for (int i = tid; i < b_n; i += nt) {
        smem[i] = smem[i] * inv_sqrt * s2[i];
    }
    __syncthreads();

    fwht_smem(smem, b_n, tid, nt);

    for (int i = tid; i < b_n; i += nt) {
        int src = col_base + i;
        float v = smem[i] * inv_sqrt * s1[i];
        int dst = (perm_n != nullptr) ? (int)perm_n[src] : src;
        if (row_inv != nullptr) v *= row_inv[dst];
        if (bias != nullptr) v += __bfloat162float(bias[dst]);
        Y_out[(size_t)row * N + dst] = __float2bfloat16(v);
    }
}

extern "C" __global__ void rht_post_gemm_mode2_bf16(
    const float* __restrict__ Y_in,           // (B, N)
    const float* __restrict__ row_inv,        // (N,) or nullptr
    const __nv_bfloat16* __restrict__ bias,   // (N,) or nullptr
    __nv_bfloat16* __restrict__ Y_out,        // (B, N)
    int B, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * (size_t)N;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)N);
    float v = Y_in[idx];
    if (col & 1) v = -v;
    if (row_inv != nullptr) v *= row_inv[col];
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    Y_out[idx] = __float2bfloat16(v);
}

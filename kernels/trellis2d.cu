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
#include <cuda_bf16.h>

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
// DIRECT PER-ROW-SCALED BF16 EPILOGUE (mode == 4: 1-sided RHT, ZERO rht_post!)
// When k_splits == 1: writes BF16 directly from MMA registers using row_scale[r].
// When k_splits > 1: atomicAdd into FP32 scratch, finalized by row_scale_to_bf16.
// ===========================================================================
template<bool HAS_RES>
static __device__ __forceinline__ void write_bf16_opt_res(
    __nv_bfloat16* __restrict__ Y_bf16,
    const __nv_bfloat16* __restrict__ residual,
    size_t off, float v
) {
    if (HAS_RES) v += __bfloat162float(residual[off]);
    Y_bf16[off] = __float2bfloat16(v);
}

template<int N_TOK, bool HAS_RES = false>
static __device__ __forceinline__ void store_accum_rowsc(
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_fp32,
    const float* __restrict__ row_scale,
    int M, int n_act, int k_splits,
    int m32, int group_id, int tid_g,
    float f0_0, float f0_1, float f0_2, float f0_3,
    float f1_0, float f1_1, float f1_2, float f1_3,
    float g0_0, float g0_1, float g0_2, float g0_3,
    float g1_0, float g1_1, float g1_2, float g1_3,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {
    int m0 = m32 << 5;
    int r0 = m0 + group_id, r1 = r0 + 8;
    int r2 = m0 + 16 + group_id, r3 = r2 + 8;
    int t0 = tid_g << 1, t1 = t0 + 1;

    if (k_splits == 1) {
        float s0 = (r0 < M) ? row_scale[r0] : 0.f;
        float s1 = (r1 < M) ? row_scale[r1] : 0.f;
        float s2 = (r2 < M) ? row_scale[r2] : 0.f;
        float s3 = (r3 < M) ? row_scale[r3] : 0.f;
        if (t0 < n_act) {
            if (r0 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t0 * M + r0, f0_0 * s0);
            if (r1 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t0 * M + r1, f0_2 * s1);
            if (r2 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t0 * M + r2, f1_0 * s2);
            if (r3 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t0 * M + r3, f1_2 * s3);
        }
        if (t1 < n_act) {
            if (r0 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t1 * M + r0, f0_1 * s0);
            if (r1 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t1 * M + r1, f0_3 * s1);
            if (r2 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t1 * M + r2, f1_1 * s2);
            if (r3 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t1 * M + r3, f1_3 * s3);
        }
        if (N_TOK == 16) {
            int t2 = t0 + 8, t3 = t1 + 8;
            if (t2 < n_act) {
                if (r0 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t2 * M + r0, g0_0 * s0);
                if (r1 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t2 * M + r1, g0_2 * s1);
                if (r2 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t2 * M + r2, g1_0 * s2);
                if (r3 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t2 * M + r3, g1_2 * s3);
            }
            if (t3 < n_act) {
                if (r0 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t3 * M + r0, g0_1 * s0);
                if (r1 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t3 * M + r1, g0_3 * s1);
                if (r2 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t3 * M + r2, g1_1 * s2);
                if (r3 < M) write_bf16_opt_res<HAS_RES>(Y_bf16, residual, (size_t)t3 * M + r3, g1_3 * s3);
            }
        }
    } else {
        if (t0 < n_act) {
            if (r0 < M) atomicAdd(Y_fp32 + (size_t)t0 * M + r0, f0_0);
            if (r1 < M) atomicAdd(Y_fp32 + (size_t)t0 * M + r1, f0_2);
            if (r2 < M) atomicAdd(Y_fp32 + (size_t)t0 * M + r2, f1_0);
            if (r3 < M) atomicAdd(Y_fp32 + (size_t)t0 * M + r3, f1_2);
        }
        if (t1 < n_act) {
            if (r0 < M) atomicAdd(Y_fp32 + (size_t)t1 * M + r0, f0_1);
            if (r1 < M) atomicAdd(Y_fp32 + (size_t)t1 * M + r1, f0_3);
            if (r2 < M) atomicAdd(Y_fp32 + (size_t)t1 * M + r2, f1_1);
            if (r3 < M) atomicAdd(Y_fp32 + (size_t)t1 * M + r3, f1_3);
        }
        if (N_TOK == 16) {
            int t2 = t0 + 8, t3 = t1 + 8;
            if (t2 < n_act) {
                if (r0 < M) atomicAdd(Y_fp32 + (size_t)t2 * M + r0, g0_0);
                if (r1 < M) atomicAdd(Y_fp32 + (size_t)t2 * M + r1, g0_2);
                if (r2 < M) atomicAdd(Y_fp32 + (size_t)t2 * M + r2, g1_0);
                if (r3 < M) atomicAdd(Y_fp32 + (size_t)t2 * M + r3, g1_2);
            }
            if (t3 < n_act) {
                if (r0 < M) atomicAdd(Y_fp32 + (size_t)t3 * M + r0, g0_1);
                if (r1 < M) atomicAdd(Y_fp32 + (size_t)t3 * M + r1, g0_3);
                if (r2 < M) atomicAdd(Y_fp32 + (size_t)t3 * M + r2, g1_1);
                if (r3 < M) atomicAdd(Y_fp32 + (size_t)t3 * M + r3, g1_3);
            }
        }
    }
}

extern "C" __global__ void row_scale_to_bf16(
    float* __restrict__ Y_fp32,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y_bf16,
    int B, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * (size_t)N;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)N);
    float v = Y_fp32[idx] * row_scale[col];
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    Y_fp32[idx] = 0.0f;  // the split accumulator stays zero between launches
    Y_bf16[idx] = __float2bfloat16(v);
}

extern "C" __global__ void row_scale_add_bf16(
    float* __restrict__ Y_fp32,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ Y_bf16,
    int B, int N
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * (size_t)N;
    if (idx >= tot) return;
    int col = (int)(idx % (size_t)N);
    float v = Y_fp32[idx] * row_scale[col];
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    if (residual != nullptr) v += __bfloat162float(residual[idx]);
    Y_fp32[idx] = 0.0f;  // the split accumulator stays zero between launches
    Y_bf16[idx] = __float2bfloat16(v);
}


// ===========================================================================
// R = 2.0 bpw: 16 states x 16 branches -> 256-entry half2 LUT (1 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 4 bits/step = 128 bits = uint4):
//   step t (0..31) has 4-bit branch b[t] packed sequentially in bits [4t .. 4t+3].
//   state before step t is s[t] = (t == 0 ? 0 : b[t-1]).
//   LUT index for step t is (s[t] << 4) | b[t] in [0..255].
// ===========================================================================
template<int N_TOK, bool DIRECT_BF16, bool HAS_RES = false>
__device__ __forceinline__ void trellis2d_r2_impl(
    const uint4* __restrict__ W_packed,    // (ceil(M/32), K/128, 2, 32) uint4
    const uint32_t* __restrict__ cb256,    // (256,) packed half2
    const half* __restrict__ X,            // (n_act, K)
    float* __restrict__ Y,                 // (n_act, M)
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits, float scale,
    const __nv_bfloat16* __restrict__ residual = nullptr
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
        if (DIRECT_BF16) {
            store_accum_rowsc<N_TOK, HAS_RES>(Y_bf16, Y, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
        } else {
            store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
        }
    }
}

// ===========================================================================
// R = 2.5 bpw: 32 states x 32 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 5 bits/step = 160 bits = 5 uint32_t):
//   step t (0..31) has 5-bit branch b[t]. state s[t] = (t == 0 ? 0 : b[t-1]).
//   LUT index = (s[t] << 5) | b[t] in [0..1023].
// ===========================================================================
template<int N_TOK, bool DIRECT_BF16, bool HAS_RES = false>
__device__ __forceinline__ void trellis2d_r25_impl(
    const uint32_t* __restrict__ W_packed, // (ceil(M/32), K/128, 10, 32) uint32_t
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits, float scale,
    const __nv_bfloat16* __restrict__ residual = nullptr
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
        if (DIRECT_BF16) {
            store_accum_rowsc<N_TOK, HAS_RES>(Y_bf16, Y, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
        } else {
            store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
        }
    }
}

// ===========================================================================
// R = 3.0 bpw: 16 states x 64 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 6 bits/step = 192 bits = 6 uint32_t):
//   step t (0..31) has 6-bit branch b[t]. state s[t] = (t == 0 ? 0 : (b[t-1] & 15)).
//   LUT index = (s[t] << 6) | b[t] in [0..1023].
// ===========================================================================
template<int N_TOK, bool DIRECT_BF16, bool HAS_RES = false>
__device__ __forceinline__ void trellis2d_r3_impl(
    const uint32_t* __restrict__ W_packed, // (ceil(M/32), K/128, 12, 32) uint32_t
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits, float scale,
    const __nv_bfloat16* __restrict__ residual = nullptr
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
        if (DIRECT_BF16) {
            store_accum_rowsc<N_TOK, HAS_RES>(Y_bf16, Y, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
        } else {
            store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
        }
    }
}

extern "C" __global__ void trellis2d_r2_n8(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r2_impl<8, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r2_n16(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r2_impl<16, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r2_bf16_n8(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r2_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r2_bf16_n16(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r2_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r25_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r25_impl<8, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r25_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r25_impl<16, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r25_bf16_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r25_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r25_bf16_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r25_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r3_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r3_impl<8, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r3_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r3_impl<16, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r3_bf16_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r3_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r2_bf16_n8_res(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r2_impl<8, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r2_bf16_n16_res(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r2_impl<16, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r25_bf16_n8_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r25_impl<8, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r25_bf16_n16_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r25_impl<16, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r3_bf16_n8_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r3_impl<8, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r3_bf16_n16_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r3_impl<16, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r3_bf16_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r3_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}

// ===========================================================================
// R = 3.5 bpw: 8 states x 128 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Bit layout per lane per K=128 tile (32 2D steps, 7 bits/step = 224 bits = 7 uint32_t):
//   step t (0..31) has 7-bit branch b[t]. state s[t] = (t == 0 ? 0 : (b[t-1] & 7)).
//   LUT index = ((s[t] & 7) << 7) | b[t] in [0..1023].
// ===========================================================================
template<int N_TOK, bool DIRECT_BF16, bool HAS_RES = false>
__device__ __forceinline__ void trellis2d_r35_impl(
    const uint32_t* __restrict__ W_packed, // (ceil(M/32), K/128, 14, 32) uint32_t
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits, float scale,
    const __nv_bfloat16* __restrict__ residual = nullptr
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

    const uint32_t* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * 448u + lane) : nullptr;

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
            uint32_t m0w[7], m1w[7];
            #pragma unroll
            for (int i = 0; i < 7; ++i) {
                m0w[i] = __ldg(w_ptr + i * 32);
                m1w[i] = __ldg(w_ptr + (7 + i) * 32);
            }
            w_ptr += 448;

            uint32_t ch0[8], ch1[8];
            ch0[0] = m0w[0] & 0xFFFFFFFu;
            ch0[1] = (m0w[0] >> 28) | ((m0w[1] & 0xFFFFFFu) << 4);
            ch0[2] = (m0w[1] >> 24) | ((m0w[2] & 0xFFFFFu) << 8);
            ch0[3] = (m0w[2] >> 20) | ((m0w[3] & 0xFFFFu) << 12);
            ch0[4] = (m0w[3] >> 16) | ((m0w[4] & 0xFFFu) << 16);
            ch0[5] = (m0w[4] >> 12) | ((m0w[5] & 0xFFu) << 20);
            ch0[6] = (m0w[5] >> 8)  | ((m0w[6] & 0xFu) << 24);
            ch0[7] = (m0w[6] >> 4)  & 0xFFFFFFFu;

            ch1[0] = m1w[0] & 0xFFFFFFFu;
            ch1[1] = (m1w[0] >> 28) | ((m1w[1] & 0xFFFFFFu) << 4);
            ch1[2] = (m1w[1] >> 24) | ((m1w[2] & 0xFFFFFu) << 8);
            ch1[3] = (m1w[2] >> 20) | ((m1w[3] & 0xFFFFu) << 12);
            ch1[4] = (m1w[3] >> 16) | ((m1w[4] & 0xFFFu) << 16);
            ch1[5] = (m1w[4] >> 12) | ((m1w[5] & 0xFFu) << 20);
            ch1[6] = (m1w[5] >> 8)  | ((m1w[6] & 0xFu) << 24);
            ch1[7] = (m1w[6] >> 4)  & 0xFFFFFFFu;

            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
            uint32_t prev0 = 0u, prev1 = 0u;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int off = (sub << 4) + (tid_g << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);

                uint32_t w0 = ch0[sub];
                uint32_t x0 = w0 & 127u, x1 = (w0 >> 7) & 127u, x2 = (w0 >> 14) & 127u, x3 = (w0 >> 21) & 127u;
                uint32_t a0 = s_cb[((prev0 & 7u) << 7) | x0];
                uint32_t a1 = s_cb[((x0 & 7u) << 7) | x1];
                uint32_t a2 = s_cb[((x1 & 7u) << 7) | x2];
                uint32_t a3 = s_cb[((x2 & 7u) << 7) | x3];
                prev0 = x3;
                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                uint32_t w1 = ch1[sub];
                uint32_t y0 = w1 & 127u, y1 = (w1 >> 7) & 127u, y2 = (w1 >> 14) & 127u, y3 = (w1 >> 21) & 127u;
                uint32_t e0 = s_cb[((prev1 & 7u) << 7) | y0];
                uint32_t e1 = s_cb[((y0 & 7u) << 7) | y1];
                uint32_t e2 = s_cb[((y1 & 7u) << 7) | y2];
                uint32_t e3 = s_cb[((y2 & 7u) << 7) | y3];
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
        if (DIRECT_BF16) {
            store_accum_rowsc<N_TOK, HAS_RES>(Y_bf16, Y, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
        } else {
            store_accum<N_TOK>(Y, M, n_act, k_splits, scale, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
        }
    }
}

extern "C" __global__ void trellis2d_r35_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r35_impl<8, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r35_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r35_impl<16, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r35_bf16_n8(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r35_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r35_bf16_n16(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r35_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r35_bf16_n8_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r35_impl<8, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r35_bf16_n16_res(const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r35_impl<16, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}

// ===========================================================================
// FUSED SHARED-MEMORY RHT PRE-GEMM & POST-GEMM KERNELS (b <= 4096)
// Eliminates ~20,000 tiny PyTorch FWHT/permute/scale kernel launches per step.
// ===========================================================================

static __device__ __forceinline__ void fwht_smem(float* s, int b, int tid, int nthreads) {
    // Stages h = 1, 2, 4, 8, 16 via warp shuffles (0 SMEM bank conflicts, 1 barrier instead of 5!)
    if (b >= 32) {
        int lane = tid & 31;
        for (int base = (tid & ~31); base < b; base += nthreads) {
            float v = s[base + lane];
            #pragma unroll
            for (int h = 1; h < 32; h <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, h);
                v = (lane & h) ? (other - v) : (v + other);
            }
            s[base + lane] = v;
        }
        __syncthreads();
    } else {
        for (int stage = 0; (1 << stage) < b; ++stage) {
            int h = 1 << stage;
            int half_b = b >> 1;
            for (int idx = tid; idx < half_b; idx += nthreads) {
                int blk = idx >> stage;
                int off = idx & (h - 1);
                int i0 = (blk << (stage + 1)) | off;
                int i1 = i0 | h;
                float a = s[i0];
                float c = s[i1];
                s[i0] = a + c;
                s[i1] = a - c;
            }
            __syncthreads();
        }
        return;
    }
    // Remaining stages h >= 32 with bit-shifts (zero integer division!)
    int half_b = b >> 1;
    for (int stage = 5; (1 << stage) < b; ++stage) {
        int h = 1 << stage;
        int mask = h - 1;
        for (int idx = tid; idx < half_b; idx += nthreads) {
            int blk = idx >> stage;
            int off = idx & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 | h;
            float a = s[i0];
            float c = s[i1];
            s[i0] = a + c;
            s[i1] = a - c;
        }
        __syncthreads();
    }
}


extern "C" __global__ void silu_mul_rht_bf16(
    const __nv_bfloat16* __restrict__ GU_in,  // (B, 2*K) [gate(K), up(K)]
    const float* __restrict__ s1,             // (b_k,)
    const float* __restrict__ s2,             // (b_k,)
    half* __restrict__ X_out,                 // (B, K)
    int B, int K, int b_k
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
    const __nv_bfloat16* g_row = GU_in + (size_t)row * (size_t)(2 * K) + col_base;
    const __nv_bfloat16* u_row = g_row + K;

    for (int i = tid; i < b_k; i += nt) {
        float g = __bfloat162float(g_row[i]);
        float u = __bfloat162float(u_row[i]);
        float v = (g / (1.0f + __expf(-g))) * u;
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
        X_out[(size_t)row * K + col_base + i] = __float2half(smem[i] * inv_sqrt);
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


// ===========================================================================
// R = 4.0 bpw: 4 states x 256 branches -> 1024-entry half2 LUT (4 KB SMEM)
// Byte-aligned! 2 halves of 4 K-tiles each -> low register pressure, full occupancy!
// ===========================================================================
template<int N_TOK, bool DIRECT_BF16, bool HAS_RES = false>
__device__ __forceinline__ void trellis2d_r4_impl(
    const uint4* __restrict__ W_packed,    // (ceil(M/32), K/128, 2_halves, 2_mtiles, 32) uint4
    const uint32_t* __restrict__ cb1024,   // (1024,) packed half2
    const half* __restrict__ X,
    float* __restrict__ Y_fp32,
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits, float scale,
    const __nv_bfloat16* __restrict__ residual = nullptr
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

    const uint4* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * 128u + lane) : nullptr;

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
            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
            uint32_t prev0 = 0u, prev1 = 0u;

            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                uint4 m0v = __ldg(w_ptr + half_i * 64);
                uint4 m1v = __ldg(w_ptr + half_i * 64 + 32);
                uint32_t w0_arr[4] = {m0v.x, m0v.y, m0v.z, m0v.w};
                uint32_t w1_arr[4] = {m1v.x, m1v.y, m1v.z, m1v.w};

                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int sub = half_i * 4 + s;
                    int off = (sub << 4) + (tid_g << 1);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);

                    uint32_t w0 = w0_arr[s];
                    uint32_t x0 = w0 & 255u, x1 = (w0 >> 8) & 255u, x2 = (w0 >> 16) & 255u, x3 = w0 >> 24;
                    uint32_t a0 = s_cb[((prev0 & 3u) << 8) | x0];
                    uint32_t a1 = s_cb[((x0 & 3u) << 8) | x1];
                    uint32_t a2 = s_cb[((x1 & 3u) << 8) | x2];
                    uint32_t a3 = s_cb[((x2 & 3u) << 8) | x3];
                    prev0 = x3;
                    mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);

                    uint32_t w1 = w1_arr[s];
                    uint32_t y0 = w1 & 255u, y1 = (w1 >> 8) & 255u, y2 = (w1 >> 16) & 255u, y3 = w1 >> 24;
                    uint32_t e0 = s_cb[((prev1 & 3u) << 8) | y0];
                    uint32_t e1 = s_cb[((y0 & 3u) << 8) | y1];
                    uint32_t e2 = s_cb[((y1 & 3u) << 8) | y2];
                    uint32_t e3 = s_cb[((y2 & 3u) << 8) | y3];
                    prev1 = y3;
                    mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);

                    if (N_TOK == 16) {
                        uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]);
                        uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]);
                        mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);
                        mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);
                    }
                }
            }
            w_ptr += 128;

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
        if (DIRECT_BF16) {
            store_accum_rowsc<N_TOK, HAS_RES>(Y_bf16, Y_fp32, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
        } else {
            store_accum<N_TOK>(Y_fp32, M, n_act, k_splits, scale, m32, group_id, tid_g,
                f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
                g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
        }
    }
}

extern "C" __global__ void trellis2d_r4_n8(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r4_impl<8, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r4_n16(const uint4* W, const uint32_t* C, const half* X, float* Y, int M, int K, int n_act, int ks, float sc) {
    trellis2d_r4_impl<16, false>(W, C, X, Y, nullptr, nullptr, M, K, n_act, ks, sc);
}
extern "C" __global__ void trellis2d_r4_bf16_n8(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r4_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r4_bf16_n16(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks) {
    trellis2d_r4_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f);
}
extern "C" __global__ void trellis2d_r4_bf16_n8_res(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r4_impl<8, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}
extern "C" __global__ void trellis2d_r4_bf16_n16_res(const uint4* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb, const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res) {
    trellis2d_r4_impl<16, true, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, 1.0f, res);
}


// ===========================================================================
// FAST DEQUANTIZE TO ROW-SCALED FP16 FOR HIGH-THROUGHPUT cuBLAS PREFILL (B >= 32)
// Grid: (ceil(M/32) * (K/128) + 3) / 4 blocks, 128 threads (4 warps/block).
// Each warp decodes one (32 x 128) tile directly into W_out (M, K) FP16 with row_scale folded in.
// ===========================================================================
static __device__ __forceinline__ uint32_t scale_half2(uint32_t h2_u32, __half2 sc2) {
    __half2 v = *reinterpret_cast<__half2*>(&h2_u32);
    __half2 r = __hmul2(v, sc2);
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ void store_mma_quad(
    uint32_t* __restrict__ W_out_u32, // (M, K/2) half2
    int M, int K_h2, int r0, int r1, int k_h2_base,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    __half2 s0, __half2 s1
) {
    if (r0 < M) {
        W_out_u32[(size_t)r0 * K_h2 + k_h2_base]     = scale_half2(a0, s0);
        W_out_u32[(size_t)r0 * K_h2 + k_h2_base + 4] = scale_half2(a2, s0);
    }
    if (r1 < M) {
        W_out_u32[(size_t)r1 * K_h2 + k_h2_base]     = scale_half2(a1, s1);
        W_out_u32[(size_t)r1 * K_h2 + k_h2_base + 4] = scale_half2(a3, s1);
    }
}

extern "C" __global__ void trellis2d_dequant_r2_fp16(
    const uint4* __restrict__ W_packed,
    const uint32_t* __restrict__ cb256,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {
    __shared__ uint32_t s_cb[256];
    int tid = threadIdx.x;
    s_cb[tid] = cb256[tid];
    s_cb[tid + 128] = cb256[tid + 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint4* w_ptr = W_packed + (size_t)tile_id * 64u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        __half2 s0 = __float2half2_rn((r0 < M) ? row_scale[r0] : 0.f);
        __half2 s1 = __float2half2_rn((r1 < M) ? row_scale[r1] : 0.f);
        uint4 mv = __ldg(w_ptr + mt * 32);
        uint32_t w_arr[4] = {mv.x, mv.y, mv.z, mv.w};
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t hw = (w_arr[sub >> 1] >> ((sub & 1) << 4)) & 0xFFFFu;
            uint32_t x0 = hw & 15u, x1 = (hw >> 4) & 15u, x2 = (hw >> 8) & 15u, x3 = hw >> 12;
            uint32_t a0 = s_cb[(prev << 4) | x0];
            uint32_t a1 = s_cb[(x0 << 4) | x1];
            uint32_t a2 = s_cb[(x1 << 4) | x2];
            uint32_t a3 = s_cb[(x2 << 4) | x3];
            prev = x3;
            store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3, s0, s1);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r25_fp16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb1024,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {
    __shared__ uint32_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 320u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        __half2 s0 = __float2half2_rn((r0 < M) ? row_scale[r0] : 0.f);
        __half2 s1 = __float2half2_rn((r1 < M) ? row_scale[r1] : 0.f);
        const uint32_t* wp = w_ptr + mt * 160;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64), w3 = __ldg(wp + 96), w4 = __ldg(wp + 128);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFu;
        ch[1] = (w0 >> 20) | ((w1 & 0xFFu) << 12);
        ch[2] = (w1 >> 8) & 0xFFFFFu;
        ch[3] = (w1 >> 28) | ((w2 & 0xFFFFu) << 4);
        ch[4] = (w2 >> 16) | ((w3 & 0xFu) << 16);
        ch[5] = (w3 >> 4) & 0xFFFFFu;
        ch[6] = (w3 >> 24) | ((w4 & 0xFFFu) << 8);
        ch[7] = (w4 >> 12) & 0xFFFFFu;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 31u, x1 = (c >> 5) & 31u, x2 = (c >> 10) & 31u, x3 = (c >> 15) & 31u;
            uint32_t a0 = s_cb[(prev << 5) | x0];
            uint32_t a1 = s_cb[(x0 << 5) | x1];
            uint32_t a2 = s_cb[(x1 << 5) | x2];
            uint32_t a3 = s_cb[(x2 << 5) | x3];
            prev = x3;
            store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3, s0, s1);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r3_fp16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb1024,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {
    __shared__ uint32_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 384u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        __half2 s0 = __float2half2_rn((r0 < M) ? row_scale[r0] : 0.f);
        __half2 s1 = __float2half2_rn((r1 < M) ? row_scale[r1] : 0.f);
        const uint32_t* wp = w_ptr + mt * 192;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64);
        uint32_t w3 = __ldg(wp + 96), w4 = __ldg(wp + 128), w5 = __ldg(wp + 160);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFFu;
        ch[1] = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        ch[2] = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        ch[3] = w2 >> 8;
        ch[4] = w3 & 0xFFFFFFu;
        ch[5] = (w3 >> 24) | ((w4 & 0xFFFFu) << 8);
        ch[6] = (w4 >> 16) | ((w5 & 0xFFu) << 16);
        ch[7] = w5 >> 8;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 63u, x1 = (c >> 6) & 63u, x2 = (c >> 12) & 63u, x3 = (c >> 18) & 63u;
            uint32_t a0 = s_cb[((prev & 15u) << 6) | x0];
            uint32_t a1 = s_cb[((x0 & 15u) << 6) | x1];
            uint32_t a2 = s_cb[((x1 & 15u) << 6) | x2];
            uint32_t a3 = s_cb[((x2 & 15u) << 6) | x3];
            prev = x3;
            store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3, s0, s1);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r35_fp16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb1024,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {
    __shared__ uint32_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 448u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        __half2 s0 = __float2half2_rn((r0 < M) ? row_scale[r0] : 0.f);
        __half2 s1 = __float2half2_rn((r1 < M) ? row_scale[r1] : 0.f);
        const uint32_t* wp = w_ptr + mt * 224;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64), w3 = __ldg(wp + 96);
        uint32_t w4 = __ldg(wp + 128), w5 = __ldg(wp + 160), w6 = __ldg(wp + 192);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFFFu;
        ch[1] = (w0 >> 28) | ((w1 & 0xFFFFFFu) << 4);
        ch[2] = (w1 >> 24) | ((w2 & 0xFFFFFu) << 8);
        ch[3] = (w2 >> 20) | ((w3 & 0xFFFFu) << 12);
        ch[4] = (w3 >> 16) | ((w4 & 0xFFFu) << 16);
        ch[5] = (w4 >> 12) | ((w5 & 0xFFu) << 20);
        ch[6] = (w5 >> 8)  | ((w6 & 0xFu) << 24);
        ch[7] = (w6 >> 4)  & 0xFFFFFFFu;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 127u, x1 = (c >> 7) & 127u, x2 = (c >> 14) & 127u, x3 = (c >> 21) & 127u;
            uint32_t a0 = s_cb[((prev & 7u) << 7) | x0];
            uint32_t a1 = s_cb[((x0 & 7u) << 7) | x1];
            uint32_t a2 = s_cb[((x1 & 7u) << 7) | x2];
            uint32_t a3 = s_cb[((x2 & 7u) << 7) | x3];
            prev = x3;
            store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3, s0, s1);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r4_fp16(
    const uint4* __restrict__ W_packed,
    const uint32_t* __restrict__ cb1024,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {
    __shared__ uint32_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint4* w_ptr = W_packed + (size_t)tile_id * 128u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        __half2 s0 = __float2half2_rn((r0 < M) ? row_scale[r0] : 0.f);
        __half2 s1 = __float2half2_rn((r1 < M) ? row_scale[r1] : 0.f);
        uint32_t prev = 0u;
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            uint4 mv = __ldg(w_ptr + half_i * 64 + mt * 32);
            uint32_t w_arr[4] = {mv.x, mv.y, mv.z, mv.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int sub = half_i * 4 + s;
                uint32_t w = w_arr[s];
                uint32_t x0 = w & 255u, x1 = (w >> 8) & 255u, x2 = (w >> 16) & 255u, x3 = w >> 24;
                uint32_t a0 = s_cb[((prev & 3u) << 8) | x0];
                uint32_t a1 = s_cb[((x0 & 3u) << 8) | x1];
                uint32_t a2 = s_cb[((x1 & 3u) << 8) | x2];
                uint32_t a3 = s_cb[((x2 & 3u) << 8) | x3];
                prev = x3;
                store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3, s0, s1);
            }
        }
    }
}


// ===========================================================================
// FUSED BF16 ELEMENTWISE & RMSNORM KERNELS (Eliminates ~1,800 PyTorch kernels/step)
// ===========================================================================
extern "C" __global__ void rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ X,         // (B, D)
    const __nv_bfloat16* __restrict__ W,         // (D,) or nullptr
    const __nv_bfloat16* __restrict__ residual,  // (B, D) or nullptr (if non-null: out = residual + norm(X))
    __nv_bfloat16* __restrict__ Y,               // (B, D)
    int B, int D, float eps
) {
    // 1 block per row b in 0..B-1, 256 threads (8 warps)
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* x_row = X + (size_t)b * D;
    __nv_bfloat16* y_row = Y + (size_t)b * D;

    float sum_sq = 0.0f;
    // Vectorized bfloat162 loads when D is even
    int D2 = D >> 1;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_row);
    for (int i = tid; i < D2; i += 256) {
        float2 f = __bfloat1622float2(x2[i]);
        sum_sq += f.x * f.x + f.y * f.y;
    }

    // Warp + block reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    __shared__ float s_warp[8];
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_warp[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];

    const __nv_bfloat162* w2 = (W != nullptr) ? reinterpret_cast<const __nv_bfloat162*>(W) : nullptr;
    const __nv_bfloat162* r2 = (residual != nullptr) ? reinterpret_cast<const __nv_bfloat162*>(residual + (size_t)b * D) : nullptr;
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(y_row);

    for (int i = tid; i < D2; i += 256) {
        float2 f = __bfloat1622float2(x2[i]);
        f.x *= inv_rms;
        f.y *= inv_rms;
        if (w2 != nullptr) {
            float2 wf = __bfloat1622float2(w2[i]);
            f.x *= wf.x;
            f.y *= wf.y;
        }
        if (r2 != nullptr) {
            float2 rf = __bfloat1622float2(r2[i]);
            f.x += rf.x;
            f.y += rf.y;
        }
        y2[i] = __float22bfloat162_rn(f);
    }
}

extern "C" __global__ void silu_mul_bf16(
    const __nv_bfloat16* __restrict__ GU,  // (B, 2*H) contiguous [gate | up]
    __nv_bfloat16* __restrict__ Y,         // (B, H)
    int B, int H
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t H2 = (size_t)(H >> 1);
    size_t tot2 = (size_t)B * H2;
    if (idx >= tot2) return;
    size_t b = idx / H2;
    size_t j = idx - b * H2;
    const __nv_bfloat162* gu2 = reinterpret_cast<const __nv_bfloat162*>(GU + b * (size_t)(2 * H));
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(Y + b * (size_t)H);
    float2 g = __bfloat1622float2(gu2[j]);
    float2 u = __bfloat1622float2(gu2[j + H2]);
    float2 r;
    r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    y2[j] = __float22bfloat162_rn(r);
}

extern "C" __global__ void sigmoid_mul_bf16(
    const __nv_bfloat16* __restrict__ A,   // (B, D)
    const __nv_bfloat16* __restrict__ G,   // (B, D)
    __nv_bfloat16* __restrict__ Y,         // (B, D)
    int B, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot2 = (size_t)B * (size_t)(D >> 1);
    if (idx >= tot2) return;
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(A);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(G);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(Y);
    float2 af = __bfloat1622float2(a2[idx]);
    float2 gf = __bfloat1622float2(g2[idx]);
    float2 r;
    r.x = af.x / (1.0f + expf(-gf.x));
    r.y = af.y / (1.0f + expf(-gf.y));
    y2[idx] = __float22bfloat162_rn(r);
}


// ===========================================================================
// BREAKTHROUGH 1: FUSED QKV-SPLIT + QK-RMSNORM + SCALE + ROPE + KV-SCATTER
// Replaces ~25 PyTorch ops/layer with ONE kernel for BOTH prefill and decode!
// Grid: L * (H_q + H_kv) blocks, 128 threads (1 thread per head_dim element d in 0..127).
// ===========================================================================
extern "C" __global__ void qkv_norm_rope_kv_bf16(
    const __nv_bfloat16* __restrict__ qkvg,     // (L, qkvg_stride) where [Q(H_q*128) | K(H_kv*128) | V(H_kv*128) | ...]
    const __nv_bfloat16* __restrict__ qk_w,     // (128,) or nullptr (for MuseGlimmerRMSNorm with_scale=False -> nullptr)
    const __nv_bfloat16* __restrict__ cos_t,    // (L, 128)
    const __nv_bfloat16* __restrict__ sin_t,    // (L, 128)
    const long long* __restrict__ write_idx,      // (L,) KV cache slot index per token, or nullptr (uses pos0 + t)
    __nv_bfloat16* __restrict__ Q_out,          // (H_q, L, 128)
    __nv_bfloat16* __restrict__ K_cache,        // (H_kv, M_SEQ, 128)
    __nv_bfloat16* __restrict__ V_cache,        // (H_kv, M_SEQ, 128)
    int L, int H_q, int H_kv, int qkvg_stride, int M_SEQ, int pos0,
    int do_rope, float qk_scale, float eps
) {
    int n_tot_h = H_q + H_kv;
    int bid = blockIdx.x;
    int t = bid / n_tot_h;
    int h = bid - t * n_tot_h;
    if (t >= L) return;

    int d = threadIdx.x;  // 0..127
    int warp_id = d >> 5;
    int lane = d & 31;
    __shared__ float s_warp[4];
    __shared__ float s_val[128];

    const __nv_bfloat16* row = qkvg + (size_t)t * (size_t)qkvg_stride;

    if (h < H_q) {
        // Query head h
        float x = __bfloat162float(row[(size_t)h * 128u + d]);
        float sq = x * x;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) s_warp[warp_id] = sq;
        __syncthreads();
        float mean_sq = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f);
        float inv_rms = rsqrtf(mean_sq + eps);
        float v = x * inv_rms;
        if (qk_w != nullptr) v *= __bfloat162float(qk_w[d]);
        v *= qk_scale;

        if (do_rope) {
            s_val[d] = v;
            __syncthreads();
            float c = __bfloat162float(cos_t[(size_t)t * 128u + d]);
            float s = __bfloat162float(sin_t[(size_t)t * 128u + d]);
            float rot = (d < 64) ? -s_val[d + 64] : s_val[d - 64];
            v = v * c + rot * s;
        }
        Q_out[((size_t)h * (size_t)L + (size_t)t) * 128u + d] = __float2bfloat16(v);
    } else {
        // KV head kv_h = h - H_q: normalize + RoPE K, and scatter BOTH K and V into cache!
        int kv_h = h - H_q;
        int dst_slot = (write_idx != nullptr) ? (int)write_idx[t] : (pos0 + t);
        size_t kv_off = ((size_t)kv_h * (size_t)M_SEQ + (size_t)dst_slot) * 128u + d;

        float x = __bfloat162float(row[((size_t)H_q + (size_t)kv_h) * 128u + d]);
        float sq = x * x;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
        if (lane == 0) s_warp[warp_id] = sq;
        __syncthreads();
        float mean_sq = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f);
        float inv_rms = rsqrtf(mean_sq + eps);
        float v = x * inv_rms;
        if (qk_w != nullptr) v *= __bfloat162float(qk_w[d]);

        if (do_rope) {
            s_val[d] = v;
            __syncthreads();
            float c = __bfloat162float(cos_t[(size_t)t * 128u + d]);
            float s = __bfloat162float(sin_t[(size_t)t * 128u + d]);
            float rot = (d < 64) ? -s_val[d + 64] : s_val[d - 64];
            v = v * c + rot * s;
        }
        K_cache[kv_off] = __float2bfloat16(v);
        // Copy V directly in the same block (zero extra launch!)
        V_cache[kv_off] = row[((size_t)H_q + (size_t)H_kv + (size_t)kv_h) * 128u + d];
    }
}

// ===========================================================================
// BREAKTHROUGH 2: ZERO-COPY PREFILL FP16 -> BF16 FUSED SILU*MUL
// Reads cuBLAS FP16 output of gu_proj directly without an intermediate FP16->BF16 pass!
// ===========================================================================
extern "C" __global__ void silu_mul_fp16_to_bf16(
    const __half* __restrict__ GU,  // (B, 2*H) contiguous FP16 [gate | up]
    __nv_bfloat16* __restrict__ Y,  // (B, H) BF16
    int B, int H
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t H2 = (size_t)(H >> 1);
    size_t tot2 = (size_t)B * H2;
    if (idx >= tot2) return;
    size_t b = idx / H2;
    size_t j = idx - b * H2;
    const __half2* gu2 = reinterpret_cast<const __half2*>(GU + b * (size_t)(2 * H));
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(Y + b * (size_t)H);
    float2 g = __half22float2(gu2[j]);
    float2 u = __half22float2(gu2[j + H2]);
    float2 r;
    r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    y2[j] = __float22bfloat162_rn(r);
}


// ===========================================================================
// FUSED 3D MoE TRELLIS2D KERNEL (3.0 bpw, mode=4, 1-sided RHT, direct BF16)
// Grid: (n_pairs * n_m_blks) blocks, 128 threads (4 warps, 32 rows/warp = 128 rows/CTA).
// Each CTA computes 128 output rows of Y[p, :] = (W[expert_ids[p]] @ X[tok_ids[p]]) * row_scale[expert_ids[p]]
// Zero Python loops, zero atomicAdd, 100% CUDA Graph compatible!
// ===========================================================================
static __device__ __forceinline__ float h2_dot(uint32_t a_u32, uint32_t x_u32) {
    __half2 a = *reinterpret_cast<const __half2*>(&a_u32);
    __half2 x = *reinterpret_cast<const __half2*>(&x_u32);
    float2 af = __half22float2(a);
    float2 xf = __half22float2(x);
    return fmaf(af.x, xf.x, af.y * xf.y);
}

extern "C" __global__ void trellis2d_moe_r3_bf16(
    const uint32_t* __restrict__ W_packed,   // (E, n_m32, n_k128, 2, 6, 32) uint32
    const uint32_t* __restrict__ cb1024,     // (1024,) uint32 half2 LUT
    const float* __restrict__ row_scale,     // (E, N) float32
    const uint32_t* __restrict__ X_h2,       // (B_in, K/2) half2 (RHT-transformed)
    const int* __restrict__ expert_ids,      // (n_pairs,) int32
    const int* __restrict__ tok_ids,         // (n_pairs,) int32 (or nullptr -> tok_id = p)
    __nv_bfloat16* __restrict__ Y_out,       // (n_pairs, N) BF16
    int n_pairs, int N, int K
) {
    __shared__ uint32_t s_cb[1024];
    __shared__ uint32_t s_X[1024];  // Up to K=2048 (1024 half2 = 4 KB) preloaded ONCE!

    int n_m32 = (N + 31) >> 5;
    int n_m_blks = (n_m32 + 3) >> 2;
    int bid = blockIdx.x;
    int p = bid / n_m_blks;
    int m_blk = bid - p * n_m_blks;
    if (p >= n_pairs) return;

    int tid = threadIdx.x;
    int e = expert_ids[p];
    int tok = (tok_ids != nullptr) ? tok_ids[p] : p;
    int n_k128 = K >> 7;
    int K_h2 = K >> 1;
    const uint32_t* x_row = X_h2 + (size_t)tok * (size_t)K_h2;

    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    for (int i = tid; i < K_h2; i += 128) s_X[i] = x_row[i];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m32 = (m_blk << 2) + wid;
    int m0 = m32 << 5;
    if (m32 >= n_m32) return;

    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * 384u;
    const uint32_t* w_base = W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * 384u + lane;

    float acc0_0 = 0.0f, acc1_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f;

    for (int kt = 0; kt < n_k128; ++kt) {
        const uint32_t* sx_tile = s_X + (kt << 6);
        const uint32_t* w_ptr = w_base + (size_t)kt * 384u;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t* wp = w_ptr + mt * 192;
            uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64);
            uint32_t w3 = __ldg(wp + 96), w4 = __ldg(wp + 128), w5 = __ldg(wp + 160);
            uint32_t ch[8];
            ch[0] = w0 & 0xFFFFFFu;
            ch[1] = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
            ch[2] = (w1 >> 16) | ((w2 & 0xFFu) << 16);
            ch[3] = w2 >> 8;
            ch[4] = w3 & 0xFFFFFFu;
            ch[5] = (w3 >> 24) | ((w4 & 0xFFFFu) << 8);
            ch[6] = (w4 >> 16) | ((w5 & 0xFFu) << 16);
            ch[7] = w5 >> 8;

            __half2 h_r0 = __float2half2_rn(0.0f);
            __half2 h_r1 = __float2half2_rn(0.0f);
            uint32_t prev = 0u;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                uint32_t c = ch[sub];
                uint32_t x0 = c & 63u, x1 = (c >> 6) & 63u, x2 = (c >> 12) & 63u, x3 = (c >> 18) & 63u;
                uint32_t w_a0 = s_cb[((prev & 15u) << 6) | x0];
                uint32_t w_a1 = s_cb[((x0 & 15u) << 6) | x1];
                uint32_t w_a2 = s_cb[((x1 & 15u) << 6) | x2];
                uint32_t w_a3 = s_cb[((x2 & 15u) << 6) | x3];
                prev = x3;

                uint32_t xv0 = sx_tile[(sub << 3) + tid_g];
                uint32_t xv1 = sx_tile[(sub << 3) + tid_g + 4];
                h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&w_a0), *reinterpret_cast<const __half2*>(&xv0), h_r0);
                h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&w_a2), *reinterpret_cast<const __half2*>(&xv1), h_r0);
                h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&w_a1), *reinterpret_cast<const __half2*>(&xv0), h_r1);
                h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&w_a3), *reinterpret_cast<const __half2*>(&xv1), h_r1);
            }
            float2 f0 = __half22float2(h_r0);
            float2 f1 = __half22float2(h_r1);
            if (mt == 0) { acc0_0 += f0.x + f0.y; acc1_0 += f1.x + f1.y; }
            else         { acc0_1 += f0.x + f0.y; acc1_1 += f1.x + f1.y; }
        }
    }

    if (m32 >= n_m32) return;

    // Reduce across tid_g in 0..3 (4 lanes own each row's K-slice)
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        acc0_0 += __shfl_xor_sync(0xffffffffu, acc0_0, off);
        acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, off);
        acc0_1 += __shfl_xor_sync(0xffffffffu, acc0_1, off);
        acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, off);
    }

    if (tid_g == 0) {
        const float* rs = row_scale + (size_t)e * (size_t)N;
        __nv_bfloat16* y_row = Y_out + (size_t)p * (size_t)N;
        int r00 = m0 + gid;
        int r01 = r00 + 8;
        int r10 = m0 + 16 + gid;
        int r11 = r10 + 8;
        if (r00 < N) y_row[r00] = __float2bfloat16(acc0_0 * rs[r00]);
        if (r01 < N) y_row[r01] = __float2bfloat16(acc1_0 * rs[r01]);
        if (r10 < N) y_row[r10] = __float2bfloat16(acc0_1 * rs[r10]);
        if (r11 < N) y_row[r11] = __float2bfloat16(acc1_1 * rs[r11]);
    }
}


// ===========================================================================
// ULTRA-FAST REGISTER + WARP-SHUFFLE RHT PRE-GEMM & FUSED ACTIVATION KERNELS
// Zero SMEM / zero __syncthreads() for b_k=512 (1 warp per 512-block).
// Only 2 __syncthreads() per pass for b_k=4096 (8 warps per 4096-block).
// ===========================================================================
static __device__ __forceinline__ void fwht16_reg(float r[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = r[i], b = r[i+1]; r[i] = a + b; r[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = r[i], b0 = r[i+2]; r[i] = a0 + b0; r[i+2] = a0 - b0;
        float a1 = r[i+1], b1 = r[i+3]; r[i+1] = a1 + b1; r[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = r[i+j], b = r[i+j+4]; r[i+j] = a + b; r[i+j+4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = r[j], b = r[j+8]; r[j] = a + b; r[j+8] = a - b;
    }
}

static __device__ __forceinline__ void fwht32_warp(float r[16], int lane) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = r[i];
        #pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, h);
            v = (lane & h) ? (o - v) : (v + o);
        }
        r[i] = v;
    }
}

static __device__ __forceinline__ void fwht8_across_warps(float r[16], float* smem, int warp, int lane) {
    int base = (warp << 9) + (lane << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) smem[base + i] = r[i];
    __syncthreads();
    int tid = (warp << 5) + lane;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int col = tid + (pass << 8);
        float v[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) v[w] = smem[(w << 9) + col];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            float a0 = v[i], b0 = v[i+2]; v[i] = a0 + b0; v[i+2] = a0 - b0;
            float a1 = v[i+1], b1 = v[i+3]; v[i+1] = a1 + b1; v[i+3] = a1 - b1;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float a = v[j], b = v[j+4]; v[j] = a + b; v[j+4] = a - b; }
        #pragma unroll
        for (int w = 0; w < 8; ++w) smem[(w << 9) + col] = v[w];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = smem[base + i];
}

static __device__ __forceinline__ void fwht4_across_warps(float r[16], float* smem, int warp, int lane) {
    int base = (warp << 9) + (lane << 4);
    #pragma unroll
    for (int i = 0; i < 16; ++i) smem[base + i] = r[i];
    __syncthreads();
    int tid = (warp << 5) + lane;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int col = tid + (pass << 7);
        float v0 = smem[col];
        float v1 = smem[512 + col];
        float v2 = smem[1024 + col];
        float v3 = smem[1536 + col];
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        smem[col]        = a0 + a2;
        smem[512 + col]  = a1 + a3;
        smem[1024 + col] = a0 - a2;
        smem[1536 + col] = a1 - a3;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = smem[base + i];
    __syncthreads();
}

extern "C" __global__ void rht_pre_fast_2048(
    const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ pre_scale,  // (K,) = col_inv[perm_k[col]] * s1[col % 2048]
    const int* __restrict__ perm_k32,     // (K,) int32 or nullptr
    const float* __restrict__ s2_scaled,  // (2048,) = s2[i] * (1/sqrt(2048))
    half* __restrict__ X_out,             // (B, K)
    int B, int K
) {
    __shared__ float smem[2048];
    int n_blks = K >> 11;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_base = (warp << 9) + (lane << 4);
    int col_base = (blk << 11) + local_base;
    const __nv_bfloat16* x_row = X_in + (size_t)row * (size_t)K;

    float r[16];
    if (perm_k32 != nullptr) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = col_base + i;
            r[i] = __bfloat162float(x_row[perm_k32[col]]) * pre_scale[col];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = col_base + i;
            r[i] = __bfloat162float(x_row[col]) * pre_scale[col];
        }
    }

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, smem, warp, lane);

    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[local_base + i];

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, smem, warp, lane);

    const float inv_s = 0.02209708691207961f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * (size_t)K + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

extern "C" __global__ void silu_mul_rht_fast_2048(
    const __nv_bfloat16* __restrict__ GU_in,  // (B, 2*K) [gate(K) | up(K)]
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,                 // (B, K)
    int B, int K
) {
    __shared__ float smem[2048];
    int n_blks = K >> 11;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_base = (warp << 9) + (lane << 4);
    int col_base = (blk << 11) + local_base;
    const __nv_bfloat16* g_row = GU_in + (size_t)row * (size_t)(2 * K);
    const __nv_bfloat16* u_row = g_row + K;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = col_base + i;
        int src = (perm_k32 != nullptr) ? perm_k32[col] : col;
        float g = __bfloat162float(g_row[src]);
        float u = __bfloat162float(u_row[src]);
        r[i] = (g / (1.0f + __expf(-g))) * u * pre_scale[col];
    }

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, smem, warp, lane);

    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[local_base + i];

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, smem, warp, lane);

    const float inv_s = 0.02209708691207961f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * (size_t)K + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// Helper: 1-barrier block-wide RMSNorm inv_rms broadcast with vectorized BF16x2 load into s_h.
// Requires K even, nt power-of-two in {128, 256}. Returns inv_rms in every thread after 1 __syncthreads().
static __device__ __forceinline__ float rmsnorm_load_bfloat162(
    const __nv_bfloat16* __restrict__ h_row,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ s_h,
    float s_sum[8],
    int K, int zero_centered, int tid, int nt
) {
    int K2 = K >> 1;
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(h_row);
    const __nv_bfloat162* w2 = (norm_weight != nullptr) ? reinterpret_cast<const __nv_bfloat162*>(norm_weight) : nullptr;
    float2* sh2 = reinterpret_cast<float2*>(s_h);
    float sq = 0.0f;
    for (int i = tid; i < K2; i += nt) {
        float2 hv = __bfloat1622float2(__ldg(h2 + i));
        sq += hv.x * hv.x + hv.y * hv.y;
        float2 wv = (w2 != nullptr) ? __bfloat1622float2(__ldg(w2 + i)) : make_float2(1.0f, 1.0f);
        if (zero_centered && w2 != nullptr) { wv.x += 1.0f; wv.y += 1.0f; }
        sh2[i] = make_float2(hv.x * wv.x, hv.y * wv.y);
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    return s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + ((nt > 128) ? (s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7]) : 0.0f);
}

// Specialized lean RMSNorm+RHT kernels (minimal SMEM, vectorized loads, 1-barrier inv_rms broadcast).
// 512-block: K <= 4096 (even), 16 KB SMEM, 1 __syncthreads() TOTAL!
extern "C" __global__ void rmsnorm_rht_pre_fast_512(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,
    int B, int K, int b_k, float eps, int zero_centered
) {
    __shared__ float s_h[4096];
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = nt >> 5;

    float tot = rmsnorm_load_bfloat162(h_in + (size_t)row * (size_t)K, norm_weight, s_h, s_sum, K, zero_centered, tid, nt);
    float inv_rms = rsqrtf(tot / (float)K + eps);

    half* out_row = X_out + (size_t)row * (size_t)K;
    int n_blks = K >> 9;
    int s2_base = lane << 4;
    float s2_r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s2_r[i] = __ldg(s2_scaled + s2_base + i);
    for (int blk = warp; blk < n_blks; blk += n_warps) {
        int col_base = (blk << 9) + (lane << 4);
        float r[16];
        if (perm_k32 != nullptr) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int col = col_base + i;
                r[i] = s_h[__ldg(perm_k32 + col)] * inv_rms * __ldg(pre_scale + col);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int col = col_base + i;
                r[i] = s_h[col] * inv_rms * __ldg(pre_scale + col);
            }
        }
        fwht16_reg(r);
        fwht32_warp(r, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[i] *= s2_r[i];
        fwht16_reg(r);
        fwht32_warp(r, lane);
        const float inv_s = 0.04419417382415922f;
        half2* out2 = reinterpret_cast<half2*>(out_row + col_base);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
        }
    }
}

// 2048-block: K == 2048, 8 KB SMEM (s_h reused as fwht4 scratch), 128 threads (4 warps).
extern "C" __global__ void rmsnorm_rht_pre_fast_2048(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,
    int B, int K, int b_k, float eps, int zero_centered
) {
    __shared__ float s_h[2048];
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int local_base = (warp << 9) + (lane << 4);

    float tot = rmsnorm_load_bfloat162(h_in + (size_t)row * 2048u, norm_weight, s_h, s_sum, 2048, zero_centered, tid, 128);
    float inv_rms = rsqrtf(tot * (1.0f / 2048.0f) + eps);

    float r[16];
    if (perm_k32 != nullptr) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = local_base + i;
            r[i] = s_h[__ldg(perm_k32 + col)] * inv_rms * __ldg(pre_scale + col);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = local_base + i;
            r[i] = s_h[col] * inv_rms * __ldg(pre_scale + col);
        }
    }
    __syncthreads();
    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, s_h, warp, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= __ldg(s2_scaled + local_base + i);
    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht4_across_warps(r, s_h, warp, lane);
    const float inv_s = 0.02209708691207961f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * 2048u + local_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// 4096-block: K == 4096, 16 KB SMEM (s_h reused as fwht8 scratch), 256 threads (8 warps).
extern "C" __global__ void rmsnorm_rht_pre_fast_4096(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,
    int B, int K, int b_k, float eps, int zero_centered
) {
    __shared__ float s_h[4096];
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int local_base = (warp << 9) + (lane << 4);

    float tot = rmsnorm_load_bfloat162(h_in + (size_t)row * 4096u, norm_weight, s_h, s_sum, 4096, zero_centered, tid, 256);
    float inv_rms = rsqrtf(tot * (1.0f / 4096.0f) + eps);

    float r[16];
    if (perm_k32 != nullptr) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = local_base + i;
            r[i] = s_h[__ldg(perm_k32 + col)] * inv_rms * __ldg(pre_scale + col);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int col = local_base + i;
            r[i] = s_h[col] * inv_rms * __ldg(pre_scale + col);
        }
    }
    __syncthreads();
    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, s_h, warp, lane);
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= __ldg(s2_scaled + local_base + i);
    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, s_h, warp, lane);
    const float inv_s = 0.015625f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * 4096u + local_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// Fused RMSNorm (standard w or zero-centered 1+w) + perm_k + col_inv + fast WHT (b_k in {512, 2048, 4096}).
// Grid: (B,). Block: 128 threads for b_k==2048, 256 threads for b_k in {512, 4096}.
// Static SMEM: 32 KB (s_h[8192]) + 8 KB (s_fwht[2048]) + 32 B (s_sum[8]) = 40.03 KB <= 48 KB.
// Caller invariant: K <= 8192, and when b_k == 4096, K == 4096 (so s_h can be reused for fwht8).
extern "C" __global__ void rmsnorm_rht_pre_fast_bf16(
    const __nv_bfloat16* __restrict__ h_in,        // (B, K)
    const __nv_bfloat16* __restrict__ norm_weight, // (K,) or nullptr
    const float* __restrict__ pre_scale,           // (K,) = col_inv[perm_k[col]] * s1[col % b_k]
    const int* __restrict__ perm_k32,              // (K,) int32 or nullptr
    const float* __restrict__ s2_scaled,           // (b_k,) = s2[i] * (1/sqrt(b_k))
    half* __restrict__ X_out,                      // (B, K)
    int B, int K, int b_k,
    float eps, int zero_centered
) {
    __shared__ float s_h[8192];
    __shared__ float s_fwht[2048];
    __shared__ float s_sum[8];

    int row = blockIdx.x;
    if (row >= B) return;

    int tid = threadIdx.x;
    int nt = blockDim.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = nt >> 5;

    const __nv_bfloat16* h_row = h_in + (size_t)row * (size_t)K;
    float sq = 0.0f;
    for (int i = tid; i < K; i += nt) {
        float hv = __bfloat162float(h_row[i]);
        sq += hv * hv;
        float wv = (norm_weight != nullptr) ? __bfloat162float(norm_weight[i]) : 1.0f;
        if (zero_centered && norm_weight != nullptr) wv += 1.0f;
        s_h[i] = hv * wv;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < n_warps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_sum[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    half* out_row = X_out + (size_t)row * (size_t)K;
    if (b_k == 512) {
        int n_blks = K >> 9;
        for (int blk = warp; blk < n_blks; blk += n_warps) {
            int col_base = (blk << 9) + (lane << 4);
            float r[16];
            if (perm_k32 != nullptr) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int col = col_base + i;
                    r[i] = s_h[perm_k32[col]] * inv_rms * pre_scale[col];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int col = col_base + i;
                    r[i] = s_h[col] * inv_rms * pre_scale[col];
                }
            }
            fwht16_reg(r);
            fwht32_warp(r, lane);
            int s2_base = lane << 4;
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[s2_base + i];
            fwht16_reg(r);
            fwht32_warp(r, lane);
            const float inv_s = 0.04419417382415922f;
            half2* out2 = reinterpret_cast<half2*>(out_row + col_base);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
            }
        }
    } else if (b_k == 2048) {
        int n_blks = K >> 11;
        int local_base = (warp << 9) + (lane << 4);
        for (int blk = 0; blk < n_blks; ++blk) {
            int col_base = (blk << 11) + local_base;
            float r[16];
            if (perm_k32 != nullptr) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int col = col_base + i;
                    r[i] = s_h[perm_k32[col]] * inv_rms * pre_scale[col];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int col = col_base + i;
                    r[i] = s_h[col] * inv_rms * pre_scale[col];
                }
            }
            fwht16_reg(r);
            fwht32_warp(r, lane);
            fwht4_across_warps(r, s_fwht, warp, lane);
            #pragma unroll
            for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[local_base + i];
            fwht16_reg(r);
            fwht32_warp(r, lane);
            fwht4_across_warps(r, s_fwht, warp, lane);
            const float inv_s = 0.02209708691207961f;
            half2* out2 = reinterpret_cast<half2*>(out_row + col_base);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
            }
        }
    } else if (b_k == 4096) {
        int local_base = (warp << 9) + (lane << 4);
        float r[16];
        if (perm_k32 != nullptr) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int col = local_base + i;
                r[i] = s_h[perm_k32[col]] * inv_rms * pre_scale[col];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int col = local_base + i;
                r[i] = s_h[col] * inv_rms * pre_scale[col];
            }
        }
        __syncthreads();  // Finish all reads of s_h before reusing s_h as fwht8 scratch
        fwht16_reg(r);
        fwht32_warp(r, lane);
        fwht8_across_warps(r, s_h, warp, lane);
        #pragma unroll
        for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[local_base + i];
        fwht16_reg(r);
        fwht32_warp(r, lane);
        fwht8_across_warps(r, s_h, warp, lane);
        const float inv_s = 0.015625f;
        half2* out2 = reinterpret_cast<half2*>(out_row + local_base);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
        }
    }
}

// Gather 16 permuted, pre-scaled inputs with 16-byte loads of the index and scale tables. base is a multiple of 16.
static __device__ __forceinline__ void rht_gather16(
    float r[16], const __nv_bfloat16* x_row, const float* pre_scale, const int* perm_k32, int base
) {
    int4 pv[4]; float4 sv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sv[i] = reinterpret_cast<const float4*>(pre_scale + base)[i];
        pv[i] = perm_k32 ? reinterpret_cast<const int4*>(perm_k32 + base)[i]
                         : make_int4(base + 4 * i, base + 4 * i + 1, base + 4 * i + 2, base + 4 * i + 3);
    }
    __nv_bfloat16 xv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) xv[i] = x_row[(&pv[i >> 2].x)[i & 3]];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = __bfloat162float(xv[i]) * (&sv[i >> 2].x)[i & 3];
}
static __device__ __forceinline__ void rht_scale16(float r[16], const float* s2, int base) {
    float4 sv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) sv[i] = reinterpret_cast<const float4*>(s2 + base)[i];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= (&sv[i >> 2].x)[i & 3];
}
static __device__ __forceinline__ void rht_store16(half* out, const float r[16], float inv_s) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint4 o; half2* h = reinterpret_cast<half2*>(&o);
        #pragma unroll
        for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(r[8 * i + 2 * j] * inv_s, r[8 * i + 2 * j + 1] * inv_s);
        reinterpret_cast<uint4*>(out)[i] = o;
    }
}

// b_k = 1024 (model width 3072): one warp a block, 32 lanes x 2 x 16 registers. No shared memory, no barrier.
extern "C" __global__ void rht_pre_fast_1024(
    const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ pre_scale,  // (K,) = col_inv[perm_k[col]] * s1[col % 1024]
    const int* __restrict__ perm_k32,     // (K,) int32 or nullptr
    const float* __restrict__ s2_scaled,  // (1024,) = s2[i] * (1/sqrt(1024))
    half* __restrict__ X_out,             // (B, K)
    int B, int K
) {
    int n_blks = K >> 10;
    int warp_global = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_global >= B * n_blks) return;
    int row = warp_global / n_blks;
    int lane = threadIdx.x & 31;
    int col_base = ((warp_global - row * n_blks) << 10) + (lane << 4);
    const __nv_bfloat16* x_row = X_in + (size_t)row * K;

    float r[2][16];
    rht_gather16(r[0], x_row, pre_scale, perm_k32, col_base);
    rht_gather16(r[1], x_row, pre_scale, perm_k32, col_base + 512);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = r[0][i], b = r[1][i];
            r[0][i] = a + b; r[1][i] = a - b;
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            fwht16_reg(r[h]);
            fwht32_warp(r[h], lane);
            if (pass == 0) rht_scale16(r[h], s2_scaled, (h << 9) + (lane << 4));
        }
    }
    rht_store16(X_out + (size_t)row * K + col_base, r[0], 0.03125f);
    rht_store16(X_out + (size_t)row * K + col_base + 512, r[1], 0.03125f);
}

extern "C" __global__ void rht_pre_fast_512(
    const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ pre_scale,  // (K,) = col_inv[perm_k[col]] * s1[col % 512]
    const int* __restrict__ perm_k32,     // (K,) int32 or nullptr
    const float* __restrict__ s2_scaled,  // (512,) = s2[i] * (1/sqrt(512))
    half* __restrict__ X_out,             // (B, K)
    int B, int K
) {
    int n_blks = K >> 9;
    int warp_global = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_global >= B * n_blks) return;

    int row = warp_global / n_blks;
    int blk = warp_global - row * n_blks;
    int lane = threadIdx.x & 31;
    int col_base = (blk << 9) + (lane << 4);
    const __nv_bfloat16* x_row = X_in + (size_t)row * K;

    float r[16];
    rht_gather16(r, x_row, pre_scale, perm_k32, col_base);

    fwht16_reg(r);
    fwht32_warp(r, lane);

    int s2_base = lane << 4;
    rht_scale16(r, s2_scaled, s2_base);

    fwht16_reg(r);
    fwht32_warp(r, lane);

    const float inv_s = 0.04419417382415922f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * K + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

extern "C" __global__ void rht_pre_fast_4096(
    const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ pre_scale,  // (K,) = col_inv[perm_k[col]] * s1[col % 4096]
    const int* __restrict__ perm_k32,     // (K,) int32 or nullptr
    const float* __restrict__ s2_scaled,  // (4096,) = s2[i] * (1/64)
    half* __restrict__ X_out,             // (B, K)
    int B, int K
) {
    __shared__ float smem[4096];
    int n_blks = K >> 12;
    int row = blockIdx.x / n_blks;
    int blk = blockIdx.x - row * n_blks;
    if (row >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int local_base = (warp << 9) + (lane << 4);
    int col_base = (blk << 12) + local_base;
    const __nv_bfloat16* x_row = X_in + (size_t)row * K;

    float r[16];
    rht_gather16(r, x_row, pre_scale, perm_k32, col_base);

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, smem, warp, lane);

    rht_scale16(r, s2_scaled, local_base);

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, smem, warp, lane);

    rht_store16(X_out + (size_t)row * K + col_base, r, 0.015625f);
}

// Fused SiLU(gate) * up + perm_k + col_inv + 512-pt 2-pass RHT (BF16 input -> FP16 xp_buf)
extern "C" __global__ void silu_mul_rht_fast_512(
    const __nv_bfloat16* __restrict__ GU_in,  // (B, 2*K) [gate(K) | up(K)]
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,                 // (B, K)
    int B, int K
) {
    int n_blks = K >> 9;
    int warp_global = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_global >= B * n_blks) return;

    int row = warp_global / n_blks;
    int blk = warp_global - row * n_blks;
    int lane = threadIdx.x & 31;
    int col_base = (blk << 9) + (lane << 4);
    const __nv_bfloat16* g_row = GU_in + (size_t)row * (size_t)(2 * K);
    const __nv_bfloat16* u_row = g_row + K;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = col_base + i;
        int src = (perm_k32 != nullptr) ? perm_k32[col] : col;
        float g = __bfloat162float(g_row[src]);
        float u = __bfloat162float(u_row[src]);
        float v = (g / (1.0f + __expf(-g))) * u;
        r[i] = v * pre_scale[col];
    }

    fwht16_reg(r);
    fwht32_warp(r, lane);

    int s2_base = lane << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[s2_base + i];

    fwht16_reg(r);
    fwht32_warp(r, lane);

    const float inv_s = 0.04419417382415922f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * K + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// Fused SiLU(gate) * up + perm_k + col_inv + 512-pt 2-pass RHT (FP16 prefill input -> FP16 xp_buf)
extern "C" __global__ void silu_mul_fp16_rht_fast_512(
    const half* __restrict__ GU_in,           // (B, 2*K) FP16 from cuBLAS gu_proj
    const float* __restrict__ pre_scale,
    const int* __restrict__ perm_k32,
    const float* __restrict__ s2_scaled,
    half* __restrict__ X_out,                 // (B, K) FP16
    int B, int K
) {
    int n_blks = K >> 9;
    int warp_global = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (warp_global >= B * n_blks) return;

    int row = warp_global / n_blks;
    int blk = warp_global - row * n_blks;
    int lane = threadIdx.x & 31;
    int col_base = (blk << 9) + (lane << 4);
    const half* g_row = GU_in + (size_t)row * (size_t)(2 * K);
    const half* u_row = g_row + K;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = col_base + i;
        int src = (perm_k32 != nullptr) ? perm_k32[col] : col;
        float g = __half2float(g_row[src]);
        float u = __half2float(u_row[src]);
        float v = (g / (1.0f + __expf(-g))) * u;
        r[i] = v * pre_scale[col];
    }

    fwht16_reg(r);
    fwht32_warp(r, lane);

    int s2_base = lane << 4;
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[s2_base + i];

    fwht16_reg(r);
    fwht32_warp(r, lane);

    const float inv_s = 0.04419417382415922f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * K + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// Fused transpose(H_q, B, 128) + sigmoid(gate_strided) * attn_out + 4096-pt 2-pass RHT!
// Eliminates attn_out.transpose(1,2).contiguous(), gate_raw slice copy, sigmoid_mul_bf16, AND rht_pre_gemm_bf16!
extern "C" __global__ void sigmoid_mul_trans_rht_fast_4096(
    const __nv_bfloat16* __restrict__ A_hld,  // (H_q, B, 128) contiguous
    const __nv_bfloat16* __restrict__ G_base, // pointer to gate start in qkvg (row stride = g_stride)
    const float* __restrict__ pre_scale,      // (4096,)
    const int* __restrict__ perm_k32,         // (4096,) int32 or nullptr
    const float* __restrict__ s2_scaled,      // (4096,)
    half* __restrict__ X_out,                 // (B, 4096) FP16
    int B, int g_stride
) {
    __shared__ float smem[4096];
    int row = blockIdx.x;
    if (row >= B) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col_base = (warp << 9) + (lane << 4);
    const __nv_bfloat16* g_row = G_base + (size_t)row * (size_t)g_stride;

    float r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = col_base + i;
        int src = (perm_k32 != nullptr) ? perm_k32[col] : col;
        int h = src >> 7;
        int d = src & 127;
        float a = __bfloat162float(A_hld[((size_t)h * (size_t)B + (size_t)row) * 128u + d]);
        float g = __bfloat162float(g_row[src]);
        r[i] = (a / (1.0f + __expf(-g))) * pre_scale[col];
    }

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, smem, warp, lane);

    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] *= s2_scaled[col_base + i];

    fwht16_reg(r);
    fwht32_warp(r, lane);
    fwht8_across_warps(r, smem, warp, lane);

    const float inv_s = 0.015625f;
    half2* out2 = reinterpret_cast<half2*>(X_out + (size_t)row * 4096u + col_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2half2_rn(r[2*i] * inv_s, r[2*i+1] * inv_s);
    }
}

// Fast 1-pass Top-3 over (B, V) BF16 logits (replaces 403 us PyTorch radix gatherTopK with ~35 us kernel!)
// Grid: (B,), 256 threads (8 warps).
extern "C" __global__ void top3_bf16(
    const __nv_bfloat16* __restrict__ logits,  // (B, V)
    long long* __restrict__ out_idx,           // (B, 3) int64
    int B, int V
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* x = logits + (size_t)row * (size_t)V;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
    int i0 = 0, i1 = 0, i2 = 0;

    int V2 = V >> 1;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    for (int j = tid; j < V2; j += 256) {
        float2 f = __bfloat1622float2(x2[j]);
        int c0 = j << 1;
        if (f.x > v2) {
            if (f.x > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = f.x; i0 = c0; }
            else if (f.x > v1) { v2 = v1; i2 = i1; v1 = f.x; i1 = c0; }
            else { v2 = f.x; i2 = c0; }
        }
        int c1 = c0 + 1;
        if (f.y > v2) {
            if (f.y > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = f.y; i0 = c1; }
            else if (f.y > v1) { v2 = v1; i2 = i1; v1 = f.y; i1 = c1; }
            else { v2 = f.y; i2 = c1; }
        }
    }
    if ((V & 1) && tid == 0) {
        float val = __bfloat162float(x[V - 1]);
        if (val > v2) {
            if (val > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = V - 1; }
            else if (val > v1) { v2 = v1; i2 = i1; v1 = val; i1 = V - 1; }
            else { v2 = val; i2 = V - 1; }
        }
    }

    __shared__ float sv[256 * 3];
    __shared__ int si[256 * 3];
    sv[tid * 3 + 0] = v0; si[tid * 3 + 0] = i0;
    sv[tid * 3 + 1] = v1; si[tid * 3 + 1] = i1;
    sv[tid * 3 + 2] = v2; si[tid * 3 + 2] = i2;
    __syncthreads();

    // Tree reduction across 256 threads -> 32 -> 1
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            float a0 = sv[tid * 3 + 0], a1 = sv[tid * 3 + 1], a2 = sv[tid * 3 + 2];
            int ai0 = si[tid * 3 + 0], ai1 = si[tid * 3 + 1], ai2 = si[tid * 3 + 2];
            int other = (tid + stride) * 3;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                float bv = sv[other + k];
                int bi = si[other + k];
                if (bv > a2) {
                    if (bv > a0) { a2 = a1; ai2 = ai1; a1 = a0; ai1 = ai0; a0 = bv; ai0 = bi; }
                    else if (bv > a1) { a2 = a1; ai2 = ai1; a1 = bv; ai1 = bi; }
                    else { a2 = bv; ai2 = bi; }
                }
            }
            sv[tid * 3 + 0] = a0; si[tid * 3 + 0] = ai0;
            sv[tid * 3 + 1] = a1; si[tid * 3 + 1] = ai1;
            sv[tid * 3 + 2] = a2; si[tid * 3 + 2] = ai2;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_idx[row * 3 + 0] = (long long)si[0];
        out_idx[row * 3 + 1] = (long long)si[1];
        out_idx[row * 3 + 2] = (long long)si[2];
    }
}


// ===========================================================================
// W8A8 INT8 TENSOR CORE PREFILL KERNELS (2x Tensor Core TOPS on Ampere/Ada/Blackwell)
// ===========================================================================
static __device__ __forceinline__ void store_mma_quad_i8(
    uint16_t* __restrict__ W_out_u16, // (M, K/2) packed int8 pairs
    int M, int K_h2, int r0, int r1, int k_h2_base,
    uint16_t a0, uint16_t a1, uint16_t a2, uint16_t a3
) {
    if (r0 < M) {
        W_out_u16[(size_t)r0 * K_h2 + k_h2_base]     = a0;
        W_out_u16[(size_t)r0 * K_h2 + k_h2_base + 4] = a2;
    }
    if (r1 < M) {
        W_out_u16[(size_t)r1 * K_h2 + k_h2_base]     = a1;
        W_out_u16[(size_t)r1 * K_h2 + k_h2_base + 4] = a3;
    }
}

extern "C" __global__ void trellis2d_dequant_r2_i8(
    const uint4* __restrict__ W_packed,
    const uint16_t* __restrict__ cb256,
    uint16_t* __restrict__ W_out_u16,
    int M, int K
) {
    __shared__ uint16_t s_cb[256];
    int tid = threadIdx.x;
    s_cb[tid] = cb256[tid];
    s_cb[tid + 128] = cb256[tid + 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint4* w_ptr = W_packed + (size_t)tile_id * 64u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        uint4 mv = __ldg(w_ptr + mt * 32);
        uint32_t w_arr[4] = {mv.x, mv.y, mv.z, mv.w};
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t hw = (w_arr[sub >> 1] >> ((sub & 1) << 4)) & 0xFFFFu;
            uint32_t x0 = hw & 15u, x1 = (hw >> 4) & 15u, x2 = (hw >> 8) & 15u, x3 = hw >> 12;
            uint16_t a0 = s_cb[(prev << 4) | x0];
            uint16_t a1 = s_cb[(x0 << 4) | x1];
            uint16_t a2 = s_cb[(x1 << 4) | x2];
            uint16_t a3 = s_cb[(x2 << 4) | x3];
            prev = x3;
            store_mma_quad_i8(W_out_u16, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r25_i8(
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ cb1024,
    uint16_t* __restrict__ W_out_u16,
    int M, int K
) {
    __shared__ uint16_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 320u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        const uint32_t* wp = w_ptr + mt * 160;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64), w3 = __ldg(wp + 96), w4 = __ldg(wp + 128);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFu;
        ch[1] = (w0 >> 20) | ((w1 & 0xFFu) << 12);
        ch[2] = (w1 >> 8) & 0xFFFFFu;
        ch[3] = (w1 >> 28) | ((w2 & 0xFFFFu) << 4);
        ch[4] = (w2 >> 16) | ((w3 & 0xFu) << 16);
        ch[5] = (w3 >> 4) & 0xFFFFFu;
        ch[6] = (w3 >> 24) | ((w4 & 0xFFFu) << 8);
        ch[7] = (w4 >> 12) & 0xFFFFFu;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 31u, x1 = (c >> 5) & 31u, x2 = (c >> 10) & 31u, x3 = (c >> 15) & 31u;
            uint16_t a0 = s_cb[(prev << 5) | x0];
            uint16_t a1 = s_cb[(x0 << 5) | x1];
            uint16_t a2 = s_cb[(x1 << 5) | x2];
            uint16_t a3 = s_cb[(x2 << 5) | x3];
            prev = x3;
            store_mma_quad_i8(W_out_u16, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r3_i8(
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ cb1024,
    uint16_t* __restrict__ W_out_u16,
    int M, int K
) {
    __shared__ uint16_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 384u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        const uint32_t* wp = w_ptr + mt * 192;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64);
        uint32_t w3 = __ldg(wp + 96), w4 = __ldg(wp + 128), w5 = __ldg(wp + 160);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFFu;
        ch[1] = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        ch[2] = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        ch[3] = w2 >> 8;
        ch[4] = w3 & 0xFFFFFFu;
        ch[5] = (w3 >> 24) | ((w4 & 0xFFFFu) << 8);
        ch[6] = (w4 >> 16) | ((w5 & 0xFFu) << 16);
        ch[7] = w5 >> 8;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 63u, x1 = (c >> 6) & 63u, x2 = (c >> 12) & 63u, x3 = c >> 18;
            uint16_t a0 = s_cb[((prev & 15u) << 6) | x0];
            uint16_t a1 = s_cb[((x0 & 15u) << 6) | x1];
            uint16_t a2 = s_cb[((x1 & 15u) << 6) | x2];
            uint16_t a3 = s_cb[((x2 & 15u) << 6) | x3];
            prev = x3;
            store_mma_quad_i8(W_out_u16, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r35_i8(
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ cb1024,
    uint16_t* __restrict__ W_out_u16,
    int M, int K
) {
    __shared__ uint16_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint32_t* w_ptr = W_packed + (size_t)tile_id * 448u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        const uint32_t* wp = w_ptr + mt * 224;
        uint32_t w0 = __ldg(wp), w1 = __ldg(wp + 32), w2 = __ldg(wp + 64), w3 = __ldg(wp + 96);
        uint32_t w4 = __ldg(wp + 128), w5 = __ldg(wp + 160), w6 = __ldg(wp + 192);
        uint32_t ch[8];
        ch[0] = w0 & 0xFFFFFFFu;
        ch[1] = (w0 >> 28) | ((w1 & 0xFFFFFFu) << 4);
        ch[2] = (w1 >> 24) | ((w2 & 0xFFFFFu) << 8);
        ch[3] = (w2 >> 20) | ((w3 & 0xFFFFu) << 12);
        ch[4] = (w3 >> 16) | ((w4 & 0xFFFu) << 16);
        ch[5] = (w4 >> 12) | ((w5 & 0xFFu) << 20);
        ch[6] = (w5 >> 8)  | ((w6 & 0xFu) << 24);
        ch[7] = (w6 >> 4)  & 0xFFFFFFFu;
        uint32_t prev = 0u;
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            uint32_t c = ch[sub];
            uint32_t x0 = c & 127u, x1 = (c >> 7) & 127u, x2 = (c >> 14) & 127u, x3 = (c >> 21) & 127u;
            uint16_t a0 = s_cb[((prev & 7u) << 7) | x0];
            uint16_t a1 = s_cb[((x0 & 7u) << 7) | x1];
            uint16_t a2 = s_cb[((x1 & 7u) << 7) | x2];
            uint16_t a3 = s_cb[((x2 & 7u) << 7) | x3];
            prev = x3;
            store_mma_quad_i8(W_out_u16, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3);
        }
    }
}

extern "C" __global__ void trellis2d_dequant_r4_i8(
    const uint4* __restrict__ W_packed,
    const uint16_t* __restrict__ cb1024,
    uint16_t* __restrict__ W_out_u16,
    int M, int K
) {
    __shared__ uint16_t s_cb[1024];
    int tid = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_cb[tid + i * 128] = cb1024[tid + i * 128];
    __syncthreads();

    int n_m32 = (M + 31) >> 5;
    int n_k128 = K >> 7;
    int tile_id = (blockIdx.x << 2) + (tid >> 5);
    if (tile_id >= n_m32 * n_k128) return;

    int m32 = tile_id / n_k128;
    int kt = tile_id - m32 * n_k128;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m0 = m32 << 5;
    int K_h2 = K >> 1;

    const uint4* w_ptr = W_packed + (size_t)tile_id * 128u + lane;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m0 + (mt << 4) + gid;
        int r1 = r0 + 8;
        uint32_t prev = 0u;
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            uint4 mv = __ldg(w_ptr + half_i * 64 + mt * 32);
            uint32_t w_arr[4] = {mv.x, mv.y, mv.z, mv.w};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int sub = half_i * 4 + s;
                uint32_t w = w_arr[s];
                uint32_t x0 = w & 255u, x1 = (w >> 8) & 255u, x2 = (w >> 16) & 255u, x3 = w >> 24;
                uint16_t a0 = s_cb[((prev & 3u) << 8) | x0];
                uint16_t a1 = s_cb[((x0 & 3u) << 8) | x1];
                uint16_t a2 = s_cb[((x1 & 3u) << 8) | x2];
                uint16_t a3 = s_cb[((x2 & 3u) << 8) | x3];
                prev = x3;
                store_mma_quad_i8(W_out_u16, M, K_h2, r0, r1, (kt << 6) + (sub << 3) + tid_g, a0, a1, a2, a3);
            }
        }
    }
}

extern "C" __global__ void fp16_to_i8_row_quant(
    const __half2* __restrict__ X,
    uint16_t* __restrict__ X_q_u16,
    float* __restrict__ X_scale,
    int B, int K
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int K_h2 = K >> 1;
    const __half2* x_row = X + (size_t)b * K_h2;
    uint16_t* q_row = X_q_u16 + (size_t)b * K_h2;

    float amax = 0.0f;
    for (int i = tid; i < K_h2; i += 256) {
        float2 f = __half22float2(__ldg(x_row + i));
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float s_max[8];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) {
            float sc = fmaxf(m, 1e-8f) * (1.0f / 127.0f);
            X_scale[b] = sc;
            s_max[0] = 127.0f / fmaxf(m, 1e-8f);
        }
    }
    __syncthreads();
    float inv_sc = s_max[0];

    for (int i = tid; i < K_h2; i += 256) {
        float2 f = __half22float2(__ldg(x_row + i));
        int q0 = __float2int_rn(f.x * inv_sc);
        int q1 = __float2int_rn(f.y * inv_sc);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        uint16_t packed = (uint16_t)(q0 & 0xFF) | ((uint16_t)(q1 & 0xFF) << 8);
        q_row[i] = packed;
    }
}

extern "C" __global__ void i32_dequant_to_bf16(
    const int* __restrict__ Y_i32,
    const float* __restrict__ X_scale,
    const float* __restrict__ W_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Out_bf16,
    int B, int N
) {
    size_t idx4 = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    size_t total4 = ((size_t)B * (size_t)N) >> 2;
    if (idx4 >= total4) return;

    int N4 = N >> 2;
    int b = (int)(idx4 / (size_t)N4);
    int n4 = (int)(idx4 - (size_t)b * (size_t)N4);
    int n0 = n4 << 2;

    int4 y4 = reinterpret_cast<const int4*>(Y_i32)[idx4];
    float4 ws4 = reinterpret_cast<const float4*>(W_scale)[n4];
    float xs = X_scale[b];

    float v0 = (float)y4.x * xs * ws4.x;
    float v1 = (float)y4.y * xs * ws4.y;
    float v2 = (float)y4.z * xs * ws4.z;
    float v3 = (float)y4.w * xs * ws4.w;
    if (bias != nullptr) {
        v0 += __bfloat162float(bias[n0]);
        v1 += __bfloat162float(bias[n0 + 1]);
        v2 += __bfloat162float(bias[n0 + 2]);
        v3 += __bfloat162float(bias[n0 + 3]);
    }
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(Out_bf16);
    dst2[idx4 * 2u]     = __floats2bfloat162_rn(v0, v1);
    dst2[idx4 * 2u + 1] = __floats2bfloat162_rn(v2, v3);
}

extern "C" __global__ void i32_dequant_silu_mul_bf16(
    const int* __restrict__ Y_i32,
    const float* __restrict__ X_scale,
    const float* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Out_bf16,
    int B, int K
) {
    size_t idx2 = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    size_t total2 = ((size_t)B * (size_t)K) >> 1;
    if (idx2 >= total2) return;

    int K2 = K >> 1;
    int b = (int)(idx2 / (size_t)K2);
    int k2 = (int)(idx2 - (size_t)b * (size_t)K2);
    int k0 = k2 << 1;

    float xs = X_scale[b];
    size_t row_off = (size_t)b * (size_t)(2 * K);
    int2 g_i = *reinterpret_cast<const int2*>(Y_i32 + row_off + k0);
    int2 u_i = *reinterpret_cast<const int2*>(Y_i32 + row_off + K + k0);
    float2 wg = *reinterpret_cast<const float2*>(W_scale + k0);
    float2 wu = *reinterpret_cast<const float2*>(W_scale + K + k0);

    float g0 = (float)g_i.x * xs * wg.x;
    float g1 = (float)g_i.y * xs * wg.y;
    float u0 = (float)u_i.x * xs * wu.x;
    float u1 = (float)u_i.y * xs * wu.y;

    float o0 = (g0 / (1.0f + expf(-g0))) * u0;
    float o1 = (g1 / (1.0f + expf(-g1))) * u1;

    reinterpret_cast<__nv_bfloat162*>(Out_bf16)[idx2] = __floats2bfloat162_rn(o0, o1);
}


// ===========================================================================
// DFLASH-2 FUSED GROUPED DYNAMIC CAUSAL CONV & DUAL-WEIGHT QKV-NORM-ROPE-KV
// ===========================================================================
extern "C" __global__ void grouped_dynamic_conv_bf16(
    const __nv_bfloat16* __restrict__ X,       // (L, D)
    const __nv_bfloat16* __restrict__ DK,      // (L, dk_stride_l) where tap t, group g is at l*dk_stride_l + t*G + g
    const __nv_bfloat16* __restrict__ BK,      // (K, D)
    __nv_bfloat16* __restrict__ Y,             // (L, D)
    int L, int D, int K, int G, int group_size, int dk_stride_l
) {
    size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    size_t total = (size_t)L * (size_t)D;
    if (idx >= total) return;

    int l = (int)(idx / (size_t)D);
    int d = (int)(idx - (size_t)l * (size_t)D);
    int g = d / group_size;

    float acc = 0.0f;
    const __nv_bfloat16* dk_row = DK + (size_t)l * (size_t)dk_stride_l;
    for (int tap = 0; tap < K; ++tap) {
        if (l >= tap) {
            float xv = __bfloat162float(X[(size_t)(l - tap) * (size_t)D + (size_t)d]);
            float wv = __bfloat162float(BK[(size_t)tap * (size_t)D + (size_t)d])
                     + __bfloat162float(dk_row[(size_t)tap * (size_t)G + (size_t)g]);
            acc += xv * wv;
        }
    }
    Y[idx] = __float2bfloat16(acc);
}

extern "C" __global__ void qkv_norm2_rope_kv_bf16(
    const __nv_bfloat16* __restrict__ qkv,     // (L, qkv_stride) = [Q(H_q*128) | K(H_kv*128) | V(H_kv*128)]
    const __nv_bfloat16* __restrict__ q_w,     // (128,)
    const __nv_bfloat16* __restrict__ k_w,     // (128,)
    const __nv_bfloat16* __restrict__ cos_t,   // (L, 128)
    const __nv_bfloat16* __restrict__ sin_t,   // (L, 128)
    __nv_bfloat16* __restrict__ Q_out,         // (H_q, L, 128)
    __nv_bfloat16* __restrict__ K_cache,       // (H_kv, M_SEQ, 128)
    __nv_bfloat16* __restrict__ V_cache,       // (H_kv, M_SEQ, 128)
    int L, int H_q, int H_kv, int qkv_stride, int M_SEQ, int pos0, float eps
) {
    int n_tot_h = H_q + H_kv;
    int bid = blockIdx.x;
    int t = bid / n_tot_h;
    int h = bid - t * n_tot_h;
    if (t >= L) return;

    int d = threadIdx.x;  // 0..127
    int warp_id = d >> 5;
    int lane = d & 31;
    __shared__ float s_sum[4];
    __shared__ float s_x[128];

    const __nv_bfloat16* row = qkv + (size_t)t * (size_t)qkv_stride;
    bool is_q = (h < H_q);
    int h_kv = h - H_q;
    const __nv_bfloat16* src = is_q ? (row + h * 128) : (row + (H_q + h_kv) * 128);
    const __nv_bfloat16* nw = is_q ? q_w : k_w;

    float xv = __bfloat162float(src[d]);
    float sq = xv * xv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    if (lane == 0) s_sum[warp_id] = sq;
    __syncthreads();
    float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    float rstd = rsqrtf(tot * (1.0f / 128.0f) + eps);
    float xn = xv * rstd * ((nw != nullptr) ? __bfloat162float(nw[d]) : 1.0f);
    s_x[d] = xn;
    __syncthreads();

    float c = __bfloat162float(cos_t[t * 128 + d]);
    float s = __bfloat162float(sin_t[t * 128 + d]);
    float x_rot = (d < 64) ? (s_x[d] * c - s_x[d + 64] * s) : (s_x[d] * c + s_x[d - 64] * s);

    if (is_q) {
        Q_out[((size_t)h * (size_t)L + (size_t)t) * 128u + (size_t)d] = __float2bfloat16(x_rot);
    } else {
        size_t dst_off = ((size_t)h_kv * (size_t)M_SEQ + (size_t)(pos0 + t)) * 128u + (size_t)d;
        K_cache[dst_off] = __float2bfloat16(x_rot);
        V_cache[dst_off] = row[(H_q + H_kv + h_kv) * 128 + d];
    }
}

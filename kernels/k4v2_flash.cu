// K4V2 packed-KV FlashDecode (packed full-attention blocks), no-matmul epilogue.
// Compiled in-memory via NVRTC by water/serving/k4v2_cuda.py.
//
// Each CTA handles one KV head (16 query heads via m16 MMA) and NWARPS query
// tokens. K is 2 stages x 2 bits, V is 1 stage x 2 bits (Water K4V2).
// The kernel writes normalized per-split MID_V0 / MID_VM and MID_LSE; the
// C_v0 / C_vbms epilogue runs once after split reduction.

#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

static __device__ __forceinline__ uint32_t compact_even16(uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

template<int NWARPS>
static __device__ __forceinline__ void decode_bp2_k_16x128(
    const uint32_t* __restrict__ packed_base, const half* __restrict__ alpha_base, const float* __restrict__ s_tab,
    uint16_t s_even[16][8], uint16_t s_odd[16][8], half s_feat[16][136], int tid) {
    if (tid < 128) {
        int r = tid >> 3;
        int w = tid & 7;
        uint32_t word = __ldg(packed_base + r * 8 + w);
        s_even[r][w] = (uint16_t)compact_even16(word);
        s_odd[r][w] = (uint16_t)compact_even16(word >> 1);
    }
    __syncthreads();

    int d = tid & 127;
    int wi = d >> 4;
    int bi = d & 15;
    int r_start = (NWARPS == 8) ? ((tid >> 7) * 8) : 0;
    int r_end = (NWARPS == 8) ? (r_start + 8) : 16;
    #pragma unroll
    for (int row = r_start; row < r_end; ++row) {
        uint32_t e_cur = (uint32_t)s_even[row][wi];
        uint32_t e_prv = (wi > 0) ? (uint32_t)s_even[row][wi - 1] : 0xC000u;
        uint32_t bits32 = (e_cur << 16) | e_prv;
        uint32_t win7 = (bits32 >> (bi + 10)) & 0x7Fu;
        uint32_t ti = __brev(win7) >> 25;
        uint32_t pk = ((uint32_t)s_odd[row][wi] >> bi) & 1u;
        s_feat[row][d] = __float2half(s_tab[(pk << 7) | ti] * __half2float(alpha_base[row]));
    }
    __syncthreads();
}

template<int NWARPS>
static __device__ __forceinline__ void decode_bp2_v_trans_128x16(
    const uint32_t* __restrict__ packed_base, const half* __restrict__ alpha_base, const float* __restrict__ s_tab,
    uint16_t s_even[16][8], uint16_t s_odd[16][8], half s_vt[128][16], int tid) {
    if (tid < 128) {
        int r = tid >> 3;
        int w = tid & 7;
        uint32_t word = __ldg(packed_base + r * 8 + w);
        s_even[r][w] = (uint16_t)compact_even16(word);
        s_odd[r][w] = (uint16_t)compact_even16(word >> 1);
    }
    __syncthreads();

    int d = tid & 127;
    int wi = d >> 4;
    int bi = d & 15;
    int r_start = (NWARPS == 8) ? ((tid >> 7) * 8) : 0;
    int r_end = (NWARPS == 8) ? (r_start + 8) : 16;
    #pragma unroll
    for (int row = r_start; row < r_end; ++row) {
        uint32_t e_cur = (uint32_t)s_even[row][wi];
        uint32_t e_prv = (wi > 0) ? (uint32_t)s_even[row][wi - 1] : 0xC000u;
        uint32_t bits32 = (e_cur << 16) | e_prv;
        uint32_t win7 = (bits32 >> (bi + 10)) & 0x7Fu;
        uint32_t ti = __brev(win7) >> 25;
        uint32_t pk = ((uint32_t)s_odd[row][wi] >> bi) & 1u;
        s_vt[d][row] = __float2half(s_tab[(pk << 7) | ti] * __half2float(alpha_base[row]));
    }
    __syncthreads();
}

static __device__ __forceinline__ void mma_m16n8k16(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void warp_qk_dot_16x16(
    const half* __restrict__ q_base, int q_stride_h, const half s_feat[16][136],
    float qk0[4], float qk1[4], int lane) {
    int gid = lane >> 2;
    int tid_g = lane & 3;
    const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(q_base + (size_t)gid * q_stride_h);
    const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(q_base + (size_t)(gid + 8) * q_stride_h);
    const uint32_t* b0_row = reinterpret_cast<const uint32_t*>(&s_feat[gid][0]);
    const uint32_t* b1_row = reinterpret_cast<const uint32_t*>(&s_feat[gid + 8][0]);

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int kh2 = kt * 8 + tid_g;
        uint32_t a0 = __ldg(qr0 + kh2);
        uint32_t a1 = __ldg(qr1 + kh2);
        uint32_t a2 = __ldg(qr0 + kh2 + 4);
        uint32_t a3 = __ldg(qr1 + kh2 + 4);
        mma_m16n8k16(qk0, a0, a1, a2, a3, b0_row[kh2], b0_row[kh2 + 4]);
        mma_m16n8k16(qk1, a0, a1, a2, a3, b1_row[kh2], b1_row[kh2 + 4]);
    }
}

template<int NWARPS>
__device__ __forceinline__ void flash_decode_k4v2_nomat_impl(
    const half* __restrict__ QK0, const half* __restrict__ QK1, const half* __restrict__ QKBMS,
    const uint32_t* __restrict__ KP0, const half* __restrict__ KA0, const float* __restrict__ KT0,
    const uint32_t* __restrict__ KP1, const half* __restrict__ KA1, const float* __restrict__ KT1,
    const uint32_t* __restrict__ VP0, const half* __restrict__ VA0, const float* __restrict__ VT0,
    const __nv_bfloat16* __restrict__ KM, const uint8_t* __restrict__ KU,
    const __nv_bfloat16* __restrict__ VM, const uint8_t* __restrict__ VU,
    const int* __restrict__ NBLK_PTR,
    half* __restrict__ MID_V0, half* __restrict__ MID_VM, float* __restrict__ MID_LSE,
    float sm_scale, int H_kv, int L_Q, int num_packed_splits, int mid_row_stride) {
    __shared__ float s_kt0[256], s_kt1[256], s_vt0[256];
    __shared__ uint16_t s_even[16][8], s_odd[16][8];
    __shared__ union { half s_feat[16][136]; half s_vt[128][16]; } u_buf;
    __shared__ float s_kmu[128], s_vmu[128];
    __shared__ half s_p[NWARPS][16][16];
    __shared__ half s_acc_vm[NWARPS][16][128];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;

    if (tid < 128) {
        s_kt0[tid] = KT0[tid]; s_kt0[tid + 128] = KT0[tid + 128];
        s_kt1[tid] = KT1[tid]; s_kt1[tid + 128] = KT1[tid + 128];
        s_vt0[tid] = VT0[tid]; s_vt0[tid + 128] = VT0[tid + 128];
    }

    int pid_q = blockIdx.x;
    int split_id = blockIdx.y;
    int n_q_groups = L_Q / NWARPS;
    int h_kv = pid_q / n_q_groups;
    int q_grp = pid_q - h_kv * n_q_groups;
    int l_tok = q_grp * NWARPS + warp;
    int h_base = h_kv << 4;

    int n_blocks = *NBLK_PTR;
    int per_split = (n_blocks + num_packed_splits - 1) / num_packed_splits;
    int b_start = split_id * per_split;
    int b_end = b_start + per_split;
    if (b_end > n_blocks) b_end = n_blocks;

    if (b_start >= b_end) {
        if (lane < 16) {
            int h_abs = h_base + lane;
            MID_LSE[((size_t)h_abs * L_Q + l_tok) * mid_row_stride + split_id] = -1e30f;
        }
        return;
    }

    half2* vm_flat2 = reinterpret_cast<half2*>(&s_acc_vm[0][0][0]);
    const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
    for (int i = tid; i < NWARPS * 16 * 64; i += NWARPS * 32) vm_flat2[i] = z2;

    int q_stride_h = L_Q * 128;
    size_t q_off0 = ((size_t)h_base * L_Q + l_tok) * 128u;
    const half* qk0_w = QK0 + q_off0;
    const half* qk1_w = QK1 + q_off0;
    const half* qkb_w = QKBMS + q_off0;

    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f, l_r1 = 0.0f;
    float qk_scale = sm_scale * 1.4426950408889634f;

    float acc_v0[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc_v0[nt][0] = 0.0f; acc_v0[nt][1] = 0.0f; acc_v0[nt][2] = 0.0f; acc_v0[nt][3] = 0.0f;
    }
    __syncthreads();

    for (int blk = b_start; blk < b_end; ++blk) {
        size_t row0 = ((size_t)blk * H_kv + h_kv) * 16u;
        size_t meta_idx = (size_t)blk * H_kv + h_kv;

        if (tid < 128) {
            uint8_t ubyte = KU[meta_idx * 64u + (tid >> 1)];
            float nib = (float)((tid & 1) == 0 ? (ubyte & 15u) : (ubyte >> 4));
            s_kmu[tid] = (nib - 8.0f) * __bfloat162float(KM[meta_idx]);
        }

        decode_bp2_k_16x128<NWARPS>(KP0 + row0 * 8u, KA0 + row0, s_kt0, s_even, s_odd, u_buf.s_feat, tid);

        float mu_dot0 = 0.0f, mu_dot1 = 0.0f;
        const half2* qb0 = reinterpret_cast<const half2*>(qkb_w + (size_t)gid * q_stride_h);
        const half2* qb1 = reinterpret_cast<const half2*>(qkb_w + (size_t)(gid + 8) * q_stride_h);
        #pragma unroll
        for (int i = tid_g; i < 64; i += 4) {
            float2 f0 = __half22float2(__ldg(qb0 + i));
            float2 f1 = __half22float2(__ldg(qb1 + i));
            float km0 = s_kmu[2 * i];
            float km1 = s_kmu[2 * i + 1];
            mu_dot0 += f0.x * km0 + f0.y * km1;
            mu_dot1 += f1.x * km0 + f1.y * km1;
        }
        mu_dot0 += __shfl_xor_sync(0xffffffffu, mu_dot0, 1);
        mu_dot0 += __shfl_xor_sync(0xffffffffu, mu_dot0, 2);
        mu_dot1 += __shfl_xor_sync(0xffffffffu, mu_dot1, 1);
        mu_dot1 += __shfl_xor_sync(0xffffffffu, mu_dot1, 2);

        float qk0[4] = {mu_dot0, mu_dot0, mu_dot1, mu_dot1};
        float qk1[4] = {mu_dot0, mu_dot0, mu_dot1, mu_dot1};
        warp_qk_dot_16x16(qk0_w, q_stride_h, u_buf.s_feat, qk0, qk1, lane);
        __syncthreads();

        decode_bp2_k_16x128<NWARPS>(KP1 + row0 * 8u, KA1 + row0, s_kt1, s_even, s_odd, u_buf.s_feat, tid);
        warp_qk_dot_16x16(qk1_w, q_stride_h, u_buf.s_feat, qk0, qk1, lane);
        __syncthreads();

        qk0[0] *= qk_scale; qk0[1] *= qk_scale; qk1[0] *= qk_scale; qk1[1] *= qk_scale;
        qk0[2] *= qk_scale; qk0[3] *= qk_scale; qk1[2] *= qk_scale; qk1[3] *= qk_scale;

        float mx0 = fmaxf(fmaxf(qk0[0], qk0[1]), fmaxf(qk1[0], qk1[1]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        float m_new0 = fmaxf(m_r0, mx0);
        float alpha0 = (m_r0 <= -1e29f) ? 0.0f : exp2f(m_r0 - m_new0);

        float p00 = exp2f(qk0[0] - m_new0), p01 = exp2f(qk0[1] - m_new0);
        float p10 = exp2f(qk1[0] - m_new0), p11 = exp2f(qk1[1] - m_new0);
        float psum0 = p00 + p01 + p10 + p11;
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        l_r0 = l_r0 * alpha0 + psum0;
        m_r0 = m_new0;

        float mx1 = fmaxf(fmaxf(qk0[2], qk0[3]), fmaxf(qk1[2], qk1[3]));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float m_new1 = fmaxf(m_r1, mx1);
        float alpha1 = (m_r1 <= -1e29f) ? 0.0f : exp2f(m_r1 - m_new1);

        float q00 = exp2f(qk0[2] - m_new1), q01 = exp2f(qk0[3] - m_new1);
        float q10 = exp2f(qk1[2] - m_new1), q11 = exp2f(qk1[3] - m_new1);
        float psum1 = q00 + q01 + q10 + q11;
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l_r1 = l_r1 * alpha1 + psum1;
        m_r1 = m_new1;

        *reinterpret_cast<half2*>(&s_p[warp][gid][2 * tid_g])         = __floats2half2_rn(p00, p01);
        *reinterpret_cast<half2*>(&s_p[warp][gid][8 + 2 * tid_g])     = __floats2half2_rn(p10, p11);
        *reinterpret_cast<half2*>(&s_p[warp][gid + 8][2 * tid_g])     = __floats2half2_rn(q00, q01);
        *reinterpret_cast<half2*>(&s_p[warp][gid + 8][8 + 2 * tid_g]) = __floats2half2_rn(q10, q11);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc_v0[nt][0] *= alpha0; acc_v0[nt][1] *= alpha0;
            acc_v0[nt][2] *= alpha1; acc_v0[nt][3] *= alpha1;
        }

        if (tid < 128) {
            uint8_t ubyte = VU[meta_idx * 64u + (tid >> 1)];
            float nib = (float)((tid & 1) == 0 ? (ubyte & 15u) : (ubyte >> 4));
            s_vmu[tid] = (nib - 8.0f) * __bfloat162float(VM[meta_idx]);
        }

        decode_bp2_v_trans_128x16<NWARPS>(VP0 + row0 * 8u, VA0 + row0, s_vt0, s_even, s_odd, u_buf.s_vt, tid);

        half2* vm0 = reinterpret_cast<half2*>(&s_acc_vm[warp][gid][0]);
        half2* vm1 = reinterpret_cast<half2*>(&s_acc_vm[warp][gid + 8][0]);
        #pragma unroll
        for (int i = tid_g; i < 64; i += 4) {
            float2 o0 = __half22float2(vm0[i]);
            float2 o1 = __half22float2(vm1[i]);
            float v0 = s_vmu[2 * i], v1 = s_vmu[2 * i + 1];
            vm0[i] = __floats2half2_rn(o0.x * alpha0 + psum0 * v0, o0.y * alpha0 + psum0 * v1);
            vm1[i] = __floats2half2_rn(o1.x * alpha1 + psum1 * v0, o1.y * alpha1 + psum1 * v1);
        }

        const uint32_t* p0_row = reinterpret_cast<const uint32_t*>(&s_p[warp][gid][0]);
        const uint32_t* p1_row = reinterpret_cast<const uint32_t*>(&s_p[warp][gid + 8][0]);
        uint32_t pa0 = p0_row[tid_g];
        uint32_t pa1 = p1_row[tid_g];
        uint32_t pa2 = p0_row[tid_g + 4];
        uint32_t pa3 = p1_row[tid_g + 4];

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t* b_row = reinterpret_cast<const uint32_t*>(&u_buf.s_vt[nt * 8 + gid][0]);
            mma_m16n8k16(acc_v0[nt], pa0, pa1, pa2, pa3, b_row[tid_g], b_row[tid_g + 4]);
        }
        __syncthreads();
    }

    float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    float lse0 = (l_r0 > 0.0f) ? (m_r0 + log2f(l_r0)) : -1e30f;
    float lse1 = (l_r1 > 0.0f) ? (m_r1 + log2f(l_r1)) : -1e30f;
    size_t lse_off0 = ((size_t)(h_base + gid)     * L_Q + l_tok) * mid_row_stride + split_id;
    size_t lse_off1 = ((size_t)(h_base + gid + 8) * L_Q + l_tok) * mid_row_stride + split_id;
    if (tid_g == 0) {
        MID_LSE[lse_off0] = lse0;
        MID_LSE[lse_off1] = lse1;
    }

    half2* dst_v0_0 = reinterpret_cast<half2*>(MID_V0 + lse_off0 * 128u);
    half2* dst_v0_1 = reinterpret_cast<half2*>(MID_V0 + lse_off1 * 128u);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c2 = nt * 4 + tid_g;
        dst_v0_0[c2] = __floats2half2_rn(acc_v0[nt][0] * inv_l0, acc_v0[nt][1] * inv_l0);
        dst_v0_1[c2] = __floats2half2_rn(acc_v0[nt][2] * inv_l1, acc_v0[nt][3] * inv_l1);
    }

    half2* vm0 = reinterpret_cast<half2*>(&s_acc_vm[warp][gid][0]);
    half2* vm1 = reinterpret_cast<half2*>(&s_acc_vm[warp][gid + 8][0]);
    half2* dst_vm_0 = reinterpret_cast<half2*>(MID_VM + lse_off0 * 128u);
    half2* dst_vm_1 = reinterpret_cast<half2*>(MID_VM + lse_off1 * 128u);
    #pragma unroll
    for (int i = tid_g; i < 64; i += 4) {
        float2 o0 = __half22float2(vm0[i]);
        float2 o1 = __half22float2(vm1[i]);
        dst_vm_0[i] = __floats2half2_rn(o0.x * inv_l0, o0.y * inv_l0);
        dst_vm_1[i] = __floats2half2_rn(o1.x * inv_l1, o1.y * inv_l1);
    }
}

extern "C" __global__ void k4v2_nm_w4(
    const half* QK0, const half* QK1, const half* QKBMS,
    const uint32_t* KP0, const half* KA0, const float* KT0,
    const uint32_t* KP1, const half* KA1, const float* KT1,
    const uint32_t* VP0, const half* VA0, const float* VT0,
    const __nv_bfloat16* KM, const uint8_t* KU,
    const __nv_bfloat16* VM, const uint8_t* VU,
    const int* NBLK_PTR,
    half* MID_V0, half* MID_VM, float* MID_LSE,
    float sm_scale, int H_kv, int L_Q, int num_packed_splits, int mid_row_stride) {
    flash_decode_k4v2_nomat_impl<4>(
        QK0, QK1, QKBMS, KP0, KA0, KT0, KP1, KA1, KT1, VP0, VA0, VT0,
        KM, KU, VM, VU, NBLK_PTR, MID_V0, MID_VM, MID_LSE,
        sm_scale, H_kv, L_Q, num_packed_splits, mid_row_stride);
}

extern "C" __global__ void k4v2_nm_w8(
    const half* QK0, const half* QK1, const half* QKBMS,
    const uint32_t* KP0, const half* KA0, const float* KT0,
    const uint32_t* KP1, const half* KA1, const float* KT1,
    const uint32_t* VP0, const half* VA0, const float* VT0,
    const __nv_bfloat16* KM, const uint8_t* KU,
    const __nv_bfloat16* VM, const uint8_t* VU,
    const int* NBLK_PTR,
    half* MID_V0, half* MID_VM, float* MID_LSE,
    float sm_scale, int H_kv, int L_Q, int num_packed_splits, int mid_row_stride) {
    flash_decode_k4v2_nomat_impl<8>(
        QK0, QK1, QKBMS, KP0, KA0, KT0, KP1, KA1, KT1, VP0, VA0, VT0,
        KM, KU, VM, VU, NBLK_PTR, MID_V0, MID_VM, MID_LSE,
        sm_scale, H_kv, L_Q, num_packed_splits, mid_row_stride);
}


// Fast 512-CTA Split-K reduction for CUDA K4V2 no-matmul path (replaces 32-CTA Triton reduce).
// Grid: (H_q * L_Q,), Block: 128 threads (1 thread per head_dim d in 0..127).
// Writes red_ab (H_q * L_Q, 256) BF16 = [red_v0(128) | red_vm(128)] and red_olast (H_q * L_Q, 128) BF16.
extern "C" __global__ void k4v2_nm_reduce_cuda(
    const half* __restrict__ MID_V0,      // (H_q, L_Q, total_splits, 128)
    const half* __restrict__ MID_VM,      // (H_q, L_Q, total_splits, 128)
    const float* __restrict__ MID_LSE,    // (H_q, L_Q, total_splits)
    const float* __restrict__ MID_O,      // (H_q, L_Q, total_splits, 128)
    __nv_bfloat16* __restrict__ RED_AB,   // (H_q * L_Q, 256)
    __nv_bfloat16* __restrict__ RED_OLAST,// (H_q * L_Q, 128)
    int total_splits
) {
    int hl = blockIdx.x;
    int d = threadIdx.x;  // 0..127

    __shared__ float s_lse[128];
    __shared__ float s_wn[128];

    const float* lse_row = MID_LSE + (size_t)hl * (size_t)total_splits;
    if (d < total_splits) {
        s_lse[d] = lse_row[d];
    }
    __syncthreads();

    if (d == 0) {
        float m_max = -1e30f;
        for (int s = 0; s < total_splits; ++s) {
            if (s_lse[s] > m_max) m_max = s_lse[s];
        }
        float w_sum = 0.0f;
        for (int s = 0; s < total_splits; ++s) {
            float w = (s_lse[s] > -1e29f) ? exp2f(s_lse[s] - m_max) : 0.0f;
            s_wn[s] = w;
            w_sum += w;
        }
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int s = 0; s < total_splits; ++s) {
            s_wn[s] *= inv_w;
        }
    }
    __syncthreads();

    int num_packed = total_splits - 1;
    size_t base = (size_t)hl * (size_t)total_splits * 128u + (size_t)d;
    float a = 0.0f;
    float b = 0.0f;
    for (int s = 0; s < num_packed; ++s) {
        float ws = s_wn[s];
        if (ws > 0.0f) {
            size_t off = base + (size_t)s * 128u;
            a += __half2float(MID_V0[off]) * ws;
            b += __half2float(MID_VM[off]) * ws;
        }
    }
    float w_last = s_wn[num_packed];
    float o_last = (w_last > 0.0f) ? (MID_O[base + (size_t)num_packed * 128u] * w_last) : 0.0f;

    __nv_bfloat16* ab_row = RED_AB + (size_t)hl * 256u;
    ab_row[d] = __float2bfloat16(a);
    ab_row[d + 128] = __float2bfloat16(b);
    RED_OLAST[(size_t)hl * 128u + (size_t)d] = __float2bfloat16(o_last);
}


static __device__ __forceinline__ void decode_bp2_k_16x128_w16(
    const uint32_t* __restrict__ packed_base, const half* __restrict__ alpha_base, const float* __restrict__ s_tab,
    uint16_t s_even[16][8], uint16_t s_odd[16][8], half s_feat[16][136], int tid) {
    if (tid < 128) {
        int r = tid >> 3;
        int w = tid & 7;
        uint32_t word = __ldg(packed_base + r * 8 + w);
        s_even[r][w] = (uint16_t)compact_even16(word);
        s_odd[r][w] = (uint16_t)compact_even16(word >> 1);
    }
    __syncthreads();

    int d = tid & 127;
    int wi = d >> 4;
    int bi = d & 15;
    int r_start = (tid >> 7) * 4;
    #pragma unroll
    for (int row = r_start; row < r_start + 4; ++row) {
        uint32_t e_cur = (uint32_t)s_even[row][wi];
        uint32_t e_prv = (wi > 0) ? (uint32_t)s_even[row][wi - 1] : 0xC000u;
        uint32_t bits32 = (e_cur << 16) | e_prv;
        uint32_t win7 = (bits32 >> (bi + 10)) & 0x7Fu;
        uint32_t ti = __brev(win7) >> 25;
        uint32_t pk = ((uint32_t)s_odd[row][wi] >> bi) & 1u;
        s_feat[row][d] = __float2half(s_tab[(pk << 7) | ti] * __half2float(alpha_base[row]));
    }
    __syncthreads();
}

static __device__ __forceinline__ void decode_bp2_v_trans_128x16_w16(
    const uint32_t* __restrict__ packed_base, const half* __restrict__ alpha_base, const float* __restrict__ s_tab,
    uint16_t s_even[16][8], uint16_t s_odd[16][8], half s_vt[128][16], int tid) {
    if (tid < 128) {
        int r = tid >> 3;
        int w = tid & 7;
        uint32_t word = __ldg(packed_base + r * 8 + w);
        s_even[r][w] = (uint16_t)compact_even16(word);
        s_odd[r][w] = (uint16_t)compact_even16(word >> 1);
    }
    __syncthreads();

    int d = tid & 127;
    int wi = d >> 4;
    int bi = d & 15;
    int r_start = (tid >> 7) * 4;
    #pragma unroll
    for (int row = r_start; row < r_start + 4; ++row) {
        uint32_t e_cur = (uint32_t)s_even[row][wi];
        uint32_t e_prv = (wi > 0) ? (uint32_t)s_even[row][wi - 1] : 0xC000u;
        uint32_t bits32 = (e_cur << 16) | e_prv;
        uint32_t win7 = (bits32 >> (bi + 10)) & 0x7Fu;
        uint32_t ti = __brev(win7) >> 25;
        uint32_t pk = ((uint32_t)s_odd[row][wi] >> bi) & 1u;
        s_vt[d][row] = __float2half(s_tab[(pk << 7) | ti] * __half2float(alpha_base[row]));
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(512, 1) k4v2_nm_w16(
    const half* __restrict__ QK0, const half* __restrict__ QK1, const half* __restrict__ QKBMS,
    const uint32_t* __restrict__ KP0, const half* __restrict__ KA0, const float* __restrict__ KT0,
    const uint32_t* __restrict__ KP1, const half* __restrict__ KA1, const float* __restrict__ KT1,
    const uint32_t* __restrict__ VP0, const half* __restrict__ VA0, const float* __restrict__ VT0,
    const __nv_bfloat16* __restrict__ KM, const uint8_t* __restrict__ KU,
    const __nv_bfloat16* __restrict__ VM, const uint8_t* __restrict__ VU,
    const int* __restrict__ NBLK_PTR,
    half* __restrict__ MID_V0, half* __restrict__ MID_VM, float* __restrict__ MID_LSE,
    float sm_scale, int H_kv, int L_Q, int num_packed_splits, int mid_row_stride) {
    __shared__ float s_kt0[256], s_kt1[256], s_vt0[256];
    __shared__ uint16_t s_even[16][8], s_odd[16][8];
    __shared__ union { half s_feat[16][136]; half s_vt[128][16]; } u_buf;
    __shared__ float s_kmu[128], s_vmu[128];
    __shared__ half s_p[16][16][16];
    extern __shared__ half dyn_smem[];  // 16 * 16 * 128 halfs = 64 KB

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;

    if (tid < 256) {
        s_kt0[tid] = KT0[tid];
        s_kt1[tid] = KT1[tid];
        s_vt0[tid] = VT0[tid];
    }

    int h_kv = blockIdx.x;
    int split_id = blockIdx.y;
    int l_tok = warp;
    int h_base = h_kv << 4;

    int n_blocks = *NBLK_PTR;
    int per_split = (n_blocks + num_packed_splits - 1) / num_packed_splits;
    int b_start = split_id * per_split;
    int b_end = b_start + per_split;
    if (b_end > n_blocks) b_end = n_blocks;

    if (b_start >= b_end) {
        if (lane < 16) {
            int h_abs = h_base + lane;
            MID_LSE[((size_t)h_abs * L_Q + l_tok) * mid_row_stride + split_id] = -1e30f;
        }
        return;
    }

    half2* vm_flat2 = reinterpret_cast<half2*>(dyn_smem);
    const half2 z2 = __floats2half2_rn(0.0f, 0.0f);
    for (int i = tid; i < 16 * 16 * 64; i += 512) vm_flat2[i] = z2;

    int q_stride_h = L_Q * 128;
    size_t q_off0 = ((size_t)h_base * L_Q + l_tok) * 128u;
    const half* qk0_w = QK0 + q_off0;
    const half* qk1_w = QK1 + q_off0;
    const half* qkb_w = QKBMS + q_off0;

    float m_r0 = -1e30f, m_r1 = -1e30f;
    float l_r0 = 0.0f, l_r1 = 0.0f;
    float qk_scale = sm_scale * 1.4426950408889634f;

    float acc_v0[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        acc_v0[nt][0] = 0.0f; acc_v0[nt][1] = 0.0f; acc_v0[nt][2] = 0.0f; acc_v0[nt][3] = 0.0f;
    }
    __syncthreads();

    half* vm_warp = dyn_smem + warp * (16 * 128);
    half2* vm0 = reinterpret_cast<half2*>(vm_warp + gid * 128);
    half2* vm1 = reinterpret_cast<half2*>(vm_warp + (gid + 8) * 128);

    for (int blk = b_start; blk < b_end; ++blk) {
        size_t row0 = ((size_t)blk * H_kv + h_kv) * 16u;
        size_t meta_idx = (size_t)blk * H_kv + h_kv;

        if (tid < 128) {
            uint8_t ubyte = KU[meta_idx * 64u + (tid >> 1)];
            float nib = (float)((tid & 1) == 0 ? (ubyte & 15u) : (ubyte >> 4));
            s_kmu[tid] = (nib - 8.0f) * __bfloat162float(KM[meta_idx]);
        }

        decode_bp2_k_16x128_w16(KP0 + row0 * 8u, KA0 + row0, s_kt0, s_even, s_odd, u_buf.s_feat, tid);

        float mu_dot0 = 0.0f, mu_dot1 = 0.0f;
        const half2* qb0 = reinterpret_cast<const half2*>(qkb_w + (size_t)gid * q_stride_h);
        const half2* qb1 = reinterpret_cast<const half2*>(qkb_w + (size_t)(gid + 8) * q_stride_h);
        #pragma unroll
        for (int i = tid_g; i < 64; i += 4) {
            float2 f0 = __half22float2(__ldg(qb0 + i));
            float2 f1 = __half22float2(__ldg(qb1 + i));
            float km0 = s_kmu[2 * i];
            float km1 = s_kmu[2 * i + 1];
            mu_dot0 += f0.x * km0 + f0.y * km1;
            mu_dot1 += f1.x * km0 + f1.y * km1;
        }
        mu_dot0 += __shfl_xor_sync(0xffffffffu, mu_dot0, 1);
        mu_dot0 += __shfl_xor_sync(0xffffffffu, mu_dot0, 2);
        mu_dot1 += __shfl_xor_sync(0xffffffffu, mu_dot1, 1);
        mu_dot1 += __shfl_xor_sync(0xffffffffu, mu_dot1, 2);

        float qk0[4] = {mu_dot0, mu_dot0, mu_dot1, mu_dot1};
        float qk1[4] = {mu_dot0, mu_dot0, mu_dot1, mu_dot1};
        warp_qk_dot_16x16(qk0_w, q_stride_h, u_buf.s_feat, qk0, qk1, lane);
        __syncthreads();

        decode_bp2_k_16x128_w16(KP1 + row0 * 8u, KA1 + row0, s_kt1, s_even, s_odd, u_buf.s_feat, tid);
        warp_qk_dot_16x16(qk1_w, q_stride_h, u_buf.s_feat, qk0, qk1, lane);
        __syncthreads();

        qk0[0] *= qk_scale; qk0[1] *= qk_scale; qk1[0] *= qk_scale; qk1[1] *= qk_scale;
        qk0[2] *= qk_scale; qk0[3] *= qk_scale; qk1[2] *= qk_scale; qk1[3] *= qk_scale;

        float mx0 = fmaxf(fmaxf(qk0[0], qk0[1]), fmaxf(qk1[0], qk1[1]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        float m_new0 = fmaxf(m_r0, mx0);
        float alpha0 = (m_r0 <= -1e29f) ? 0.0f : exp2f(m_r0 - m_new0);

        float p00 = exp2f(qk0[0] - m_new0), p01 = exp2f(qk0[1] - m_new0);
        float p10 = exp2f(qk1[0] - m_new0), p11 = exp2f(qk1[1] - m_new0);
        float psum0 = p00 + p01 + p10 + p11;
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
        l_r0 = l_r0 * alpha0 + psum0;
        m_r0 = m_new0;

        float mx1 = fmaxf(fmaxf(qk0[2], qk0[3]), fmaxf(qk1[2], qk1[3]));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float m_new1 = fmaxf(m_r1, mx1);
        float alpha1 = (m_r1 <= -1e29f) ? 0.0f : exp2f(m_r1 - m_new1);

        float q00 = exp2f(qk0[2] - m_new1), q01 = exp2f(qk0[3] - m_new1);
        float q10 = exp2f(qk1[2] - m_new1), q11 = exp2f(qk1[3] - m_new1);
        float psum1 = q00 + q01 + q10 + q11;
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
        l_r1 = l_r1 * alpha1 + psum1;
        m_r1 = m_new1;

        *reinterpret_cast<half2*>(&s_p[warp][gid][2 * tid_g])         = __floats2half2_rn(p00, p01);
        *reinterpret_cast<half2*>(&s_p[warp][gid][8 + 2 * tid_g])     = __floats2half2_rn(p10, p11);
        *reinterpret_cast<half2*>(&s_p[warp][gid + 8][2 * tid_g])     = __floats2half2_rn(q00, q01);
        *reinterpret_cast<half2*>(&s_p[warp][gid + 8][8 + 2 * tid_g]) = __floats2half2_rn(q10, q11);

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            acc_v0[nt][0] *= alpha0; acc_v0[nt][1] *= alpha0;
            acc_v0[nt][2] *= alpha1; acc_v0[nt][3] *= alpha1;
        }

        if (tid < 128) {
            uint8_t ubyte = VU[meta_idx * 64u + (tid >> 1)];
            float nib = (float)((tid & 1) == 0 ? (ubyte & 15u) : (ubyte >> 4));
            s_vmu[tid] = (nib - 8.0f) * __bfloat162float(VM[meta_idx]);
        }

        decode_bp2_v_trans_128x16_w16(VP0 + row0 * 8u, VA0 + row0, s_vt0, s_even, s_odd, u_buf.s_vt, tid);

        #pragma unroll
        for (int i = tid_g; i < 64; i += 4) {
            float2 o0 = __half22float2(vm0[i]);
            float2 o1 = __half22float2(vm1[i]);
            float v0 = s_vmu[2 * i], v1 = s_vmu[2 * i + 1];
            vm0[i] = __floats2half2_rn(o0.x * alpha0 + psum0 * v0, o0.y * alpha0 + psum0 * v1);
            vm1[i] = __floats2half2_rn(o1.x * alpha1 + psum1 * v0, o1.y * alpha1 + psum1 * v1);
        }

        const uint32_t* p0_row = reinterpret_cast<const uint32_t*>(&s_p[warp][gid][0]);
        const uint32_t* p1_row = reinterpret_cast<const uint32_t*>(&s_p[warp][gid + 8][0]);
        uint32_t pa0 = p0_row[tid_g];
        uint32_t pa1 = p1_row[tid_g];
        uint32_t pa2 = p0_row[tid_g + 4];
        uint32_t pa3 = p1_row[tid_g + 4];

        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const uint32_t* b_row = reinterpret_cast<const uint32_t*>(&u_buf.s_vt[nt * 8 + gid][0]);
            mma_m16n8k16(acc_v0[nt], pa0, pa1, pa2, pa3, b_row[tid_g], b_row[tid_g + 4]);
        }
        __syncthreads();
    }

    float inv_l0 = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
    float inv_l1 = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
    float lse0 = (l_r0 > 0.0f) ? (m_r0 + log2f(l_r0)) : -1e30f;
    float lse1 = (l_r1 > 0.0f) ? (m_r1 + log2f(l_r1)) : -1e30f;
    size_t lse_off0 = ((size_t)(h_base + gid)     * L_Q + l_tok) * mid_row_stride + split_id;
    size_t lse_off1 = ((size_t)(h_base + gid + 8) * L_Q + l_tok) * mid_row_stride + split_id;
    if (tid_g == 0) {
        MID_LSE[lse_off0] = lse0;
        MID_LSE[lse_off1] = lse1;
    }

    half2* dst_v0_0 = reinterpret_cast<half2*>(MID_V0 + lse_off0 * 128u);
    half2* dst_v0_1 = reinterpret_cast<half2*>(MID_V0 + lse_off1 * 128u);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        int c2 = nt * 4 + tid_g;
        dst_v0_0[c2] = __floats2half2_rn(acc_v0[nt][0] * inv_l0, acc_v0[nt][1] * inv_l0);
        dst_v0_1[c2] = __floats2half2_rn(acc_v0[nt][2] * inv_l1, acc_v0[nt][3] * inv_l1);
    }

    half2* dst_vm_0 = reinterpret_cast<half2*>(MID_VM + lse_off0 * 128u);
    half2* dst_vm_1 = reinterpret_cast<half2*>(MID_VM + lse_off1 * 128u);
    #pragma unroll
    for (int i = tid_g; i < 64; i += 4) {
        float2 o0 = __half22float2(vm0[i]);
        float2 o1 = __half22float2(vm1[i]);
        dst_vm_0[i] = __floats2half2_rn(o0.x * inv_l0, o0.y * inv_l0);
        dst_vm_1[i] = __floats2half2_rn(o1.x * inv_l1, o1.y * inv_l1);
    }
}

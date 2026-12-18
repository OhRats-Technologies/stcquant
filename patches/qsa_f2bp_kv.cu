#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Unified QSA Top-2048 Sparse Decode + Sealed F2BP-KV (F2BP-2+2, 4.125 bpw)
// for Qwen4-35B-A3B on Ampere+ (RTX 3090, sm_86).
//
// Components:
//   1. In-register 2-round RHT-256 (warp-level 32 threads x 8 elems/lane)
//   2. Lookup-free F2BP-2 (nu6_400) bit-plane decoder in registers (12 ALU ops)
//   3. QSA Indexer kernels:
//      - qsa_prep_q_kernel: RMSNorm(1+w) + partial RoPE(64) on Q_idx (T, 4, 128)
//      - qsa_score_topk512_kernel: dynamic *POS_PTR guard (skip if <=2048),
//        shared K_comp HBM read across all T verify tokens + 2-level radix
//        histogram top-512 group selection (O(G/256), 100% CUDA-graph safe)
//   4. F2BP-KV kernels:
//      - f2bp_kv_pre_hot_kernel: q_norm, k_norm, RoPE, 2-round RHT-256 on Q/K/V,
//        writes K_rot/V_rot to 1024-slot BF16 hot ring (20 MiB across 10L)
//      - f2bp_kv_dequant_kernel: fast range dequant (cold F2BP-2+2 -> BF16) for prefill
//      - qsa_f2bp_attn_partial_kernel: unified dense (pos+T<=2048) + QSA sparse
//        (top-512 groups = 2048 slots + tail) reading < sealed_len from F2BP-2+2
//        cold store (3.88x less HBM) and >= sealed_len from BF16 hot ring
//      - qsa_f2bp_merge_irht_gate_kernel: merge NC<=64 splits, in-register
//        inverse 2-round RHT-256, output sigmoid gate -> BF16
// ============================================================================

constexpr int QKV_G = 8;          // HQ / HKV = 16 / 2 = 8
constexpr int QKV_DL = 8;         // 256 / 32 = 8 elems per lane
constexpr int QKV_MAX_SPLITS = 32;
constexpr int QKV_HOT_MASK = 1023; // 1024-slot hot ring buffer
constexpr int QSA_NH = 4;
constexpr int QSA_TOP_G = 512;     // 512 groups * 4 = 2048 tokens

// nu6_400 F2BP-2 levels (bit-exact to stcquant/f2bp_codec.py)
// s_init = 3 -> c_{-1}=1 (bit 31), c_{-2}=1 (bit 30), c_{-3..-6}=0
static constexpr uint32_t F2_PREV_INIT = 0xC0000000u;

__constant__ float F2_LUT[64] = {
    2.42901912f, 1.03237340f, 1.62059106f, 0.22394533f, 1.67883593f, 0.28219020f, 0.87040786f, -0.52623787f,
    1.69264680f, 0.29600108f, 0.88421874f, -0.51242699f, 0.94246361f, -0.45418212f, 0.13403554f, -1.26261019f,
    1.70323531f, 0.30658959f, 0.89480725f, -0.50183848f, 0.95305212f, -0.44359361f, 0.14462405f, -1.25202168f,
    0.96686299f, -0.42978273f, 0.15843492f, -1.23821080f, 0.21667979f, -1.17996593f, -0.59174827f, -1.98839400f,
    1.98839400f, 0.59174827f, 1.17996593f, -0.21667979f, 1.23821080f, -0.15843492f, 0.42978273f, -0.96686299f,
    1.25202168f, -0.14462405f, 0.44359361f, -0.95305212f, 0.50183848f, -0.89480725f, -0.30658959f, -1.70323531f,
    1.26261019f, -0.13403554f, 0.45418212f, -0.94246361f, 0.51242699f, -0.88421874f, -0.29600108f, -1.69264680f,
    0.52623787f, -0.87040786f, -0.28219020f, -1.67883593f, -0.22394533f, -1.62059106f, -1.03237340f, -2.42901912f,
};

__device__ __forceinline__ float qf_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Deterministic RHT-256 sign bits (matched identically in Python f2bp_kv.py)
__device__ __forceinline__ float rht_sign(int idx, uint32_t seed) {
    uint32_t h = (uint32_t)idx * 0x9E3779B1u ^ seed;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

// In-register 256-point normalized FWHT across 32 lanes (each lane holds 8 contiguous elems)
__device__ __forceinline__ void fwht256_warp(float v[8], int lane) {
    // 1. Within-lane 8-point FWHT (strides 1, 2, 4)
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    // 2. Across-lane 32-point FWHT (warp xor masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (sgn > 0.0f) ? (v[i] + o) : (o - v[i]);
        }
    }
    // Normalize by 1/sqrt(256) = 1/16
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

__device__ __forceinline__ void rht256_fwd_warp(float v[8], int lane) {
    const int base = lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= rht_sign(base + i, 0x12345678u);
    fwht256_warp(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= rht_sign(base + i, 0x9ABCDEF0u);
    fwht256_warp(v, lane);
}

__device__ __forceinline__ void rht256_inv_warp(float v[8], int lane) {
    const int base = lane * 8;
    fwht256_warp(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= rht_sign(base + i, 0x9ABCDEF0u);
    fwht256_warp(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= rht_sign(base + i, 0x12345678u);
}

// Decode 8 contiguous elements (bits [bit_off .. bit_off+7]) of a 256-dim F2BP-2 vector
// from its 8 uint32 A words, 8 uint32 C words, and fp16 scale.
__device__ __forceinline__ void f2bp2_decode_lane8(
    const uint32_t* __restrict__ A_vec,  // [8]
    const uint32_t* __restrict__ C_vec,  // [8]
    float scale,
    int lane,
    const float* __restrict__ lut,
    float out[8])
{
    const int w = lane >> 2;          // word 0..7
    const int bit_off = (lane & 3) * 8;
    const uint32_t aw = __ldg(A_vec + w);
    const uint32_t cw = __ldg(C_vec + w);
    const uint32_t prev = (w == 0) ? F2_PREV_INIT : __ldg(C_vec + (w - 1));

    const uint32_t c1 = __funnelshift_l(prev, cw, 1);
    const uint32_t c2 = __funnelshift_l(prev, cw, 2);
    const uint32_t c3 = __funnelshift_l(prev, cw, 3);
    const uint32_t c4 = __funnelshift_l(prev, cw, 4);
    const uint32_t c5 = __funnelshift_l(prev, cw, 5);
    const uint32_t c6 = __funnelshift_l(prev, cw, 6);

    const uint32_t t56 = c5 ^ c6;
    const uint32_t t456 = c4 ^ t56;
    const uint32_t t3456 = c3 ^ t456;

    const uint32_t p0 = (aw ^ t3456) >> bit_off;
    const uint32_t p1 = (cw ^ t3456) >> bit_off;
    const uint32_t p2 = (c1 ^ t456) >> bit_off;
    const uint32_t p3 = (c1 ^ c2 ^ c5) >> bit_off;
    const uint32_t p4 = (c3 ^ t56) >> bit_off;
    const uint32_t p5 = (c1 ^ t3456 ^ c6) >> bit_off;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t code =
            ((p0 >> j) & 1u)
            | (((p1 >> j) & 1u) << 1)
            | (((p2 >> j) & 1u) << 2)
            | (((p3 >> j) & 1u) << 3)
            | (((p4 >> j) & 1u) << 4)
            | (((p5 >> j) & 1u) << 5);
        out[j] = scale * lut[code];
    }
}

// Decode 2-stage F2BP-2+2 (4.125 bpw, NMSE=0.0061) into out[8] in registers
__device__ __forceinline__ void f2bp22_decode_lane8(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0, float s0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1, float s1,
    int lane, const float* __restrict__ lut, float out[8])
{
    float st1[8];
    f2bp2_decode_lane8(A0, C0, s0, lane, lut, out);
    f2bp2_decode_lane8(A1, C1, s1, lane, lut, st1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] += st1[j];
}

// ============================================================================
// 1. F2BP-KV Dequantize Range Kernel (for Prefill SDPA)
//    Reconstructs F2BP-2+2 slots [start_p, end_p) -> unrotated BF16 (HKV, N, 256).
//    Grid: dim3(N, HKV), 32 threads (1 warp per vector).
// ============================================================================
__global__ void f2bp_kv_dequant_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0, const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1, const __half* __restrict__ S1,
    __nv_bfloat16* __restrict__ out, int start_p, int Lmax, int N)
{
    const int i = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    if (i >= N) return;
    __shared__ float s_lut[64];
    s_lut[lane] = F2_LUT[lane];
    s_lut[lane + 32] = F2_LUT[lane + 32];
    __syncwarp();
    const size_t slot = (size_t)kh * Lmax + (start_p + i);
    const size_t woff = slot * 8;
    float v[8];
    f2bp22_decode_lane8(
        A0 + woff, C0 + woff, __half2float(__ldg(S0 + slot)),
        A1 + woff, C1 + woff, __half2float(__ldg(S1 + slot)),
        lane, s_lut, v);
    rht256_inv_warp(v, lane);
    __nv_bfloat16* dst = out + ((size_t)kh * N + i) * 256 + lane * 8;
    __nv_bfloat16 buf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) buf[j] = __float2bfloat16(v[j]);
    *(uint4*)dst = *(const uint4*)buf;
}

// 1b. Sparse F2BP-KV Dequantize Selected Indices Kernel (for O(N) 1M Prefill SDPA)
//     Reconstructs ONLY the N selected slots INDICES[0..N-1] -> unrotated BF16 (HKV, N, 256).
//     Grid: dim3(N, HKV), 32 threads (1 warp per vector).
__global__ void f2bp_kv_dequant_indices_kernel(
    const uint32_t* __restrict__ A0, const uint32_t* __restrict__ C0, const __half* __restrict__ S0,
    const uint32_t* __restrict__ A1, const uint32_t* __restrict__ C1, const __half* __restrict__ S1,
    const int32_t* __restrict__ INDICES,
    __nv_bfloat16* __restrict__ out, int Lmax, int N)
{
    const int i = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    if (i >= N) return;
    __shared__ float s_lut[64];
    s_lut[lane] = F2_LUT[lane];
    s_lut[lane + 32] = F2_LUT[lane + 32];
    __syncwarp();
    const int p = INDICES[i];
    const size_t slot = (size_t)kh * (size_t)Lmax + (size_t)p;
    const size_t woff = slot * 8;
    float v[8];
    f2bp22_decode_lane8(
        A0 + woff, C0 + woff, __half2float(__ldg(S0 + slot)),
        A1 + woff, C1 + woff, __half2float(__ldg(S1 + slot)),
        lane, s_lut, v);
    rht256_inv_warp(v, lane);
    __nv_bfloat16* dst = out + ((size_t)kh * N + i) * 256 + lane * 8;
    __nv_bfloat16 buf[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) buf[j] = __float2bfloat16(v[j]);
    *(uint4*)dst = *(const uint4*)buf;
}

// ============================================================================
// 2. F2BP-KV Pre-Attention Kernel (q_norm, k_norm, RoPE, RHT-256 -> Q_rot + Hot Ring)
//    Grid: T blocks, 640 threads? Simpler: dim3(T), 1 warp per head = (HQ+2*HKV)=20 warps?
//    Even cleaner: dim3(HQ + 2*HKV, T), 32 threads (1 warp per head vector)!
//    Each warp loads 1 head (256 BF16), applies RMSNorm+RoPE (for Q/K), applies
//    2-round RHT-256 in registers, and writes Q_rot / hot_K_rot / hot_V_rot!
// ============================================================================
__global__ void f2bp_kv_pre_hot_kernel(
    const __nv_bfloat16* __restrict__ QKV,    // (T, qkv_stride)
    const void* __restrict__ QW,
    const void* __restrict__ KW,
    int q_w_f32, int k_w_f32,
    float eps_q, float eps_k,
    const __nv_bfloat16* __restrict__ COS,    // (T, cos_stride)
    const __nv_bfloat16* __restrict__ SIN,
    int cos_stride,
    __nv_bfloat16* __restrict__ HOT_K,        // (HKV, 1024, 256)
    __nv_bfloat16* __restrict__ HOT_V,        // (HKV, 1024, 256)
    const long long* __restrict__ POS_PTR,
    __nv_bfloat16* __restrict__ QOUT,         // (T, HQ, 256) in RHT-256 domain
    int HQ, int HKV, int rot_dim, int T)
{
    const int row = blockIdx.x;               // 0..HQ-1: Q, HQ..HQ+HKV-1: K, HQ+HKV..: V
    const int t = blockIdx.y;
    const int lane = threadIdx.x;             // 0..31
    if (t >= T) return;

    const long long pos = (*POS_PTR) + (long long)t;
    const size_t qkv_stride = (size_t)(HQ * 2 + 2 * HKV) * 256;
    const __nv_bfloat16* qkv_t = QKV + (size_t)t * qkv_stride;

    const __nv_bfloat16* src;
    if (row < HQ) {
        src = qkv_t + (size_t)row * 512;      // Q is interleaved with gate (stride 512)
    } else if (row < HQ + HKV) {
        src = qkv_t + (size_t)(HQ * 2 + (row - HQ)) * 256;
    } else {
        src = qkv_t + (size_t)(HQ * 2 + HKV + (row - HQ - HKV)) * 256;
    }

    float v[8];
    const uint4 u = *(const uint4*)(src + lane * 8);
    const __nv_bfloat16* vb = (const __nv_bfloat16*)&u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(vb[j]);

    // RMSNorm + partial RoPE for Q and K
    if (row < HQ + HKV) {
        const bool is_q = (row < HQ);
        const void* W = is_q ? QW : KW;
        const int w_f32 = is_q ? q_w_f32 : k_w_f32;
        const float eps = is_q ? eps_q : eps_k;

        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(v[j], v[j], ss);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps);

        const int base = lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = w_f32 ? ((const float*)W)[base + j]
                                   : __bfloat162float(((const __nv_bfloat16*)W)[base + j]);
            v[j] = qf_bf16_round(v[j] * inv * (1.0f + wv));
        }

        // Partial RoPE on first rot_dim (64) elements: lanes 0..7 (half = 32 -> partner lane ^ 4)
        // Shuffle unconditionally across all 32 lanes to avoid warp-divergent __shfl_xor_sync UB!
        const int half = rot_dim >> 1;
        const int partner_mask = half >> 3; // 32 / 8 = 4
        const bool is_first = (base < half);
        const __nv_bfloat16* cos_t = COS + (size_t)t * cos_stride;
        const __nv_bfloat16* sin_t = SIN + (size_t)t * cos_stride;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[j], partner_mask);
            if (base < rot_dim) {
                const float c = __bfloat162float(cos_t[base + j]);
                const float s = __bfloat162float(sin_t[base + j]);
                v[j] = is_first ? (v[j] * c - partner * s) : (v[j] * c + partner * s);
            }
        }
    }

    // Transform into 2-round RHT-256 domain in registers!
    rht256_fwd_warp(v, lane);

    __nv_bfloat16 outb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) outb[j] = __float2bfloat16(v[j]);

    if (row < HQ) {
        *(uint4*)(QOUT + ((size_t)t * HQ + row) * 256 + lane * 8) = *(const uint4*)outb;
    } else if (row < HQ + HKV) {
        const int kh = row - HQ;
        const int hslot = (int)(pos & QKV_HOT_MASK);
        *(uint4*)(HOT_K + ((size_t)kh * 1024 + hslot) * 256 + lane * 8) = *(const uint4*)outb;
    } else {
        const int kh = row - HQ - HKV;
        const int hslot = (int)(pos & QKV_HOT_MASK);
        *(uint4*)(HOT_V + ((size_t)kh * 1024 + hslot) * 256 + lane * 8) = *(const uint4*)outb;
    }
}

// ============================================================================
// 3. QSA Indexer Prep Kernel: RMSNorm(1+w) + partial RoPE(64) on Q_idx (T, 4, 128)
//    and copy raw K_idx (T, 128) to K_RAW_OUT for post-accept group commit.
//    Grid: dim3(QSA_NH + 1, T), 32 threads (1 warp per 128-dim vector, 4 elems/lane).
// ============================================================================
__global__ void qsa_prep_q_kernel(
    const __nv_bfloat16* __restrict__ QK,     // (T, 640) = [Q(4*128), K(128)]
    const void* __restrict__ QW,
    int q_w_f32, float eps,
    const __nv_bfloat16* __restrict__ COS,
    const __nv_bfloat16* __restrict__ SIN,
    int cos_stride,
    __nv_bfloat16* __restrict__ Q_OUT,        // (T, 4, 128)
    __nv_bfloat16* __restrict__ K_RAW_OUT,    // (T, 128)
    int rot_dim, int T)
{
    const int row = blockIdx.x;  // 0..3: Q heads, 4: raw K
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* src = QK + (size_t)t * 640 + (size_t)row * 128;
    const uint2 u = *(const uint2*)(src + lane * 4);
    if (row == QSA_NH) {
        *(uint2*)(K_RAW_OUT + (size_t)t * 128 + lane * 4) = u;
        return;
    }

    const __nv_bfloat16* vb = (const __nv_bfloat16*)&u;
    float v[4];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __bfloat162float(vb[j]);
        ss = fmaf(v[j], v[j], ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const int base = lane * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float wv = q_w_f32 ? ((const float*)QW)[base + j]
                                 : __bfloat162float(((const __nv_bfloat16*)QW)[base + j]);
        v[j] = qf_bf16_round(v[j] * inv * (1.0f + wv));
    }

    // Partial RoPE on first rot_dim (64) elems: half=32 -> partner_mask = 32/4 = 8
    const int half = rot_dim >> 1;
    const int partner_mask = half >> 2; // 8
    const bool is_first = (base < half);
    const __nv_bfloat16* cos_t = COS + (size_t)t * cos_stride;
    const __nv_bfloat16* sin_t = SIN + (size_t)t * cos_stride;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float partner = __shfl_xor_sync(0xffffffffu, v[j], partner_mask);
        if (base < rot_dim) {
            const float c = __bfloat162float(cos_t[base + j]);
            const float s = __bfloat162float(sin_t[base + j]);
            v[j] = is_first ? (v[j] * c - partner * s) : (v[j] * c + partner * s);
        }
    }

    __nv_bfloat16 outb[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) outb[j] = __float2bfloat16(v[j]);
    *(uint2*)(Q_OUT + ((size_t)t * QSA_NH + row) * 128 + lane * 4) = *(const uint2*)outb;
}

// ============================================================================
// 4. QSA Indexer Score Kernel: shared K_comp read across all T verify tokens
//    Grid: dim3(n_blocks_g), 256 threads (8 warps, each warp scores 1 group g).
//    Exits immediately if (*POS_PTR) + T <= 2048.
// ============================================================================
__device__ uint32_t g_qsa_hist[2048];
__device__ uint32_t g_qsa_meta[3]; // [0]=thr, [1]=write_above, [2]=write_eq

__global__ void qsa_score_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,  // (T, 4, 128)
    const __nv_bfloat16* __restrict__ K_comp, // (max_groups, 128)
    const long long* __restrict__ POS_PTR,
    float* __restrict__ SCORES,               // (T, max_groups)
    int max_groups, int T)
{
    const long long base_pos = *POS_PTR;
    if (base_pos + T <= 2048) return;
    const int n_groups = min((int)(base_pos >> 2), max_groups);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    constexpr float inv_sqrt_128 = 0.08838834764831845f;

    __shared__ __nv_bfloat16 s_Q[8][QSA_NH][128];
    const int total_u4 = T * 64;
    for (int idx = threadIdx.x; idx < total_u4; idx += blockDim.x) {
        ((uint4*)s_Q)[idx] = __ldg(((const uint4*)Q_idx) + idx);
    }
    __syncthreads();

    for (int g = blockIdx.x * 8 + warp_id; g < n_groups; g += stride) {
        const uint2 ku = __ldg((const uint2*)(K_comp + (size_t)g * 128 + lane * 4));
        const __nv_bfloat16* kb = (const __nv_bfloat16*)&ku;
        float kf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) kf[j] = __bfloat162float(kb[j]);

        float best_score = 0.0f;
        for (int t = 0; t < T; ++t) {
            float sum_relu = 0.0f;
            #pragma unroll
            for (int h = 0; h < QSA_NH; ++h) {
                const uint2 qu = *(const uint2*)(&s_Q[t][h][lane * 4]);
                const __nv_bfloat16* qb = (const __nv_bfloat16*)&qu;
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) dot = fmaf(__bfloat162float(qb[j]), kf[j], dot);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                sum_relu += fmaxf(dot, 0.0f);
            }
            best_score = fmaxf(best_score, sum_relu);
        }
        if (lane == 0) SCORES[g] = best_score * inv_sqrt_128;
    }
}

// 4b. INT8 Tensor-Core (mma.m16n8k32.s8) QSA Indexer Score Kernel!
//     Computes max_{t < T} sum_{h=0..3} relu(Q_idx[t,h] . K_comp[g]) / sqrt(128)
//     for all n_groups (up to 262,144 at 1M context) using Ampere INT8 Tensor Cores
//     (284 TOPS, coalesced uint4 loads, 0.5 shuffles/group -> full HBM roofline!).
__device__ __forceinline__ void qsa_mma_m16n8k32_s8(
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

__global__ void qsa_score_i8_kernel(
    const __nv_bfloat16* __restrict__ Q_idx,  // (T, 4, 128)
    const int8_t* __restrict__ K_comp_q8,     // (max_groups, 128)
    const __half* __restrict__ K_comp_s,      // (max_groups,)
    const long long* __restrict__ POS_PTR,
    float* __restrict__ SCORES,               // (max_groups,)
    int max_groups, int T)
{
    const long long base_pos = *POS_PTR;
    if (base_pos + T <= 2048) return;
    const int n_groups = min((int)(base_pos >> 2), max_groups);
    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int g_l = lane >> 2;        // 0..7
    const int lt = lane & 3;          // 0..3
    constexpr float inv_sqrt_128 = 0.08838834764831845f;

    // SMEM: 32 query rows (8 tokens * 4 heads) x 128 int8 = 4 KB, 16-byte aligned!
    __shared__ __align__(16) int8_t s_Qq[32][128];
    __shared__ float s_Qs[32];

    const int total_q = T * QSA_NH;
    for (int qv = wid; qv < 32; qv += 8) {
        if (qv < total_q) {
            const uint2 qu = __ldg((const uint2*)(Q_idx + (size_t)qv * 128 + lane * 4));
            const __nv_bfloat16* qb = (const __nv_bfloat16*)&qu;
            float qf[4];
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qf[j] = __bfloat162float(qb[j]);
                amax = fmaxf(amax, fabsf(qf[j]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
            const float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            uint32_t packed = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int qi = max(-127, min(127, __float2int_rn(qf[j] * inv_s)));
                packed |= ((uint32_t)(qi & 0xFF)) << (j * 8);
            }
            ((uint32_t*)s_Qq[qv])[lane] = packed;
            if (lane == 0) s_Qs[qv] = sc * inv_sqrt_128;
        } else {
            ((uint32_t*)s_Qq[qv])[lane] = 0u;
            if (lane == 0) s_Qs[qv] = 0.0f;
        }
    }
    __syncthreads();

    const int n_tiles = (T + 1) >> 1; // 1..4 tiles of 8 query rows (= 2 tokens/tile)
    // Preload Q into registers? Each warp can just read from 4 KB SMEM (1-cycle broadcast)
    const int warp_stride = gridDim.x * 8;
    const int my_warp = blockIdx.x * 8 + wid;

    for (int g0 = my_warp * 16; g0 < n_groups; g0 += warp_stride * 16) {
        const int r0 = g0 + g_l;
        const int r1 = g0 + g_l + 8;
        const bool v0 = r0 < n_groups;
        const bool v1 = r1 < n_groups;

        const uint4* krow0 = (const uint4*)(K_comp_q8 + (size_t)(v0 ? r0 : 0) * 128);
        const uint4* krow1 = (const uint4*)(K_comp_q8 + (size_t)(v1 ? r1 : 0) * 128);

        // Load all 128 bytes of K_comp[r0] and K_comp[r1] ONCE into registers (2 uint4 per row!)
        const uint4 k0a = v0 ? __ldg(&krow0[lt])     : make_uint4(0, 0, 0, 0);
        const uint4 k0b = v0 ? __ldg(&krow0[4 + lt]) : make_uint4(0, 0, 0, 0);
        const uint4 k1a = v1 ? __ldg(&krow1[lt])     : make_uint4(0, 0, 0, 0);
        const uint4 k1b = v1 ? __ldg(&krow1[4 + lt]) : make_uint4(0, 0, 0, 0);

        float best0 = 0.0f;
        float best1 = 0.0f;

        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint4* xrow = (const uint4*)(s_Qq[nt * 8 + g_l]);
            const uint4 xa = xrow[lt];
            const uint4 xb = xrow[4 + lt];

            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            qsa_mma_m16n8k32_s8(c0, c1, c2, c3, k0a.x, k1a.x, k0a.y, k1a.y, xa.x, xa.y);
            qsa_mma_m16n8k32_s8(c0, c1, c2, c3, k0a.z, k1a.z, k0a.w, k1a.w, xa.z, xa.w);
            qsa_mma_m16n8k32_s8(c0, c1, c2, c3, k0b.x, k1b.x, k0b.y, k1b.y, xb.x, xb.y);
            qsa_mma_m16n8k32_s8(c0, c1, c2, c3, k0b.z, k1b.z, k0b.w, k1b.w, xb.z, xb.w);

            const float qs0 = s_Qs[nt * 8 + 2 * lt];
            const float qs1 = s_Qs[nt * 8 + 2 * lt + 1];

            // Sum ReLU across 4 heads of each token (lt=0,1 -> token 2*nt; lt=2,3 -> token 2*nt+1)
            float sr0 = (c0 > 0 ? (float)c0 * qs0 : 0.0f) + (c1 > 0 ? (float)c1 * qs1 : 0.0f);
            float sr1 = (c2 > 0 ? (float)c2 * qs0 : 0.0f) + (c3 > 0 ? (float)c3 * qs1 : 0.0f);
            sr0 += __shfl_xor_sync(0xffffffffu, sr0, 1);
            sr1 += __shfl_xor_sync(0xffffffffu, sr1, 1);
            // Max across the 2 tokens in this tile
            sr0 = fmaxf(sr0, __shfl_xor_sync(0xffffffffu, sr0, 2));
            sr1 = fmaxf(sr1, __shfl_xor_sync(0xffffffffu, sr1, 2));
            best0 = fmaxf(best0, sr0);
            best1 = fmaxf(best1, sr1);
        }

        if (lt == 0) {
            if (v0) SCORES[r0] = best0 * __half2float(__ldg(K_comp_s + r0));
            if (v1) SCORES[r1] = best1 * __half2float(__ldg(K_comp_s + r1));
        }
    }
}

// ============================================================================
// 5. QSA Top-512 Radix Histogram Selection Kernel (1 block per verify token t)
//    Non-negative float32 scores have order-preserving uint32 bit patterns!
//    Uses 11-bit coarse histogram (2048 bins in 8 KB SMEM) -> exact threshold
//    bin -> gathers all g strictly above + fills ties up to 512.
// ============================================================================
__global__ void qsa_topk512_hist_kernel(
    const float* __restrict__ SCORES,
    const long long* __restrict__ POS_PTR,
    int max_groups, int T)
{
    const long long base_pos = *POS_PTR;
    if (base_pos + T <= 2048) return;
    const int n_groups = min((int)(base_pos >> 2), max_groups);
    if (n_groups <= QSA_TOP_G) return;

    __shared__ uint32_t s_hist[2048];
    const int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) s_hist[i] = 0u;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + tid; g < n_groups; g += stride) {
        uint32_t u = __float_as_uint(SCORES[g]);
        uint32_t bin = (u <= 0x3C000000u) ? 0u : min(2047u, (u - 0x3C000000u) >> 18);
        if (bin > 0u) atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int i = tid; i < 2048; i += blockDim.x) {
        uint32_t c = s_hist[i];
        if (c > 0u) atomicAdd(&g_qsa_hist[i], c);
    }
}

__global__ void qsa_topk512_thr_kernel(
    const long long* __restrict__ POS_PTR,
    int max_groups, int T)
{
    const long long base_pos = *POS_PTR;
    if (base_pos + T <= 2048) return;
    const int n_groups = min((int)(base_pos >> 2), max_groups);
    if (n_groups <= QSA_TOP_G) return;

    // 256 threads in descending bin order: thread tid owns bins [2047 - tid*8 .. 2040 - tid*8]
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int b_hi = 2047 - tid * 8;

    uint32_t vals[8];
    uint32_t local_sum = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int b = b_hi - j;
        uint32_t c = (b >= 1) ? g_qsa_hist[b] : 0u;
        g_qsa_hist[b] = 0u;
        vals[j] = c;
        local_sum += c;
    }

    // Inclusive warp prefix sum over local_sum
    uint32_t w_inc = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += n;
    }
    __shared__ uint32_t s_warp_tot[8];
    if (lane == 31) s_warp_tot[wid] = w_inc;
    __syncthreads();

    // Exclusive prefix sum across 8 warps (done in warp 0)
    if (wid == 0) {
        uint32_t v = (lane < 8) ? s_warp_tot[lane] : 0u;
        uint32_t inc = v;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += n;
        }
        if (lane < 8) s_warp_tot[lane] = inc - v; // exclusive!
    }
    __syncthreads();

    const uint32_t my_end = s_warp_tot[wid] + w_inc;
    const uint32_t my_start = my_end - local_sum;

    // Exactly one thread crosses QSA_TOP_G (unless total < QSA_TOP_G, handled by tid==255)
    if (my_start < (uint32_t)QSA_TOP_G && my_end >= (uint32_t)QSA_TOP_G) {
        uint32_t acc = my_start;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t c = vals[j];
            if (acc + c >= (uint32_t)QSA_TOP_G) {
                g_qsa_meta[0] = (uint32_t)(b_hi - j);
                g_qsa_meta[1] = 0u;
                g_qsa_meta[2] = acc;
                return;
            }
            acc += c;
        }
    } else if (tid == 255 && my_end < (uint32_t)QSA_TOP_G) {
        g_qsa_meta[0] = 0u;
        g_qsa_meta[1] = 0u;
        g_qsa_meta[2] = my_end;
    }
}

__global__ void qsa_topk512_scatter_kernel(
    const float* __restrict__ SCORES,
    const long long* __restrict__ POS_PTR,
    int32_t* __restrict__ TOP_GROUPS,
    int max_groups, int T)
{
    const long long base_pos = *POS_PTR;
    if (base_pos + T <= 2048) return;
    const int n_groups = min((int)(base_pos >> 2), max_groups);
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if (n_groups <= QSA_TOP_G) {
        for (int i = gid; i < QSA_TOP_G; i += stride)
            TOP_GROUPS[i] = (i < n_groups) ? i : -1;
        return;
    }

    const uint32_t thr = g_qsa_meta[0];
    for (int g = gid; g < n_groups; g += stride) {
        uint32_t u = __float_as_uint(SCORES[g]);
        uint32_t bin = (u <= 0x3C000000u) ? 0u : min(2047u, (u - 0x3C000000u) >> 18);
        if (bin > thr) {
            uint32_t pos = atomicAdd(&g_qsa_meta[1], 1u);
            if (pos < (uint32_t)QSA_TOP_G) TOP_GROUPS[pos] = g;
        } else if (bin == thr) {
            uint32_t pos = atomicAdd(&g_qsa_meta[2], 1u);
            if (pos < (uint32_t)QSA_TOP_G) TOP_GROUPS[pos] = g;
        }
    }
}

// ============================================================================
// 6. Unified QSA Sparse + Sealed F2BP-KV Verify Partial Kernel
//    Grid: dim3(NC, HKV, 1) with NC = QKV_MAX_SPLITS (32), T * 64 threads
//    (2 warps per token, 4 Q heads per warp -> zero register spill!).
//    - If base_pos + T <= 2048: dense causal over [0, base_pos + t]
//    - If base_pos + T >  2048: QSA sparse over TOP_GROUPS[t, 0..511] (2048 slots)
//      + tail slots [4 * n_groups .. base_pos + t]!
//    - For any slot p:
//      - p < sealed_len: decode F2BP-2+2 in registers (3.88x less HBM!)
//      - p >= sealed_len: read BF16 hot ring HOT_K/V[p & 1023]
// ============================================================================
__global__ void qsa_f2bp_attn_partial_kernel(
    const __nv_bfloat16* __restrict__ Q,          // (T, HQ, 256) in RHT-256 domain
    const uint32_t* __restrict__ KA0, const uint32_t* __restrict__ KC0, const __half* __restrict__ KS0,
    const uint32_t* __restrict__ KA1, const uint32_t* __restrict__ KC1, const __half* __restrict__ KS1,
    const uint32_t* __restrict__ VA0, const uint32_t* __restrict__ VC0, const __half* __restrict__ VS0,
    const uint32_t* __restrict__ VA1, const uint32_t* __restrict__ VC1, const __half* __restrict__ VS1,
    const __nv_bfloat16* __restrict__ HOT_K,      // (HKV, 1024, 256) in RHT-256 domain
    const __nv_bfloat16* __restrict__ HOT_V,      // (HKV, 1024, 256) in RHT-256 domain
    const int32_t* __restrict__ TOP_GROUPS,       // (512,) shared across speculative window T
    const long long* __restrict__ POS_PTR,
    const long long* __restrict__ SEALED_PTR,
    float* __restrict__ Om,                       // (T, NC, HQ, 256)
    float* __restrict__ Mx,                       // (T, NC, HQ)
    float* __restrict__ Lx,                       // (T, NC, HQ)
    int Lmax, int T, float scale)
{
    // Grid: dim3(NC, HKV * 2, 1), blockDim.x = T * 32 (1 warp per token t, 4 Q heads per warp).
    // All T warps cooperatively decode 4 slots of K & V into 8 KB SMEM, then all T tokens
    // attend to those same decoded K/V vectors -> T-fold HBM & F2BP decode reuse!
    constexpr int HG = QKV_G / 2; // 4 heads per warp
    const int c = blockIdx.x;
    const int kh_half = blockIdx.y;
    const int kh = kh_half >> 1;
    const int h_off = (kh_half & 1) * HG;
    const int NC = gridDim.x;
    const int HQ = (gridDim.y >> 1) * QKV_G;
    const int t = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const long long base_pos = *POS_PTR;
    const long long sealed_len = *SEALED_PTR;
    const long long my_max_p = base_pos + (long long)t;
    const bool use_sparse = (base_pos + T > 2048);

    float q[HG][QKV_DL], acc[HG][QKV_DL], m[HG], l[HG];
    const __nv_bfloat16* qt = Q + (size_t)t * HQ * 256;
    #pragma unroll
    for (int h = 0; h < HG; ++h) {
        const uint4 u = *(const uint4*)(qt + (size_t)(kh * QKV_G + h_off + h) * 256 + lane * 8);
        const __nv_bfloat16* qb = (const __nv_bfloat16*)&u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q[h][j] = __bfloat162float(qb[j]);
            acc[h][j] = 0.0f;
        }
        m[h] = -INFINITY;
        l[h] = 0.0f;
    }

    __shared__ float s_lut[64];
    __shared__ float s_K[4][256];
    __shared__ float s_V[4][256];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) s_lut[i] = F2_LUT[i];
    __syncthreads();

    auto attend_quad = [&](int p0, int n_valid) {
        const int n_vecs = n_valid << 1;
        for (int w = t; w < n_vecs; w += T) {
            const int r = w >> 1;
            const int is_v = w & 1;
            const int p = p0 + r;
            float tmp[8];
            if ((long long)p < sealed_len) {
                const size_t slot = (size_t)kh * Lmax + (size_t)p;
                const size_t woff = slot * 8;
                if (!is_v) {
                    f2bp22_decode_lane8(
                        KA0 + woff, KC0 + woff, __half2float(__ldg(KS0 + slot)),
                        KA1 + woff, KC1 + woff, __half2float(__ldg(KS1 + slot)),
                        lane, s_lut, tmp);
                } else {
                    f2bp22_decode_lane8(
                        VA0 + woff, VC0 + woff, __half2float(__ldg(VS0 + slot)),
                        VA1 + woff, VC1 + woff, __half2float(__ldg(VS1 + slot)),
                        lane, s_lut, tmp);
                }
            } else {
                const int hslot = p & QKV_HOT_MASK;
                const size_t hoff = ((size_t)kh * 1024 + hslot) * 256 + lane * 8;
                const uint4 u = __ldg((const uint4*)((!is_v ? HOT_K : HOT_V) + hoff));
                const __nv_bfloat16* b = (const __nv_bfloat16*)&u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) tmp[j] = __bfloat162float(b[j]);
            }
            float* dst_s = (!is_v) ? s_K[r] : s_V[r];
            *(float4*)(dst_s + lane * 8) = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            *(float4*)(dst_s + lane * 8 + 4) = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
        __syncthreads();

        for (int r = 0; r < n_valid; ++r) {
            const int p = p0 + r;
            if ((long long)p > my_max_p) break;
            const float4 k0 = *(const float4*)(&s_K[r][lane * 8]);
            const float4 k1 = *(const float4*)(&s_K[r][lane * 8 + 4]);
            const float4 v0 = *(const float4*)(&s_V[r][lane * 8]);
            const float4 v1 = *(const float4*)(&s_V[r][lane * 8 + 4]);
            const float kf[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
            const float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

            #pragma unroll
            for (int h = 0; h < HG; ++h) {
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(q[h][j], kf[j], s);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                s *= scale;
                const float mn = fmaxf(m[h], s);
                const float a = __expf(m[h] - mn), e = __expf(s - mn);
                l[h] = l[h] * a + e;
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(acc[h][j], a, e * vf[j]);
                m[h] = mn;
            }
        }
        __syncthreads();
    };

    if (!use_sparse) {
        const int max_total = min((int)(base_pos + T), Lmax);
        const int chunk = max(16, (max_total + NC - 1) / NC);
        const int start_p = c * chunk;
        const int end_p = min(max_total, start_p + chunk);
        for (int p0 = start_p; p0 < end_p; p0 += 4) {
            attend_quad(p0, min(4, end_p - p0));
        }
    } else {
        const int g_per_c = (QSA_TOP_G + NC - 1) / NC;
        const int g0 = c * g_per_c;
        const int g1 = min(QSA_TOP_G, g0 + g_per_c);
        for (int gi = g0; gi < g1; ++gi) {
            const int g = __ldg(TOP_GROUPS + gi);
            if (g < 0) continue;
            attend_quad(g << 2, 4);
        }
        if (c == 0) {
            const int tail_start = (int)((base_pos >> 2) << 2);
            const int tail_end = min((int)(base_pos + T), Lmax);
            for (int p0 = tail_start; p0 < tail_end; p0 += 4) {
                attend_quad(p0, min(4, tail_end - p0));
            }
        }
    }

    const size_t base_om = ((size_t)t * NC + c) * HQ + kh * QKV_G + h_off;
    #pragma unroll
    for (int h = 0; h < HG; ++h) {
        float* dst = Om + (base_om + h) * 256 + lane * 8;
        *(float4*)(dst) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        *(float4*)(dst + 4) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < HG; ++h) {
            Mx[base_om + h] = m[h];
            Lx[base_om + h] = l[h];
        }
    }
}

// ============================================================================
// 7. Merge + Inverse RHT-256 + Output Gate Kernel
//    Grid: dim3(HQ, T), 32 threads (1 warp per head -> 8 elems/lane -> exact
//    in-register inverse RHT-256 before sigmoid(gate)!).
// ============================================================================
__global__ void qsa_f2bp_merge_irht_gate_kernel(
    const float* __restrict__ Om,              // (T, NC, HQ, 256)
    const float* __restrict__ Mx,              // (T, NC, HQ)
    const float* __restrict__ Lx,              // (T, NC, HQ)
    const __nv_bfloat16* __restrict__ gate0,   // QKV + 256
    int gate_head_stride,                      // 512
    int qkv_tok_stride,
    __nv_bfloat16* __restrict__ out,           // (T, HQ * 256)
    int NC)
{
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;              // 0..31
    const int HQ = gridDim.x;
    const size_t t_off = (size_t)t * NC * HQ;

    float Mg = -INFINITY;
    for (int c = 0; c < NC; ++c) {
        const size_t idx = t_off + (size_t)c * HQ + h;
        if (Lx[idx] > 0.0f) Mg = fmaxf(Mg, Mx[idx]);
    }
    float num[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float den = 0.0f;
    for (int c = 0; c < NC; ++c) {
        const size_t idx = t_off + (size_t)c * HQ + h;
        const float L = Lx[idx];
        if (L > 0.0f) {
            const float a = __expf(Mx[idx] - Mg);
            const float* op = Om + idx * 256 + lane * 8;
            const float4 v0 = *(const float4*)(op);
            const float4 v1 = *(const float4*)(op + 4);
            num[0] = fmaf(a, v0.x, num[0]); num[1] = fmaf(a, v0.y, num[1]);
            num[2] = fmaf(a, v0.z, num[2]); num[3] = fmaf(a, v0.w, num[3]);
            num[4] = fmaf(a, v1.x, num[4]); num[5] = fmaf(a, v1.y, num[5]);
            num[6] = fmaf(a, v1.z, num[6]); num[7] = fmaf(a, v1.w, num[7]);
            den = fmaf(a, L, den);
        }
    }
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) num[j] *= inv_den;

    // Inverse 2-round RHT-256 back to original head space!
    rht256_inv_warp(num, lane);

    const uint4 gu = *(const uint4*)(gate0 + (size_t)t * qkv_tok_stride + (size_t)h * gate_head_stride + lane * 8);
    const __nv_bfloat16* gb = (const __nv_bfloat16*)&gu;
    __nv_bfloat16 outb[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = qf_bf16_round(num[j]);
        const float gv = __bfloat162float(gb[j]);
        const float sg = qf_bf16_round(1.0f / (1.0f + __expf(-gv)));
        outb[j] = __float2bfloat16(o * sg);
    }
    *(uint4*)(out + ((size_t)t * HQ + h) * 256 + lane * 8) = *(const uint4*)outb;
}

// ============================================================================
// C API entry points
// ============================================================================
extern "C" int qsa_f2bp_num_splits() { return QKV_MAX_SPLITS; }

extern "C" void launch_f2bp_kv_dequant(
    const void* A0, const void* C0, const void* S0,
    const void* A1, const void* C1, const void* S1,
    void* out, int start_p, int Lmax, int HKV, int N, cudaStream_t stream)
{
    if (N <= 0) return;
    f2bp_kv_dequant_kernel<<<dim3(N, HKV), 32, 0, stream>>>(
        (const uint32_t*)A0, (const uint32_t*)C0, (const __half*)S0,
        (const uint32_t*)A1, (const uint32_t*)C1, (const __half*)S1,
        (__nv_bfloat16*)out, start_p, Lmax, N);
}

extern "C" void launch_f2bp_kv_pre_hot(
    const void* QKV, const void* QW, const void* KW, int q_w_f32, int k_w_f32,
    float eps_q, float eps_k, const void* COS, const void* SIN, int cos_stride,
    void* HOT_K, void* HOT_V, const void* POS_PTR, void* QOUT,
    int HQ, int HKV, int rot_dim, int T, cudaStream_t stream)
{
    f2bp_kv_pre_hot_kernel<<<dim3(HQ + 2 * HKV, T), 32, 0, stream>>>(
        (const __nv_bfloat16*)QKV, QW, KW, q_w_f32, k_w_f32, eps_q, eps_k,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN, cos_stride,
        (__nv_bfloat16*)HOT_K, (__nv_bfloat16*)HOT_V, (const long long*)POS_PTR,
        (__nv_bfloat16*)QOUT, HQ, HKV, rot_dim, T);
}

extern "C" void launch_qsa_prep_and_topk(
    const void* QK, const void* QW, int q_w_f32, float eps,
    const void* COS, const void* SIN, int cos_stride,
    void* Q_IDX, void* K_RAW_OUT,
    const void* K_COMP, const void* POS_PTR,
    void* SCORES, void* TOP_GROUPS,
    int max_groups, int rot_dim, int T, cudaStream_t stream)
{
    qsa_prep_q_kernel<<<dim3(QSA_NH + 1, T), 32, 0, stream>>>(
        (const __nv_bfloat16*)QK, QW, q_w_f32, eps,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN, cos_stride,
        (__nv_bfloat16*)Q_IDX, (__nv_bfloat16*)K_RAW_OUT, rot_dim, T);
    const int n_blocks = 128;
    qsa_score_kernel<<<n_blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)Q_IDX, (const __nv_bfloat16*)K_COMP,
        (const long long*)POS_PTR, (float*)SCORES, max_groups, T);
    qsa_topk512_hist_kernel<<<32, 256, 0, stream>>>(
        (const float*)SCORES, (const long long*)POS_PTR, max_groups, T);
    qsa_topk512_thr_kernel<<<1, 256, 0, stream>>>(
        (const long long*)POS_PTR, max_groups, T);
    qsa_topk512_scatter_kernel<<<32, 256, 0, stream>>>(
        (const float*)SCORES, (const long long*)POS_PTR,
        (int32_t*)TOP_GROUPS, max_groups, T);
}

extern "C" void launch_qsa_f2bp_attn_verify(
    const void* Q,
    const void* KA0, const void* KC0, const void* KS0,
    const void* KA1, const void* KC1, const void* KS1,
    const void* VA0, const void* VC0, const void* VS0,
    const void* VA1, const void* VC1, const void* VS1,
    const void* HOT_K, const void* HOT_V,
    const void* TOP_GROUPS, const void* POS_PTR, const void* SEALED_PTR,
    void* Om, void* Mx, void* Lx, const void* gate0,
    int gate_head_stride, int qkv_tok_stride, void* out,
    int HKV, int Lmax, int T, float scale, cudaStream_t stream)
{
    const int NC = QKV_MAX_SPLITS;
    const int HQ = HKV * QKV_G;
    qsa_f2bp_attn_partial_kernel<<<dim3(NC, HKV * 2, 1), T * 32, 0, stream>>>(
        (const __nv_bfloat16*)Q,
        (const uint32_t*)KA0, (const uint32_t*)KC0, (const __half*)KS0,
        (const uint32_t*)KA1, (const uint32_t*)KC1, (const __half*)KS1,
        (const uint32_t*)VA0, (const uint32_t*)VC0, (const __half*)VS0,
        (const uint32_t*)VA1, (const uint32_t*)VC1, (const __half*)VS1,
        (const __nv_bfloat16*)HOT_K, (const __nv_bfloat16*)HOT_V,
        (const int32_t*)TOP_GROUPS, (const long long*)POS_PTR, (const long long*)SEALED_PTR,
        (float*)Om, (float*)Mx, (float*)Lx, Lmax, T, scale);
    qsa_f2bp_merge_irht_gate_kernel<<<dim3(HQ, T), 32, 0, stream>>>(
        (const float*)Om, (const float*)Mx, (const float*)Lx,
        (const __nv_bfloat16*)gate0, gate_head_stride, qkv_tok_stride,
        (__nv_bfloat16*)out, NC);
}

extern "C" void launch_f2bp_kv_dequant_indices(
    const void* A0, const void* C0, const void* S0,
    const void* A1, const void* C1, const void* S1,
    const void* INDICES, void* out, int Lmax, int HKV, int N, cudaStream_t stream)
{
    if (N <= 0) return;
    f2bp_kv_dequant_indices_kernel<<<dim3(N, HKV), 32, 0, stream>>>(
        (const uint32_t*)A0, (const uint32_t*)C0, (const __half*)S0,
        (const uint32_t*)A1, (const uint32_t*)C1, (const __half*)S1,
        (const int32_t*)INDICES, (__nv_bfloat16*)out, Lmax, N);
}

extern "C" void launch_qsa_prep_and_topk_i8(
    const void* QK, const void* QW, int q_w_f32, float eps,
    const void* COS, const void* SIN, int cos_stride,
    void* Q_IDX, void* K_RAW_OUT,
    const void* K_COMP_Q8, const void* K_COMP_S, const void* POS_PTR,
    void* SCORES, void* TOP_GROUPS,
    int max_groups, int rot_dim, int T, cudaStream_t stream)
{
    qsa_prep_q_kernel<<<dim3(QSA_NH + 1, T), 32, 0, stream>>>(
        (const __nv_bfloat16*)QK, QW, q_w_f32, eps,
        (const __nv_bfloat16*)COS, (const __nv_bfloat16*)SIN, cos_stride,
        (__nv_bfloat16*)Q_IDX, (__nv_bfloat16*)K_RAW_OUT, rot_dim, T);
    const int n_blocks = 160;
    qsa_score_i8_kernel<<<n_blocks, 256, 0, stream>>>(
        (const __nv_bfloat16*)Q_IDX, (const int8_t*)K_COMP_Q8, (const __half*)K_COMP_S,
        (const long long*)POS_PTR, (float*)SCORES, max_groups, T);
    qsa_topk512_hist_kernel<<<32, 256, 0, stream>>>(
        (const float*)SCORES, (const long long*)POS_PTR, max_groups, T);
    qsa_topk512_thr_kernel<<<1, 256, 0, stream>>>(
        (const long long*)POS_PTR, max_groups, T);
    qsa_topk512_scatter_kernel<<<32, 256, 0, stream>>>(
        (const float*)SCORES, (const long long*)POS_PTR,
        (int32_t*)TOP_GROUPS, max_groups, T);
}

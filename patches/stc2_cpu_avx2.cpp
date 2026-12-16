#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

// ============================================================================
// High-Bandwidth AVX2 + OpenMP In-Place STC2 Expert GEMV/GEMM in Host RAM
//
// Features:
//   1. Fast 16x256 byte-at-a-time LUT packer (`stc2_pack_ram_blocks_cpu`):
//      converts raw disk `(stc2_m, stc2_scale, stc2_s0)` -> `Stc2RamBlock`
//      ~15x faster than bit-serial packing (16 table lookups per 128-weight block).
//   2. Overflow-free bit-exact AVX2 GEMM (`stc2_cpu_avx2_gemm`, `stc2_cpu_avx2_gemm_batch`):
//      uses unsigned magnitudes m in {12, 41, 72, 127} and `_mm256_sign_epi8` on
//      symmetric int8 activations so `_mm256_maddubs_epi16` never saturates
//      (proved in STCQuant.FP8ExactEmbed.stc2_maddubs_no_overflow).
//   3. Exact 2-round RHT-128 + SwiGLU clamp epilogue (`stc2_cpu_swiglu_rht128_quant`):
//      100% bit-exact int8 parity with Triton `silu_mul_rotate128_quantize_int8`.
//   4. Fused multi-expert SwiGLU batch runner (`stc2_cpu_run_experts_batch`):
//      executes w1, w3 -> SwiGLU+RHT128 -> w2 for all RAM experts of a layer
//      in a single C++ call with zero PCIe weight transfers.
// ============================================================================

struct alignas(4) Stc2RamBlock {
    uint32_t a[4];
    uint32_t u[4];
    uint32_t hdr;
};

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static const uint8_t S0_TO_PREV4[16] = {
    0, 5, 11, 14, 6, 3, 13, 8, 12, 9, 7, 2, 10, 15, 1, 4
};

// 16 x 256 byte-at-a-time controller-form rollout table:
// entry = (next_state << 8) | u_byte
static uint16_t g_ctrl_lut[16][256];
static bool g_ctrl_lut_ready = false;

static void init_ctrl_lut() {
    if (g_ctrl_lut_ready) return;
    for (uint32_t s0 = 0; s0 < 16; ++s0) {
        for (uint32_t tb = 0; tb < 256; ++tb) {
            uint32_t st = s0;
            uint32_t ub = 0;
            for (int bit = 0; bit < 8; ++bit) {
                uint32_t y0 = st & 1u;
                uint32_t tau = (tb >> bit) & 1u;
                st = (st >> 1) ^ (y0 ? 12u : 0u) ^ (tau ? 7u : 0u);
                uint32_t ut = ((st >> 1) ^ (st >> 3)) & 1u;
                ub |= (ut << bit);
            }
            g_ctrl_lut[s0][tb] = (uint16_t)((st << 8) | ub);
        }
    }
    g_ctrl_lut_ready = true;
}

extern "C" void stc2_pack_ram_blocks_cpu(
    const uint32_t* __restrict__ words_col, // (8, rows*kb) int32 as stored on disk
    const uint16_t* __restrict__ scales,    // (rows*kb) fp16
    const uint8_t*  __restrict__ s0_arr,    // (rows*kb) uint8
    Stc2RamBlock*   __restrict__ out,       // (rows*kb) output blocks
    int rows, int kb)
{
    init_ctrl_lut();
    const int nblk = rows * kb;
    #pragma omp parallel for schedule(static)
    for (int idx = 0; idx < nblk; ++idx) {
        uint32_t w0 = words_col[(size_t)0 * nblk + idx];
        uint32_t w1 = words_col[(size_t)1 * nblk + idx];
        uint32_t w2 = words_col[(size_t)2 * nblk + idx];
        uint32_t w3 = words_col[(size_t)3 * nblk + idx];
        uint32_t w4 = words_col[(size_t)4 * nblk + idx];
        uint32_t w5 = words_col[(size_t)5 * nblk + idx];
        uint32_t w6 = words_col[(size_t)6 * nblk + idx];
        uint32_t w7 = words_col[(size_t)7 * nblk + idx];

        uint32_t a[4], b[4];
        a[0] = _pext_u32(w0, 0x55555555u) | (_pext_u32(w1, 0x55555555u) << 16);
        b[0] = _pext_u32(w0, 0xAAAAAAAAu) | (_pext_u32(w1, 0xAAAAAAAAu) << 16);
        a[1] = _pext_u32(w2, 0x55555555u) | (_pext_u32(w3, 0x55555555u) << 16);
        b[1] = _pext_u32(w2, 0xAAAAAAAAu) | (_pext_u32(w3, 0xAAAAAAAAu) << 16);
        a[2] = _pext_u32(w4, 0x55555555u) | (_pext_u32(w5, 0x55555555u) << 16);
        b[2] = _pext_u32(w4, 0xAAAAAAAAu) | (_pext_u32(w5, 0xAAAAAAAAu) << 16);
        a[3] = _pext_u32(w6, 0x55555555u) | (_pext_u32(w7, 0x55555555u) << 16);
        b[3] = _pext_u32(w6, 0xAAAAAAAAu) | (_pext_u32(w7, 0xAAAAAAAAu) << 16);

        uint32_t s = s0_arr[idx] & 15u;
        uint32_t prev4 = S0_TO_PREV4[s];
        uint32_t st = s;
        uint32_t u[4];
        for (int q = 0; q < 4; ++q) {
            uint32_t tau = a[q] ^ b[q];
            uint16_t e0 = g_ctrl_lut[st][tau & 0xFFu];         st = e0 >> 8;
            uint16_t e1 = g_ctrl_lut[st][(tau >> 8) & 0xFFu];  st = e1 >> 8;
            uint16_t e2 = g_ctrl_lut[st][(tau >> 16) & 0xFFu]; st = e2 >> 8;
            uint16_t e3 = g_ctrl_lut[st][(tau >> 24) & 0xFFu]; st = e3 >> 8;
            u[q] = (uint32_t)(e0 & 0xFFu)
                 | ((uint32_t)(e1 & 0xFFu) << 8)
                 | ((uint32_t)(e2 & 0xFFu) << 16)
                 | ((uint32_t)(e3 & 0xFFu) << 24);
        }
        Stc2RamBlock blk;
        blk.a[0] = a[0]; blk.a[1] = a[1]; blk.a[2] = a[2]; blk.a[3] = a[3];
        blk.u[0] = u[0]; blk.u[1] = u[1]; blk.u[2] = u[2]; blk.u[3] = u[3];
        blk.hdr = (uint32_t)scales[idx] | (prev4 << 16);
        out[idx] = blk;
    }
}

static inline void decode32_mag_sign(
    uint32_t a32, uint32_t b32, uint32_t s32,
    __m256i& mag_out, __m256i& sgn_out,
    const __m256i shuf, const __m256i bitm, const __m256i mag_lut,
    const __m256i c1, const __m256i c2)
{
    __m256i ba = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)a32), shuf), bitm);
    __m256i bb = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)b32), shuf), bitm);
    __m256i bs = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)s32), shuf), bitm);

    __m256i ea = _mm256_cmpeq_epi8(ba, bitm);
    __m256i eb = _mm256_cmpeq_epi8(bb, bitm);
    __m256i es = _mm256_cmpeq_epi8(bs, bitm);

    __m256i idx = _mm256_or_si256(_mm256_and_si256(ea, c1), _mm256_and_si256(eb, c2));
    mag_out = _mm256_shuffle_epi8(mag_lut, idx);
    sgn_out = _mm256_or_si256(es, c1);
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i vlow = _mm256_castsi256_si128(v);
    __m128i vhigh = _mm256_extracti128_si256(v, 1);
    vlow = _mm_add_epi32(vlow, vhigh);
    __m128i hi64 = _mm_unpackhi_epi64(vlow, vlow);
    __m128i sum64 = _mm_add_epi32(vlow, hi64);
    __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

template <int T_CONST>
static void stc2_cpu_avx2_gemm_impl(
    const Stc2RamBlock* __restrict__ blocks,
    const int8_t*       __restrict__ X_i8,
    const float*        __restrict__ XSC,
    float*              __restrict__ Y,
    int M, int KB)
{
    const float scale_k = 1.8525f / 127.0f;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_set1_epi64x(0x8040201008040201ULL);
    const __m256i mag_lut = _mm256_setr_epi8(
        12, 41, 72, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0,
        12, 41, 72, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0);
    const __m256i c1 = _mm256_set1_epi8(1);
    const __m256i c2 = _mm256_set1_epi8(2);

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; ++r) {
        float acc[T_CONST];
        for (int t = 0; t < T_CONST; ++t) acc[t] = 0.0f;
        const Stc2RamBlock* brow = blocks + (size_t)r * KB;

        for (int kb = 0; kb < KB; ++kb) {
            if (kb + 2 < KB) _mm_prefetch((const char*)&brow[kb + 2], _MM_HINT_T0);
            const Stc2RamBlock& blk = brow[kb];
            const float w_sc = fp16_to_f32((uint16_t)(blk.hdr & 0xFFFFu)) * scale_k;
            const uint32_t prev4 = (blk.hdr >> 16) & 15u;

            __m256i mv[4], sv[4];
            uint32_t prev = prev4 << 28;
            for (int q = 0; q < 4; ++q) {
                const uint32_t aw = blk.a[q];
                const uint32_t uw = blk.u[q];
                const uint32_t u1 = (uw << 1) | (prev >> 31);
                const uint32_t u2 = (uw << 2) | (prev >> 30);
                const uint32_t u3 = (uw << 3) | (prev >> 29);
                const uint32_t u4 = (uw << 4) | (prev >> 28);
                const uint32_t bw = aw ^ uw ^ u3 ^ u4;
                const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
                decode32_mag_sign(aw, bw, sw, mv[q], sv[q], shuf, bitm, mag_lut, c1, c2);
                prev = uw;
            }

            for (int t = 0; t < T_CONST; ++t) {
                const int8_t* xp = X_i8 + ((size_t)t * KB + kb) * 128;
                __m256i sum32 = _mm256_setzero_si256();
                for (int q = 0; q < 4; ++q) {
                    __m256i xv = _mm256_loadu_si256((const __m256i*)(xp + q * 32));
                    __m256i xs = _mm256_sign_epi8(xv, sv[q]);
                    __m256i prod16 = _mm256_maddubs_epi16(mv[q], xs);
                    sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(prod16, ones16));
                }
                acc[t] += w_sc * XSC[(size_t)t * KB + kb] * (float)hsum_epi32(sum32);
            }
        }
        for (int t = 0; t < T_CONST; ++t) {
            Y[(size_t)t * M + r] = acc[t];
        }
    }
}

extern "C" void stc2_cpu_avx2_gemm(
    const Stc2RamBlock* __restrict__ blocks,
    const int8_t*       __restrict__ X_i8,
    const float*        __restrict__ XSC,
    float*              __restrict__ Y,
    int M, int KB, int T)
{
    switch (T) {
        case 1: stc2_cpu_avx2_gemm_impl<1>(blocks, X_i8, XSC, Y, M, KB); break;
        case 2: stc2_cpu_avx2_gemm_impl<2>(blocks, X_i8, XSC, Y, M, KB); break;
        case 3: stc2_cpu_avx2_gemm_impl<3>(blocks, X_i8, XSC, Y, M, KB); break;
        case 4: stc2_cpu_avx2_gemm_impl<4>(blocks, X_i8, XSC, Y, M, KB); break;
        case 5: stc2_cpu_avx2_gemm_impl<5>(blocks, X_i8, XSC, Y, M, KB); break;
        case 6: stc2_cpu_avx2_gemm_impl<6>(blocks, X_i8, XSC, Y, M, KB); break;
        case 7: stc2_cpu_avx2_gemm_impl<7>(blocks, X_i8, XSC, Y, M, KB); break;
        case 8: stc2_cpu_avx2_gemm_impl<8>(blocks, X_i8, XSC, Y, M, KB); break;
        default:
            for (int t0 = 0; t0 < T; t0 += 8) {
                int nt = (T - t0 < 8) ? (T - t0) : 8;
                stc2_cpu_avx2_gemm(blocks, X_i8 + (size_t)t0 * KB * 128,
                                   XSC + (size_t)t0 * KB, Y + (size_t)t0 * M, M, KB, nt);
            }
            break;
    }
}

static inline void fwht128_inplace(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
}

extern "C" void stc2_cpu_swiglu_rht128_quant(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ weights,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int8_t*      __restrict__ out_i8,
    float*       __restrict__ out_sc,
    int N, int D_mid, float swiglu_limit)
{
    const int KB = D_mid / 128;
    const float inv_s = 1.0f / sqrtf(128.0f);
    #pragma omp parallel for schedule(static)
    for (int job = 0; job < N * KB; ++job) {
        const int n = job / KB;
        const int kb = job - n * KB;
        const float w_r = weights[n];
        const float* gp = gate + (size_t)n * D_mid + kb * 128;
        const float* up_p = up + (size_t)n * D_mid + kb * 128;
        float buf[128];
        for (int i = 0; i < 128; ++i) {
            float g = gp[i];
            float u = up_p[i];
            if (swiglu_limit > 0.0f) {
                if (g > swiglu_limit) g = swiglu_limit;
                if (u > swiglu_limit) u = swiglu_limit;
                if (u < -swiglu_limit) u = -swiglu_limit;
            }
            float silu_g = g / (1.0f + expf(-g));
            buf[i] = (silu_g * (u * w_r)) * signs1[i];
        }
        fwht128_inplace(buf);
        if (signs2 != nullptr) {
            for (int i = 0; i < 128; ++i) buf[i] = (buf[i] * inv_s) * signs2[i];
            fwht128_inplace(buf);
        }
        float amax = 0.0f;
        for (int i = 0; i < 128; ++i) {
            buf[i] *= inv_s;
            float a = fabsf(buf[i]);
            if (a > amax) amax = a;
        }
        float sc = (amax > 1e-12f ? amax : 1e-12f) / 127.0f;
        float inv_sc = 1.0f / sc;
        out_sc[(size_t)n * KB + kb] = sc;
        int8_t* op = out_i8 + (size_t)n * D_mid + kb * 128;
        for (int i = 0; i < 128; ++i) {
            int q = (int)nearbyintf(buf[i] * inv_sc);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            op[i] = (int8_t)q;
        }
    }
}

// ============================================================================
// Batched Multi-Expert Full SwiGLU Execution on CPU (ONE C call per layer!)
//
// Given `n_exp` unique CPU-resident experts in a layer, each serving `cnt[e]`
// tokens listed in `tok_idx[off[e] .. off[e]+cnt[e]-1]` with routing weights
// `w_slot[off[e] .. off[e]+cnt[e]-1]`:
//   1. Runs w1 and w3 across all `n_exp * 2 * D_mid` rows inside ONE OpenMP loop
//      (each expert's weights read ONCE from DDR4 for all tokens routed to it).
//   2. Runs fused SwiGLU + clamp + 2-round RHT-128 + int8 quant on all slots.
//   3. Runs w2 across all `n_exp * D_in` rows inside ONE OpenMP loop, writing
//      directly into per-slot outputs `slot_out[slot, D_in]` (then summed into
//      `y_acc[t, D_in]` in exact order).
// ============================================================================
extern "C" void stc2_cpu_run_experts_batch(
    const Stc2RamBlock* const* w1_ptrs,   // [n_exp]
    const Stc2RamBlock* const* w3_ptrs,   // [n_exp]
    const Stc2RamBlock* const* w2_ptrs,   // [n_exp]
    const int32_t*             exp_off,   // [n_exp + 1] CSR offsets into slot arrays
    const int32_t*             tok_idx,   // [n_slots] token index in 0..T_all-1
    const float*               w_slot,    // [n_slots] routing weight
    const int8_t*              X_i8,      // [T_all, D_in]
    const float*               XSC,       // [T_all, KB_in]
    const float*               signs1,    // [128]
    const float*               signs2,    // [128]
    float*                     gate_buf,  // [n_slots, D_mid] scratch
    float*                     up_buf,    // [n_slots, D_mid] scratch
    int8_t*                    mid_i8,    // [n_slots, D_mid] scratch
    float*                     mid_sc,    // [n_slots, KB_mid] scratch
    float*                     slot_out,  // [n_slots, D_in] scratch
    float*                     y_acc,     // [T_all, D_in] zeroed by caller or accumulated here
    int n_exp, int n_slots, int T_all, int D_in, int D_mid, float swiglu_limit)
{
    if (n_exp <= 0 || n_slots <= 0) return;
    const int KB_in  = D_in / 128;
    const int KB_mid = D_mid / 128;
    const float scale_k = 1.8525f / 127.0f;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bitm = _mm256_set1_epi64x(0x8040201008040201ULL);
    const __m256i mag_lut = _mm256_setr_epi8(
        12, 41, 72, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0,
        12, 41, 72, 127, 0,0,0,0, 0,0,0,0, 0,0,0,0);
    const __m256i c1 = _mm256_set1_epi8(1);
    const __m256i c2 = _mm256_set1_epi8(2);

    // Stage 1: w1 (which=0) and w3 (which=1) for all n_exp experts in ONE OpenMP loop
    const int total_gu = n_exp * 2 * D_mid;
    #pragma omp parallel for schedule(static)
    for (int gr = 0; gr < total_gu; ++gr) {
        const int e = gr / (2 * D_mid);
        const int rem = gr - e * (2 * D_mid);
        const int is_up = (rem >= D_mid) ? 1 : 0;
        const int r = is_up ? (rem - D_mid) : rem;
        const int s0 = exp_off[e];
        const int s1 = exp_off[e + 1];
        const int cnt = s1 - s0;
        const Stc2RamBlock* brow = (is_up ? w3_ptrs[e] : w1_ptrs[e]) + (size_t)r * KB_in;
        float* out_base = is_up ? up_buf : gate_buf;

        for (int b0 = 0; b0 < cnt; b0 += 8) {
            const int nb = (cnt - b0 < 8) ? (cnt - b0) : 8;
            float acc[8] = {0,0,0,0,0,0,0,0};
            int tids[8];
            for (int k = 0; k < nb; ++k) tids[k] = tok_idx[s0 + b0 + k];

            for (int kb = 0; kb < KB_in; ++kb) {
                if (kb + 2 < KB_in) _mm_prefetch((const char*)&brow[kb + 2], _MM_HINT_T0);
                const Stc2RamBlock& blk = brow[kb];
                const float w_sc = fp16_to_f32((uint16_t)(blk.hdr & 0xFFFFu)) * scale_k;
                const uint32_t prev4 = (blk.hdr >> 16) & 15u;

                __m256i mv[4], sv[4];
                uint32_t prev = prev4 << 28;
                for (int q = 0; q < 4; ++q) {
                    const uint32_t aw = blk.a[q];
                    const uint32_t uw = blk.u[q];
                    const uint32_t u1 = (uw << 1) | (prev >> 31);
                    const uint32_t u2 = (uw << 2) | (prev >> 30);
                    const uint32_t u3 = (uw << 3) | (prev >> 29);
                    const uint32_t u4 = (uw << 4) | (prev >> 28);
                    const uint32_t bw = aw ^ uw ^ u3 ^ u4;
                    const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
                    decode32_mag_sign(aw, bw, sw, mv[q], sv[q], shuf, bitm, mag_lut, c1, c2);
                    prev = uw;
                }
                for (int k = 0; k < nb; ++k) {
                    const int tid = tids[k];
                    const int8_t* xp = X_i8 + ((size_t)tid * KB_in + kb) * 128;
                    __m256i sum32 = _mm256_setzero_si256();
                    for (int q = 0; q < 4; ++q) {
                        __m256i xv = _mm256_loadu_si256((const __m256i*)(xp + q * 32));
                        __m256i xs = _mm256_sign_epi8(xv, sv[q]);
                        __m256i prod16 = _mm256_maddubs_epi16(mv[q], xs);
                        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(prod16, ones16));
                    }
                    acc[k] += w_sc * XSC[(size_t)tid * KB_in + kb] * (float)hsum_epi32(sum32);
                }
            }
            for (int k = 0; k < nb; ++k) {
                out_base[(size_t)(s0 + b0 + k) * D_mid + r] = acc[k];
            }
        }
    }

    // Stage 2: SwiGLU + clamp + RHT-128 + int8 quant
    stc2_cpu_swiglu_rht128_quant(gate_buf, up_buf, w_slot, signs1, signs2,
                                 mid_i8, mid_sc, n_slots, D_mid, swiglu_limit);

    // Stage 3: w2 for all n_exp experts in ONE OpenMP loop
    const int total_dn = n_exp * D_in;
    #pragma omp parallel for schedule(static)
    for (int gr = 0; gr < total_dn; ++gr) {
        const int e = gr / D_in;
        const int r = gr - e * D_in;
        const int s0 = exp_off[e];
        const int s1 = exp_off[e + 1];
        const int cnt = s1 - s0;
        const Stc2RamBlock* brow = w2_ptrs[e] + (size_t)r * KB_mid;

        for (int b0 = 0; b0 < cnt; b0 += 8) {
            const int nb = (cnt - b0 < 8) ? (cnt - b0) : 8;
            float acc[8] = {0,0,0,0,0,0,0,0};
            for (int kb = 0; kb < KB_mid; ++kb) {
                if (kb + 2 < KB_mid) _mm_prefetch((const char*)&brow[kb + 2], _MM_HINT_T0);
                const Stc2RamBlock& blk = brow[kb];
                const float w_sc = fp16_to_f32((uint16_t)(blk.hdr & 0xFFFFu)) * scale_k;
                const uint32_t prev4 = (blk.hdr >> 16) & 15u;

                __m256i mv[4], sv[4];
                uint32_t prev = prev4 << 28;
                for (int q = 0; q < 4; ++q) {
                    const uint32_t aw = blk.a[q];
                    const uint32_t uw = blk.u[q];
                    const uint32_t u1 = (uw << 1) | (prev >> 31);
                    const uint32_t u2 = (uw << 2) | (prev >> 30);
                    const uint32_t u3 = (uw << 3) | (prev >> 29);
                    const uint32_t u4 = (uw << 4) | (prev >> 28);
                    const uint32_t bw = aw ^ uw ^ u3 ^ u4;
                    const uint32_t sw = aw ^ u1 ^ u2 ^ u3;
                    decode32_mag_sign(aw, bw, sw, mv[q], sv[q], shuf, bitm, mag_lut, c1, c2);
                    prev = uw;
                }
                for (int k = 0; k < nb; ++k) {
                    const int sid = s0 + b0 + k;
                    const int8_t* xp = mid_i8 + ((size_t)sid * KB_mid + kb) * 128;
                    __m256i sum32 = _mm256_setzero_si256();
                    for (int q = 0; q < 4; ++q) {
                        __m256i xv = _mm256_loadu_si256((const __m256i*)(xp + q * 32));
                        __m256i xs = _mm256_sign_epi8(xv, sv[q]);
                        __m256i prod16 = _mm256_maddubs_epi16(mv[q], xs);
                        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(prod16, ones16));
                    }
                    acc[k] += w_sc * mid_sc[(size_t)sid * KB_mid + kb] * (float)hsum_epi32(sum32);
                }
            }
            for (int k = 0; k < nb; ++k) {
                slot_out[(size_t)(s0 + b0 + k) * D_in + r] = acc[k];
            }
        }
    }

    // Stage 4: Accumulate slot_out into y_acc[tok_idx[s], :]
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < D_in; ++i) {
        for (int s = 0; s < n_slots; ++s) {
            y_acc[(size_t)tok_idx[s] * D_in + i] += slot_out[(size_t)s * D_in + i];
        }
    }
}

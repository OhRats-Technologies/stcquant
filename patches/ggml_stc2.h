#pragma once
// patches/ggml_stc2.h
// Self-contained GGML / llama.cpp / Strata integration header for GGML_TYPE_STC2
// (Spherical Tail-Biting Trellis Quantization, nu=4, D=128, 36 B / 128 weights = 2.250 bpw).
//
// Algebraic identities in FastMorphisms.lean and EnergyFlowMorphisms.lean:
//   - `aluTauRollout_chunk8_hom`   : 8-step feedback rollout for taps (11, 7)
//   - `walsh_4level_exact`         : all four coefficients are needed for these magnitudes
//   - `swar_pack4_stc2_exact`      : zero-LDS SWAR-DP4A 4-weight GPU register unpack
//   - `orthogonal_dot_invariance`  : exact inner-product preservation under FWHT-128

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define QK_STC2 128
#define GGML_STC2_BLOCK_BYTES 36

// Exact STCQuantTurboCodec (nu=4, D=128) universal magnitude levels (TURBO_UNIVERSAL_MAGS_2B[4])
// Scaled to int8x4 for DP4A / SSSE3: {12, 41, 72, 127} * (1.8525 / 127.0)
static const float GGML_STC2_MAGS[4] = {0.1767f, 0.6035f, 1.0558f, 1.8525f};

typedef struct {
    uint16_t d;      // IEEE-754 float16 signed block scale (sign bit encodes antipodal sign)
    uint8_t  s0;     // 4-bit closing tail-biting trellis state in [0, 15]
    uint8_t  pad;    // alignment padding (0)
    uint8_t  a[16];  // bit-plane 0 of 128 2-bit magnitudes (m_i & 1)
    uint8_t  b[16];  // bit-plane 1 of 128 2-bit magnitudes ((m_i >> 1) & 1)
} block_stc2;

#ifdef __cplusplus
static_assert(sizeof(block_stc2) == GGML_STC2_BLOCK_BYTES, "block_stc2 must be 36 bytes");
#endif

static inline float stc2_fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, sizeof(out));
    return out;
}

// Feedback 8-step nu=4 tail-biting trellis unpack.
// Given 4-bit state s in [0..15] and 8-bit Gray parity byte tau8 = a8 ^ b8:
//   returns (ym8 << 8) | next_s4, where ym8[j] is the trellis sign parity y0 at step j.
static inline uint16_t stc2_nu4_step8(uint8_t s, uint8_t tau8) {
    // Exact Ungerboeck nu=4 taps: h0=0o27 (a_tap=0x0B), h1=0o16 (b_tap=0x07), m_tap=a_tap^b_tap=0x0C
    uint8_t ym = 0;
    uint8_t cur = s & 0x0Fu;
    for (int j = 0; j < 8; ++j) {
        uint8_t y0 = cur & 1u;
        ym |= (uint8_t)(y0 << j);
        uint8_t tj = (tau8 >> j) & 1u;
        cur = (uint8_t)((cur >> 1) ^ (y0 ? 0x0Cu : 0u) ^ (tj ? 0x07u : 0u));
    }
    return (uint16_t)(((uint16_t)ym << 8) | (uint16_t)cur);
}

// Experimental delay coordinates, not GGUF type 144. The scale includes polarity.
typedef struct {
    uint16_t d;
    uint8_t a[16];
    uint8_t u[16];
} block_stc2_delay;

// Inverse of stc2DelayState. Reject non-closing paths instead of changing their signs.
static inline int stc2_to_delay(const block_stc2* src, block_stc2_delay* dst) {
    static const uint8_t history[16] = {0,10,13,7,6,12,11,1,3,9,14,4,5,15,8,2};
    if (src->s0 >= 16) return 0;
    unsigned h = history[src->s0];
    dst->d = src->d;
    for (int i = 0; i < 16; ++i) {
        dst->a[i] = src->a[i];
        const unsigned tau = src->a[i] ^ src->b[i];
        unsigned byte = 0;
        for (int j = 0; j < 8; ++j) {
            const unsigned u = ((tau >> j) ^ (h >> 2) ^ (h >> 3)) & 1;
            byte |= u << j;
            h = ((h << 1) | u) & 15;
        }
        dst->u[i] = (uint8_t)byte;
    }
    return h == history[src->s0];
}

// Four independent little-endian words. Cyclic neighbor bits replace the closing state.
static inline void dequantize_block_stc2_delay(const block_stc2_delay* blk, float* dst) {
    const float sc = stc2_fp16_to_fp32(blk->d);
    for (int i = 0; i < 4; ++i) {
        uint32_t u, a;
        __builtin_memcpy(&u, blk->u + 4*i, 4);
        __builtin_memcpy(&a, blk->a + 4*i, 4);
        const uint32_t prev = blk->u[(4*i + 15) & 15];
        const uint32_t d1 = (u << 1) | (prev >> 7);
        const uint32_t d2 = (u << 2) | (prev >> 6);
        const uint32_t d3 = (u << 3) | (prev >> 5);
        const uint32_t d4 = (u << 4) | (prev >> 4);
        const uint32_t b = a ^ u ^ d3 ^ d4;
        const uint32_t neg = a ^ d1 ^ d2 ^ d3;
        for (int j = 0; j < 32; ++j) {
            const unsigned m = ((a >> j) & 1) | (((b >> j) & 1) << 1);
            const float v = GGML_STC2_MAGS[m] * sc;
            dst[32*i + j] = ((neg >> j) & 1) ? -v : v;
        }
    }
}

// Reference scalar dequantizer: block_stc2 -> 128 float32 weights in rotated FWHT-128 basis.
static inline void dequantize_block_stc2(const block_stc2* blk, float* dst128) {
    const float sc = stc2_fp16_to_fp32(blk->d);
    uint8_t st = blk->s0 & 0x0Fu;
    for (int byte_idx = 0; byte_idx < 16; ++byte_idx) {
        uint8_t a8 = blk->a[byte_idx];
        uint8_t b8 = blk->b[byte_idx];
        uint8_t t8 = (uint8_t)(a8 ^ b8);
        uint16_t comb = stc2_nu4_step8(st, t8);
        st = (uint8_t)(comb & 0x0Fu);
        uint8_t ym8 = (uint8_t)(comb >> 8);
        uint8_t neg8 = (uint8_t)(a8 ^ ym8);
        for (int j = 0; j < 8; ++j) {
            uint8_t m2 = (uint8_t)(((a8 >> j) & 1u) | (((b8 >> j) & 1u) << 1));
            float v = GGML_STC2_MAGS[m2] * sc;
            dst128[byte_idx * 8 + j] = ((neg8 >> j) & 1u) ? -v : v;
        }
    }
}

static inline void dequantize_row_stc2(const block_stc2* x, float* y, int64_t k) {
    const int64_t nb = k / QK_STC2;
    for (int64_t i = 0; i < nb; ++i) {
        dequantize_block_stc2(&x[i], y + i * QK_STC2);
    }
}

// Exact in-place normalized FWHT-128 (orthonormal: divides by sqrt(128))
static inline void stc2_fwht128_inplace(float* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

// 2-stage randomized FWHT-128 transform matching stcquant.make_rht_signs(128, seed=42)
static inline void stc2_apply_rht128(const float* src, float* dst, const float* s0_128, const float* s1_128) {
    for (int i = 0; i < 128; ++i) dst[i] = src[i] * s0_128[i];
    stc2_fwht128_inplace(dst);
    for (int i = 0; i < 128; ++i) dst[i] *= s1_128[i];
    stc2_fwht128_inplace(dst);
}

// Fast CPU dot product: block_stc2 row (in rotated basis) . rotated FP32 activation vector
static inline float ggml_vec_dot_stc2_f32(int n, const block_stc2* vx, const float* vy_rot) {
    const int nb = n / QK_STC2;
    float sum = 0.0f;
    float tmp[QK_STC2];
    for (int i = 0; i < nb; ++i) {
        dequantize_block_stc2(&vx[i], tmp);
        const float* yp = vy_rot + i * QK_STC2;
        float acc = 0.0f;
        for (int j = 0; j < QK_STC2; ++j) acc += tmp[j] * yp[j];
        sum += acc;
    }
    return sum;
}

#ifdef __cplusplus
}
#endif

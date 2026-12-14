// Ultra-Fast Portable SSSE3 (pshufb) Zero-Table Feedforward Trellis + 3-Plane Walsh CPU Kernel (2.25 bpw)
// Runs natively on ANY x86_64 CPU since 2006 (including 2012 Ivy Bridge i5-3570, NO AVX2/FMA required!).
//
// Two Platonic Hardware-Math Morphisms combined:
// 1. Feedforward nu=4 Trellis SIMD Unpack (ZERO table lookups, ZERO scalar loops!):
//    For A=0x13 (0b10011), y_k = tau_k ^ tau_{k-1} ^ tau_{k-4}. Across 16 rows x 8 bits = 128 weights
//    in a single __m128i register, decoding all 128 trellis signs takes only 6 SSSE3 shift/XOR ops:
//      ym8 = tau8 ^ ((tau8 << 1) | (prev >> 7)) ^ ((tau8 << 4) | (prev >> 4))
// 2. 3-Plane Walsh-PSHUFB (c3 == 0 identically for STC2 {0.5, 1.5, 2.5, 3.5}):
//      s * mag4(a, b) = 2.0 * (ym8 ^ a8) - 0.5 * ym8 - 1.0 * (ym8 ^ a8 ^ b8)
//    Notice p1 == ym8 directly! One 1-cycle `_mm_shuffle_epi8(lut, nib16)` evaluates 16 rows x 4 wts = 64 MACs!
//
// Compile & benchmark:
//   g++ -O3 -mssse3 -fopenmp -DSTC2_CPU_MAIN patches/stc2_cpu_ssse3.cpp -o /tmp/bench_stc2_cpu && /tmp/bench_stc2_cpu

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <tmmintrin.h> // SSSE3 (_mm_shuffle_epi8)
#include <vector>

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits = (exp == 0) ? sign : ((exp == 31) ? (sign | 0x7F800000u | (mant << 13))
                                                     : (sign | ((exp + 112) << 23) | (mant << 13)));
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = ((bits >> 23) & 0xFF) - 112;
    uint32_t mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static inline uint8_t bitrev4(uint8_t s0) {
    return (uint8_t)(((s0 & 1) << 3) | ((s0 & 2) << 1) | ((s0 & 4) >> 1) | ((s0 & 8) >> 3));
}

// 16-row pre-transposed tile for a single 128-element K-block (exact 36 B/row = 576 B per 16-row tile):
//   - a_tile[16][16]: byte bi across 16 rows (aligned 16B)
//   - b_tile[16][16]: byte bi across 16 rows (aligned 16B)
//   - init_prev[16]:  bitrev4(s0) << 4 for each of the 16 rows (16 B)
//   - scales[16]:     fp16 scale for each of the 16 rows (32 B)
// Total = 256 + 256 + 16 + 32 = 560 B per 16 rows x 128 wts = 35 B / 128 wts = 2.1875 bpw!
struct alignas(16) Stc2Tile16 {
    uint8_t  a[16][16];
    uint8_t  b[16][16];
    uint8_t  init_prev[16];
    uint16_t scale_f16[16];
};

// Build 32 SSSE3 16-byte INT8 Walsh LUTs per 128-element block for a batch of B vectors x[B, K].
static void build_walsh_luts_ssse3(const float* x, int B, int K,
                                   __m128i* luts_out, float* x_scales_out) {
    const int nb = K / 128;
    for (int bi = 0; bi < B; ++bi) {
        const float* xb_all = x + (size_t)bi * K;
        for (int b = 0; b < nb; ++b) {
            const float* xb = xb_all + b * 128;
            float max_gsum = 1e-8f;
            for (int g = 0; g < 32; ++g) {
                float s = std::fabs(xb[4*g]) + std::fabs(xb[4*g+1]) + std::fabs(xb[4*g+2]) + std::fabs(xb[4*g+3]);
                if (s > max_gsum) max_gsum = s;
            }
            float inv_sc = 127.0f / max_gsum;
            x_scales_out[bi * nb + b] = max_gsum / 127.0f;
            for (int g = 0; g < 32; ++g) {
                int8_t q0 = (int8_t)std::lrintf(xb[4*g + 0] * inv_sc);
                int8_t q1 = (int8_t)std::lrintf(xb[4*g + 1] * inv_sc);
                int8_t q2 = (int8_t)std::lrintf(xb[4*g + 2] * inv_sc);
                int8_t q3 = (int8_t)std::lrintf(xb[4*g + 3] * inv_sc);
                alignas(16) int8_t tbl[16];
                for (int k = 0; k < 16; ++k) {
                    int v = ((k & 1) ? -q0 : q0)
                          + ((k & 2) ? -q1 : q1)
                          + ((k & 4) ? -q2 : q2)
                          + ((k & 8) ? -q3 : q3);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    tbl[k] = (int8_t)v;
                }
                luts_out[(bi * nb + b) * 32 + g] = _mm_load_si128((const __m128i*)tbl);
            }
        }
    }
}

// Pure-SSSE3 byte-wise shifts (since SSSE3 lacks 8-bit shift, use 16-bit shift + mask!)
static inline __m128i slli_epi8_1(__m128i v) {
    return _mm_and_si128(_mm_slli_epi16(v, 1), _mm_set1_epi8((char)0xFE));
}
static inline __m128i slli_epi8_4(__m128i v) {
    return _mm_and_si128(_mm_slli_epi16(v, 4), _mm_set1_epi8((char)0xF0));
}
static inline __m128i srli_epi8_4(__m128i v) {
    return _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8((char)0x0F));
}
static inline __m128i srli_epi8_7(__m128i v) {
    return _mm_and_si128(_mm_srli_epi16(v, 7), _mm_set1_epi8((char)0x01));
}

template <int BATCH>
static void stc2_cpu_ssse3_gemm_impl(
    const Stc2Tile16* __restrict__ tiles,
    const float*      __restrict__ x,
    float*            __restrict__ y,
    int M, int K, int n_threads
) {
    const int nb = K / 128;
    const int n_tiles_m = M / 16;

    // Aligned LUT buffer (avoid std::vector<__m128i> warning)
    std::vector<uint8_t> lut_buf((size_t)BATCH * nb * 32 * 16 + 16);
    __m128i* luts = (__m128i*)(((uintptr_t)lut_buf.data() + 15) & ~(uintptr_t)15);
    std::vector<float> x_scales((size_t)BATCH * nb);
    build_walsh_luts_ssse3(x, BATCH, K, luts, x_scales.data());

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i zero   = _mm_setzero_si128();

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int tm = 0; tm < n_tiles_m; ++tm) {
        alignas(16) float acc_row[BATCH][16];
        std::memset(acc_row, 0, sizeof(acc_row));

        for (int b = 0; b < nb; ++b) {
            const Stc2Tile16& tile = tiles[(size_t)tm * nb + b];
            __m128i prev_tau = _mm_load_si128((const __m128i*)tile.init_prev);

            __m128i sum0_lo[BATCH], sum0_hi[BATCH];
            __m128i sum1_lo[BATCH], sum1_hi[BATCH];
            __m128i sum2_lo[BATCH], sum2_hi[BATCH];
            for (int bi = 0; bi < BATCH; ++bi) {
                sum0_lo[bi] = zero; sum0_hi[bi] = zero;
                sum1_lo[bi] = zero; sum1_hi[bi] = zero;
                sum2_lo[bi] = zero; sum2_hi[bi] = zero;
            }

            // 16 bytes = 128 weights per block, ZERO scalar loops, ZERO table lookups!
            for (int byte_i = 0; byte_i < 16; ++byte_i) {
                __m128i a8   = _mm_load_si128((const __m128i*)tile.a[byte_i]);
                __m128i b8   = _mm_load_si128((const __m128i*)tile.b[byte_i]);
                __m128i tau8 = _mm_xor_si128(a8, b8);

                // 6-instruction pure-SSSE3 feedforward nu=4 trellis decode for 16 rows x 8 weights = 128 wts!
                __m128i sh1  = _mm_or_si128(slli_epi8_1(tau8), srli_epi8_7(prev_tau));
                __m128i sh4  = _mm_or_si128(slli_epi8_4(tau8), srli_epi8_4(prev_tau));
                __m128i ym8  = _mm_xor_si128(tau8, _mm_xor_si128(sh1, sh4));
                prev_tau     = tau8;

                // 3 Walsh sign planes: p0 = ym8 ^ a8, p1 = ym8, p2 = ym8 ^ a8 ^ b8 = p0 ^ b8
                __m128i p0 = _mm_xor_si128(ym8, a8);
                __m128i p1 = ym8;
                __m128i p2 = _mm_xor_si128(p0, b8);

                __m128i p0_lo = _mm_and_si128(p0, mask0f);
                __m128i p0_hi = srli_epi8_4(p0);
                __m128i p1_lo = _mm_and_si128(p1, mask0f);
                __m128i p1_hi = srli_epi8_4(p1);
                __m128i p2_lo = _mm_and_si128(p2, mask0f);
                __m128i p2_hi = srli_epi8_4(p2);

                #pragma unroll
                for (int bi = 0; bi < BATCH; ++bi) {
                    const __m128i lut0 = luts[(bi * nb + b) * 32 + 2 * byte_i];
                    const __m128i lut1 = luts[(bi * nb + b) * 32 + 2 * byte_i + 1];

                    auto acc_plane = [&](__m128i lo_nib, __m128i hi_nib, __m128i& s_lo, __m128i& s_hi) {
                        __m128i v0 = _mm_shuffle_epi8(lut0, lo_nib);
                        __m128i v1 = _mm_shuffle_epi8(lut1, hi_nib);
                        __m128i v0_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, v0), 8);
                        __m128i v0_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, v0), 8);
                        __m128i v1_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, v1), 8);
                        __m128i v1_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, v1), 8);
                        s_lo = _mm_add_epi16(s_lo, _mm_add_epi16(v0_lo, v1_lo));
                        s_hi = _mm_add_epi16(s_hi, _mm_add_epi16(v0_hi, v1_hi));
                    };
                    acc_plane(p0_lo, p0_hi, sum0_lo[bi], sum0_hi[bi]);
                    acc_plane(p1_lo, p1_hi, sum1_lo[bi], sum1_hi[bi]);
                    acc_plane(p2_lo, p2_hi, sum2_lo[bi], sum2_hi[bi]);
                }
            }

            alignas(16) float wsc_row[16];
            for (int r = 0; r < 16; ++r) wsc_row[r] = fp16_to_fp32(tile.scale_f16[r]);

            for (int bi = 0; bi < BATCH; ++bi) {
                alignas(16) int16_t a0[16], a1[16], a2[16];
                _mm_store_si128((__m128i*)(a0 + 0), sum0_lo[bi]);
                _mm_store_si128((__m128i*)(a0 + 8), sum0_hi[bi]);
                _mm_store_si128((__m128i*)(a1 + 0), sum1_lo[bi]);
                _mm_store_si128((__m128i*)(a1 + 8), sum1_hi[bi]);
                _mm_store_si128((__m128i*)(a2 + 0), sum2_lo[bi]);
                _mm_store_si128((__m128i*)(a2 + 8), sum2_hi[bi]);
                const float xsc = x_scales[bi * nb + b];
                for (int r = 0; r < 16; ++r) {
                    float dot_blk = 2.0f * (float)a0[r] - 0.5f * (float)a1[r] - 1.0f * (float)a2[r];
                    acc_row[bi][r] += dot_blk * (wsc_row[r] * xsc);
                }
            }
        }
        for (int bi = 0; bi < BATCH; ++bi) {
            std::memcpy(y + (size_t)bi * M + tm * 16, acc_row[bi], 16 * sizeof(float));
        }
    }
}

extern "C" void stc2_cpu_ssse3_b1(const void* tiles, const float* x, float* y, int M, int K, int nt) {
    stc2_cpu_ssse3_gemm_impl<1>((const Stc2Tile16*)tiles, x, y, M, K, nt);
}
extern "C" void stc2_cpu_ssse3_b4(const void* tiles, const float* x, float* y, int M, int K, int nt) {
    stc2_cpu_ssse3_gemm_impl<4>((const Stc2Tile16*)tiles, x, y, M, K, nt);
}

#ifdef STC2_CPU_MAIN
static void stc2_ref_fp32_from_tiles(const Stc2Tile16* tiles, const float* x, float* y, int M, int K) {
    const int nb = K / 128;
    const float mags[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    for (int tm = 0; tm < M / 16; ++tm) {
        for (int r = 0; r < 16; ++r) {
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const Stc2Tile16& tile = tiles[(size_t)tm * nb + b];
                uint8_t s = bitrev4(tile.init_prev[r] >> 4);
                float sc = fp16_to_fp32(tile.scale_f16[r]);
                float bacc = 0.0f;
                for (int bi = 0; bi < 16; ++bi) {
                    uint8_t a8 = tile.a[bi][r];
                    uint8_t b8 = tile.b[bi][r];
                    uint8_t tau8 = a8 ^ b8;
                    for (int j = 0; j < 8; ++j) {
                        uint8_t tk = (tau8 >> j) & 1;
                        uint8_t reg = (uint8_t)((s << 1) | tk);
                        uint8_t yk = (uint8_t)(__builtin_parity(reg & 0x13) & 1);
                        s = (uint8_t)(reg & 0x0F);
                        uint8_t sk = yk ^ ((a8 >> j) & 1);
                        int idx = ((a8 >> j) & 1) | (((b8 >> j) & 1) << 1);
                        float w = mags[idx] * (sk ? -1.0f : 1.0f);
                        bacc += w * x[b * 128 + bi * 8 + j];
                    }
                }
                acc += bacc * sc;
            }
            y[tm * 16 + r] = acc;
        }
    }
}

int main() {
    // 1. Exact parity check vs scalar bit-exact nu=4 trellis FP32 reference
    const int M_t = 512, K_t = 2048;
    const int nb_t = K_t / 128;
    std::vector<Stc2Tile16> tiles((M_t / 16) * nb_t);
    srand(42);
    for (auto& t : tiles) {
        for (int bi = 0; bi < 16; ++bi)
            for (int r = 0; r < 16; ++r) {
                t.a[bi][r] = (uint8_t)(rand() & 0xFF);
                t.b[bi][r] = (uint8_t)(rand() & 0xFF);
            }
        for (int r = 0; r < 16; ++r) {
            t.init_prev[r] = (uint8_t)(bitrev4((uint8_t)(rand() & 15)) << 4);
            t.scale_f16[r] = fp32_to_fp16(0.02f);
        }
    }
    std::vector<float> x(K_t), y_ref(M_t), y_ssse3(M_t);
    for (int k = 0; k < K_t; ++k) x[k] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;

    stc2_ref_fp32_from_tiles(tiles.data(), x.data(), y_ref.data(), M_t, K_t);
    stc2_cpu_ssse3_b1(tiles.data(), x.data(), y_ssse3.data(), M_t, K_t, 4);

    double dot = 0, nr = 0, ns = 0, err2 = 0;
    for (int m = 0; m < M_t; ++m) {
        dot += (double)y_ref[m] * y_ssse3[m];
        nr  += (double)y_ref[m] * y_ref[m];
        ns  += (double)y_ssse3[m] * y_ssse3[m];
        double d = y_ref[m] - y_ssse3[m];
        err2 += d * d;
    }
    printf("Zero-Table Feedforward SSSE3 Parity (512x2048): cosine = %.6f, rel_L2_err = %.4e\n",
           dot / std::sqrt(nr * ns), std::sqrt(err2 / nr));

    // 2. Benchmark Qwen4-35B-A3B (40 active layers, 0.637 GB @ 2.1875 bpw) at B=1 and B=4 (MTP-4!)
    struct Shape { const char* name; int M; int K; int cnt; };
    Shape shapes[] = {
        {"deltanet_qkv",   8192, 2048, 30},
        {"deltanet_z",     4096, 2048, 30},
        {"deltanet_out",   2048, 4096, 30},
        {"attn_q",         4096, 2048, 10},
        {"attn_kv",        1024, 2048, 10},
        {"attn_o",         2048, 4096, 10},
        {"moe_gate_up_x9", 9216, 2048, 40},
        {"moe_down_x9",    2048, 4608, 40},
    };
    for (int nt : {4, 8}) {
        double ms_b1 = 0.0, ms_b4 = 0.0;
        for (auto& s : shapes) {
            std::vector<Stc2Tile16> tb((size_t)(s.M / 16) * (s.K / 128));
            std::memset(tb.data(), 0x5A, tb.size() * sizeof(Stc2Tile16));
            std::vector<float> xb(4 * s.K, 0.5f), yb(4 * s.M, 0.0f);
            stc2_cpu_ssse3_b1(tb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            double t0 = omp_get_wtime();
            int iters = 5;
            for (int it = 0; it < iters; ++it)
                stc2_cpu_ssse3_b1(tb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            ms_b1 += (omp_get_wtime() - t0) * 1000.0 / iters * s.cnt;

            stc2_cpu_ssse3_b4(tb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            t0 = omp_get_wtime();
            for (int it = 0; it < iters; ++it)
                stc2_cpu_ssse3_b4(tb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            ms_b4 += (omp_get_wtime() - t0) * 1000.0 / iters * s.cnt;
        }
        printf("CPU SSSE3 (%dT) Qwen4-35B-A3B: B=1 -> %.1f ms (%.2f tok/s, %.1f GB/s) | B=4 MTP-4 (E=3.5) -> %.1f ms (%.2f tok/s!)\n",
               nt, ms_b1, 1000.0 / ms_b1, 0.637 / (ms_b1 / 1000.0), ms_b4, 3.5 * 1000.0 / ms_b4);
    }
    return 0;
}
#endif

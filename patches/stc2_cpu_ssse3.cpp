// Portable SSSE3 (pshufb) 3-Plane Walsh-LUT CPU Kernel for STC2 (2.25 bpw)
// Runs natively on any x86_64 CPU since 2006 (including 2012 Ivy Bridge i5-3570, no AVX2/FMA needed!).
//
// Mathematical basis (STCQuant/EnergyFlowMorphisms.lean, walsh_4level_exact):
// For STC2 half-integer magnitudes {0.5, 1.5, 2.5, 3.5}, the 4th Walsh coefficient c3 == 0 identically:
//   s * mag4(a, b) = 2.0 * s - 0.5 * (s ^ a) - 1.0 * (s ^ b)
// Storing 16-row tiles of 4-bit nibbles for the 3 sign planes (p0=s, p1=s^a, p2=s^b) lets a single
// 1-cycle SSSE3 `_mm_shuffle_epi8(lut, nib16)` evaluate 16 rows x 4 weights = 64 weights at once!
//
// Compile: g++ -O3 -mssse3 -fopenmp -shared -fPIC patches/stc2_cpu_ssse3.cpp -o /tmp/libstc2_cpu.so
// Test:    g++ -O3 -mssse3 -fopenmp -DSTC2_CPU_MAIN patches/stc2_cpu_ssse3.cpp -o /tmp/bench_stc2_cpu && /tmp/bench_stc2_cpu

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <tmmintrin.h> // SSSE3 (_mm_shuffle_epi8)
#include <vector>

// Tile layout for M rows (M % 16 == 0) and K cols (K % 128 == 0, nb = K / 128):
// For each 16-row tile tm in [0, M/16) and each K-block b in [0, nb):
//   - scales[tm * nb * 16 + b * 16 + r] : float (or fp16 in packed storage; 2 B/block = 0.125 bpw)
//   - planes[(tm * nb + b) * 32 * 3 * 16 + g * 48 + plane * 16 + r] : uint8_t nibble in [0..15]
//     (in packed RAM storage, 2 nibbles share 1 byte -> 24 B per group per 16 rows = 36 B / 128 wts = 2.25 bpw!)
// Here we pack 2 nibbles per byte (low nibble = rows 0..7, high nibble = rows 8..15, OR 2 consecutive groups):
// Packing 2 consecutive groups (g0 = low nibble, g1 = high nibble) into 16 bytes for 16 rows:
//   - 16 bytes -> `lo = raw & 0x0F` gives group g0 for all 16 rows!
//   - `hi = (raw >> 4) & 0x0F` gives group g1 for all 16 rows!
//   - Exact storage: 16 pairs * 3 planes * 16 B = 768 B per 16 rows per 128 cols = 48 B/row (3.0 bpw)
//     OR unpacked from standard 36 B/row STC2 (2.25 bpw) -> exact 3-plane packed = 3 bits/wt = 48 B/128 wts
//     Notice: for standard 36 B/row (2.25 bpw), we unpack 16-row tile on the fly OR store 3-plane 3.0 bpw.
//     EVEN BETTER: we store the exact 2.25 bpw (a, b, s0) in 36 B/128 wts, decode s in 16-row SWAR registers,
//     and immediately compute p0=s, p1=s^a, p2=s^b -> 3 `pshufb` calls!
//     Below we benchmark the exact 2.25 bpw packed format (16 B a + 16 B b + 4 B header per 128 wts = 36 B/128)!

struct Stc2BlockHeader {
    uint16_t s0;    // initial trellis state (0..15)
    uint16_t scale; // fp16 scale
};

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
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

// Build K=8 F2-superposition tables for nu=4 tail-biting trellis (exact match to STCQuant)
static uint16_t g_hom_s8[16];
static uint16_t g_hom_t8[256];
static bool g_tables_ready = false;

static void init_hom8_tables_nu4() {
    if (g_tables_ready) return;
    // nu=4 deployed taps: A=0x13 (10011), B=0x1D (11101), M=A^B=0x0E
    auto step = [](uint8_t s, uint8_t tau, uint8_t& y_out) -> uint8_t {
        uint8_t reg = (uint8_t)((s << 1) | (tau & 1));
        uint8_t y = (uint8_t)(__builtin_parity(reg & 0x13) & 1); // parity of A
        y_out = y;
        return (uint8_t)(reg & 0x0F);
    };
    for (int s0 = 0; s0 < 16; ++s0) {
        uint8_t s = (uint8_t)s0, ym = 0;
        for (int k = 0; k < 8; ++k) {
            uint8_t y = 0;
            s = step(s, 0, y);
            ym |= (uint8_t)(y << k);
        }
        g_hom_s8[s0] = (uint16_t)(((uint16_t)ym << 8) | s);
    }
    for (int tb = 0; tb < 256; ++tb) {
        uint8_t s = 0, ym = 0;
        for (int k = 0; k < 8; ++k) {
            uint8_t y = 0;
            s = step(s, (uint8_t)((tb >> k) & 1), y);
            ym |= (uint8_t)(y << k);
        }
        g_hom_t8[tb] = (uint16_t)(((uint16_t)ym << 8) | s);
    }
    g_tables_ready = true;
}

// Quantize activation vector x[K] into 32 SSSE3 16-byte INT8 Walsh LUTs per 128-element block.
// Each group g in [0..31] holds 4 activations x0..x3; LUT[k] = sum_j (-1)^((k>>j)&1) * q_j in [-127, 127].
static void build_walsh_luts_ssse3(const float* x, int K, __m128i* luts_out, float* x_scales_out) {
    const int nb = K / 128;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 128;
        float max_gsum = 1e-8f;
        for (int g = 0; g < 32; ++g) {
            float s = std::fabs(xb[4*g]) + std::fabs(xb[4*g+1]) + std::fabs(xb[4*g+2]) + std::fabs(xb[4*g+3]);
            if (s > max_gsum) max_gsum = s;
        }
        float inv_sc = 127.0f / max_gsum;
        x_scales_out[b] = max_gsum / 127.0f;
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
            luts_out[b * 32 + g] = _mm_load_si128((const __m128i*)tbl);
        }
    }
}

// Exact 2.25 bpw (36 B / 128 weights) SSSE3 3-Plane Walsh-PSHUFB GEMV
// Layout: W_packed is [M, nb, 36] bytes: bytes 0..15 = a_plane, 16..31 = b_plane, 32..35 = Stc2BlockHeader.
// Evaluates 16 rows at a time in parallel using SSSE3 `_mm_shuffle_epi8` (1-cycle 16-byte LUT)!
extern "C" void stc2_cpu_ssse3_gemv(
    const uint8_t* __restrict__ W_packed,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    int M, int K, int n_threads
) {
    init_hom8_tables_nu4();
    const int nb = K / 128;
    std::vector<__m128i> luts(nb * 32);
    std::vector<float> x_scales(nb);
    build_walsh_luts_ssse3(x, K, luts.data(), x_scales.data());

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i zero   = _mm_setzero_si128();

    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int m0 = 0; m0 < M; m0 += 16) {
        alignas(16) float acc_row[16] = {0};

        for (int b = 0; b < nb; ++b) {
            const float xsc = x_scales[b];
            // Unpack 16 rows' states + signs for this 128-element block into 16x16 byte arrays (L1 cache)
            alignas(16) uint8_t p0_lo[16], p0_hi[16];
            alignas(16) uint8_t p1_lo[16], p1_hi[16];
            alignas(16) uint8_t p2_lo[16], p2_hi[16];
            uint8_t state[16];
            float wsc[16];
            const uint8_t* row_ptrs[16];

            for (int r = 0; r < 16; ++r) {
                const uint8_t* blk = W_packed + ((size_t)(m0 + r) * nb + b) * 36;
                row_ptrs[r] = blk;
                Stc2BlockHeader hdr;
                std::memcpy(&hdr, blk + 32, sizeof(hdr));
                state[r] = (uint8_t)(hdr.s0 & 0x0F);
                wsc[r]   = fp16_to_fp32(hdr.scale) * xsc;
            }

            // 16-bit signed accumulators for the 3 Walsh planes across 16 rows (2 XMM regs of 8x int16 each)
            __m128i sum0_lo = zero, sum0_hi = zero;
            __m128i sum1_lo = zero, sum1_hi = zero;
            __m128i sum2_lo = zero, sum2_hi = zero;

            // 16 bytes = 128 bits = 32 nibbles (16 pairs of 4-weight groups)
            for (int byte_i = 0; byte_i < 16; ++byte_i) {
                for (int r = 0; r < 16; ++r) {
                    const uint8_t a8 = row_ptrs[r][byte_i];
                    const uint8_t b8 = row_ptrs[r][16 + byte_i];
                    const uint8_t tau8 = (uint8_t)(a8 ^ b8);
                    const uint16_t comb = (uint16_t)(g_hom_s8[state[r]] ^ g_hom_t8[tau8]);
                    state[r] = (uint8_t)(comb & 0x0F);
                    const uint8_t s8 = (uint8_t)((comb >> 8) ^ a8);
                    const uint8_t q1 = (uint8_t)(s8 ^ a8);
                    const uint8_t q2 = (uint8_t)(s8 ^ b8);
                    p0_lo[r] = s8 & 0x0F; p0_hi[r] = s8 >> 4;
                    p1_lo[r] = q1 & 0x0F; p1_hi[r] = q1 >> 4;
                    p2_lo[r] = q2 & 0x0F; p2_hi[r] = q2 >> 4;
                }

                // Group g0 = 2*byte_i (low nibbles) and g1 = 2*byte_i + 1 (high nibbles)
                const __m128i lut0 = luts[b * 32 + 2 * byte_i];
                const __m128i lut1 = luts[b * 32 + 2 * byte_i + 1];

                auto accum_plane = [&](const uint8_t* lo_arr, const uint8_t* hi_arr,
                                       __m128i& s_lo, __m128i& s_hi) {
                    __m128i v0 = _mm_shuffle_epi8(lut0, _mm_load_si128((const __m128i*)lo_arr));
                    __m128i v1 = _mm_shuffle_epi8(lut1, _mm_load_si128((const __m128i*)hi_arr));
                    // Sign-extend int8 -> int16 using pure SSSE3 (unpacklo/hi + srai 8)
                    __m128i v0_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, v0), 8);
                    __m128i v0_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, v0), 8);
                    __m128i v1_lo = _mm_srai_epi16(_mm_unpacklo_epi8(zero, v1), 8);
                    __m128i v1_hi = _mm_srai_epi16(_mm_unpackhi_epi8(zero, v1), 8);
                    s_lo = _mm_add_epi16(s_lo, _mm_add_epi16(v0_lo, v1_lo));
                    s_hi = _mm_add_epi16(s_hi, _mm_add_epi16(v0_hi, v1_hi));
                };

                accum_plane(p0_lo, p0_hi, sum0_lo, sum0_hi);
                accum_plane(p1_lo, p1_hi, sum1_lo, sum1_hi);
                accum_plane(p2_lo, p2_hi, sum2_lo, sum2_hi);
            }

            alignas(16) int16_t a0[16], a1[16], a2[16];
            _mm_store_si128((__m128i*)(a0 + 0), sum0_lo);
            _mm_store_si128((__m128i*)(a0 + 8), sum0_hi);
            _mm_store_si128((__m128i*)(a1 + 0), sum1_lo);
            _mm_store_si128((__m128i*)(a1 + 8), sum1_hi);
            _mm_store_si128((__m128i*)(a2 + 0), sum2_lo);
            _mm_store_si128((__m128i*)(a2 + 8), sum2_hi);

            // Exact 3-plane Walsh recombination: 2.0*P0 - 0.5*P1 - 1.0*P2
            for (int r = 0; r < 16; ++r) {
                float dot_blk = 2.0f * (float)a0[r] - 0.5f * (float)a1[r] - 1.0f * (float)a2[r];
                acc_row[r] += dot_blk * wsc[r];
            }
        }
        for (int r = 0; r < 16; ++r) {
            y[m0 + r] = acc_row[r];
        }
    }
}

#ifdef STC2_CPU_MAIN
// Reference scalar FP32 dequant + dot for exact parity check
static void stc2_ref_fp32_gemv(const uint8_t* W_packed, const float* x, float* y, int M, int K) {
    init_hom8_tables_nu4();
    const int nb = K / 128;
    const float mags[4] = {0.5f, 1.5f, 2.5f, 3.5f};
    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = W_packed + ((size_t)m * nb + b) * 36;
            Stc2BlockHeader hdr;
            std::memcpy(&hdr, blk + 32, sizeof(hdr));
            uint8_t st = (uint8_t)(hdr.s0 & 0x0F);
            float sc = fp16_to_fp32(hdr.scale);
            float bacc = 0.0f;
            for (int bi = 0; bi < 16; ++bi) {
                uint8_t a8 = blk[bi], b8 = blk[16 + bi];
                uint16_t comb = (uint16_t)(g_hom_s8[st] ^ g_hom_t8[a8 ^ b8]);
                st = (uint8_t)(comb & 0x0F);
                uint8_t s8 = (uint8_t)((comb >> 8) ^ a8);
                for (int j = 0; j < 8; ++j) {
                    int idx = ((a8 >> j) & 1) | (((b8 >> j) & 1) << 1);
                    float w = mags[idx] * (((s8 >> j) & 1) ? -1.0f : 1.0f);
                    bacc += w * x[b * 128 + bi * 8 + j];
                }
            }
            acc += bacc * sc;
        }
        y[m] = acc;
    }
}

int main() {
    init_hom8_tables_nu4();
    // 1. Exact parity check vs scalar FP32 reference
    const int M_t = 512, K_t = 2048;
    std::vector<uint8_t> W(M_t * (K_t / 128) * 36);
    std::vector<float> x(K_t), y_ref(M_t), y_ssse3(M_t);
    srand(42);
    for (size_t i = 0; i < W.size(); ++i) W[i] = (uint8_t)(rand() & 0xFF);
    for (int m = 0; m < M_t; ++m) {
        for (int b = 0; b < K_t / 128; ++b) {
            Stc2BlockHeader hdr{ (uint16_t)(rand() & 15), fp32_to_fp16(0.02f) };
            std::memcpy(&W[((size_t)m * (K_t / 128) + b) * 36 + 32], &hdr, sizeof(hdr));
        }
    }
    for (int k = 0; k < K_t; ++k) x[k] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;

    stc2_ref_fp32_gemv(W.data(), x.data(), y_ref.data(), M_t, K_t);
    stc2_cpu_ssse3_gemv(W.data(), x.data(), y_ssse3.data(), M_t, K_t, 4);

    double dot = 0, nr = 0, ns = 0, err2 = 0;
    for (int m = 0; m < M_t; ++m) {
        dot += (double)y_ref[m] * y_ssse3[m];
        nr  += (double)y_ref[m] * y_ref[m];
        ns  += (double)y_ssse3[m] * y_ssse3[m];
        double d = y_ref[m] - y_ssse3[m];
        err2 += d * d;
    }
    printf("Parity (512x2048): cosine = %.6f, rel_L2_err = %.4e\n",
           dot / std::sqrt(nr * ns), std::sqrt(err2 / nr));

    // 2. Benchmark exact 40-layer Qwen4-35B-A3B active linear shapes on CPU (4 threads & 8 threads)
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
        double total_ms = 0.0;
        for (auto& s : shapes) {
            std::vector<uint8_t> Wb((size_t)s.M * (s.K / 128) * 36, 0x5A);
            std::vector<float> xb(s.K, 0.5f), yb(s.M, 0.0f);
            // Warmup
            stc2_cpu_ssse3_gemv(Wb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            double t0 = omp_get_wtime();
            int iters = 5;
            for (int it = 0; it < iters; ++it)
                stc2_cpu_ssse3_gemv(Wb.data(), xb.data(), yb.data(), s.M, s.K, nt);
            double dt_ms = (omp_get_wtime() - t0) * 1000.0 / iters;
            total_ms += dt_ms * s.cnt;
        }
        printf("CPU SSSE3 (%d threads) Qwen4-35B-A3B 40-layer active pass: %.1f ms (%.2f tok/s, eff BW = %.1f GB/s)\n",
               nt, total_ms, 1000.0 / total_ms, (0.655 / (total_ms / 1000.0)));
    }
    return 0;
}
#endif

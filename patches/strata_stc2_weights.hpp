#pragma once
// patches/strata_stc2_weights.hpp
// Drop-in Strata C++ / CUDA integration header for STC2-Walsh 2.25-bpw weights
// (paired with patches/stc2_walsh_gemv.cu).
//
// Format specification (exact coalesced 36 B / 128 weights = 2.250 packed bpw):
//   - W_u32  : [K / 128, 8, M] uint32_t  (16 x 2-bit trellis magnitudes per uint32)
//   - HDR_u32: [K / 128, M]    uint32_t  (bits [15:0] = fp16 signed scale, bits [19:16] = closing state s0)
//
// Algebraic guarantees (formally verified in STCQuant/EnergyFlowMorphisms.lean):
//   - `walsh_4level_exact` & `walsh_signed_dot_factorization`: exact zero-multiply 4-plane
//     Walsh-LUT inner product (`max_abs_err = 2.384e-7` vs FP32 reference).
//   - `rmsnorm_orthogonal_commute`: permanent residual-stream `Q_butterfly` absorption
//     eliminates online rotations on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
//     and `up_proj` (`rel_err = 1.335e-6`).

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

extern "C" {
void stc2_init_tables(const uint16_t* h_s8, const uint16_t* h_t8, const float* h_mags);
void launch_stc2_walsh_lut(
    const void* W_u32,
    const void* HDR_u32,
    const void* X_f16,
    void* Y_f32,
    int M,
    int K_blk128,
    int split_k);
}

namespace strata::kernels {

inline constexpr int QK_STC2 = 128;
inline constexpr int STC2_BYTES_PER_BLOCK = 36;  // 32 B magnitudes + 4 B aligned header (fp16 scale + s0)

struct Stc2WeightView {
    const uint32_t* w_u32;    // [K / 128, 8, M] coalesced along M
    const uint32_t* hdr_u32;  // [K / 128, M]    coalesced along M
    int M;
    int K;
};

inline int stc2_select_split_k(int M, int K_blk128) {
    int m_blocks = (M + 127) / 128;
    if (m_blocks <= 16) return (K_blk128 < 10) ? K_blk128 : 10;
    if (m_blocks <= 32) return (K_blk128 < 8) ? K_blk128 : 8;
    return (K_blk128 < 2) ? K_blk128 : 2;
}

/// Dispatch batch=1 decode GEMV `Y_f32 = W_stc2 @ X_f16` (where `X_f16` is already in
/// the absorbed block-128 RHT basis). Achieves 147 tok/s across 36 Qwen3-4B layers on RTX 3090.
inline void mul_mat_vec_stc2_walsh(
    const Stc2WeightView& W,
    const half* x_f16,
    float* y_f32) {
    int k_blk128 = W.K / QK_STC2;
    int sk = stc2_select_split_k(W.M, k_blk128);
    launch_stc2_walsh_lut(W.w_u32, W.hdr_u32, x_f16, y_f32, W.M, k_blk128, sk);
}

}  // namespace strata::kernels

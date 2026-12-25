"""Unified Water 2D Bitshift-Trellis LUT codec and Tensor Core runtime.

Supports both dense transformers (Muse-Glimmer-1.5-30B + DFlash-2 drafter) and
MoE models (Qwen4-35B-A3B) via a single zero-materialization `Trellis2DLinear`
drop-in module backed by `kernels/trellis2d.cu`.

Rates:
  - 2.0 bpw: 16 states x 16 branches -> 256-entry half2 LUT (1 KB SMEM)
  - 2.5 bpw: 32 states x 32 branches -> 1024-entry half2 LUT (4 KB SMEM)
  - 3.0 bpw: 16 states x 64 branches -> 1024-entry half2 LUT (4 KB SMEM)
"""
from __future__ import annotations

import ctypes
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cuda.bindings import driver
from water.codecs.quantize import _solve_kfac_scales
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor, rht2_fwd, rht_fwd, rht_inv

RATE_SPECS = {
    1.0: {"n_states": 4, "n_branches": 4, "bits_per_step": 2, "u32_per_lane": 2, "mse": 0.28500},
    1.5: {"n_states": 8, "n_branches": 8, "bits_per_step": 3, "u32_per_lane": 3, "mse": 0.16200},
    2.0: {"n_states": 16, "n_branches": 16, "bits_per_step": 4, "u32_per_lane": 4, "mse": 0.08551},
    2.5: {"n_states": 32, "n_branches": 32, "bits_per_step": 5, "u32_per_lane": 5, "mse": 0.04394},
    3.0: {"n_states": 16, "n_branches": 64, "bits_per_step": 6, "u32_per_lane": 6, "mse": 0.02424},
    3.5: {"n_states": 8, "n_branches": 128, "bits_per_step": 7, "u32_per_lane": 7, "mse": 0.01378},
    4.0: {"n_states": 4, "n_branches": 256, "bits_per_step": 8, "u32_per_lane": 8, "mse": 0.00760},
}

_CUDA_MOD = None
_CUDA_FNS: Dict[str, object] = {}
_CODEBOOK_CACHE: Dict[str, Dict[float, torch.Tensor]] = {}
_LANE_IDX_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

_DISPATCH_LIB = None
_SCRATCH_XP: Dict[str, torch.Tensor] = {}
_SCRATCH_YF: Dict[str, torch.Tensor] = {}
_SCRATCH_W_DEQ: Dict[str, torch.Tensor] = {}
_SCRATCH_XP_PREFILL: Dict[str, torch.Tensor] = {}
_SCRATCH_W_I8: Dict[str, torch.Tensor] = {}
_SCRATCH_X_I8: Dict[str, torch.Tensor] = {}
_SCRATCH_X_SC: Dict[str, torch.Tensor] = {}

_DISPATCH_CPP = r"""
#include <stdint.h>
#include <dlfcn.h>

typedef int CUresult;
typedef void* CUfunction;
typedef void* CUstream;
typedef CUresult (*cuLaunchKernel_t)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**
);
typedef CUresult (*cuMemsetD32Async_t)(uint64_t, unsigned int, size_t, CUstream);

static cuLaunchKernel_t g_launch = nullptr;
static cuMemsetD32Async_t g_memset32 = nullptr;

static void ensure_cuda_syms() {
    if (g_launch) return;
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
    g_launch = (cuLaunchKernel_t)dlsym(h, "cuLaunchKernel");
    g_memset32 = (cuMemsetD32Async_t)dlsym(h, "cuMemsetD32Async");
}

extern "C" void trellis2d_fused_bf16(
    void* fn_pre, void* fn_gemm8, void* fn_gemm16, void* fn_post,
    uint64_t x_in, uint64_t col_inv, uint64_t perm_k, uint64_t s1_k, uint64_t s2_k,
    uint64_t w_packed, uint64_t cb_u32,
    uint64_t s1_n, uint64_t s2_n, uint64_t perm_n, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t y_out,
    int B, int N, int K, int K_pad, int b_k, int b_n,
    int mode, int blocks, int k_splits, float scale,
    void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;

    // 1. Fused RHT pre-GEMM
    int n_blks_k = K / b_k;
    int nt_k = b_k / 2;
    if (nt_k > 256) nt_k = 256;
    if (nt_k < 32) nt_k = 32;
    void* pre_args[10] = {&x_in, &col_inv, &perm_k, &s1_k, &s2_k, &xp_scratch, &B, &K, &K_pad, &b_k};
    g_launch((CUfunction)fn_pre, (unsigned)(B * n_blks_k), 1, 1, (unsigned)nt_k, 1, 1, (unsigned)(b_k * 4), st, pre_args, nullptr);

    // 2. Zero yf_scratch if k_splits > 1
    if (k_splits > 1) {
        g_memset32(yf_scratch, 0u, (size_t)B * (size_t)N, st);
    }

    // 3. Tensor Core 2D Bitshift-Trellis LUT GEMM in chunks of <= 8 or <= 16
    int off = 0;
    if (mode == 4) {
        while (off < B) {
            int rem = B - off;
            int n_act = (rem <= 8) ? rem : (rem < 16 ? rem : 16);
            void* fn_g = (rem <= 8) ? fn_gemm8 : fn_gemm16;
            uint64_t x_ptr = xp_scratch + (uint64_t)off * (uint64_t)K_pad * 2ULL;
            uint64_t yf_ptr = yf_scratch + (uint64_t)off * (uint64_t)N * 4ULL;
            uint64_t yb_ptr = y_out + (uint64_t)off * (uint64_t)N * 2ULL;
            void* g_args[10] = {&w_packed, &cb_u32, &x_ptr, &yf_ptr, &yb_ptr, &row_inv, &N, &K_pad, &n_act, &k_splits};
            g_launch((CUfunction)fn_g, (unsigned)blocks, 1, 1, 128, 1, 1, 0, st, g_args, nullptr);
            off += n_act;
        }
        // Only run row_scale_to_bf16 when k_splits > 1 (or bias != 0)! When ks==1 & bias==0, DONE!
        if (k_splits > 1) {
            size_t tot = (size_t)B * (size_t)N;
            unsigned grid = (unsigned)((tot + 255) / 256);
            void* post_args[6] = {&yf_scratch, &row_inv, &bias, &y_out, &B, &N};
            g_launch((CUfunction)fn_post, grid, 1, 1, 256, 1, 1, 0, st, post_args, nullptr);
        }
        return;
    }

    while (off < B) {
        int rem = B - off;
        int n_act = (rem <= 8) ? rem : (rem < 16 ? rem : 16);
        void* fn_g = (rem <= 8) ? fn_gemm8 : fn_gemm16;
        uint64_t x_ptr = xp_scratch + (uint64_t)off * (uint64_t)K_pad * 2ULL;
        uint64_t y_ptr = yf_scratch + (uint64_t)off * (uint64_t)N * 4ULL;
        void* g_args[9] = {&w_packed, &cb_u32, &x_ptr, &y_ptr, &N, &K_pad, &n_act, &k_splits, &scale};
        g_launch((CUfunction)fn_g, (unsigned)blocks, 1, 1, 128, 1, 1, 0, st, g_args, nullptr);
        off += n_act;
    }

    // 4. Fused RHT post-GEMM
    if (mode == 3) {
        int n_blks_n = N / b_n;
        int nt_n = b_n / 2;
        if (nt_n > 256) nt_n = 256;
        if (nt_n < 32) nt_n = 32;
        void* post_args[10] = {&yf_scratch, &s1_n, &s2_n, &perm_n, &row_inv, &bias, &y_out, &B, &N, &b_n};
        g_launch((CUfunction)fn_post, (unsigned)(B * n_blks_n), 1, 1, (unsigned)nt_n, 1, 1, (unsigned)(b_n * 4), st, post_args, nullptr);
    } else {
        size_t tot = (size_t)B * (size_t)N;
        unsigned grid = (unsigned)((tot + 255) / 256);
        void* post_args[6] = {&yf_scratch, &row_inv, &bias, &y_out, &B, &N};
        g_launch((CUfunction)fn_post, grid, 1, 1, 256, 1, 1, 0, st, post_args, nullptr);
    }
}

extern "C" void water_rmsnorm_bf16(
    void* fn, uint64_t x, uint64_t w, uint64_t res, uint64_t y,
    int B, int D, float eps, void* stream
) {
    ensure_cuda_syms();
    void* args[7] = {&x, &w, &res, &y, &B, &D, &eps};
    g_launch((CUfunction)fn, (unsigned)B, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void water_silu_mul_bf16(
    void* fn, uint64_t gu, uint64_t y, int B, int H, void* stream
) {
    ensure_cuda_syms();
    size_t tot2 = (size_t)B * (size_t)(H >> 1);
    unsigned grid = (unsigned)((tot2 + 255) / 256);
    void* args[4] = {&gu, &y, &B, &H};
    g_launch((CUfunction)fn, grid, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void water_sigmoid_mul_bf16(
    void* fn, uint64_t a, uint64_t g, uint64_t y, int B, int D, void* stream
) {
    ensure_cuda_syms();
    size_t tot2 = (size_t)B * (size_t)(D >> 1);
    unsigned grid = (unsigned)((tot2 + 255) / 256);
    void* args[5] = {&a, &g, &y, &B, &D};
    g_launch((CUfunction)fn, grid, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void water_qkv_norm_rope_kv_bf16(
    void* fn, uint64_t qkvg, uint64_t qk_w, uint64_t cos_t, uint64_t sin_t, uint64_t widx,
    uint64_t q_out, uint64_t k_cache, uint64_t v_cache,
    int L, int H_q, int H_kv, int qkvg_stride, int M_SEQ, int pos0,
    int do_rope, float qk_scale, float eps, void* stream
) {
    ensure_cuda_syms();
    unsigned grid = (unsigned)(L * (H_q + H_kv));
    void* args[17] = {
        &qkvg, &qk_w, &cos_t, &sin_t, &widx, &q_out, &k_cache, &v_cache,
        &L, &H_q, &H_kv, &qkvg_stride, &M_SEQ, &pos0, &do_rope, &qk_scale, &eps
    };
    g_launch((CUfunction)fn, grid, 1, 1, 128, 1, 1, 0, (CUstream)stream, args, nullptr);
}

extern "C" void water_moe_r3_bf16(
    void* fn_pre, void* fn_moe,
    uint64_t x_in, uint64_t s1_k, uint64_t s2_k, uint64_t xp_scratch,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_scale,
    uint64_t expert_ids, uint64_t tok_ids, uint64_t y_out,
    int B_in, int n_pairs, int N, int K, int b_k, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    uint64_t zero_p = 0ULL;
    int n_blks_k = K / b_k;
    int nt_k = b_k / 2;
    if (nt_k > 256) nt_k = 256;
    if (nt_k < 32) nt_k = 32;
    void* pre_args[10] = {&x_in, &zero_p, &zero_p, &s1_k, &s2_k, &xp_scratch, &B_in, &K, &K, &b_k};
    g_launch((CUfunction)fn_pre, (unsigned)(B_in * n_blks_k), 1, 1, (unsigned)nt_k, 1, 1, (unsigned)(b_k * 4), st, pre_args, nullptr);

    int n_m32 = (N + 31) >> 5;
    int n_m_blks = (n_m32 + 3) >> 2;
    unsigned grid = (unsigned)(n_pairs * n_m_blks);
    void* moe_args[10] = {&w_packed, &cb_u32, &row_scale, &xp_scratch, &expert_ids, &tok_ids, &y_out, &n_pairs, &N, &K};
    g_launch((CUfunction)fn_moe, grid, 1, 1, 128, 1, 1, 0, st, moe_args, nullptr);
}

extern "C" void water_moe_dn_silu_r3_bf16(
    void* fn_silu_rht, void* fn_moe,
    uint64_t gu_in, uint64_t s1_k, uint64_t s2_k, uint64_t xp_scratch,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_scale,
    uint64_t expert_ids, uint64_t y_out,
    int n_pairs, int N, int K, int b_k, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    int n_blks_k = K / b_k;
    int nt_k = b_k / 2;
    if (nt_k > 256) nt_k = 256;
    if (nt_k < 32) nt_k = 32;
    void* pre_args[7] = {&gu_in, &s1_k, &s2_k, &xp_scratch, &n_pairs, &K, &b_k};
    g_launch((CUfunction)fn_silu_rht, (unsigned)(n_pairs * n_blks_k), 1, 1, (unsigned)nt_k, 1, 1, (unsigned)(b_k * 4), st, pre_args, nullptr);

    int n_m32 = (N + 31) >> 5;
    int n_m_blks = (n_m32 + 3) >> 2;
    uint64_t zero_p = 0ULL;
    unsigned grid = (unsigned)(n_pairs * n_m_blks);
    void* moe_args[10] = {&w_packed, &cb_u32, &row_scale, &xp_scratch, &expert_ids, &zero_p, &y_out, &n_pairs, &N, &K};
    g_launch((CUfunction)fn_moe, grid, 1, 1, 128, 1, 1, 0, st, moe_args, nullptr);
}

static inline void _launch_mode4_gemm_and_post(
    void* fn_gemm8, void* fn_gemm16, void* fn_gemm8_res, void* fn_gemm16_res,
    void* fn_post, void* fn_post_add,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t res_ptr, uint64_t y_out,
    int B, int N, int K, int blocks, int k_splits, CUstream st
) {
    // yf_scratch is zero here: _get_scratch(clean=True) starts it at zero and fn_post clears what it reads.
    int fused_res_gemm = (k_splits == 1 && res_ptr != 0ULL && fn_gemm8_res != nullptr);
    int off = 0;
    while (off < B) {
        int rem = B - off;
        int n_act = (rem <= 8) ? rem : (rem < 16 ? rem : 16);
        uint64_t x_ptr = xp_scratch + (uint64_t)off * (uint64_t)K * 2ULL;
        uint64_t yf_ptr = yf_scratch + (uint64_t)off * (uint64_t)N * 4ULL;
        uint64_t yb_ptr = y_out + (uint64_t)off * (uint64_t)N * 2ULL;
        if (fused_res_gemm) {
            void* fn_g = (rem <= 8) ? fn_gemm8_res : fn_gemm16_res;
            uint64_t r_ptr = res_ptr + (uint64_t)off * (uint64_t)N * 2ULL;
            void* g_args[11] = {&w_packed, &cb_u32, &x_ptr, &yf_ptr, &yb_ptr, &row_inv, &N, &K, &n_act, &k_splits, &r_ptr};
            g_launch((CUfunction)fn_g, (unsigned)blocks, 1, 1, 128, 1, 1, 0, st, g_args, nullptr);
        } else {
            void* fn_g = (rem <= 8) ? fn_gemm8 : fn_gemm16;
            void* g_args[10] = {&w_packed, &cb_u32, &x_ptr, &yf_ptr, &yb_ptr, &row_inv, &N, &K, &n_act, &k_splits};
            g_launch((CUfunction)fn_g, (unsigned)blocks, 1, 1, 128, 1, 1, 0, st, g_args, nullptr);
        }
        off += n_act;
    }
    if (k_splits > 1) {
        size_t tot = (size_t)B * (size_t)N;
        unsigned grid = (unsigned)((tot + 255) / 256);
        if (res_ptr != 0ULL && fn_post_add != nullptr) {
            void* post_args[7] = {&yf_scratch, &row_inv, &bias, &res_ptr, &y_out, &B, &N};
            g_launch((CUfunction)fn_post_add, grid, 1, 1, 256, 1, 1, 0, st, post_args, nullptr);
        } else {
            void* post_args[6] = {&yf_scratch, &row_inv, &bias, &y_out, &B, &N};
            g_launch((CUfunction)fn_post, grid, 1, 1, 256, 1, 1, 0, st, post_args, nullptr);
        }
    }
}

extern "C" void trellis2d_fused_fast_bf16(
    void* fn_pre_fast, void* fn_gemm8, void* fn_gemm16, void* fn_gemm8_res, void* fn_gemm16_res,
    void* fn_post, void* fn_post_add,
    uint64_t x_in, uint64_t pre_scale, uint64_t perm_k32, uint64_t s2_scaled,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t res_ptr, uint64_t y_out,
    int B, int N, int K, int b_k, int blocks, int k_splits, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    void* pre_args[7] = {&x_in, &pre_scale, &perm_k32, &s2_scaled, &xp_scratch, &B, &K};
    if (b_k == 512 || b_k == 1024) {
        unsigned n_warps = (unsigned)(B * (K / b_k));
        unsigned grid = (n_warps + 3u) >> 2;
        g_launch((CUfunction)fn_pre_fast, grid, 1, 1, 128, 1, 1, 0, st, pre_args, nullptr);
    } else if (b_k == 2048) {
        unsigned grid = (unsigned)(B * (K >> 11));
        g_launch((CUfunction)fn_pre_fast, grid, 1, 1, 128, 1, 1, 0, st, pre_args, nullptr);
    } else {
        unsigned grid = (unsigned)(B * (K >> 12));
        g_launch((CUfunction)fn_pre_fast, grid, 1, 1, 256, 1, 1, 0, st, pre_args, nullptr);
    }
    _launch_mode4_gemm_and_post(
        fn_gemm8, fn_gemm16, fn_gemm8_res, fn_gemm16_res, fn_post, fn_post_add,
        w_packed, cb_u32, row_inv, bias, xp_scratch, yf_scratch, res_ptr, y_out,
        B, N, K, blocks, k_splits, st
    );
}

extern "C" void trellis2d_rmsnorm_fused_fast_bf16(
    void* fn_rmsnorm_pre, void* fn_gemm8, void* fn_gemm16, void* fn_post,
    uint64_t h_in, uint64_t norm_w, uint64_t pre_scale, uint64_t perm_k32, uint64_t s2_scaled,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t y_out,
    int B, int N, int K, int b_k, float eps, int zero_centered,
    int blocks, int k_splits, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    void* pre_args[11] = {
        &h_in, &norm_w, &pre_scale, &perm_k32, &s2_scaled, &xp_scratch,
        &B, &K, &b_k, &eps, &zero_centered
    };
    unsigned nt = (b_k == 2048) ? 128u : 256u;
    g_launch((CUfunction)fn_rmsnorm_pre, (unsigned)B, 1, 1, nt, 1, 1, 0, st, pre_args, nullptr);
    _launch_mode4_gemm_and_post(
        fn_gemm8, fn_gemm16, nullptr, nullptr, fn_post, nullptr,
        w_packed, cb_u32, row_inv, bias, xp_scratch, yf_scratch, 0ULL, y_out,
        B, N, K, blocks, k_splits, st
    );
}

extern "C" void trellis2d_silu_mul_fused_bf16(
    void* fn_silu_rht, void* fn_gemm8, void* fn_gemm16, void* fn_gemm8_res, void* fn_gemm16_res,
    void* fn_post, void* fn_post_add,
    uint64_t gu_in, uint64_t pre_scale, uint64_t perm_k32, uint64_t s2_scaled,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t res_ptr, uint64_t y_out,
    int B, int N, int K, int b_k, int blocks, int k_splits, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    void* pre_args[7] = {&gu_in, &pre_scale, &perm_k32, &s2_scaled, &xp_scratch, &B, &K};
    if (b_k == 2048) {
        unsigned grid = (unsigned)(B * (K >> 11));
        g_launch((CUfunction)fn_silu_rht, grid, 1, 1, 128, 1, 1, 0, st, pre_args, nullptr);
    } else {
        unsigned n_warps = (unsigned)(B * (K >> 9));
        unsigned grid = (n_warps + 3u) >> 2;
        g_launch((CUfunction)fn_silu_rht, grid, 1, 1, 128, 1, 1, 0, st, pre_args, nullptr);
    }
    _launch_mode4_gemm_and_post(
        fn_gemm8, fn_gemm16, fn_gemm8_res, fn_gemm16_res, fn_post, fn_post_add,
        w_packed, cb_u32, row_inv, bias, xp_scratch, yf_scratch, res_ptr, y_out,
        B, N, K, blocks, k_splits, st
    );
}

extern "C" void trellis2d_sigmoid_mul_trans_fused_bf16(
    void* fn_sig_rht, void* fn_gemm8, void* fn_gemm16, void* fn_post,
    uint64_t a_hld, uint64_t g_base, uint64_t pre_scale, uint64_t perm_k32, uint64_t s2_scaled,
    uint64_t w_packed, uint64_t cb_u32, uint64_t row_inv, uint64_t bias,
    uint64_t xp_scratch, uint64_t yf_scratch, uint64_t y_out,
    int B, int g_stride, int N, int K, int blocks, int k_splits, void* stream
) {
    ensure_cuda_syms();
    CUstream st = (CUstream)stream;
    void* pre_args[8] = {&a_hld, &g_base, &pre_scale, &perm_k32, &s2_scaled, &xp_scratch, &B, &g_stride};
    g_launch((CUfunction)fn_sig_rht, (unsigned)B, 1, 1, 256, 1, 1, 0, st, pre_args, nullptr);
    _launch_mode4_gemm_and_post(
        fn_gemm8, fn_gemm16, nullptr, nullptr, fn_post, nullptr,
        w_packed, cb_u32, row_inv, bias, xp_scratch, yf_scratch, 0ULL, y_out,
        B, N, K, blocks, k_splits, st
    );
}

extern "C" void water_top3_bf16(
    void* fn, uint64_t logits, uint64_t out_idx, int B, int V, void* stream
) {
    ensure_cuda_syms();
    void* args[4] = {&logits, &out_idx, &B, &V};
    g_launch((CUfunction)fn, (unsigned)B, 1, 1, 256, 1, 1, 0, (CUstream)stream, args, nullptr);
}
"""

def _get_dispatch_lib():
    global _DISPATCH_LIB
    if _DISPATCH_LIB is not None:
        return _DISPATCH_LIB
    import subprocess, tempfile
    cache_dir = os.path.join(tempfile.gettempdir(), "water_trellis2d_cache")
    os.makedirs(cache_dir, exist_ok=True)
    import hashlib
    h8 = hashlib.sha256(_DISPATCH_CPP.encode()).hexdigest()[:8]
    cpp_path = os.path.join(cache_dir, f"water_dispatch_{h8}.cpp")
    so_path = os.path.join(cache_dir, f"libwater_dispatch_{h8}.so")
    if not os.path.isfile(so_path):
        with open(cpp_path, "w") as f:
            f.write(_DISPATCH_CPP)
        subprocess.check_call(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-ldl", "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.trellis2d_fused_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.trellis2d_fused_bf16.restype = None
    lib.water_rmsnorm_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.water_rmsnorm_bf16.restype = None
    lib.water_silu_mul_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.water_silu_mul_bf16.restype = None
    lib.water_sigmoid_mul_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.water_sigmoid_mul_bf16.restype = None
    lib.water_qkv_norm_rope_kv_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.water_qkv_norm_rope_kv_bf16.restype = None
    lib.water_moe_r3_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.water_moe_r3_bf16.restype = None
    lib.water_moe_dn_silu_r3_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.water_moe_dn_silu_r3_bf16.restype = None
    lib.trellis2d_fused_fast_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.trellis2d_fused_fast_bf16.restype = None
    lib.trellis2d_rmsnorm_fused_fast_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.trellis2d_rmsnorm_fused_fast_bf16.restype = None
    lib.trellis2d_silu_mul_fused_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.trellis2d_silu_mul_fused_bf16.restype = None
    lib.trellis2d_sigmoid_mul_trans_fused_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.trellis2d_sigmoid_mul_trans_fused_bf16.restype = None
    lib.water_top3_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.water_top3_bf16.restype = None
    _DISPATCH_LIB = lib
    return lib


def _get_scratch(
    dev: torch.device, need_xp: int, need_yf: int, clean: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scratch for one stream. With `clean`, the FP32 accumulator holds zeros and its users must restore them."""
    # Permanently pinned B<=16 scratch buffers so CUDA Graphs NEVER dangle after large prefills!
    CAP_XP = 16 * 65536
    CAP_YF = 16 * 262144
    if need_xp <= CAP_XP and need_yf <= CAP_YF:
        # Streams run concurrently, so each one owns its buffers.
        key = f"{dev}/{torch.cuda.current_stream(dev).cuda_stream}"
        xp = _SCRATCH_XP.get(key)
        if xp is None:
            xp = torch.empty(CAP_XP, device=dev, dtype=torch.float16)
            _SCRATCH_XP[key] = xp
        ykey = f"{key}/clean" if clean else key
        yf = _SCRATCH_YF.get(ykey)
        if yf is None:
            yf = torch.zeros(CAP_YF, device=dev, dtype=torch.float32)
            _SCRATCH_YF[ykey] = yf
        return xp, yf
    # Large prefill (B > 16): temporary tensors so pinned graph buffers are untouched
    return (
        torch.empty(need_xp, device=dev, dtype=torch.float16),
        (torch.zeros if clean else torch.empty)(need_yf, device=dev, dtype=torch.float32),
    )


def _get_cuda_fns():
    global _CUDA_MOD, _CUDA_FNS
    if _CUDA_FNS:
        return _CUDA_FNS
    from water.targets.cuda_load import compile_file, module_fns

    _CUDA_MOD = compile_file("trellis2d", torch.device("cuda"))
    _CUDA_FNS.update(module_fns(_CUDA_MOD, (
        "trellis2d_r2_n8", "trellis2d_r2_n16", "trellis2d_r2_bf16_n8", "trellis2d_r2_bf16_n16",
        "trellis2d_r2_bf16_n8_res", "trellis2d_r2_bf16_n16_res",
        "trellis2d_r25_n8", "trellis2d_r25_n16", "trellis2d_r25_bf16_n8", "trellis2d_r25_bf16_n16",
        "trellis2d_r25_bf16_n8_res", "trellis2d_r25_bf16_n16_res",
        "trellis2d_r3_n8", "trellis2d_r3_n16", "trellis2d_r3_bf16_n8", "trellis2d_r3_bf16_n16",
        "trellis2d_r3_bf16_n8_res", "trellis2d_r3_bf16_n16_res",
        "trellis2d_r35_n8", "trellis2d_r35_n16", "trellis2d_r35_bf16_n8", "trellis2d_r35_bf16_n16",
        "trellis2d_r35_bf16_n8_res", "trellis2d_r35_bf16_n16_res",
        "trellis2d_r4_n8", "trellis2d_r4_n16", "trellis2d_r4_bf16_n8", "trellis2d_r4_bf16_n16",
        "trellis2d_r4_bf16_n8_res", "trellis2d_r4_bf16_n16_res",
        "rht_pre_gemm_bf16", "silu_mul_rht_bf16", "rht_post_gemm_mode3_bf16",
        "row_scale_to_bf16", "row_scale_add_bf16",
        "trellis2d_dequant_r2_fp16", "trellis2d_dequant_r25_fp16", "trellis2d_dequant_r3_fp16", "trellis2d_dequant_r35_fp16", "trellis2d_dequant_r4_fp16",
        "rmsnorm_bf16", "silu_mul_bf16", "silu_mul_fp16_to_bf16", "sigmoid_mul_bf16", "qkv_norm_rope_kv_bf16", "trellis2d_moe_r3_bf16",
        "rht_pre_fast_512", "rht_pre_fast_1024", "rht_pre_fast_2048", "rht_pre_fast_4096",
        "rmsnorm_rht_pre_fast_bf16", "rmsnorm_rht_pre_fast_512", "rmsnorm_rht_pre_fast_2048", "rmsnorm_rht_pre_fast_4096",
        "silu_mul_rht_fast_512", "silu_mul_rht_fast_2048", "silu_mul_fp16_rht_fast_512", "sigmoid_mul_trans_rht_fast_4096", "top3_bf16",
        "trellis2d_dequant_r2_i8", "trellis2d_dequant_r25_i8", "trellis2d_dequant_r3_i8", "trellis2d_dequant_r35_i8", "trellis2d_dequant_r4_i8",
        "fp16_to_i8_row_quant", "i32_dequant_to_bf16", "i32_dequant_silu_mul_bf16",
        "grouped_dynamic_conv_bf16", "qkv_norm2_rope_kv_bf16",
    )))
    return _CUDA_FNS


@torch.no_grad()
def _viterbi_encode_2d_chunk(
    X: torch.Tensor, cb: torch.Tensor, cb_norm2: torch.Tensor, n_states: int, n_branches: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = X.device
    B, T, _ = X.shape
    x_norm2 = (X * X).sum(dim=-1, keepdim=True)  # (B, T, 1)
    dist = (x_norm2 + cb_norm2[None, None, :] - 2.0 * (X @ cb.T)).reshape(
        B, T, n_states, n_branches
    )

    dp = torch.full((B, n_states), 1e9, device=dev, dtype=torch.float32)
    dp[:, 0] = 0.0
    back_s = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)
    back_br = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)

    k_per_next = n_branches // n_states
    s_arange = torch.arange(n_states, device=dev)[None, :]
    for t in range(T):
        cost = dp[:, :, None] + dist[:, t]
        cost_g = cost.reshape(B, n_states, k_per_next, n_states).reshape(
            B, n_states * k_per_next, n_states
        )
        dp, arg = cost_g.min(dim=1)
        prev_s = arg // k_per_next
        q_idx = arg - prev_s * k_per_next
        br_idx = q_idx * n_states + s_arange
        back_s[t] = prev_s.to(torch.int16)
        back_br[t] = br_idx.to(torch.int16)

    cur_s = dp.argmin(dim=1)
    b_idx = torch.arange(B, device=dev)
    branches = torch.empty((B, T), device=dev, dtype=torch.int32)
    chosen_idx = torch.empty((B, T), device=dev, dtype=torch.int32)
    for t in range(T - 1, -1, -1):
        ps = back_s[t, b_idx, cur_s].long()
        br = back_br[t, b_idx, cur_s].long()
        branches[:, t] = br.to(torch.int32)
        chosen_idx[:, t] = (ps * n_branches + br).to(torch.int32)
        cur_s = ps
    return branches, chosen_idx


@torch.no_grad()
def viterbi_encode_2d(
    X: torch.Tensor, cb: torch.Tensor, n_states: int, n_branches: int, chunk_size: int = 32768
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU Viterbi encoder for batched 2D sequences with automatic batch chunking."""
    B, T, _ = X.shape
    cb_norm2 = (cb * cb).sum(dim=-1)
    if B <= chunk_size:
        return _viterbi_encode_2d_chunk(X, cb, cb_norm2, n_states, n_branches)
    branches = torch.empty((B, T), device=X.device, dtype=torch.int32)
    chosen_idx = torch.empty((B, T), device=X.device, dtype=torch.int32)
    for b0 in range(0, B, chunk_size):
        b1 = min(B, b0 + chunk_size)
        br, ci = _viterbi_encode_2d_chunk(X[b0:b1], cb, cb_norm2, n_states, n_branches)
        branches[b0:b1] = br
        chosen_idx[b0:b1] = ci
    return branches, chosen_idx


@torch.no_grad()
def get_universal_codebooks(device: torch.device, cache_path: Optional[str] = None) -> Dict[float, torch.Tensor]:
    """Return FP16 (S*Br, 2) N(0,1) 2D Trellis codebooks for rates {2.0, 2.5, 3.0}."""
    key = str(device)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]

    default_cache = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "artifacts",
        "water",
        "trellis2d_codebooks.pt",
    )
    cpath = cache_path or default_cache
    cbs_cpu: Dict[str, torch.Tensor] = {}
    if os.path.isfile(cpath):
        raw = torch.load(cpath, map_location="cpu", weights_only=True)
        cbs_cpu = {str(float(k)): v for k, v in raw.items()}
        if all(str(float(r)) in cbs_cpu for r in RATE_SPECS):
            cbs = {float(k): v.to(device=device, dtype=torch.float16).contiguous() for k, v in cbs_cpu.items()}
            _CODEBOOK_CACHE[key] = cbs
            return cbs

    # Train universal N(0, 1) codebooks deterministically once (~2s on GPU)
    gen = torch.Generator(device="cpu").manual_seed(20261219)
    X_tr = torch.randn(1024, 32, 2, generator=gen, dtype=torch.float32).to(device)
    cbs: Dict[float, torch.Tensor] = {}
    for rate, spec in RATE_SPECS.items():
        if str(float(rate)) in cbs_cpu:
            cbs[rate] = cbs_cpu[str(float(rate))].to(device=device, dtype=torch.float16).contiguous()
            continue
        n_s, n_br = spec["n_states"], spec["n_branches"]
        cb = (torch.randn(n_s * n_br, 2, generator=gen, dtype=torch.float32) * 0.9).to(device)
        x_flat = X_tr.reshape(-1, 2)
        ones = torch.ones(x_flat.shape[0], 1, device=device, dtype=torch.float32)
        for _ in range(18):
            _, idx = viterbi_encode_2d(X_tr, cb, n_s, n_br)
            idx_f = idx.reshape(-1).long()
            sums = torch.zeros_like(cb)
            cnts = torch.zeros(n_s * n_br, 1, device=device, dtype=torch.float32)
            sums.index_add_(0, idx_f, x_flat)
            cnts.index_add_(0, idx_f, ones)
            mask = cnts.squeeze(-1) > 0
            cb[mask] = sums[mask] / cnts[mask]
        cb_f16 = cb.to(torch.float16).contiguous()
        cbs[rate] = cb_f16
        cbs_cpu[str(rate)] = cb_f16.cpu()

    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    torch.save(cbs_cpu, cpath)
    _CODEBOOK_CACHE[key] = cbs
    return cbs


def _get_mma_lane_indices(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute (row_idx, col_idx) of shape (32, 32) mapping (lane, step_t) -> (r in 0..15, c_pair in 0..63).

    For each 16x128 tile (8 K-tiles of 16x16), lane `l` owns 32 half2 pairs:
      sub in 0..7 (K-tile offset = sub * 16), ia in 0..3 (MMA fragment a0..a3):
        a0: (gid,     tid_g*2)
        a1: (gid + 8, tid_g*2)
        a2: (gid,     tid_g*2 + 8)
        a3: (gid + 8, tid_g*2 + 8)
    """
    key = str(device)
    if key in _LANE_IDX_CACHE:
        return _LANE_IDX_CACHE[key]
    rows = np.zeros((32, 32), dtype=np.int64)
    cols = np.zeros((32, 32), dtype=np.int64)
    for lane in range(32):
        gid, tid_g = lane >> 2, lane & 3
        for sub in range(8):
            c_base = sub * 8  # in half2 units (128 cols = 64 pairs)
            for ia, (dr, dc_pair) in enumerate(
                [(gid, tid_g), (gid + 8, tid_g), (gid, tid_g + 4), (gid + 8, tid_g + 4)]
            ):
                rows[lane, sub * 4 + ia] = dr
                cols[lane, sub * 4 + ia] = c_base + dc_pair
    out = (torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device))
    _LANE_IDX_CACHE[key] = out
    return out


@torch.no_grad()
def _pack_branches_to_u32(branches: torch.Tensor, rate: float) -> torch.Tensor:
    """Pack branches (n_m32, n_k128, 2, 32, 32) int32 -> coalesced uint32 layout for trellis2d.cu."""
    # branches shape: (n_m32, n_k128, 2, lane=32, step=32)
    b = branches.to(torch.int64)
    if rate == 2.0:
        # 32 x 4-bit = 4 uint32_t per lane -> (n_m32, n_k128, 2, 32, 4) uint32 (uint4 per lane!)
        b8 = b.reshape(*b.shape[:-1], 4, 8)
        shifts = torch.arange(0, 32, 4, device=b.device, dtype=torch.int64)
        words = (b8 << shifts).sum(dim=-1)  # (n_m32, n_k128, 2, 32, 4)
        return words.to(torch.uint32).contiguous()
    elif rate == 2.5:
        # 32 x 5-bit = 8 x 20-bit chunks -> 5 uint32_t per lane, layout (n_m32, n_k128, 2, 5, 32)
        b4 = b.reshape(*b.shape[:-1], 8, 4)
        shifts = torch.arange(0, 20, 5, device=b.device, dtype=torch.int64)
        ch = (b4 << shifts).sum(dim=-1)  # (..., 8) each 20-bit
        w0 = ch[..., 0] | ((ch[..., 1] & 0xFFF) << 20)
        w1 = (ch[..., 1] >> 12) | (ch[..., 2] << 8) | ((ch[..., 3] & 0xF) << 28)
        w2 = (ch[..., 3] >> 4) | ((ch[..., 4] & 0xFFFF) << 16)
        w3 = (ch[..., 4] >> 16) | (ch[..., 5] << 4) | ((ch[..., 6] & 0xFF) << 24)
        w4 = (ch[..., 6] >> 8) | (ch[..., 7] << 12)
        words = torch.stack([w0, w1, w2, w3, w4], dim=-2)  # (n_m32, n_k128, 2, 5, 32)
        return words.to(torch.uint32).contiguous()
    elif rate == 3.0:
        # 32 x 6-bit = 8 x 24-bit chunks -> 6 uint32_t per lane, layout (n_m32, n_k128, 2, 6, 32)
        b4 = b.reshape(*b.shape[:-1], 8, 4)
        shifts = torch.arange(0, 24, 6, device=b.device, dtype=torch.int64)
        ch = (b4 << shifts).sum(dim=-1)  # (..., 8) each 24-bit
        w0 = ch[..., 0] | ((ch[..., 1] & 0xFF) << 24)
        w1 = (ch[..., 1] >> 8) | ((ch[..., 2] & 0xFFFF) << 16)
        w2 = (ch[..., 2] >> 16) | (ch[..., 3] << 8)
        w3 = ch[..., 4] | ((ch[..., 5] & 0xFF) << 24)
        w4 = (ch[..., 5] >> 8) | ((ch[..., 6] & 0xFFFF) << 16)
        w5 = (ch[..., 6] >> 16) | (ch[..., 7] << 8)
        words = torch.stack([w0, w1, w2, w3, w4, w5], dim=-2)  # (n_m32, n_k128, 2, 6, 32)
        return words.to(torch.uint32).contiguous()
    elif rate == 3.5:
        # 32 x 7-bit = 8 x 28-bit chunks -> 7 uint32_t per lane, layout (n_m32, n_k128, 2, 7, 32)
        b4 = b.reshape(*b.shape[:-1], 8, 4)
        shifts = torch.arange(0, 28, 7, device=b.device, dtype=torch.int64)
        ch = (b4 << shifts).sum(dim=-1)  # (..., 8) each 28-bit
        w0 = ch[..., 0] | ((ch[..., 1] & 0xF) << 28)
        w1 = (ch[..., 1] >> 4) | ((ch[..., 2] & 0xFF) << 24)
        w2 = (ch[..., 2] >> 8) | ((ch[..., 3] & 0xFFF) << 20)
        w3 = (ch[..., 3] >> 12) | ((ch[..., 4] & 0xFFFF) << 16)
        w4 = (ch[..., 4] >> 16) | ((ch[..., 5] & 0xFFFFF) << 12)
        w5 = (ch[..., 5] >> 20) | ((ch[..., 6] & 0xFFFFFF) << 8)
        w6 = (ch[..., 6] >> 24) | (ch[..., 7] << 4)
        words = torch.stack([w0, w1, w2, w3, w4, w5, w6], dim=-2)  # (n_m32, n_k128, 2, 7, 32)
        return words.to(torch.uint32).contiguous()
    elif rate == 4.0:
        # 32 x 8-bit = 8 uint32_t per lane = 2 halves x 4 uint32_t (uint4) per lane
        # Kernel expects layout: (n_m32, n_k128, 2_halves, 2_mtiles, 32_lanes, 4_u32)
        b4 = b.reshape(*b.shape[:-1], 2, 4, 4)  # (n_m32, n_k128, 2_mtiles, 32_lanes, 2_halves, 4_words, 4_bytes)
        shifts = torch.arange(0, 32, 8, device=b.device, dtype=torch.int64)
        words = (b4 << shifts).sum(dim=-1)  # (n_m32, n_k128, 2_mtiles, 32_lanes, 2_halves, 4_words)
        words = words.permute(0, 1, 4, 2, 3, 5).contiguous()  # (n_m32, n_k128, 2_halves, 2_mtiles, 32_lanes, 4_words)
        return words.to(torch.uint32).contiguous()
    from water.codecs.codegen import CODEC_SPECS, pack_symbols_u32
    if rate in CODEC_SPECS and CODEC_SPECS[rate].codec == "trellis2d":
        return pack_symbols_u32(branches, CODEC_SPECS[rate].bits_per_pair)
    raise ValueError(f"Unsupported rate: {rate}")


@torch.no_grad()
def pack_tensor_trellis2d(
    W: torch.Tensor,
    rate: float,
    dev: torch.device,
    col_rms: Optional[np.ndarray] = None,
    row_rms: Optional[np.ndarray] = None,
    seed_offset: int = 100003,
    one_sided: bool = True,
    shared_col_scale: bool = False,
) -> Dict[str, torch.Tensor]:
    """Pack a 2D weight matrix (N, K) with Water K-FAC + RHT + 2D Bitshift-Trellis LUT or Scalar RHT (1.0..8.0 bpw)."""
    from water.codecs.codegen import CODEC_SPECS, pack_scalar_rht_pairs

    assert rate in CODEC_SPECS and CODEC_SPECS[rate].codec in ("trellis2d", "scalar_rht"), f"Unsupported rate {rate}"
    cspec = CODEC_SPECS[rate]
    is_scalar_rht = cspec.codec == "scalar_rht"
    n_s, n_br = cspec.n_states, cspec.n_branches

    N, K = W.shape
    Wf = W.to(dev, dtype=torch.float32, non_blocking=True)

    # 1. Exact K-FAC Cauchy-Schwarz diagonal preconditioning
    if shared_col_scale and col_rms is not None:
        # Pure activation-side column preconditioning so vertically fused siblings share identical col_inv
        cr = torch.as_tensor(col_rms, device=dev, dtype=torch.float32).clamp_min(1e-6)
        cr = (cr / cr.mean()).sqrt().clamp(0.125, 8.0)
        row_fp16, col_fp16 = None, cr.to(torch.float16)
    else:
        row_fp16, col_fp16, _ = _solve_kfac_scales(Wf, col_rms, row_rms)
    row_scale_cpu = None
    col_scale_cpu = None
    if row_fp16 is not None:
        r_f32 = row_fp16.to(torch.float32)[:, None]
        for r0 in range(0, N, 16384):
            Wf[r0 : r0 + 16384].mul_(r_f32[r0 : r0 + 16384])
        row_scale_cpu = row_fp16.cpu()
        del row_fp16, r_f32
    if col_fp16 is not None:
        c_f32 = col_fp16.to(torch.float32)[None, :]
        for r0 in range(0, N, 16384):
            Wf[r0 : r0 + 16384].mul_(c_f32)
        col_scale_cpu = col_fp16.cpu()
        del col_fp16, c_f32

    energy = 0.0
    for r0 in range(0, N, 16384):
        energy += float(Wf[r0 : r0 + 16384].double().pow(2).sum().item())
    sigma2 = energy / float(N * K)
    if sigma2 <= 0.0:
        del Wf
        return {
            "mode": torch.tensor(0, dtype=torch.int32),
            "shape": torch.tensor([N, K, seed_offset], dtype=torch.int64),
            "rate": torch.tensor(rate, dtype=torch.float32),
            "scale": torch.tensor(0.0, dtype=torch.float32),
        }
    global_rms = math.sqrt(sigma2)

    # 2. Exact 2-sided permuted RHT (or 1-sided for >65536 vocab matrices)
    b_k = largest_pow2_divisor(K)
    b_n = largest_pow2_divisor(N)
    use_two_sided = (N < 65536 and K < 65536 and b_n >= 16)

    cb_f32 = None if is_scalar_rht else get_universal_codebooks(dev)[rate].float()
    r_idx, c_idx = _get_mma_lane_indices(dev)

    N_pad = ((N + 31) // 32) * 32
    K_pad = ((K + 127) // 128) * 128
    n_m32 = N_pad // 32
    n_k128 = K_pad // 128

    row_eff_scale_cpu = None
    if one_sided:
        mode = 4
        perm_k, _ = get_rht_perm(K, dev, seed_offset + 31)
        row_rms_vec = torch.empty(N, device=dev, dtype=torch.float32)
        for r0 in range(0, N, 4096):
            r1 = min(N, r0 + 4096)
            blk = Wf[r0:r1].index_select(1, perm_k)
            blk = rht_fwd(blk, b_k, seed_offset)
            rsc = blk.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            row_rms_vec[r0:r1] = rsc.squeeze(-1)
            Wf[r0:r1] = blk.div_(rsc)
            del blk, rsc
        # Fold K-FAC row_scale inverse into row_rms_vec so inference applies 1 scale!
        if row_scale_cpu is not None:
            row_rms_vec.div_(row_scale_cpu.to(dev, dtype=torch.float32))
            row_scale_cpu = None
        row_eff_scale_cpu = row_rms_vec.cpu()
        del row_rms_vec
        X_mat = Wf
    elif use_two_sided:
        mode = 3
        X_mat = rht2_fwd(Wf, b_n, b_k, seed_offset)
        del Wf
        X_mat.div_(global_rms)
    else:
        mode = 2
        row_sign = torch.where((torch.arange(N, device=dev) & 1) == 0, 1.0, -1.0)[:, None]
        for r0 in range(0, N, 4096):
            r1 = min(N, r0 + 4096)
            blk = Wf[r0:r1].mul(row_sign[r0:r1])
            Wf[r0:r1] = rht_fwd(blk, b_k, seed_offset).div_(global_rms)
            del blk
        X_mat = Wf

    # 3. Chunked GPU encoding directly in MMA lane layout!
    u32_per_lane = cspec.bits_per_pair
    if rate == 2.0:
        packed_cpu = torch.empty((n_m32, n_k128, 2, 32, 4), dtype=torch.uint32)
    elif rate == 4.0:
        packed_cpu = torch.empty((n_m32, n_k128, 2, 2, 32, 4), dtype=torch.uint32)
    else:
        packed_cpu = torch.empty((n_m32, n_k128, 2, u32_per_lane, 32), dtype=torch.uint32)

    scalar_step = 1.0
    m32_chunk = 16
    for m0 in range(0, n_m32, m32_chunk):
        m1 = min(n_m32, m0 + m32_chunk)
        r_start, r_end = m0 * 32, min(N, m1 * 32)
        chunk_rows = (m1 - m0) * 32
        sub = torch.zeros((chunk_rows, K_pad), device=dev, dtype=torch.float32)
        sub[: r_end - r_start, :K] = X_mat[r_start:r_end]
        tiles = sub.view(m1 - m0, 2, 16, n_k128, 64, 2).permute(0, 3, 1, 2, 4, 5)
        seqs = tiles[:, :, :, r_idx, c_idx, :]
        if is_scalar_rht:
            pk_chunk, scalar_step = pack_scalar_rht_pairs(seqs, cspec.bits_per_weight)
            packed_cpu[m0:m1] = pk_chunk.cpu()
            del pk_chunk
        else:
            B_seq = seqs.shape[0] * seqs.shape[1] * 2 * 32
            br, _ = viterbi_encode_2d(seqs.reshape(B_seq, 32, 2), cb_f32, n_s, n_br)
            br = br.reshape(m1 - m0, n_k128, 2, 32, 32)
            packed_cpu[m0:m1] = _pack_branches_to_u32(br, rate).cpu()
            del br
        del sub, tiles, seqs

    if is_scalar_rht:
        if row_eff_scale_cpu is not None:
            row_eff_scale_cpu = row_eff_scale_cpu * float(scalar_step)
        else:
            global_rms = global_rms * float(scalar_step)

    del X_mat

    out = {
        "mode": torch.tensor(mode, dtype=torch.int32),
        "shape": torch.tensor([N, K, seed_offset], dtype=torch.int64),
        "rate": torch.tensor(rate, dtype=torch.float32),
        "scale": torch.tensor(global_rms, dtype=torch.float32),
        "W_packed": packed_cpu,
    }
    if col_scale_cpu is not None:
        out["col_scale"] = col_scale_cpu
    if row_eff_scale_cpu is not None:
        out["row_eff_scale"] = row_eff_scale_cpu
    elif row_scale_cpu is not None:
        out["row_scale"] = row_scale_cpu
    return out


_FP16_MATMUL_CONFIGURED = False


def enable_fast_fp16_matmul() -> None:
    """Enable 107.7 TFLOPS FP16 Tensor Core accumulation for batched prefill across all Water runners."""
    global _FP16_MATMUL_CONFIGURED
    if _FP16_MATMUL_CONFIGURED:
        return
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
    _FP16_MATMUL_CONFIGURED = True


class Trellis2DLinear(nn.Module):
    """Zero-materialization 2D Bitshift-Trellis LUT linear layer for Tensor Core inference."""

    def __init__(
        self,
        packed: Dict[str, torch.Tensor],
        bias: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        enable_fast_fp16_matmul()
        self.dtype = dtype
        self.dev = device
        self.mode = int(packed["mode"].item())
        self.N, self.K, self.seed_offset = [int(x) for x in packed["shape"].tolist()]
        self.in_features = self.K
        self.out_features = self.N
        self.rate = float(packed["rate"].item())
        self.scale = float(packed["scale"].item())
        self.b_k = largest_pow2_divisor(self.K)
        self.b_n = largest_pow2_divisor(self.N)
        self.N_pad = ((self.N + 31) // 32) * 32
        self.K_pad = ((self.K + 127) // 128) * 128

        if bias is not None:
            self.register_buffer("bias", bias.to(device=device, dtype=dtype), persistent=False)
        else:
            self.bias = None

        if self.mode == 0:
            return

        self.register_buffer("W_packed", packed["W_packed"].to(device), persistent=False)
        if self.rate in RATE_SPECS:
            cbs = get_universal_codebooks(device)
            cb_u32 = cbs[self.rate].view(torch.uint32).squeeze(-1).contiguous()
        else:
            cb_u32 = torch.zeros(1, device=device, dtype=torch.uint32)
        self.register_buffer("cb_u32", cb_u32, persistent=False)

        if "col_scale" in packed:
            self.register_buffer(
                "col_inv", (1.0 / packed["col_scale"].to(device, dtype=torch.float32)), persistent=False
            )
        else:
            self.col_inv = None

        if "row_eff_scale" in packed:
            self.register_buffer(
                "row_inv", packed["row_eff_scale"].to(device, dtype=torch.float32).contiguous(), persistent=False
            )
        elif "row_scale" in packed:
            self.register_buffer(
                "row_inv", (1.0 / packed["row_scale"].to(device, dtype=torch.float32)).contiguous(), persistent=False
            )
        else:
            self.row_inv = None

        s1_k, s2_k = get_rht_signs(self.b_k, device, self.seed_offset)
        self.register_buffer("s1_k", s1_k.contiguous(), persistent=False)
        self.register_buffer("s2_k", s2_k.contiguous(), persistent=False)

        if self.mode == 4:
            perm_k, _ = get_rht_perm(self.K, device, self.seed_offset + 31)
            self.register_buffer("perm_k", perm_k.contiguous(), persistent=False)
            self.perm_n = None
            self.inv_n = None
            self.s1_n = None
            self.s2_n = None
            self.row_sign = None
        elif self.mode == 3:
            perm_k, _ = get_rht_perm(self.K, device, self.seed_offset + 31)
            perm_n, inv_n = get_rht_perm(self.N, device, self.seed_offset + 17)
            s1_n, s2_n = get_rht_signs(self.b_n, device, self.seed_offset + 1)
            self.register_buffer("perm_k", perm_k.contiguous(), persistent=False)
            self.register_buffer("perm_n", perm_n.contiguous(), persistent=False)
            self.register_buffer("inv_n", inv_n.contiguous(), persistent=False)
            self.register_buffer("s1_n", s1_n.contiguous(), persistent=False)
            self.register_buffer("s2_n", s2_n.contiguous(), persistent=False)
            self.row_sign = None
        else:
            self.perm_k = None
            self.perm_n = None
            self.inv_n = None
            self.s1_n = None
            self.s2_n = None
            rs = torch.where((torch.arange(self.N, device=device) & 1) == 0, 1.0, -1.0)
            self.register_buffer("row_sign", rs, persistent=False)

        # Precompute wave-aware k_splits from live GPU SM count (scales across 24..170+ SM GPUs)
        sm_count = (
            int(torch.cuda.get_device_properties(device).multi_processor_count)
            if device.type == "cuda"
            else 82
        )
        n_m32 = self.N_pad // 32
        n_m_blks = (n_m32 + 3) // 4
        n_kt = self.K_pad // 128
        ks = 1
        target_blks = int(round(sm_count * 3.415)) if n_kt >= 128 else (sm_count * 2)
        if n_m_blks < target_blks:
            need = (target_blks + n_m_blks - 1) // n_m_blks
            divs = [d for d in range(1, n_kt + 1) if n_kt % d == 0]
            ks = next((d for d in divs if d >= need), divs[-1])
        self.k_splits = ks
        self.blocks = n_m_blks * ks

        fns = _get_cuda_fns()
        legacy_map = {2.0: "r2", 2.5: "r25", 3.0: "r3", 3.5: "r35", 4.0: "r4"}
        if self.rate in legacy_map:
            key_r = legacy_map[self.rate]
            if self.mode == 4:
                self._fn8 = fns[f"trellis2d_{key_r}_bf16_n8"]
                self._fn16 = fns[f"trellis2d_{key_r}_bf16_n16"]
                self._fn8_res = fns[f"trellis2d_{key_r}_bf16_n8_res"]
                self._fn16_res = fns[f"trellis2d_{key_r}_bf16_n16_res"]
                self._fn_post_mod = fns["row_scale_to_bf16"]
                self._fn_post_add_mod = fns["row_scale_add_bf16"]
            else:
                self._fn8 = fns[f"trellis2d_{key_r}_n8"]
                self._fn16 = fns[f"trellis2d_{key_r}_n16"]
                self._fn8_res = None
                self._fn16_res = None
                self._fn_post_mod = fns["rht_post_gemm_mode3_bf16"]
                self._fn_post_add_mod = None
            self._fn_deq = fns[f"trellis2d_dequant_{key_r}_fp16"]
            self._fn_deq_i8 = fns[f"trellis2d_dequant_{key_r}_i8"]
        else:
            from water.codecs.codegen import CODEC_SPECS, get_synthesized_fn
            tag = CODEC_SPECS[self.rate].tag
            self._fn8 = get_synthesized_fn(self.rate, f"water_dense_{tag}_bf16_n8", device=device)
            self._fn16 = get_synthesized_fn(self.rate, f"water_dense_{tag}_bf16_n16", device=device)
            if self.mode == 4:
                self._fn8_res = get_synthesized_fn(self.rate, f"water_dense_{tag}_bf16_n8_res", device=device)
                self._fn16_res = get_synthesized_fn(self.rate, f"water_dense_{tag}_bf16_n16_res", device=device)
                self._fn_post_mod = fns["row_scale_to_bf16"]
                self._fn_post_add_mod = fns["row_scale_add_bf16"]
            else:
                self._fn8_res = None
                self._fn16_res = None
                self._fn_post_mod = fns["rht_post_gemm_mode3_bf16"]
                self._fn_post_add_mod = None
            self._fn_deq = get_synthesized_fn(self.rate, f"water_dequant_{tag}_fp16", device=device)
            self._fn_deq_i8 = None
        self._fn_pre = fns["rht_pre_gemm_bf16"]
        self._fn_x_i8 = fns["fp16_to_i8_row_quant"]
        self._fn_i32_bf16 = fns["i32_dequant_to_bf16"]
        self._fn_i32_silu = fns["i32_dequant_silu_mul_bf16"]
        self._deq_blocks = ((n_m32 * n_kt) + 3) // 4

        # Precompute INT8 codebook (2 KB) and per-row dequant scale for W8A8 Tensor Core prefill
        cb_f32 = self.cb_u32.view(torch.float16).reshape(-1, 2).float()
        cb_max = max(float(cb_f32.abs().max().item()), 1e-8)
        cb_sc = cb_max / 127.0
        cb_i8 = torch.clamp(torch.round(cb_f32 / cb_sc), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("_cb_i8_u16", cb_i8.view(torch.uint16).reshape(-1).contiguous(), persistent=False)
        if self.row_inv is not None:
            w_i8_sc = (self.row_inv.float() * cb_sc).contiguous()
        else:
            w_i8_sc = torch.full((self.N,), cb_sc, device=device, dtype=torch.float32)
        self.register_buffer("_w_i8_scale", w_i8_sc, persistent=False)
        self._cb_i8_p = self._cb_i8_u16.data_ptr()
        self._w_i8_sc_p = self._w_i8_scale.data_ptr()
        self._can_int8_prefill = (
            self.mode == 4
            and self.dtype == torch.bfloat16
            and self._fn_deq_i8 is not None
            and (self.K_pad % 8 == 0)
            and (self.N % 8 == 0)
            and os.environ.get("WATER_INT8_PREFILL", "1") != "0"
        )
        self._use_fused_rht = (
            self.dtype == torch.bfloat16
            and self.b_k <= 4096
            and (self.mode != 3 or self.b_n <= 4096)
        )
        self._dispatch = _get_dispatch_lib()
        self._fn_pre_p = int(self._fn_pre)
        self._fn8_p = int(self._fn8)
        self._fn16_p = int(self._fn16)
        self._fn8_res_p = int(self._fn8_res) if self._fn8_res is not None else 0
        self._fn16_res_p = int(self._fn16_res) if self._fn16_res is not None else 0
        self._fn_post_p = int(self._fn_post_mod)
        self._fn_post_add_p = int(self._fn_post_add_mod) if self._fn_post_add_mod is not None else 0
        self._col_inv_p = self.col_inv.data_ptr() if self.col_inv is not None else 0
        self._perm_k_p = self.perm_k.data_ptr() if self.perm_k is not None else 0
        self._s1_k_p = self.s1_k.data_ptr()
        self._s2_k_p = self.s2_k.data_ptr()
        self._w_p = self.W_packed.data_ptr()
        self._cb_p = self.cb_u32.data_ptr()
        self._s1_n_p = self.s1_n.data_ptr() if self.s1_n is not None else 0
        self._s2_n_p = self.s2_n.data_ptr() if self.s2_n is not None else 0
        self._perm_n_p = self.perm_n.data_ptr() if self.perm_n is not None else 0
        self._row_inv_p = self.row_inv.data_ptr() if self.row_inv is not None else 0
        self._bias_p = self.bias.data_ptr() if self.bias is not None else 0

        self._use_fast_rht = (
            self._use_fused_rht
            and self.mode == 4
            and self.K == self.K_pad
            and self.b_k in (512, 1024, 2048, 4096)
        )
        if self._use_fast_rht:
            n_rep = self.K // self.b_k
            s1_rep = self.s1_k.repeat(n_rep)
            if self.col_inv is not None:
                c_src = self.col_inv[self.perm_k] if self.perm_k is not None else self.col_inv
                pre_sc = (c_src * s1_rep).contiguous()
            else:
                pre_sc = s1_rep.contiguous()
            s2_sc = (self.s2_k * (self.b_k ** -0.5)).contiguous()
            self.register_buffer("_pre_scale", pre_sc, persistent=False)
            self.register_buffer("_s2_scaled", s2_sc, persistent=False)
            if self.perm_k is not None:
                self.register_buffer("_perm_k32", self.perm_k.to(torch.int32).contiguous(), persistent=False)
                self._perm_k32_p = self._perm_k32.data_ptr()
            else:
                self._perm_k32 = None
                self._perm_k32_p = 0
            self._pre_scale_p = self._pre_scale.data_ptr()
            self._s2_scaled_p = self._s2_scaled.data_ptr()
            self._fn_pre_fast = fns[f"rht_pre_fast_{self.b_k}"]
            self._fn_pre_fast_p = int(self._fn_pre_fast)
            if self.b_k == 512 and self.K <= 4096:
                self._fn_rmsnorm_rht_fast = fns["rmsnorm_rht_pre_fast_512"]
            elif self.b_k == 2048 and self.K == 2048:
                self._fn_rmsnorm_rht_fast = fns["rmsnorm_rht_pre_fast_2048"]
            elif self.b_k == 4096 and self.K == 4096:
                self._fn_rmsnorm_rht_fast = fns["rmsnorm_rht_pre_fast_4096"]
            else:
                self._fn_rmsnorm_rht_fast = fns["rmsnorm_rht_pre_fast_bf16"]
            self._fn_rmsnorm_rht_fast_p = int(self._fn_rmsnorm_rht_fast)
            self._can_rmsnorm_rht_fast = (
                self.K <= 8192 and self.b_k != 1024 and (self.b_k != 4096 or self.K == 4096) and self.bias is None
            )
            self._fn_silu_rht_fast = (
                fns["silu_mul_rht_fast_2048"] if self.b_k == 2048 else fns["silu_mul_rht_fast_512"]
            )
            self._fn_silu_rht_fast_p = int(self._fn_silu_rht_fast)
            self._fn_silu_fp16_rht_fast = fns["silu_mul_fp16_rht_fast_512"]
            self._fn_sig_trans_rht_fast = fns["sigmoid_mul_trans_rht_fast_4096"]
            self._fn_sig_trans_rht_fast_p = int(self._fn_sig_trans_rht_fast)
        else:
            self._can_rmsnorm_rht_fast = False

    def _run_gemm(self, x_f16: torch.Tensor) -> torch.Tensor:
        """Run Tensor Core Trellis2D GEMM on x_f16: (B, K_pad) -> (B, N) float32."""
        from cuda.bindings import driver

        B = x_f16.shape[0]
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        if self.k_splits == 1:
            y_all = torch.empty((B, self.N), device=self.dev, dtype=torch.float32)
        else:
            y_all = torch.zeros((B, self.N), device=self.dev, dtype=torch.float32)

        off = 0
        while off < B:
            rem = B - off
            if rem <= 8:
                n_act = rem
                fn = self._fn8
            else:
                n_act = min(16, rem)
                fn = self._fn16
            x_chunk = x_f16[off : off + n_act]
            y_chunk = y_all[off : off + n_act]
            c_args = [
                ctypes.c_uint64(self.W_packed.data_ptr()),
                ctypes.c_uint64(self.cb_u32.data_ptr()),
                ctypes.c_uint64(x_chunk.data_ptr()),
                ctypes.c_uint64(y_chunk.data_ptr()),
                ctypes.c_int32(self.N),
                ctypes.c_int32(self.K_pad),
                ctypes.c_int32(n_act),
                ctypes.c_int32(self.k_splits),
                ctypes.c_float(self.scale),
            ]
            ptrs = (ctypes.c_void_p * len(c_args))(*[ctypes.addressof(a) for a in c_args])
            driver.cuLaunchKernel(fn, self.blocks, 1, 1, 128, 1, 1, 0, stream, ptrs, 0)
            off += n_act
        return y_all

    def _prefill_int8_mm(
        self, xp_buf: torch.Tensor, B: int, orig_shape: Tuple[int, ...], return_silu_mul: bool = False
    ) -> torch.Tensor:
        from cuda.bindings import driver
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        key = str(self.dev)

        need_x = B * self.K_pad
        x_buf = _SCRATCH_X_I8.get(key)
        if x_buf is None or x_buf.numel() < need_x:
            x_buf = torch.empty(need_x, device=self.dev, dtype=torch.int8)
            _SCRATCH_X_I8[key] = x_buf
        x_i8 = x_buf[:need_x].view(B, self.K_pad)

        sc_buf = _SCRATCH_X_SC.get(key)
        if sc_buf is None or sc_buf.numel() < B:
            sc_buf = torch.empty(max(B, 2048), device=self.dev, dtype=torch.float32)
            _SCRATCH_X_SC[key] = sc_buf
        x_sc = sc_buf[:B]

        args_x = [
            ctypes.c_uint64(xp_buf.data_ptr()),
            ctypes.c_uint64(x_i8.data_ptr()),
            ctypes.c_uint64(x_sc.data_ptr()),
            ctypes.c_int32(B),
            ctypes.c_int32(self.K_pad),
        ]
        ptrs_x = (ctypes.c_void_p * len(args_x))(*[ctypes.addressof(a) for a in args_x])
        driver.cuLaunchKernel(self._fn_x_i8, B, 1, 1, 256, 1, 1, 0, stream, ptrs_x, 0)

        need_w = self.N * self.K_pad
        w_buf = _SCRATCH_W_I8.get(key)
        if w_buf is None or w_buf.numel() < need_w:
            w_buf = torch.empty(need_w, device=self.dev, dtype=torch.int8)
            _SCRATCH_W_I8[key] = w_buf
        w_i8 = w_buf[:need_w].view(self.N, self.K_pad)

        args_w = [
            ctypes.c_uint64(self._w_p),
            ctypes.c_uint64(self._cb_i8_p),
            ctypes.c_uint64(w_i8.data_ptr()),
            ctypes.c_int32(self.N),
            ctypes.c_int32(self.K_pad),
        ]
        ptrs_w = (ctypes.c_void_p * len(args_w))(*[ctypes.addressof(a) for a in args_w])
        driver.cuLaunchKernel(self._fn_deq_i8, self._deq_blocks, 1, 1, 128, 1, 1, 0, stream, ptrs_w, 0)

        y_i32 = torch._int_mm(x_i8, w_i8.t())
        if return_silu_mul and self.bias is None and (self.N % 4 == 0):
            K_half = self.N >> 1
            out = torch.empty((B, K_half), device=self.dev, dtype=torch.bfloat16)
            args_e = [
                ctypes.c_uint64(y_i32.data_ptr()),
                ctypes.c_uint64(x_sc.data_ptr()),
                ctypes.c_uint64(self._w_i8_sc_p),
                ctypes.c_uint64(out.data_ptr()),
                ctypes.c_int32(B),
                ctypes.c_int32(K_half),
            ]
            ptrs_e = (ctypes.c_void_p * len(args_e))(*[ctypes.addressof(a) for a in args_e])
            grid_e = (((B * K_half) >> 1) + 255) >> 8
            driver.cuLaunchKernel(self._fn_i32_silu, grid_e, 1, 1, 256, 1, 1, 0, stream, ptrs_e, 0)
            return out.view(*orig_shape[:-1], K_half)

        out = torch.empty((B, self.N), device=self.dev, dtype=torch.bfloat16)
        args_e = [
            ctypes.c_uint64(y_i32.data_ptr()),
            ctypes.c_uint64(x_sc.data_ptr()),
            ctypes.c_uint64(self._w_i8_sc_p),
            ctypes.c_uint64(self._bias_p),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(B),
            ctypes.c_int32(self.N),
        ]
        ptrs_e = (ctypes.c_void_p * len(args_e))(*[ctypes.addressof(a) for a in args_e])
        grid_e = (((B * self.N) >> 2) + 255) >> 8
        driver.cuLaunchKernel(self._fn_i32_bf16, grid_e, 1, 1, 256, 1, 1, 0, stream, ptrs_e, 0)
        return out.view(*orig_shape[:-1], self.N)

    def forward(
        self,
        x: torch.Tensor,
        return_fp16_prefill: bool = False,
        return_silu_mul_prefill: bool = False,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.K)
        if self.mode == 0:
            y = torch.zeros((x2.shape[0], self.N), device=self.dev, dtype=self.dtype)
            if self.bias is not None:
                y = y + self.bias
            if residual is not None:
                y = y + residual.reshape(x2.shape[0], self.N).to(y.dtype)
            return y.reshape(*orig_shape[:-1], self.N)

        if self._use_fused_rht and x2.dtype == torch.bfloat16:
            x2c = x2 if x2.is_contiguous() else x2.contiguous()
            B = x2c.shape[0]
            if self.mode == 4 and B >= 32 and self.bias is None and self._fn_deq is not None:
                # High-throughput prefill path: 1-pass RHT_pre + 1-pass dequant to FP16 + cuBLAS Tensor Core GEMM
                need_xp = B * self.K_pad
                key = str(self.dev)
                xp_all = _SCRATCH_XP_PREFILL.get(key)
                if xp_all is None or xp_all.numel() < need_xp:
                    xp_all = torch.empty(need_xp, device=self.dev, dtype=torch.float16)
                    _SCRATCH_XP_PREFILL[key] = xp_all
                xp_buf = xp_all[:need_xp].view(B, self.K_pad)
                stream = torch.cuda.current_stream(self.dev).cuda_stream
                if self._use_fast_rht:
                    args_pre = [
                        ctypes.c_uint64(x2c.data_ptr()),
                        ctypes.c_uint64(self._pre_scale_p),
                        ctypes.c_uint64(self._perm_k32_p),
                        ctypes.c_uint64(self._s2_scaled_p),
                        ctypes.c_uint64(xp_buf.data_ptr()),
                        ctypes.c_int32(B),
                        ctypes.c_int32(self.K),
                    ]
                    ptrs_pre = (ctypes.c_void_p * len(args_pre))(*[ctypes.addressof(a) for a in args_pre])
                    if self.b_k in (512, 1024):
                        grid_pre, nt_pre = (B * (self.K // self.b_k) + 3) >> 2, 128
                    elif self.b_k == 2048:
                        grid_pre, nt_pre = B * (self.K >> 11), 128
                    else:
                        grid_pre, nt_pre = B * (self.K >> 12), 256
                    driver.cuLaunchKernel(self._fn_pre_fast, grid_pre, 1, 1, nt_pre, 1, 1, 0, stream, ptrs_pre, 0)
                else:
                    n_blks_k = self.K // self.b_k
                    nt_k = max(32, min(256, self.b_k // 2))
                    args_pre = [
                        ctypes.c_uint64(x2c.data_ptr()),
                        ctypes.c_uint64(self._col_inv_p),
                        ctypes.c_uint64(self._perm_k_p),
                        ctypes.c_uint64(self._s1_k_p),
                        ctypes.c_uint64(self._s2_k_p),
                        ctypes.c_uint64(xp_buf.data_ptr()),
                        ctypes.c_int32(B),
                        ctypes.c_int32(self.K),
                        ctypes.c_int32(self.K_pad),
                        ctypes.c_int32(self.b_k),
                    ]
                    ptrs_pre = (ctypes.c_void_p * len(args_pre))(*[ctypes.addressof(a) for a in args_pre])
                    driver.cuLaunchKernel(self._fn_pre, B * n_blks_k, 1, 1, nt_k, 1, 1, self.b_k * 4, stream, ptrs_pre, 0)

                if self._can_int8_prefill and (not return_fp16_prefill or return_silu_mul_prefill):
                    y_p = self._prefill_int8_mm(xp_buf, B, orig_shape, return_silu_mul=return_silu_mul_prefill)
                    if residual is not None:
                        y_p = y_p + residual.to(y_p.dtype)
                    return y_p

                need_w = self.N * self.K_pad
                key = str(self.dev)
                w_buf = _SCRATCH_W_DEQ.get(key)
                if w_buf is None or w_buf.numel() < need_w:
                    w_buf = torch.empty(need_w, device=self.dev, dtype=torch.float16)
                    _SCRATCH_W_DEQ[key] = w_buf
                w_fp16 = w_buf[:need_w].view(self.N, self.K_pad)

                args_deq = [
                    ctypes.c_uint64(self._w_p),
                    ctypes.c_uint64(self._cb_p),
                    ctypes.c_uint64(self._row_inv_p),
                    ctypes.c_uint64(w_fp16.data_ptr()),
                    ctypes.c_int32(self.N),
                    ctypes.c_int32(self.K_pad),
                ]
                ptrs_deq = (ctypes.c_void_p * len(args_deq))(*[ctypes.addressof(a) for a in args_deq])
                driver.cuLaunchKernel(self._fn_deq, self._deq_blocks, 1, 1, 128, 1, 1, 0, stream, ptrs_deq, 0)

                y = torch.nn.functional.linear(xp_buf, w_fp16)
                if return_silu_mul_prefill:
                    y_s = fused_silu_mul_bf16(y).view(*orig_shape[:-1], self.N >> 1)
                    if residual is not None:
                        y_s = y_s + residual.to(y_s.dtype)
                    return y_s
                if not return_fp16_prefill:
                    y = y.to(self.dtype)
                if residual is not None:
                    y = y + residual.reshape(B, self.N).to(y.dtype)
                return y.view(*orig_shape[:-1], self.N)
            xp_buf, yf_buf = _get_scratch(self.dev, B * self.K_pad, B * self.N, clean=self._use_fast_rht)
            y = torch.empty((B, self.N), device=self.dev, dtype=torch.bfloat16)
            stream = torch.cuda.current_stream(self.dev).cuda_stream
            res_p = 0
            res_fallback = False
            if residual is not None:
                res_2d = residual.reshape(B, self.N)
                if (
                    self.mode == 4
                    and res_2d.dtype == torch.bfloat16
                    and res_2d.is_contiguous()
                    and self._use_fast_rht
                    and ((self.k_splits > 1 and self._fn_post_add_p != 0) or (self.k_splits == 1 and self._fn8_res_p != 0))
                ):
                    res_p = res_2d.data_ptr()
                else:
                    res_fallback = True
            if self._use_fast_rht:
                self._dispatch.trellis2d_fused_fast_bf16(
                    self._fn_pre_fast_p, self._fn8_p, self._fn16_p, self._fn8_res_p, self._fn16_res_p,
                    self._fn_post_p, self._fn_post_add_p,
                    x2c.data_ptr(), self._pre_scale_p, self._perm_k32_p, self._s2_scaled_p,
                    self._w_p, self._cb_p, self._row_inv_p, self._bias_p,
                    xp_buf.data_ptr(), yf_buf.data_ptr(), res_p, y.data_ptr(),
                    B, self.N, self.K, self.b_k, self.blocks, self.k_splits,
                    stream,
                )
            else:
                self._dispatch.trellis2d_fused_bf16(
                    self._fn_pre_p, self._fn8_p, self._fn16_p, self._fn_post_p,
                    x2c.data_ptr(), self._col_inv_p, self._perm_k_p, self._s1_k_p, self._s2_k_p,
                    self._w_p, self._cb_p,
                    self._s1_n_p, self._s2_n_p, self._perm_n_p, self._row_inv_p, self._bias_p,
                    xp_buf.data_ptr(), yf_buf.data_ptr(), y.data_ptr(),
                    B, self.N, self.K, self.K_pad, self.b_k, self.b_n,
                    self.mode, self.blocks, self.k_splits, self.scale,
                    stream,
                )
            if res_fallback:
                y = y + residual.reshape(B, self.N).to(y.dtype)
            return y.reshape(*orig_shape[:-1], self.N)

        xf = x2.to(torch.float32)
        if self.col_inv is not None:
            xf = xf * self.col_inv

        if self.mode == 3:
            xf = xf.index_select(1, self.perm_k)
        xf = rht_fwd(xf, self.b_k, self.seed_offset)

        if self.K_pad != self.K:
            xp = torch.zeros((xf.shape[0], self.K_pad), device=self.dev, dtype=torch.float16)
            xp[:, : self.K] = xf.to(torch.float16)
        else:
            xp = xf.to(torch.float16).contiguous()

        yf = self._run_gemm(xp)

        if self.mode == 3:
            yf = rht_inv(yf, self.b_n, self.seed_offset + 1)
            yf = yf.index_select(1, self.inv_n)
        else:
            yf = yf * self.row_sign

        if self.row_inv is not None:
            yf = yf * self.row_inv

        y = yf.to(self.dtype)
        if self.bias is not None:
            y = y + self.bias
        if residual is not None:
            y = y + residual.reshape(x2.shape[0], self.N).to(y.dtype)
        return y.reshape(*orig_shape[:-1], self.N)

    @torch.no_grad()
    def forward_from_rmsnorm(
        self,
        h: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        eps: float = 1e-6,
        zero_centered: bool = False,
    ) -> torch.Tensor:
        """Fused RMSNorm (standard w or zero-centered 1+w) + RHT_pre + Trellis2D GEMM."""
        orig_shape = h.shape
        h2 = h.reshape(-1, self.K)
        B = h2.shape[0]
        nw_ok = (norm_weight is None) or (norm_weight.dtype == torch.bfloat16)
        if (
            self._can_rmsnorm_rht_fast
            and h2.dtype == torch.bfloat16
            and nw_ok
            and B < 32
        ):
            h2c = h2 if h2.is_contiguous() else h2.contiguous()
            nw_p = 0
            if norm_weight is not None:
                nwc = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
                nw_p = nwc.data_ptr()
            xp_buf, yf_buf = _get_scratch(self.dev, B * self.K, B * self.N, clean=True)
            y = torch.empty((B, self.N), device=self.dev, dtype=torch.bfloat16)
            stream = torch.cuda.current_stream(self.dev).cuda_stream
            self._dispatch.trellis2d_rmsnorm_fused_fast_bf16(
                self._fn_rmsnorm_rht_fast_p, self._fn8_p, self._fn16_p, self._fn_post_p,
                h2c.data_ptr(), nw_p, self._pre_scale_p, self._perm_k32_p, self._s2_scaled_p,
                self._w_p, self._cb_p, self._row_inv_p, self._bias_p,
                xp_buf.data_ptr(), yf_buf.data_ptr(), y.data_ptr(),
                B, self.N, self.K, self.b_k, float(eps), 1 if zero_centered else 0,
                self.blocks, self.k_splits, stream,
            )
            return y.reshape(*orig_shape[:-1], self.N)

        if zero_centered:
            hf = h.float()
            r = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
            if norm_weight is not None:
                r = r * (1.0 + norm_weight.float())
            return self.forward(r.to(h.dtype))
        if h.dtype == torch.bfloat16 and (norm_weight is None or norm_weight.dtype == torch.bfloat16):
            return self.forward(fused_rmsnorm_bf16(h, norm_weight, eps))
        hf = h.float()
        r = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if norm_weight is not None:
            r = r * norm_weight.float()
        return self.forward(r.to(h.dtype))

    @torch.no_grad()
    def forward_silu_mul_fused(
        self, gu: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Fused SiLU(gate)*up + RHT + Trellis2D GEMM (+ optional fused residual add)."""
        orig_shape = gu.shape
        guc = gu if gu.is_contiguous() else gu.contiguous()
        gu2 = guc.reshape(-1, 2 * self.K)
        B = gu2.shape[0]
        if not (self._use_fast_rht and self.b_k in (512, 2048) and self.bias is None):
            return self.forward(fused_silu_mul_bf16(guc), residual=residual)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        if B >= 32:
            return self.forward(fused_silu_mul_bf16(guc), residual=residual)

        xp_buf, yf_buf = _get_scratch(self.dev, B * self.K, B * self.N, clean=True)
        y = torch.empty((B, self.N), device=self.dev, dtype=torch.bfloat16)
        res_p = 0
        res_fallback = False
        if residual is not None:
            res_2d = residual.reshape(B, self.N)
            if (
                res_2d.dtype == torch.bfloat16
                and res_2d.is_contiguous()
                and ((self.k_splits > 1 and self._fn_post_add_p != 0) or (self.k_splits == 1 and self._fn8_res_p != 0))
            ):
                res_p = res_2d.data_ptr()
            else:
                res_fallback = True
        self._dispatch.trellis2d_silu_mul_fused_bf16(
            self._fn_silu_rht_fast_p, self._fn8_p, self._fn16_p, self._fn8_res_p, self._fn16_res_p,
            self._fn_post_p, self._fn_post_add_p,
            gu2.data_ptr(), self._pre_scale_p, self._perm_k32_p, self._s2_scaled_p,
            self._w_p, self._cb_p, self._row_inv_p, self._bias_p,
            xp_buf.data_ptr(), yf_buf.data_ptr(), res_p, y.data_ptr(),
            B, self.N, self.K, self.b_k, self.blocks, self.k_splits, stream,
        )
        if res_fallback:
            y = y + residual.reshape(B, self.N).to(y.dtype)
        return y.reshape(*orig_shape[:-1], self.N)

    @torch.no_grad()
    def forward_sigmoid_mul_trans_fused(
        self, attn_hld: torch.Tensor, gate_base: torch.Tensor, g_stride: int
    ) -> torch.Tensor:
        """Fused transpose(H, L, 128) + sigmoid(strided gate) * attn + 4096-pt RHT + Trellis2D GEMM."""
        # attn_hld: (1, H_q, L, 128) contiguous; gate_base: view pointing to gate start in qkvg
        L = attn_hld.shape[2]
        if not (self._use_fast_rht and self.K == 4096 and self.b_k == 4096 and self.bias is None and attn_hld.is_contiguous()):
            a_flat = attn_hld.transpose(1, 2).contiguous().view(1, L, self.K)
            return self.forward(fused_sigmoid_mul_bf16(a_flat, gate_base))
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        if L >= 32:
            need_xp = L * self.K
            key = str(self.dev)
            xp_all = _SCRATCH_XP_PREFILL.get(key)
            if xp_all is None or xp_all.numel() < need_xp:
                xp_all = torch.empty(need_xp, device=self.dev, dtype=torch.float16)
                _SCRATCH_XP_PREFILL[key] = xp_all
            xp_buf = xp_all[:need_xp].view(L, self.K)
            args_pre = [
                ctypes.c_uint64(attn_hld.data_ptr()),
                ctypes.c_uint64(gate_base.data_ptr()),
                ctypes.c_uint64(self._pre_scale_p),
                ctypes.c_uint64(self._perm_k32_p),
                ctypes.c_uint64(self._s2_scaled_p),
                ctypes.c_uint64(xp_buf.data_ptr()),
                ctypes.c_int32(L),
                ctypes.c_int32(g_stride),
            ]
            ptrs_pre = (ctypes.c_void_p * len(args_pre))(*[ctypes.addressof(a) for a in args_pre])
            driver.cuLaunchKernel(self._fn_sig_trans_rht_fast, L, 1, 1, 256, 1, 1, 0, stream, ptrs_pre, 0)

            if self._can_int8_prefill:
                return self._prefill_int8_mm(xp_buf, L, (1, L, self.K), return_silu_mul=False)
            need_w = self.N * self.K
            w_buf = _SCRATCH_W_DEQ.get(key)
            if w_buf is None or w_buf.numel() < need_w:
                w_buf = torch.empty(need_w, device=self.dev, dtype=torch.float16)
                _SCRATCH_W_DEQ[key] = w_buf
            w_fp16 = w_buf[:need_w].view(self.N, self.K)
            args_deq = [
                ctypes.c_uint64(self._w_p),
                ctypes.c_uint64(self._cb_p),
                ctypes.c_uint64(self._row_inv_p),
                ctypes.c_uint64(w_fp16.data_ptr()),
                ctypes.c_int32(self.N),
                ctypes.c_int32(self.K),
            ]
            ptrs_deq = (ctypes.c_void_p * len(args_deq))(*[ctypes.addressof(a) for a in args_deq])
            driver.cuLaunchKernel(self._fn_deq, self._deq_blocks, 1, 1, 128, 1, 1, 0, stream, ptrs_deq, 0)
            y = torch.nn.functional.linear(xp_buf, w_fp16).to(self.dtype)
            return y.view(1, L, self.N)

        xp_buf, yf_buf = _get_scratch(self.dev, L * self.K, L * self.N, clean=True)
        y = torch.empty((L, self.N), device=self.dev, dtype=torch.bfloat16)
        self._dispatch.trellis2d_sigmoid_mul_trans_fused_bf16(
            self._fn_sig_trans_rht_fast_p, self._fn8_p, self._fn16_p, self._fn_post_p,
            attn_hld.data_ptr(), gate_base.data_ptr(), self._pre_scale_p, self._perm_k32_p, self._s2_scaled_p,
            self._w_p, self._cb_p, self._row_inv_p, self._bias_p,
            xp_buf.data_ptr(), yf_buf.data_ptr(), y.data_ptr(),
            L, g_stride, self.N, self.K, self.blocks, self.k_splits, stream,
        )
        return y.view(1, L, self.N)

    @classmethod
    def can_fuse_vertical(cls, mods: List["Trellis2DLinear"]) -> bool:
        if not mods or not all(isinstance(m, cls) for m in mods):
            return False
        m0 = mods[0]
        if m0.mode != 4 or m0.bias is not None:
            return False
        for m in mods[1:]:
            if m.mode != 4 or m.K != m0.K or m.rate != m0.rate or m.seed_offset != m0.seed_offset or m.bias is not None:
                return False
            if (m.N % 32) != 0 or (m0.N % 32) != 0:
                return False
            if (m.col_inv is None) != (m0.col_inv is None):
                return False
            if m.col_inv is not None and not torch.allclose(m.col_inv, m0.col_inv, rtol=1e-4, atol=1e-6):
                return False
        return True

    @classmethod
    def fuse_vertical(cls, mods: List["Trellis2DLinear"]) -> "Trellis2DLinear":
        """Fuse multiple mode-4 Trellis2DLinear layers sharing the same input X into ONE layer."""
        assert cls.can_fuse_vertical(mods)
        m0 = mods[0]
        N_tot = sum(m.N for m in mods)
        W_cat = torch.cat([m.W_packed for m in mods], dim=0).contiguous()
        rs_cat = torch.cat([m.row_inv for m in mods], dim=0).contiguous()
        packed = {
            "mode": torch.tensor(4, dtype=torch.int32),
            "shape": torch.tensor([N_tot, m0.K, m0.seed_offset], dtype=torch.int64),
            "rate": torch.tensor(m0.rate, dtype=torch.float32),
            "scale": torch.tensor(1.0, dtype=torch.float32),
            "W_packed": W_cat,
            "row_eff_scale": rs_cat,
        }
        if m0.col_inv is not None:
            packed["col_scale"] = (1.0 / m0.col_inv).to(torch.float16)
        return cls(packed, bias=None, dtype=m0.dtype, device=m0.dev)

def allocate_trellis2d_rates(
    names: List[str],
    rows: np.ndarray,
    cols: np.ndarray,
    w_sens: np.ndarray,
    mean_sq: np.ndarray,
    target_bytes: int,
    precond_gains: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], int]:
    """Greedy-optimal Fisher allocator over {2.0, 2.5, 3.0} bpw for 2D Bitshift-Trellis LUT."""
    gains = precond_gains or {}
    rates = {n: 2.0 for n in names}
    overhead = int(np.sum((rows + cols) * 2))
    numels = (rows.astype(np.int64) * cols.astype(np.int64))
    cur_bytes = overhead + int(np.sum((numels * 2) // 8))

    candidates = []
    for i, name in enumerate(names):
        g = float(gains.get(name, 1.0))
        eff_w = float(w_sens[i]) * float(mean_sq[i]) / max(g, 1e-12)
        for r_from, r_to in ((2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0)):
            dd = RATE_SPECS[r_from]["mse"] - RATE_SPECS[r_to]["mse"]
            d_bits = r_to - r_from
            add_bytes = int(round(numels[i] * d_bits / 8.0))
            candidates.append((eff_w * dd / d_bits, name, r_from, r_to, add_bytes))

    candidates.sort(key=lambda x: -x[0])
    for score, name, r_from, r_to, add_bytes in candidates:
        if cur_bytes + add_bytes <= target_bytes and rates[name] == r_from:
            rates[name] = r_to
            cur_bytes += add_bytes

    return rates, cur_bytes


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], mod)


def _get_submodule_or_none(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


@torch.no_grad()
def load_trellis2d_into_model(
    model: nn.Module,
    packed_dir: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    key_prefix_strip: Optional[str] = None,
    key_prefix_replace: Optional[Tuple[str, str]] = None,
    cpu_passthrough_regex: Optional[str] = None,
) -> Dict[str, int]:
    """Load a packed `trellis2d_manifest.json` checkpoint directly into any nn.Module on GPU.

    Replaces quantized `nn.Linear` modules with `Trellis2DLinear` and copies passthrough
    parameters/buffers (embeddings, norms, conv kernels, codebooks, router weights) directly
    to `device` without ever materializing full BF16 weights.
    """
    import json
    import re
    from safetensors import safe_open

    cpu_rx = re.compile(cpu_passthrough_regex) if cpu_passthrough_regex else None

    manifest_path = os.path.join(packed_dir, "trellis2d_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    def _norm_key(k: str) -> str:
        if key_prefix_replace is not None:
            src, dst = key_prefix_replace
            if k.startswith(src):
                k = dst + k[len(src):]
        if key_prefix_strip and k.startswith(key_prefix_strip):
            return k[len(key_prefix_strip):]
        return k

    # Group passthrough and quantized entries by shard to open each shard once
    shard_passthrough: Dict[str, List[str]] = {}
    for orig_k, shard in manifest.get("passthrough", {}).items():
        shard_passthrough.setdefault(shard, []).append(orig_k)

    shard_quant: Dict[str, List[Tuple[str, dict]]] = {}
    for orig_k, entry in manifest.get("quantized", {}).items():
        shard_quant.setdefault(entry["shard"], []).append((orig_k, entry))

    all_shards = sorted(set(shard_passthrough.keys()) | set(shard_quant.keys()))
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())

    # First collect any biases belonging to quantized linears
    bias_cache: Dict[str, torch.Tensor] = {}
    n_quant = 0
    n_pass = 0

    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k in shard_passthrough.get(shard, []):
                nk = _norm_key(orig_k)
                t = f.get_tensor(orig_k)
                if nk.endswith(".bias"):
                    mod_name = nk[:-5]
                    if any(_norm_key(qk) == mod_name + ".weight" for qk in manifest.get("quantized", {})):
                        bias_cache[mod_name] = t
                        continue
                if nk in param_map:
                    p = param_map[nk]
                    p_parent_name, p_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, p_parent_name) if p_parent_name else model
                    if parent is not None:
                        tgt_dev = torch.device("cpu") if (cpu_rx and cpu_rx.search(orig_k)) else device
                        setattr(parent, p_attr, nn.Parameter(t.to(device=tgt_dev, dtype=dtype), requires_grad=False))
                        n_pass += 1
                elif nk in buf_map:
                    b_parent_name, b_attr = (nk.rsplit(".", 1) if "." in nk else ("", nk))
                    parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
                    if parent is not None:
                        tgt_dev = torch.device("cpu") if (cpu_rx and cpu_rx.search(orig_k)) else device
                        parent.register_buffer(b_attr, t.to(device=tgt_dev, dtype=t.dtype), persistent=False)
                        n_pass += 1

    # Now instantiate Trellis2DLinear modules shard by shard
    for shard in all_shards:
        sf_path = os.path.join(packed_dir, shard)
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for orig_k, entry in shard_quant.get(shard, []):
                nk = _norm_key(orig_k)
                if not nk.endswith(".weight"):
                    continue
                mod_name = nk[:-7]
                if _get_submodule_or_none(model, mod_name) is None:
                    continue
                packed = {pk: f.get_tensor(full_k) for pk, full_k in entry["keys"].items()}
                bias = bias_cache.get(mod_name)
                lin = Trellis2DLinear(packed, bias=bias, dtype=dtype, device=device)
                _set_submodule(model, mod_name, lin)
                n_quant += 1

    # Ensure any remaining uninitialized buffers (like rotary inv_freq) are on device
    for name, buf in list(model.named_buffers()):
        if buf.device != device and not buf.is_meta and not (cpu_rx and cpu_rx.search(name)):
            b_parent_name, b_attr = (name.rsplit(".", 1) if "." in name else ("", name))
            parent = _get_submodule_or_none(model, b_parent_name) if b_parent_name else model
            if parent is not None:
                parent.register_buffer(b_attr, buf.to(device=device), persistent=False)

    # Load 3D MoE experts into Trellis2DMoEExperts modules if present
    moe_q = manifest.get("moe_quantized", {})
    if moe_q:
        by_prefix: Dict[str, Dict[str, dict]] = {}
        for full_k, entry in moe_q.items():
            if full_k.endswith(".gate_up_proj"):
                by_prefix.setdefault(full_k[:-len(".gate_up_proj")], {})["gu"] = entry
            elif full_k.endswith(".down_proj"):
                by_prefix.setdefault(full_k[:-len(".down_proj")], {})["dn"] = entry
        for mod_prefix, pair in by_prefix.items():
            if "gu" not in pair or "dn" not in pair:
                continue
            gu_p, dn_p = {}, {}
            with safe_open(os.path.join(packed_dir, pair["gu"]["shard"]), framework="pt", device="cpu") as sf:
                for pk, fk in pair["gu"]["keys"].items():
                    gu_p[pk] = sf.get_tensor(fk)
            with safe_open(os.path.join(packed_dir, pair["dn"]["shard"]), framework="pt", device="cpu") as sf:
                for pk, fk in pair["dn"]["keys"].items():
                    dn_p[pk] = sf.get_tensor(fk)
            moe_mod = Trellis2DMoEExperts(gu_p, dn_p, device=device, dtype=dtype)
            _set_submodule(model, _norm_key(mod_prefix), moe_mod)
            n_quant += 2

    return {"quantized": n_quant, "passthrough": n_pass}


def fused_rmsnorm_bf16(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float = 1e-6,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-pass fused BF16 RMSNorm (optionally fused with residual addition: residual + norm(x))."""
    orig_shape = x.shape
    D = orig_shape[-1]
    xc = x.contiguous()
    B = xc.numel() // D
    out = torch.empty_like(xc)
    w_p = weight.contiguous().data_ptr() if weight is not None else 0
    r_p = residual.contiguous().data_ptr() if residual is not None else 0
    fns = _get_cuda_fns()
    lib = _get_dispatch_lib()
    stream = torch.cuda.current_stream(xc.device).cuda_stream
    lib.water_rmsnorm_bf16(int(fns["rmsnorm_bf16"]), xc.data_ptr(), w_p, r_p, out.data_ptr(), B, D, float(eps), stream)
    return out.view(orig_shape)


def fused_silu_mul_bf16(gu: torch.Tensor) -> torch.Tensor:
    """Single-pass fused silu(gu[..., :H]) * gu[..., H:] on contiguous (..., 2*H) BF16 or FP16 -> BF16."""
    orig_shape = gu.shape
    H = orig_shape[-1] // 2
    guc = gu.contiguous()
    B = guc.numel() // (2 * H)
    out = torch.empty((*orig_shape[:-1], H), device=guc.device, dtype=torch.bfloat16)
    fns = _get_cuda_fns()
    lib = _get_dispatch_lib()
    fn_key = "silu_mul_fp16_to_bf16" if guc.dtype == torch.float16 else "silu_mul_bf16"
    stream = torch.cuda.current_stream(guc.device).cuda_stream
    lib.water_silu_mul_bf16(int(fns[fn_key]), guc.data_ptr(), out.data_ptr(), B, H, stream)
    return out


def fused_qkv_norm_rope_kv_bf16(
    qkvg: torch.Tensor,
    qk_weight: Optional[torch.Tensor],
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    H_q: int,
    H_kv: int,
    do_rope: bool,
    qk_scale: float,
    eps: float = 1e-6,
    pos0: int = 0,
    write_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-kernel QKV-split + QK-RMSNorm + scale + RoPE + KV-cache scatter -> Q (1, H_q, L, 128)."""
    qkvgc = qkvg.contiguous()
    L = qkvgc.shape[1]
    qkvg_stride = qkvgc.shape[-1]
    M_SEQ = k_cache.shape[2]
    q_out = torch.empty((1, H_q, L, 128), device=qkvgc.device, dtype=torch.bfloat16)
    w_p = qk_weight.contiguous().data_ptr() if qk_weight is not None else 0
    wi_p = write_idx.contiguous().data_ptr() if write_idx is not None else 0
    fns = _get_cuda_fns()
    lib = _get_dispatch_lib()
    stream = torch.cuda.current_stream(qkvgc.device).cuda_stream
    lib.water_qkv_norm_rope_kv_bf16(
        int(fns["qkv_norm_rope_kv_bf16"]),
        qkvgc.data_ptr(), w_p, cos_t.contiguous().data_ptr(), sin_t.contiguous().data_ptr(), wi_p,
        q_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        L, H_q, H_kv, qkvg_stride, M_SEQ, int(pos0),
        1 if do_rope else 0, float(qk_scale), float(eps), stream,
    )
    return q_out


def fused_sigmoid_mul_bf16(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Single-pass fused a * sigmoid(g) on contiguous BF16 tensors."""
    ac = a.contiguous()
    gc = g.contiguous()
    D = ac.shape[-1]
    B = ac.numel() // D
    out = torch.empty_like(ac)
    fns = _get_cuda_fns()
    lib = _get_dispatch_lib()
    stream = torch.cuda.current_stream(ac.device).cuda_stream
    lib.water_sigmoid_mul_bf16(int(fns["sigmoid_mul_bf16"]), ac.data_ptr(), gc.data_ptr(), out.data_ptr(), B, D, stream)
    return out


@torch.no_grad()

def fused_top3_bf16(logits: torch.Tensor) -> torch.Tensor:
    """1-pass vectorized BF16 Top-3 indices over (B, V) -> (B, 3) int64."""
    lc = logits if logits.is_contiguous() else logits.contiguous()
    B, V = lc.shape
    out = torch.empty((B, 3), device=lc.device, dtype=torch.long)
    fns = _get_cuda_fns()
    lib = _get_dispatch_lib()
    lib.water_top3_bf16(
        int(fns["top3_bf16"]), lc.data_ptr(), out.data_ptr(),
        B, V, torch.cuda.current_stream(lc.device).cuda_stream,
    )
    return out

def pack_moe_trellis2d(
    W_3d: torch.Tensor,
    rate: float = 3.0,
    dev: torch.device = torch.device("cuda"),
    seed_offset: int = 300007,
    chunk_experts: int = 32,
) -> Dict[str, torch.Tensor]:
    """Pack a 3D MoE weight tensor (E, N, K) with shared 1-sided RHT + multi-rate Trellis2D / Scalar RHT (1.5..8.0 bpw)."""
    from water.codecs.codegen import CODEC_SPECS, pack_scalar_rht_pairs, pack_symbols_u32

    assert rate in CODEC_SPECS and CODEC_SPECS[rate].codec in ("trellis2d", "scalar_rht"), f"Unsupported MoE rate {rate}"
    assert W_3d.ndim == 3
    E, N, K = W_3d.shape
    assert K % 128 == 0 and N % 32 == 0, f"Expected N%32==0, K%128==0, got {(E, N, K)}"
    b_k = min(largest_pow2_divisor(K), 4096)
    s1_k, s2_k = get_rht_signs(b_k, dev, seed_offset)

    cspec = CODEC_SPECS[rate]
    is_scalar_rht = cspec.codec == "scalar_rht"
    n_s, n_br = cspec.n_states, cspec.n_branches
    u32_per_lane = cspec.bits_per_pair
    cb = None if is_scalar_rht else get_universal_codebooks(dev)[rate].float()
    lane_r, lane_c = _get_mma_lane_indices(dev)
    n_m32 = N // 32
    n_k128 = K // 128

    W_packed_chunks = []
    row_inv_chunks = []

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        ec = e1 - e0
        Wf = W_3d[e0:e1].to(dev, dtype=torch.float32, non_blocking=True)  # (ec, N, K)
        # Apply shared 1-sided input RHT on K: (ec*N, K)
        W_rht = rht_fwd(Wf.reshape(ec * N, K), b_k, seed_offset).reshape(ec, N, K)
        row_rms = W_rht.pow(2).mean(dim=-1).sqrt().clamp_min(1e-8)  # (ec, N)
        W_norm = W_rht / row_rms.unsqueeze(-1)  # (ec, N, K)

        # Reshape to (ec * n_m32, n_k128, 2, 16, 64, 2)
        W_t = W_norm.view(ec * n_m32, 2, 16, n_k128, 64, 2).permute(0, 3, 1, 2, 4, 5).contiguous()
        W_lanes = W_t[:, :, :, lane_r, lane_c, :]  # (ec*n_m32, n_k128, 2, 32, 32, 2)
        if is_scalar_rht:
            packed, s_step = pack_scalar_rht_pairs(W_lanes, cspec.bits_per_weight)
            row_rms = row_rms * float(s_step)
        else:
            branches, _ = viterbi_encode_2d(W_lanes.reshape(-1, 32, 2), cb, n_s, n_br)
            branches = branches.view(ec * n_m32, n_k128, 2, 32, 32)
            packed = pack_symbols_u32(branches, u32_per_lane)
        packed = packed.view(ec, n_m32, n_k128, 2, u32_per_lane, 32)
        W_packed_chunks.append(packed.cpu())
        row_inv_chunks.append(row_rms.cpu())

    W_packed = torch.cat(W_packed_chunks, dim=0)  # (E, n_m32, n_k128, 2, B, 32) uint32
    row_inv = torch.cat(row_inv_chunks, dim=0)    # (E, N) float32
    meta = torch.tensor([E, N, K, b_k, int(round(rate * 10)), 4], dtype=torch.int64)
    return {
        "W_packed": W_packed,
        "row_inv": row_inv,
        "s1_k": s1_k.cpu(),
        "s2_k": s2_k.cpu(),
        "meta": meta,
    }


class Trellis2DMoEExperts(nn.Module):
    """Drop-in replacement for 3D MoE experts using multi-rate (2.0..4.0 bpw) synthesized Trellis2D CUDA kernels."""

    def __init__(
        self,
        gu_packed: Dict[str, torch.Tensor],
        dn_packed: Dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.dev = device
        self.dtype = dtype

        gu_meta = gu_packed["meta"].tolist()
        dn_meta = dn_packed["meta"].tolist()
        self.num_experts, self.gu_N, self.gu_K, self.gu_bk = int(gu_meta[0]), int(gu_meta[1]), int(gu_meta[2]), int(gu_meta[3])
        self.dn_N, self.dn_K, self.dn_bk = int(dn_meta[1]), int(dn_meta[2]), int(dn_meta[3])
        self.gu_rate = round(float(gu_meta[4]) / 10.0, 1) if len(gu_meta) > 4 else 3.0
        self.dn_rate = round(float(dn_meta[4]) / 10.0, 1) if len(dn_meta) > 4 else 3.0

        self.register_buffer("gu_W", gu_packed["W_packed"].to(device, non_blocking=True).contiguous())
        self.register_buffer("gu_rs", gu_packed["row_inv"].to(device, dtype=torch.float32, non_blocking=True).contiguous())
        self.register_buffer("gu_s1", gu_packed["s1_k"].to(device, dtype=torch.float32, non_blocking=True).contiguous())
        self.register_buffer("gu_s2", gu_packed["s2_k"].to(device, dtype=torch.float32, non_blocking=True).contiguous())

        self.register_buffer("dn_W", dn_packed["W_packed"].to(device, non_blocking=True).contiguous())
        self.register_buffer("dn_rs", dn_packed["row_inv"].to(device, dtype=torch.float32, non_blocking=True).contiguous())
        self.register_buffer("dn_s1", dn_packed["s1_k"].to(device, dtype=torch.float32, non_blocking=True).contiguous())
        self.register_buffer("dn_s2", dn_packed["s2_k"].to(device, dtype=torch.float32, non_blocking=True).contiguous())

        cbs = get_universal_codebooks(device)
        gu_cb_u32 = (
            cbs[self.gu_rate].to(torch.float16).contiguous().view(torch.uint32).reshape(-1)
            if self.gu_rate in RATE_SPECS
            else torch.zeros(1, device=device, dtype=torch.uint32)
        )
        dn_cb_u32 = (
            cbs[self.dn_rate].to(torch.float16).contiguous().view(torch.uint32).reshape(-1)
            if self.dn_rate in RATE_SPECS
            else torch.zeros(1, device=device, dtype=torch.uint32)
        )
        self.register_buffer("gu_cb_u32", gu_cb_u32, persistent=False)
        self.register_buffer("dn_cb_u32", dn_cb_u32, persistent=False)

        fns = _get_cuda_fns()
        self._fn_pre_p = int(fns["rht_pre_gemm_bf16"])
        self._fn_silu_rht_p = int(fns["silu_mul_rht_bf16"])
        from water.codecs.codegen import CODEC_SPECS, get_synthesized_fn

        self._fn_gu_moe_p = int(
            fns["trellis2d_moe_r3_bf16"]
            if self.gu_rate == 3.0 and "trellis2d_moe_r3_bf16" in fns
            else get_synthesized_fn(self.gu_rate, f"water_moe_{CODEC_SPECS[self.gu_rate].tag}_bf16", device=device)
        )
        self._fn_dn_moe_p = int(
            fns["trellis2d_moe_r3_bf16"]
            if self.dn_rate == 3.0 and "trellis2d_moe_r3_bf16" in fns
            else get_synthesized_fn(self.dn_rate, f"water_moe_{CODEC_SPECS[self.dn_rate].tag}_bf16", device=device)
        )
        self._dispatch = _get_dispatch_lib()
        # Kernels for many tokens at once: tokens of one expert share its decoded weights. Table codes only.
        self._grouped = None
        if self.gu_rate in RATE_SPECS and self.dn_rate in RATE_SPECS:
            from water.targets.cuda_load import get_moe_grouped_prefill_i8_fn, quantize_codebook_i8

            self._grouped = tuple(
                (get_moe_grouped_prefill_i8_fn(rate, device=device), *quantize_codebook_i8(cb))
                for rate, cb in ((self.gu_rate, self.gu_cb_u32), (self.dn_rate, self.dn_cb_u32))
            )

    def _get_moe_scratch(self, B: int, top_k: int, dev: torch.device):
        key = (str(dev), self.gu_K, self.gu_N, self.dn_K, self.dn_N)
        cache = getattr(Trellis2DMoEExperts, "_SCRATCH", None)
        if cache is None:
            cache = {}
            Trellis2DMoEExperts._SCRATCH = cache
        entry = cache.get(key)
        n_pairs = B * top_k
        if entry is None or entry["B_cap"] < B or entry["top_k"] != top_k:
            B_cap = max(B, 16)
            np_cap = B_cap * top_k
            t_ids = torch.arange(B_cap, device=dev, dtype=torch.int32).unsqueeze(1).expand(B_cap, top_k).reshape(-1).contiguous()
            entry = {
                "B_cap": B_cap,
                "top_k": top_k,
                "t_ids": t_ids,
                "xp_gu": torch.empty((B_cap, self.gu_K), device=dev, dtype=torch.float16),
                "gu_out": torch.empty((np_cap, self.gu_N), device=dev, dtype=torch.bfloat16),
                "xp_dn": torch.empty((np_cap, self.dn_K), device=dev, dtype=torch.float16),
                "dn_out": torch.empty((np_cap, self.dn_N), device=dev, dtype=torch.bfloat16),
            }
            cache[key] = entry
        return entry

    def _forward_grouped(self, x: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
        """Outputs `(B * top_k, dn_N)` of all pairs, computed expert by expert with int8 products."""
        from water.targets.cuda_load import group_by_expert, launch

        P, I, F32 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
        fns, dev, tokens = _get_cuda_fns(), self.dev, x.shape[0]
        token_of, pair_of, starts = group_by_expert(experts, self.num_experts)
        pairs = token_of.shape[0]

        def quantized(fn, signs, source: torch.Tensor, rows: int, width: int, block: int, sizes: tuple, absent: tuple = ()):
            """`source` through a kernel that transforms it, then as int8 with one scale per row."""
            half = torch.empty((rows, width), device=dev, dtype=torch.float16)
            args = [P(source.data_ptr()), *absent, *(P(s.data_ptr()) for s in signs), P(half.data_ptr()), I(rows), *sizes, I(block)]
            launch(fn, rows * (width // block), max(32, min(256, block // 2)), args, dev, smem=block * 4)
            values = torch.empty((rows, width), device=dev, dtype=torch.int8)
            scales = torch.empty((rows,), device=dev, dtype=torch.float32)
            args = [P(half.data_ptr()), P(values.data_ptr()), P(scales.data_ptr()), I(rows), I(width)]
            launch(fns["fp16_to_i8_row_quant"], rows, 256, args, dev)
            return values, scales

        def product(kernel, weights, row_scale, values, scales, width: int, outputs: int, read: int, write: int) -> torch.Tensor:
            fn, codebook, step = kernel
            y = torch.empty((pairs, outputs), device=dev, dtype=torch.bfloat16)
            args = [
                P(weights.data_ptr()), P(codebook.data_ptr()), P(row_scale.data_ptr()), P(values.data_ptr()), P(scales.data_ptr()),
                F32(step), P(read), P(write), P(starts.data_ptr()), P(y.data_ptr()), I(outputs), I(width), I(self.num_experts),
            ]
            launch(fn, ((outputs + 31) // 32 + 3) // 4, 128, args, dev, rows=self.num_experts)
            return y

        gu, dn = self._grouped
        width = self.gu_K
        values, scales = quantized(
            fns["rht_pre_gemm_bf16"], (self.gu_s1, self.gu_s2), x, tokens, width, self.gu_bk, (I(width), I(width)), (P(0), P(0))
        )
        hidden = product(gu, self.gu_W, self.gu_rs, values, scales, width, self.gu_N, token_of.data_ptr(), 0)
        values, scales = quantized(
            fns["silu_mul_rht_bf16"], (self.dn_s1, self.dn_s2), hidden, pairs, self.dn_K, self.dn_bk, (I(self.dn_K),)
        )
        return product(dn, self.dn_W, self.dn_rs, values, scales, self.dn_K, self.dn_N, 0, pair_of.data_ptr())

    def forward_raw(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        grouped: Optional[bool] = None,
    ) -> torch.Tensor:
        """`(B * top_k, dn_N)` BF16, one row per token and expert.

        Few tokens use static scratch without allocations, which a CUDA graph can capture. With more pairs
        than experts, some must share an expert, and `grouped` defaults to decoding it once for all of them.
        """
        B = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        n_pairs = B * top_k
        if grouped is None:
            grouped = self._grouped is not None and n_pairs > self.num_experts
        if grouped:
            return self._forward_grouped(hidden_states.contiguous(), top_k_index.to(torch.int32))
        dev = hidden_states.device
        stream = torch.cuda.current_stream(dev).cuda_stream

        sc = self._get_moe_scratch(B, top_k, dev)
        x_in = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        e_ids = top_k_index.reshape(-1) if (top_k_index.dtype == torch.int32 and top_k_index.is_contiguous()) else top_k_index.reshape(-1).to(torch.int32).contiguous()

        xp_gu = sc["xp_gu"][:B]
        gu_out = sc["gu_out"][:n_pairs]
        xp_dn = sc["xp_dn"][:n_pairs]
        dn_out = sc["dn_out"][:n_pairs]

        self._dispatch.water_moe_r3_bf16(
            self._fn_pre_p, self._fn_gu_moe_p,
            x_in.data_ptr(), self.gu_s1.data_ptr(), self.gu_s2.data_ptr(), xp_gu.data_ptr(),
            self.gu_W.data_ptr(), self.gu_cb_u32.data_ptr(), self.gu_rs.data_ptr(),
            e_ids.data_ptr(), sc["t_ids"].data_ptr(), gu_out.data_ptr(),
            B, n_pairs, self.gu_N, self.gu_K, self.gu_bk, stream,
        )
        self._dispatch.water_moe_dn_silu_r3_bf16(
            self._fn_silu_rht_p, self._fn_dn_moe_p,
            gu_out.data_ptr(), self.dn_s1.data_ptr(), self.dn_s2.data_ptr(), xp_dn.data_ptr(),
            self.dn_W.data_ptr(), self.dn_cb_u32.data_ptr(), self.dn_rs.data_ptr(),
            e_ids.data_ptr(), dn_out.data_ptr(),
            n_pairs, self.dn_N, self.dn_K, self.dn_bk, stream,
        )
        return dn_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        B = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        dn_out = self.forward_raw(hidden_states, top_k_index)
        dn_3d = dn_out.view(B, top_k, self.dn_N)
        w = top_k_weights.to(torch.bfloat16).unsqueeze(-1)
        return (dn_3d * w).sum(dim=1)


@torch.no_grad()
def fused_grouped_dynamic_conv_bf16(
    x: torch.Tensor,
    delta_kernel: torch.Tensor,
    base_kernel: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Single-kernel grouped dynamic causal conv for DFlash-2 (B=1, BF16)."""
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[0] != 1:
        B, L, D = x.shape
        K = base_kernel.shape[0]
        G = D // group_size
        xg = x.view(B, L, G, group_size)
        bk = base_kernel.view(1, 1, K, G, group_size)
        w = bk + delta_kernel.unsqueeze(-1)
        out = xg * w[:, :, 0]
        for tap in range(1, K):
            if tap < L:
                shifted = F.pad(xg[:, :-tap], (0, 0, 0, 0, tap, 0))
                out = out + shifted * w[:, :, tap]
        return out.reshape(B, L, D)
    from cuda.bindings import driver
    xc = x if x.is_contiguous() else x.contiguous()
    bkc = base_kernel if base_kernel.is_contiguous() else base_kernel.contiguous()
    L, D = xc.shape[1], xc.shape[2]
    K = bkc.shape[0]
    G = D // group_size
    # delta_kernel may be a non-contiguous slice (1, L, K, G) from (1, L, 2, K, G)
    if delta_kernel.stride(-1) == 1 and delta_kernel.stride(-2) == G:
        dkc = delta_kernel
        dk_stride_l = int(delta_kernel.stride(1))
    else:
        dkc = delta_kernel.contiguous()
        dk_stride_l = K * G
    out = torch.empty_like(xc)
    fn = _get_cuda_fns()["grouped_dynamic_conv_bf16"]
    stream = torch.cuda.current_stream(xc.device).cuda_stream
    args = [
        ctypes.c_uint64(xc.data_ptr()),
        ctypes.c_uint64(dkc.data_ptr()),
        ctypes.c_uint64(bkc.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_int32(L), ctypes.c_int32(D), ctypes.c_int32(K),
        ctypes.c_int32(G), ctypes.c_int32(group_size), ctypes.c_int32(dk_stride_l),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    driver.cuLaunchKernel(fn, (L * D + 255) >> 8, 1, 1, 256, 1, 1, 0, stream, ptrs, 0)
    return out


@torch.no_grad()
def fused_qkv_norm2_rope_kv_bf16(
    qkv: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    H_q: int,
    H_kv: int,
    pos0: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-kernel QKV-split + dual Q/K RMSNorm + RoPE + KV-cache write -> Q (1, H_q, L, 128)."""
    from cuda.bindings import driver
    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    L = qkv_c.shape[1]
    qkv_stride = qkv_c.shape[2]
    M_SEQ = k_cache.shape[2]
    q_out = torch.empty((1, H_q, L, 128), device=qkv_c.device, dtype=torch.bfloat16)
    cos_c = cos.reshape(L, 128).contiguous()
    sin_c = sin.reshape(L, 128).contiguous()
    fn = _get_cuda_fns()["qkv_norm2_rope_kv_bf16"]
    stream = torch.cuda.current_stream(qkv_c.device).cuda_stream
    args = [
        ctypes.c_uint64(qkv_c.data_ptr()),
        ctypes.c_uint64(q_w.data_ptr()),
        ctypes.c_uint64(k_w.data_ptr()),
        ctypes.c_uint64(cos_c.data_ptr()),
        ctypes.c_uint64(sin_c.data_ptr()),
        ctypes.c_uint64(q_out.data_ptr()),
        ctypes.c_uint64(k_cache.data_ptr()),
        ctypes.c_uint64(v_cache.data_ptr()),
        ctypes.c_int32(L), ctypes.c_int32(H_q), ctypes.c_int32(H_kv),
        ctypes.c_int32(qkv_stride), ctypes.c_int32(M_SEQ), ctypes.c_int32(pos0),
        ctypes.c_float(eps),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    driver.cuLaunchKernel(fn, L * (H_q + H_kv), 1, 1, 128, 1, 1, 0, stream, ptrs, 0)
    return q_out

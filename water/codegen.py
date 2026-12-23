"""Parametric CUDA Kernel Synthesizer for Water (0.0 to 16.0 bpw, Dense + 3D MoE).

Replaces hand-duplicated per-rate CUDA kernels with one unified `SHF.R` bit-stream
synthesizer compiled on-demand via NVRTC and disk-cached per (sm_arch, signature):
  - Low-rate 2D Bitshift-Trellis LUT: 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw
    (2..8 uint32 words/lane, 1-4 KB SMEM half2 LUT, zero materialization Tensor Core MMA)
  - High-rate Scalar RHT: 5.0, 6.0, 8.0 bpw
    (10, 12, 16 uint32 words/lane, zero SMEM LUT, 1-cycle sign-extend + half2 MMA)
  - Exact Lossless: 16.0 bpw (native BF16 passthrough)
  - Supports both Dense (2D) and 3D MoE routed expert kernels from the same unified
    coalesced `(..., 2, B, 32)` uint32 bit-stream layout.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
try:
    from cuda.bindings import driver, nvrtc
except ImportError:
    driver = None  # type: ignore[assignment]
    nvrtc = None  # type: ignore[assignment]

@dataclass(frozen=True)
class CodecSpec:
    rate: float
    codec: str          # "trellis2d" | "scalar_rht" | "bf16_passthrough"
    bits_per_pair: int  # B: uint32 words per warp lane (32 pairs/lane -> 32*B bits = B u32)
    n_states: int       # 0 for scalar_rht / bf16
    n_branches: int     # 0 for scalar_rht / bf16
    mse: float          # Unit-variance N(0, 1) MSE

    @property
    def lut_size(self) -> int:
        return self.n_states * self.n_branches

    @property
    def bits_per_weight(self) -> int:
        return self.bits_per_pair // 2

    @property
    def tag(self) -> str:
        s = f"{self.rate:.1f}".replace(".0", "").replace(".", "")
        return f"r{s}"


# Measured / exact unit-variance N(0,1) MSE operating ladder.
# Trellis2D 2.0..4.0 values are measured from water/trellis2d.py;
# 1.0/1.5 are measured from deterministic universal codebooks;
# 5.0/6.0/8.0 are exact uniform clipped-Gaussian RHT scalar quantizer MSEs
# verified by numerical integration over N(0,1) at SCALAR_CLIP_SIGMA.
CODEC_SPECS: Dict[float, CodecSpec] = {
    1.0:  CodecSpec(1.0,  "trellis2d",        2,   4,   4, 0.28500),
    1.5:  CodecSpec(1.5,  "trellis2d",        3,   8,   8, 0.16200),
    2.0:  CodecSpec(2.0,  "trellis2d",        4,  16,  16, 0.08551),
    2.5:  CodecSpec(2.5,  "trellis2d",        5,  32,  32, 0.04394),
    3.0:  CodecSpec(3.0,  "trellis2d",        6,  16,  64, 0.02424),
    3.5:  CodecSpec(3.5,  "trellis2d",        7,   8, 128, 0.01378),
    4.0:  CodecSpec(4.0,  "trellis2d",        8,   4, 256, 0.00760),
    5.0:  CodecSpec(5.0,  "scalar_rht",      10,   0,   0, 0.00369),
    6.0:  CodecSpec(6.0,  "scalar_rht",      12,   0,   0, 0.00107),
    8.0:  CodecSpec(8.0,  "scalar_rht",      16,   0,   0, 0.00009),
    16.0: CodecSpec(16.0, "bf16_passthrough", 32,  0,   0, 0.00000),
}

ALL_DENSE_RATES: Tuple[float, ...] = tuple(sorted(CODEC_SPECS.keys()))
ALL_MOE_RATES: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)

# All rates wired end-to-end in water/trellis2d.py + scripts/pack_trellis2d.py
PACKABLE_DENSE_RATES: Tuple[float, ...] = ALL_DENSE_RATES
PACKABLE_MOE_RATES: Tuple[float, ...] = ALL_MOE_RATES


def choose_k_splits(M: int, K: int, sm_count: int) -> int:
    """Wave-aware Split-K selector targeting ~2.5-3.5 waves of `sm_count` CTAs."""
    n_m32 = (M + 31) // 32
    m_blks = max(1, (n_m32 + 3) // 4)
    n_k128 = max(1, K // 128)
    target_ctas = max(1, int(round(sm_count * 3.0)))
    if m_blks >= target_ctas or n_k128 < 8:
        return 1
    ks = max(1, (target_ctas + m_blks - 1) // m_blks)
    # Keep at least 4 k128 tiles per split to avoid atomicAdd contention
    return max(1, min(ks, n_k128 // 4, 8))

# Optimal clip range c_b (in units of sigma) for b-bit symmetric signed RHT quantization on N(0,1)
SCALAR_CLIP_SIGMA: Dict[int, float] = {
    5: 2.90,
    6: 3.28,
    8: 3.92,
}

_KERNEL_CACHE_DIR = Path(
    os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
) / "ohrats-water" / "kernels"

_MOD_CACHE: Dict[str, object] = {}
_FN_CACHE: Dict[Tuple[str, str], object] = {}


# ---------------------------------------------------------------------------
# Unified Coalesced Bit-Stream Packer (Works for ANY B in {2..16})
# ---------------------------------------------------------------------------
@torch.no_grad()
def pack_symbols_u32(symbols: torch.Tensor, bits_per_pair: int) -> torch.Tensor:
    """Pack `symbols` of shape `(..., 32_lanes, 32_steps)` (each in `[0, 2^B)`)
    into coalesced `(..., B_words, 32_lanes)` uint32 layout.

    Every lane holds a contiguous little-endian bit-stream of 32 `B`-bit integers
    (`32 * B` bits = `B` uint32 words), enabling 1-instruction `__funnelshift_r`
    extraction inside the synthesized CUDA kernels for any `B`.
    """
    B = int(bits_per_pair)
    assert symbols.shape[-2:] == (32, 32), f"Expected (..., 32, 32), got {tuple(symbols.shape)}"
    lead = symbols.shape[:-2]
    dev = symbols.device
    sym = symbols.to(torch.int64) & ((1 << B) - 1)  # (..., 32, 32)
    words = torch.zeros((*lead, B, 32), device=dev, dtype=torch.int64)
    mask32 = 0xFFFFFFFF
    for step in range(32):
        bit_pos = step * B
        w_idx = bit_pos >> 5
        bit_off = bit_pos & 31
        val = sym[..., step]  # (..., 32_lanes)
        words[..., w_idx, :] |= (val << bit_off) & mask32
        if bit_off + B > 32:
            words[..., w_idx + 1, :] |= (val >> (32 - bit_off)) & mask32
    return words.to(torch.uint32).contiguous()


@torch.no_grad()
def pack_scalar_rht_pairs(W_lanes: torch.Tensor, bits_per_weight: int) -> Tuple[torch.Tensor, float]:
    """Quantize unit-RMS RHT-transformed weight pairs `(..., 32_lanes, 32_steps, 2)`
    into symmetric `b`-bit signed integers packed as `(..., 2*b, 32_lanes)` uint32.

    Returns `(W_packed, dequant_scale)` where `W_approx = q_int * dequant_scale`.
    """
    b = int(bits_per_weight)
    qmax = (1 << (b - 1)) - 1
    clip = SCALAR_CLIP_SIGMA.get(b, 3.5)
    step = clip / float(qmax)
    q = torch.round(W_lanes / step).clamp(-qmax, qmax).to(torch.int64)
    mask_b = (1 << b) - 1
    q0 = q[..., 0] & mask_b
    q1 = q[..., 1] & mask_b
    pairs = q0 | (q1 << b)  # (..., 32, 32), each 2*b bits
    return pack_symbols_u32(pairs, 2 * b), step * float(1 << (b - 1))


# ---------------------------------------------------------------------------
# CUDA C++ Kernel Synthesizer
# ---------------------------------------------------------------------------
_CUDA_PREAMBLE = r"""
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

static __device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

static __device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
static __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
static __device__ __forceinline__ void cp_async_wait_1() { asm volatile("cp.async.wait_group 1;\n"); }
static __device__ __forceinline__ void cp_async_wait_0() { asm volatile("cp.async.wait_group 0;\n"); }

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
static __device__ __forceinline__ void store_accum_bf16(
    __nv_bfloat16* __restrict__ Y_bf16, float* __restrict__ Y_f32,
    const float* __restrict__ row_scale, int M, int n_act, int k_splits,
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
            if (r0 < M) atomicAdd(Y_f32 + (size_t)t0 * M + r0, f0_0);
            if (r1 < M) atomicAdd(Y_f32 + (size_t)t0 * M + r1, f0_2);
            if (r2 < M) atomicAdd(Y_f32 + (size_t)t0 * M + r2, f1_0);
            if (r3 < M) atomicAdd(Y_f32 + (size_t)t0 * M + r3, f1_2);
        }
        if (t1 < n_act) {
            if (r0 < M) atomicAdd(Y_f32 + (size_t)t1 * M + r0, f0_1);
            if (r1 < M) atomicAdd(Y_f32 + (size_t)t1 * M + r1, f0_3);
            if (r2 < M) atomicAdd(Y_f32 + (size_t)t1 * M + r2, f1_1);
            if (r3 < M) atomicAdd(Y_f32 + (size_t)t1 * M + r3, f1_3);
        }
        if (N_TOK == 16) {
            int t2 = t0 + 8, t3 = t1 + 8;
            if (t2 < n_act) {
                if (r0 < M) atomicAdd(Y_f32 + (size_t)t2 * M + r0, g0_0);
                if (r1 < M) atomicAdd(Y_f32 + (size_t)t2 * M + r1, g0_2);
                if (r2 < M) atomicAdd(Y_f32 + (size_t)t2 * M + r2, g1_0);
                if (r3 < M) atomicAdd(Y_f32 + (size_t)t2 * M + r3, g1_2);
            }
            if (t3 < n_act) {
                if (r0 < M) atomicAdd(Y_f32 + (size_t)t3 * M + r0, g0_1);
                if (r1 < M) atomicAdd(Y_f32 + (size_t)t3 * M + r1, g0_3);
                if (r2 < M) atomicAdd(Y_f32 + (size_t)t3 * M + r2, g1_1);
                if (r3 < M) atomicAdd(Y_f32 + (size_t)t3 * M + r3, g1_3);
            }
        }
    }
}

static __device__ __forceinline__ uint32_t funnel_extract(uint32_t lo, uint32_t hi, int bo, uint32_t mask) {
    return __funnelshift_r(lo, hi, bo) & mask;
}

template<int B_WEIGHT>
static __device__ __forceinline__ uint32_t unpack_scalar_pair_h2(uint32_t pair) {
    constexpr int SHIFT = 32 - B_WEIGHT;
    constexpr float INV_SCALE = 1.0f / (float)(1 << (B_WEIGHT - 1));
    int q0 = (int)(pair << SHIFT) >> SHIFT;
    int q1 = (int)((pair >> B_WEIGHT) << SHIFT) >> SHIFT;
    __half2 h2 = __hmul2(__halves2half2(__int2half_rn(q0), __int2half_rn(q1)), __float2half2_rn(INV_SCALE));
    return *reinterpret_cast<const uint32_t*>(&h2);
}

static __device__ __forceinline__ uint32_t scale_half2(uint32_t h2_u32, __half2 sc2) {
    __half2 v = *reinterpret_cast<__half2*>(&h2_u32);
    __half2 r = __hmul2(v, sc2);
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ void store_mma_quad(
    uint32_t* __restrict__ W_out_u32,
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
"""


def _emit_scalar_load(prefix: str, B: int, base_expr: str) -> str:
    return "\n".join(
        f"            uint32_t {prefix}_{i} = __ldg({base_expr} + {i * 32});"
        for i in range(B)
    )


def _emit_funnel_expr(prefix: str, B: int, bit_pos: int, mask_str: str) -> str:
    wi = bit_pos >> 5
    bo = bit_pos & 31
    lo = f"{prefix}_{wi}"
    hi = f"{prefix}_{wi + 1}" if (wi + 1) < B else "0u"
    if bo == 0:
        return f"({lo} & {mask_str})"
    return f"funnel_extract({lo}, {hi}, {bo}, {mask_str})"


def _emit_trellis_sub_lines(prefix: str, B: int, n_states: int, sub: int, prev_var: str, out_prefix: str) -> List[str]:
    br_mask = (1 << B) - 1
    st_mask = n_states - 1
    ch_bits = 4 * B
    ch_mask = "0xFFFFFFFFu" if ch_bits == 32 else f"{(1 << ch_bits) - 1}u"
    ch_expr = _emit_funnel_expr(prefix, B, sub * ch_bits, ch_mask)
    return [
        f"            uint32_t {out_prefix}_ch = {ch_expr};",
        f"            uint32_t {out_prefix}_x0 = {out_prefix}_ch & {br_mask}u;",
        f"            uint32_t {out_prefix}_x1 = ({out_prefix}_ch >> {B}) & {br_mask}u;",
        f"            uint32_t {out_prefix}_x2 = ({out_prefix}_ch >> {2 * B}) & {br_mask}u;",
        f"            uint32_t {out_prefix}_x3 = ({out_prefix}_ch >> {3 * B}) & {br_mask}u;",
        f"            uint32_t {out_prefix}0 = s_cb[(({prev_var} & {st_mask}u) << {B}) | {out_prefix}_x0];",
        f"            uint32_t {out_prefix}1 = s_cb[(({out_prefix}_x0 & {st_mask}u) << {B}) | {out_prefix}_x1];",
        f"            uint32_t {out_prefix}2 = s_cb[(({out_prefix}_x1 & {st_mask}u) << {B}) | {out_prefix}_x2];",
        f"            uint32_t {out_prefix}3 = s_cb[(({out_prefix}_x2 & {st_mask}u) << {B}) | {out_prefix}_x3];",
        f"            {prev_var} = {out_prefix}_x3;",
    ]


def _emit_scalar_sub_lines(prefix: str, B: int, sub: int, out_prefix: str) -> List[str]:
    bw = B // 2
    pair_mask = (1 << B) - 1
    lines = []
    for k in range(4):
        expr = _emit_funnel_expr(prefix, B, (sub * 4 + k) * B, f"{pair_mask}u")
        lines.append(f"            uint32_t {out_prefix}{k} = unpack_scalar_pair_h2<{bw}>({expr});")
    return lines


def synthesize_rate_cuda(rate: float) -> str:
    """Generate specialized Dense (n8, n16) + 3D MoE CUDA kernels for `rate`."""
    spec = CODEC_SPECS[rate]
    assert spec.codec in ("trellis2d", "scalar_rht"), f"No kernel synthesis needed for {spec.codec}"
    B = spec.bits_per_pair
    tag = spec.tag
    tile_stride = 2 * B * 32
    mtile_stride = B * 32

    is_lut = spec.codec == "trellis2d"
    lut_sz = spec.lut_size
    smem_lut_decl = f"    __shared__ uint32_t s_cb[{lut_sz}];" if is_lut else ""
    if is_lut:
        if lut_sz >= 128:
            lut_iters = lut_sz // 128
            smem_lut_load = f"    #pragma unroll\n    for (int i = 0; i < {lut_iters}; ++i) s_cb[tid + i * 128] = cb_u32[tid + i * 128];"
        else:
            smem_lut_load = f"    if (tid < {lut_sz}) s_cb[tid] = cb_u32[tid];"
    else:
        smem_lut_load = ""

    prev_decl = "            uint32_t prev0 = 0u, prev1 = 0u;" if is_lut else ""
    moe_prev_decl = "            uint32_t prev = 0u;" if is_lut else ""

    # Unroll 8 sub-steps with scalar register loads so NVRTC avoids local-memory spills
    sub_blocks: List[str] = []
    for sub in range(8):
        off = (sub << 4) + (0)
        lines = [
            f"            {{",
            f"                int off = {(sub << 4)} + (tid_g << 1);",
            f"                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);",
            f"                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);",
        ]
        if is_lut:
            lines.extend(_emit_trellis_sub_lines("m0w", B, spec.n_states, sub, "prev0", "a"))
        else:
            lines.extend(_emit_scalar_sub_lines("m0w", B, sub, "a"))
        lines.append("                mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);")
        if is_lut:
            lines.extend(_emit_trellis_sub_lines("m1w", B, spec.n_states, sub, "prev1", "e"))
        else:
            lines.extend(_emit_scalar_sub_lines("m1w", B, sub, "e"))
        lines.append("                mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);")
        lines.append("                if (N_TOK == 16) {")
        lines.append("                    uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]);")
        lines.append("                    uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]);")
        lines.append("                    mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);")
        lines.append("                    mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);")
        lines.append("                }")
        lines.append("            }")
        sub_blocks.append("\n".join(lines))
    dense_subs_code = "\n".join(sub_blocks)

    moe_blocks: List[str] = []
    for mt in range(2):
        m_lines = [
            f"            {{",
            f"                const uint32_t* wp = w_ptr + {mt * mtile_stride};",
            _emit_scalar_load("mw", B, "wp"),
            f"                __half2 h_r0 = __float2half2_rn(0.0f);",
            f"                __half2 h_r1 = __float2half2_rn(0.0f);",
            moe_prev_decl,
        ]
        for sub in range(8):
            m_lines.append("                {")
            if is_lut:
                m_lines.extend(["    " + ln for ln in _emit_trellis_sub_lines("mw", B, spec.n_states, sub, "prev", "wa")])
            else:
                m_lines.extend(["    " + ln for ln in _emit_scalar_sub_lines("mw", B, sub, "wa")])
            m_lines.append(f"                    uint32_t xv0 = sx_tile[{(sub << 3)} + tid_g];")
            m_lines.append(f"                    uint32_t xv1 = sx_tile[{(sub << 3)} + tid_g + 4];")
            m_lines.append("                    h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa0), *reinterpret_cast<const __half2*>(&xv0), h_r0);")
            m_lines.append("                    h_r0 = __hfma2(*reinterpret_cast<const __half2*>(&wa2), *reinterpret_cast<const __half2*>(&xv1), h_r0);")
            m_lines.append("                    h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa1), *reinterpret_cast<const __half2*>(&xv0), h_r1);")
            m_lines.append("                    h_r1 = __hfma2(*reinterpret_cast<const __half2*>(&wa3), *reinterpret_cast<const __half2*>(&xv1), h_r1);")
            m_lines.append("                }")
        m_lines.append("                float2 f0 = __half22float2(h_r0);")
        m_lines.append("                float2 f1 = __half22float2(h_r1);")
        if mt == 0:
            m_lines.append("                acc0_0 += f0.x + f0.y; acc1_0 += f1.x + f1.y;")
        else:
            m_lines.append("                acc0_1 += f0.x + f0.y; acc1_1 += f1.x + f1.y;")
        m_lines.append("            }")
        moe_blocks.append("\n".join(m_lines))
    moe_body_code = "\n".join(moe_blocks)

    m0_load = _emit_scalar_load("m0w", B, "w_ptr")
    m1_load = _emit_scalar_load("m1w", B, f"(w_ptr + {B * 32})")
    m0_load_grp = _emit_scalar_load("m0w", B, "wp")
    m1_load_grp = _emit_scalar_load("m1w", B, f"(wp + {B * 32})")

    grouped_subs: List[str] = []
    for sub in range(8):
        g_lines = [
            "                {",
            f"                    int off = {(sub << 4)} + (tid_g << 1);",
        ]
        if is_lut:
            g_lines.extend(["        " + ln for ln in _emit_trellis_sub_lines("m0w", B, spec.n_states, sub, "prev0", "a")])
            g_lines.extend(["        " + ln for ln in _emit_trellis_sub_lines("m1w", B, spec.n_states, sub, "prev1", "e")])
        else:
            g_lines.extend(["        " + ln for ln in _emit_scalar_sub_lines("m0w", B, sub, "a")])
            g_lines.extend(["        " + ln for ln in _emit_scalar_sub_lines("m1w", B, sub, "e")])
        g_lines.extend([
            "                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off]);",
            "                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id][off + 8]);",
            "                    mma_m16n8k16_f16_f16(c0_0, c0_1, a0, a1, a2, a3, b0, b1, c0_0, c0_1);",
            "                    mma_m16n8k16_f16_f16(c1_0, c1_1, e0, e1, e2, e3, b0, b1, c1_0, c1_1);",
            "                    if (n_act > 8) {",
            "                        uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off]);",
            "                        uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 8][off + 8]);",
            "                        mma_m16n8k16_f16_f16(d0_0, d0_1, a0, a1, a2, a3, b2, b3, d0_0, d0_1);",
            "                        mma_m16n8k16_f16_f16(d1_0, d1_1, e0, e1, e2, e3, b2, b3, d1_0, d1_1);",
            "                    }",
            "                    if (n_act > 16) {",
            "                        uint32_t b4 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 16][off]);",
            "                        uint32_t b5 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 16][off + 8]);",
            "                        mma_m16n8k16_f16_f16(u0_0, u0_1, a0, a1, a2, a3, b4, b5, u0_0, u0_1);",
            "                        mma_m16n8k16_f16_f16(u1_0, u1_1, e0, e1, e2, e3, b4, b5, u1_0, u1_1);",
            "                    }",
            "                    if (n_act > 24) {",
            "                        uint32_t b6 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 24][off]);",
            "                        uint32_t b7 = *reinterpret_cast<const uint32_t*>(&s_X[buf][group_id + 24][off + 8]);",
            "                        mma_m16n8k16_f16_f16(v0_0, v0_1, a0, a1, a2, a3, b6, b7, v0_0, v0_1);",
            "                        mma_m16n8k16_f16_f16(v1_0, v1_1, e0, e1, e2, e3, b6, b7, v1_0, v1_1);",
            "                    }",
            "                }",
        ])
        grouped_subs.append("\n".join(g_lines))
    grouped_subs_code = "\n".join(grouped_subs)

    grouped_i8_kernel = ""
    if is_lut:
        smem_lut_i8_decl = f"    __shared__ uint16_t s_cb_i8[{lut_sz}];"
        if lut_sz >= 128:
            lut_iters = lut_sz // 128
            smem_lut_i8_load = f"    #pragma unroll\n    for (int i = 0; i < {lut_iters}; ++i) s_cb_i8[tid + i * 128] = cb_i8_u16[tid + i * 128];"
        else:
            smem_lut_i8_load = f"    if (tid < {lut_sz}) s_cb_i8[tid] = cb_i8_u16[tid];"

        def _emit_trellis_sub_i8(prefix: str, sub: int, prev_var: str, out_prefix: str) -> List[str]:
            br_mask = (1 << B) - 1
            st_mask = spec.n_states - 1
            ch_bits = 4 * B
            ch_mask = "0xFFFFFFFFu" if ch_bits == 32 else f"{(1 << ch_bits) - 1}u"
            ch_expr = _emit_funnel_expr(prefix, B, sub * ch_bits, ch_mask)
            return [
                f"                    uint32_t {out_prefix}_ch = {ch_expr};",
                f"                    uint32_t {out_prefix}_x0 = {out_prefix}_ch & {br_mask}u;",
                f"                    uint32_t {out_prefix}_x1 = ({out_prefix}_ch >> {B}) & {br_mask}u;",
                f"                    uint32_t {out_prefix}_x2 = ({out_prefix}_ch >> {2 * B}) & {br_mask}u;",
                f"                    uint32_t {out_prefix}_x3 = ({out_prefix}_ch >> {3 * B}) & {br_mask}u;",
                f"                    uint32_t {out_prefix}0 = (uint32_t)s_cb_i8[(({prev_var} & {st_mask}u) << {B}) | {out_prefix}_x0];",
                f"                    uint32_t {out_prefix}1 = (uint32_t)s_cb_i8[(({out_prefix}_x0 & {st_mask}u) << {B}) | {out_prefix}_x1];",
                f"                    uint32_t {out_prefix}2 = (uint32_t)s_cb_i8[(({out_prefix}_x1 & {st_mask}u) << {B}) | {out_prefix}_x2];",
                f"                    uint32_t {out_prefix}3 = (uint32_t)s_cb_i8[(({out_prefix}_x2 & {st_mask}u) << {B}) | {out_prefix}_x3];",
                f"                    {prev_var} = {out_prefix}_x3;",
            ]

        i8_subs: List[str] = []
        for s in range(4):
            sub0 = 2 * s
            sub1 = 2 * s + 1
            g_lines = [
                "                {",
                f"                    int off = {(s << 5)} + (tid_g << 1);",
            ]
            g_lines.extend(_emit_trellis_sub_i8("m0w", sub0, "prev0", "p0"))
            g_lines.extend(_emit_trellis_sub_i8("m0w", sub1, "prev0", "p1"))
            g_lines.extend([
                "                    uint32_t a0 = p00 | (p02 << 16);",
                "                    uint32_t a1 = p01 | (p03 << 16);",
                "                    uint32_t a2 = p10 | (p12 << 16);",
                "                    uint32_t a3 = p11 | (p13 << 16);",
            ])
            g_lines.extend(_emit_trellis_sub_i8("m1w", sub0, "prev1", "q0"))
            g_lines.extend(_emit_trellis_sub_i8("m1w", sub1, "prev1", "q1"))
            g_lines.extend([
                "                    uint32_t e0 = q00 | (q02 << 16);",
                "                    uint32_t e1 = q01 | (q03 << 16);",
                "                    uint32_t e2 = q10 | (q12 << 16);",
                "                    uint32_t e3 = q11 | (q13 << 16);",
                "                    #define LOAD_B_I8(TOK, B0, B1) { \\",
                "                        uint32_t _x0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&s_X[buf][TOK][off])); \\",
                "                        uint32_t _x2 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&s_X[buf][TOK][off + 8])); \\",
                "                        uint32_t _x1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&s_X[buf][TOK][off + 16])); \\",
                "                        uint32_t _x3 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&s_X[buf][TOK][off + 24])); \\",
                "                        B0 = _x0 | (_x2 << 16); \\",
                "                        B1 = _x1 | (_x3 << 16); \\",
                "                    }",
                "                    uint32_t b0, b1;",
                "                    LOAD_B_I8(group_id, b0, b1);",
                "                    mma_m16n8k32_s32_s8(f0[0], f0[1], f0[2], f0[3], a0, a1, a2, a3, b0, b1, f0[0], f0[1], f0[2], f0[3]);",
                "                    mma_m16n8k32_s32_s8(f1[0], f1[1], f1[2], f1[3], e0, e1, e2, e3, b0, b1, f1[0], f1[1], f1[2], f1[3]);",
                "                    if (n_act > 8) {",
                "                        LOAD_B_I8(group_id + 8, b0, b1);",
                "                        mma_m16n8k32_s32_s8(g0[0], g0[1], g0[2], g0[3], a0, a1, a2, a3, b0, b1, g0[0], g0[1], g0[2], g0[3]);",
                "                        mma_m16n8k32_s32_s8(g1[0], g1[1], g1[2], g1[3], e0, e1, e2, e3, b0, b1, g1[0], g1[1], g1[2], g1[3]);",
                "                    }",
                "                    if (n_act > 16) {",
                "                        LOAD_B_I8(group_id + 16, b0, b1);",
                "                        mma_m16n8k32_s32_s8(h0[0], h0[1], h0[2], h0[3], a0, a1, a2, a3, b0, b1, h0[0], h0[1], h0[2], h0[3]);",
                "                        mma_m16n8k32_s32_s8(h1[0], h1[1], h1[2], h1[3], e0, e1, e2, e3, b0, b1, h1[0], h1[1], h1[2], h1[3]);",
                "                    }",
                "                    if (n_act > 24) {",
                "                        LOAD_B_I8(group_id + 24, b0, b1);",
                "                        mma_m16n8k32_s32_s8(p0[0], p0[1], p0[2], p0[3], a0, a1, a2, a3, b0, b1, p0[0], p0[1], p0[2], p0[3]);",
                "                        mma_m16n8k32_s32_s8(p1[0], p1[1], p1[2], p1[3], e0, e1, e2, e3, b0, b1, p1[0], p1[1], p1[2], p1[3]);",
                "                    }",
                "                    #undef LOAD_B_I8",
                "                }",
            ])
            i8_subs.append("\n".join(g_lines))
        grouped_i8_subs_code = "\n".join(i8_subs)

        grouped_i8_kernel = f"""
extern "C" __global__ void water_moe_{tag}_grouped_i8_bf16(
    const uint32_t* __restrict__ W_packed,
    const uint16_t* __restrict__ cb_i8_u16,
    const float* __restrict__ row_scale,
    const signed char* __restrict__ X_i8,
    const float* __restrict__ X_scale,
    float cb_scale,
    const int* __restrict__ sorted_tok_ids,
    const int* __restrict__ sorted_out_ids,
    const int* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ Y_out,
    int N, int K, int E
) {{
    int e = blockIdx.y;
    if (e >= E) return;
    int start = expert_offsets[e];
    int end = expert_offsets[e + 1];
    int count = end - start;
    if (count <= 0) return;

{smem_lut_i8_decl}
    __shared__ signed char s_X[2][32][144];
    int tid = threadIdx.x;
{smem_lut_i8_load}
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_g = lane & 3;
    int n_m32 = (N + 31) >> 5;
    int m32 = (blockIdx.x << 2) + wid;
    bool valid_warp = (m32 < n_m32);
    int n_k128 = K >> 7;
    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * {tile_stride}u;
    const uint32_t* w_base = valid_warp
        ? (W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * {tile_stride}u + lane)
        : nullptr;
    const float* rs = row_scale + (size_t)e * N;
    int m0 = m32 << 5;
    int r0 = m0 + group_id, r1 = r0 + 8;
    int r2 = m0 + 16 + group_id, r3 = r2 + 8;
    float s0 = (valid_warp && r0 < N) ? (rs[r0] * cb_scale) : 0.0f;
    float s1 = (valid_warp && r1 < N) ? (rs[r1] * cb_scale) : 0.0f;
    float s2 = (valid_warp && r2 < N) ? (rs[r2] * cb_scale) : 0.0f;
    float s3 = (valid_warp && r3 < N) ? (rs[r3] * cb_scale) : 0.0f;

    for (int t_off = 0; t_off < count; t_off += 32) {{
        int n_act = count - t_off;
        if (n_act > 32) n_act = 32;

        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {{
            int tok = idx >> 3;
            int vec = idx & 7;
            if (tok < n_act) {{
                int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                cp_async_cg_16(&s_X[0][tok][vec << 4], X_i8 + (size_t)src * K + (vec << 4));
            }} else {{
                *reinterpret_cast<uint4*>(&s_X[0][tok][vec << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }}
        }}
        cp_async_commit();

        int f0[4] = {{0, 0, 0, 0}}, f1[4] = {{0, 0, 0, 0}};
        int g0[4] = {{0, 0, 0, 0}}, g1[4] = {{0, 0, 0, 0}};
        int h0[4] = {{0, 0, 0, 0}}, h1[4] = {{0, 0, 0, 0}};
        int p0[4] = {{0, 0, 0, 0}}, p1[4] = {{0, 0, 0, 0}};

        int buf = 0;
        for (int kt = 0; kt < n_k128; ++kt) {{
            int next_buf = buf ^ 1;
            if (kt + 1 < n_k128) {{
                int col_base = (kt + 1) << 7;
                #pragma unroll
                for (int idx = tid; idx < 256; idx += 128) {{
                    int tok = idx >> 3;
                    int vec = idx & 7;
                    if (tok < n_act) {{
                        int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                        cp_async_cg_16(&s_X[next_buf][tok][vec << 4], X_i8 + (size_t)src * K + col_base + (vec << 4));
                    }} else {{
                        *reinterpret_cast<uint4*>(&s_X[next_buf][tok][vec << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }}
                }}
                cp_async_commit();
                cp_async_wait_1();
            }} else {{
                cp_async_wait_0();
            }}
            __syncthreads();

            if (valid_warp) {{
                const uint32_t* wp = w_base + (size_t)kt * {tile_stride}u;
{m0_load_grp}
{m1_load_grp}
                uint32_t prev0 = 0u, prev1 = 0u;
{grouped_i8_subs_code}
            }}
            __syncthreads();
            buf = next_buf;
        }}

        if (valid_warp) {{
            int t0 = tid_g << 1;
            #define STORE_PAIR_I8(TB, A0, A1) {{ \\
                if ((TB) < n_act) {{ \\
                    int src_r = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + (TB)] : (start + t_off + (TB)); \\
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB)] : (start + t_off + (TB)); \\
                    float sx = X_scale[src_r]; \\
                    size_t base = (size_t)out_r * N; \\
                    if (r0 < N) Y_out[base + r0] = __float2bfloat16_rn((float)(A0)[0] * sx * s0); \\
                    if (r1 < N) Y_out[base + r1] = __float2bfloat16_rn((float)(A0)[2] * sx * s1); \\
                    if (r2 < N) Y_out[base + r2] = __float2bfloat16_rn((float)(A1)[0] * sx * s2); \\
                    if (r3 < N) Y_out[base + r3] = __float2bfloat16_rn((float)(A1)[2] * sx * s3); \\
                }} \\
                if ((TB) + 1 < n_act) {{ \\
                    int src_r = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + (TB) + 1] : (start + t_off + (TB) + 1); \\
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB) + 1] : (start + t_off + (TB) + 1); \\
                    float sx = X_scale[src_r]; \\
                    size_t base = (size_t)out_r * N; \\
                    if (r0 < N) Y_out[base + r0] = __float2bfloat16_rn((float)(A0)[1] * sx * s0); \\
                    if (r1 < N) Y_out[base + r1] = __float2bfloat16_rn((float)(A0)[3] * sx * s1); \\
                    if (r2 < N) Y_out[base + r2] = __float2bfloat16_rn((float)(A1)[1] * sx * s2); \\
                    if (r3 < N) Y_out[base + r3] = __float2bfloat16_rn((float)(A1)[3] * sx * s3); \\
                }} \\
            }}
            STORE_PAIR_I8(t0,      f0, f1);
            STORE_PAIR_I8(t0 + 8,  g0, g1);
            STORE_PAIR_I8(t0 + 16, h0, h1);
            STORE_PAIR_I8(t0 + 24, p0, p1);
            #undef STORE_PAIR_I8
        }}
        __syncthreads();
    }}
}}
"""

    deq_sync = "    __syncthreads();" if is_lut else ""
    deq_prev_decl = "        uint32_t prev = 0u;" if is_lut else ""
    deq_blocks: List[str] = []
    for mt in range(2):
        d_lines = [
            f"    {{",
            f"        int r0 = m0 + {mt * 16} + gid;",
            f"        int r1 = r0 + 8;",
            f"        __half2 s0 = __float2half2_rn((r0 < M) ? (row_scale != nullptr ? row_scale[r0] : 1.0f) : 0.0f);",
            f"        __half2 s1 = __float2half2_rn((r1 < M) ? (row_scale != nullptr ? row_scale[r1] : 1.0f) : 0.0f);",
            f"        const uint32_t* wp = w_base + {mt * mtile_stride};",
            _emit_scalar_load("dw", B, "wp"),
            deq_prev_decl,
        ]
        for sub in range(8):
            d_lines.append("        {")
            if is_lut:
                d_lines.extend(_emit_trellis_sub_lines("dw", B, spec.n_states, sub, "prev", "da"))
            else:
                d_lines.extend(_emit_scalar_sub_lines("dw", B, sub, "da"))
            d_lines.append(
                f"            store_mma_quad(W_out_u32, M, K_h2, r0, r1, (kt << 6) + {(sub << 3)} + tid_g, da0, da1, da2, da3, s0, s1);"
            )
            d_lines.append("        }")
        d_lines.append("    }")
        deq_blocks.append("\n".join(d_lines))
    deq_body_code = "\n".join(deq_blocks)

    return _CUDA_PREAMBLE + f"""
template<int N_TOK, bool HAS_RES = false>
__device__ __forceinline__ void water_dense_{tag}_impl(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const half* __restrict__ X,
    float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Y_bf16,
    const float* __restrict__ row_scale,
    int M, int K, int n_act, int k_splits,
    const __nv_bfloat16* __restrict__ residual = nullptr
) {{
    __shared__ half s_X[2][N_TOK][136];
{smem_lut_decl}

    int tid = threadIdx.x;
{smem_lut_load}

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

    const uint32_t* w_ptr = valid_warp ? (W_packed + ((size_t)m32 * n_k128 + k0) * {tile_stride}u + lane) : nullptr;
    if (k0 < k1) load_x_tile<N_TOK>(s_X[0], X, K, n_act, k0 << 7, tid);

    int buf = 0;
    for (int kt = k0; kt < k1; ++kt) {{
        int next_buf = buf ^ 1;
        if (kt + 1 < k1) {{
            load_x_tile<N_TOK>(s_X[next_buf], X, K, n_act, (kt + 1) << 7, tid);
            cp_async_wait_1();
        }} else {{
            cp_async_wait_0();
        }}
        __syncthreads();

        if (valid_warp) {{
{m0_load}
{m1_load}
            w_ptr += {tile_stride};

            uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
            uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
{prev_decl}
{dense_subs_code}

            float2 h0 = __half22float2(*reinterpret_cast<__half2*>(&c0_0));
            float2 h1 = __half22float2(*reinterpret_cast<__half2*>(&c0_1));
            f0_0 += h0.x; f0_1 += h0.y; f0_2 += h1.x; f0_3 += h1.y;
            float2 h2 = __half22float2(*reinterpret_cast<__half2*>(&c1_0));
            float2 h3 = __half22float2(*reinterpret_cast<__half2*>(&c1_1));
            f1_0 += h2.x; f1_1 += h2.y; f1_2 += h3.x; f1_3 += h3.y;

            if (N_TOK == 16) {{
                float2 q0 = __half22float2(*reinterpret_cast<__half2*>(&d0_0));
                float2 q1 = __half22float2(*reinterpret_cast<__half2*>(&d0_1));
                g0_0 += q0.x; g0_1 += q0.y; g0_2 += q1.x; g0_3 += q1.y;
                float2 q2 = __half22float2(*reinterpret_cast<__half2*>(&d1_0));
                float2 q3 = __half22float2(*reinterpret_cast<__half2*>(&d1_1));
                g1_0 += q2.x; g1_1 += q2.y; g1_2 += q3.x; g1_3 += q3.y;
            }}
        }}
        __syncthreads();
        buf = next_buf;
    }}

    if (valid_warp) {{
        store_accum_bf16<N_TOK, HAS_RES>(Y_bf16, Y_f32, row_scale, M, n_act, k_splits, m32, group_id, tid_g,
            f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3,
            g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, residual);
    }}
}}

extern "C" __global__ void water_dense_{tag}_bf16_n8(
    const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb,
    const float* rs, int M, int K, int n_act, int ks
) {{
    water_dense_{tag}_impl<8, false>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, nullptr);
}}

extern "C" __global__ void water_dense_{tag}_bf16_n16(
    const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb,
    const float* rs, int M, int K, int n_act, int ks
) {{
    water_dense_{tag}_impl<16, false>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, nullptr);
}}

extern "C" __global__ void water_dense_{tag}_bf16_n8_res(
    const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb,
    const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res
) {{
    water_dense_{tag}_impl<8, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, res);
}}

extern "C" __global__ void water_dense_{tag}_bf16_n16_res(
    const uint32_t* W, const uint32_t* C, const half* X, float* Yf, __nv_bfloat16* Yb,
    const float* rs, int M, int K, int n_act, int ks, const __nv_bfloat16* res
) {{
    water_dense_{tag}_impl<16, true>(W, C, X, Yf, Yb, rs, M, K, n_act, ks, res);
}}

extern "C" __global__ void water_dequant_{tag}_fp16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    uint32_t* __restrict__ W_out_u32,
    int M, int K
) {{
{smem_lut_decl}
    int tid = threadIdx.x;
{smem_lut_load}
{deq_sync}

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

    const uint32_t* w_base = W_packed + (size_t)tile_id * {tile_stride}u + lane;
{deq_body_code}
}}

extern "C" __global__ void water_moe_{tag}_bf16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ X_h2,
    const int* __restrict__ expert_ids,
    const int* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ Y_out,
    int n_pairs, int N, int K
) {{
{smem_lut_decl}
    __shared__ uint32_t s_X[2][64];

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

{smem_lut_load}
    if (n_k128 > 0 && tid < 16) {{
        cp_async_cg_16(&s_X[0][tid << 2], x_row + (tid << 2));
    }}
    cp_async_commit();

    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid_g = lane & 3;
    int m32 = (m_blk << 2) + wid;
    int m0 = m32 << 5;
    bool valid_warp = (m32 < n_m32);

    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * {tile_stride}u;
    const uint32_t* w_base = valid_warp
        ? (W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * {tile_stride}u + lane)
        : nullptr;

    float acc0_0 = 0.0f, acc1_0 = 0.0f;
    float acc0_1 = 0.0f, acc1_1 = 0.0f;

    int buf = 0;
    for (int kt = 0; kt < n_k128; ++kt) {{
        int next_buf = buf ^ 1;
        if (kt + 1 < n_k128) {{
            if (tid < 16) {{
                cp_async_cg_16(&s_X[next_buf][tid << 2], x_row + ((kt + 1) << 6) + (tid << 2));
            }}
            cp_async_commit();
            cp_async_wait_1();
        }} else {{
            cp_async_wait_0();
        }}
        __syncthreads();
        if (valid_warp) {{
            const uint32_t* sx_tile = s_X[buf];
            const uint32_t* w_ptr = w_base + (size_t)kt * {tile_stride}u;
{moe_body_code}
        }}
        __syncthreads();
        buf = next_buf;
    }}
    if (!valid_warp) return;

    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {{
        acc0_0 += __shfl_xor_sync(0xffffffffu, acc0_0, off);
        acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, off);
        acc0_1 += __shfl_xor_sync(0xffffffffu, acc0_1, off);
        acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, off);
    }}
    if (tid_g == 0) {{
        const float* rs = row_scale + (size_t)e * N;
        __nv_bfloat16* y_row = Y_out + (size_t)p * N;
        int r0 = m0 + gid, r1 = r0 + 8;
        int r2 = m0 + 16 + gid, r3 = r2 + 8;
        if (r0 < N) y_row[r0] = __float2bfloat16(acc0_0 * rs[r0]);
        if (r1 < N) y_row[r1] = __float2bfloat16(acc1_0 * rs[r1]);
        if (r2 < N) y_row[r2] = __float2bfloat16(acc0_1 * rs[r2]);
        if (r3 < N) y_row[r3] = __float2bfloat16(acc1_1 * rs[r3]);
    }}
}}

extern "C" __global__ void water_moe_{tag}_grouped_tc_bf16(
    const uint32_t* __restrict__ W_packed,
    const uint32_t* __restrict__ cb_u32,
    const float* __restrict__ row_scale,
    const half* __restrict__ X_h,
    const int* __restrict__ sorted_tok_ids,
    const int* __restrict__ sorted_out_ids,
    const int* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ Y_out,
    int N, int K, int E
) {{
    int e = blockIdx.y;
    if (e >= E) return;
    int start = expert_offsets[e];
    int end = expert_offsets[e + 1];
    int count = end - start;
    if (count <= 0) return;

{smem_lut_decl}
    __shared__ half s_X[2][32][136];
    int tid = threadIdx.x;
{smem_lut_load}
{deq_sync}

    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_g = lane & 3;
    int n_m32 = (N + 31) >> 5;
    int m32 = (blockIdx.x << 2) + wid;
    bool valid_warp = (m32 < n_m32);
    int n_k128 = K >> 7;
    size_t expert_stride = (size_t)n_m32 * (size_t)n_k128 * {tile_stride}u;
    const uint32_t* w_base = valid_warp
        ? (W_packed + (size_t)e * expert_stride + (size_t)m32 * (size_t)n_k128 * {tile_stride}u + lane)
        : nullptr;
    const float* rs = row_scale + (size_t)e * N;
    int m0 = m32 << 5;
    int r0 = m0 + group_id, r1 = r0 + 8;
    int r2 = m0 + 16 + group_id, r3 = r2 + 8;
    float s0 = (valid_warp && r0 < N) ? rs[r0] : 0.0f;
    float s1 = (valid_warp && r1 < N) ? rs[r1] : 0.0f;
    float s2 = (valid_warp && r2 < N) ? rs[r2] : 0.0f;
    float s3 = (valid_warp && r3 < N) ? rs[r3] : 0.0f;

    for (int t_off = 0; t_off < count; t_off += 32) {{
        int n_act = count - t_off;
        if (n_act > 32) n_act = 32;

        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {{
            int tok = idx >> 4;
            int vec = idx & 15;
            if (tok < n_act) {{
                int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                cp_async_cg_16(&s_X[0][tok][vec << 3], X_h + (size_t)src * K + (vec << 3));
            }} else {{
                *reinterpret_cast<uint4*>(&s_X[0][tok][vec << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }}
        }}
        cp_async_commit();

        float f0[4] = {{0.f, 0.f, 0.f, 0.f}}, f1[4] = {{0.f, 0.f, 0.f, 0.f}};
        float g0[4] = {{0.f, 0.f, 0.f, 0.f}}, g1[4] = {{0.f, 0.f, 0.f, 0.f}};
        float h0[4] = {{0.f, 0.f, 0.f, 0.f}}, h1[4] = {{0.f, 0.f, 0.f, 0.f}};
        float p0[4] = {{0.f, 0.f, 0.f, 0.f}}, p1[4] = {{0.f, 0.f, 0.f, 0.f}};

        int buf = 0;
        for (int kt = 0; kt < n_k128; ++kt) {{
            int next_buf = buf ^ 1;
            if (kt + 1 < n_k128) {{
                int col_base = (kt + 1) << 7;
                #pragma unroll
                for (int idx = tid; idx < 512; idx += 128) {{
                    int tok = idx >> 4;
                    int vec = idx & 15;
                    if (tok < n_act) {{
                        int src = (sorted_tok_ids != nullptr) ? sorted_tok_ids[start + t_off + tok] : (start + t_off + tok);
                        cp_async_cg_16(&s_X[next_buf][tok][vec << 3], X_h + (size_t)src * K + col_base + (vec << 3));
                    }} else {{
                        *reinterpret_cast<uint4*>(&s_X[next_buf][tok][vec << 3]) = make_uint4(0u, 0u, 0u, 0u);
                    }}
                }}
                cp_async_commit();
                cp_async_wait_1();
            }} else {{
                cp_async_wait_0();
            }}
            __syncthreads();

            if (valid_warp) {{
                const uint32_t* wp = w_base + (size_t)kt * {tile_stride}u;
{m0_load_grp}
{m1_load_grp}
                uint32_t c0_0 = 0u, c0_1 = 0u, c1_0 = 0u, c1_1 = 0u;
                uint32_t d0_0 = 0u, d0_1 = 0u, d1_0 = 0u, d1_1 = 0u;
                uint32_t u0_0 = 0u, u0_1 = 0u, u1_0 = 0u, u1_1 = 0u;
                uint32_t v0_0 = 0u, v0_1 = 0u, v1_0 = 0u, v1_1 = 0u;
{prev_decl}
{grouped_subs_code}

                #define FLUSH_H2(C0, C1, D0, D1, A0, A1) {{ \\
                    float2 _a = __half22float2(*reinterpret_cast<const __half2*>(&(C0))); \\
                    float2 _b = __half22float2(*reinterpret_cast<const __half2*>(&(C1))); \\
                    float2 _c = __half22float2(*reinterpret_cast<const __half2*>(&(D0))); \\
                    float2 _d = __half22float2(*reinterpret_cast<const __half2*>(&(D1))); \\
                    (A0)[0] += _a.x; (A0)[1] += _a.y; (A0)[2] += _b.x; (A0)[3] += _b.y; \\
                    (A1)[0] += _c.x; (A1)[1] += _c.y; (A1)[2] += _d.x; (A1)[3] += _d.y; \\
                }}
                FLUSH_H2(c0_0, c0_1, c1_0, c1_1, f0, f1);
                if (n_act > 8)  FLUSH_H2(d0_0, d0_1, d1_0, d1_1, g0, g1);
                if (n_act > 16) FLUSH_H2(u0_0, u0_1, u1_0, u1_1, h0, h1);
                if (n_act > 24) FLUSH_H2(v0_0, v0_1, v1_0, v1_1, p0, p1);
                #undef FLUSH_H2
            }}
            __syncthreads();
            buf = next_buf;
        }}

        if (valid_warp) {{
            int t0 = tid_g << 1;
            #define STORE_PAIR(TB, A0, A1) {{ \\
                if ((TB) < n_act) {{ \\
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB)] : (start + t_off + (TB)); \\
                    size_t base = (size_t)out_r * N; \\
                    if (r0 < N) Y_out[base + r0] = __float2bfloat16_rn((A0)[0] * s0); \\
                    if (r1 < N) Y_out[base + r1] = __float2bfloat16_rn((A0)[2] * s1); \\
                    if (r2 < N) Y_out[base + r2] = __float2bfloat16_rn((A1)[0] * s2); \\
                    if (r3 < N) Y_out[base + r3] = __float2bfloat16_rn((A1)[2] * s3); \\
                }} \\
                if ((TB) + 1 < n_act) {{ \\
                    int out_r = (sorted_out_ids != nullptr) ? sorted_out_ids[start + t_off + (TB) + 1] : (start + t_off + (TB) + 1); \\
                    size_t base = (size_t)out_r * N; \\
                    if (r0 < N) Y_out[base + r0] = __float2bfloat16_rn((A0)[1] * s0); \\
                    if (r1 < N) Y_out[base + r1] = __float2bfloat16_rn((A0)[3] * s1); \\
                    if (r2 < N) Y_out[base + r2] = __float2bfloat16_rn((A1)[1] * s2); \\
                    if (r3 < N) Y_out[base + r3] = __float2bfloat16_rn((A1)[3] * s3); \\
                }} \\
            }}
            STORE_PAIR(t0,      f0, f1);
            STORE_PAIR(t0 + 8,  g0, g1);
            STORE_PAIR(t0 + 16, h0, h1);
            STORE_PAIR(t0 + 24, p0, p1);
            #undef STORE_PAIR
        }}
        __syncthreads();
    }}
}}
{grouped_i8_kernel}
"""


def _find_cuda_include() -> str:
    import glob
    import sys

    cands: List[str] = []
    for sp in sys.path:
        if not sp or not os.path.isdir(sp):
            continue
        cands.extend(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "include")), reverse=True))
        cands.append(os.path.join(sp, "triton", "backends", "nvidia", "include"))
    cands.extend(("/opt/cuda/include", "/usr/local/cuda/include", "/usr/include"))
    for cand in cands:
        if os.path.isfile(os.path.join(cand, "cuda_fp16.h")):
            return cand
    return "/opt/cuda/include"


def compile_rate_module(rate: float, device: Optional[torch.device] = None):
    """Compile (or load from disk cache) the NVRTC module for `rate`."""
    spec = CODEC_SPECS[rate]
    dev = device or torch.device("cuda")
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"sm_{major}{minor}"
    src = synthesize_rate_cuda(rate)
    key = hashlib.sha1(f"{arch}|{src}".encode("utf-8")).hexdigest()[:16]

    if key in _MOD_CACHE:
        return _MOD_CACHE[key], key

    _KERNEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ptx_path = _KERNEL_CACHE_DIR / f"water_{spec.tag}_{arch}_{key}.ptx"

    if ptx_path.is_file():
        ptx_bytes = ptx_path.read_bytes()
    else:
        inc = _find_cuda_include()
        err, prog = nvrtc.nvrtcCreateProgram(src.encode("utf-8"), f"water_{spec.tag}.cu".encode("utf-8"), 0, [], [])
        assert err == nvrtc.nvrtcResult.NVRTC_SUCCESS
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--use_fast_math",
            f"-I{inc}".encode("utf-8"),
        ]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(f"NVRTC compile error for rate={rate}:\n{buf.decode('utf-8', errors='replace')}")
        _, sz = nvrtc.nvrtcGetPTXSize(prog)
        ptx = bytearray(sz)
        nvrtc.nvrtcGetPTX(prog, ptx)
        nvrtc.nvrtcDestroyProgram(prog)
        ptx_bytes = bytes(ptx)
        try:
            ptx_path.write_bytes(ptx_bytes)
        except OSError:
            pass

    torch.empty(1, device=dev)
    err, mod = driver.cuModuleLoadData(ptx_bytes)
    assert err == driver.CUresult.CUDA_SUCCESS, f"cuModuleLoadData failed: {err}"
    _MOD_CACHE[key] = mod
    return mod, key


def get_synthesized_fn(rate: float, fn_name: str, device: Optional[torch.device] = None):
    mod, key = compile_rate_module(rate, device=device)
    ck = (key, fn_name)
    if ck not in _FN_CACHE:
        err, fn = driver.cuModuleGetFunction(mod, fn_name.encode("utf-8"))
        assert err == driver.CUresult.CUDA_SUCCESS, f"cuModuleGetFunction({fn_name}) failed: {err}"
        _FN_CACHE[ck] = fn
    return _FN_CACHE[ck]


def get_moe_grouped_prefill_fn(rate: float, device: Optional[torch.device] = None):
    """Return the compiled grouped zero-materialization Tensor Core MoE prefill kernel for `rate`."""
    spec = CODEC_SPECS[float(rate)]
    return get_synthesized_fn(float(rate), f"water_moe_{spec.tag}_grouped_tc_bf16", device=device)


def quantize_codebook_i8(cb_u32: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Pre-quantize a packed half2 Trellis2D codebook (uint32) to packed int8x2 (uint16) + scale."""
    cb_f32 = cb_u32.view(torch.float16).to(torch.float32)
    max_abs = float(cb_f32.abs().max().item())
    cb_scale = max(max_abs / 127.0, 1e-12)
    cb_i8 = torch.clamp(torch.round(cb_f32 / cb_scale), -127, 127).to(torch.int8).contiguous()
    return cb_i8.view(torch.uint16), cb_scale


def get_moe_grouped_prefill_i8_fn(rate: float, device: Optional[torch.device] = None):
    """Return the compiled INT8 Tensor Core (m16n8k32) grouped MoE prefill kernel for `rate`."""
    spec = CODEC_SPECS[float(rate)]
    return get_synthesized_fn(float(rate), f"water_moe_{spec.tag}_grouped_i8_bf16", device=device)

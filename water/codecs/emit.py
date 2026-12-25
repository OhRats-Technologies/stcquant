"""Hardware-neutral half of the Water kernel codegen: codec ladder, pack layout and bit-stream emission.

Everything here is true of the packed bytes, not of a GPU. The emitters return C statements over
`uint32_t` locals that are valid in CUDA C++ and in Metal Shading Language; a target supplies
`funnel_extract`, `unpack_scalar_pair_h2`, a codebook array `s_cb` and its own inner loop, tile
shapes, matrix instructions and launch code (`water/targets/`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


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
# Trellis2D 2.0..4.0 values are measured from water/codecs/trellis2d.py;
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

# All rates wired end-to-end in water/codecs/trellis2d.py + scripts/pack/pack_trellis2d.py
PACKABLE_DENSE_RATES: Tuple[float, ...] = ALL_DENSE_RATES
PACKABLE_MOE_RATES: Tuple[float, ...] = ALL_MOE_RATES

# Optimal clip range c_b (in units of sigma) for b-bit symmetric signed RHT quantization on N(0,1)
SCALAR_CLIP_SIGMA: Dict[int, float] = {
    5: 2.90,
    6: 3.28,
    8: 3.92,
}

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
# Pack Layout Contract
# ---------------------------------------------------------------------------
# Lane order of every pack: lane `l` of a 16 x 128 tile owns the A-fragment of `mma.m16n8k16`. With
# gid = l >> 2 and t = l & 3, step `4 * sub + ia` holds the weight pair at
#   ia 0: (gid, 8 sub + t)   ia 1: (gid + 8, 8 sub + t)
#   ia 2: (gid, 8 sub + t + 4)   ia 3: (gid + 8, 8 sub + t + 4)
# with columns counted in pairs. The trellis chain runs along the steps, so another order would need
# a new encode; targets consume this one.
LANE_LAYOUT = "m16n8k16_a"


def packed_word_offset(rate: float, word: int, lane: str) -> str:
    """C expression for the offset of `word` of `lane` inside one 16 x 128 half tile.

    Rates 2.0 and 4.0 keep the `uint4` per lane order of `kernels/trellis2d.cu`; 4.0 also splits the
    32 x 128 tile into two halves of the chain, each holding both 16-row half tiles.
    """
    if rate in (2.0, 4.0):
        return f"{(word >> 2) * 256} + (({lane}) << 2) + {word & 3}"
    return f"{word * 32} + ({lane})"


def half_tile_stride(rate: float) -> int:
    """Words between the two 16-row half tiles of a 32 x 128 tile."""
    return 128 if rate in (2.0, 4.0) else CODEC_SPECS[rate].bits_per_pair * 32



# ---------------------------------------------------------------------------
# Bit-Stream Emission (shared by every target)
# ---------------------------------------------------------------------------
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

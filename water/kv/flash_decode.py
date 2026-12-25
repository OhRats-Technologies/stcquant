"""Custom Split-K GQA FlashDecoding Triton kernels for Water (BF16 full/ring + fused K4V2 packed KV).

Design goals:
- Zero dense (L, M_SEQ) attention mask tensors.
- 100% CUDA-Graph capturable with a single static graph across all sequence lengths (0..max_seq_len),
  reading dynamic `pos0` / `n_blocks` / `sealed_end` from 1-element GPU int32 scalars.
- Packs GQA query heads (rep=16 on Muse-Glimmer) into the M dimension of Tensor Core `tl.dot`
  so each K/V block is loaded once per KV head and reused across all 16 query heads.
- Native sliding-window modulo ring indexing (`slot = pos % ring_cap`) and native 16x16 TREE16
  ancestor masking in registers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

from water.planning.kv_math import BLOCK_B, RING_CAP, SINK


# ---------------------------------------------------------------------------
# 1. BF16 Split-K GQA FlashDecode (Full Attention + Sliding-Window Ring)
# ---------------------------------------------------------------------------
# Where the positions start in memory follows from the prompt, and must not decide which kernel is compiled.
@triton.jit(do_not_specialize_on_alignment=["POS0_PTR", "Q_POS_PTR"])
def _flash_decode_bf16_splitk(
    Q,          # (H_q, L, D) BF16
    K_CACHE,    # (H_kv, CAP, D) BF16
    V_CACHE,    # (H_kv, CAP, D) BF16
    POS0_PTR,   # (1,) int32: number of past tokens [0, pos0)
    Q_POS_PTR,  # (L,) int32: absolute position of each query token
    TREE_MASK,  # (L, L) int8/bool: tree_mask[l, j] == 1 iff query l attends to block token j
    MID_O,      # (H_q, L, NUM_SPLITS, D) FP32, unused with one split
    MID_LSE,    # (H_q, L, NUM_SPLITS) FP32, unused with one split
    OUT,        # (H_q, L, D) BF16, written with one split
    sm_scale,
    stride_qh, stride_ql, stride_qd,
    stride_kh, stride_kt, stride_kd,
    stride_vh, stride_vt, stride_vd,
    stride_moh, stride_mol, stride_mos, stride_mod,
    stride_mlh, stride_mll, stride_mls,
    stride_oh, stride_ol, stride_od,
    CAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,  # 0 for full attention, >0 for sliding window
    IS_RING: tl.constexpr,
    CAUSAL: tl.constexpr,          # query l sits at pos0 + l and sees nothing after itself; TREE_MASK is unused
    BLK_BASE: tl.constexpr,
    H_KV: tl.constexpr,
    G: tl.constexpr,               # H_q // H_kv (16 for Muse)
    L_Q,                           # query tokens: 1 to decode, 16 to verify a tree, a chunk of a prompt
    Q_TOKENS_PER_CTA: tl.constexpr,# 4 tokens * 16 heads = 64 rows per CTA
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,         # 64 KV tokens per tile
    HEAD_DIM: tl.constexpr,        # 128
):
    # Grid: (H_kv * (L_Q // Q_TOKENS_PER_CTA), NUM_SPLITS)
    pid_q = tl.program_id(0)
    split_id = tl.program_id(1)

    n_q_groups = L_Q // Q_TOKENS_PER_CTA
    h_kv = pid_q // n_q_groups
    q_grp = pid_q - h_kv * n_q_groups
    l_base = q_grp * Q_TOKENS_PER_CTA

    pos0 = tl.load(POS0_PTR).to(tl.int32)
    # Determine active KV range [kv_lo, kv_hi) across this split
    # Total tokens = pos0 (past) + L_Q (current block/tree)
    total_len = pos0 + L_Q
    if CAUSAL:
        total_len = pos0 + l_base + Q_TOKENS_PER_CTA  # later keys are masked for every query of this block
    if CAUSAL and SLIDING_WINDOW > 0:
        kv_lo = tl.maximum(0, pos0 + l_base + 1 - SLIDING_WINDOW)
    elif SLIDING_WINDOW > 0:
        # Earliest token needed by any query in [l_base, l_base + Q_TOKENS_PER_CTA)
        # Conservatively start at max(0, pos0 - SLIDING_WINDOW)
        kv_lo = tl.maximum(0, pos0 - SLIDING_WINDOW)
    else:
        kv_lo = 0

    span = total_len - kv_lo
    per_split = (span + NUM_SPLITS - 1) // NUM_SPLITS
    # Align split boundaries to BLOCK_N for clean memory coalescing
    per_split = ((per_split + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    s_start = kv_lo + split_id * per_split
    s_end = tl.minimum(total_len, s_start + per_split)

    # Row indices: M = Q_TOKENS_PER_CTA * G
    M: tl.constexpr = Q_TOKENS_PER_CTA * G
    m_idx = tl.arange(0, M)
    l_off = m_idx // G              # 0..Q_TOKENS_PER_CTA-1
    g_off = m_idx - l_off * G       # 0..G-1
    l_abs = l_base + l_off          # 0..L_Q-1
    h_abs = h_kv * G + g_off        # 0..H_q-1
    d_idx = tl.arange(0, HEAD_DIM)

    # Early exit if this split has no tokens. A single split always has some.
    if NUM_SPLITS > 1 and s_start >= s_end:
        ml_ptrs = MID_LSE + h_abs * stride_mlh + l_abs * stride_mll + split_id * stride_mls
        tl.store(ml_ptrs, tl.full((M,), float("-inf"), tl.float32))
        mo_ptrs = MID_O + h_abs[:, None] * stride_moh + l_abs[:, None] * stride_mol + split_id * stride_mos + d_idx[None, :] * stride_mod
        tl.store(mo_ptrs, tl.zeros((M, HEAD_DIM), tl.float32))
        return

    # Load Q tile: (M, HEAD_DIM) BF16
    q_ptrs = Q + h_abs[:, None] * stride_qh + l_abs[:, None] * stride_ql + d_idx[None, :] * stride_qd
    q = tl.load(q_ptrs)
    q_pos = tl.load(Q_POS_PTR + l_abs).to(tl.int32)  # (M,)

    m_i = tl.full((M,), float("-inf"), tl.float32)
    l_i = tl.zeros((M,), tl.float32)
    acc = tl.zeros((M, HEAD_DIM), tl.float32)

    qk_scale = sm_scale * 1.4426950408889634  # sm_scale / ln(2) for exp2

    k_base = K_CACHE + h_kv * stride_kh
    v_base = V_CACHE + h_kv * stride_vh
    n_idx = tl.arange(0, BLOCK_N)

    for start_n in range(s_start, s_end, BLOCK_N):
        k_pos = start_n + n_idx  # (BLOCK_N,)
        in_range = k_pos < s_end
        if IS_RING:
            slots = k_pos % CAP
        elif BLK_BASE > 0:
            slots = tl.where(k_pos < pos0, k_pos, BLK_BASE + (k_pos - pos0))
        else:
            slots = k_pos
        safe_slots = tl.where(in_range, slots, 0)

        k_ptrs = k_base + safe_slots[:, None] * stride_kt + d_idx[None, :] * stride_kd
        v_ptrs = v_base + safe_slots[:, None] * stride_vt + d_idx[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=in_range[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=in_range[:, None], other=0.0)

        # (M, HEAD_DIM) @ (HEAD_DIM, BLOCK_N) -> (M, BLOCK_N)
        qk = tl.dot(q, tl.trans(k)) * qk_scale

        # Masking:
        # 1. Past tokens: k_pos < pos0 -> valid iff in_range (and within sliding window if SLIDING_WINDOW > 0)
        # 2. Block/tree tokens: k_pos >= pos0 -> valid iff TREE_MASK[l_abs, k_pos - pos0] != 0
        is_past = k_pos[None, :] < pos0
        if SLIDING_WINDOW > 0:
            past_ok = is_past & (k_pos[None, :] > (q_pos[:, None] - SLIDING_WINDOW))
        else:
            past_ok = is_past

        # Check if this tile overlaps the current block [pos0, pos0 + L_Q)
        if CAUSAL:
            valid = in_range[None, :] & (k_pos[None, :] <= q_pos[:, None])
            if SLIDING_WINDOW > 0:
                valid = valid & (k_pos[None, :] > (q_pos[:, None] - SLIDING_WINDOW))
        elif start_n + BLOCK_N > pos0:
            blk_j = tl.minimum(tl.maximum(k_pos - pos0, 0), L_Q - 1)
            tm = tl.load(TREE_MASK + l_abs[:, None] * L_Q + blk_j[None, :]) != 0
            valid = in_range[None, :] & tl.where(is_past, past_ok, tm)
        else:
            valid = tl.broadcast_to(in_range[None, :] & past_ok, (M, BLOCK_N))

        qk = tl.where(valid, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(m_new[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - m_new[:, None]))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    # Normalize and write partial output + log2-sum-exp
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    acc = acc * inv_l[:, None]
    if NUM_SPLITS == 1:
        out_ptrs = OUT + h_abs[:, None] * stride_oh + l_abs[:, None] * stride_ol + d_idx[None, :] * stride_od
        tl.store(out_ptrs, acc.to(tl.bfloat16))
    else:
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float("-inf"))
        ml_ptrs = MID_LSE + h_abs * stride_mlh + l_abs * stride_mll + split_id * stride_mls
        tl.store(ml_ptrs, lse)
        mo_ptrs = MID_O + h_abs[:, None] * stride_moh + l_abs[:, None] * stride_mol + split_id * stride_mos + d_idx[None, :] * stride_mod
        tl.store(mo_ptrs, acc)


@triton.jit
def _flash_decode_reduce(
    MID_O,      # (H_q, L, NUM_SPLITS, D) FP32
    MID_LSE,    # (H_q, L, NUM_SPLITS) FP32
    OUT,        # (H_q, L, D) BF16
    stride_moh, stride_mol, stride_mos, stride_mod,
    stride_mlh, stride_mll, stride_mls,
    stride_oh, stride_ol, stride_od,
    L_Q,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    h = pid // L_Q
    l = pid - h * L_Q

    s_idx = tl.arange(0, NUM_SPLITS)
    d_idx = tl.arange(0, HEAD_DIM)

    lse = tl.load(MID_LSE + h * stride_mlh + l * stride_mll + s_idx * stride_mls)
    m_max = tl.max(lse, axis=0)
    w = tl.where(m_max == float("-inf"), 0.0, tl.math.exp2(lse - m_max))
    w_sum = tl.sum(w, axis=0)
    w = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    mo_ptrs = MID_O + h * stride_moh + l * stride_mol + s_idx[:, None] * stride_mos + d_idx[None, :] * stride_mod
    mo = tl.load(mo_ptrs)  # (NUM_SPLITS, HEAD_DIM)
    out = tl.sum(mo * w[:, None], axis=0)

    out_ptrs = OUT + h * stride_oh + l * stride_ol + d_idx * stride_od
    tl.store(out_ptrs, out.to(tl.bfloat16))


# Static scratch pool keyed by (device, H_q, L_Q, NUM_SPLITS, D) so CUDA graphs reuse fixed addresses.
# Prompt chunks can have any length and are not captured, so theirs is not kept.
_SCRATCH_MAX_TOKENS = 16
_FLASH_SCRATCH: Dict[Tuple[str, int, int, int, int, bool], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = {}


def _get_flash_scratch(device: torch.device, H_q: int, L_Q: int, num_splits: int, D: int, with_out: bool = True):
    key = (str(device), H_q, L_Q, num_splits, D, with_out)
    hit = _FLASH_SCRATCH.get(key)
    if hit is not None:
        return hit
    mid_o = torch.empty((H_q, L_Q, num_splits, D), device=device, dtype=torch.float32)
    mid_lse = torch.empty((H_q, L_Q, num_splits), device=device, dtype=torch.float32)
    out = torch.empty((1, H_q, L_Q, D), device=device, dtype=torch.bfloat16) if with_out else None
    if L_Q <= _SCRATCH_MAX_TOKENS:
        _FLASH_SCRATCH[key] = (mid_o, mid_lse, out)
    return mid_o, mid_lse, out


@torch.no_grad()
def flash_decode_bf16(
    q: torch.Tensor,            # (1, H_q, L, D) BF16
    k_cache: torch.Tensor,      # (1, H_kv, CAP, D) BF16
    v_cache: torch.Tensor,      # (1, H_kv, CAP, D) BF16
    pos0_t: torch.Tensor,       # (1,) int32 on GPU
    q_pos_t: torch.Tensor,      # (L,) int32 on GPU
    tree_mask_u8: Optional[torch.Tensor],  # (L, L) uint8/bool on GPU; None for consecutive causal tokens
    scale: float,
    sliding_window: int = 0,
    is_ring: bool = False,
    num_splits: int = 16,
    blk_base: int = 0,
    q_per_cta: int = 1,
    out: Optional[torch.Tensor] = None,
    block_n: int = 64,
) -> torch.Tensor:
    """Split-K GQA FlashDecoding over BF16 full or modulo-ring KV cache (CUDA-Graph safe).

    `q_per_cta` query tokens share one pass over the keys; it must divide L. `out` `(1, H_q, L, D)`, a view in
    any layout, receives the result; without it the result is a scratch tensor that the next call overwrites.
    Without a mask the tokens are causal at consecutive positions, and each block of queries reads only the
    keys it can see. `block_n` keys form one tile. Kernels are compiled per tile and split, not per length.
    """
    _, H_q, L_Q, D = q.shape
    H_kv = k_cache.shape[1]
    CAP = k_cache.shape[2]
    G = H_q // H_kv
    causal = tree_mask_u8 is None
    if L_Q % q_per_cta:
        raise ValueError(f"q_per_cta={q_per_cta} does not divide the {L_Q} query tokens")
    # One split writes the result itself. A token count of 1 then gives it a small buffer it never touches.
    mid_o, mid_lse, scratch_out = _get_flash_scratch(q.device, H_q, L_Q if num_splits > 1 else 1, num_splits, D, with_out=num_splits > 1 and out is None)
    if out is None:
        out = scratch_out if scratch_out is not None else torch.empty_like(q, memory_format=torch.contiguous_format)

    q3 = q[0]
    k3 = k_cache[0]
    v3 = v_cache[0]
    out3 = out[0]

    grid1 = (H_kv * (L_Q // q_per_cta), num_splits)
    _flash_decode_bf16_splitk[grid1](
        q3, k3, v3,
        pos0_t, q_pos_t, q_pos_t if causal else tree_mask_u8,
        mid_o, mid_lse, out3,
        scale,
        q3.stride(0), q3.stride(1), q3.stride(2),
        k3.stride(0), k3.stride(1), k3.stride(2),
        v3.stride(0), v3.stride(1), v3.stride(2),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out3.stride(0), out3.stride(1), out3.stride(2),
        CAP=CAP if is_ring else 0,
        SLIDING_WINDOW=sliding_window,
        IS_RING=is_ring,
        CAUSAL=causal,
        BLK_BASE=blk_base,
        H_KV=H_kv,
        G=G,
        L_Q=L_Q,
        Q_TOKENS_PER_CTA=q_per_cta,
        NUM_SPLITS=num_splits,
        BLOCK_N=block_n,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=2,
    )

    if num_splits == 1:
        return out
    grid2 = (H_q * L_Q,)
    _flash_decode_reduce[grid2](
        mid_o, mid_lse, out3,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out3.stride(0), out3.stride(1), out3.stride(2),
        L_Q=L_Q,
        NUM_SPLITS=num_splits,
        HEAD_DIM=D,
        num_warps=4,
    )
    return out


_TILE_ROWS = 128  # query rows of one block: the fastest of 16, 32, 64 and 128 on a 2048-token chunk
_TILE_VALUES = 128 * 128  # rows times head size: a block of 128 rows of 256 does not fit shared memory
_TILE_KEYS = 32
_MAX_SPLITS = 16  # parts of the key range the reduction can join
_WHOLE_TOKENS = 16  # a chunk is cut at a multiple of this, so that only its last few tokens need small blocks


def block_splits(device: torch.device, kv_heads: int, n: int, windowed: bool) -> int:
    """Parts of the key range for a drafted block of `n` tokens, where each query token has its own blocks."""
    want = (2.5 if windowed else 5.0) * torch.cuda.get_device_properties(device).multi_processor_count / max(1, kv_heads * n)
    splits = 4
    while splits < 32 and splits < want:
        splits *= 2
    return splits


def attention_tile(heads: int, kv_heads: int, head_dim: int, n: int, processors: int) -> Tuple[int, int]:
    """How attention over `n` tokens is cut: query tokens per block, and parts of the key range per block.

    The parts are the power of two that comes closest to one block per processor.
    """
    per_block = max(1, min(_TILE_ROWS, _TILE_VALUES // head_dim) * kv_heads // heads)
    while n % per_block:
        per_block //= 2
    want = min(_MAX_SPLITS, max(1, processors * per_block // (kv_heads * n)))
    return per_block, 1 << (want.bit_length() - 1)


def attention_lengths(heads: int, kv_heads: int, head_dim: int, largest: int) -> List[int]:
    """Token counts up to `largest` that together use every kernel `causal_attention` compiles for such heads.

    A runner puts one prompt of each through its layers at the start, so that no request waits for a compiler.
    """
    processors = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    lengths = {}
    for n in (*range(1, _WHOLE_TOKENS), *range(_WHOLE_TOKENS, largest + 1, _WHOLE_TOKENS)):
        per_block, splits = attention_tile(heads, kv_heads, head_dim, n, processors)
        # Triton also compiles apart for arguments that are 1 or a multiple of 16.
        lengths[(per_block, splits, n == 1, n % 16 == 0, n * splits % 16 == 0)] = n
    return sorted(n for n in lengths.values() if n <= largest)


@torch.no_grad()
def causal_attention(
    q: torch.Tensor,          # (1, H_q, L, D) BF16
    k_cache: torch.Tensor,    # (1, H_kv, CAP, D) BF16, any strides
    v_cache: torch.Tensor,
    positions: torch.Tensor,  # (L,) int32 on the GPU, consecutive
    scale: float,
    sliding_window: int = 0,
    is_ring: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attention of consecutive tokens over the cached rows up to themselves, on every family's prompts and steps."""
    if q.shape[0] != 1:
        raise ValueError(f"attention takes one sequence, not {q.shape[0]}")
    n = q.shape[2]
    if n > _WHOLE_TOKENS and n % _WHOLE_TOKENS:
        if out is None:
            out = torch.empty((1, q.shape[1], n, q.shape[3]), device=q.device, dtype=q.dtype)
        cut = n - n % _WHOLE_TOKENS
        for part in (slice(0, cut), slice(cut, n)):
            causal_attention(
                q[:, :, part], k_cache, v_cache, positions[part], scale, sliding_window=sliding_window, is_ring=is_ring, out=out[:, :, part]
            )
        return out
    per_block, splits = attention_tile(q.shape[1], k_cache.shape[1], q.shape[3], n, torch.cuda.get_device_properties(q.device).multi_processor_count)
    if out is None:
        out = torch.empty((1, q.shape[1], n, q.shape[3]), device=q.device, dtype=q.dtype)
    return flash_decode_bf16(
        q, k_cache, v_cache, positions[:1], positions, None, scale, sliding_window=sliding_window, is_ring=is_ring,
        num_splits=splits, q_per_cta=per_block, out=out, block_n=64 if per_block == 1 else _TILE_KEYS,
    )


# ---------------------------------------------------------------------------
# 2. Pre-Rotated, Shared-Block Fused Water Packed-KV Split-K FlashDecoding
#    - Pre-rotates Q by C_kj^T / C_kbms^T outside Triton (zero C_k loads in kernel).
#    - Packs Q_TOKENS_PER_CTA=4 tree tokens (M=64 rows) per CTA so each 16-token
#      packed block is bit-decoded 4x fewer times.
#    - Accumulates V in stage space; applies C_vj / C_vbms ONCE after the block loop.
#    - 100% CUDA-Graph capturable (reads pos0, n_blocks, sealed_end from GPU scalars).
# ---------------------------------------------------------------------------
from water.kv.bitplane import (
    BP1_S_INIT,
    BP2_S_INIT,
    _load_generated_triton_module,
    stage_plan_for_rate,
)
from water.kv.kv_fused import decoder_tables

_K4V2_FLASH_KERNEL_CACHE: Dict[Tuple[int, int, int, int], object] = {}
# Debug switch: set False to force the pure-Triton path (parity tests).
_K4V2_CUDA_ENABLED = True


def _emit_bit_tile_16x128(lines: List[str], name: str, word_vars: List[str], pos_expr: str, indent: str = "        ") -> None:
    lines.append(f"{indent}{name} = tl.zeros((16, 128), tl.int32)")
    for w, wvar in enumerate(word_vars):
        lines += [
            f"{indent}_off = {pos_expr} - {64 * w}",
            f"{indent}_sh = tl.minimum(tl.maximum(_off, 0), 63)[None, :]",
            f"{indent}_v = (({wvar} >> _sh) & 1).to(tl.int32)",
            f"{indent}{name} = tl.where(((_off >= 0) & (_off < 64))[None, :], {name} | _v, {name})",
        ]


def _emit_stage_feat(lines: List[str], side: str, j: int, bits: int, indent: str = "            ") -> None:
    S = side.upper()
    words = 128 * bits // 64
    wvars = [f"_{side}W{j}_{w}" for w in range(words)]
    lines.append(f"{indent}_{side}roff{j} = row[:, None] * {words}")
    for w, wvar in enumerate(wvars):
        lines.append(f"{indent}{wvar} = tl.load({S}P{j} + _{side}roff{j} + {w})")
    _emit_bit_tile_16x128(lines, f"_{side}ti{j}", wvars, f"d_idx * {bits}", indent)
    s_init = BP2_S_INIT if bits == 2 else BP1_S_INIT
    for k in range(1, 7):
        bvar = f"_{side}b{j}_{k}"
        _emit_bit_tile_16x128(lines, bvar, wvars, f"(d_idx - {k}) * {bits}", indent)
        lines += [
            f"{indent}_sd = (({s_init} >> tl.maximum({k - 1} - d_idx, 0)) & 1)[None, :]",
            f"{indent}{bvar} = tl.where((d_idx >= {k})[None, :], {bvar}, _sd)",
            f"{indent}_{side}ti{j} = _{side}ti{j} | ({bvar} << {k})",
        ]
    if bits == 2:
        _emit_bit_tile_16x128(lines, f"_{side}pk{j}", wvars, "d_idx * 2 + 1", indent)
        lines.append(f"{indent}_{side}idx{j} = (_{side}pk{j} << 7) | _{side}ti{j}")
    else:
        lines.append(f"{indent}_{side}idx{j} = _{side}ti{j}")
    lines += [
        f"{indent}_{side}lev{j} = tl.load({S}T{j} + _{side}idx{j})",
        f"{indent}_{side}al{j} = tl.load({S}A{j} + row).to(tl.float32)",
        f"{indent}_{side}ft{j} = (_{side}lev{j} * _{side}al{j}[:, None]).to(tl.float16)",
    ]


def _get_k4v2_flash_kernel(rate_k: int, rate_v: int, num_splits: int, q_per_cta: int, split_offset: int = 0):
    key = (rate_k, rate_v, num_splits, q_per_cta, split_offset)
    hit = _K4V2_FLASH_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    plan_k = tuple(stage_plan_for_rate(rate_k))
    plan_v = tuple(stage_plan_for_rate(rate_v))

    k_args = []
    for j in range(len(plan_k)):
        k_args += [f"KP{j}", f"KA{j}", f"KT{j}", f"QK{j}"]
    v_args = []
    for j in range(len(plan_v)):
        v_args += [f"VP{j}", f"VA{j}", f"VT{j}", f"VC{j}"]

    base_args = [
        "Q", "QKBMS", "SINK_K", "SINK_V", "WIN_K", "WIN_V", "CUR_K", "CUR_V",
        "KM", "KU", "VM", "VU", "VCBMS",
        "POS0_PTR", "NBLK_PTR", "SEALED_PTR", "TREE_MASK",
        "MID_O", "MID_LSE", "sm_scale",
        "stride_qh", "stride_ql", "stride_qd",
        "stride_skh", "stride_skt", "stride_skd",
        "stride_wkh", "stride_wkt", "stride_wkd",
        "stride_ckh", "stride_ckt", "stride_ckd",
        "stride_moh", "stride_mol", "stride_mos", "stride_mod",
        "stride_mlh", "stride_mll", "stride_mls",
    ]
    const_args = [
        "H_KV: tl.constexpr", "G: tl.constexpr", "L_Q: tl.constexpr",
        "Q_TOKENS_PER_CTA: tl.constexpr",
        "NUM_PACKED_SPLITS: tl.constexpr", "SINK_LEN: tl.constexpr", "WIN_CAP: tl.constexpr",
        "SPLIT_OFFSET: tl.constexpr",
    ]
    arglist = ", ".join(base_args + k_args + v_args + const_args)

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def flash_decode_packed_kv({arglist}):",
        "    pid_q = tl.program_id(0)",
        "    split_id = tl.program_id(1) + SPLIT_OFFSET",
        "    n_q_groups = L_Q // Q_TOKENS_PER_CTA",
        "    h_kv = pid_q // n_q_groups",
        "    q_grp = pid_q - h_kv * n_q_groups",
        "    l_base = q_grp * Q_TOKENS_PER_CTA",
        "",
        "    M: tl.constexpr = Q_TOKENS_PER_CTA * G",
        "    m_idx = tl.arange(0, M)",
        "    l_off = m_idx // G",
        "    g_off = m_idx - l_off * G",
        "    l_abs = l_base + l_off",
        "    h_abs = h_kv * G + g_off",
        "    d_idx = tl.arange(0, 128)",
        "    tok16 = tl.arange(0, 16)",
        "    cm_off = d_idx[:, None] * 128 + d_idx[None, :]",
        "",
        "    pos0 = tl.load(POS0_PTR).to(tl.int32)",
        "    n_blocks = tl.load(NBLK_PTR).to(tl.int32)",
        "    sealed_end = tl.load(SEALED_PTR).to(tl.int32)",
        "    qk_scale = sm_scale * 1.4426950408889634",
        "",
        "    q_off = h_abs[:, None] * stride_qh + l_abs[:, None] * stride_ql + d_idx[None, :] * stride_qd",
        "    m_i = tl.full((M,), float('-inf'), tl.float32)",
        "    l_i = tl.zeros((M,), tl.float32)",
        "",
        "    if split_id < NUM_PACKED_SPLITS:",
        "        per_split = (n_blocks + NUM_PACKED_SPLITS - 1) // NUM_PACKED_SPLITS",
        "        b_start = split_id * per_split",
        "        b_end = tl.minimum(n_blocks, b_start + per_split)",
        "        if b_start >= b_end:",
        "            tl.store(MID_LSE + h_abs * stride_mlh + l_abs * stride_mll + split_id * stride_mls, tl.full((M,), float('-inf'), tl.float32))",
        "            tl.store(MID_O + h_abs[:, None] * stride_moh + l_abs[:, None] * stride_mol + split_id * stride_mos + d_idx[None, :] * stride_mod, tl.zeros((M, 128), tl.float32))",
        "            return",
    ]
    for j in range(len(plan_k)):
        lines.append(f"        q_k{j} = tl.load(QK{j} + q_off)")
    lines.append("        q_kbms = tl.load(QKBMS + q_off).to(tl.float32)")
    for j in range(len(plan_v)):
        lines.append(f"        acc_v{j} = tl.zeros((M, 128), tl.float32)")
    lines += [
        "        acc_vmu = tl.zeros((M, 128), tl.float32)",
        "        for blk in range(b_start, b_end):",
        "            row = blk * (H_KV * 16) + h_kv * 16 + tok16",
        "            _ku = tl.load(KU + (blk * H_KV + h_kv) * 64 + (d_idx // 2))",
        "            _knib = tl.where((d_idx & 1) == 0, _ku & 15, _ku >> 4).to(tl.float32)",
        "            _kmv = tl.load(KM + blk * H_KV + h_kv).to(tl.float32)",
        "            _kmu = (_knib - 8.0) * _kmv",
        "            qk = tl.broadcast_to(tl.sum(q_kbms * _kmu[None, :], axis=1)[:, None], (M, 16))",
    ]
    for j, bits in enumerate(plan_k):
        _emit_stage_feat(lines, "k", j, bits, "            ")
        lines.append(f"            qk += tl.dot(q_k{j}, tl.trans(_kft{j}))")
    lines += [
        "            qk = qk * qk_scale",
        "            m_ij = tl.max(qk, axis=1)",
        "            m_new = tl.maximum(m_i, m_ij)",
        "            alpha = tl.where(m_i == float('-inf'), 0.0, tl.math.exp2(m_i - m_new))",
        "            p = tl.math.exp2(qk - m_new[:, None])",
        "            p_sum = tl.sum(p, axis=1)",
        "            l_i = l_i * alpha + p_sum",
        "            p_f16 = p.to(tl.float16)",
        "            _vu = tl.load(VU + (blk * H_KV + h_kv) * 64 + (d_idx // 2))",
        "            _vnib = tl.where((d_idx & 1) == 0, _vu & 15, _vu >> 4).to(tl.float32)",
        "            _vmv = tl.load(VM + blk * H_KV + h_kv).to(tl.float32)",
        "            _vmu = (_vnib - 8.0) * _vmv",
        "            acc_vmu = acc_vmu * alpha[:, None] + p_sum[:, None] * _vmu[None, :]",
    ]
    for j, bits in enumerate(plan_v):
        _emit_stage_feat(lines, "v", j, bits, "            ")
        lines.append(f"            acc_v{j} = acc_v{j} * alpha[:, None] + tl.dot(p_f16, _vft{j})")
    lines += [
        "            m_i = m_new",
        "        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)",
        "        acc = tl.dot((acc_vmu * inv_l[:, None]).to(tl.float16), tl.load(VCBMS + cm_off))",
    ]
    for j in range(len(plan_v)):
        lines.append(f"        acc += tl.dot((acc_v{j} * inv_l[:, None]).to(tl.float16), tl.load(VC{j} + cm_off))")
    lines += [
        "        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float('-inf'))",
        "        tl.store(MID_LSE + h_abs * stride_mlh + l_abs * stride_mll + split_id * stride_mls, lse)",
        "        tl.store(MID_O + h_abs[:, None] * stride_moh + l_abs[:, None] * stride_mol + split_id * stride_mos + d_idx[None, :] * stride_mod, acc)",
        "    else:",
        "        q = tl.load(Q + q_off)",
        "        acc = tl.zeros((M, 128), tl.float32)",
        "        n_sink = tl.minimum(pos0, SINK_LEN)",
        "        sk_base = SINK_K + h_kv * stride_skh",
        "        sv_base = SINK_V + h_kv * stride_skh",
        "        for s0 in range(0, n_sink, 16):",
        "            t_idx = s0 + tok16",
        "            in_s = t_idx < n_sink",
        "            safe_t = tl.where(in_s, t_idx, 0)",
        "            ks = tl.load(sk_base + safe_t[:, None] * stride_skt + d_idx[None, :] * stride_skd, mask=in_s[:, None], other=0.0)",
        "            vs = tl.load(sv_base + safe_t[:, None] * stride_skt + d_idx[None, :] * stride_skd, mask=in_s[:, None], other=0.0)",
        "            qk = tl.dot(q, tl.trans(ks)) * qk_scale",
        "            qk = tl.where(in_s[None, :], qk, float('-inf'))",
        "            m_ij = tl.max(qk, axis=1)",
        "            m_new = tl.maximum(m_i, m_ij)",
        "            alpha = tl.where(m_i == float('-inf'), 0.0, tl.math.exp2(m_i - m_new))",
        "            p = tl.where(m_new[:, None] == float('-inf'), 0.0, tl.math.exp2(qk - m_new[:, None]))",
        "            l_i = l_i * alpha + tl.sum(p, axis=1)",
        "            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vs)",
        "            m_i = m_new",
        "        if pos0 > sealed_end:",
        "            wk_base = WIN_K + h_kv * stride_wkh",
        "            wv_base = WIN_V + h_kv * stride_wkh",
        "            for w0 in range(sealed_end, pos0, 16):",
        "                w_pos = w0 + tok16",
        "                in_w = w_pos < pos0",
        "                w_slot = tl.where(in_w, w_pos % WIN_CAP, 0)",
        "                kw = tl.load(wk_base + w_slot[:, None] * stride_wkt + d_idx[None, :] * stride_wkd, mask=in_w[:, None], other=0.0)",
        "                vw = tl.load(wv_base + w_slot[:, None] * stride_wkt + d_idx[None, :] * stride_wkd, mask=in_w[:, None], other=0.0)",
        "                qk = tl.dot(q, tl.trans(kw)) * qk_scale",
        "                qk = tl.where(in_w[None, :], qk, float('-inf'))",
        "                m_ij = tl.max(qk, axis=1)",
        "                m_new = tl.maximum(m_i, m_ij)",
        "                alpha = tl.where(m_i == float('-inf'), 0.0, tl.math.exp2(m_i - m_new))",
        "                p = tl.where(m_new[:, None] == float('-inf'), 0.0, tl.math.exp2(qk - m_new[:, None]))",
        "                l_i = l_i * alpha + tl.sum(p, axis=1)",
        "                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vw)",
        "                m_i = m_new",
        "        ck_base = CUR_K + h_kv * stride_ckh",
        "        cv_base = CUR_V + h_kv * stride_ckh",
        "        in_c = tok16 < L_Q",
        "        safe_c = tl.where(in_c, tok16, 0)",
        "        kc = tl.load(ck_base + safe_c[:, None] * stride_ckt + d_idx[None, :] * stride_ckd, mask=in_c[:, None], other=0.0)",
        "        vc = tl.load(cv_base + safe_c[:, None] * stride_ckt + d_idx[None, :] * stride_ckd, mask=in_c[:, None], other=0.0)",
        "        tm = (tl.load(TREE_MASK + l_abs[:, None] * L_Q + safe_c[None, :], mask=in_c[None, :], other=0) != 0) & in_c[None, :]",
        "        qk = tl.dot(q, tl.trans(kc)) * qk_scale",
        "        qk = tl.where(tm, qk, float('-inf'))",
        "        m_ij = tl.max(qk, axis=1)",
        "        m_new = tl.maximum(m_i, m_ij)",
        "        alpha = tl.where(m_i == float('-inf'), 0.0, tl.math.exp2(m_i - m_new))",
        "        p = tl.where(m_new[:, None] == float('-inf'), 0.0, tl.math.exp2(qk - m_new[:, None]))",
        "        l_i = l_i * alpha + tl.sum(p, axis=1)",
        "        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vc)",
        "        m_i = m_new",
        "        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)",
        "        acc = acc * inv_l[:, None]",
        "        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), float('-inf'))",
        "        tl.store(MID_LSE + h_abs * stride_mlh + l_abs * stride_mll + split_id * stride_mls, lse)",
        "        tl.store(MID_O + h_abs[:, None] * stride_moh + l_abs[:, None] * stride_mol + split_id * stride_mos + d_idx[None, :] * stride_mod, acc)",
    ]

    src = "\n".join(lines) + "\n"
    tag = f"flash_decode_prerot_k{rate_k}_v{rate_v}_s{num_splits}_q{q_per_cta}_o{split_offset}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", src)
    kern = mod.flash_decode_packed_kv
    _K4V2_FLASH_KERNEL_CACHE[key] = kern
    return kern


# Static scratch for the CUDA K4V2 no-matmul path: per-split normalized V0 / V-mu.
_NM_SCRATCH: Dict[Tuple[str, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


_VC_BOTH_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def _get_vc_both(device: torch.device, rate_v: int, vc0: torch.Tensor, vcbms: torch.Tensor) -> torch.Tensor:
    key = (str(device), int(rate_v))
    hit = _VC_BOTH_CACHE.get(key)
    if hit is not None:
        return hit
    vc_both = torch.cat([vc0, vcbms], dim=0).to(torch.bfloat16).contiguous()
    _VC_BOTH_CACHE[key] = vc_both
    return vc_both


def _get_nm_scratch(device: torch.device, H_q: int, L_Q: int, num_splits: int, D: int):
    key = (str(device), H_q, L_Q, num_splits, D)
    hit = _NM_SCRATCH.get(key)
    if hit is not None:
        return hit
    mid_v0 = torch.zeros((H_q, L_Q, num_splits, D), device=device, dtype=torch.float16)
    mid_vm = torch.zeros((H_q, L_Q, num_splits, D), device=device, dtype=torch.float16)
    red_ab = torch.empty((H_q * L_Q, 2 * D), device=device, dtype=torch.bfloat16)
    red_olast = torch.empty((H_q * L_Q, D), device=device, dtype=torch.bfloat16)
    _NM_SCRATCH[key] = (mid_v0, mid_vm, red_ab, red_olast)
    return mid_v0, mid_vm, red_ab, red_olast


@triton.jit
def _k4v2_nm_reduce(
    MID_V0,     # (H_q, L, S, D) FP16, packed splits normalized
    MID_VM,     # (H_q, L, S, D) FP16, packed splits normalized
    MID_LSE,    # (H_q, L, S) FP32
    MID_O,      # (H_q, L, S, D) FP32, last split only, post-epilogue
    OUT,        # (H_q, L, D) BF16
    VC0,        # (D, D) FP16
    VCBMS,      # (D, D) FP16
    stride_v0h, stride_v0l, stride_v0s,
    stride_vmh, stride_vml, stride_vms,
    stride_mlh, stride_mll, stride_mls,
    stride_moh, stride_mol, stride_mos, stride_mod,
    stride_oh, stride_ol,
    L_Q: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Combine CUDA packed splits with the Triton sink/window split, then apply C_v0 / C_vbms once."""
    h = tl.program_id(0)
    l_idx = tl.arange(0, 16)
    d_idx = tl.arange(0, HEAD_DIM)
    s_idx = tl.arange(0, NUM_SPLITS)
    l_mask = l_idx < L_Q

    lse = tl.load(
        MID_LSE + h * stride_mlh + l_idx[:, None] * stride_mll + s_idx[None, :] * stride_mls,
        mask=l_mask[:, None], other=float("-inf"),
    )
    m_max = tl.max(lse, axis=1)
    w = tl.where(lse > -1e29, tl.math.exp2(lse - m_max[:, None]), 0.0)
    w_sum = tl.sum(w, axis=1)
    wn = tl.where(w_sum[:, None] > 0.0, w / w_sum[:, None], 0.0)

    a = tl.zeros((16, HEAD_DIM), tl.float32)
    b = tl.zeros((16, HEAD_DIM), tl.float32)
    for s in tl.static_range(NUM_SPLITS - 1):
        ws = tl.sum(tl.where(s_idx == s, wn, 0.0), axis=1)
        v0 = tl.load(
            MID_V0 + h * stride_v0h + l_idx[:, None] * stride_v0l + s * stride_v0s + d_idx[None, :],
            mask=l_mask[:, None], other=0.0,
        ).to(tl.float32)
        vm = tl.load(
            MID_VM + h * stride_vmh + l_idx[:, None] * stride_vml + s * stride_vms + d_idx[None, :],
            mask=l_mask[:, None], other=0.0,
        ).to(tl.float32)
        a += v0 * ws[:, None]
        b += vm * ws[:, None]

    w_last = tl.sum(tl.where(s_idx == NUM_SPLITS - 1, wn, 0.0), axis=1)
    o_last = tl.load(
        MID_O + h * stride_moh + l_idx[:, None] * stride_mol + (NUM_SPLITS - 1) * stride_mos + d_idx[None, :] * stride_mod,
        mask=l_mask[:, None], other=0.0,
    )

    cm = d_idx[:, None] * HEAD_DIM + d_idx[None, :]
    vc0 = tl.load(VC0 + cm).to(tl.float16)
    vcb = tl.load(VCBMS + cm).to(tl.float16)
    acc = tl.dot(a.to(tl.float16), vc0) + tl.dot(b.to(tl.float16), vcb)
    acc += o_last * w_last[:, None]

    tl.store(
        OUT + h * stride_oh + l_idx[:, None] * stride_ol + d_idx[None, :],
        acc.to(tl.bfloat16), mask=l_mask[:, None],
    )


@torch.no_grad()
def flash_decode_k4v2(
    q: torch.Tensor,
    ql,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    pos0_t: torch.Tensor,
    nblk_t: torch.Tensor,
    sealed_t: torch.Tensor,
    tree_mask_u8: torch.Tensor,
    scale: float,
    total_splits: int = 16,
    q_per_cta: int = 4,
) -> torch.Tensor:
    """Pre-rotated, shared-block Fused Split-K FlashDecoding directly over packed Water K4V2 blocks."""
    _, H_q, L_Q, D = q.shape
    H_kv = ql.H
    G = H_q // H_kv
    q_cta = q_per_cta if (L_Q >= q_per_cta and L_Q % q_per_cta == 0) else 1
    num_packed_splits = total_splits - 1

    mid_o, mid_lse, out = _get_flash_scratch(q.device, H_q, L_Q, total_splits, D)
    ktab, kcm, kcbms = decoder_tables(ql.rate_k, q.device)
    vtab, vcm, vcbms = decoder_tables(ql.rate_v, q.device)

    # Native CUDA packed-block path: K4V2, D=128, 16 q heads per KV head, 4/8 tree tokens.
    use_cuda = bool(
        _K4V2_CUDA_ENABLED
        and q.is_cuda
        and D == 128
        and G == 16
        and ql.rate_k == 4
        and ql.rate_v == 2
        and q_cta in (4, 8, 16)
        and L_Q <= 16
        and len(ql.packed_k) == 2
        and len(ql.packed_v) == 1
        and num_packed_splits >= 1
    )
    split_offset = num_packed_splits if use_cuda else 0
    tri_q_cta = min(q_cta, 8)
    kern = _get_k4v2_flash_kernel(ql.rate_k, ql.rate_v, total_splits, tri_q_cta, split_offset)

    # Pre-rotate Q in FP16 outside Triton (128 KB total, ~10 us on Tensor Cores)
    q3 = q[0].contiguous()
    q_f16 = q3.to(torch.float16)
    q_kbms = torch.matmul(q_f16, kcbms.t()).contiguous()
    qk_list = [torch.matmul(q_f16, mat.t()).contiguous() for mat in kcm]
    k_args = []
    for p, a, tab, qk_j in zip(ql.packed_k, ql.alpha_k, ktab, qk_list):
        k_args.extend([p.view(torch.int64), a, tab, qk_j])
    v_args = []
    for p, a, tab, mat in zip(ql.packed_v, ql.alpha_v, vtab, vcm):
        v_args.extend([p.view(torch.int64), a, tab, mat])

    sk3, sv3, wk3, wv3, ck3, cv3, out3 = (
        ql.sink_k[0], ql.sink_v[0], ql.window_k[0], ql.window_v[0], k_cur[0], v_cur[0], out[0]
    )

    # With the CUDA path the Triton kernel only runs the sink/window split.
    kern[(H_kv * (L_Q // tri_q_cta), 1 if use_cuda else total_splits)](
        q3, q_kbms, sk3, sv3, wk3, wv3, ck3, cv3,
        ql.m_k, ql.u_k, ql.m_v, ql.u_v, vcbms,
        pos0_t, nblk_t, sealed_t, tree_mask_u8,
        mid_o, mid_lse, scale,
        q3.stride(0), q3.stride(1), q3.stride(2),
        sk3.stride(0), sk3.stride(1), sk3.stride(2),
        wk3.stride(0), wk3.stride(1), wk3.stride(2),
        ck3.stride(0), ck3.stride(1), ck3.stride(2),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        *k_args, *v_args,
        H_KV=H_kv, G=G, L_Q=L_Q,
        Q_TOKENS_PER_CTA=tri_q_cta,
        NUM_PACKED_SPLITS=num_packed_splits,
        SINK_LEN=SINK, WIN_CAP=RING_CAP,
        SPLIT_OFFSET=split_offset,
        num_warps=4, num_stages=1,
    )

    if use_cuda:
        from water.kv.k4v2_cuda import k4v2_nm_launch, k4v2_nm_reduce_launch

        mid_v0, mid_vm, red_ab, red_olast = _get_nm_scratch(q.device, H_q, L_Q, total_splits, D)
        k4v2_nm_launch(
            q_cta,
            qk_list[0], qk_list[1], q_kbms,
            ql.packed_k[0], ql.alpha_k[0], ktab[0],
            ql.packed_k[1], ql.alpha_k[1], ktab[1],
            ql.packed_v[0], ql.alpha_v[0], vtab[0],
            ql.m_k, ql.u_k, ql.m_v, ql.u_v,
            nblk_t, mid_v0, mid_vm, mid_lse,
            scale, H_kv, L_Q, num_packed_splits, mid_lse.stride(1),
        )
        k4v2_nm_reduce_launch(
            mid_v0, mid_vm, mid_lse, mid_o, red_ab, red_olast,
            H_q, L_Q, total_splits,
        )
        vc_both = _get_vc_both(q.device, ql.rate_v, vcm[0], vcbms)
        torch.addmm(red_olast, red_ab, vc_both, out=out3.view(H_q * L_Q, D))
    else:
        _flash_decode_reduce[(H_q * L_Q,)](
            mid_o, mid_lse, out3,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
            mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
            out3.stride(0), out3.stride(1), out3.stride(2),
            L_Q=L_Q, NUM_SPLITS=total_splits, HEAD_DIM=D, num_warps=4,
        )
    return out

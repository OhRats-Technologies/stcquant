"""Attention in which every query token reads its own list of cache rows, as sparse attention chooses them."""
from __future__ import annotations

from typing import List

import torch
import triton
import triton.language as tl

from water.kv.flash_decode import _flash_decode_reduce, _get_flash_scratch

_FEW_TOKENS = 16  # up to this many query tokens split their rows over blocks; more fill the GPU without
_MAX_SPLITS = 16
_TILE = 32


@triton.jit(do_not_specialize_on_alignment=["ROWS"])
def _attend_chosen_rows(
    Q,        # (heads, tokens, D) BF16
    K_CACHE,  # (kv heads, rows, D) BF16
    V_CACHE,
    ROWS,     # (tokens, WIDTH) int32: rows of each query token, the rest of its list is -1
    MID_O,    # (heads, tokens, NUM_SPLITS, D) FP32, unused with one split
    MID_LSE,  # (heads, tokens, NUM_SPLITS) FP32, unused with one split
    OUT,      # (heads, tokens, D) BF16, written with one split
    scale,
    stride_qh, stride_ql, stride_kh, stride_kt, stride_oh, stride_ol, stride_mh, stride_ml,
    H_KV: tl.constexpr,
    G: tl.constexpr,  # query heads of a key head
    WIDTH: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid, split = tl.program_id(0), tl.program_id(1)
    token, head = pid // H_KV, pid % H_KV
    heads, dims, tile = head * G + tl.arange(0, G), tl.arange(0, HEAD_DIM), tl.arange(0, TILE)
    per_split: tl.constexpr = (WIDTH // NUM_SPLITS + TILE - 1) // TILE * TILE

    q = tl.load(Q + heads[:, None] * stride_qh + token * stride_ql + dims[None, :])
    most = tl.full((G,), float("-inf"), tl.float32)
    total = tl.zeros((G,), tl.float32)
    acc = tl.zeros((G, HEAD_DIM), tl.float32)
    for start in range(split * per_split, tl.minimum(WIDTH, (split + 1) * per_split), TILE):
        at = start + tile
        rows = tl.load(ROWS + token * WIDTH + at, mask=at < WIDTH, other=-1)
        used = rows >= 0
        offsets = tl.where(used, rows, 0).to(tl.int64)[:, None] * stride_kt + dims[None, :]
        k = tl.load(K_CACHE + head * stride_kh + offsets, mask=used[:, None], other=0.0)
        v = tl.load(V_CACHE + head * stride_kh + offsets, mask=used[:, None], other=0.0)
        scores = tl.where(used[None, :], tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634), float("-inf"))  # base 2
        new = tl.maximum(most, tl.max(scores, axis=1))
        shrink = tl.where(most == float("-inf"), 0.0, tl.math.exp2(most - new))
        p = tl.where(new[:, None] == float("-inf"), 0.0, tl.math.exp2(scores - new[:, None]))
        total = total * shrink + tl.sum(p, axis=1)
        acc = acc * shrink[:, None] + tl.dot(p.to(tl.bfloat16), v)
        most = new
    acc = acc * tl.where(total > 0.0, 1.0 / total, 0.0)[:, None]
    if NUM_SPLITS == 1:
        tl.store(OUT + heads[:, None] * stride_oh + token * stride_ol + dims[None, :], acc.to(tl.bfloat16))
    else:
        tl.store(MID_LSE + heads * stride_ml * NUM_SPLITS + token * NUM_SPLITS + split,
                 tl.where(total > 0.0, most + tl.math.log2(total), float("-inf")))
        tl.store(MID_O + heads[:, None] * stride_mh + (token * NUM_SPLITS + split) * HEAD_DIM + dims[None, :], acc)


def _splits(kv_heads: int, tokens: int, device: torch.device) -> int:
    """Parts of each list, a power of two: the most that still leave a processor to every block."""
    if tokens > _FEW_TOKENS:
        return 1
    want = min(_MAX_SPLITS, max(1, torch.cuda.get_device_properties(device).multi_processor_count // (kv_heads * tokens)))
    return 1 << (want.bit_length() - 1)


def chosen_rows_lengths(largest: int) -> List[int]:
    """Token counts that together use every kernel `attend_chosen_rows` compiles for prompts of up to `largest` tokens."""
    return list(range(1, min(largest, _FEW_TOKENS + 1) + 1))


@torch.no_grad()
def attend_chosen_rows(
    q: torch.Tensor,        # (1, heads, tokens, D) BF16
    k_cache: torch.Tensor,  # (1, kv heads, rows, D) BF16
    v_cache: torch.Tensor,
    rows: torch.Tensor,     # (tokens, width) int32, contiguous
    scale: float,
    out: torch.Tensor,      # as q
) -> None:
    _, heads, tokens, dim = q.shape
    kv_heads, splits = k_cache.shape[1], _splits(k_cache.shape[1], tokens, q.device)
    mid_o, mid_lse, _ = _get_flash_scratch(q.device, heads, tokens if splits > 1 else 1, splits, dim, with_out=False)
    q, k, v, out = q[0], k_cache[0], v_cache[0], out[0]
    if q.stride(2) != 1 or out.stride(2) != 1 or k.stride() != v.stride():
        raise ValueError("chosen rows need heads in consecutive memory, and keys and values laid out alike")
    _attend_chosen_rows[(kv_heads * tokens, splits)](
        q, k, v, rows, mid_o, mid_lse, out, scale,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), out.stride(0), out.stride(1), mid_o.stride(0), mid_o.shape[1],
        H_KV=kv_heads, G=heads // kv_heads, WIDTH=rows.shape[1], NUM_SPLITS=splits, TILE=_TILE, HEAD_DIM=dim, num_warps=4, num_stages=2,
    )
    if splits > 1:
        _flash_decode_reduce[(heads * tokens,)](
            mid_o, mid_lse, out, *mid_o.stride(), *mid_lse.stride(), *out.stride(),
            L_Q=tokens, NUM_SPLITS=splits, HEAD_DIM=dim, num_warps=4,
        )


__all__ = ["attend_chosen_rows", "chosen_rows_lengths"]

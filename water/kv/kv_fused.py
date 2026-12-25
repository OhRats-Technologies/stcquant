"""Fused Triton kernel for Water packed bit-plane KV decode.

Decodes packed trellis stage codes, applies per-row FP16 scales and INT4 block-mean
subtraction, performs the inverse RHT/BMS linear transform with tensor-core dots,
and writes BF16 sealed K or V blocks in one launch per layer side.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from water.kv.bitplane import (
    BP1_S_INIT,
    BP2_S_INIT,
    _load_generated_triton_module,
    get_bp1_kernel,
    get_bp2_kernel,
    stage_plan_for_rate,
)
from water.planning.kv_math import BLOCK_B
from water.kv.quant_kv import decode_matrix

_DECODER_CACHE: Dict[Tuple[int, str], Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]] = {}
_KERNEL_CACHE: Dict[Tuple[Tuple[int, ...], int], object] = {}


def _level_table(bits: int, device: torch.device) -> torch.Tensor:
    if bits == 2:
        _, _, y0, lv = get_bp2_kernel(BP2_S_INIT)
        flip = y0 ^ 1
    elif bits == 1:
        _, _, y0, lv = get_bp1_kernel(BP1_S_INIT)
        flip = y0
    else:
        raise ValueError(bits)
    y0 = y0.long().to(device)
    lv = lv.to(device)
    return torch.stack([lv[y0], lv[flip]], dim=0).float().contiguous()


def decoder_tables(rate_bits: int, device: torch.device):
    key = (int(rate_bits), str(device))
    hit = _DECODER_CACHE.get(key)
    if hit is not None:
        return hit
    plan = stage_plan_for_rate(rate_bits)
    c_all = decode_matrix(rate_bits, device, 128)
    c_mat = [
        c_all[j * 128 : (j + 1) * 128].to(torch.float16).contiguous()
        for j in range(len(plan))
    ]
    c_bms = c_all[len(plan) * 128 : (len(plan) + 1) * 128].to(torch.float16).contiguous()
    tables = [_level_table(bits, device) for bits in plan]
    val = (tables, c_mat, c_bms)
    _DECODER_CACHE[key] = val
    return val


def _emit_bit_tile(lines: List[str], name: str, word_vars: Sequence[str], pos_expr: str) -> None:
    """Emit extraction of one logical bit position per column d from 64-bit packed words."""
    lines.append(f"    {name} = tl.zeros((16, 128), tl.int32)")
    for w, wvar in enumerate(word_vars):
        lines += [
            f"    _off = {pos_expr} - {64 * w}",
            f"    _sh = tl.minimum(tl.maximum(_off, 0), 63)[None, :]",
            f"    _v = (({wvar} >> _sh) & 1).to(tl.int32)",
            f"    {name} = tl.where(((_off >= 0) & (_off < 64))[None, :], {name} | _v, {name})",
        ]


def fused_decode_kernel(rate_bits: int):
    plan = tuple(stage_plan_for_rate(rate_bits))
    key = (plan, 128)
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    s_args: List[str] = []
    for j in range(len(plan)):
        s_args += [f"P{j}", f"A{j}", f"T{j}", f"C{j}"]
    arglist = ", ".join(["OUT", "M_BUF", "U_BUF", "C_BMS", "T_TOK", "H"] + s_args)
    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def fused_decode({arglist}):",
        "    pid = tl.program_id(0)",
        "    blk = pid // H",
        "    h = pid - blk * H",
        "    tok = tl.arange(0, 16)",
        "    d = tl.arange(0, 128)",
        "    dr = tl.arange(0, 128)",
        "    row = blk * (H * 16) + h * 16 + tok",
        "    acc = tl.zeros((16, 128), tl.float32)",
        "    cm_off = dr[:, None] * 128 + d[None, :]",
    ]
    for j, bits in enumerate(plan):
        words = 128 * bits // 64
        word_vars = [f"_W{j}_{w}" for w in range(words)]
        lines.append(f"    _row_off{j} = row[:, None] * {words}")
        for w, wvar in enumerate(word_vars):
            lines.append(f"    {wvar} = tl.load(P{j} + _row_off{j} + {w})")
        bit_stride = bits
        _emit_bit_tile(lines, f"ti{j}", word_vars, f"d * {bit_stride}")
        s_init = BP2_S_INIT if bits == 2 else BP1_S_INIT
        for k in range(1, 7):
            bvar = f"_b{j}_{k}"
            _emit_bit_tile(lines, bvar, word_vars, f"(d - {k}) * {bit_stride}")
            lines += [
                f"    _seed = (({s_init} >> tl.maximum({k - 1} - d, 0)) & 1)[None, :]",
                f"    {bvar} = tl.where((d >= {k})[None, :], {bvar}, _seed)",
                f"    ti{j} = ti{j} | ({bvar} << {k})",
            ]
        if bits == 2:
            _emit_bit_tile(lines, f"pick{j}", word_vars, "d * 2 + 1")
            lines.append(f"    idx{j} = (pick{j} << 7) | ti{j}")
        else:
            lines.append(f"    idx{j} = ti{j}")
        lines += [
            f"    lev{j} = tl.load(T{j} + idx{j})",
            f"    al{j} = tl.load(A{j} + row).to(tl.float32)",
            f"    feat{j} = (lev{j} * al{j}[:, None]).to(tl.float16)",
            f"    cm{j} = tl.load(C{j} + cm_off)",
            f"    acc += tl.dot(feat{j}, cm{j})",
        ]
    lines += [
        "    u_off = (blk * H + h) * 64 + (d // 2)",
        "    ub = tl.load(U_BUF + u_off)",
        "    nib = tl.where((d & 1) == 0, ub & 15, ub >> 4).to(tl.float32)",
        "    mv = tl.load(M_BUF + blk * H + h).to(tl.float32)",
        "    mu = ((nib - 8.0) * mv).to(tl.float16)",
        "    mu_tile = tl.broadcast_to(mu[None, :], (16, 128))",
        "    cb = tl.load(C_BMS + cm_off)",
        "    acc += tl.dot(mu_tile, cb)",
        "    t_tok = blk * 16 + tok",
        "    out_off = (h * T_TOK + t_tok)[:, None] * 128 + d[None, :]",
        "    tl.store(OUT + out_off, acc.to(tl.bfloat16))",
    ]
    src = "\n".join(lines) + "\n"
    tag = f"fused_kv_decode_{'_'.join(map(str, plan))}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", src)
    kern = mod.fused_decode
    _KERNEL_CACHE[key] = kern
    return kern


@torch.no_grad()
def fused_decode_side(
    packed: List[torch.Tensor],
    alphas: List[torch.Tensor],
    m_buf: torch.Tensor,
    u_buf: torch.Tensor,
    n_blocks: int,
    H: int,
    rate_bits: int,
) -> torch.Tensor:
    """Decode sealed blocks to BF16 (1, H, n_blocks*16, 128) with one fused launch."""
    T = n_blocks * BLOCK_B
    if n_blocks <= 0:
        return torch.empty((1, H, 0, 128), dtype=torch.bfloat16, device=u_buf.device)
    tables, cm, c_bms = decoder_tables(rate_bits, u_buf.device)
    kernel = fused_decode_kernel(rate_bits)
    out = torch.empty((1, H, T, 128), dtype=torch.bfloat16, device=u_buf.device)
    args = []
    for p, a, tab, mat in zip(packed, alphas, tables, cm):
        args.extend([p.view(torch.int64), a, tab, mat])
    grid = (n_blocks * H,)
    kernel[grid](
        out, m_buf, u_buf, c_bms, T, H, *args,
        num_warps=4,
    )
    return out

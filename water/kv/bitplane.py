"""Bit-plane trellis codec for the KV cache: one- and two-bit stages, Triton encoders.

Each stage is a 64-state trellis whose reconstruction level is a signed sum of six
binary planes (parities of the state window), so decoding is XOR plus popcount with no
lookup table. A rate of R bits uses floor(R/2) two-bit stages and one one-bit stage when
R is odd; every stage re-rotates its residual with a fresh RHT and fits one FP16 scale
per row (joint least squares across stages when `joint_ls`).

`allocate_lagrangian` picks one option per unit at a common slope (Everett), the discrete
form of the allocation used for weights.
"""
import importlib.util
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from water.codecs.rht import largest_pow2_divisor, rht_fwd, rht_inv


def _load_generated_triton_module(name: str, filename: str, src: str):
    cache_dir = Path(tempfile.gettempdir()) / "water_triton_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fpath = cache_dir / filename
    if not fpath.exists() or fpath.read_text() != src:
        fpath.write_text(src)
    spec = importlib.util.spec_from_file_location(name, str(fpath))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# Verified nu6_400 (2 payload bits/weight, 6 mma.b1 planes, 64 states)
BP2_MASKS = np.array([5442, 5441, 5380, 1044, 5184, 1348], dtype=np.uint32)
BP2_LEVELS = np.array([
    0.6983228630246261,
    0.4042140335893276,
    0.3750915985473308,
    0.3681861609577376,
    0.36289190556234896,
    0.22031256308358704,
], dtype=np.float64)
BP2_S_INIT = 3  # reduces t=0 frozen bias from +1.3265 to +0.1357 at 0 bit cost

# Verified nu6_r1 (1 payload bit/weight, 6 mma.b1 planes, 64 states)
BP1_MASKS = np.array([85, 97, 110, 71, 36, 56], dtype=np.uint32)
BP1_LEVELS = np.array([
    0.5356400012969971,
    0.40602999925613403,
    0.35813000798225403,
    0.3361699879169464,
    0.21005000174045563,
    0.13555000722408295,
], dtype=np.float64)
BP1_S_INIT = 1  # t=0 frozen bias = -0.0125 at 0 bit cost

_KERN_CACHE: Dict[Tuple[str, int], Tuple] = {}


def _level_table(c: np.ndarray) -> np.ndarray:
    P = len(c)
    idx = np.arange(1 << P, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(P)[None, :]) & 1).astype(np.float64)
    chi = 1.0 - 2.0 * bits
    return chi @ c


def _plane_index(windows: np.ndarray, masks: np.ndarray) -> np.ndarray:
    out = np.zeros(windows.shape, dtype=np.int64)
    for m, mask in enumerate(masks):
        v = windows & np.uint32(mask)
        # popcount parity
        par = np.zeros(windows.shape, dtype=np.int64)
        for bit in range(16):
            par ^= ((v >> np.uint32(bit)) & np.uint32(1)).astype(np.int64)
        out |= (par << m)
    return out


def get_bp2_kernel(s_init: int = BP2_S_INIT):
    key = ("bp2", s_init)
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    nu = 6
    S = 1 << nu
    lv = _level_table(BP2_LEVELS)
    c0 = abs(float(BP2_LEVELS[0]))
    r = [(float(lv[2 * k]) + float(lv[2 * k + 1])) / 2.0 for k in range(32)]

    def spread(ci):
        return sum(((ci >> i) & 1) << (2 * i) for i in range(nu + 1))

    y0 = _plane_index(np.array([spread(v) for v in range(2 * S)], dtype=np.uint32), BP2_MASKS)
    nw = (S + 31) // 32
    used = sorted({int(y0[ci] >> 1) for ci in range(2 * S)})

    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def bitplane2_kernel(ZT, Y0T, LVT, CODE, YOUT, BP, ZU, UU, N, NS, T, BLOCK_N: tl.constexpr):",
        "    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    rm = row < N",
    ]
    for sg in range(S):
        ln.append(f"    c{sg} = tl.full([BLOCK_N], {0.0 if sg == s_init else 1e20}, tl.float32)")
    ln.append("    for t in range(0, T):")
    ln.append("        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)")
    for k in used:
        ln.append(f"        a{k} = tl.abs(z - ({r[k]!r})) - ({c0!r}); e{k} = a{k} * a{k}")
    for w in range(nw):
        ln.append(f"        bw{w} = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for sg in range(S):
        p0 = sg >> 1
        p1 = p0 | (1 << (nu - 1))
        k0 = int(y0[(p0 << 1) | (sg & 1)] >> 1)
        k1 = int(y0[(p1 << 1) | (sg & 1)] >> 1)
        ln.append(f"        v0 = c{p0} + e{k0}; v1 = c{p1} + e{k1}; tk = v1 < v0; n{sg} = tl.where(tk, v1, v0)")
        ln.append(f"        bw{sg // 32} = bw{sg // 32} | (tk.to(tl.uint32) << {sg % 32})")
    for sg in range(S):
        ln.append(f"        c{sg} = n{sg}")
    for w in range(nw):
        ln.append(f"        tl.store(BP + (t * {nw} + {w}) * NS + row, bw{w}, mask=rm)")
    ln.append("    best = c0; cur = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sg in range(1, S):
        ln.append(f"    tk = c{sg} < best; best = tl.where(tk, c{sg}, best); cur = tl.where(tk, {sg}, cur)")
    ln += [
        "    zu = tl.zeros([BLOCK_N], dtype=tl.float32); uu = tl.zeros([BLOCK_N], dtype=tl.float32)",
        "    for step in range(0, T):",
        "        t = T - 1 - step",
        "        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)",
        "        wsel = cur >> 5",
        f"        bwv = tl.load(BP + (t * {nw} + wsel) * NS + row, mask=rm, other=0)",
        "        a = (bwv >> (cur & 31).to(tl.uint32)) & 1",
        f"        prev = (cur >> 1) | (a.to(tl.int32) << {nu - 1})",
        "        ti = (prev << 1) | (cur & 1)",
        "        y0 = tl.load(Y0T + ti)",
        "        l0 = tl.load(LVT + y0); l1 = tl.load(LVT + (y0 ^ 1))",
        "        pick = (z - l1) * (z - l1) < (z - l0) * (z - l0)",
        "        u = tl.where(pick, l1, l0)",
        "        tl.store(YOUT + t * NS + row, tl.where(pick, y0 ^ 1, y0).to(tl.uint8), mask=rm)",
        "        tl.store(CODE + t * NS + row, ((cur & 1) | (pick.to(tl.int32) << 1)).to(tl.uint8), mask=rm)",
        "        zu += z * u; uu += u * u",
        "        cur = prev",
        "    tl.store(ZU + row, zu, mask=rm); tl.store(UU + row, uu, mask=rm)",
    ]
    tag = f"bitplane2_nu6_si{s_init}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (
        mod.bitplane2_kernel,
        nw,
        torch.tensor(y0, dtype=torch.int32, device="cuda"),
        torch.tensor(lv, dtype=torch.float32, device="cuda"),
    )
    _KERN_CACHE[key] = res
    return res


def get_bp1_kernel(s_init: int = BP1_S_INIT):
    key = ("bp1", s_init)
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    nu = 6
    S = 1 << nu
    lv = _level_table(BP1_LEVELS)
    ti_arr = np.arange(2 * S, dtype=np.uint32)
    y0 = _plane_index(ti_arr, BP1_MASKS)
    nw = (S + 31) // 32
    used = sorted({int(y0[ci]) for ci in range(2 * S)})

    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def bitplane1_kernel(ZT, Y0T, LVT, CODE, YOUT, BP, ZU, UU, N, NS, T, BLOCK_N: tl.constexpr):",
        "    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    rm = row < N",
    ]
    for sg in range(S):
        ln.append(f"    c{sg} = tl.full([BLOCK_N], {0.0 if sg == s_init else 1e20}, tl.float32)")
    ln.append("    for t in range(0, T):")
    ln.append("        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)")
    for k in used:
        ln.append(f"        d{k} = z - ({float(lv[k])!r}); e{k} = d{k} * d{k}")
    for w in range(nw):
        ln.append(f"        bw{w} = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for sg in range(S):
        p0 = sg >> 1
        p1 = p0 | (1 << (nu - 1))
        k0 = int(y0[(p0 << 1) | (sg & 1)])
        k1 = int(y0[(p1 << 1) | (sg & 1)])
        ln.append(f"        v0 = c{p0} + e{k0}; v1 = c{p1} + e{k1}; tk = v1 < v0; n{sg} = tl.where(tk, v1, v0)")
        ln.append(f"        bw{sg // 32} = bw{sg // 32} | (tk.to(tl.uint32) << {sg % 32})")
    for sg in range(S):
        ln.append(f"        c{sg} = n{sg}")
    for w in range(nw):
        ln.append(f"        tl.store(BP + (t * {nw} + {w}) * NS + row, bw{w}, mask=rm)")
    ln.append("    best = c0; cur = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sg in range(1, S):
        ln.append(f"    tk = c{sg} < best; best = tl.where(tk, c{sg}, best); cur = tl.where(tk, {sg}, cur)")
    ln += [
        "    zu = tl.zeros([BLOCK_N], dtype=tl.float32); uu = tl.zeros([BLOCK_N], dtype=tl.float32)",
        "    for step in range(0, T):",
        "        t = T - 1 - step",
        "        z = tl.load(ZT + t * NS + row, mask=rm, other=0.0)",
        "        wsel = cur >> 5",
        f"        bwv = tl.load(BP + (t * {nw} + wsel) * NS + row, mask=rm, other=0)",
        "        a = (bwv >> (cur & 31).to(tl.uint32)) & 1",
        f"        prev = (cur >> 1) | (a.to(tl.int32) << {nu - 1})",
        "        ti = (prev << 1) | (cur & 1)",
        "        yi = tl.load(Y0T + ti)",
        "        u = tl.load(LVT + yi)",
        "        tl.store(YOUT + t * NS + row, yi.to(tl.uint8), mask=rm)",
        "        tl.store(CODE + t * NS + row, (cur & 1).to(tl.uint8), mask=rm)",
        "        zu += z * u; uu += u * u",
        "        cur = prev",
        "    tl.store(ZU + row, zu, mask=rm); tl.store(UU + row, uu, mask=rm)",
    ]
    tag = f"bitplane1_nu6_si{s_init}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (
        mod.bitplane1_kernel,
        nw,
        torch.tensor(y0, dtype=torch.int32, device="cuda"),
        torch.tensor(lv, dtype=torch.float32, device="cuda"),
    )
    _KERN_CACHE[key] = res
    return res


@torch.no_grad()
def _encode_single_stage(
    Wr: torch.Tensor,
    stage_bits: int,
    D_c: int,
    balanced: bool = True,
    return_code: bool = False,
):
    """Run one one- or two-bit zero-carry chunked stage on rotated rows Wr (N, K)."""
    import triton

    N, K = Wr.shape
    assert K % D_c == 0 and D_c % 128 == 0
    C_chunks = K // D_c
    if stage_bits == 2:
        kern = get_bp2_kernel(BP2_S_INIT if balanced else 0)
    elif stage_bits == 1:
        kern = get_bp1_kernel(BP1_S_INIT if balanced else 0)
    else:
        raise ValueError(f"Unsupported stage_bits={stage_bits}")
    k, nw, y0t, lvt = kern

    rms = Wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = (Wr / rms).reshape(N * C_chunks, D_c).contiguous()
    Nc = N * C_chunks
    NS = Nc + 32 if (Nc % 512 == 0) else Nc
    ZT = torch.empty((D_c, NS), dtype=torch.float32, device=Wr.device)
    ZT[:, :Nc] = Xn.t()
    code = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    yo = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    bp = torch.empty((D_c * nw, NS), dtype=torch.int32, device=Wr.device)
    zu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)
    uu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)

    bn = 64
    k[(triton.cdiv(Nc, bn),)](ZT, y0t, lvt, code, yo, bp, zu, uu, Nc, NS, D_c, BLOCK_N=bn, num_warps=2)
    U = lvt[yo[:, :Nc].t().long()].reshape(N, K)
    sc = (Wr * U).sum(dim=1) / U.pow(2).sum(dim=1).clamp_min(1e-12)
    sc16 = sc.to(torch.float16).float()
    if return_code:
        codes = code[:, :Nc].t().reshape(N, C_chunks, D_c).to(torch.uint8)
        return sc16, U, codes
    return sc16, U


def pack_stage_codes(codes: torch.Tensor, stage_bits: int) -> torch.Tensor:
    """Pack (N, C, D_c) uint8 code values (LSB-first) into row-major uint8 bytes."""
    N, C, D_c = codes.shape
    flat = codes.reshape(N, C * D_c)
    if stage_bits == 2:
        assert flat.shape[1] % 4 == 0
        g = flat.reshape(N, -1, 4).to(torch.int32)
        out = (g[:, :, 0] | (g[:, :, 1] << 2) | (g[:, :, 2] << 4) | (g[:, :, 3] << 6)).to(torch.uint8)
        return out.contiguous()
    if stage_bits == 1:
        assert flat.shape[1] % 8 == 0
        g = flat.reshape(N, -1, 8).to(torch.int32)
        out = g[:, :, 0].clone()
        for i in range(1, 8):
            out = out | (g[:, :, i] << i)
        return out.to(torch.uint8).contiguous()
    raise ValueError(f"Unsupported stage_bits={stage_bits}")


def unpack_stage_codes(packed: torch.Tensor, stage_bits: int, T: int) -> torch.Tensor:
    """Inverse of pack_stage_codes: return (N, T) uint8 codes."""
    N, BYTES = packed.shape
    t = torch.arange(T, device=packed.device)
    if stage_bits == 2:
        b = packed[:, t // 4].to(torch.int32)
        return ((b >> ((t % 4) * 2).to(torch.int32)[None, :]) & 3).to(torch.uint8)
    if stage_bits == 1:
        b = packed[:, t // 8].to(torch.int32)
        return ((b >> (t % 8).to(torch.int32)[None, :]) & 1).to(torch.uint8)
    raise ValueError(f"Unsupported stage_bits={stage_bits}")


_DECODE_KERN_CACHE: Dict[Tuple[int, int], Tuple] = {}


def get_decode_kernel(stage_bits: int, s_init: int):
    key = ("dec", stage_bits, s_init)
    if key in _DECODE_KERN_CACHE:
        return _DECODE_KERN_CACHE[key]
    nu = 6
    if stage_bits == 2:
        _, _, y0t, lvt = get_bp2_kernel(s_init)
        shift_base, byte_span, mask = 2, 4, 3
    elif stage_bits == 1:
        _, _, y0t, lvt = get_bp1_kernel(s_init)
        shift_base, byte_span, mask = 1, 8, 1
    else:
        raise ValueError(f"Unsupported stage_bits={stage_bits}")
    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def bp{stage_bits}_decode_kernel(PACKED, Y0T, LVT, OUT, N, BYTES, T, BLOCK_N: tl.constexpr):",
        "    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    rm = row < N",
        f"    st = tl.full([BLOCK_N], {int(s_init)}, tl.int32)",
        "    for t in range(0, T):",
        f"        byte = tl.load(PACKED + row * BYTES + (t // {byte_span}), mask=rm, other=0)",
        f"        c = (byte.to(tl.int32) >> ((t % {byte_span}) * {shift_base})) & {mask}",
        "        b = c & 1",
        "        ti = (st << 1) | b",
        "        y0 = tl.load(Y0T + ti).to(tl.int32)",
    ]
    if stage_bits == 2:
        ln.append("        y = y0 ^ ((c >> 1) & 1)")
    else:
        ln.append("        y = y0")
    ln += [
        "        lv = tl.load(LVT + y)",
        "        tl.store(OUT + t * N + row, lv, mask=rm)",
        "        st = ((st & 31) << 1) | b",
    ]
    tag = f"bp{stage_bits}_decode_si{s_init}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (mod.__dict__[f"bp{stage_bits}_decode_kernel"], y0t, lvt)
    _DECODE_KERN_CACHE[key] = res
    return res


@torch.no_grad()
def decode_stage_codes(packed: torch.Tensor, stage_bits: int, T: int) -> torch.Tensor:
    s_init = BP2_S_INIT if stage_bits == 2 else BP1_S_INIT
    kern, y0t, lvt = get_decode_kernel(stage_bits, s_init)
    import triton
    N, BYTES = packed.shape
    out_t = torch.empty((T, N), dtype=torch.float32, device=packed.device)
    bn = 64
    kern[(triton.cdiv(N, bn),)](packed, y0t, lvt, out_t, N, BYTES, T, BLOCK_N=bn, num_warps=2)
    return out_t.t().contiguous()


@torch.no_grad()
def encode_packed_bitplane(
    W: torch.Tensor,
    rate_bits: int,
    b_rht: int = 128,
    D_c: int = 128,
    balanced: bool = True,
    alt_row_sign: bool = True,
    rht_fwd_fn=None,
    rht_inv_fn=None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Encode rows with the fresh-RHT bit-plane trellis and return packed stage bytes + FP16 scales per row."""
    fwd = rht_fwd_fn or rht_fwd
    inv = rht_inv_fn or rht_inv
    N, K = W.shape
    assert K == D_c, "packed codec currently requires D_c == K"
    plan = stage_plan_for_rate(rate_bits)
    wf = W.float()
    row_sign = None
    if alt_row_sign and N >= 2:
        row_sign = torch.where((torch.arange(N, device=wf.device) & 1) == 0, 1.0, -1.0)[:, None]
        wf = wf * row_sign
    if not plan:
        return [], []
    S = len(plan)
    packed_list: List[torch.Tensor] = []
    V_list: List[torch.Tensor] = []
    sc_list: List[torch.Tensor] = []
    res = wf
    for s_idx, st_bits in enumerate(plan, start=1):
        seed_offset = 100003 * s_idx
        Wr = fwd(res, b_rht, seed_offset)
        sc, U, codes = _encode_single_stage(Wr, st_bits, D_c, balanced=balanced, return_code=True)
        packed_list.append(pack_stage_codes(codes, st_bits))
        v = inv(U, b_rht, seed_offset)
        V_list.append(v)
        sc_list.append(sc)
        res = res - sc[:, None] * v
    if S == 1:
        alphas = [sc_list[0].to(torch.float16)]
    else:
        V_stack = torch.stack(V_list, dim=1)
        G = torch.bmm(V_stack, V_stack.transpose(1, 2))
        G = G + 1e-12 * torch.eye(S, device=wf.device, dtype=torch.float32)[None, :, :]
        rhs = torch.bmm(V_stack, wf[:, :, None])
        alpha = torch.linalg.solve(G, rhs).squeeze(-1).to(torch.float16)
        alphas = [alpha[:, j].contiguous() for j in range(S)]
    return packed_list, alphas


@torch.no_grad()
def decode_packed_bitplane(
    packed_list: List[torch.Tensor],
    alphas: List[torch.Tensor],
    rate_bits: int,
    b_rht: int = 128,
    alt_row_sign: bool = True,
    dtype: torch.dtype = torch.float32,
    rht_inv_fn=None,
) -> torch.Tensor:
    plan = stage_plan_for_rate(rate_bits)
    N = packed_list[0].shape[0] if packed_list else 0
    if not plan or N == 0:
        return torch.zeros((0, b_rht), dtype=dtype, device=packed_list[0].device if packed_list else "cpu")
    rec = torch.zeros((N, b_rht), dtype=torch.float32, device=packed_list[0].device)
    inv = rht_inv_fn or rht_inv
    for j, st_bits in enumerate(plan):
        U = decode_stage_codes(packed_list[j], st_bits, b_rht)
        v = inv(U, b_rht, 100003 * (j + 1))
        rec = rec + alphas[j].float()[:, None] * v
    if alt_row_sign and N >= 2:
        row_sign = torch.where((torch.arange(N, device=rec.device) & 1) == 0, 1.0, -1.0)[:, None]
        rec = rec * row_sign
    return rec.to(dtype)


def stage_plan_for_rate(rate_bits: int) -> List[int]:
    """Minimal-stage parity decomposition R = 2*b + a."""
    if rate_bits <= 0:
        return []
    b = rate_bits // 2
    a = rate_bits % 2
    return [2] * b + ([1] if a else [])


@torch.no_grad()
def encode_reconstruct_bitplane(
    W: torch.Tensor,
    rate_bits: int,
    b_rht: int = 0,
    D_c: int = 512,
    rot_mode: str = "fresh",
    joint_ls: bool = True,
    alt_sweeps: int = 0,
    balanced: bool = True,
    alt_row_sign: bool = True,
) -> torch.Tensor:
    """Encode and reconstruct 2D weight matrix W (N, K) at integer payload rate_bits >= 1.

    Uses minimal-stage bit-plane decomposition with fresh per-stage RHT,
    joint S x S Gram least-squares FP16 scale projection, and optional
    alternating coordinate-descent sweeps.
    """
    N, K = W.shape
    if b_rht <= 0:
        b_rht = largest_pow2_divisor(K)
    D_use = min(D_c, b_rht)
    plan = stage_plan_for_rate(rate_bits)
    if not plan:
        return torch.zeros_like(W)
    wf = W.float()
    row_sign = None
    if alt_row_sign and N >= 2:
        row_sign = torch.where((torch.arange(N, device=wf.device) & 1) == 0, 1.0, -1.0)[:, None]
        wf = wf * row_sign
    S = len(plan)
    fresh = (rot_mode == "fresh")

    if not fresh:
        Wr = rht_fwd(wf, b_rht, 0)
        res = Wr
        rec = torch.zeros_like(Wr)
        for st_bits in plan:
            sc, U = _encode_single_stage(res, st_bits, D_use, balanced=balanced)
            delta = sc[:, None] * U
            rec = rec + delta
            res = res - delta
        out = rht_inv(rec, b_rht, 0)
        return (out * row_sign if row_sign is not None else out).to(W.dtype)

    V_list: List[torch.Tensor] = []
    sc_list: List[torch.Tensor] = []
    res = wf
    for s_idx, st_bits in enumerate(plan, start=1):
        seed_offset = 100003 * s_idx
        Wr = rht_fwd(res, b_rht, seed_offset)
        sc, U = _encode_single_stage(Wr, st_bits, D_use, balanced=balanced)
        v = rht_inv(U, b_rht, seed_offset)
        V_list.append(v)
        sc_list.append(sc)
        res = res - sc[:, None] * v

    if S == 1:
        out = sc_list[0][:, None] * V_list[0]
        return (out * row_sign if row_sign is not None else out).to(W.dtype)

    def _solve_gram_f16(Vs: List[torch.Tensor]) -> torch.Tensor:
        V_stack = torch.stack(Vs, dim=1)  # (N, S, K)
        G = torch.bmm(V_stack, V_stack.transpose(1, 2))  # (N, S, S)
        # tiny diagonal Tikhonov guard for zero-norm rows
        eye = torch.eye(S, device=wf.device, dtype=torch.float32)[None, :, :]
        G = G + 1e-12 * eye
        rhs = torch.bmm(V_stack, wf[:, :, None])  # (N, S, 1)
        alpha = torch.linalg.solve(G, rhs).squeeze(-1)  # (N, S)
        return alpha.to(torch.float16).float()

    if joint_ls or alt_sweeps > 0:
        alpha = _solve_gram_f16(V_list)
        for _ in range(alt_sweeps):
            for j in range(S):
                target = wf.clone()
                for o in range(S):
                    if o != j:
                        target = target - alpha[:, o : o + 1] * V_list[o]
                seed_offset = 100003 * (j + 1)
                Wr = rht_fwd(target, b_rht, seed_offset)
                _, U = _encode_single_stage(Wr, plan[j], D_use, balanced=balanced)
                V_list[j] = rht_inv(U, b_rht, seed_offset)
                alpha = _solve_gram_f16(V_list)
        rec = torch.zeros_like(wf)
        for j in range(S):
            rec = rec + alpha[:, j : j + 1] * V_list[j]
        return (rec * row_sign if row_sign is not None else rec).to(W.dtype)

    rec = torch.zeros_like(wf)
    for j in range(S):
        rec = rec + sc_list[j][:, None] * V_list[j]
    return (rec * row_sign if row_sign is not None else rec).to(W.dtype)


def allocate_lagrangian(
    options_per_unit: Sequence[Sequence[Tuple[float, float]]],
    budget_bytes: float,
) -> Tuple[List[int], float, float]:
    """Lagrangian supporting-line discrete allocator (Everett).

    Each unit i has options [(loss_ik, bytes_ik), ...] ordered by increasing bytes_ik.
    Finds the supporting price mu >= 0 via binary search so total bytes <= budget_bytes,
    then fills any residual byte slack greedily by best marginal (-dLoss / dBytes).
    Returns (chosen_indices, total_bytes, total_loss).
    """
    n = len(options_per_unit)

    def solve_mu(mu: float) -> Tuple[List[int], float, float]:
        chosen = []
        tb = 0.0
        tl = 0.0
        for opts in options_per_unit:
            best_k = 0
            best_v = opts[0][0] + mu * opts[0][1]
            for k in range(1, len(opts)):
                v = opts[k][0] + mu * opts[k][1]
                if v < best_v:
                    best_v = v
                    best_k = k
            chosen.append(best_k)
            tl += opts[best_k][0]
            tb += opts[best_k][1]
        return chosen, tb, tl

    # Check extremes
    c_min, b_min, l_min = solve_mu(1e30)
    if b_min >= budget_bytes:
        return c_min, b_min, l_min
    c_max, b_max, l_max = solve_mu(0.0)
    if b_max <= budget_bytes:
        return c_max, b_max, l_max

    # Bracket mu: high mu -> small bytes, low mu -> large bytes
    lo, hi = 0.0, 1.0
    while solve_mu(hi)[1] > budget_bytes:
        hi *= 4.0
        if hi > 1e30:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, tb, _ = solve_mu(mid)
        if tb > budget_bytes:
            lo = mid
        else:
            hi = mid

    chosen, tb, tl = solve_mu(hi)
    # Tie-breaking / residual slack greedy upgrade by steepest -dLoss / dBytes
    while True:
        best_ratio = 0.0
        best_move = None
        slack = budget_bytes - tb
        for i, opts in enumerate(options_per_unit):
            k0 = chosen[i]
            l0, b0 = opts[k0]
            for k1 in range(k0 + 1, len(opts)):
                l1, b1 = opts[k1]
                db = b1 - b0
                if db <= slack and db > 0:
                    dl = l0 - l1
                    ratio = dl / db
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_move = (i, k1, db, dl)
        if best_move is None:
            break
        i, k1, db, dl = best_move
        chosen[i] = k1
        tb += db
        tl -= dl
    return chosen, tb, tl

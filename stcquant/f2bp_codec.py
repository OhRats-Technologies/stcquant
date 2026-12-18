"""Dual-primitive composable F2BP-{1,2} codec, Triton encoders, and zero-dataset allocator.

Implements the verified results of STCQuant/F2BPStageAllocation.lean and
STCQuant/F2BPBreakthrough.lean:
  - F2BP-2 (nu=6, 6 mma.b1 planes, balanced s_init=3, zero-carry)
  - F2BP-1 (nu=6, 6 mma.b1 planes, balanced s_init=1, zero-carry)
  - Minimal-stage parity decomposition R = a + 2*b (a = R % 2, b = R // 2)
  - Fresh per-stage 2-round RHT re-isotropization
  - Joint S x S Gram least-squares scale projection (FP16 scales)
  - Optional alternating multi-stage coordinate descent
  - Exact byte accounting and Lagrangian supporting-line allocation
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from stcquant.triton_kernels import _load_generated_triton_module

# Verified nu6_400 (2 payload bits/weight, 6 mma.b1 planes, 64 states)
F2BP2_MASKS = np.array([5442, 5441, 5380, 1044, 5184, 1348], dtype=np.uint32)
F2BP2_LEVELS = np.array([
    0.6983228630246261,
    0.4042140335893276,
    0.3750915985473308,
    0.3681861609577376,
    0.36289190556234896,
    0.22031256308358704,
], dtype=np.float64)
F2BP2_S_INIT = 3  # reduces t=0 frozen bias from +1.3265 to +0.1357 at 0 bit cost

# Verified nu6_r1 (1 payload bit/weight, 6 mma.b1 planes, 64 states)
F2BP1_MASKS = np.array([85, 97, 110, 71, 36, 56], dtype=np.uint32)
F2BP1_LEVELS = np.array([
    0.5356400012969971,
    0.40602999925613403,
    0.35813000798225403,
    0.3361699879169464,
    0.21005000174045563,
    0.13555000722408295,
], dtype=np.float64)
F2BP1_S_INIT = 1  # t=0 frozen bias = -0.0125 at 0 bit cost

_RHT_SIGNS: Dict[Tuple[int, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_KERN_CACHE: Dict[Tuple[str, int], Tuple] = {}


def largest_pow2_divisor(n: int, cap: Optional[int] = None) -> int:
    b = n & -n
    if cap is not None:
        while b > cap:
            b //= 2
    return b


@torch.no_grad()
def fwht_gpu(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)


def get_rht_signs(n: int, device: torch.device, seed_offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (n, str(device), seed_offset)
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device="cpu").manual_seed(7 + n + seed_offset)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]


@torch.no_grad()
def rht_fwd(w: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, w.device, seed_offset)
    y = w.reshape(-1, b)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(w)


@torch.no_grad()
def rht_inv(y: torch.Tensor, b: int, seed_offset: int = 0) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, y.device, seed_offset)
    w = y.reshape(-1, b)
    w = fwht_gpu(w) * s2
    w = fwht_gpu(w) * s1
    return w.reshape_as(y)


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


def get_f2bp2_kernel(s_init: int = F2BP2_S_INIT):
    key = ("f2bp2", s_init)
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    nu = 6
    S = 1 << nu
    lv = _level_table(F2BP2_LEVELS)
    c0 = abs(float(F2BP2_LEVELS[0]))
    r = [(float(lv[2 * k]) + float(lv[2 * k + 1])) / 2.0 for k in range(32)]

    def spread(ci):
        return sum(((ci >> i) & 1) << (2 * i) for i in range(nu + 1))

    y0 = _plane_index(np.array([spread(v) for v in range(2 * S)], dtype=np.uint32), F2BP2_MASKS)
    nw = (S + 31) // 32
    used = sorted({int(y0[ci] >> 1) for ci in range(2 * S)})

    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def f2bp2_kernel(ZT, Y0T, LVT, CODE, YOUT, BP, ZU, UU, N, NS, T, BLOCK_N: tl.constexpr):",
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
    tag = f"f2bp2_nu6_si{s_init}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (
        mod.f2bp2_kernel,
        nw,
        torch.tensor(y0, dtype=torch.int32, device="cuda"),
        torch.tensor(lv, dtype=torch.float32, device="cuda"),
    )
    _KERN_CACHE[key] = res
    return res


def get_f2bp1_kernel(s_init: int = F2BP1_S_INIT):
    key = ("f2bp1", s_init)
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    nu = 6
    S = 1 << nu
    lv = _level_table(F2BP1_LEVELS)
    ti_arr = np.arange(2 * S, dtype=np.uint32)
    y0 = _plane_index(ti_arr, F2BP1_MASKS)
    nw = (S + 31) // 32
    used = sorted({int(y0[ci]) for ci in range(2 * S)})

    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def f2bp1_kernel(ZT, Y0T, LVT, CODE, YOUT, BP, ZU, UU, N, NS, T, BLOCK_N: tl.constexpr):",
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
    tag = f"f2bp1_nu6_si{s_init}"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (
        mod.f2bp1_kernel,
        nw,
        torch.tensor(y0, dtype=torch.int32, device="cuda"),
        torch.tensor(lv, dtype=torch.float32, device="cuda"),
    )
    _KERN_CACHE[key] = res
    return res


@torch.no_grad()
def _encode_single_stage(Wr: torch.Tensor, stage_bits: int, D_c: int, balanced: bool = True):
    """Run one F2BP-1 or F2BP-2 zero-carry chunked stage on rotated rows Wr (N, K)."""
    import triton

    N, K = Wr.shape
    assert K % D_c == 0 and D_c % 128 == 0
    C_chunks = K // D_c
    if stage_bits == 2:
        kern = get_f2bp2_kernel(F2BP2_S_INIT if balanced else 0)
    elif stage_bits == 1:
        kern = get_f2bp1_kernel(F2BP1_S_INIT if balanced else 0)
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
    return sc.to(torch.float16).float(), U


def stage_plan_for_rate(rate_bits: int) -> List[int]:
    """Minimal-stage parity decomposition R = 2*b + a (STCQuant.F2BPBreakthrough)."""
    if rate_bits <= 0:
        return []
    b = rate_bits // 2
    a = rate_bits % 2
    return [2] * b + ([1] if a else [])


@torch.no_grad()
def encode_reconstruct_f2bp(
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

    Uses minimal-stage F2BP-{1,2} decomposition with fresh per-stage RHT,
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


@torch.no_grad()
def quant_int_rot(W: torch.Tensor, bits: int, group_size: int = 128, rotate: bool = True) -> torch.Tensor:
    """Data-free symmetric RTN quantization with optional RHT-group rotation.

    Matches Dead End #48 int6rot_rtn (bits=6, group_size=128, rotate=True) and
    int8 per-row (bits=8, group_size=0, rotate=False).
    """
    wf = W.float()
    N, K = wf.shape
    qmax = (1 << (bits - 1)) - 1
    if group_size > 0 and K % group_size == 0:
        y = rht_fwd(wf, group_size, 0) if rotate else wf
        yg = y.reshape(N, K // group_size, group_size)
        sc = (yg.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12).to(torch.float16).float()
        yq = (yg / sc).round().clamp(-qmax, qmax) * sc
        yr = yq.reshape(N, K)
        rec = rht_inv(yr, group_size, 0) if rotate else yr
        return rec.to(W.dtype)
    else:
        y = rht_fwd(wf, largest_pow2_divisor(K), 0) if rotate else wf
        sc = (y.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-12).to(torch.float16).float()
        yr = (y / sc).round().clamp(-qmax, qmax) * sc
        rec = rht_inv(yr, largest_pow2_divisor(K), 0) if rotate else yr
        return rec.to(W.dtype)


def f2bp_tensor_bytes(numel: int, rows: int, rate_bits: int) -> int:
    """Exact stored bytes for an F2BP-{1,2} tensor: payload bits + FP16 row scale per stage."""
    plan = stage_plan_for_rate(rate_bits)
    stages = len(plan)
    payload_bytes = (numel * rate_bits + 7) // 8
    scale_bytes = rows * stages * 2  # FP16 per row per stage
    return payload_bytes + scale_bytes


def int_rot_tensor_bytes(numel: int, rows: int, bits: int, group_size: int = 128) -> int:
    """Exact stored bytes for symmetric int{bits} with FP16 per-group or per-row scale."""
    payload_bytes = (numel * bits + 7) // 8
    if group_size > 0:
        scale_bytes = (numel // group_size) * 2
    else:
        scale_bytes = rows * 2
    return payload_bytes + scale_bytes


def allocate_lagrangian(
    options_per_unit: Sequence[Sequence[Tuple[float, float]]],
    budget_bytes: float,
) -> Tuple[List[int], float, float]:
    """Lagrangian supporting-line discrete allocator (weighted_stage_supporting_line_optimal).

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


def _frac_f2bp_table(m: int, nu: int = 6, P: int = 6, seed: int = 42) -> np.ndarray:
    """Deterministic GF(2)-linear rate-1/m codebook Y[2*S, m] scaled by Shannon
    backward test-channel std sigma_tc = sqrt(1 - 4^(-1/m))."""
    n_trans = 1 << (nu + 1)
    rng = np.random.default_rng(seed + 997 * m + 31 * nu)
    win = np.arange(n_trans, dtype=np.uint32)
    w_p = np.array([0.53564, 0.40603, 0.35813, 0.33617, 0.21005, 0.13555], dtype=np.float64)
    w_p = w_p / np.linalg.norm(w_p)
    Y = np.zeros((n_trans, m), dtype=np.float64)
    for j in range(m):
        masks = rng.integers(1, n_trans, size=P, dtype=np.uint32)
        val = np.zeros(n_trans, dtype=np.float64)
        for p_idx in range(P):
            v = win & masks[p_idx]
            par = np.zeros(n_trans, dtype=np.int32)
            for bit in range(nu + 1):
                par ^= ((v >> np.uint32(bit)) & np.uint32(1)).astype(np.int32)
            val += w_p[p_idx] * (1.0 - 2.0 * par)
        Y[:, j] = val
    sigma_tc = math.sqrt(1.0 - 4.0 ** (-1.0 / m))
    return (Y * sigma_tc).astype(np.float32)


def get_f2bp_frac_kernel(m: int):
    """Compiled Triton nu=6 (64-state) zero-carry Viterbi kernel for Rate-1/m F2BP."""
    assert m in (2, 4, 8), f"Unsupported fractional denominator m={m}"
    key = ("f2bp_frac", m)
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    nu = 6
    S = 1 << nu
    nw = (S + 31) // 32
    Y = _frac_f2bp_table(m, nu=nu)  # (128, m)
    Y_sq = np.sum(Y * Y, axis=1).astype(np.float32)

    ln = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def f2bp_frac_m{m}_kernel(ZT, YT, TIOUT, BP, N, NS, T_STEPS, BLOCK_N: tl.constexpr):",
        "    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    rm = row < N",
    ]
    for sg in range(S):
        ln.append(f"    c{sg} = tl.full([BLOCK_N], {0.0 if sg == 0 else 1e20}, tl.float32)")
    ln.append("    for t in range(0, T_STEPS):")
    for j in range(m):
        ln.append(f"        z{j} = tl.load(ZT + (t * {m} + {j}) * NS + row, mask=rm, other=0.0)")
    for w in range(nw):
        ln.append(f"        bw{w} = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for sg in range(S):
        p0 = sg >> 1
        p1 = p0 | (1 << (nu - 1))
        t0 = (p0 << 1) | (sg & 1)
        t1 = (p1 << 1) | (sg & 1)
        dot0 = " + ".join(f"z{j} * ({float(-2.0 * Y[t0, j])!r})" for j in range(m))
        dot1 = " + ".join(f"z{j} * ({float(-2.0 * Y[t1, j])!r})" for j in range(m))
        ln.append(f"        v0 = c{p0} + ({float(Y_sq[t0])!r}) + {dot0}")
        ln.append(f"        v1 = c{p1} + ({float(Y_sq[t1])!r}) + {dot1}")
        ln.append(f"        tk = v1 < v0; n{sg} = tl.where(tk, v1, v0)")
        ln.append(f"        bw{sg // 32} = bw{sg // 32} | (tk.to(tl.uint32) << {sg % 32})")
    for sg in range(S):
        ln.append(f"        c{sg} = n{sg}")
    for w in range(nw):
        ln.append(f"        tl.store(BP + (t * {nw} + {w}) * NS + row, bw{w}, mask=rm)")
    ln.append("    best = c0; cur = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sg in range(1, S):
        ln.append(f"    tk = c{sg} < best; best = tl.where(tk, c{sg}, best); cur = tl.where(tk, {sg}, cur)")
    ln += [
        "    for step in range(0, T_STEPS):",
        "        t = T_STEPS - 1 - step",
        "        wsel = cur >> 5",
        f"        bwv = tl.load(BP + (t * {nw} + wsel) * NS + row, mask=rm, other=0)",
        "        a = (bwv >> (cur & 31).to(tl.uint32)) & 1",
        f"        prev = (cur >> 1) | (a.to(tl.int32) << {nu - 1})",
        "        ti = (prev << 1) | (cur & 1)",
        "        tl.store(TIOUT + t * NS + row, ti.to(tl.uint8), mask=rm)",
        "        cur = prev",
    ]
    tag = f"f2bp_frac_m{m}_nu6"
    mod = _load_generated_triton_module(tag, f"{tag}.py", "\n".join(ln) + "\n")
    res = (
        getattr(mod, f"f2bp_frac_m{m}_kernel"),
        nw,
        torch.tensor(Y, dtype=torch.float32, device="cuda"),
    )
    _KERN_CACHE[key] = res
    return res


@torch.no_grad()
def encode_reconstruct_f2bp_frac(
    W: torch.Tensor,
    m: int,
    b_rht: int = 0,
    D_c: int = 512,
    const_scale: bool = True,
    alt_row_sign: bool = True,
) -> torch.Tensor:
    """Encode and reconstruct 2D weight matrix W (N, K) at fractional rate R = 1/m bpw
    using a nu=6 GF(2)-linear bitplane trellis with exact Shannon backward test-channel scaling."""
    import triton
    N, K = W.shape
    if b_rht <= 0:
        b_rht = largest_pow2_divisor(K)
    D_use = min(D_c, b_rht)
    assert D_use % m == 0 and K % D_use == 0
    C_chunks = K // D_use
    T_steps = D_use // m
    kern, nw, Yt = get_f2bp_frac_kernel(m)

    wf = W.float()
    if alt_row_sign:
        row_sign = torch.where((torch.arange(N, device=W.device) & 1) == 0, 1.0, -1.0)[:, None]
        wfs = wf * row_sign
    else:
        wfs = wf

    so = 100003 * 1
    Wr = rht_fwd(wfs, b_rht, so)
    rms = Wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = (Wr / rms).reshape(N * C_chunks, D_use).contiguous()
    Nc = N * C_chunks
    NS = Nc + 32 if (Nc % 512 == 0) else Nc
    ZT = torch.empty((D_use, NS), dtype=torch.float32, device=W.device)
    ZT[:, :Nc] = Xn.t()
    ti_out = torch.empty((T_steps, NS), dtype=torch.uint8, device=W.device)
    bp = torch.empty((T_steps * nw, NS), dtype=torch.int32, device=W.device)

    bn = 64
    kern[(triton.cdiv(Nc, bn),)](ZT, Yt, ti_out, bp, Nc, NS, T_steps, BLOCK_N=bn, num_warps=2)
    U = Yt[ti_out[:, :Nc].t().long()].reshape(N, K)
    if const_scale:
        sc = (Wr * U).sum() / U.pow(2).sum().clamp_min(1e-12)
        rec = rht_inv(sc * U, b_rht, so)
    else:
        sc = ((Wr * U).sum(dim=1) / U.pow(2).sum(dim=1).clamp_min(1e-12)).to(torch.float16).float()
        rec = rht_inv(sc[:, None] * U, b_rht, so)
    if alt_row_sign:
        rec = rec * row_sign
    return rec.to(W.dtype)


def f2bp_frac_tensor_bytes(numel: int, n_rows: int, m: int, const_scale: bool = True) -> int:
    """Exact byte cost for Rate-1/m F2BP tensor (0 per-row scale bytes when const_scale=True)."""
    payload = numel // (8 * m)
    scale = 4 if const_scale else (n_rows * 2)
    return payload + scale

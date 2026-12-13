"""
Dimension-Generic Dual-Split Tail-Biting Triton Kernels (S = 16, 64)
====================================================================
Isolated GPU kernel generation for exact Dual Midpoint Potential Splitting:
  1. `tb_split_s{S}_kernel`: computes midpoint potential phi = (B_M - F_M) / 2,
     lower bounds L_phi(s) for all S cyclic states, and checks midpoint-match
     optimality at s* = argmin L_phi.
  2. `tb_cost_s{S}_kernel`: evaluates exact closed-loop cost C(s_0) for surviving
     uncertified candidates after (1 + tol_delta) pruning.
  3. `tb_trace_s{S}_kernel`: reconstructs the winning closed-loop path u and
     exact triangular energy K(u).

Dimension D and midpoint M are runtime int32 arguments so each state count S
compiles once for all dimensions.
"""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

from .trellis import build_trellis_tables

try:
    import triton
    import triton.language as tl  # noqa: F401

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_KERNEL_CACHE: dict[int, tuple[object, object, object]] = {}


def _load_generated_triton_module(name: str, filename: str, src: str):
    cache_dir = Path(tempfile.gettempdir()) / "opq_triton_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fpath = cache_dir / filename
    if not fpath.exists() or fpath.read_text() != src:
        fpath.write_text(src)
    spec = importlib.util.spec_from_file_location(name, str(fpath))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def get_triton_tb_kernels(nu: int):
    """Return cached (k_split, k_cost, k_trace) Triton kernels for nu in {4, 6}, else None."""
    if nu in _KERNEL_CACHE:
        return _KERNEL_CACHE[nu]
    if not HAS_TRITON or nu not in (4, 6):
        return None
    S = 1 << nu
    use_hi = S > 32
    prev_s, prev_c, next_s, next_c = build_trellis_tables(nu)

    def emit_coset_dists(indent: str) -> list[str]:
        return [
            f"{indent}z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
            f"{indent}u0 = 4.0 * tl.floor((z - 0.5) * 0.25 + 0.5) + 0.5",
            f"{indent}u1 = 4.0 * tl.floor((z - 1.5) * 0.25 + 0.5) + 1.5",
            f"{indent}u2 = 4.0 * tl.floor((z - 2.5) * 0.25 + 0.5) + 2.5",
            f"{indent}u3 = 4.0 * tl.floor((z - 3.5) * 0.25 + 0.5) + 3.5",
            f"{indent}d0 = (z - u0) * (z - u0)",
            f"{indent}d1 = (z - u1) * (z - u1)",
            f"{indent}d2 = (z - u2) * (z - u2)",
            f"{indent}d3 = (z - u3) * (z - u3)",
        ]

    def emit_bp_extract(indent: str, cur_var: str, lo_ptr: str, hi_ptr: str, bp_offs: str) -> list[str]:
        if not use_hi:
            return [
                f"{indent}bp = tl.load({lo_ptr} + {bp_offs}, mask=mask, other=0)",
                f"{indent}b = ((bp >> {cur_var}.to(tl.uint32)) & 1).to(tl.int32)",
            ]
        return [
            f"{indent}b_lo = tl.load({lo_ptr} + {bp_offs}, mask=mask, other=0)",
            f"{indent}b_hi = tl.load({hi_ptr} + {bp_offs}, mask=mask, other=0)",
            f"{indent}is_hi = {cur_var} >= 32",
            f"{indent}sh = tl.where(is_hi, {cur_var} - 32, {cur_var}).to(tl.uint32)",
            f"{indent}bp = tl.where(is_hi, b_hi, b_lo)",
            f"{indent}b = ((bp >> sh) & 1).to(tl.int32)",
        ]

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def tb_split_s{S}_kernel(",
        "    Z_ptr, L_ptr, U_ptr, K_ptr, DONE_ptr, SSTAR_ptr,",
        "    FM_ptr, PHI_ptr, B1_ptr, BP1_lo_ptr, BP1_hi_ptr, BP2_lo_ptr, BP2_hi_ptr,",
        "    PREV_S_ptr, PREV_C_ptr, NEXT_S_ptr, NEXT_C_ptr,",
        "    N, D, M, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = row < N",
        "    INF = 1e30",
        "    DM = D - M",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.zeros([BLOCK_N], dtype=tl.float32)")
    lines += [
        "    for t in range(0, M):",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ps0} + d{pc0}, c{ps1} + d{pc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    for s in range(S):
        lines.append(f"    tl.store(FM_ptr + row * {S} + {s}, c{s}, mask=mask)")
    for s in range(S):
        lines.append(f"    c{s} = tl.zeros([BLOCK_N], dtype=tl.float32)")
    lines += [
        "    for step in range(0, DM):",
        "        t = D - 1 - step",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ns0, ns1 = int(next_s[s, 0]), int(next_s[s, 1])
        nc0, nc1 = int(next_c[s, 0]), int(next_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ns0} + d{nc0}, c{ns1} + d{nc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    for s in range(S):
        lines.append(f"    c{s} = 0.5 * (c{s} - tl.load(FM_ptr + row * {S} + {s}, mask=mask, other=0.0))")
        lines.append(f"    tl.store(PHI_ptr + row * {S} + {s}, c{s}, mask=mask)")
    lines += [
        "    for step in range(0, M):",
        "        t = M - 1 - step",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ns0, ns1 = int(next_s[s, 0]), int(next_s[s, 1])
        nc0, nc1 = int(next_c[s, 0]), int(next_c[s, 1])
        lines.append(f"        a0 = c{ns0} + d{nc0}")
        lines.append(f"        a1 = c{ns1} + d{nc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = row * M + t")
    lines.append("        tl.store(BP1_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP1_hi_ptr + bp_offs, bp_hi, mask=mask)")
    for s in range(S):
        lines.append(f"    tl.store(B1_ptr + row * {S} + {s}, c{s}, mask=mask)")
    for s in range(S):
        lines.append(f"    c{s} = -tl.load(PHI_ptr + row * {S} + {s}, mask=mask, other=0.0)")
    lines += [
        "    for t in range(M, D):",
        "        offs = row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        a0 = c{ps0} + d{pc0}")
        lines.append(f"        a1 = c{ps1} + d{pc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = row * DM + (t - M)")
    lines.append("        tl.store(BP2_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP2_hi_ptr + bp_offs, bp_hi, mask=mask)")
    lines.append("    best_l = tl.full([BLOCK_N], INF, dtype=tl.float32)")
    lines.append("    s_star = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for s in range(S):
        lines.append(f"    lv = tl.load(B1_ptr + row * {S} + {s}, mask=mask, other=0.0) + c{s}")
        lines.append(f"    tl.store(L_ptr + row * {S} + {s}, lv, mask=mask)")
        lines.append("    lt = lv < best_l")
        lines.append("    best_l = tl.where(lt, lv, best_l)")
        lines.append(f"    s_star = tl.where(lt, {s}, s_star)")
    lines += [
        "    tl.store(SSTAR_ptr + row, s_star, mask=mask)",
        "    cur1 = s_star",
        "    K_acc = tl.zeros([BLOCK_N], dtype=tl.int64)",
        "    for t in range(0, M):",
        "        bp_offs = row * M + t",
        *emit_bp_extract("        ", "cur1", "BP1_lo_ptr", "BP1_hi_ptr", "bp_offs"),
        "        idx = cur1 * 2 + b",
        "        coset = tl.load(NEXT_C_ptr + idx, mask=mask, other=0)",
        "        cur1 = tl.load(NEXT_S_ptr + idx, mask=mask, other=0)",
        "        offs = row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        tl.store(U_ptr + offs, u, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    cur2 = s_star",
        "    for step in range(0, DM):",
        "        t = D - 1 - step",
        "        bp_offs = row * DM + (t - M)",
        *emit_bp_extract("        ", "cur2", "BP2_lo_ptr", "BP2_hi_ptr", "bp_offs"),
        "        idx = cur2 * 2 + b",
        "        coset = tl.load(PREV_C_ptr + idx, mask=mask, other=0)",
        "        cur2 = tl.load(PREV_S_ptr + idx, mask=mask, other=0)",
        "        offs = row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        tl.store(U_ptr + offs, u, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    tl.store(K_ptr + row, K_acc, mask=mask)",
        "    done = (cur1 == cur2).to(tl.int8)",
        "    tl.store(DONE_ptr + row, done, mask=mask)",
        "",
        "@triton.jit",
        f"def tb_cost_s{S}_kernel(",
        "    Z_ptr, VEC_ptr, S0_ptr, COST_ptr,",
        "    N_items, D, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    item = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = item < N_items",
        "    v_row = tl.load(VEC_ptr + item, mask=mask, other=0)",
        "    s0 = tl.load(S0_ptr + item, mask=mask, other=0)",
        "    INF = 1e30",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.where(s0 == {s}, 0.0, INF)")
    lines += [
        "    for t in range(0, D):",
        "        offs = v_row * stride_n + t",
        *emit_coset_dists("        "),
    ]
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        n{s} = tl.minimum(c{ps0} + d{pc0}, c{ps1} + d{pc1})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("    out_c = tl.full([BLOCK_N], INF, dtype=tl.float32)")
    for s in range(S):
        lines.append(f"    out_c = tl.where(s0 == {s}, c{s}, out_c)")
    lines += [
        "    tl.store(COST_ptr + item, out_c, mask=mask)",
        "",
        "@triton.jit",
        f"def tb_trace_s{S}_kernel(",
        "    Z_ptr, SRC_ptr, DST_ptr, S0_ptr, FLIP_ptr, U_ptr, K_ptr, BP_lo_ptr, BP_hi_ptr,",
        "    PREV_S_ptr, PREV_C_ptr,",
        "    N_items, D, stride_n, BLOCK_N: tl.constexpr",
        "):",
        "    pid = tl.program_id(0)",
        "    item = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    mask = item < N_items",
        "    src_row = tl.load(SRC_ptr + item, mask=mask, other=0)",
        "    dst_row = tl.load(DST_ptr + item, mask=mask, other=0)",
        "    s0 = tl.load(S0_ptr + item, mask=mask, other=0)",
        "    flip = tl.load(FLIP_ptr + item, mask=mask, other=0) != 0",
        "    INF = 1e30",
    ]
    for s in range(S):
        lines.append(f"    c{s} = tl.where(s0 == {s}, 0.0, INF)")
    lines += [
        "    for t in range(0, D):",
        "        offs = src_row * stride_n + t",
        *emit_coset_dists("        "),
        "        bp_lo = tl.zeros([BLOCK_N], dtype=tl.uint32)",
    ]
    if use_hi:
        lines.append("        bp_hi = tl.zeros([BLOCK_N], dtype=tl.uint32)")
    for s in range(S):
        ps0, ps1 = int(prev_s[s, 0]), int(prev_s[s, 1])
        pc0, pc1 = int(prev_c[s, 0]), int(prev_c[s, 1])
        lines.append(f"        a0 = c{ps0} + d{pc0}")
        lines.append(f"        a1 = c{ps1} + d{pc1}")
        lines.append("        ch = a1 < a0")
        lines.append(f"        n{s} = tl.where(ch, a1, a0)")
        if s < 32:
            lines.append(f"        bp_lo = bp_lo | (ch.to(tl.uint32) << {s})")
        else:
            lines.append(f"        bp_hi = bp_hi | (ch.to(tl.uint32) << {s - 32})")
    for s in range(S):
        lines.append(f"        c{s} = n{s}")
    lines.append("        bp_offs = item * D + t")
    lines.append("        tl.store(BP_lo_ptr + bp_offs, bp_lo, mask=mask)")
    if use_hi:
        lines.append("        tl.store(BP_hi_ptr + bp_offs, bp_hi, mask=mask)")
    lines += [
        "    cur_s = s0",
        "    K_acc = tl.zeros([BLOCK_N], dtype=tl.int64)",
        "    for step in range(0, D):",
        "        t = D - 1 - step",
        "        bp_offs = item * D + t",
        *emit_bp_extract("        ", "cur_s", "BP_lo_ptr", "BP_hi_ptr", "bp_offs"),
        "        idx = cur_s * 2 + b",
        "        coset = tl.load(PREV_C_ptr + idx, mask=mask, other=0)",
        "        cur_s = tl.load(PREV_S_ptr + idx, mask=mask, other=0)",
        "        offs = src_row * stride_n + t",
        "        z = tl.load(Z_ptr + offs, mask=mask, other=0.0)",
        "        off = 0.5 + coset.to(tl.float32)",
        "        u = 4.0 * tl.floor((z - off) * 0.25 + 0.5) + off",
        "        u_out = tl.where(flip, -u, u)",
        "        tl.store(U_ptr + dst_row * D + t, u_out, mask=mask)",
        "        v_abs = tl.floor(2.0 * tl.abs(u) + 0.5).to(tl.int64)",
        "        K_acc = K_acc + ((v_abs * v_abs - 1) >> 3)",
        "    tl.store(K_ptr + dst_row, K_acc, mask=mask)",
    ]

    mod = _load_generated_triton_module(
        f"opq_tb_rt_s{S}", f"tb_rt_s{S}.py", "\n".join(lines) + "\n"
    )
    kerns = (
        getattr(mod, f"tb_split_s{S}_kernel"),
        getattr(mod, f"tb_cost_s{S}_kernel"),
        getattr(mod, f"tb_trace_s{S}_kernel"),
    )
    _KERNEL_CACHE[nu] = kerns
    return kerns

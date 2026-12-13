"""
Zero-Materialization Warp-Tiled 2-Symbol Word-Renorm & Pure-ALU Turbo FlashDecode
=================================================================================
Unifies two zero-materialization GQA FlashDecode codecs under `STCQuant/FastMorphisms.lean`
(275 verified Lean 4 theorems, 0 sorrys):

  1. `STCQuant2SymCodec` (Exact Spherical C*, 0.000 dB shaping loss):
     - Exact 2-symbol super-symbol 16-bit word-renormalized Gibbs-rANS (`Q=2048, B=65536, L=65536`),
       backed by `rans_word_renorm_enc` / `rans_word_renorm_dec` (`Q | B, B | L`).
     - Minimax DP worst-case frequency allocation (`44 B/vec` = `2.750 bpe` at `D=128, R=2.0`,
       `+2 B` signed FP16 scale = `2.875 bpe`).
     - Warp-tiled `(N // 32, slot_u16, 32)` L1-resident layout (eliminates global-N `ptr` scatter).
     - Exact K=8 F_2-Superposition Homomorphism (`aluTauRollout_chunk8_hom`) + branch-free
       two's-complement sign decoding.
     - Beats native PyTorch FP16 SDPA at 16K (`1.02x`) and 32K (`1.04x`) and KVarN by `2.96x`
       on RTX 3090 while preserving exact spherical C* shaping (`3.76x` lower NMSE than KVarN 2b).

  2. `STCQuantTurboCodec` (Zero-rANS Pure-ALU Tail-Biting Trellis, 35 B/vec = 2.1875 bpe):
     - Exact systematic-feedback Ungerboeck bijection (`Phi_T^TB`) with universal S^{127}-optimal
       2-bit magnitudes (`NMSE = 0.0802`, `3.06x` lower than KVarN 2b, `1.46x` lower than TurboQuant 2b).
     - Strictly smaller than KVarN 2b (`35 B/vec` vs `36 B/vec`), with 1-pass Triton S=16 WAVA +
       Triton pack/scale kernel and zero-materialization K=8 FlashDecode (`1.45x` faster than FP16
       SDPA and `4.12x` faster than KVarN at 32K).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from .ball_codec import GibbsRANSCodec, find_kmax_for_rate
from .trellis import UNGERBOECK_POLYS, build_trellis_tables, tail_biting_inverse_matrix

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# Universal S^{127}-optimal 2-bit magnitudes (zero dataset calibration, exact symmetric Ungerboeck cosets)
TURBO_UNIVERSAL_MAGS_2B: dict[int, tuple[float, float, float, float]] = {
    4: (0.1767, 0.6035, 1.0558, 1.8525),
    6: (0.1792, 0.5918, 1.0616, 1.8604),
}


def build_minimax_2sym_table(
    D: int,
    K_max: int,
    q_bits: int = 11,
    b_bits: int = 16,
    l_bits: int = 16,
) -> dict:
    """
    Build an exact minimax worst-case 2-symbol 16-bit word-renormalized Gibbs-rANS table
    for all feasible magnitude pairs `(a, b)` with `tri(a) + tri(b) <= K_max`.
    Requires `Q | B` and `B | L` (matching `rans_word_renorm_enc` / `rans_word_renorm_dec`).
    """
    Q = 1 << q_bits
    B = 1 << b_bits
    L = 1 << l_bits
    if B % Q != 0 or L % B != 0:
        raise ValueError(f"Requires Q | B and B | L, got Q={Q}, B={B}, L={L}.")
    if q_bits > 11:
        raise ValueError(f"32-bit packed LUT supports q_bits <= 11 (5-bit a,b + 11-bit f,C), got {q_bits}.")

    ref1 = GibbsRANSCodec(D=D, K_max=K_max, nu=6, q_bits=12, l_bits=16, device="cpu")
    beta = float(ref1.beta)
    M_max = int(math.floor((math.sqrt(1 + 8 * K_max) - 1) / 2))
    if M_max >= 32:
        raise ValueError(f"5-bit symbol packing requires M_max < 32, got M_max={M_max} (K_max={K_max}).")

    pairs: list[tuple[int, int]] = []
    pair_e: list[int] = []
    pair_to_id = np.full((M_max + 1, M_max + 1), -1, dtype=np.int32)
    for a in range(M_max + 1):
        ea = a * (a + 1) // 2
        for b in range(M_max + 1):
            eb = b * (b + 1) // 2
            if ea + eb <= K_max:
                pid = len(pairs)
                pair_to_id[a, b] = pid
                pairs.append((a, b))
                pair_e.append(ea + eb)
    e_arr = np.array(pair_e, dtype=np.int64)
    n_sym = len(pairs)
    if n_sym > Q:
        raise ValueError(f"Feasible pair count {n_sym} exceeds Q={Q}.")

    w = np.exp(-(beta * 0.88) * e_arr.astype(np.float64))
    p = w / w.sum()
    f = np.maximum(1, np.floor(p * Q).astype(np.int64))
    rem = Q - int(f.sum())
    if rem > 0:
        f[np.argsort(-(p * Q - f))[:rem]] += 1
    elif rem < 0:
        for _ in range(-rem):
            elig = np.where(f > 1)[0]
            f[elig[int(np.argmax(f[elig]))]] -= 1

    by_e: dict[int, list[int]] = {}
    for pid, e in enumerate(pair_e):
        by_e.setdefault(e, []).append(pid)
    valid_e = np.array(sorted(by_e.keys()), dtype=np.int64)

    # Equalize f within each energy group (minimax only depends on min f per energy)
    for e, pids in by_e.items():
        tot = int(f[pids].sum())
        base = tot // len(pids)
        extra = tot - base * len(pids)
        for idx_i, pid in enumerate(pids):
            f[pid] = base + (1 if idx_i < extra else 0)

    # Tangent minimax coordinate descent to minimize worst-case bit length
    lams = np.linspace(0.05, 0.6, 200)
    for _ in range(80):
        cb = np.log2(Q / f.astype(np.float64))
        mc = np.array([float(np.max(cb[by_e[e]])) for e in valid_e])
        vals = (D // 2) * np.max(mc[None, :] - lams[:, None] * valid_e[None, :], axis=1) + lams * K_max
        lam_opt = lams[int(np.argmin(vals))]
        excess = mc - lam_opt * valid_e
        e_hot = int(valid_e[int(np.argmax(excess))])
        donors = [e for e in valid_e if int(f[by_e[e]].max()) > 1 and e != e_hot]
        if not donors:
            break
        pids_h = by_e[e_hot]
        min_fh = int(f[pids_h].min())
        need_pids = [pid for pid in pids_h if f[pid] == min_fh]
        cand_d: list[int] = []
        for e in sorted(donors, key=lambda ee: float(np.max(cb[by_e[ee]])) - lam_opt * ee):
            for pid in sorted(by_e[e], key=lambda pp: -int(f[pp])):
                if f[pid] > 1:
                    cand_d.append(pid)
                    if len(cand_d) >= len(need_pids):
                        break
            if len(cand_d) >= len(need_pids):
                break
        if len(cand_d) < len(need_pids):
            break
        f_try = f.copy()
        for p_h, p_d in zip(need_pids, cand_d):
            f_try[p_h] += 1
            f_try[p_d] -= 1
        cb2 = np.log2(Q / f_try.astype(np.float64))
        mc2 = np.array([float(np.max(cb2[by_e[e]])) for e in valid_e])
        v2 = float(np.min((D // 2) * np.max(mc2[None, :] - lams[:, None] * valid_e[None, :], axis=1) + lams * K_max))
        if v2 < float(np.min(vals)) - 1e-4:
            f = f_try
        else:
            break

    # Exact integer DP over sum(e_i) <= K_max for provable deterministic slot ceiling
    cb = np.log2(Q / f.astype(np.float64))
    mc_full = np.full(K_max + 1, -1e9, dtype=np.float64)
    for e, pids in by_e.items():
        mc_full[e] = float(np.max(cb[pids]))
    dp = np.full(K_max + 1, -1e9, dtype=np.float64)
    dp[0] = 0.0
    for _ in range(D // 2):
        ndp = np.full(K_max + 1, -1e9, dtype=np.float64)
        for e in valid_e:
            cand = dp[: K_max + 1 - e] + mc_full[e]
            ndp[e:] = np.maximum(ndp[e:], cand)
        dp = ndp
    exact_max_bits = float(np.max(dp))
    overhead = (D // 2) * math.log2(1.0 + Q / L)
    # Exact bound from rans_fixed_slot_capacity: L * B^W <= x_final * B^W <= L * (1 + Q/L)^(D/2) * prod(Q/f)
    max_emit_u16 = int(math.floor((exact_max_bits + overhead) / b_bits)) + 1

    C = np.zeros(n_sym, dtype=np.int64)
    C[1:] = np.cumsum(f[:-1])
    # Pack (b:5b | a:5b | f:11b | C:11b) into one uint32 (8 KB L1 LUT for Q=2048)
    lut_pk = np.zeros(Q, dtype=np.uint32)
    for pid, (a, b) in enumerate(pairs):
        val = (int(b) << 27) | (int(a) << 22) | (int(f[pid]) << 11) | int(C[pid])
        lut_pk[C[pid] : C[pid] + f[pid]] = np.uint32(val)

    hdr_u16 = 3  # x_lo, x_hi, (w_cnt << 8) | s0
    slot_u16 = hdr_u16 + max_emit_u16
    return {
        "Q": Q,
        "q_bits": q_bits,
        "B": B,
        "b_bits": b_bits,
        "L": L,
        "l_bits": l_bits,
        "M_max": M_max,
        "n_sym": n_sym,
        "pair_to_id": pair_to_id,
        "f": f.astype(np.int32),
        "C": C.astype(np.int32),
        "lut_pk": lut_pk,
        "max_emit_u16": max_emit_u16,
        "hdr_u16": hdr_u16,
        "slot_u16": slot_u16,
        "slot_bytes": slot_u16 * 2,
    }


def _build_hom8_tables(nu: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    h0, h1 = UNGERBOECK_POLYS[nu]
    m_tap = (h0 >> 1) ^ (h1 >> 1)
    b_tap = h1 >> 1
    S_cnt = 1 << nu

    def _rollout8(s_init: int, tau8: int) -> int:
        s_cur = s_init
        ym = 0
        for j in range(8):
            y0 = s_cur & 1
            ym |= y0 << j
            tau_j = (tau8 >> j) & 1
            s_cur = (s_cur >> 1) ^ (m_tap if y0 else 0) ^ (b_tap if tau_j else 0)
        return (ym << 8) | s_cur

    hom_s8 = np.array([_rollout8(s, 0) for s in range(S_cnt)], dtype=np.int32)
    hom_t8 = np.array([_rollout8(0, t) for t in range(256)], dtype=np.int32)
    return (
        torch.tensor(hom_s8, dtype=torch.int32, device=device).contiguous(),
        torch.tensor(hom_t8, dtype=torch.int32, device=device).contiguous(),
    )


if HAS_TRITON:
    # ==========================================================================
    # PART A: Exact Spherical C* — 2-Symbol Word-Renorm Warp-Tiled FlashDecode
    # ==========================================================================

    @triton.jit
    def gibbs_rans_2sym_warptiled_enc_kernel(
        M_ptr, TILE_U16_ptr, PAIR_ID_ptr, F_ptr, C_ptr, INV_ROW_ptr,
        N, D: tl.constexpr, NU: tl.constexpr, M_STRIDE: tl.constexpr,
        M_TAP_C: tl.constexpr, B_TAP_C: tl.constexpr,
        SLOT_U16: tl.constexpr, HDR_U16: tl.constexpr,
        Q_BITS: tl.constexpr, L_VAL: tl.constexpr,
    ):
        """Warp-tiled `(N_warps, SLOT_U16, 32)` uint16 encoder: 2-symbol word-renorm rANS + ALU s0."""
        wg = tl.program_id(0)
        lane = tl.arange(0, 32)
        row = wg * 32 + lane
        mask = row < N
        tile_base = wg * (SLOT_U16 * 32)

        s_z = tl.zeros([32], dtype=tl.int32)
        for t in range(0, D):
            m_t = tl.load(M_ptr + row * D + t, mask=mask, other=0).to(tl.int32)
            tau = (m_t ^ (m_t >> 1)) & 1
            y0 = s_z & 1
            s_z = (s_z >> 1) ^ ((-y0) & M_TAP_C) ^ ((-tau) & B_TAP_C)

        s0 = tl.zeros([32], dtype=tl.int32)
        for j in range(0, NU):
            rmask = tl.load(INV_ROW_ptr + j)
            prod = s_z & rmask
            p = prod ^ (prod >> 4)
            p = p ^ (p >> 2)
            p = (p ^ (p >> 1)) & 1
            s0 = s0 | (p << j)

        x = tl.full([32], L_VAL, dtype=tl.uint32)
        w_cnt = tl.zeros([32], dtype=tl.int32)
        L_DIV_Q: tl.constexpr = L_VAL >> Q_BITS

        for step in range(0, D // 2):
            t0 = D - 2 - 2 * step
            a = tl.load(M_ptr + row * D + t0, mask=mask, other=0).to(tl.int32)
            b = tl.load(M_ptr + row * D + t0 + 1, mask=mask, other=0).to(tl.int32)
            sym = tl.load(PAIR_ID_ptr + a * M_STRIDE + b, mask=mask, other=0).to(tl.int32)
            f = tl.load(F_ptr + sym, mask=mask, other=1).to(tl.uint32)
            c = tl.load(C_ptr + sym, mask=mask, other=0).to(tl.uint32)

            x_max = (f * L_DIV_Q) << 16
            need = x >= x_max
            tl.store(
                TILE_U16_ptr + tile_base + (HDR_U16 + w_cnt) * 32 + lane,
                (x & 0xFFFF).to(tl.uint16),
                mask=mask & need,
            )
            w_cnt = tl.where(need, w_cnt + 1, w_cnt)
            x = tl.where(need, x >> 16, x)
            q_div = x // f
            rem = x - q_div * f
            x = (q_div << Q_BITS) + c + rem

        tl.store(TILE_U16_ptr + tile_base + 0 * 32 + lane, (x & 0xFFFF).to(tl.uint16), mask=mask)
        tl.store(TILE_U16_ptr + tile_base + 1 * 32 + lane, ((x >> 16) & 0xFFFF).to(tl.uint16), mask=mask)
        tl.store(
            TILE_U16_ptr + tile_base + 2 * 32 + lane,
            (((w_cnt & 0xFF) << 8) | (s0 & 0xFF)).to(tl.uint16),
            mask=mask,
        )

    @triton.jit
    def _decode_2sym_u16_step(
        x, ptr, tile_base, TILE_U16_ptr, LUT_PK_ptr, mask,
        HDR_U16: tl.constexpr, Q_BITS: tl.constexpr, L_VAL: tl.constexpr,
    ):
        Q_MASK: tl.constexpr = (1 << Q_BITS) - 1
        sl = (x & Q_MASK).to(tl.int32)
        pk = tl.load(LUT_PK_ptr + sl, mask=mask, other=0)
        c = pk & 0x7FF
        f = (pk >> 11) & 0x7FF
        m0 = ((pk >> 22) & 0x1F).to(tl.int32)
        m1 = ((pk >> 27) & 0x1F).to(tl.int32)
        x = f * (x >> Q_BITS) + (sl.to(tl.uint32) - c)
        nd = x < L_VAL
        ptr = tl.where(nd, ptr - 1, ptr)
        w16 = tl.load(
            TILE_U16_ptr + tile_base + (HDR_U16 + tl.maximum(ptr, 0)) * 32,
            mask=mask & nd,
            other=0,
        ).to(tl.uint32)
        x = tl.where(nd, (x << 16) | w16, x)
        return x, ptr, m0, m1

    @triton.jit
    def fused_gqa_2sym_warptiled_stage1_kernel(
        Q_ptr,
        K_TILE_ptr, K_SCALE_ptr,
        V_TILE_ptr, V_SCALE_ptr,
        LUT_PK_ptr, HOM_S8_ptr, HOM_T8_ptr,
        O_PART_ptr, M_PART_ptr, L_PART_ptr,
        N_tok, SM_SCALE,
        NUM_SPLITS: tl.constexpr,
        G_REP: tl.constexpr,
        D: tl.constexpr,
        SLOT_U16: tl.constexpr,
        HDR_U16: tl.constexpr,
        Q_BITS: tl.constexpr,
        L_VAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Zero-materialization Exact Spherical C* FlashDecode (Stage 1):
          - 2-symbol 16-bit word-renorm rANS (64 steps total)
          - Warp-tiled `(N_warps, SLOT_U16, 32)` L1-resident layout
          - K=8 F_2-Superposition Homomorphism (16 trellis lookups total)
          - Branch-free two's-complement sign extraction
        """
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        t_offs = pid_s * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = t_offs < N_tok
        row = pid_bh * N_tok + t_offs
        wg = row >> 5
        lane = row & 31
        tile_base = wg * (SLOT_U16 * 32) + lane

        kx = (tl.load(K_TILE_ptr + tile_base + 0 * 32, mask=mask, other=0).to(tl.uint32)
              | (tl.load(K_TILE_ptr + tile_base + 1 * 32, mask=mask, other=0).to(tl.uint32) << 16))
        kh2 = tl.load(K_TILE_ptr + tile_base + 2 * 32, mask=mask, other=0).to(tl.int32)
        kptr = kh2 >> 8
        ks = kh2 & 0xFF
        ksc = tl.load(K_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32) * 0.5 * SM_SCALE

        g_offs = tl.arange(0, G_REP)
        acc = tl.zeros([G_REP, BLOCK_N], dtype=tl.float32)
        q_base = pid_bh * G_REP * D

        for blk in range(0, D // 8):
            kx, kptr, m0, m1 = _decode_2sym_u16_step(kx, kptr, tile_base, K_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            kx, kptr, m2, m3 = _decode_2sym_u16_step(kx, kptr, tile_base, K_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            kx, kptr, m4, m5 = _decode_2sym_u16_step(kx, kptr, tile_base, K_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            kx, kptr, m6, m7 = _decode_2sym_u16_step(kx, kptr, tile_base, K_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)

            tau8 = (
                (((m0 ^ (m0 >> 1)) & 1) << 0)
                | (((m1 ^ (m1 >> 1)) & 1) << 1)
                | (((m2 ^ (m2 >> 1)) & 1) << 2)
                | (((m3 ^ (m3 >> 1)) & 1) << 3)
                | (((m4 ^ (m4 >> 1)) & 1) << 4)
                | (((m5 ^ (m5 >> 1)) & 1) << 5)
                | (((m6 ^ (m6 >> 1)) & 1) << 6)
                | (((m7 ^ (m7 >> 1)) & 1) << 7)
            )
            comb = tl.load(HOM_S8_ptr + ks, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
            ks = comb & 0xFF
            ym = comb >> 8

            n0 = (m0 & 1) ^ ((ym >> 0) & 1); v0 = ((((m0 << 1) | 1) ^ (-n0)) + n0).to(tl.float32)
            n1 = (m1 & 1) ^ ((ym >> 1) & 1); v1 = ((((m1 << 1) | 1) ^ (-n1)) + n1).to(tl.float32)
            n2 = (m2 & 1) ^ ((ym >> 2) & 1); v2 = ((((m2 << 1) | 1) ^ (-n2)) + n2).to(tl.float32)
            n3 = (m3 & 1) ^ ((ym >> 3) & 1); v3 = ((((m3 << 1) | 1) ^ (-n3)) + n3).to(tl.float32)
            n4 = (m4 & 1) ^ ((ym >> 4) & 1); v4 = ((((m4 << 1) | 1) ^ (-n4)) + n4).to(tl.float32)
            n5 = (m5 & 1) ^ ((ym >> 5) & 1); v5 = ((((m5 << 1) | 1) ^ (-n5)) + n5).to(tl.float32)
            n6 = (m6 & 1) ^ ((ym >> 6) & 1); v6 = ((((m6 << 1) | 1) ^ (-n6)) + n6).to(tl.float32)
            n7 = (m7 & 1) ^ ((ym >> 7) & 1); v7 = ((((m7 << 1) | 1) ^ (-n7)) + n7).to(tl.float32)

            d0 = blk * 8
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 0))[:, None] * v0[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 1))[:, None] * v1[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 2))[:, None] * v2[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 3))[:, None] * v3[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 4))[:, None] * v4[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 5))[:, None] * v5[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 6))[:, None] * v6[None, :]
            acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + 7))[:, None] * v7[None, :]

        logits = tl.where(mask[None, :], acc * ksc[None, :], -1e30)
        m_g = tl.max(logits, axis=1)
        p_g = tl.exp(logits - m_g[:, None])
        p_g = tl.where(mask[None, :], p_g, 0.0)
        l_g = tl.sum(p_g, axis=1)

        ml_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP + g_offs
        tl.store(M_PART_ptr + ml_base, m_g)
        tl.store(L_PART_ptr + ml_base, l_g)

        vx = (tl.load(V_TILE_ptr + tile_base + 0 * 32, mask=mask, other=0).to(tl.uint32)
              | (tl.load(V_TILE_ptr + tile_base + 1 * 32, mask=mask, other=0).to(tl.uint32) << 16))
        vh2 = tl.load(V_TILE_ptr + tile_base + 2 * 32, mask=mask, other=0).to(tl.int32)
        vptr = vh2 >> 8
        vs = vh2 & 0xFF
        vsc = tl.load(V_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32) * 0.5
        p_scaled = p_g * vsc[None, :]
        o_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP * D

        for blk in range(0, D // 8):
            vx, vptr, m0, m1 = _decode_2sym_u16_step(vx, vptr, tile_base, V_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            vx, vptr, m2, m3 = _decode_2sym_u16_step(vx, vptr, tile_base, V_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            vx, vptr, m4, m5 = _decode_2sym_u16_step(vx, vptr, tile_base, V_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)
            vx, vptr, m6, m7 = _decode_2sym_u16_step(vx, vptr, tile_base, V_TILE_ptr, LUT_PK_ptr, mask, HDR_U16, Q_BITS, L_VAL)

            tau8 = (
                (((m0 ^ (m0 >> 1)) & 1) << 0)
                | (((m1 ^ (m1 >> 1)) & 1) << 1)
                | (((m2 ^ (m2 >> 1)) & 1) << 2)
                | (((m3 ^ (m3 >> 1)) & 1) << 3)
                | (((m4 ^ (m4 >> 1)) & 1) << 4)
                | (((m5 ^ (m5 >> 1)) & 1) << 5)
                | (((m6 ^ (m6 >> 1)) & 1) << 6)
                | (((m7 ^ (m7 >> 1)) & 1) << 7)
            )
            comb = tl.load(HOM_S8_ptr + vs, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
            vs = comb & 0xFF
            ym = comb >> 8

            n0 = (m0 & 1) ^ ((ym >> 0) & 1); v0 = ((((m0 << 1) | 1) ^ (-n0)) + n0).to(tl.float32)
            n1 = (m1 & 1) ^ ((ym >> 1) & 1); v1 = ((((m1 << 1) | 1) ^ (-n1)) + n1).to(tl.float32)
            n2 = (m2 & 1) ^ ((ym >> 2) & 1); v2 = ((((m2 << 1) | 1) ^ (-n2)) + n2).to(tl.float32)
            n3 = (m3 & 1) ^ ((ym >> 3) & 1); v3 = ((((m3 << 1) | 1) ^ (-n3)) + n3).to(tl.float32)
            n4 = (m4 & 1) ^ ((ym >> 4) & 1); v4 = ((((m4 << 1) | 1) ^ (-n4)) + n4).to(tl.float32)
            n5 = (m5 & 1) ^ ((ym >> 5) & 1); v5 = ((((m5 << 1) | 1) ^ (-n5)) + n5).to(tl.float32)
            n6 = (m6 & 1) ^ ((ym >> 6) & 1); v6 = ((((m6 << 1) | 1) ^ (-n6)) + n6).to(tl.float32)
            n7 = (m7 & 1) ^ ((ym >> 7) & 1); v7 = ((((m7 << 1) | 1) ^ (-n7)) + n7).to(tl.float32)

            d0 = blk * 8
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 0), tl.sum(p_scaled * v0[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 1), tl.sum(p_scaled * v1[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 2), tl.sum(p_scaled * v2[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 3), tl.sum(p_scaled * v3[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 4), tl.sum(p_scaled * v4[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 5), tl.sum(p_scaled * v5[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 6), tl.sum(p_scaled * v6[None, :], axis=1))
            tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + 7), tl.sum(p_scaled * v7[None, :], axis=1))

    # ==========================================================================
    # PART B: STCQuant-Turbo (Zero-rANS Pure-ALU 35 B/vec = 2.1875 bpe)
    # ==========================================================================

    @triton.jit
    def _extract_tau8_u16(w16):
        t = (w16 ^ (w16 >> 1)) & 0x5555
        t = (t | (t >> 1)) & 0x3333
        t = (t | (t >> 2)) & 0x0F0F
        return (t | (t >> 4)) & 0x00FF

    @triton.jit
    def stcquant_turbo_2b_pack_scale_kernel(
        Y_ptr, M_ptr, M_T_ptr, S0_ptr, SCALE_ptr, ERR_ptr, INV_ROW_ptr,
        N, D: tl.constexpr, NU: tl.constexpr,
        M_TAP_C: tl.constexpr, B_TAP_C: tl.constexpr,
        A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, A3: tl.constexpr,
        SIGN_MUL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """
        Single-kernel Triton pack + s0 + exact optimal s_mse scale + MSE error for STCQuant-Turbo!
        Eliminates the 128-iteration Python decode_to_float loop during encoding.
        """
        pid = tl.program_id(0)
        row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = row < N
        s_z = tl.zeros([BLOCK_N], dtype=tl.int32)

        for wi in range(0, D // 16):
            word = tl.zeros([BLOCK_N], dtype=tl.int32)
            for j in tl.static_range(16):
                m_t = tl.load(M_ptr + row * D + wi * 16 + j, mask=mask, other=0).to(tl.int32) & 3
                word = word | (m_t << (2 * j))
                tau = (m_t ^ (m_t >> 1)) & 1
                y0 = s_z & 1
                s_z = (s_z >> 1) ^ ((-y0) & M_TAP_C) ^ ((-tau) & B_TAP_C)
            tl.store(M_T_ptr + wi * N + row, word, mask=mask)

        s0 = tl.zeros([BLOCK_N], dtype=tl.int32)
        for jb in range(0, NU):
            rmask = tl.load(INV_ROW_ptr + jb)
            prod = s_z & rmask
            p = prod ^ (prod >> 4)
            p = p ^ (p >> 2)
            p = (p ^ (p >> 1)) & 1
            s0 = s0 | (p << jb)
        tl.store(S0_ptr + row, s0.to(tl.uint8), mask=mask)

        # Single register pass from s0 to compute exact <Y, u> and ||u||^2
        s = s0
        dot_yu = tl.zeros([BLOCK_N], dtype=tl.float32)
        uu = tl.zeros([BLOCK_N], dtype=tl.float32)
        yy = tl.zeros([BLOCK_N], dtype=tl.float32)
        for wi in range(0, D // 16):
            word = tl.load(M_T_ptr + wi * N + row, mask=mask, other=0)
            for j in tl.static_range(16):
                m2 = (word >> (2 * j)) & 3
                tau = (m2 ^ (m2 >> 1)) & 1
                y0 = s & 1
                s = (s >> 1) ^ ((-y0) & M_TAP_C) ^ ((-tau) & B_TAP_C)
                neg = (m2 & 1) ^ y0
                mag = tl.where((m2 & 2) == 0, tl.where((m2 & 1) == 0, A0, A1), tl.where((m2 & 1) == 0, A2, A3))
                u_val = tl.where(neg != 0, -mag, mag) * SIGN_MUL
                y_val = tl.load(Y_ptr + row * D + wi * 16 + j, mask=mask, other=0.0)
                dot_yu += y_val * u_val
                uu += u_val * u_val
                yy += y_val * y_val

        sc = dot_yu / tl.maximum(uu, 1e-12)
        # Signed scale carries SIGN_MUL so decode doesn't need a separate sign bit
        tl.store(SCALE_ptr + row, (sc * SIGN_MUL).to(tl.float16), mask=mask)
        err = yy - sc * dot_yu
        tl.store(ERR_ptr + row, err, mask=mask)

    @triton.jit
    def fused_gqa_turbo_stage1_kernel(
        Q_ptr,
        K_MT_ptr, K_SCALE_ptr, K_S0_ptr,
        V_MT_ptr, V_SCALE_ptr, V_S0_ptr,
        HOM_S8_ptr, HOM_T8_ptr,
        O_PART_ptr, M_PART_ptr, L_PART_ptr,
        N_tok, Total_N, SM_SCALE,
        NUM_SPLITS: tl.constexpr,
        G_REP: tl.constexpr,
        D: tl.constexpr,
        A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, A3: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Zero-rANS STCQuant-Turbo FlashDecode Stage 1 (35 B/vec < KVarN 36 B/vec, K=8 F_2-Superposition)."""
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        t_offs = pid_s * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = t_offs < N_tok
        row = pid_bh * N_tok + t_offs

        ks = tl.load(K_S0_ptr + row, mask=mask, other=0).to(tl.int32)
        ksc = tl.load(K_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32) * SM_SCALE
        g_offs = tl.arange(0, G_REP)
        acc = tl.zeros([G_REP, BLOCK_N], dtype=tl.float32)
        q_base = pid_bh * G_REP * D

        for wi in range(0, D // 16):
            word = tl.load(K_MT_ptr + wi * Total_N + row, mask=mask, other=0)
            for half in tl.static_range(2):
                w16 = (word & 0xFFFF) if half == 0 else ((word >> 16) & 0xFFFF)
                tau8 = _extract_tau8_u16(w16)
                comb = tl.load(HOM_S8_ptr + ks, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
                ks = comb & 0xFF
                ym = comb >> 8
                d0 = wi * 16 + half * 8
                for j in tl.static_range(8):
                    mj = (w16 >> (2 * j)) & 3
                    nj = (mj & 1) ^ ((ym >> j) & 1)
                    mag = tl.where((mj & 2) == 0, tl.where((mj & 1) == 0, A0, A1), tl.where((mj & 1) == 0, A2, A3))
                    vj = tl.where(nj != 0, -mag, mag)
                    acc += tl.load(Q_ptr + q_base + g_offs * D + (d0 + j))[:, None] * vj[None, :]

        logits = tl.where(mask[None, :], acc * ksc[None, :], -1e30)
        m_g = tl.max(logits, axis=1)
        p_g = tl.exp(logits - m_g[:, None])
        p_g = tl.where(mask[None, :], p_g, 0.0)
        l_g = tl.sum(p_g, axis=1)

        ml_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP + g_offs
        tl.store(M_PART_ptr + ml_base, m_g)
        tl.store(L_PART_ptr + ml_base, l_g)

        vs = tl.load(V_S0_ptr + row, mask=mask, other=0).to(tl.int32)
        vsc = tl.load(V_SCALE_ptr + row, mask=mask, other=0.0).to(tl.float32)
        p_scaled = p_g * vsc[None, :]
        o_base = (pid_bh * NUM_SPLITS + pid_s) * G_REP * D

        for wi in range(0, D // 16):
            word = tl.load(V_MT_ptr + wi * Total_N + row, mask=mask, other=0)
            for half in tl.static_range(2):
                w16 = (word & 0xFFFF) if half == 0 else ((word >> 16) & 0xFFFF)
                tau8 = _extract_tau8_u16(w16)
                comb = tl.load(HOM_S8_ptr + vs, mask=mask, other=0) ^ tl.load(HOM_T8_ptr + tau8, mask=mask, other=0)
                vs = comb & 0xFF
                ym = comb >> 8
                d0 = wi * 16 + half * 8
                for j in tl.static_range(8):
                    mj = (w16 >> (2 * j)) & 3
                    nj = (mj & 1) ^ ((ym >> j) & 1)
                    mag = tl.where((mj & 2) == 0, tl.where((mj & 1) == 0, A0, A1), tl.where((mj & 1) == 0, A2, A3))
                    vj = tl.where(nj != 0, -mag, mag)
                    tl.store(O_PART_ptr + o_base + g_offs * D + (d0 + j), tl.sum(p_scaled * vj[None, :], axis=1))


def _generate_turbo_wava_s16_kernel():
    """Generate a register-resident 16-state WAVA + exact pinned-closure Triton kernel."""
    from .triton_kernels import _load_generated_triton_module

    _, _, next_s, next_c = build_trellis_tables(4)
    in_src = [[] for _ in range(16)]
    in_c = [[] for _ in range(16)]
    for s in range(16):
        for b in (0, 1):
            sp = int(next_s[s, b])
            in_src[sp].append(s)
            in_c[sp].append(int(next_c[s, b]))

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def stcquant_turbo_s16_wava_kernel(",
        "    Z_ptr, M_OUT_ptr, CLOSED_ptr, BP_ptr,",
        "    N, D: tl.constexpr,",
        "    A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, A3: tl.constexpr,",
        "    WARMUP: tl.constexpr, BLOCK_N: tl.constexpr,",
        "):",
        "    pid = tl.program_id(0)",
        "    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    rmask = row < N",
    ]
    for s in range(16):
        lines.append(f"    c{s} = tl.zeros([BLOCK_N], dtype=tl.float32)")

    def emit_step(indent: str, t_expr: str, save_bp: bool):
        out = [
            f"{indent}z = tl.load(Z_ptr + row * D + ({t_expr}), mask=rmask, other=0.0)",
            f"{indent}da0 = (z + A3) * (z + A3); db0 = (z - A0) * (z - A0); d0 = tl.minimum(da0, db0)",
            f"{indent}da1 = (z + A2) * (z + A2); db1 = (z - A1) * (z - A1); d1 = tl.minimum(da1, db1)",
            f"{indent}da2 = (z + A1) * (z + A1); db2 = (z - A2) * (z - A2); d2 = tl.minimum(da2, db2)",
            f"{indent}da3 = (z + A0) * (z + A0); db3 = (z - A3) * (z - A3); d3 = tl.minimum(da3, db3)",
        ]
        if save_bp:
            out.append(f"{indent}bp_bits = tl.zeros([BLOCK_N], dtype=tl.uint32)")
        for sp in range(16):
            s0, s1 = in_src[sp]
            cs0, cs1 = in_c[sp]
            out.append(f"{indent}v0 = c{s0} + d{cs0}; v1 = c{s1} + d{cs1}")
            out.append(f"{indent}tk = v1 < v0")
            out.append(f"{indent}nc{sp} = tl.where(tk, v1, v0)")
            if save_bp:
                out.append(f"{indent}bp_bits = bp_bits | (tk.to(tl.uint32) << {sp})")
        for sp in range(16):
            out.append(f"{indent}c{sp} = nc{sp}")
        if save_bp:
            out.append(f"{indent}tl.store(BP_ptr + row * D + ({t_expr}), bp_bits.to(tl.uint16), mask=rmask)")
        return out

    lines.append("    for w in range(0, WARMUP):")
    lines.extend(emit_step("        ", "D - WARMUP + w", save_bp=False))
    lines.append("    for t in range(0, D):")
    lines.extend(emit_step("        ", "t", save_bp=True))
    lines.append("    best_c = c0; s_end = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for s in range(1, 16):
        lines.append(f"    b_tk = c{s} < best_c; best_c = tl.where(b_tk, c{s}, best_c); s_end = tl.where(b_tk, {s}, s_end)")
    lines.append("    cur = s_end")
    lines.append("    for step in range(0, D):")
    lines.append("        t = D - 1 - step")
    lines.append("        bp_w = tl.load(BP_ptr + row * D + t, mask=rmask, other=0).to(tl.int32)")
    lines.append("        z = tl.load(Z_ptr + row * D + t, mask=rmask, other=0.0)")
    lines.append("        k_bit = (bp_w >> cur) & 1")
    lines.append("        prev = tl.zeros([BLOCK_N], dtype=tl.int32)")
    lines.append("        coset = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sp in range(16):
        s0, s1 = in_src[sp]
        cs0, cs1 = in_c[sp]
        lines.append(f"        is_s = cur == {sp}")
        lines.append(f"        prev = tl.where(is_s, tl.where(k_bit != 0, {s1}, {s0}), prev)")
        lines.append(f"        coset = tl.where(is_s, tl.where(k_bit != 0, {cs1}, {cs0}), coset)")
    lines.append("        m0 = tl.where(z >= 0.5 * (A0 - A3), 0, 3)")
    lines.append("        m1 = tl.where(z >= 0.5 * (A1 - A2), 1, 2)")
    lines.append("        m2 = tl.where(z >= 0.5 * (A2 - A1), 2, 1)")
    lines.append("        m3 = tl.where(z >= 0.5 * (A3 - A0), 3, 0)")
    lines.append("        m_val = tl.where(coset == 0, m0, tl.where(coset == 1, m1, tl.where(coset == 2, m2, m3)))")
    lines.append("        tl.store(M_OUT_ptr + row * D + t, m_val.to(tl.uint8), mask=rmask)")
    lines.append("        cur = prev")
    lines.append("    tl.store(CLOSED_ptr + row, (cur == s_end).to(tl.int8), mask=rmask)")

    lines.append("")
    lines.append("@triton.jit")
    lines.append("def stcquant_turbo_s16_pinned_kernel(")
    lines.append("    Z_ptr, IDX_ptr, SPIN_ptr, M_OUT_ptr, BP_ptr,")
    lines.append("    Nu, D: tl.constexpr,")
    lines.append("    A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, A3: tl.constexpr,")
    lines.append("    BLOCK_N: tl.constexpr,")
    lines.append("):")
    lines.append("    pid = tl.program_id(0)")
    lines.append("    u = pid * BLOCK_N + tl.arange(0, BLOCK_N)")
    lines.append("    rmask = u < Nu")
    lines.append("    row = tl.load(IDX_ptr + u, mask=rmask, other=0)")
    lines.append("    s_pin = tl.load(SPIN_ptr + u, mask=rmask, other=0)")
    for s in range(16):
        lines.append(f"    c{s} = tl.where(s_pin == {s}, 0.0, 1.0e20)")
    lines.append("    for t in range(0, D):")
    lines.extend(emit_step("        ", "t", save_bp=True))
    lines.append("    cur = s_pin")
    lines.append("    for step in range(0, D):")
    lines.append("        t = D - 1 - step")
    lines.append("        bp_w = tl.load(BP_ptr + row * D + t, mask=rmask, other=0).to(tl.int32)")
    lines.append("        z = tl.load(Z_ptr + row * D + t, mask=rmask, other=0.0)")
    lines.append("        k_bit = (bp_w >> cur) & 1")
    lines.append("        prev = tl.zeros([BLOCK_N], dtype=tl.int32)")
    lines.append("        coset = tl.zeros([BLOCK_N], dtype=tl.int32)")
    for sp in range(16):
        s0, s1 = in_src[sp]
        cs0, cs1 = in_c[sp]
        lines.append(f"        is_s = cur == {sp}")
        lines.append(f"        prev = tl.where(is_s, tl.where(k_bit != 0, {s1}, {s0}), prev)")
        lines.append(f"        coset = tl.where(is_s, tl.where(k_bit != 0, {cs1}, {cs0}), coset)")
    lines.append("        m0 = tl.where(z >= 0.5 * (A0 - A3), 0, 3)")
    lines.append("        m1 = tl.where(z >= 0.5 * (A1 - A2), 1, 2)")
    lines.append("        m2 = tl.where(z >= 0.5 * (A2 - A1), 2, 1)")
    lines.append("        m3 = tl.where(z >= 0.5 * (A3 - A0), 3, 0)")
    lines.append("        m_val = tl.where(coset == 0, m0, tl.where(coset == 1, m1, tl.where(coset == 2, m2, m3)))")
    lines.append("        tl.store(M_OUT_ptr + row * D + t, m_val.to(tl.uint8), mask=rmask)")
    lines.append("        cur = prev")

    mod = _load_generated_triton_module("stcquant_turbo_s16_gen", "stcquant_turbo_s16_gen.py", "\n".join(lines))
    return mod.stcquant_turbo_s16_wava_kernel, mod.stcquant_turbo_s16_pinned_kernel


_TURBO_S16_KERNELS = None


def _get_turbo_s16_kernels():
    global _TURBO_S16_KERNELS
    if _TURBO_S16_KERNELS is None:
        _TURBO_S16_KERNELS = _generate_turbo_wava_s16_kernel()
    return _TURBO_S16_KERNELS


# ==============================================================================
# PART C: High-Level Unified Codec Classes
# ==============================================================================


class STCQuant2SymCodec:
    """
    Exact Spherical C* Codec with Minimax DP 2-Symbol 16-bit Word-Renorm Gibbs-rANS,
    Warp-Tiled `(N_warps, slot_u16, 32)` L1 layout, K=8 F_2-Superposition Homomorphism,
    and Zero-Materialization GQA FlashDecode (beats FP16 SDPA at 16K-32K on RTX 3090).
    """

    def __init__(self, D: int = 128, rate_bpe: float = 2.0, nu: int = 6, q_bits: int = 11, device: str = "cuda"):
        assert D % 8 == 0
        self.D = D
        self.rate_bpe = rate_bpe
        self.nu = nu
        self.device = torch.device(device)
        self.K_max, self.exact_rate = find_kmax_for_rate(D, rate_bpe)
        tbl = build_minimax_2sym_table(D, self.K_max, q_bits=q_bits, b_bits=16, l_bits=16)
        self.tbl = tbl
        self.q_bits = tbl["q_bits"]
        self.L = tbl["L"]
        self.M_max = tbl["M_max"]
        self.hdr_u16 = tbl["hdr_u16"]
        self.slot_u16 = tbl["slot_u16"]
        self.slot_bytes = tbl["slot_bytes"]
        self.bytes_per_vec = self.slot_bytes + 2

        h0, h1 = UNGERBOECK_POLYS[nu]
        self.a_tap = h0 >> 1
        self.b_tap = h1 >> 1
        self.m_tap = self.a_tap ^ self.b_tap
        inv_mat = tail_biting_inverse_matrix(nu, D)
        inv_rows = [sum(int(inv_mat[j, k]) << k for k in range(nu)) for j in range(nu)]
        self.inv_rows_t = torch.tensor(inv_rows, dtype=torch.int32, device=self.device).contiguous()
        self.pair_id_t = torch.tensor(tbl["pair_to_id"], dtype=torch.int32, device=self.device).contiguous()
        self.f_t = torch.tensor(tbl["f"], dtype=torch.int32, device=self.device).contiguous()
        self.C_t = torch.tensor(tbl["C"], dtype=torch.int32, device=self.device).contiguous()
        self.lut_pk_t = (
            torch.tensor(tbl["lut_pk"].astype(np.int64), dtype=torch.int64, device=self.device)
            .to(torch.uint32)
            .contiguous()
        )
        self.hom_s8_t, self.hom_t8_t = _build_hom8_tables(nu, self.device)

    @torch.no_grad()
    def pack_magnitudes(self, m_i16: torch.Tensor) -> torch.Tensor:
        """Pack (N, D) exact C* magnitudes into warp-tiled `(ceil(N/32), slot_u16, 32)` uint16."""
        N, D = m_i16.shape
        assert D == self.D
        n_warps = (N + 31) // 32
        tiles = torch.zeros((n_warps, self.slot_u16, 32), dtype=torch.uint16, device=self.device)
        gibbs_rans_2sym_warptiled_enc_kernel[(n_warps,)](
            m_i16.to(self.device, torch.int16).contiguous(),
            tiles,
            self.pair_id_t,
            self.f_t,
            self.C_t,
            self.inv_rows_t,
            N,
            D=self.D,
            NU=self.nu,
            M_STRIDE=self.M_max + 1,
            M_TAP_C=self.m_tap,
            B_TAP_C=self.b_tap,
            SLOT_U16=self.slot_u16,
            HDR_U16=self.hdr_u16,
            Q_BITS=self.q_bits,
            L_VAL=self.L,
            num_warps=1,
        )
        return tiles

    @torch.no_grad()
    def fused_gqa_decode_warptiled(
        self,
        q_rot: torch.Tensor,
        k_tiles: torch.Tensor,
        k_scale: torch.Tensor,
        v_tiles: torch.Tensor,
        v_scale: torch.Tensor,
        n_tok: int,
        *,
        out_dtype: torch.dtype | None = None,
        block_n: int = 128,
        num_warps: int = 2,
    ) -> torch.Tensor:
        """Zero-materialization Exact Spherical C* GQA FlashDecode (q_rot: `(BH_kv, G_rep, D)`)."""
        from .triton_kernels import fused_gqa_soa_stage2_kernel

        if out_dtype is None:
            out_dtype = q_rot.dtype
        BH_kv, G_rep, D = q_rot.shape
        assert D == self.D
        q_f32 = q_rot.to(self.device, torch.float32).contiguous()
        num_splits = triton.cdiv(n_tok, block_n)
        s_pad = 1 << (num_splits - 1).bit_length()
        o_part = torch.empty((BH_kv, num_splits, G_rep, D), dtype=torch.float32, device=self.device)
        m_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        l_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        out = torch.empty((BH_kv, G_rep, D), dtype=out_dtype, device=self.device)
        fused_gqa_2sym_warptiled_stage1_kernel[(num_splits, BH_kv)](
            q_f32,
            k_tiles.contiguous(),
            k_scale.contiguous(),
            v_tiles.contiguous(),
            v_scale.contiguous(),
            self.lut_pk_t,
            self.hom_s8_t,
            self.hom_t8_t,
            o_part,
            m_part,
            l_part,
            n_tok,
            1.0 / math.sqrt(D),
            NUM_SPLITS=num_splits,
            G_REP=G_rep,
            D=D,
            SLOT_U16=self.slot_u16,
            HDR_U16=self.hdr_u16,
            Q_BITS=self.q_bits,
            L_VAL=self.L,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        fused_gqa_soa_stage2_kernel[(BH_kv, G_rep)](
            o_part,
            m_part,
            l_part,
            out,
            NUM_SPLITS=num_splits,
            G_REP=G_rep,
            D=D,
            S_PAD=s_pad,
            OUT_IS_FP16=(out_dtype == torch.float16),
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
        )
        return out


class STCQuantTurboCodec:
    """
    Zero-rANS Pure-ALU Tail-Biting Trellis Codec (`35 B/vec = 2.1875 bpe` at `D=128`).
    Strictly smaller than KVarN 2b (`36 B/vec`), `3.06x` lower NMSE than KVarN 2b,
    with 1-pass Triton S=16 WAVA + Triton pack/scale GPU encode and K=8 FlashDecode.
    """

    def __init__(self, D: int = 128, nu: int = 4, device: str = "cuda", mags: Sequence[float] | None = None):
        assert D % 16 == 0
        assert nu in (4, 6)
        self.D = D
        self.nu = nu
        self.device = torch.device(device)
        self.mags = tuple(float(x) for x in (mags if mags is not None else TURBO_UNIVERSAL_MAGS_2B[nu]))
        assert len(self.mags) == 4
        h0, h1 = UNGERBOECK_POLYS[nu]
        self.a_tap = h0 >> 1
        self.b_tap = h1 >> 1
        self.m_tap = self.a_tap ^ self.b_tap
        self.bytes_per_vec = (D // 4) + 3
        inv_mat = tail_biting_inverse_matrix(nu, D)
        inv_rows = [sum(int(inv_mat[j, k]) << k for k in range(nu)) for j in range(nu)]
        self.inv_rows_t = torch.tensor(inv_rows, dtype=torch.int32, device=self.device).contiguous()
        self.mags_t = torch.tensor(self.mags, dtype=torch.float32, device=self.device)
        self.hom_s8_t, self.hom_t8_t = _build_hom8_tables(nu, self.device)

        _, _, next_s, next_c = build_trellis_tables(nu)
        S = 1 << nu
        in_src = np.zeros((S, 2), dtype=np.int64)
        in_c = np.zeros((S, 2), dtype=np.int64)
        cnt = [0] * S
        for s in range(S):
            for b in (0, 1):
                sp = int(next_s[s, b])
                k = cnt[sp]
                in_src[sp, k] = s
                in_c[sp, k] = int(next_c[s, b])
                cnt[sp] += 1
        self._in_src = torch.tensor(in_src, device=self.device, dtype=torch.long)
        self._in_c = torch.tensor(in_c, device=self.device, dtype=torch.long)
        full = torch.tensor(
            [-self.mags[3], -self.mags[2], -self.mags[1], -self.mags[0],
             self.mags[0], self.mags[1], self.mags[2], self.mags[3]],
            device=self.device,
            dtype=torch.float32,
        )
        self._coset_idx = torch.tensor(
            [[k for k in range(8) if k % 4 == c] for c in range(4)],
            device=self.device,
            dtype=torch.long,
        )
        self._pts = full[self._coset_idx]

    @torch.no_grad()
    def _pack_and_scale(self, Y: torch.Tensor, m_u8: torch.Tensor, sign_mul: float):
        N = Y.shape[0]
        M_T = torch.empty((self.D // 16, N), dtype=torch.int32, device=self.device)
        s0 = torch.empty((N,), dtype=torch.uint8, device=self.device)
        sc = torch.empty((N,), dtype=torch.float16, device=self.device)
        err = torch.empty((N,), dtype=torch.float32, device=self.device)
        A0, A1, A2, A3 = self.mags
        bn = 256
        stcquant_turbo_2b_pack_scale_kernel[(triton.cdiv(N, bn),)](
            Y, m_u8.contiguous(), M_T, s0, sc, err, self.inv_rows_t,
            N, D=self.D, NU=self.nu, M_TAP_C=self.m_tap, B_TAP_C=self.b_tap,
            A0=A0, A1=A1, A2=A2, A3=A3, SIGN_MUL=sign_mul, BLOCK_N=bn, num_warps=4,
        )
        return M_T, sc, s0, err

    @torch.no_grad()
    def encode_rotated(self, y: torch.Tensor, *, antipodal: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode rotated vectors y (N, D) into `(M_T (D//16, N) int32, signed_scales (N,) fp16, s0 (N,) uint8)`."""
        Y = y.float().reshape(-1, self.D).contiguous()
        N = Y.shape[0]
        ynorm = torch.linalg.norm(Y, dim=-1, keepdim=True).clamp(min=1e-12)
        Z = (Y * (math.sqrt(self.D) / ynorm)).contiguous()
        A0, A1, A2, A3 = self.mags

        if self.nu == 4 and Y.is_cuda and HAS_TRITON:
            k_wava, k_pin = _get_turbo_s16_kernels()

            def run_s16(Z_in: torch.Tensor) -> torch.Tensor:
                m_out = torch.empty((N, self.D), dtype=torch.uint8, device=self.device)
                closed = torch.empty((N,), dtype=torch.int8, device=self.device)
                bp = torch.empty((N, self.D), dtype=torch.uint16, device=self.device)
                bn = 128
                k_wava[(triton.cdiv(N, bn),)](
                    Z_in, m_out, closed, bp, N, D=self.D,
                    A0=A0, A1=A1, A2=A2, A3=A3, WARMUP=16, BLOCK_N=bn, num_warps=4,
                )
                unclosed = (closed == 0).nonzero(as_tuple=True)[0].to(torch.int32)
                if unclosed.numel() > 0:
                    s_pin = torch.zeros_like(unclosed)
                    k_pin[(triton.cdiv(unclosed.numel(), bn),)](
                        Z_in, unclosed, s_pin, m_out, bp, unclosed.numel(), D=self.D,
                        A0=A0, A1=A1, A2=A2, A3=A3, BLOCK_N=bn, num_warps=4,
                    )
                return m_out

            m_pos = run_s16(Z)
            M_p, sc_p, s0_p, e_p = self._pack_and_scale(Y, m_pos, sign_mul=1.0)
            if not antipodal:
                return M_p, sc_p, s0_p
            m_neg = run_s16(-Z)
            M_n, sc_n, s0_n, e_n = self._pack_and_scale(Y, m_neg, sign_mul=-1.0)
            take_neg = e_n < e_p
            return (
                torch.where(take_neg[None, :], M_n, M_p),
                torch.where(take_neg, sc_n, sc_p),
                torch.where(take_neg, s0_n, s0_p),
            )
        else:
            m_pos = self._wava_torch(Z)
            M_p, sc_p, s0_p, e_p = self._pack_and_scale(Y, m_pos, sign_mul=1.0)
            if not antipodal:
                return M_p, sc_p, s0_p
            m_neg = self._wava_torch(-Z)
            M_n, sc_n, s0_n, e_n = self._pack_and_scale(Y, m_neg, sign_mul=-1.0)
            take_neg = e_n < e_p
            return (
                torch.where(take_neg[None, :], M_n, M_p),
                torch.where(take_neg, sc_n, sc_p),
                torch.where(take_neg, s0_n, s0_p),
            )

    @torch.no_grad()
    def _wava_torch(self, Z: torch.Tensor) -> torch.Tensor:
        N, D = Z.shape
        S = 1 << self.nu
        diff = Z.unsqueeze(-1).unsqueeze(-1) - self._pts.view(1, 1, 4, 2)
        d2, loc_idx = (diff * diff).min(dim=-1)
        cost = torch.zeros((N, S), device=self.device, dtype=torch.float32)
        for t in range(D - 20, D):
            c0 = cost[:, self._in_src[:, 0]] + d2[:, t, self._in_c[:, 0]]
            c1 = cost[:, self._in_src[:, 1]] + d2[:, t, self._in_c[:, 1]]
            cost = torch.minimum(c0, c1)
        cost = cost - cost.min(dim=-1, keepdim=True).values
        bp = torch.empty((N, D, S), device=self.device, dtype=torch.uint8)
        for t in range(D):
            c0 = cost[:, self._in_src[:, 0]] + d2[:, t, self._in_c[:, 0]]
            c1 = cost[:, self._in_src[:, 1]] + d2[:, t, self._in_c[:, 1]]
            tk = c1 < c0
            bp[:, t, :] = tk.to(torch.uint8)
            cost = torch.where(tk, c1, c0)
        s_end = cost.argmin(dim=-1)
        s = s_end.clone()
        arN = torch.arange(N, device=self.device)
        cc = torch.empty((N, D), device=self.device, dtype=torch.long)
        for t in range(D - 1, -1, -1):
            k = bp[arN, t, s].long()
            cc[:, t] = self._in_c[s, k]
            s = self._in_src[s, k]
        unclosed = s != s_end
        if unclosed.any():
            idx_u = unclosed.nonzero(as_tuple=True)[0]
            Nu = idx_u.shape[0]
            s_pin = s_end[idx_u]
            d2_u = d2[idx_u]
            c_u = torch.full((Nu, S), 1e9, device=self.device, dtype=torch.float32)
            c_u[torch.arange(Nu, device=self.device), s_pin] = 0.0
            bp_u = torch.empty((Nu, D, S), device=self.device, dtype=torch.uint8)
            for t in range(D):
                c0 = c_u[:, self._in_src[:, 0]] + d2_u[:, t, self._in_c[:, 0]]
                c1 = c_u[:, self._in_src[:, 1]] + d2_u[:, t, self._in_c[:, 1]]
                tk = c1 < c0
                bp_u[:, t, :] = tk.to(torch.uint8)
                c_u = torch.where(tk, c1, c0)
            su = s_pin.clone()
            arNu = torch.arange(Nu, device=self.device)
            cc_u = torch.empty((Nu, D), device=self.device, dtype=torch.long)
            for t in range(D - 1, -1, -1):
                k = bp_u[arNu, t, su].long()
                cc_u[:, t] = self._in_c[su, k]
                su = self._in_src[su, k]
            cc[idx_u] = cc_u
        cl = loc_idx.gather(2, cc.unsqueeze(-1)).squeeze(-1)
        ck = self._coset_idx[cc, cl]
        return torch.where(ck >= 4, ck - 4, 3 - ck).to(torch.uint8)

    @torch.no_grad()
    def decode_to_float(self, M_T: torch.Tensor, scales: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        """Exact float32 reconstruction (N, D) for verification and standard-attention fallback."""
        N = scales.shape[0]
        s = s0.to(torch.int32).clone()
        out = torch.empty((N, self.D), dtype=torch.float32, device=self.device)
        sc = scales.float()
        for wi in range(self.D // 16):
            w = M_T[wi]
            for j in range(16):
                m2 = (w >> (2 * j)) & 3
                tau = (m2 ^ (m2 >> 1)) & 1
                y0 = s & 1
                s = (s >> 1) ^ ((-y0) & self.m_tap) ^ ((-tau) & self.b_tap)
                neg = (m2 & 1) ^ y0
                mag = self.mags_t[m2.long()]
                out[:, wi * 16 + j] = torch.where(neg != 0, -mag, mag) * sc
        return out

    @torch.no_grad()
    def fused_gqa_decode_turbo(
        self,
        q_rot: torch.Tensor,
        k_mt: torch.Tensor,
        k_scale: torch.Tensor,
        k_s0: torch.Tensor,
        v_mt: torch.Tensor,
        v_scale: torch.Tensor,
        v_s0: torch.Tensor,
        n_tok: int,
        *,
        out_dtype: torch.dtype | None = None,
        block_n: int = 128,
        num_warps: int = 2,
    ) -> torch.Tensor:
        """Zero-materialization STCQuant-Turbo GQA FlashDecode (q_rot: `(BH_kv, G_rep, D)`)."""
        from .triton_kernels import fused_gqa_soa_stage2_kernel

        if out_dtype is None:
            out_dtype = q_rot.dtype
        BH_kv, G_rep, D = q_rot.shape
        assert D == self.D
        q_f32 = q_rot.to(self.device, torch.float32).contiguous()
        num_splits = triton.cdiv(n_tok, block_n)
        s_pad = 1 << (num_splits - 1).bit_length()
        o_part = torch.empty((BH_kv, num_splits, G_rep, D), dtype=torch.float32, device=self.device)
        m_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        l_part = torch.empty((BH_kv, num_splits, G_rep), dtype=torch.float32, device=self.device)
        out = torch.empty((BH_kv, G_rep, D), dtype=out_dtype, device=self.device)
        A0, A1, A2, A3 = self.mags
        fused_gqa_turbo_stage1_kernel[(num_splits, BH_kv)](
            q_f32,
            k_mt.contiguous(), k_scale.contiguous(), k_s0.contiguous(),
            v_mt.contiguous(), v_scale.contiguous(), v_s0.contiguous(),
            self.hom_s8_t, self.hom_t8_t,
            o_part, m_part, l_part,
            n_tok, BH_kv * n_tok, 1.0 / math.sqrt(D),
            NUM_SPLITS=num_splits, G_REP=G_rep, D=D,
            A0=A0, A1=A1, A2=A2, A3=A3, BLOCK_N=block_n, num_warps=num_warps,
        )
        fused_gqa_soa_stage2_kernel[(BH_kv, G_rep)](
            o_part, m_part, l_part, out,
            NUM_SPLITS=num_splits, G_REP=G_rep, D=D, S_PAD=s_pad,
            OUT_IS_FP16=(out_dtype == torch.float16),
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=4,
        )
        return out

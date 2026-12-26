"""Codebooks, the Viterbi encoder and the packers of dense matrices and experts."""
from __future__ import annotations

import functools
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from water.codecs.cpu_reference import load_codebooks
from water.codecs.quantize import _solve_kfac_scales
from water.codecs.trellis2d.feedback import BLOCK, best_row_scale, block_factor, encode_blocks
from water.codecs.rht import get_rht_perm, get_rht_signs, largest_pow2_divisor, rht_fwd

RATE_SPECS = {
    1.0: {"n_states": 4, "n_branches": 4, "bits_per_step": 2, "u32_per_lane": 2, "mse": 0.28500},
    1.5: {"n_states": 8, "n_branches": 8, "bits_per_step": 3, "u32_per_lane": 3, "mse": 0.16200},
    2.0: {"n_states": 16, "n_branches": 16, "bits_per_step": 4, "u32_per_lane": 4, "mse": 0.08551},
    2.5: {"n_states": 32, "n_branches": 32, "bits_per_step": 5, "u32_per_lane": 5, "mse": 0.04394},
    3.0: {"n_states": 16, "n_branches": 64, "bits_per_step": 6, "u32_per_lane": 6, "mse": 0.02424},
    3.5: {"n_states": 8, "n_branches": 128, "bits_per_step": 7, "u32_per_lane": 7, "mse": 0.01378},
    4.0: {"n_states": 4, "n_branches": 256, "bits_per_step": 8, "u32_per_lane": 8, "mse": 0.00760},
}

_LANE_IDX_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}


@torch.no_grad()
def _viterbi_encode_2d_chunk(
    X: torch.Tensor, cb: torch.Tensor, cb_norm2: torch.Tensor, n_states: int, n_branches: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = X.device
    B, T, _ = X.shape
    x_norm2 = (X * X).sum(dim=-1, keepdim=True)  # (B, T, 1)
    dp = torch.full((B, n_states), 1e9, device=dev, dtype=torch.float32)
    dp[:, 0] = 0.0
    back_s = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)
    back_br = torch.empty((T, B, n_states), device=dev, dtype=torch.int16)

    k_per_next = n_branches // n_states
    s_arange = torch.arange(n_states, device=dev)[None, :]
    for t in range(T):
        # One step at a time: the distances of all steps together take T times the memory.
        dist = (x_norm2[:, t] + cb_norm2[None, :] - 2.0 * (X[:, t] @ cb.T)).reshape(B, n_states, n_branches)
        cost = dp[:, :, None] + dist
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


@functools.lru_cache(maxsize=None)
def get_universal_codebooks(device: torch.device) -> Dict[float, torch.Tensor]:
    """The FP16 `(states * branches, 2)` tables of every rate in `RATE_SPECS`.

    They are part of the pack format: a pack made with one table cannot be read with another.
    """
    return {rate: torch.from_numpy(table).to(device).contiguous() for rate, table in load_codebooks().items()}


def lane_indices(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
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


# Matrices that read the same input and run as one launch, so their column scales have to be equal.
FUSED = (
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".self_attn.gate_proj.weight",
    ".mlp.gate_proj.weight", ".mlp.up_proj.weight",
)


@torch.no_grad()
def _encode_with_feedback(
    x: torch.Tensor, second_moment: torch.Tensor, ridge: float, rate: float, cb: Optional[torch.Tensor],
    packed: torch.Tensor, lanes: Tuple[torch.Tensor, torch.Tensor], words_of: Callable[[torch.Tensor, float], torch.Tensor],
    rows_at_once: int = 8192,
) -> Tuple[torch.Tensor, float]:
    """Fill `packed` with `x` (N, K), unit RMS rows in the transformed domain. Returns a factor for each row's scale.

    `words_of(symbols, rate)` lays symbols `(tiles, 1, 2, 32, 32)` out as the kernels of this matrix read them.
    """
    from water.codecs.codegen import CODEC_SPECS, pack_scalar_rht_pairs

    spec, (N, K), (r_idx, c_idx) = CODEC_SPECS[rate], x.shape, lanes
    padded = -(-K // BLOCK) * BLOCK
    if padded != K:  # padding is coded as zeros that nothing reads
        wide = torch.eye(padded, device=x.device) * second_moment.diagonal().mean()
        wide[:K, :K] = second_moment
        second_moment = wide
    mix, _ = block_factor(second_moment, ridge)
    gains, step = [], 1.0
    for r0 in range(0, N, rows_at_once):
        part = x[r0 : r0 + rows_at_once]
        full = torch.zeros((-(-part.shape[0] // 32) * 32, padded), device=x.device)
        full[: part.shape[0], :K] = part
        m0, m = r0 // 32, full.shape[0] // 32

        def encode(target: torch.Tensor, k: int) -> torch.Tensor:
            nonlocal step
            tiles = target.reshape(m, 2, 16, 64, 2)
            seqs = tiles[:, :, r_idx, c_idx]
            if cb is None:
                words, step = pack_scalar_rht_pairs(seqs[:, None], spec.bits_per_weight)
                unit, top = step / float(1 << (spec.bits_per_weight - 1)), (1 << (spec.bits_per_weight - 1)) - 1
                pairs = torch.round(seqs / unit).clamp(-top, top) * unit
            else:
                branches, chosen = viterbi_encode_2d(seqs.reshape(-1, 32, 2), cb, spec.n_states, spec.n_branches)
                words, pairs = words_of(branches.reshape(m, 1, 2, 32, 32), rate), cb[chosen.long()].reshape(seqs.shape)
            packed[m0 : m0 + m, k] = words[:, 0].cpu()
            out = torch.empty_like(tiles)
            out[:, :, r_idx, c_idx] = pairs
            return out.reshape_as(target)

        decoded = encode_blocks(full, mix, encode)
        gains.append(best_row_scale(full, decoded, second_moment)[: part.shape[0]])
    return torch.cat(gains), step


@torch.no_grad()
def pack_tensor_trellis2d(
    W: torch.Tensor,
    rate: float,
    dev: torch.device,
    col_rms: Optional[np.ndarray] = None,
    row_rms: Optional[np.ndarray] = None,
    seed_offset: int = 100003,
    shared_col_scale: bool = False,
    second_moment: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Pack a 2D weight matrix (N, K) with Water K-FAC + RHT + 2D Bitshift-Trellis LUT or Scalar RHT (1.0..8.0 bpw).

    With the `second_moment` (K, K) of the layer's inputs, blocks of columns correct the errors of the blocks before
    them (see `feedback.py`). `ridge` is what to add to its diagonal, as a share of the mean.
    """
    from water.codecs.codegen import CODEC_SPECS, pack_scalar_rht_pairs

    assert rate in CODEC_SPECS and CODEC_SPECS[rate].codec in ("trellis2d", "scalar_rht"), f"Unsupported rate {rate}"
    cspec = CODEC_SPECS[rate]
    is_scalar_rht = cspec.codec == "scalar_rht"
    n_s, n_br = cspec.n_states, cspec.n_branches

    N, K = W.shape
    Wf = W.to(dev, dtype=torch.float32, non_blocking=True, copy=True)  # scaled in place below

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

    # 2. Permutation and Hadamard transform of the inputs, one RMS scale for each output
    b_k = largest_pow2_divisor(K)
    cb_f32 = None if is_scalar_rht else get_universal_codebooks(dev)[rate].float()
    r_idx, c_idx = lane_indices(dev)

    N_pad = ((N + 31) // 32) * 32
    K_pad = ((K + 127) // 128) * 128
    n_m32 = N_pad // 32
    n_k128 = K_pad // 128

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

    # 3. Chunked GPU encoding directly in MMA lane layout!
    u32_per_lane = cspec.bits_per_pair
    if rate == 2.0:
        packed_cpu = torch.empty((n_m32, n_k128, 2, 32, 4), dtype=torch.uint32)
    elif rate == 4.0:
        packed_cpu = torch.empty((n_m32, n_k128, 2, 2, 32, 4), dtype=torch.uint32)
    else:
        packed_cpu = torch.empty((n_m32, n_k128, 2, u32_per_lane, 32), dtype=torch.uint32)

    scalar_step = 1.0
    if second_moment is not None:
        seen = second_moment.to(dev, torch.float32)
        if col_scale_cpu is not None:
            inv = 1.0 / col_scale_cpu.to(dev, torch.float32)
            seen = seen * inv[:, None] * inv[None, :]
        for _ in range(2):  # both sides, by symmetry
            seen = rht_fwd(seen.index_select(1, perm_k), b_k, seed_offset).T.contiguous()
        gain, scalar_step = _encode_with_feedback(X_mat, seen, ridge, rate, cb_f32, packed_cpu, (r_idx, c_idx), _pack_branches_to_u32)
        row_eff_scale_cpu = row_eff_scale_cpu * gain.cpu()
        n_m32 = 0  # all blocks are stored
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
        row_eff_scale_cpu = row_eff_scale_cpu * float(scalar_step)

    del X_mat

    out = {
        "mode": torch.tensor(4, dtype=torch.int32),
        "shape": torch.tensor([N, K, seed_offset], dtype=torch.int64),
        "rate": torch.tensor(rate, dtype=torch.float32),
        "scale": torch.tensor(global_rms, dtype=torch.float32),
        "W_packed": packed_cpu,
    }
    if col_scale_cpu is not None:
        out["col_scale"] = col_scale_cpu
    out["row_eff_scale"] = row_eff_scale_cpu
    return out


def pack_moe_trellis2d(
    W_3d: torch.Tensor,
    rate: float = 3.0,
    dev: torch.device = torch.device("cuda"),
    seed_offset: int = 300007,
    chunk_experts: int = 32,
    second_moment: Optional[torch.Tensor] = None,
    ridge: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Pack a 3D MoE weight tensor (E, N, K) with shared 1-sided RHT + multi-rate Trellis2D / Scalar RHT (1.5..8.0 bpw).

    `second_moment` turns error feedback on, as in `pack_tensor_trellis2d`: (K, K) for all experts or (E, K, K).
    """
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
    lane_r, lane_c = lane_indices(dev)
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
        if second_moment is not None:
            packed = torch.empty((ec, n_m32, n_k128, 2, u32_per_lane, 32), dtype=torch.uint32)
            each = second_moment.ndim == 3
            for e in range(ec if each else 1):
                here = slice(e, e + 1) if each else slice(None)
                seen = (second_moment[e0 + e] if each else second_moment).to(dev, torch.float32)
                for _ in range(2):  # both sides, by symmetry
                    seen = rht_fwd(seen, b_k, seed_offset).T.contiguous()
                gain, s_step = _encode_with_feedback(
                    W_norm[here].reshape(-1, K), seen, ridge, rate, cb, packed[here].view(-1, n_k128, 2, u32_per_lane, 32), (lane_r, lane_c),
                    lambda symbols, _: pack_symbols_u32(symbols, u32_per_lane),
                )
                row_rms[here] *= gain.view(-1, N) * (float(s_step) if is_scalar_rht else 1.0)
            W_packed_chunks.append(packed)
            row_inv_chunks.append(row_rms.cpu())
            continue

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

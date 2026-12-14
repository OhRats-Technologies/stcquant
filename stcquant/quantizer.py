"""
Spherical Tail-Biting Trellis Quantizer
=======================================
Encodes vectors in R^D onto the canonical antipodal tail-biting Euclidean ball
codebook C*(D, K_max) = {+1, -1} * C_TB(D, K_max) via:
  1. Zero-storage orthonormal preconditioning (`apply_transform`).
  2. Dual Midpoint Potential Split cyclic Viterbi (Triton for S = 16, 64 on CUDA;
     exact PyTorch fallback for arbitrary nu or CPU), controlled solely by the
     continuous certified tolerance `tol_delta >= 0.0` (0.0 = globally exact).
  3. Energy-indexed constrained search for exact projection, or radial
      approximation for high-throughput batches. Viterbi tolerance applies
      to each fixed radius, not the choice of radius.
  4. Rational optimal conformal scaling s*(mu).
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, Sequence

import torch

from .ball_codec import find_kmax_for_rate
from .conformal import apply_inverse_transform, apply_scale_invariant, apply_transform
from .exact_ball import BallPoint, alignment_frontier, exact_ball, shape_costs
from . import shared_ball
from .trellis import build_trellis_tables, tail_biting_inverse_matrix
from .triton_kernels import HAS_TRITON, get_triton_tb_kernels

if HAS_TRITON:
    import triton


def _cosine_sq_score(y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    dot = (y * u).sum(dim=-1)
    un2 = (u * u).sum(dim=-1).clamp(min=1e-30)
    return (dot * dot) / un2


class SphericalTrellisQuantizer:
    """
    Zero-LUT, continuous-rate spherical tail-biting trellis quantizer on C*.

    Parameters
    ----------
    nu : int
        Trellis memory (state count S = 2^nu); supported values: 2, 4, 6, 8.
    device : torch.device | str
        Compute device ("cuda" uses fused Triton kernels for nu in {4, 6}).
    tol_delta : float
        Relative tolerance for the fixed-radius Viterbi problem (0.0 = exact;
        float("inf") skips Stage-2b refinement).
    """

    def __init__(
        self,
        nu: int,
        device: torch.device | str = "cuda",
        *,
        tol_delta: float = 0.0,
    ):
        if tol_delta < 0.0 or math.isnan(tol_delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {tol_delta}.")
        self.nu = nu
        self.S = 1 << nu
        self.tol_delta = float(tol_delta)
        self.device = torch.device(device)
        prev_s, prev_c, next_s, next_c = build_trellis_tables(nu)
        self.prev_s_i32 = torch.tensor(prev_s, dtype=torch.int32, device=self.device).contiguous()
        self.prev_c_i32 = torch.tensor(prev_c, dtype=torch.int32, device=self.device).contiguous()
        self.next_s_i32 = torch.tensor(next_s, dtype=torch.int32, device=self.device).contiguous()
        self.next_c_i32 = torch.tensor(next_c, dtype=torch.int32, device=self.device).contiguous()
        self.prev_s_i64 = self.prev_s_i32.long()
        self.prev_c_i64 = self.prev_c_i32.long()
        self.next_s_i64 = self.next_s_i32.long()
        self.next_c_i64 = self.next_c_i32.long()
        self.offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=self.device).view(1, 1, 4)
        self._triton_tb = get_triton_tb_kernels(nu) if self.device.type == "cuda" else None
        self._split_ws: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}

    @torch.no_grad()
    def _split_pass_triton(
        self, Z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self._triton_tb is not None
        k_split, _, _ = self._triton_tb
        N, D = Z.shape
        M = D // 2
        S = self.S
        use_hi = S > 32
        BLOCK_N = 64

        L = torch.empty((N, S), dtype=torch.float32, device=Z.device)
        U = torch.empty_like(Z)
        K = torch.empty(N, dtype=torch.int64, device=Z.device)
        DONE = torch.empty(N, dtype=torch.int8, device=Z.device)
        SSTAR = torch.empty(N, dtype=torch.int32, device=Z.device)
        ws_key = (N, D, Z.device.index or 0)
        ws = self._split_ws.get(ws_key)
        if ws is None:
            if len(self._split_ws) >= 8:
                self._split_ws.clear()
            ws = (
                torch.empty((N, S), dtype=torch.float32, device=Z.device),
                torch.empty((N, S), dtype=torch.float32, device=Z.device),
                torch.empty((N, S), dtype=torch.float32, device=Z.device),
                torch.empty((N, M), dtype=torch.uint32, device=Z.device),
                torch.empty((N, D - M), dtype=torch.uint32, device=Z.device),
                torch.empty((N, M) if use_hi else (1,), dtype=torch.uint32, device=Z.device),
                torch.empty((N, D - M) if use_hi else (1,), dtype=torch.uint32, device=Z.device),
            )
            self._split_ws[ws_key] = ws
        FM, PHI, B1, BP1_lo, BP2_lo, BP1_hi, BP2_hi = ws

        k_split[(triton.cdiv(N, BLOCK_N),)](
            Z, L, U, K, DONE, SSTAR,
            FM, PHI, B1, BP1_lo, BP1_hi, BP2_lo, BP2_hi,
            self.prev_s_i32, self.prev_c_i32, self.next_s_i32, self.next_c_i32,
            N, D, M, Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )
        return L, U, K, DONE == 1, SSTAR

    @torch.no_grad()
    def _eval_cost_triton(self, Z: torch.Tensor, src_idx: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        assert self._triton_tb is not None
        _, k_cost, _ = self._triton_tb
        n_items = int(src_idx.numel())
        out = torch.empty(n_items, dtype=torch.float32, device=Z.device)
        BLOCK_N = 64
        k_cost[(triton.cdiv(n_items, BLOCK_N),)](
            Z, src_idx.to(torch.int32).contiguous(), s0.to(torch.int32).contiguous(), out,
            n_items, Z.shape[1], Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )
        return out

    @torch.no_grad()
    def _trace_triton(
        self,
        Z: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        s0: torch.Tensor,
        flip: torch.Tensor,
        U: torch.Tensor,
        K: torch.Tensor,
    ) -> None:
        assert self._triton_tb is not None
        _, _, k_trace = self._triton_tb
        n_items = int(src_idx.numel())
        D = Z.shape[1]
        use_hi = self.S > 32
        BLOCK_N = 64
        BP_lo = torch.empty((n_items, D), dtype=torch.uint32, device=Z.device)
        BP_hi = torch.empty((n_items, D) if use_hi else (1,), dtype=torch.uint32, device=Z.device)
        k_trace[(triton.cdiv(n_items, BLOCK_N),)](
            Z,
            src_idx.to(torch.int32).contiguous(),
            dst_idx.to(torch.int32).contiguous(),
            s0.to(torch.int32).contiguous(),
            flip.to(torch.int8).contiguous(),
            U, K, BP_lo, BP_hi,
            self.prev_s_i32, self.prev_c_i32,
            n_items, D, Z.stride(0), BLOCK_N=BLOCK_N, num_warps=2,
        )

    @torch.no_grad()
    def _split_pass_torch(
        self, Z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N, D = Z.shape
        S = self.S
        M = D // 2
        ps, pc = self.prev_s_i64, self.prev_c_i64
        ns, nc = self.next_s_i64, self.next_c_i64
        dev = Z.device

        u_near = 4.0 * torch.floor((Z.unsqueeze(-1) - self.offsets) * 0.25 + 0.5) + self.offsets
        d = (Z.unsqueeze(-1) - u_near) ** 2

        Fm = torch.zeros((N, S), dtype=torch.float32, device=dev)
        for t in range(M):
            Fm = (Fm[:, ps] + d[:, t][:, pc]).min(dim=2).values
        Bm = torch.zeros((N, S), dtype=torch.float32, device=dev)
        for t in range(D - 1, M - 1, -1):
            Bm = (Bm[:, ns] + d[:, t][:, nc]).min(dim=2).values
        phi = 0.5 * (Bm - Fm)

        B1 = phi.clone()
        bp1 = torch.empty((M, N, S), dtype=torch.uint8, device=dev)
        for t in range(M - 1, -1, -1):
            B1, ch = (B1[:, ns] + d[:, t][:, nc]).min(dim=2)
            bp1[t] = ch.to(torch.uint8)
        F2 = -phi.clone()
        bp2 = torch.empty((D - M, N, S), dtype=torch.uint8, device=dev)
        for t in range(M, D):
            F2, ch = (F2[:, ps] + d[:, t][:, pc]).min(dim=2)
            bp2[t - M] = ch.to(torch.uint8)

        L = B1 + F2
        _, sstar = L.min(dim=1)
        ar = torch.arange(N, device=dev)
        U = torch.empty((N, D), dtype=torch.float32, device=dev)
        cur1 = sstar.clone()
        for t in range(M):
            b = bp1[t, ar, cur1].long()
            U[:, t] = u_near[ar, t, nc[cur1, b]]
            cur1 = ns[cur1, b]
        cur2 = sstar.clone()
        for t in range(D - 1, M - 1, -1):
            b = bp2[t - M, ar, cur2].long()
            U[:, t] = u_near[ar, t, pc[cur2, b]]
            cur2 = ps[cur2, b]
        done = cur1 == cur2
        v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
        K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        return L, U, K, done, sstar.to(torch.int32), u_near, d

    @torch.no_grad()
    def _eval_cost_torch(self, d: torch.Tensor, src_idx: torch.Tensor, s0: torch.Tensor) -> torch.Tensor:
        n_items = int(src_idx.numel())
        D = d.shape[1]
        S = self.S
        ps, pc = self.prev_s_i64, self.prev_c_i64
        dev = d.device
        out = torch.empty(n_items, dtype=torch.float32, device=dev)
        blk = 4096
        for st in range(0, n_items, blk):
            en = min(st + blk, n_items)
            nb = en - st
            sl = src_idx[st:en].long()
            s0_b = s0[st:en].long()
            cost = torch.full((nb, S), 1e30, dtype=torch.float32, device=dev)
            cost[torch.arange(nb, device=dev), s0_b] = 0.0
            d_sub = d[sl]
            for t in range(D):
                cost = (cost[:, ps] + d_sub[:, t][:, pc]).min(dim=2).values
            out[st:en] = cost[torch.arange(nb, device=dev), s0_b]
        return out

    @torch.no_grad()
    def _trace_torch(
        self,
        u_near: torch.Tensor,
        d: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        s0: torch.Tensor,
        flip: torch.Tensor,
        U: torch.Tensor,
        K: torch.Tensor,
    ) -> None:
        n_items = int(src_idx.numel())
        D = d.shape[1]
        S = self.S
        ps, pc = self.prev_s_i64, self.prev_c_i64
        dev = d.device
        sl = src_idx.long()
        s0_l = s0.long()
        cost = torch.full((n_items, S), 1e30, dtype=torch.float32, device=dev)
        ar = torch.arange(n_items, device=dev)
        cost[ar, s0_l] = 0.0
        d_sub = d[sl]
        bp = torch.empty((D, n_items, S), dtype=torch.uint8, device=dev)
        for t in range(D):
            cost, ch = (cost[:, ps] + d_sub[:, t][:, pc]).min(dim=2)
            bp[t] = ch.to(torch.uint8)
        cur = s0_l.clone()
        U_tr = torch.empty((n_items, D), dtype=torch.float32, device=dev)
        u_sub = u_near[sl]
        for t in range(D - 1, -1, -1):
            b = bp[t, ar, cur].long()
            U_tr[:, t] = u_sub[ar, t, pc[cur, b]]
            cur = ps[cur, b]
        v_abs = torch.floor(2.0 * U_tr.abs() + 0.5).long()
        K_tr = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        U_tr = torch.where(flip.bool().unsqueeze(-1), -U_tr, U_tr)
        U[dst_idx.long()] = U_tr
        K[dst_idx.long()] = K_tr

    @torch.no_grad()
    def _viterbi_tb_single(self, Z: torch.Tensor, tol_delta: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact / (1 + tol_delta)-certified single-sign tail-biting Viterbi on C_TB."""
        Z = Z.contiguous().float()
        N, D = Z.shape
        dev = Z.device
        eps_f32 = torch.finfo(torch.float32).eps
        use_triton = self._triton_tb is not None and Z.is_cuda and D >= 2

        if use_triton:
            L, U, K, done, sstar = self._split_pass_triton(Z)
            eval_cost = lambda src, s0: self._eval_cost_triton(Z, src, s0)
            do_trace = lambda src, dst, s0, fl: self._trace_triton(Z, src, dst, s0, fl, U, K)
        else:
            L, U, K, done, sstar, u_near, d_mat = self._split_pass_torch(Z)
            eval_cost = lambda src, s0: self._eval_cost_torch(d_mat, src, s0)
            do_trace = lambda src, dst, s0, fl: self._trace_torch(u_near, d_mat, src, dst, s0, fl, U, K)

        uncert = ~done
        if not uncert.any():
            return U, K

        v_2a = uncert.nonzero(as_tuple=True)[0]
        s0_2a = sstar[v_2a]
        best_cost = eval_cost(v_2a, s0_2a)
        best_s0 = s0_2a.clone()

        if not math.isinf(tol_delta):
            L_u = L[v_2a]
            ar_u = torch.arange(v_2a.numel(), device=dev)
            tol_b = 8.0 * eps_f32 * best_cost.clamp(min=1.0)
            mask_2b = (1.0 + tol_delta) * L_u < (best_cost - tol_b).unsqueeze(1)
            mask_2b[ar_u, s0_2a.long()] = False
            if mask_2b.any():
                u_loc, s_cand = mask_2b.nonzero(as_tuple=True)
                cost_2b = eval_cost(v_2a[u_loc], s_cand)
                min_2b = torch.full((v_2a.numel(),), float("inf"), dtype=torch.float32, device=dev)
                min_2b.scatter_reduce_(0, u_loc, cost_2b, reduce="amin", include_self=True)
                tol_w = 4.0 * eps_f32 * best_cost[u_loc].clamp(min=1.0)
                is_win = (cost_2b <= min_2b[u_loc] + tol_w) & (cost_2b < best_cost[u_loc] - tol_w)
                if is_win.any():
                    wu = u_loc[is_win]
                    best_cost[wu] = cost_2b[is_win]
                    best_s0[wu] = s_cand[is_win].to(torch.int32)

        zeros = torch.zeros(v_2a.numel(), dtype=torch.int8, device=dev)
        do_trace(v_2a, v_2a, best_s0, zeros)
        return U, K

    @torch.no_grad()
    def viterbi(self, Z: torch.Tensor, *, tol_delta: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Joint Antipodal Dual-Split Viterbi on C* = {+1, -1} * C_TB.
        Prunes across all 2*S closed loops with provable worst-case optimality ratio
        <= (1 + tol_delta) (0.0 = globally exact).
        """
        Z = Z.contiguous().float()
        N, D = Z.shape
        S = self.S
        tail_biting_inverse_matrix(self.nu, D)
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        if delta < 0.0 or math.isnan(delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {delta}.")

        dev = Z.device
        eps_f32 = torch.finfo(torch.float32).eps
        Z2 = torch.cat([Z, -Z], dim=0).contiguous()
        use_triton = self._triton_tb is not None and Z.is_cuda and D >= 2

        if use_triton:
            L2, U2, K2, done2, sstar2 = self._split_pass_triton(Z2)
            eval_cost = lambda src, s0: self._eval_cost_triton(Z2, src, s0)
        else:
            L2, U2, K2, done2, sstar2, u_near2, d2 = self._split_pass_torch(Z2)
            eval_cost = lambda src, s0: self._eval_cost_torch(d2, src, s0)

        ar = torch.arange(N, device=dev)
        L_pos, L_neg = L2[:N], L2[N:]
        done_pos, done_neg = done2[:N], done2[N:]
        ss_pos, ss_neg = sstar2[:N], sstar2[N:]

        c0_cert = torch.where(done_pos, L_pos[ar, ss_pos.long()], torch.full((N,), float("inf"), device=dev))
        c1_cert = torch.where(done_neg, L_neg[ar, ss_neg.long()], torch.full((N,), float("inf"), device=dev))
        best_cost = torch.minimum(c0_cert, c1_cert)
        best_sgn = torch.where(c1_cert < c0_cert, torch.ones(N, dtype=torch.long, device=dev),
                               torch.zeros(N, dtype=torch.long, device=dev))
        best_s0 = torch.where(c1_cert < c0_cert, ss_neg, ss_pos)
        win_from_k1 = done_pos | done_neg

        L_flat = torch.cat([L_pos, L_neg], dim=1)
        L_min, k_star = L_flat.min(dim=1)
        sgn_star = k_star // S
        s0_star = (k_star % S).to(torch.int32)
        star_is_done = torch.where(sgn_star == 0, done_pos & (s0_star == ss_pos), done_neg & (s0_star == ss_neg))

        if math.isinf(delta):
            need_2a = ~win_from_k1
        else:
            finite_bc = torch.isfinite(best_cost)
            tol_0 = torch.where(finite_bc, 8.0 * eps_f32 * best_cost.clamp(min=1.0), torch.zeros_like(best_cost))
            need_2a = (~win_from_k1) | ((~star_is_done) & ((1.0 + delta) * L_min < best_cost - tol_0))

        if need_2a.any():
            v_2a = need_2a.nonzero(as_tuple=True)[0]
            src_2a = sgn_star[v_2a] * N + v_2a
            c_2a = eval_cost(src_2a, s0_star[v_2a])
            imp = c_2a < best_cost[v_2a]
            if imp.any():
                vi = v_2a[imp]
                best_cost[vi] = c_2a[imp]
                best_sgn[vi] = sgn_star[vi]
                best_s0[vi] = s0_star[vi]
                win_from_k1[vi] = False

        if not math.isinf(delta):
            tol_b = 8.0 * eps_f32 * best_cost.clamp(min=1.0)
            mask_2b = (1.0 + delta) * L_flat < (best_cost - tol_b).unsqueeze(1)
            if done_pos.any():
                d0 = done_pos.nonzero(as_tuple=True)[0]
                mask_2b[d0, ss_pos[d0].long()] = False
            if done_neg.any():
                d1 = done_neg.nonzero(as_tuple=True)[0]
                mask_2b[d1, S + ss_neg[d1].long()] = False
            if need_2a.any():
                v2a = need_2a.nonzero(as_tuple=True)[0]
                mask_2b[v2a, k_star[v2a]] = False
            if mask_2b.any():
                v_2b, k_2b = mask_2b.nonzero(as_tuple=True)
                sgn_2b = k_2b // S
                s0_2b = (k_2b % S).to(torch.int32)
                c_2b = eval_cost(sgn_2b * N + v_2b, s0_2b)
                min_2b = torch.full((N,), float("inf"), dtype=torch.float32, device=dev)
                min_2b.scatter_reduce_(0, v_2b, c_2b, reduce="amin", include_self=True)
                tol_w = 4.0 * eps_f32 * best_cost[v_2b].clamp(min=1.0)
                is_win = (c_2b <= min_2b[v_2b] + tol_w) & (c_2b < best_cost[v_2b] - tol_w)
                if is_win.any():
                    wv = v_2b[is_win]
                    best_cost[wv] = c_2b[is_win]
                    best_sgn[wv] = sgn_2b[is_win]
                    best_s0[wv] = s0_2b[is_win]
                    win_from_k1[wv] = False

        U = torch.where((best_sgn == 1).unsqueeze(-1), -U2[N:], U2[:N])
        K = torch.where(best_sgn == 1, K2[N:], K2[:N])
        need_trace = ~win_from_k1
        if need_trace.any():
            v_tr = need_trace.nonzero(as_tuple=True)[0]
            sgn_tr = best_sgn[v_tr]
            src_tr = sgn_tr * N + v_tr
            if use_triton:
                self._trace_triton(Z2, src_tr, v_tr, best_s0[v_tr], sgn_tr, U, K)
            else:
                self._trace_torch(u_near2, d2, src_tr, v_tr, best_s0[v_tr], sgn_tr, U, K)
        return U, K

    def _auto_chunk(self, N: int, D: int) -> int:
        """Workspace-bounded batch size (~256 MiB cap) derived from (D, S)."""
        use_triton = self._triton_tb is not None and self.device.type == "cuda"
        if use_triton:
            bytes_per_vec = 32 * self.S + (32 if self.S > 32 else 24) * D
        else:
            bytes_per_vec = max(2 * D * self.S + 48 * D, 1)
        return max(1024, min(N, (256 * 1024 * 1024) // max(bytes_per_vec, 1)))

    def encode_ball_exact(
        self, y: torch.Tensor, K_max: int, *, objective: Literal["alignment", "dot"]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact path and polarity for a matrix of rotated vectors, via CPU DP."""
        return exact_ball(y, self.nu, K_max, objective=objective)

    def encode_shared(self, y: torch.Tensor, codec, *, max_bytes: int) -> bytes:
        """Exact packed SSE allocation for rotated rows within an enumerative codec."""
        if codec.nu != self.nu:
            raise ValueError("Mismatched trellis memory")
        return shared_ball.pack(y, codec, max_bytes)

    decode_shared = staticmethod(shared_ball.unpack)

    def alignment_frontier(self, y: torch.Tensor, *, shape_bits: int) -> list[BallPoint]:
        """Nondominated enumerative rank widths and exact squared alignments."""
        return alignment_frontier(y, self.nu, shape_bits)

    def minimum_shape_bits(
        self, y: torch.Tensor, *, shape_bits: int, max_nmse: Fraction, max_abs_bias: Fraction
    ) -> int | None:
        """Minimum feasible rank width up to shape_bits, or None for infeasibility.

        Both constraints are relative to a nonzero vector, before scale rounding.
        Use Fraction for exact decimal constraints.
        """
        limit = Fraction(max_nmse)
        if limit < 0 or not y.any():
            raise ValueError("Expected nonnegative NMSE cap and nonzero target")
        for point in self.alignment_frontier(y, shape_bits=shape_bits):
            error = point.constrained_nmse(max_abs_bias)
            if error is not None and error <= limit:
                return point.shape_bits
        return None

    @torch.no_grad()
    def quantize_rotated_exact(self, y: torch.Tensor, *, shape_bits: int) -> torch.Tensor:
        """MSE projection at a rank budget, excluding the signed scale field.

        The code choice is exact for the supplied coordinates and real scales.
        Computing the final reconstruction and casting back to y.dtype round it.
        This CPU reference synchronizes GPU inputs; use quantize_rotated for
        the approximate throughput path.
        """
        d = y.shape[-1]
        k = len(shape_costs(d, self.nu, shape_bits)) - 1
        rows = y.reshape(-1, d)
        path, sign = self.encode_ball_exact(rows, k, objective="alignment")
        code = path * sign[:, None]
        return apply_scale_invariant(rows, code, mu=0.0).reshape_as(y).to(y.dtype)

    @torch.no_grad()
    def _encode_ball(self, yb: torch.Tensor, K_max: int, tol_delta: float) -> torch.Tensor:
        """
        Approximate radial encoder on C* = {+1, -1} * C_TB:
          1. Stack [+yb, -yb] so each antipodal sign bisects independently inside
             [0, sqrt((D + 8 K_max) / 4) / ||y||_2] without cross-sign overflow.
          2. Retain the highest cosine-alignment valid codeword (K <= K_max) on each sign,
             then pick the better of (u_+, -u_-).
        """
        N, D = yb.shape
        Y2 = torch.cat([yb, -yb], dim=0).contiguous()
        ynorm = torch.linalg.norm(Y2, dim=-1, keepdim=True).clamp(min=1e-12)
        r_max = math.sqrt((D + 8.0 * K_max) / 4.0)
        alpha = r_max / ynorm
        u, K = self._viterbi_tb_single(Y2 * alpha, tol_delta)
        ov = K > K_max
        if ov.any():
            y_ov = Y2[ov]
            hi = alpha[ov].clone()
            lo = torch.zeros_like(hi)
            n_steps = math.ceil(math.log2(max(2.0 * r_max, 2.0 / torch.finfo(torch.bfloat16).eps)))
            best_u = torch.empty_like(y_ov)
            best_sc = torch.full((y_ov.shape[0],), -1.0, device=yb.device)
            for _ in range(n_steps):
                mid = 0.5 * (lo + hi)
                u_m, K_m = self._viterbi_tb_single(y_ov * mid, tol_delta)
                ok = K_m <= K_max
                sc = _cosine_sq_score(y_ov, u_m)
                take = ok & (sc > best_sc)
                best_u = torch.where(take.unsqueeze(-1), u_m, best_u)
                best_sc = torch.where(take, sc, best_sc)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            missing = best_sc < 0.0
            if missing.any():
                u_zero, _ = self._viterbi_tb_single(torch.zeros_like(y_ov[missing]), tol_delta)
                best_u[missing] = u_zero
            u = u.clone()
            u[ov] = best_u
        u_pos, u_neg = u[:N], -u[N:]
        take_neg = _cosine_sq_score(yb, u_neg) > _cosine_sq_score(yb, u_pos)
        return torch.where(take_neg.unsqueeze(-1), u_neg, u_pos)

    @torch.no_grad()
    def _encode_ball_with_sign(self, yb: torch.Tensor, K_max: int, tol_delta: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (u_tb, sign) where u_tb in C_TB(D, K_max) and sign in {-1, +1} (int8), so u = sign * u_tb."""
        N, D = yb.shape
        Y2 = torch.cat([yb, -yb], dim=0).contiguous()
        ynorm = torch.linalg.norm(Y2, dim=-1, keepdim=True).clamp(min=1e-12)
        r_max = math.sqrt((D + 8.0 * K_max) / 4.0)
        alpha = r_max / ynorm
        u, K = self._viterbi_tb_single(Y2 * alpha, tol_delta)
        ov = K > K_max
        if ov.any():
            y_ov = Y2[ov]
            hi = alpha[ov].clone()
            lo = torch.zeros_like(hi)
            n_steps = math.ceil(math.log2(max(2.0 * r_max, 2.0 / torch.finfo(torch.bfloat16).eps)))
            best_u = torch.empty_like(y_ov)
            best_sc = torch.full((y_ov.shape[0],), -1.0, device=yb.device)
            for _ in range(n_steps):
                mid = 0.5 * (lo + hi)
                u_m, K_m = self._viterbi_tb_single(y_ov * mid, tol_delta)
                ok = K_m <= K_max
                sc = _cosine_sq_score(y_ov, u_m)
                take = ok & (sc > best_sc)
                best_u = torch.where(take.unsqueeze(-1), u_m, best_u)
                best_sc = torch.where(take, sc, best_sc)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            missing = best_sc < 0.0
            if missing.any():
                u_zero, _ = self._viterbi_tb_single(torch.zeros_like(y_ov[missing]), tol_delta)
                best_u[missing] = u_zero
            u = u.clone()
            u[ov] = best_u
        u_tb_pos, u_tb_neg = u[:N], u[N:]
        take_neg = _cosine_sq_score(yb, -u_tb_neg) > _cosine_sq_score(yb, u_tb_pos)
        u_tb = torch.where(take_neg.unsqueeze(-1), u_tb_neg, u_tb_pos)
        sign = torch.where(take_neg, -1, 1).to(torch.int8)
        return u_tb, sign


    @torch.no_grad()
    def _encode_ball_with_sign_certified(
        self,
        yb: torch.Tensor,
        K_max: int,
        tol_delta: float,
        *,
        gap_tol: float = 0.0,
        secant_eta: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero gap selects exact squared alignment, including both polarities.

        A positive gap explicitly selects the legacy radial approximation. Its
        gap test is local to a radius, not an alignment guarantee.
        """
        if tol_delta < 0.0 or math.isnan(tol_delta):
            raise ValueError("tol_delta must be nonnegative")
        if gap_tol == 0.0:
            return self.encode_ball_exact(yb, K_max, objective="alignment")
        return self._encode_ball_with_sign_radial(
            yb, K_max, tol_delta, gap_tol=gap_tol, secant_eta=secant_eta
        )

    @torch.no_grad()
    def _encode_ball_with_sign_radial(
        self,
        yb: torch.Tensor,
        K_max: int,
        tol_delta: float,
        *,
        gap_tol: float,
        secant_eta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Bounded radial search on C* = {+1, -1} * C_TB. The following inner-product
        bounds require an exact nearest path for the trial radius. They do not
        certify the final cosine-ranked result. The search can return a feasible
        incumbent at bracket collapse or the iteration limit, even at gap_tol=0.
        Relevant theorems in `STCQuant/FastMorphisms.lean`:
          1. `radial_nn_energy_monotone`: Pass 1 at the exact coset-floor target
             radius `r0 = sqrt(max(R_max^2 - D/4, D/4))` splits each vector into a
             monotone bracket `[alpha0, alpha_max]` (if feasible) or `[0, alpha0]`
             (if overflowed).
          2. `radial_exact_shell_optimality`: if `K(u*) == K_max`, `u*` is provably
              optimal for inner product over the ball for this sign.
          3. `radial_lagrangian_gap_certificate`: for any feasible `u*` (`K <= K_max`)
             at scale `alpha`, every feasible `u` satisfies
               `<y, u> - <y, u*> <= (R_max^2 - ||u*||^2) / (2 * alpha)`,
              giving an early-exit test when the relative gap is at most `gap_tol`.
          4. `safeguarded_secant_contraction`: floor-adjusted energy-ratio secant
             updates clamped into `[lo + eta * (hi - lo), hi - eta * (hi - lo)]`
              leave at most `(1 - eta)` times the previous bracket width.
        """
        if gap_tol < 0.0 or math.isnan(gap_tol):
            raise ValueError(f"gap_tol must be >= 0.0, got {gap_tol}.")
        if not (0.0 < secant_eta <= 0.5):
            raise ValueError(f"secant_eta must be in (0, 0.5], got {secant_eta}.")

        N, D = yb.shape
        Y2 = torch.cat([yb, -yb], dim=0).contiguous()
        ynorm = torch.linalg.norm(Y2, dim=-1, keepdim=True).clamp(min=1e-12)
        r_max_sq = (D + 8.0 * K_max) / 4.0
        r_max = math.sqrt(r_max_sq)
        alpha_max = r_max / ynorm
        eff_r2 = max(r_max_sq - 0.25 * D, 1.0)
        r0 = math.sqrt(max(r_max_sq - 0.25 * D, 0.25 * D))
        alpha0 = r0 / ynorm

        u, K = self._viterbi_tb_single(Y2 * alpha0, tol_delta)
        ok0 = K <= K_max
        u_norm_sq_0 = (D + 8.0 * K.float()) / 4.0
        exact_shell = K == K_max
        if gap_tol > 0.0:
            dot0 = (Y2 * u).sum(dim=-1).clamp(min=1e-12)
            lag_gap0 = (r_max_sq - u_norm_sq_0).clamp(min=0.0) / (2.0 * alpha0.squeeze(-1).clamp(min=1e-12))
            cert0 = ok0 & (exact_shell | (lag_gap0 <= gap_tol * dot0))
        else:
            cert0 = exact_shell

        need = ~cert0
        if need.any():
            idx = need.nonzero(as_tuple=True)[0]
            y_n = Y2[idx]
            ok_n = ok0[idx]
            lo = torch.where(ok_n.unsqueeze(-1), alpha0[idx], torch.zeros_like(alpha0[idx]))
            hi = torch.where(ok_n.unsqueeze(-1), alpha_max[idx], alpha0[idx])
            best_u = u[idx].clone()
            best_sc = torch.where(
                ok_n,
                _cosine_sq_score(y_n, u[idx]),
                torch.full((idx.shape[0],), -1.0, device=yb.device),
            )
            trial = alpha0[idx] * torch.sqrt(eff_r2 / (u_norm_sq_0[idx] - 0.25 * D).clamp(min=1.0)).unsqueeze(-1)
            active = torch.ones((idx.shape[0],), dtype=torch.bool, device=yb.device)

            max_steps = (
                4
                if gap_tol > 0.0
                else math.ceil(math.log2(max(2.0 * r_max, 2.0 / torch.finfo(torch.bfloat16).eps)))
            )
            for _ in range(max_steps):
                act_idx = active.nonzero(as_tuple=True)[0]
                if act_idx.numel() == 0:
                    break
                lo_a = lo[act_idx]
                hi_a = hi[act_idx]
                span = hi_a - lo_a
                eta_eff = torch.where(lo_a == 0.0, torch.full_like(lo_a, 0.005), torch.full_like(lo_a, secant_eta))
                mid = trial[act_idx].clamp(min=lo_a + eta_eff * span, max=hi_a - eta_eff * span)
                y_a = y_n[act_idx]
                u_m, K_m = self._viterbi_tb_single(y_a * mid, tol_delta)
                ok = K_m <= K_max
                sc = _cosine_sq_score(y_a, u_m)
                take = ok & (sc > best_sc[act_idx])
                best_u[act_idx] = torch.where(take.unsqueeze(-1), u_m, best_u[act_idx])
                best_sc[act_idx] = torch.where(take, sc, best_sc[act_idx])

                lo_new = torch.where(ok.unsqueeze(-1), mid, lo_a)
                hi_new = torch.where(ok.unsqueeze(-1), hi_a, mid)
                lo[act_idx] = lo_new
                hi[act_idx] = hi_new

                u_norm_sq_m = (D + 8.0 * K_m.float()) / 4.0
                trial[act_idx] = mid * torch.sqrt(eff_r2 / (u_norm_sq_m - 0.25 * D).clamp(min=1.0)).unsqueeze(-1)

                exact_sh = K_m == K_max
                if gap_tol > 0.0:
                    dot_m = (y_a * u_m).sum(dim=-1).clamp(min=1e-12)
                    lag_gap = (r_max_sq - u_norm_sq_m).clamp(min=0.0) / (2.0 * mid.squeeze(-1).clamp(min=1e-12))
                    cert_d = ok & (exact_sh | (lag_gap <= gap_tol * dot_m))
                else:
                    cert_d = exact_sh
                collapsed = (hi_new - lo_new).squeeze(-1) <= 1e-4 * hi_new.squeeze(-1).clamp(min=1.0)
                done_a = cert_d | (collapsed & (best_sc[act_idx] >= 0.0))
                active[act_idx] = ~done_a

            missing = best_sc < 0.0
            if missing.any():
                y_m = y_n[missing]
                lo_m = torch.zeros_like(hi[missing])
                hi_m = hi[missing].clone()
                bu_m = torch.empty_like(y_m)
                bs_m = torch.full((y_m.shape[0],), -1.0, device=yb.device)
                for _ in range(5):
                    mid_m = 0.5 * (lo_m + hi_m)
                    u_mm, K_mm = self._viterbi_tb_single(y_m * mid_m, tol_delta)
                    ok_m = K_mm <= K_max
                    sc_m = _cosine_sq_score(y_m, u_mm)
                    tk_m = ok_m & (sc_m > bs_m)
                    bu_m = torch.where(tk_m.unsqueeze(-1), u_mm, bu_m)
                    bs_m = torch.where(tk_m, sc_m, bs_m)
                    lo_m = torch.where(ok_m.unsqueeze(-1), mid_m, lo_m)
                    hi_m = torch.where(ok_m.unsqueeze(-1), hi_m, mid_m)
                still = bs_m < 0.0
                if still.any():
                    u_z, _ = self._viterbi_tb_single(torch.zeros_like(y_m[still]), tol_delta)
                    bu_m[still] = u_z
                best_u[missing] = bu_m
            u = u.clone()
            u[idx] = best_u

        u_tb_pos, u_tb_neg = u[:N], u[N:]
        take_neg = _cosine_sq_score(yb, -u_tb_neg) > _cosine_sq_score(yb, u_tb_pos)
        u_tb = torch.where(take_neg.unsqueeze(-1), u_tb_neg, u_tb_pos)
        sign = torch.where(take_neg, -1, 1).to(torch.int8)
        return u_tb, sign

    @torch.no_grad()
    def encode_rotated_packed_soa(
        self,
        y: torch.Tensor,
        rate_bpe: float,
        codec: "GibbsRANSCodec",
        *,
        mu: float = 0.0,
        tol_delta: float | None = None,
        gap_tol: float = 0.0,
        secant_eta: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode rotated vectors y (..., D) into coalesced SoA uint8 Gibbs-rANS slots
        of shape (soa_slot_bytes, N) and signed FP16 scales of shape (N,), ready for
        single-pass `codec.decode_reconstruct_gpu_soa`.
        Zero gap uses exact constrained CPU search before packing. Positive gap
        opts into the fast approximate radial search. The FP16 scale is rounded.
        """
        D = y.shape[-1]
        if gap_tol == 0:
            if not math.isfinite(rate_bpe) or rate_bpe < 0:
                raise ValueError("rate_bpe must be finite and nonnegative")
            K_max = len(shape_costs(D, self.nu, math.floor(D * rate_bpe))) - 1
        else:
            K_max, _ = find_kmax_for_rate(D, rate_bpe)
        if codec.D != D or codec.nu != self.nu or codec.K_max < K_max:
            raise ValueError("The codec must cover the requested dimension, taps and energy budget")
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        Y = (y if gap_tol == 0 and y.dtype == torch.float64 else y.float()).reshape(-1, D)
        N = Y.shape[0]
        chunk = self._auto_chunk(N, D)
        slots_t_out = torch.empty((codec.soa_slot_bytes, N), dtype=torch.uint8, device=Y.device)
        scales_out = torch.empty((N,), dtype=torch.float16, device=Y.device)
        for st in range(0, N, chunk):
            yb = Y[st : st + chunk]
            u_tb, sign = self._encode_ball_with_sign_certified(
                yb, K_max, delta, gap_tol=gap_tol, secant_eta=secant_eta
            )
            u_signed = u_tb * sign.float().unsqueeze(-1)
            inner_prod = (yb * u_signed).sum(dim=-1)
            code_norm_sq = (u_signed * u_signed).sum(dim=-1).clamp(min=1e-12)
            if mu == 0.0:
                sc = inner_prod / code_norm_sq
            elif math.isinf(mu):
                target_norm_sq = (yb * yb).sum(dim=-1)
                denom = torch.where(inner_prod >= 0.0, inner_prod.clamp(min=1e-12), inner_prod.clamp(max=-1e-12))
                sc = target_norm_sq / denom
            else:
                target_norm_sq = (yb * yb).sum(dim=-1).clamp(min=1e-12)
                denom = (code_norm_sq + mu * (inner_prod * inner_prod) / target_norm_sq).clamp(min=1e-12)
                sc = inner_prod * (1.0 + mu) / denom
            m_i16 = ((u_tb.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
            slots_t_out[:, st : st + chunk] = codec.encode_gpu_soa(m_i16)
            scales_out[st : st + chunk] = (sc * sign.float()).to(torch.float16)
        return slots_t_out, scales_out

    @torch.no_grad()
    def encode_rotated_packed(
        self,
        y: torch.Tensor,
        rate_bpe: float,
        codec: "GibbsRANSCodec",
        *,
        mu: float = 0.0,
        tol_delta: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode rotated vectors y (..., D) into packed uint8 Gibbs-rANS slots and signed FP16 scales."""
        orig_lead = y.shape[:-1]
        D = y.shape[-1]
        K_max, _ = find_kmax_for_rate(D, rate_bpe)
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        Y = y.float().reshape(-1, D)
        N = Y.shape[0]
        chunk = self._auto_chunk(N, D)
        slots_out = torch.empty((N, codec.slot_bytes), dtype=torch.uint8, device=Y.device)
        scales_out = torch.empty((N,), dtype=torch.float16, device=Y.device)
        for st in range(0, N, chunk):
            yb = Y[st : st + chunk]
            u_tb, sign = self._encode_ball_with_sign(yb, K_max, delta)
            u_signed = u_tb * sign.float().unsqueeze(-1)
            # Compute rational scale s*(mu) >= 0 and fold sign into signed FP16 scale (0 extra bytes for sign!)
            inner_prod = (yb * u_signed).sum(dim=-1)
            code_norm_sq = (u_signed * u_signed).sum(dim=-1).clamp(min=1e-12)
            if mu == 0.0:
                sc = inner_prod / code_norm_sq
            elif math.isinf(mu):
                target_norm_sq = (yb * yb).sum(dim=-1)
                denom = torch.where(inner_prod >= 0.0, inner_prod.clamp(min=1e-12), inner_prod.clamp(max=-1e-12))
                sc = target_norm_sq / denom
            else:
                target_norm_sq = (yb * yb).sum(dim=-1).clamp(min=1e-12)
                denom = (code_norm_sq + mu * (inner_prod * inner_prod) / target_norm_sq).clamp(min=1e-12)
                sc = inner_prod * (1.0 + mu) / denom
            m_i16 = ((u_tb.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
            slots_out[st : st + chunk] = codec.encode_gpu(m_i16)
            scales_out[st : st + chunk] = (sc * sign.float()).to(torch.float16)
        return slots_out.reshape(*orig_lead, codec.slot_bytes), scales_out.reshape(*orig_lead)

    @torch.no_grad()
    def quantize_rotated(
        self,
        y: torch.Tensor,
        rate_bpe: float,
        *,
        mu: float = 0.0,
        tol_delta: float | None = None,
    ) -> torch.Tensor:
        """Fast radial approximation with rational scale; see quantize_rotated_exact."""
        orig_shape = y.shape
        orig_dtype = y.dtype
        D = orig_shape[-1]
        K_max, _ = find_kmax_for_rate(D, rate_bpe)
        delta = self.tol_delta if tol_delta is None else float(tol_delta)
        if delta < 0.0 or math.isnan(delta):
            raise ValueError(f"tol_delta must be >= 0.0 (or +inf), got {delta}.")

        Y = y.float().reshape(-1, D)
        N = Y.shape[0]
        chunk = self._auto_chunk(N, D)
        out = torch.empty_like(Y)
        for st in range(0, N, chunk):
            yb = Y[st : st + chunk]
            u = self._encode_ball(yb, K_max, delta)
            out[st : st + chunk] = apply_scale_invariant(yb, u, mu=mu)
        return out.reshape(orig_shape).to(orig_dtype)

    @torch.no_grad()
    def quantize(
        self,
        x: torch.Tensor,
        rate_bpe: float,
        *,
        mu: float = 0.0,
        signs: Sequence[torch.Tensor] | None = None,
        tol_delta: float | None = None,
    ) -> torch.Tensor:
        """End-to-end spherical trellis quantization: transform -> quantize_rotated -> inverse."""
        y = apply_transform(x.float(), signs=signs)
        y_hat = self.quantize_rotated(y, rate_bpe, mu=mu, tol_delta=tol_delta)
        return apply_inverse_transform(y_hat, signs=signs).to(x.dtype)


SSTCQQuantizer = SphericalTrellisQuantizer

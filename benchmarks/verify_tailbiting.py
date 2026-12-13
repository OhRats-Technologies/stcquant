#!/usr/bin/env python3
"""Independent verification of tail-biting SS-TCQ claims.

Part 0: GF(2) algebra — M matrix for LFSR trellises, det(I+M^D) ranks,
        bijection test (random m -> s0* solve -> closed path -> decode m,
        s_D == s0, energy identity).
Part 1: WAVA-2 tail-biting encoder (pinned fallback on misses) vs deployed
        encoder at nu=6, D=128 R3/R5 and D=256 R5, N=2048 seed 999.
Part 2: antipodal doubling (encode +/-y, pick per-vector best; sign rides
        in the stored scale, zero extra bits) on top of TB and base.
Part 3: projective ray search (standard encoder, radius grid) spot checks
        D=64 R5 and D=128 R5.

Output: results/verify_tailbiting.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from search_trellis_packing import tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any  # noqa: E402

dev = torch.device("cuda:0")


# ---------------- Part 0: GF(2) algebra ----------------
def gf2_mat(nu, a, bmask):
    # M[i][j]: output bit i from input bit j. (s>>1): newbit[i]=oldbit[i+1];
    # y0*(a^bmask): newbit[i] ^= oldbit[0] * c_i, c = a^bmask.
    c = a ^ bmask
    M = np.zeros((nu, nu), dtype=np.int64)
    for i in range(nu - 1):
        M[i, i + 1] = 1
    for i in range(nu):
        if (c >> i) & 1:
            M[i, 0] ^= 1
    return M


def gf2_mul(A, B):
    return (A @ B) % 2


def gf2_pow(A, e):
    n = A.shape[0]
    R = np.eye(n, dtype=np.int64)
    while e:
        if e & 1:
            R = gf2_mul(R, A)
        A = gf2_mul(A, A)
        e >>= 1
    return R


def gf2_rank(A):
    A = A.copy() % 2
    n, m = A.shape
    r = 0
    for col in range(m):
        piv = next((i for i in range(r, n) if A[i, col]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(n):
            if i != r and A[i, col]:
                A[i] ^= A[r]
        r += 1
    return r


def gf2_solve(A, bvec):
    # solve A x = b over GF2 (A invertible); returns x bits (LSB-first int)
    n = A.shape[0]
    M = np.concatenate([A.copy() % 2, (bvec % 2).reshape(-1, 1)], axis=1)
    where = [-1] * n
    row = 0
    for col in range(n):
        piv = next((i for i in range(row, n) if M[i, col]), None)
        if piv is None:
            continue
        M[[row, piv]] = M[[piv, row]]
        where[col] = row
        for i in range(n):
            if i != row and M[i, col]:
                M[i] ^= M[row]
        row += 1
    x = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if where[i] >= 0:
            x[i] = M[where[i], n]
    return int(sum(int(x[i]) << i for i in range(n)))


def lfsr_next(s, b, a, bmask):
    y0 = s & 1
    return ((s >> 1) ^ (a if y0 else 0) ^ (bmask if b else 0))


def tau_of_m(m):
    v = 2 * m + 1
    return 0 if (v & 7) in (1, 7) else 1


def forward_tb(mseq, s0, a, bmask):
    s = s0
    u = []
    for m in mseq:
        v_abs = 2 * m + 1
        y0 = s & 1
        tau = tau_of_m(m)
        b = y0 ^ tau
        c = (b << 1) | y0
        tmod = 2 * c + 1
        v = v_abs if ((v_abs & 7) == tmod) else -v_abs
        u.append(v / 2)
        s = lfsr_next(s, b, a, bmask)
    return u, s


def part0():
    rng = np.random.default_rng(3)
    out = {}
    for label, nu, a, bm in [("nu4_ungerboeck", 4, 9, 2), ("nu6_deployed", 6, 33, 10),
                             ("nu8_searched", 8, 161, 26), ("nu8_ungerboeck", 8, 142, 58)]:
        M = gf2_mat(nu, a, bm)
        I = np.eye(nu, dtype=np.int64)
        ranks = {}
        for D in (64, 128, 256, 1536):
            MD = gf2_pow(M, D)
            ranks[str(D)] = int(gf2_rank((I + MD) % 2))
        rank_IpM = int(gf2_rank((I + M) % 2))
        # bijection test at D=64
        D = 64
        MD = gf2_pow(M, D)
        A = (I + MD) % 2
        ok = True
        if ranks[str(D)] == nu:
            for _ in range(200):
                mseq = rng.integers(0, 4, size=D)
                _, s_zero = forward_tb(mseq, 0, a, bm)
                # s_zero as bit vector
                bv = np.array([(s_zero >> i) & 1 for i in range(nu)], dtype=np.int64)
                s0star = gf2_solve(A, bv)
                u, s_end = forward_tb(mseq, s0star, a, bm)
                m_dec = [(abs(int(round(2 * x))) - 1) // 2 for x in u]
                tri = sum(int(m) * (int(m) + 1) // 2 for m in mseq)
                tri_u = sum((int(round(abs(2 * x))) ** 2 - 1) // 8 for x in u)
                if s_end != s0star or m_dec != list(mseq) or tri != tri_u:
                    ok = False
                    break
        out[label] = {"nu": nu, "a": a, "b": bm, "rank_I_plus_M": rank_IpM,
                      "rank_I_plus_MD": ranks, "bijection_ok_D64": ok}
        print(label, out[label], flush=True)
    return out


# ---------------- Parts 1-3: encoders ----------------
class TBEncoder:
    def __init__(self, nu, a, bmask):
        self.nu = nu
        self.S = 1 << nu
        ps, pc = tables_lfsr(nu, a, bmask)
        self.ps = torch.tensor(ps, dtype=torch.long, device=dev)
        self.pc = torch.tensor(pc, dtype=torch.long, device=dev)
        self.offsets = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)
        self.ps_np, self.pc_np = ps, pc

    def _dp(self, z, init_state=None, final_state=None):
        # z: [N,T]; returns U [N,T], K [N], start_state[N], end_state[N]
        N, T = z.shape
        S = self.S
        ar = torch.arange(N, device=dev)
        u_near = 4.0 * torch.floor((z.unsqueeze(-1) - self.offsets) * 0.25 + 0.5) + self.offsets
        d = (z.unsqueeze(-1) - u_near) ** 2
        cost = torch.full((N, S), 1e30, device=dev, dtype=torch.float32)
        if init_state is None:
            cost[:, 0] = 0.0
        else:
            cost[:, int(init_state)] = 0.0
        choices = []
        for t in range(T):
            trans = cost[:, self.ps] + d[:, t][:, self.pc]
            newcost, ch = trans.min(dim=2)
            choices.append(ch)
            cost = newcost
        if final_state is None:
            cur = cost.argmin(dim=-1)
        else:
            cur = torch.full((N,), int(final_state), dtype=torch.long, device=dev)
        end_state = cur.clone()
        U = torch.empty_like(z)
        states = {}
        for t in range(T - 1, -1, -1):
            b = choices[t][ar, cur]
            coset = self.pc[cur, b]
            U[:, t] = u_near[ar, t, coset]
            cur = self.ps[cur, b]
            if t == T // 2:
                states["mid"] = cur.clone()
        return U, cur, end_state, states.get("mid")

    def viterbi_tb(self, z):
        # WAVA-2: doubled sequence, take second half; hit if closed.
        N, D = z.shape
        z2 = torch.cat([z, z], dim=1)
        U2, s_start, s_end, s_mid = self._dp(z2)
        U_wava = U2[:, D:]
        hit = (s_end == s_mid)
        # pinned fallback (s0=sD=0) — a TB subcodebook (s0*=0), decoder-consistent
        U_pin, _, _, _ = self._dp(z, init_state=0, final_state=0)
        U = torch.where(hit.unsqueeze(-1), U_wava, U_pin)
        v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
        K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        return U, K, hit

    def encode(self, Y, K_max):
        N, D = Y.shape
        E_max = (D + 8.0 * K_max) / 4.0
        R_init = math.sqrt(max(E_max - 0.08 * D, 0.25 * D))
        ynorm = torch.linalg.norm(Y, dim=-1, keepdim=True).clamp(min=1e-12)
        alpha = R_init / ynorm
        U, K, hit = self.viterbi_tb(Y * alpha)
        ov = K > K_max
        hit_rate = float(hit.float().mean())
        if bool(ov.any()):
            idx = ov.nonzero(as_tuple=True)[0]
            lo = alpha[idx].squeeze(-1) * 0.5
            hi = alpha[idx].squeeze(-1).clone()
            best = torch.full((idx.numel(), D), 0.5, device=dev)
            Ysub = Y[idx]
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                U_m, K_m, _ = self.viterbi_tb(Ysub * mid.unsqueeze(-1))
                ok = K_m <= K_max
                best = torch.where(ok.unsqueeze(-1), U_m, best)
                lo = torch.where(ok, mid, lo)
                hi = torch.where(ok, hi, mid)
            U = U.clone()
            U[idx] = best
        s = (Y * U).sum(dim=-1, keepdim=True) / (U * U).sum(dim=-1, keepdim=True).clamp(min=1e-30)
        return s * U, hit_rate


def gap_of(X, rec, ex_R):
    mse = ((X - rec) ** 2).mean().item()
    return 10 * math.log10(mse * 4.0 ** ex_R)


def main():
    t0 = time.time()
    out = {"part0_gf2": part0()}

    # Part 1+2: TB and TB+antipode vs deployed base, nu=6 (33,10)
    tb = TBEncoder(6, 33, 10)
    qbase = make_q_any(6, tables_lfsr(6, 33, 10))
    recon = {}
    for D, R in ((128, 3.0), (128, 5.0), (256, 5.0), (64, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 2048, D)
        rec_base = qbase.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
        rec_tb, hit = tb.encode(X, K_max)
        rec_tb_neg, _ = tb.encode(-X, K_max)
        cand_neg = -rec_tb_neg
        mse_tb = ((X - rec_tb) ** 2).mean(dim=-1)
        mse_neg = ((X - cand_neg) ** 2).mean(dim=-1)
        use_neg = mse_neg < mse_tb
        rec_both = torch.where(use_neg.unsqueeze(-1), cand_neg, rec_tb)
        key = f"D{D}_R{R}"
        recon[key] = {"base": gap_of(X, rec_base, ex_R), "tb": gap_of(X, rec_tb, ex_R),
                      "tb_anti": gap_of(X, rec_both, ex_R), "wava_hit": hit,
                      "frac_neg_chosen": float(use_neg.float().mean())}
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in recon[key].items()}, flush=True)
    out["tb_vs_base"] = recon

    # Part 3: ray search spot checks (standard encoder, radius grid)
    ray = {}
    for D, R in ((64, 5.0), (128, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 2048, D)
        E_max = (D + 8.0 * K_max) / 4.0
        Rmax = math.sqrt(E_max)
        rec_base = qbase.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
        best_mse = ((X - rec_base) ** 2).mean(dim=-1)
        fracs = np.linspace(0.60, 1.0, 17)
        ynorm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp(min=1e-12)
        for fr in fracs:
            rho = fr * Rmax
            U, K = qbase.viterbi(X * (rho / ynorm))
            feas = K <= K_max
            if not bool(feas.any()):
                continue
            s = (X * U).sum(dim=-1, keepdim=True) / (U * U).sum(dim=-1, keepdim=True).clamp(min=1e-30)
            rec = s * U
            mse = ((X - rec) ** 2).mean(dim=-1)
            better = feas & (mse < best_mse)
            best_mse = torch.where(better, mse, best_mse)
        gap_ray = 10 * math.log10(best_mse.mean().item() * 4.0 ** ex_R)
        ray[f"D{D}_R{R}"] = {"base": gap_of(X, rec_base, ex_R), "ray": gap_ray}
        print(f"ray D{D} R{R}: base {ray[f'D{D}_R{R}']['base']:.4f} ray {gap_ray:.4f}", flush=True)
    out["ray"] = ray
    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "verify_tailbiting.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

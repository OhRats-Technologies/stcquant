#!/usr/bin/env python3
"""Stage 2 verification: exact cyclic TB encoder (per-s0 DP), iterative-init
WAVA hit rate, and base+antipode gains. N=512 for exact TB (64 DPs per call)."""
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stcquant import find_kmax_for_rate  # noqa: E402
from search_trellis_packing import tables_lfsr  # noqa: E402
from search_trellis_stage2 import gauss  # noqa: E402
from search_trellis_stage4 import make_q_any  # noqa: E402

dev = torch.device("cuda:0")
OFFSETS = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=torch.float32, device=dev).view(1, 1, 4)


class DP:
    def __init__(self, nu, a, bmask):
        self.S = 1 << nu
        ps, pc = tables_lfsr(nu, a, bmask)
        self.ps = torch.tensor(ps, dtype=torch.long, device=dev)
        self.pc = torch.tensor(pc, dtype=torch.long, device=dev)

    def run(self, z, init_states=None, final_states=None):
        """init_states/final_states: None (free/0-start) or LongTensor [N] or int."""
        N, D = z.shape
        S = self.S
        ar = torch.arange(N, device=dev)
        u_near = 4.0 * torch.floor((z.unsqueeze(-1) - OFFSETS) * 0.25 + 0.5) + OFFSETS
        d = (z.unsqueeze(-1) - u_near) ** 2
        cost = torch.full((N, S), 1e30, device=dev, dtype=torch.float32)
        if init_states is None:
            cost[:, 0] = 0.0
        elif isinstance(init_states, int):
            cost[:, init_states] = 0.0
        else:
            cost[ar, init_states] = 0.0
        choices = []
        for t in range(D):
            trans = cost[:, self.ps] + d[:, t][:, self.pc]
            newcost, ch = trans.min(dim=2)
            choices.append(ch)
            cost = newcost
        if final_states is None:
            cur = cost.argmin(dim=-1)
        elif isinstance(final_states, int):
            cur = torch.full((N,), int(final_states), dtype=torch.long, device=dev)
        else:
            cur = final_states.clone()
        end_state = cur.clone()
        U = torch.empty_like(z)
        for t in range(D - 1, -1, -1):
            b = choices[t][ar, cur]
            coset = self.pc[cur, b]
            U[:, t] = u_near[ar, t, coset]
            cur = self.ps[cur, b]
        v_abs = torch.floor(2.0 * U.abs() + 0.5).long()
        K = ((v_abs * v_abs - 1) >> 3).sum(dim=-1)
        return U, K, cur, end_state

    def exact_tb(self, z):
        """Min over closed paths: loop s0, init=end=s0, keep best distortion."""
        best_U, best_K, best_d = None, None, None
        for s0 in range(self.S):
            U, K, _, _ = self.run(z, init_states=s0, final_states=s0)
            dist = ((z - U) ** 2).sum(dim=-1)
            if best_U is None:
                best_U, best_K, best_d = U, K, dist
            else:
                take = dist < best_d
                best_U = torch.where(take.unsqueeze(-1), U, best_U)
                best_K = torch.where(take, K, best_K)
                best_d = torch.where(take, dist, best_d)
        return best_U, best_K

    def wava_iter(self, z, passes=2):
        """Iterative-init WAVA: pass1 init 0 -> end e1; pass2 init e1 -> end e2; hit e2==e1."""
        init = None
        U = K = e_start = e_end = None
        for _ in range(passes):
            U, K, s_start, e_end = self.run(z, init_states=init)
            e_start = s_start
            init = e_end
        hit = (e_end == e_start)
        # pinned fallback for misses (decoder-consistent TB subcodebook)
        U_pin, K_pin, _, _ = self.run(z, init_states=0, final_states=0)
        U = torch.where(hit.unsqueeze(-1), U, U_pin)
        K = torch.where(hit, K, K_pin)
        return U, K, hit


def encode_with(Y, K_max, viterbi_fn):
    N, D = Y.shape
    E_max = (D + 8.0 * K_max) / 4.0
    R_init = math.sqrt(max(E_max - 0.08 * D, 0.25 * D))
    ynorm = torch.linalg.norm(Y, dim=-1, keepdim=True).clamp(min=1e-12)
    alpha = (R_init / ynorm).squeeze(-1)
    U, K = viterbi_fn(Y * alpha.unsqueeze(-1))
    ov = K > K_max
    if bool(ov.any()):
        idx = ov.nonzero(as_tuple=True)[0]
        lo = alpha[idx] * 0.5
        hi = alpha[idx].clone()
        best = torch.full((idx.numel(), D), 0.5, device=dev)
        Ysub = Y[idx]
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            U_m, K_m = viterbi_fn(Ysub * mid.unsqueeze(-1))
            ok = K_m <= K_max
            best = torch.where(ok.unsqueeze(-1), U_m, best)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        U = U.clone()
        U[idx] = best
    s = (Y * U).sum(dim=-1, keepdim=True) / (U * U).sum(dim=-1, keepdim=True).clamp(min=1e-30)
    return s * U


def gap(X, rec, ex_R):
    return 10 * math.log10(((X - rec) ** 2).mean().item() * 4.0 ** ex_R)


def main():
    t0 = time.time()
    out = {}
    dp = DP(6, 33, 10)
    qbase = make_q_any(6, tables_lfsr(6, 33, 10))

    # iterative WAVA hit rate (cheap, N=2048)
    for D, R in ((128, 3.0), (64, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 2048, D)
        E_max = (D + 8.0 * K_max) / 4.0
        R_init = math.sqrt(max(E_max - 0.08 * D, 0.25 * D))
        ynorm = torch.linalg.norm(X, dim=-1, keepdim=True).clamp(min=1e-12)
        z = X * (R_init / ynorm)
        _, _, hit2 = dp.wava_iter(z, passes=2)
        _, _, hit3 = dp.wava_iter(z, passes=3)
        print(f"WAVA-iter D{D} R{R}: hit2={float(hit2.float().mean()):.3f} hit3={float(hit3.float().mean()):.3f}", flush=True)
        out[f"wava_hit_D{D}_R{R}"] = {"hit2": float(hit2.float().mean()), "hit3": float(hit3.float().mean())}

    # exact TB + antipode, N=512
    for D, R in ((128, 3.0), (128, 5.0), (64, 5.0)):
        K_max, ex_R = find_kmax_for_rate(D, R)
        X = gauss(999, 512, D)
        rec_base = qbase.quantize_rotated(X, K_max=K_max, scale_lam=0.0, chunk=8192)
        rec_tb = encode_with(X, K_max, lambda z: dp.exact_tb(z)[:2])
        rec_tb_neg = encode_with(-X, K_max, lambda z: dp.exact_tb(z)[:2])
        cand = -rec_tb_neg
        mse_tb = ((X - rec_tb) ** 2).mean(dim=-1)
        mse_neg = ((X - cand) ** 2).mean(dim=-1)
        rec_both = torch.where((mse_neg < mse_tb).unsqueeze(-1), cand, rec_tb)
        # base + antipode (standard encoder)
        rec_base_neg = qbase.quantize_rotated(-X, K_max=K_max, scale_lam=0.0, chunk=8192)
        cand_b = -rec_base_neg
        mse_b = ((X - rec_base) ** 2).mean(dim=-1)
        mse_bn = ((X - cand_b) ** 2).mean(dim=-1)
        rec_base_anti = torch.where((mse_bn < mse_b).unsqueeze(-1), cand_b, rec_base)
        key = f"D{D}_R{R}"
        out[key] = {"base": gap(X, rec_base, ex_R), "tb_exact": gap(X, rec_tb, ex_R),
                    "tb_exact_anti": gap(X, rec_both, ex_R), "base_anti": gap(X, rec_base_anti, ex_R)}
        print(key, {k: round(v, 4) for k, v in out[key].items()}, flush=True)

    out["wall_s"] = round(time.time() - t0, 1)
    p = Path(__file__).resolve().parent / "results" / "verify_tailbiting2.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"saved {p} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Verification of Decoupled Scale-Invariant Quantization (OPQuant s(lambda))
vs. Multi-Bit Extended RaBitQ (Uniform Grid + Optimal Rescaling Search) and TurboQuant_prod (QJL)
on Synthetic Unit-Sphere Worst-Case Queries & Full 100K x 1K OpenAI3-1536 DBpedia.
Also directly compares Haar-random orthogonal rotation (covered by Householder unbiasedness theorem)
against fixed-sign block-tiled FWHT-256 (empirical near-unbiasedness).
Runs cleanly on CPU so it never interrupts active GPU jobs.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "decoupled_invariants_validation.json"
SNAP_DIR = Path("/home/fer/.cache/huggingface/hub/datasets--Qdrant--dbpedia-entities-openai3-text-embedding-3-large-1536-1M/snapshots/4a9731217921bc476a0f03544f11f22ae4903fa5/data")

LLOYD = {
    1: [-0.79788456, 0.79788456],
    2: [-1.51041761, -0.45278003, 0.45278003, 1.51041761],
    3: [-2.15194567, -1.34390927, -0.75600525, -0.24509416,
         0.24509416,  0.75600525,  1.34390927,  2.15194567],
    4: [-2.732578, -2.069015, -1.618049, -1.256231, -0.942340, -0.656756, -0.388049, -0.128400,
         0.128400,  0.388049,  0.656756,  0.942340,  1.256231,  1.618049,  2.069015,  2.732578],
}
# Optimal uniform mid-riser step for N(0, 1) (Max 1960 Table I)
UNIF_STEP = {1: 1.59577, 2: 0.99570, 3: 0.58602, 4: 0.33520}


def make_hadamard(d: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(d)


def lloyd_codes(y: torch.Tensor, b: int) -> torch.Tensor:
    rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
    z = y / rms
    c = torch.tensor(LLOYD[b], dtype=torch.float32)
    # Chunked to keep RAM bounded on 100K x 1536
    out = torch.empty_like(y)
    for st in range(0, y.shape[0], 20000):
        en = min(st + 20000, y.shape[0])
        idx = (z[st:en].unsqueeze(-1) - c).abs().argmin(dim=-1)
        out[st:en] = c[idx] * rms[st:en]
    return out


def opq_v2_codes(y: torch.Tensor) -> torch.Tensor:
    rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
    tau = 0.98159882 * rms
    codes = torch.where(y < 0.0, torch.where(y < -tau, -10.0, -3.0), torch.where(y < tau, 3.0, 10.0))
    return codes * (0.15104176 * rms)


def rabitq_uniform_codes(y: torch.Tensor, b: int, search_steps: int = 13) -> torch.Tensor:
    """
    Multi-bit Extended RaBitQ (Gao et al., SIGMOD 2025):
    Quantizes rotated vector y onto the symmetric uniform mid-riser integer grid
    {-(2^(b-1)-0.5), ..., +(2^(b-1)-0.5)}, choosing the per-vector grid scale t
    that maximizes cosine similarity <y, c> / (||y|| ||c||) via 1D grid search.
    """
    if b == 1:
        # 1-bit RaBitQ is exact sign(y) (scale-invariant)
        c = torch.sign(y)
        c[c == 0] = 1.0
        return c

    half_lv = float(2 ** (b - 1))
    lo, hi = -half_lv + 0.5, half_lv - 0.5
    base_step = UNIF_STEP[b]
    rms = torch.sqrt((y * y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
    z = y / rms

    # Search multipliers around Max-optimal uniform step [0.75x .. 1.35x]
    mults = np.linspace(0.75, 1.35, search_steps) if search_steps > 1 else [1.0]
    out = torch.empty_like(y)
    for st in range(0, y.shape[0], 20000):
        en = min(st + 20000, y.shape[0])
        zb = z[st:en]
        best_cos = torch.full((en - st,), -1e9, dtype=torch.float32)
        best_c = torch.empty_like(zb)
        for m in mults:
            step = base_step * float(m)
            # Mid-riser quantization: floor(z/step) + 0.5 clamped to [lo, hi]
            q = torch.floor(zb / step) + 0.5
            q = q.clamp(lo, hi)
            dot = (zb * q).sum(dim=-1)
            q_norm = torch.linalg.norm(q, dim=-1).clamp(min=1e-12)
            cos = dot / q_norm
            better = cos > best_cos
            best_cos = torch.where(better, cos, best_cos)
            best_c[better] = q[better]
        out[st:en] = best_c
    return out


def apply_s_ip(y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    dot_yc = (y * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)
    y_n2 = (y * y).sum(dim=-1, keepdim=True)
    return c * (y_n2 / dot_yc)


def main():
    torch.manual_seed(2026)
    # 1. Synthetic unit-sphere exact test (D=256, N=4000): Haar vs Fixed-FWHT vs RaBitQ vs TurboQuant_prod
    D, N = 256, 4000
    X = torch.randn(N, D)
    X = X / X.norm(dim=-1, keepdim=True)
    U = torch.randn(N, D)
    U = U - (U * X).sum(dim=-1, keepdim=True) * X
    U = U / U.norm(dim=-1, keepdim=True)
    Q_half = 0.5 * X + math.sqrt(0.75) * U

    G = torch.randn(D, D)
    Pi, _ = torch.linalg.qr(G)
    S = torch.randn(D, D)
    H = make_hadamard(D)
    sgn = torch.randint(0, 2, (D,), dtype=torch.float32) * 2.0 - 1.0

    Y_pi = X @ Pi.T
    Y_fw = (X * sgn) @ H

    syn_rows = {}
    for b in (1, 2, 3, 4):
        c_pi = lloyd_codes(Y_pi, b)
        X_tq_mse = c_pi @ Pi
        c_prev = torch.zeros_like(Y_pi) if b == 1 else lloyd_codes(Y_pi, b - 1)
        r = Y_pi - c_prev
        rn = r.norm(dim=-1, keepdim=True)
        qs = torch.sign(r @ S.T); qs[qs == 0] = 1.0
        X_tq_prod = (c_prev + (math.sqrt(math.pi / 2.0) / D) * rn * (qs @ S)) @ Pi

        # Haar-rotated OPQuant (covered by Householder theorem)
        c_opq_haar = opq_v2_codes(Y_pi) if b == 2 else c_pi
        X_opq_haar_ip = apply_s_ip(Y_pi, c_opq_haar) @ Pi

        # Fixed-sign FWHT OPQuant (empirical near-unbiasedness)
        c_fw = opq_v2_codes(Y_fw) if b == 2 else lloyd_codes(Y_fw, b)
        dot_yc = (Y_fw * c_fw).sum(-1, keepdim=True).clamp(min=1e-12)
        y_n2 = (Y_fw * Y_fw).sum(-1, keepdim=True)
        c_n2 = (c_fw * c_fw).sum(-1, keepdim=True).clamp(min=1e-12)
        X_opq_mse = ((c_fw * (dot_yc / c_n2)) @ H) * sgn
        X_opq_norm = ((c_fw * torch.sqrt(y_n2 / c_n2)) @ H) * sgn
        X_opq_ip = ((c_fw * (y_n2 / dot_yc)) @ H) * sgn

        # Extended RaBitQ (uniform grid + optimal cosine rescaling search, FWHT)
        c_rbq = rabitq_uniform_codes(Y_fw, b, search_steps=13)
        X_rbq_ip = (apply_s_ip(Y_fw, c_rbq) @ H) * sgn

        syn_rows[str(b)] = {}
        for name, Xh in [
            ("turboquant_mse", X_tq_mse),
            ("turboquant_prod", X_tq_prod),
            ("rabitq_ext_fwht", X_rbq_ip),
            ("opq_haar_s_ip", X_opq_haar_ip),
            ("opq_s_mse", X_opq_mse),
            ("opq_s_norm", X_opq_norm),
            ("opq_s_ip", X_opq_ip),
        ]:
            e_par = (X * Xh).sum(-1) - 1.0
            e_perp = (U * Xh).sum(-1)
            e_half = (Q_half * Xh).sum(-1) - 0.5
            mse = ((X - Xh) ** 2).sum(-1).mean().item()
            syn_rows[str(b)][name] = {
                "bias_ip05": round(float(e_half.mean().item()), 6),
                "dprod_times_d_par": round(float((e_par ** 2).mean().item() * D), 5),
                "dprod_times_d_perp": round(float((e_perp ** 2).mean().item() * D), 5),
                "dprod_times_d_ip05": round(float((e_half ** 2).mean().item() * D), 5),
                "mse": round(float(mse), 5),
                "mean_norm": round(float(Xh.norm(dim=-1).mean().item()), 5),
            }

    # 2. Full 100,000 train x 1,000 query OpenAI3-1536 DBpedia validation
    t0 = time.time()
    arrs = []
    for i in range(3):
        p = SNAP_DIR / f"train-0000{i}-of-00026.parquet"
        col = pq.read_table(p, columns=["text-embedding-3-large-1536-embedding"]).column(0)
        arrs.append(np.stack(col.to_numpy(zero_copy_only=False)).astype(np.float32))
    mat = np.concatenate(arrs, axis=0)
    rng = np.random.default_rng(42)
    idx = rng.choice(mat.shape[0], size=101000, replace=False)
    sel = mat[idx]
    sel /= np.maximum(np.linalg.norm(sel, axis=1, keepdims=True), 1e-12)
    Xd = torch.from_numpy(sel[:100000])
    Qd = torch.from_numpy(sel[100000:101000])

    H256 = make_hadamard(256)
    sgn15 = torch.randint(0, 2, (1536,), dtype=torch.float32) * 2.0 - 1.0
    Y_db = ((Xd * sgn15).view(100000, 6, 256) @ H256).reshape(100000, 1536)
    Q_db = ((Qd * sgn15).view(1000, 6, 256) @ H256).reshape(1000, 1536)

    # Also compute true Haar-random orthogonal rotation on 1536-dim (for exact unbiasedness check!)
    G15 = torch.randn(1536, 1536)
    Pi15, _ = torch.linalg.qr(G15)
    Y_haar = Xd @ Pi15.T
    Q_haar = Qd @ Pi15.T

    exact_ip = Q_db @ Y_db.T  # (1000, 100000)
    exact_top1 = exact_ip.argmax(dim=-1)
    top_mask = exact_ip > 0.15

    db_rows = {}
    print("=== Full 100K x 1K OpenAI3-1536: OPQuant s(lambda) vs. Extended RaBitQ vs. Haar OPQuant ===", flush=True)

    def eval_variant(vname: str, b: int, Y_ref: torch.Tensor, Q_ref: torch.Tensor, Yh: torch.Tensor, encode_s: float):
        iph = Q_ref @ Yh.T
        diff = iph - exact_ip
        mse = float(((Y_ref - Yh) ** 2).sum(-1).mean().item())
        dprod = float((diff ** 2).mean().item())
        bias_all = float(diff.mean().item())
        bias_hi = float(diff[top_mask].mean().item())
        top16 = torch.topk(iph, 16, dim=-1).indices
        r1 = float((top16[:, :1] == exact_top1.unsqueeze(-1)).any(-1).float().mean().item())
        r4 = float((top16[:, :4] == exact_top1.unsqueeze(-1)).any(-1).float().mean().item())
        db_rows[vname] = {
            "bits": b,
            "mse_l2sq": round(mse, 6),
            "ip_mse_dprod": round(dprod, 8),
            "ip_bias": round(bias_all, 7),
            "high_ip_bias_gt015": round(bias_hi, 7),
            "recall_1_1": round(r1, 4),
            "recall_1_4": round(r4, 4),
            "cpu_encode_s": round(encode_s, 3),
        }
        print(
            f"  {vname:24s} | MSE={mse:.5f} | D_prod={dprod:.2e} | bias(>0.15)={bias_hi:+.2e} | R@1={r1:.4f} R@4={r4:.4f} | enc={encode_s:.2f}s",
            flush=True,
        )

    for b in (1, 2, 3, 4):
        # 1. OPQuant (FWHT-256 tiled, O(1) branchless closed-form Voronoi/Lloyd-Max)
        te = time.perf_counter()
        c_blk = opq_v2_codes(Y_db.view(100000, 6, 256)).reshape(100000, 1536) if b == 2 else lloyd_codes(Y_db, b)
        dot_yc = (Y_db * c_blk).sum(-1, keepdim=True).clamp(min=1e-12)
        y_n2 = (Y_db * Y_db).sum(-1, keepdim=True)
        c_n2 = (c_blk * c_blk).sum(-1, keepdim=True).clamp(min=1e-12)
        Yh_ip = c_blk * (y_n2 / dot_yc)
        t_opq = time.perf_counter() - te

        eval_variant(f"opq_{b}b_s_mse", b, Y_db, Q_db, c_blk * (dot_yc / c_n2), t_opq)
        eval_variant(f"opq_{b}b_s_norm", b, Y_db, Q_db, c_blk * torch.sqrt(y_n2 / c_n2), t_opq)
        eval_variant(f"opq_{b}b_s_ip", b, Y_db, Q_db, Yh_ip, t_opq)

        # 2. OPQuant with true Haar orthogonal rotation (covered by Householder unbiasedness theorem!)
        te = time.perf_counter()
        c_h = opq_v2_codes(Y_haar) if b == 2 else lloyd_codes(Y_haar, b)
        Yh_haar_ip = apply_s_ip(Y_haar, c_h)
        t_haar = time.perf_counter() - te
        eval_variant(f"opq_{b}b_haar_s_ip", b, Y_haar, Q_haar, Yh_haar_ip, t_haar)

        # 3. Extended RaBitQ (uniform mid-riser grid + 13-step optimal cosine rescaling search + s_ip)
        te = time.perf_counter()
        c_rbq = rabitq_uniform_codes(Y_db, b, search_steps=13)
        Yh_rbq = apply_s_ip(Y_db, c_rbq)
        t_rbq = time.perf_counter() - te
        eval_variant(f"rabitq_ext_{b}b_fwht", b, Y_db, Q_db, Yh_rbq, t_rbq)

        # 4. Extended RaBitQ with true Haar rotation (exact theoretical setup of Gao et al. 2025)
        te = time.perf_counter()
        c_rbq_h = rabitq_uniform_codes(Y_haar, b, search_steps=13)
        Yh_rbq_h = apply_s_ip(Y_haar, c_rbq_h)
        t_rbq_h = time.perf_counter() - te
        eval_variant(f"rabitq_ext_{b}b_haar", b, Y_haar, Q_haar, Yh_rbq_h, t_rbq_h)

    payload = {
        "synthetic_d256_n4000": syn_rows,
        "openai3_1536_100k": db_rows,
        "wall_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved updated decoupled invariants + RaBitQ validation to {OUT_PATH} in {payload['wall_s']}s")


if __name__ == "__main__":
    main()

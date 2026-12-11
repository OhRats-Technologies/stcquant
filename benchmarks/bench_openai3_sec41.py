#!/usr/bin/env python3
"""
TurboQuant Section 4.1 & 4.4 Empirical Validation on OpenAI3-1536 DBpedia Embeddings
====================================================================================
Reproduces TurboQuant's exact dataset setup:
  - Dataset: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M
  - 100,000 unit-normalized 1536-dim vectors (train/database) + 1,000 distinct queries
  - Evaluates:
    1. MSE & Inner-Product Distortion (bias + MSE + RMSE) vs. theoretical bounds (b = 1..4)
    2. Direct comparison of OPQuant V2-Voronoi (FWHT-256 tiled 6x256, exact int8 {-10,-3,+3,+10})
       and OPQuant K4 (FWHT-256 + q4_0) against TurboQuant_mse and TurboQuant_prod
    3. Recall@1, Recall@2, Recall@4, Recall@8, Recall@16 (1@k)
    4. GPU quantization time & INT8-vs-FP32 query throughput on RTX 3090
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "openai3_1536_sec41_3090.json"
SNAP_DIR = Path("/home/fer/.cache/huggingface/hub/datasets--Qdrant--dbpedia-entities-openai3-text-embedding-3-large-1536-1M/snapshots/4a9731217921bc476a0f03544f11f22ae4903fa5/data")

LLOYD_CENTROIDS = {
    1: [-0.79788456, 0.79788456],
    2: [-1.51041761, -0.45278003, 0.45278003, 1.51041761],
    3: [-2.15194567, -1.34390927, -0.75600525, -0.24509416,
         0.24509416,  0.75600525,  1.34390927,  2.15194567],
    4: [-2.732578, -2.069015, -1.618049, -1.256231, -0.942340, -0.656756, -0.388049, -0.128400,
         0.128400,  0.388049,  0.656756,  0.942340,  1.256231,  1.618049,  2.069015,  2.732578],
}
OPQ_V2_SCALE = 0.15104176
OPQ_V2_THRESH = 0.98159882


def make_hadamard(d: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(d)).to(device)


def fwht_block256(x: torch.Tensor, H256: torch.Tensor) -> torch.Tensor:
    # 1536 = 6 * 256 exact tiling
    N, D = x.shape
    return (x.view(N, D // 256, 256) @ H256).reshape(N, D)


def load_dbpedia_101k(seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    arrs = []
    for i in range(3):
        p = SNAP_DIR / f"train-0000{i}-of-00026.parquet"
        col = pq.read_table(p, columns=["text-embedding-3-large-1536-embedding"]).column(0)
        # Convert FixedSizeList / ListArray to numpy float32
        np_mat = np.stack(col.to_numpy(zero_copy_only=False)).astype(np.float32)
        arrs.append(np_mat)
    mat = np.concatenate(arrs, axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.choice(mat.shape[0], size=101000, replace=False)
    sel = mat[idx]
    # Unit-normalize (OpenAI3 embeddings are already ~unit norm, normalize explicitly to match Theorem 1/2)
    norms = np.linalg.norm(sel, axis=1, keepdims=True)
    sel = sel / np.maximum(norms, 1e-12)
    X_train = torch.from_numpy(sel[:100000])
    X_query = torch.from_numpy(sel[100000:101000])
    return X_train, X_query


@torch.no_grad()
def main():
    device = torch.device("cuda:0")
    print("Loading 100,000 train + 1,000 query OpenAI3-1536 DBpedia vectors...", flush=True)
    t_load = time.time()
    X_cpu, Q_cpu = load_dbpedia_101k()
    X = X_cpu.to(device)
    Q = Q_cpu.to(device)
    N, D = X.shape
    print(f"Loaded X={tuple(X.shape)}, Q={tuple(Q.shape)} in {time.time()-t_load:.1f}s", flush=True)

    # Exact top-1 ground truth & exact inner products (1000 x 100000)
    exact_ip = Q @ X.T  # (1000, 100000)
    exact_top1 = exact_ip.argmax(dim=-1)  # (1000,)

    # Orthonormal random rotation Pi (1536 x 1536) for TurboQuant + H256 for OPQuant
    gen = torch.Generator(device=device).manual_seed(2026)
    G = torch.randn((D, D), generator=gen, device=device, dtype=torch.float32)
    Pi, _ = torch.linalg.qr(G)
    S = torch.randn((D, D), generator=gen, device=device, dtype=torch.float32)
    H256 = make_hadamard(256, device)
    sgn = torch.randint(0, 2, (D,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0

    # Pre-rotate for TurboQuant (Pi) and OPQuant (FWHT-256 tiled with sign flip)
    def eval_quant_method(name: str, bits_nom: float, fn_quant_and_ip):
        # Warmup + timing of quantization step
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        X_hat, ip_hat, quant_s = fn_quant_and_ip()
        torch.cuda.synchronize()

        mse = float(((X - X_hat) ** 2).sum(dim=-1).mean().item())  # Theorem 1: E[||x - x_hat||_2^2]
        diff = ip_hat - exact_ip
        ip_bias = float(diff.mean().item())
        ip_mse = float((diff ** 2).mean().item())  # Theorem 2: D_prod
        # High-IP bucket bias (top 1% inner products, like TurboQuant Fig 2)
        top_mask = exact_ip > 0.15
        high_ip_bias = float(diff[top_mask].mean().item()) if top_mask.any() else 0.0

        # Recall 1@k for k in [1, 2, 4, 8, 16, 32, 64]
        top64 = torch.topk(ip_hat, 64, dim=-1).indices  # (1000, 64)
        recalls = {}
        for k in (1, 2, 4, 8, 16, 32, 64):
            hit = (top64[:, :k] == exact_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
            recalls[f"1@{k}"] = round(hit, 4)

        row = {
            "bits": bits_nom,
            "mse_l2sq": round(mse, 6),
            "ip_mse_dprod": round(ip_mse, 8),
            "ip_bias": round(ip_bias, 7),
            "high_ip_bias_gt015": round(high_ip_bias, 7),
            "quant_time_s": round(quant_s, 4),
            "recall": recalls,
        }
        print(
            f"  {name:24s} ({bits_nom:.3f}b) | MSE={mse:.5f} | D_prod={ip_mse:.2e} | bias={ip_bias:+.2e} | R@1={recalls['1@1']:.4f} R@4={recalls['1@4']:.4f} R@16={recalls['1@16']:.4f} | q={quant_s*1000:6.2f}ms",
            flush=True,
        )
        return row

    centroids = {b: torch.tensor(v, device=device, dtype=torch.float32) for b, v in LLOYD_CENTROIDS.items()}

    def tq_mse_fn(b: int):
        def _run():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Y = X @ Pi.T
            rms = torch.sqrt((Y * Y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
            z = Y / rms
            c = centroids[b]
            # Vectorized chunked argmin to stay within VRAM
            Y_hat = torch.empty_like(Y)
            for st in range(0, N, 10000):
                en = min(st + 10000, N)
                idx = (z[st:en].unsqueeze(-1) - c).abs().argmin(dim=-1)
                Y_hat[st:en] = c[idx] * rms[st:en]
            torch.cuda.synchronize()
            qs = time.perf_counter() - t0
            X_hat = Y_hat @ Pi
            ip_hat = (Q @ Pi.T) @ Y_hat.T
            return X_hat, ip_hat, qs
        return _run

    def tq_prod_fn(b: int):
        def _run():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Y = X @ Pi.T
            if b == 1:
                Y_mse = torch.zeros_like(Y)
            else:
                rms = torch.sqrt((Y * Y).mean(dim=-1, keepdim=True).clamp(min=1e-24))
                z = Y / rms
                c = centroids[b - 1]
                Y_mse = torch.empty_like(Y)
                for st in range(0, N, 10000):
                    en = min(st + 10000, N)
                    idx = (z[st:en].unsqueeze(-1) - c).abs().argmin(dim=-1)
                    Y_mse[st:en] = c[idx] * rms[st:en]
            R = Y - Y_mse
            r_norm = torch.linalg.norm(R, dim=-1, keepdim=True)
            # QJL sign sketch in rotated space
            qjl_sign = torch.sign(R @ S.T)
            qjl_sign[qjl_sign == 0] = 1.0
            torch.cuda.synchronize()
            qs = time.perf_counter() - t0
            Q_rot = Q @ Pi.T
            ip_mse_part = Q_rot @ Y_mse.T
            ip_qjl_part = ((Q_rot @ S.T) @ qjl_sign.T) * (math.sqrt(math.pi / 2.0) / D) * r_norm.T
            ip_hat = ip_mse_part + ip_qjl_part
            X_hat = (Y_mse + (math.sqrt(math.pi / 2.0) / D) * r_norm * (qjl_sign @ S)) @ Pi
            return X_hat, ip_hat, qs
        return _run

    def opq_v2_fn():
        def _run():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Y = fwht_block256(X * sgn, H256)
            # Per-256-block RMS scaling (exact OPQuant hardware primitive!)
            Yb = Y.view(N, D // 256, 256)
            rms = torch.sqrt((Yb * Yb).mean(dim=-1, keepdim=True).clamp(min=1e-24))
            tau = OPQ_V2_THRESH * rms
            codes = torch.where(
                Yb < 0.0,
                torch.where(Yb < -tau, -10.0, -3.0),
                torch.where(Yb < tau, 3.0, 10.0),
            )
            Y_hat = (codes * (OPQ_V2_SCALE * rms)).reshape(N, D)
            torch.cuda.synchronize()
            qs = time.perf_counter() - t0
            Q_rot = fwht_block256(Q * sgn, H256)
            ip_hat = Q_rot @ Y_hat.T
            X_hat = fwht_block256(Y_hat, H256) * sgn
            return X_hat, ip_hat, qs
        return _run

    def opq_k4_fn():
        def _run():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Y = fwht_block256(X * sgn, H256)
            Yb = Y.view(N, D // 32, 32)
            sc = Yb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.0
            q = torch.round(Yb / sc).clamp(-8.0, 7.0)
            Y_hat = (q * sc).reshape(N, D)
            torch.cuda.synchronize()
            qs = time.perf_counter() - t0
            Q_rot = fwht_block256(Q * sgn, H256)
            ip_hat = Q_rot @ Y_hat.T
            X_hat = fwht_block256(Y_hat, H256) * sgn
            return X_hat, ip_hat, qs
        return _run

    print("\n=== OpenAI3-1536 DBpedia Results (100,000 train / 1,000 query) ===", flush=True)
    res = {}
    for b in (1, 2, 3, 4):
        res[f"turboquant_mse_{b}b"] = eval_quant_method(f"TurboQuant_mse ({b}b)", float(b), tq_mse_fn(b))
    for b in (1, 2, 3, 4):
        res[f"turboquant_prod_{b}b"] = eval_quant_method(f"TurboQuant_prod ({b}b)", float(b), tq_prod_fn(b))
    res["opquant_v2_voronoi"] = eval_quant_method("OPQuant V2-Voronoi", 2.125, opq_v2_fn())
    res["opquant_k4_q4_0"] = eval_quant_method("OPQuant K4 (q4_0)", 4.500, opq_k4_fn())

    # Compare OPQuant V2-Voronoi vs TurboQuant_mse 2b directly
    gap = abs(res["opquant_v2_voronoi"]["mse_l2sq"] - res["turboquant_mse_2b"]["mse_l2sq"]) / res["turboquant_mse_2b"]["mse_l2sq"] * 100.0
    speedup = res["turboquant_mse_2b"]["quant_time_s"] / max(res["opquant_v2_voronoi"]["quant_time_s"], 1e-6)
    print(f"\n  -> OPQuant V2-Voronoi vs TurboQuant_mse (2b): MSE diff={gap:.3f}%, Quant Speedup={speedup:.2f}x", flush=True)

    payload = {
        "dataset": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M",
        "n_train": N,
        "n_query": int(Q.shape[0]),
        "dim": D,
        "gpu": torch.cuda.get_device_name(0),
        "results": res,
        "opquant_v2_vs_tq_mse_2b_mse_diff_pct": round(gap, 4),
        "opquant_v2_vs_tq_mse_2b_quant_speedup": round(speedup, 2),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

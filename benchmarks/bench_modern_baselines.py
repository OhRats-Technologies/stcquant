#!/usr/bin/env python3
"""
Exact Published 2025-2026 Online Quantization Baselines on Identical Splits
===========================================================================
Implements exact, paper-faithful reference code for:
  1. TurboQuant-MSE & TurboQuant-Outlier (Zandieh et al., ICLR 2026, arXiv:2504.19874)
     - Exact spherical coordinate PDF f(x) propto (1 - x^2)^((d-3)/2) on [-1, 1]
     - Exact 1D Lloyd-Max centroids solved to < 1e-12 convergence
     - Haar random orthogonal rotation Pi in O(d) (QR of Gaussian) + FP16 norm storage
     - Exact Section 4.3 / 5 outlier-channel split (32 outlier ch @ b_hi + 96 ch @ b_lo)
  2. PolarQuant (Han et al., AISTATS 2026, arXiv:2502.02617)
     - Haar random orthogonal rotation S in O(d) (QR of Gaussian)
     - Recursive Cartesian-to-Polar transform for L levels
     - Exact Lemma 2 analytical angle PDFs:
         * level 1: Uniform on [0, 2*pi) (circular uniform centroids)
         * level l >= 2: f_l(psi) propto sin^(2^(l-1) - 1)(2*psi) on [0, pi/2]
     - Exact 1D Lloyd-Max centroids on f_l(psi) + FP16 final radii storage

Evaluates on identical splits to benchmarks/bench_canonical_sstcq.py:
  - Unit sanity checks against published synthetic distortion numbers
  - OpenAI3-1536 (100K database / 1K queries, 10 Haar seeds 101..110)
  - Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct (8K WikiText-103 & 4K GSM8K)
"""
from __future__ import annotations

import gc
import glob
import json
import math
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT))

from stcquant.conformal import apply_scale_invariant, center_keys_prefix

dev = torch.device("cuda:0")

QWEN3_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
LLAMA31_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


# ==============================================================================
# 1. Exact 1D Lloyd-Max Codebook Solvers (Zero Approximation)
# ==============================================================================

def _solve_lloyd_max_1d(grid: np.ndarray, weights: np.ndarray, n_levels: int, max_iter: int = 400) -> np.ndarray:
    """Solve exact 1D weighted k-means (Lloyd-Max) on a fine numerical grid."""
    w = weights / np.sum(weights)
    cdf = np.cumsum(w)
    # Quantile initialization
    q_targets = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
    centroids = np.interp(q_targets, cdf, grid)
    for _ in range(max_iter):
        bounds = 0.5 * (centroids[:-1] + centroids[1:])
        idx = np.searchsorted(bounds, grid)
        new_c = centroids.copy()
        for k in range(n_levels):
            m = idx == k
            wk = w[m].sum()
            if wk > 0:
                new_c[k] = float(np.dot(grid[m], w[m]) / wk)
        if np.max(np.abs(new_c - centroids)) < 1e-12:
            centroids = new_c
            break
        centroids = new_c
    return centroids.astype(np.float32)


@lru_cache(maxsize=64)
def turboquant_spherical_centroids(d: int, bits: int) -> np.ndarray:
    """
    Exact Lloyd-Max centroids for a coordinate of a uniform random unit vector
    on S^(d-1): f_X(x) propto (1 - x^2)^((d - 3) / 2) on [-1, 1] (arXiv:2504.19874).
    """
    n_grid = 65536
    # Restrict support to high-probability region (for large d, |x| > 9/sqrt(d) has density < 1e-18)
    lim = min(1.0 - 1e-7, 9.0 / math.sqrt(d)) if d >= 16 else 1.0 - 1e-7
    grid = np.linspace(-lim, lim, n_grid, dtype=np.float64)
    log_w = 0.5 * (d - 3) * np.log(np.maximum(1.0 - grid * grid, 1e-300))
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    c = _solve_lloyd_max_1d(grid, w, 1 << bits)
    # Symmetrize exactly to eliminate numerical drift
    c = 0.5 * (c - c[::-1])
    return c.astype(np.float32)


@lru_cache(maxsize=64)
def polarquant_angle_centroids(level: int, bits: int) -> np.ndarray:
    """
    Exact Lemma 2 analytical angle centroids for PolarQuant (arXiv:2502.02617):
      - level == 1: Uniform on [0, 2*pi) -> exact uniform bin centers
      - level >= 2: f_l(psi) propto sin^(2^(l-1) - 1)(2*psi) on [0, pi/2]
    """
    K = 1 << bits
    if level == 1:
        return ((np.arange(K, dtype=np.float64) + 0.5) * (2.0 * math.pi / K)).astype(np.float32)
    n_grid = 65536
    grid = np.linspace(1e-7, 0.5 * math.pi - 1e-7, n_grid, dtype=np.float64)
    power = (1 << (level - 1)) - 1
    log_w = power * np.log(np.maximum(np.sin(2.0 * grid), 1e-300))
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    c = _solve_lloyd_max_1d(grid, w, K)
    # Exact symmetry around pi/4
    c = 0.5 * (c + (0.5 * math.pi - c[::-1]))
    return c.astype(np.float32)


def make_haar_orthogonal(d: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    G = torch.randn((d, d), generator=gen, device=device, dtype=torch.float32)
    Q, R = torch.linalg.qr(G)
    # Fix sign of diagonal of R for exact Haar measure on O(d)
    diag_sign = torch.sign(torch.diag(R))
    diag_sign[diag_sign == 0] = 1.0
    return Q * diag_sign.unsqueeze(0)


# ==============================================================================
# 2. Exact TurboQuant (Algorithm 1 & Section 4.3 Outlier Split)
# ==============================================================================

@torch.no_grad()
def turboquant_mse_quantize_rotated(y: torch.Tensor, bits: int, centroids_t: torch.Tensor, fp16_norm: bool = True) -> torch.Tensor:
    """Apply Algorithm 1 scalar quantization to already-rotated vectors y (..., d)."""
    norm = torch.linalg.norm(y, dim=-1, keepdim=True).clamp(min=1e-12)
    y_unit = y / norm
    bounds = 0.5 * (centroids_t[:-1] + centroids_t[1:])
    idx = torch.bucketize(y_unit.contiguous(), bounds)
    y_hat_unit = centroids_t[idx]
    r_stored = norm.half().float() if fp16_norm else norm
    return y_hat_unit * r_stored


# ==============================================================================
# 3. Exact PolarQuant (Algorithm 1 & Section 4.1)
# ==============================================================================

@torch.no_grad()
def polarquant_quantize_rotated(
    y: torch.Tensor,
    levels: int,
    b_per_level: list[int],
    codebooks: list[torch.Tensor],
    fp16_radii: bool = True,
) -> torch.Tensor:
    """
    Apply exact L-level recursive Cartesian-to-Polar quantization to already-rotated
    vectors y (..., d), where (1 << levels) divides d.
    """
    orig_shape = y.shape
    d = orig_shape[-1]
    assert d % (1 << levels) == 0, f"d={d} not divisible by 2^{levels}"
    r = y.reshape(-1, d)
    angles_q = []

    for ell in range(1, levels + 1):
        pairs = r.reshape(r.shape[0], -1, 2)
        a, b = pairs[..., 0], pairs[..., 1]
        r = torch.hypot(a, b)
        psi = torch.atan2(b, a)
        cb = codebooks[ell - 1]
        if ell == 1:
            psi = torch.remainder(psi, 2.0 * math.pi)
            K = 1 << b_per_level[0]
            idx = torch.floor(psi * (K / (2.0 * math.pi))).long().clamp(0, K - 1)
            angles_q.append(cb[idx])
        else:
            bounds = 0.5 * (cb[:-1] + cb[1:])
            idx = torch.bucketize(psi.contiguous(), bounds)
            angles_q.append(cb[idx])

    if fp16_radii:
        r = r.half().float()

    for ell in range(levels, 0, -1):
        psi_q = angles_q[ell - 1]
        a_hat = r * torch.cos(psi_q)
        b_hat = r * torch.sin(psi_q)
        r = torch.stack([a_hat, b_hat], dim=-1).reshape(r.shape[0], -1)

    return r.reshape(orig_shape)


# ==============================================================================
# 4. Mathematical Sanity Check (Verify Exact Published Theoretical Distortion)
# ==============================================================================

@torch.no_grad()
def run_sanity_checks() -> dict:
    print("=== [0] Mathematical Sanity Checks (Synthetic Unit Vectors) ===", flush=True)
    g = torch.Generator(device=dev).manual_seed(2026)
    X128 = torch.randn(8192, 128, generator=g, device=dev)
    X128 = X128 / torch.linalg.norm(X128, dim=-1, keepdim=True)
    Q128 = make_haar_orthogonal(128, 77, dev)
    Y128 = X128 @ Q128.T

    tq_check = {}
    for b in [1, 2, 3, 4]:
        cb = torch.tensor(turboquant_spherical_centroids(128, b), device=dev)
        Yh = turboquant_mse_quantize_rotated(Y128, b, cb, fp16_norm=True)
        mse = ((Y128 - Yh) ** 2).sum(dim=-1).mean().item()
        gap_db = 10.0 * math.log10(mse / (4.0 ** (-b)))
        tq_check[f"b{b}"] = {"mse": round(mse, 6), "gap_vs_4mR_db": round(gap_db, 3)}
        print(f"  TurboQuant-MSE (d=128, b={b}): unit-sphere MSE={mse:.6f} ({gap_db:+.3f} dB vs 4^-R)", flush=True)
    # Published arXiv:2504.19874 bounds: b=1 ~0.36, b=2 ~0.117, b=3 ~0.0345, b=4 ~0.0095
    assert 0.35 < tq_check["b1"]["mse"] < 0.375
    assert 0.11 < tq_check["b2"]["mse"] < 0.125
    assert 0.032 < tq_check["b3"]["mse"] < 0.038
    assert 0.0085 < tq_check["b4"]["mse"] < 0.011

    pq_check = {}
    for name, L, b_list in [
        ("L4_4222_3.875b", 4, [4, 2, 2, 2]),
        ("L7_4222222_3.109b", 7, [4, 2, 2, 2, 2, 2, 2]),
        ("L7_4333333_3.602b", 7, [4, 3, 3, 3, 3, 3, 3]),
        ("L7_5333333_4.102b", 7, [5, 3, 3, 3, 3, 3, 3]),
    ]:
        cbs = [torch.tensor(polarquant_angle_centroids(ell, b_list[ell - 1]), device=dev) for ell in range(1, L + 1)]
        Yh = polarquant_quantize_rotated(Y128, L, b_list, cbs, fp16_radii=True)
        mse = ((Y128 - Yh) ** 2).sum(dim=-1).mean().item()
        norm_err = (torch.linalg.norm(Yh, dim=-1) - 1.0).abs().max().item()
        packed_bpe = ((128 // (1 << L)) * 16 + sum((128 // (1 << ell)) * b_list[ell - 1] for ell in range(1, L + 1))) / 128.0
        gap_db = 10.0 * math.log10(mse / (4.0 ** (-packed_bpe)))
        pq_check[name] = {
            "packed_bpe": round(packed_bpe, 4),
            "mse": round(mse, 6),
            "gap_vs_4mR_db": round(gap_db, 3),
            "max_norm_err": round(norm_err, 6),
        }
        print(f"  PolarQuant ({name}, {packed_bpe:.3f}b): unit-sphere MSE={mse:.6f} ({gap_db:+.3f} dB vs 4^-R), max_norm_err={norm_err:.2e}", flush=True)
    return {"turboquant_mse_d128": tq_check, "polarquant_d128": pq_check}


# ==============================================================================
# 5. OpenAI3-1536 Benchmark (Identical 10-Seed Haar 101..110 Split)
# ==============================================================================

@torch.no_grad()
def run_openai3_polarquant() -> dict:
    print("\n=== [1] OpenAI3-1536 (10-Seed Haar 101..110): PolarQuant & TurboQuant-MSE ===", flush=True)
    shard_paths = sorted(glob.glob("/home/fer/.cache/huggingface/hub/datasets--Qdrant--dbpedia-entities-openai3-text-embedding-3-large-1536-1M/snapshots/*/data/*.parquet"))
    vecs = []
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["text-embedding-3-large-1536-embedding"])
        vecs.append(np.asarray(tbl.column(0).to_pylist(), dtype=np.float32))
        if sum(v.shape[0] for v in vecs) >= 101000:
            break
    all_v = np.concatenate(vecs, axis=0)[:101000]
    all_v = all_v / np.linalg.norm(all_v, axis=1, keepdims=True)
    X = torch.tensor(all_v[:100000], dtype=torch.float32, device=dev)
    Q = torch.tensor(all_v[100000:101000], dtype=torch.float32, device=dev)
    gt_ip = Q @ X.T
    gt_top1 = gt_ip.argmax(dim=-1)
    hi_mask = gt_ip > 0.15

    def eval_ip(QR, XH):
        ip_hat = QR @ XH.T
        dprod = ((ip_hat - gt_ip) ** 2).mean().item()
        r1 = (ip_hat.argmax(dim=-1) == gt_top1).float().mean().item()
        r10 = (ip_hat.topk(10, dim=-1).indices == gt_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
        bias = (ip_hat[hi_mask] - gt_ip[hi_mask]).mean().item()
        return dprod, r1, r10, bias

    # PolarQuant configs that divide D=1536 = 3 * 512 evenly:
    #   - L=4 official (4,2,2,2): 3.875 bpe
    #   - L=9 (5,3,3,3,3,3,3,3,3): (3*16 + 768*5 + 765*3)/1536 = 4.025 bpe
    pq_specs = [
        ("polarquant_L4_3.875b_native", 4, [4, 2, 2, 2], False),
        ("polarquant_L4_3.875b_sip", 4, [4, 2, 2, 2], True),
        ("polarquant_L9_4.025b_native", 9, [5] + [3] * 8, False),
        ("polarquant_L9_4.025b_sip", 9, [5] + [3] * 8, True),
    ]
    pq_cbs = {
        name: [torch.tensor(polarquant_angle_centroids(ell, b_list[ell - 1]), device=dev) for ell in range(1, L + 1)]
        for name, L, b_list, _ in pq_specs
    }
    tq_cb4 = torch.tensor(turboquant_spherical_centroids(1536, 4), device=dev)

    all_names = [n for n, _, _, _ in pq_specs] + ["turboquant_mse_4b_native", "turboquant_mse_4b_sip"]
    raw = {m: {"dprod": [], "r1": [], "r10": [], "bias": []} for m in all_names}

    for seed in range(101, 111):
        R_haar = make_haar_orthogonal(1536, seed, dev)
        XR, QR = X @ R_haar.T, Q @ R_haar.T
        for name, L, b_list, use_sip in pq_specs:
            XH = polarquant_quantize_rotated(XR, L, b_list, pq_cbs[name], fp16_radii=True)
            if use_sip:
                XH = apply_scale_invariant(XR, XH, mu=float("inf"))
            dp, r1, r10, bi = eval_ip(QR, XH)
            raw[name]["dprod"].append(dp); raw[name]["r1"].append(r1); raw[name]["r10"].append(r10); raw[name]["bias"].append(bi)

        # TurboQuant-MSE 4-bit (native & with exact s_ip unbiased scale)
        XH_tq = turboquant_mse_quantize_rotated(XR, 4, tq_cb4, fp16_norm=True)
        for nm, Xt in [("turboquant_mse_4b_native", XH_tq), ("turboquant_mse_4b_sip", apply_scale_invariant(XR, XH_tq, mu=float("inf")))]:
            dp, r1, r10, bi = eval_ip(QR, Xt)
            raw[nm]["dprod"].append(dp); raw[nm]["r1"].append(r1); raw[nm]["r10"].append(r10); raw[nm]["bias"].append(bi)

    summary = {}
    for m in all_names:
        d = raw[m]
        summary[m] = {
            "dprod_mean": float(np.mean(d["dprod"])),
            "dprod_std": float(np.std(d["dprod"], ddof=1)),
            "r1_mean": float(np.mean(d["r1"])),
            "r1_std": float(np.std(d["r1"], ddof=1)),
            "r10_mean": float(np.mean(d["r10"])),
            "bias_mean": float(np.mean(d["bias"])),
        }
        print(f"  {m:30s} | dprod={summary[m]['dprod_mean']:.4e} +/- {summary[m]['dprod_std']:.1e} | R@1={summary[m]['r1_mean']*100:.2f}% | R@10={summary[m]['r10_mean']*100:.2f}% | bias={summary[m]['bias_mean']:+.2e}", flush=True)

    del X, Q, gt_ip
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# ==============================================================================
# 6. LLM KV-Cache Benchmark (Qwen3-4B & Llama-3.1-8B, WT8K & GSM4K)
# ==============================================================================

def load_wikitext_tokens(tok, split_offset: int, length: int) -> list[int]:
    wt_rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    ids = tok.encode(wt_text, add_special_tokens=False)
    return ids[split_offset : split_offset + length + 1]


@torch.no_grad()
def get_ref_lp(model, input_ids: torch.Tensor, chunk: int = 512):
    T = input_ids.shape[1] - 1
    cache = DynamicCache()
    nll, ref = 0.0, []
    for st in range(0, T, chunk):
        en = min(st + chunk, T)
        out = model(input_ids=input_ids[:, st:en], past_key_values=cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        ref.append(lp.squeeze(0).half().cpu())
        del out, lp
    del cache
    torch.cuda.empty_cache()
    return round(math.exp(nll / T), 4), ref


@torch.no_grad()
def eval_kl(model, input_ids: torch.Tensor, ref_lp, cache_fn, chunk: int = 512) -> dict:
    T = input_ids.shape[1] - 1
    cache = cache_fn()
    nll, ks, ag = 0.0, 0.0, 0
    for idx, st in enumerate(range(0, T, chunk)):
        en = min(st + chunk, T)
        out = model(input_ids=input_ids[:, st:en], past_key_values=cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        lr = ref_lp[idx].to(input_ids.device, torch.float32)
        ks += (lr.exp() * (lr - lp.squeeze(0))).sum(dim=-1).sum().item()
        ag += (lr.argmax(dim=-1) == lp.squeeze(0).argmax(dim=-1)).sum().item()
        del out, lp, lr
    del cache
    torch.cuda.empty_cache()
    return {"ppl": round(math.exp(nll / T), 4), "mean_kl": round(ks / T, 6), "top1_agree": round(ag / T, 5)}


class BaselineKVLayer(DynamicLayer):
    def __init__(self, quant_fn, center_keys: bool = False):
        super().__init__()
        self.quant_fn = quant_fn
        self.center_keys = center_keys
        self.c_k = None
        self.q_k = None
        self.q_v = None
        self.state = {}

    def get_seq_length(self, *a, **kw):
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *a, **kw):
        kf, vf = key_states.float(), value_states.float()
        if self.center_keys:
            if self.c_k is None:
                kc, self.c_k = center_keys_prefix(kf, skip_sinks=4, window=256)
            else:
                kc = kf - self.c_k
        else:
            kc = kf
        kq = self.quant_fn(kc, "k", self.state).to(key_states.dtype)
        vq = self.quant_fn(vf, "v", self.state).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class BaselineKVCache(DynamicCache):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


def make_turboquant_mse_fn(Q: torch.Tensor, bits: int, cb: torch.Tensor):
    def fn(x: torch.Tensor, _kind: str, _state: dict) -> torch.Tensor:
        y = x @ Q.T
        yh = turboquant_mse_quantize_rotated(y, bits, cb, fp16_norm=True)
        return yh @ Q
    return fn


def make_turboquant_outlier_fn(Q_hi: torch.Tensor, Q_lo: torch.Tensor, k_hi: int, b_hi: int, b_lo: int, cb_hi: torch.Tensor, cb_lo: torch.Tensor):
    """Exact Section 4.3 / 5 outlier-channel split TurboQuant-MSE (causal prefix channel selection)."""
    def fn(x: torch.Tensor, kind: str, state: dict) -> torch.Tensor:
        B, H, T, D = x.shape
        k_lo = D - k_hi
        key_hi = f"{kind}_hi"
        key_lo = f"{kind}_lo"
        if key_hi not in state:
            # Select top-k_hi highest-energy channels per head on initial prefill chunk (causal)
            energy = (x * x).mean(dim=(0, 2))  # (H, D)
            _, top_idx = torch.topk(energy, k_hi, dim=-1)
            mask = torch.zeros((H, D), dtype=torch.bool, device=x.device)
            mask.scatter_(1, top_idx, True)
            lo_idx_h = torch.stack([torch.nonzero(~mask[h], as_tuple=False).squeeze(-1) for h in range(H)], dim=0)
            state[key_hi] = top_idx
            state[key_lo] = lo_idx_h
        hi_idx = state[key_hi].unsqueeze(0).unsqueeze(2).expand(B, H, T, k_hi)
        lo_idx = state[key_lo].unsqueeze(0).unsqueeze(2).expand(B, H, T, k_lo)
        x_hi = torch.gather(x, -1, hi_idx)
        x_lo = torch.gather(x, -1, lo_idx)
        xh_hat = turboquant_mse_quantize_rotated(x_hi @ Q_hi.T, b_hi, cb_hi, fp16_norm=True) @ Q_hi
        xl_hat = turboquant_mse_quantize_rotated(x_lo @ Q_lo.T, b_lo, cb_lo, fp16_norm=True) @ Q_lo
        out = torch.empty_like(x)
        out.scatter_(-1, hi_idx, xh_hat)
        out.scatter_(-1, lo_idx, xl_hat)
        return out
    return fn


def make_polarquant_fn(Q: torch.Tensor, levels: int, b_list: list[int], cbs: list[torch.Tensor]):
    def fn(x: torch.Tensor, _kind: str, _state: dict) -> torch.Tensor:
        y = x @ Q.T
        yh = polarquant_quantize_rotated(y, levels, b_list, cbs, fp16_radii=True)
        return yh @ Q
    return fn


@torch.no_grad()
def run_llms() -> dict:
    print("\n=== [2] Dense LLMs (Qwen3-4B & Llama-3.1-8B): TurboQuant (ICLR 2026) & PolarQuant (AISTATS 2026) ===", flush=True)
    # Precompute exact centroids
    tq_cbs = {
        (128, 3): torch.tensor(turboquant_spherical_centroids(128, 3), device=dev),
        (128, 4): torch.tensor(turboquant_spherical_centroids(128, 4), device=dev),
        (32, 4): torch.tensor(turboquant_spherical_centroids(32, 4), device=dev),
        (32, 5): torch.tensor(turboquant_spherical_centroids(32, 5), device=dev),
        (96, 3): torch.tensor(turboquant_spherical_centroids(96, 3), device=dev),
    }
    pq_configs = [
        ("polarquant_L7_3.109b", 7, [4, 2, 2, 2, 2, 2, 2], 3.1094),
        ("polarquant_L7_3.602b", 7, [4, 3, 3, 3, 3, 3, 3], 3.6016),
        ("polarquant_L4_3.875b_official", 4, [4, 2, 2, 2], 3.8750),
        ("polarquant_L7_4.102b", 7, [5, 3, 3, 3, 3, 3, 3], 4.1016),
    ]
    pq_cbs = {
        name: [torch.tensor(polarquant_angle_centroids(ell, bl[ell - 1]), device=dev) for ell in range(1, L + 1)]
        for name, L, bl, _ in pq_configs
    }

    out = {}
    for mname, mid in [("Qwen3-4B", QWEN3_MODEL_ID), ("Llama-3.1-8B", LLAMA31_MODEL_ID)]:
        print(f"\n--- Loading {mname} ---", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
        nl = model.config.num_hidden_layers
        wt_ids = torch.tensor([load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=dev)
        gsm = pq.read_table(GSM8K_PARQUET).to_pylist()
        gsm_ids = torch.tensor([tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm), add_special_tokens=False)[:4097]], dtype=torch.long, device=dev)
        bf16_wt, ref_wt = get_ref_lp(model, wt_ids)
        bf16_gsm, ref_gsm = get_ref_lp(model, gsm_ids)
        print(f"  {mname} BF16: WT8K PPL={bf16_wt:.4f}, GSM4K PPL={bf16_gsm:.4f}", flush=True)

        Q128 = [make_haar_orthogonal(128, 2026 + i * 31, dev) for i in range(nl)]
        Q32 = [make_haar_orthogonal(32, 3026 + i * 31, dev) for i in range(nl)]
        Q96 = [make_haar_orthogonal(96, 4026 + i * 31, dev) for i in range(nl)]

        evals = {}
        # 1. TurboQuant-MSE (3-bit & 4-bit, raw published + centered diagnostic)
        tq_specs = [
            ("turboquant_mse_3b", 3.125, False, lambda i: make_turboquant_mse_fn(Q128[i], 3, tq_cbs[(128, 3)])),
            ("turboquant_mse_4b", 4.125, False, lambda i: make_turboquant_mse_fn(Q128[i], 4, tq_cbs[(128, 4)])),
            ("turboquant_mse_3b_centered", 3.125, True, lambda i: make_turboquant_mse_fn(Q128[i], 3, tq_cbs[(128, 3)])),
            ("turboquant_mse_4b_centered", 4.125, True, lambda i: make_turboquant_mse_fn(Q128[i], 4, tq_cbs[(128, 4)])),
            ("turboquant_outlier_32x4_96x3", 3.500, False, lambda i: make_turboquant_outlier_fn(Q32[i], Q96[i], 32, 4, 3, tq_cbs[(32, 4)], tq_cbs[(96, 3)])),
            ("turboquant_outlier_32x5_96x3", 3.750, False, lambda i: make_turboquant_outlier_fn(Q32[i], Q96[i], 32, 5, 3, tq_cbs[(32, 5)], tq_cbs[(96, 3)])),
        ]
        # 2. PolarQuant (published L=4 3.875b + L=7 matched rates + L=4 centered diagnostic)
        for name, L, bl, bpe in pq_configs:
            tq_specs.append((name, bpe, False, lambda i, L=L, bl=bl, name=name: make_polarquant_fn(Q128[i], L, bl, pq_cbs[name])))
        tq_specs.append(("polarquant_L4_3.875b_centered", 3.8750, True, lambda i: make_polarquant_fn(Q128[i], 4, [4, 2, 2, 2], pq_cbs["polarquant_L4_3.875b_official"])))

        for name, bpe, ck, fn_builder in tq_specs:
            def mk_cache(ck=ck, fn_builder=fn_builder):
                return BaselineKVCache([BaselineKVLayer(fn_builder(i), center_keys=ck) for i in range(nl)])
            rw = eval_kl(model, wt_ids, ref_wt, mk_cache)
            rg = eval_kl(model, gsm_ids, ref_gsm, mk_cache)
            evals[name] = {
                "packed_bpe": round(bpe, 4),
                "wt8k_kl": rw["mean_kl"], "wt8k_ppl": rw["ppl"], "wt8k_top1": rw["top1_agree"],
                "gsm4k_kl": rg["mean_kl"], "gsm4k_ppl": rg["ppl"], "gsm4k_top1": rg["top1_agree"],
            }
            print(f"  {name:32s} ({bpe:.3f}b) | WT8K KL={rw['mean_kl']:.5f} PPL={rw['ppl']:.3f} | GSM4K KL={rg['mean_kl']:.5f} PPL={rg['ppl']:.3f}", flush=True)

        out[mname] = {"bf16_wt_ppl": bf16_wt, "bf16_gsm_ppl": bf16_gsm, "evals": evals}
        del model, wt_ids, gsm_ids, ref_wt, ref_gsm
        gc.collect()
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = {
        "timestamp": datetime.now().isoformat(),
        "sanity_checks": run_sanity_checks(),
        "openai3_1536_10seed_haar": run_openai3_polarquant(),
        "llms_wt8k_gsm4k": run_llms(),
    }
    res["wall_s"] = round(time.time() - t0, 1)
    out_p = RES_DIR / "modern_baselines_3090.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_p} (wall={res['wall_s']}s)", flush=True)

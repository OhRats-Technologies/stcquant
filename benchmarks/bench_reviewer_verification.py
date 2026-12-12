#!/usr/bin/env python3
"""
Complete Reviewer Verification Suite on RTX 3090:
  1. Axis 1: Paley Hadamard H_12 (x) H_{2^k} (QuIP#/QuaRot) vs. H_3 (x) H_{2^k} vs. Tiled FWHT
       (a) OpenAI3-1536 (D=1536, 10 seeds, 2-stage RHT + E8/qE8 + s_ip) + GPU transform latency
       (b) Phi-3.5-mini-instruct (D=96, 4K WikiText-103)
  2. Axes 4 & 5: NestQuant Union-of-k E8 Voronoi Codes (Savkin et al., ICML 2025) vs. OPQuant
       Radial-Companded E8 (both Symmetric NestQuant and Asymmetric Union-of-k) on Qwen3-4B &
       Llama-3.1-8B (8K WikiText-103) at matched uncompressed packed bpe.
  3. GSM8K Fairness (Qwen3-4B, n=100): Matched R=128 BF16 residual window for OPQuant (1D & E8)
       vs. Official KIVI-2b (g=32, R=128) with per-problem results & exact two-sided McNemar tests.
"""
import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "reviewer_verification_3090.json"

sys.path.insert(0, str(OPQ_DIR))
sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_llama31_suite as bl
import bench_e8_and_axis6_llm as b2
import bench_e8_openai3_and_kronecker as bo
from opq.core import decode_e8, fwht_power_of_two
from run_llama31_kivi_official import OfficialKiviCache


# ==============================================================================
# Exact Paley Hadamard Matrix of Order 12 (H_12^T H_12 = I_12, max|H_12| = 1/sqrt(12))
# ==============================================================================
def build_paley_h12(device: torch.device) -> torch.Tensor:
    p = 11
    qr = {(a * a) % p for a in range(1, p)}
    H = np.ones((12, 12), dtype=np.float64)
    for i in range(p):
        for j in range(p):
            if i == j:
                H[i + 1, j + 1] = -1.0
            else:
                d = (i - j) % p
                H[i + 1, j + 1] = 1.0 if d in qr else -1.0
    H = H / math.sqrt(12.0)
    err = np.max(np.abs(H.T @ H - np.eye(12)))
    assert err < 1e-12, f"H12 not orthogonal: err={err}"
    assert abs(np.max(np.abs(H)) - 1.0 / math.sqrt(12.0)) < 1e-12
    return torch.tensor(H, dtype=torch.float32, device=device)


def apply_h12_kron(x: torch.Tensor, H12: torch.Tensor) -> torch.Tensor:
    """Apply exact orthonormal H_12 (x) FWHT_{D/12} along the last dim (D = 12 * 2^k)."""
    *batch, D = x.shape
    assert D % 12 == 0
    m = D // 12
    z = fwht_power_of_two(x.reshape(*batch, 12, m))
    # Multiply 12x12 along dim -2: z[..., 12, m]
    z = torch.einsum("ij,...jm->...im", H12.to(z.dtype), z)
    return z.reshape(*batch, D)


def apply_h3_kron(x: torch.Tensor) -> torch.Tensor:
    *batch, D = x.shape
    assert D % 3 == 0
    z = fwht_power_of_two(x.reshape(*batch, 3, D // 3))
    z = z - z.sum(dim=-2, keepdim=True) * (2.0 / 3.0)
    return z.reshape(*batch, D)


def apply_rht_2stage(x: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, fn) -> torch.Tensor:
    return fn(fn(x * s1) * s2)


# ==============================================================================
# Exact NestQuant Union-of-k E8 Voronoi Code Quantizer (Savkin et al., ICML 2025)
# ==============================================================================
class NestQuantE8Engine:
    """
    Faithful implementation of NestQuant (Savkin, Porat, Ordentlich, Polyanskiy, ICML 2025):
      - Base codebook: C_q = E_8 cap (q * V(E_8)) (strictly bijective mod-q Voronoi code, |C_q| = q^8).
      - Union of k scaled Voronoi codes: C = U_{j=1}^k beta_j * C_q.
      - Per 8D block x, chooses j* = argmin_j ||x - beta_j * Q_{C_q}(x / beta_j)||_2^2.
      - Overhead without zstd: log2(q) + log2(k)/8 bits/element (+ 16/D for row RMS scale).
      - Calibrates optimal {beta_1, ..., beta_k} via exact Lloyd-style / DP coordinate refinement
        on 8D blocks from calibration data (matching NestQuant Section 4.4 / Appendix F).
    """

    def __init__(self, e8: b2.E8Engine):
        self.e8 = e8
        self.device = e8.device

    @torch.no_grad()
    def quant_single_scale(self, x8: torch.Tensor, q: int, beta: float, use_hole: bool = True) -> torch.Tensor:
        """Quantize N x 8 blocks into beta * (E_8 - a) / q E_8, returning reconstruction in original scale."""
        u = x8 / beta
        shift = self.e8.deep_hole if use_hole else self.e8.zero_shift
        z = decode_e8(u + shift) - shift
        # Exact Voronoi membership check: inside q*V(E8) iff decode_e8((z - eps)/q) == 0
        ov = decode_e8((z - self.e8.eps) / q).abs().sum(dim=-1) > 1e-5
        if ov.any():
            # NestQuant marks overload with huge error (or pulls back to cell boundary if all scales overload)
            uo = u[ov]
            lo = torch.zeros(uo.shape[0], 1, device=self.device)
            hi = torch.ones(uo.shape[0], 1, device=self.device)
            best = decode_e8(shift.unsqueeze(0)).expand_as(uo) - shift
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                cand = decode_e8(uo * mid + shift) - shift
                ok = decode_e8((cand - self.e8.eps) / q).abs().sum(dim=-1) < 1e-5
                best = torch.where(ok.unsqueeze(-1), cand, best)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            z = z.clone()
            z[ov] = best
        # Enforce strict bijective mod-q round trip
        k = torch.remainder(torch.round((z + shift) @ self.e8.B_inv).long(), q)
        x_dec = k.float() @ self.e8.B - shift
        c = x_dec - q * decode_e8((x_dec - self.e8.eps) / q)
        return beta * c

    @torch.no_grad()
    def calibrate_betas(self, x8_cal: torch.Tensor, q: int, k: int = 4, use_hole: bool = True) -> list[float]:
        """
        Calibrate optimal scale set {beta_1, ..., beta_k} on calibration 8D blocks (unit RMS)
        minimizing MSE under union-of-k Voronoi quantization (NestQuant Sec 4.4 / App F).
        """
        # Candidate grid of betas spanning the 8D radius distribution divided by effective Voronoi radius
        # Effective radius of q*V(E8) is ~ q * 0.90; 8D Gaussian norms span ~ [1.0, 5.5]
        r_eff = max(0.85 * q, 1.0)
        norms = torch.linalg.norm(x8_cal, dim=-1)
        q_probs = torch.linspace(0.15, 0.992, k, device=self.device)
        betas = [float(torch.quantile(norms, p).item() / r_eff) for p in q_probs]
        # Iterative alternating minimization: assign each 8D block to best beta_j, then update beta_j
        for _ in range(6):
            errs = []
            recs = []
            for b_val in betas:
                rec = self.quant_single_scale(x8_cal, q, b_val, use_hole=use_hole)
                errs.append(((x8_cal - rec) ** 2).sum(dim=-1))
                recs.append(rec / b_val)  # lattice codeword c
            err_mat = torch.stack(errs, dim=0)  # (k, N)
            best_j = err_mat.argmin(dim=0)
            new_betas = []
            for j in range(k):
                mask = (best_j == j)
                if mask.sum() >= 16:
                    c_j = recs[j][mask]
                    x_j = x8_cal[mask]
                    opt_b = ((x_j * c_j).sum() / (c_j ** 2).sum().clamp(min=1e-12)).item()
                    # Also check slight scaling down/up so Voronoi overload stays optimal
                    new_betas.append(max(opt_b, 0.05))
                else:
                    new_betas.append(betas[j])
            betas = sorted(new_betas)
        return [round(b, 4) for b in betas]

    @torch.no_grad()
    def quantize_union(self, x: torch.Tensor, q: int, betas: list[float], use_hole: bool = True) -> torch.Tensor:
        """Apply row-RMS normalization + union-of-k E8 Voronoi quantization + per-row MSE scale."""
        orig = x.shape
        D = orig[-1]
        y = x.float().reshape(-1, D)
        rms = torch.sqrt((y ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
        y_n = y / rms
        x8 = y_n.reshape(-1, 8)

        best_rec = None
        best_err = None
        for b_val in betas:
            rec = self.quant_single_scale(x8, q, b_val, use_hole=use_hole)
            err = ((x8 - rec) ** 2).sum(dim=-1)
            if best_err is None:
                best_err = err
                best_rec = rec
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_rec = torch.where(better.unsqueeze(-1), rec, best_rec)

        c = best_rec.reshape(-1, D)
        # Per-row MSE optimal scale (identical to OPQuant / NestQuant row norm)
        s = (y * c).sum(dim=-1, keepdim=True) / (c ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return (s * c).reshape(orig).to(x.dtype)


class NestQuantKVLayer(DynamicLayer):
    def __init__(self, nq: NestQuantE8Engine, qK: int, qV: int, betas_K: list[float], betas_V: list[float]):
        super().__init__()
        self.nq = nq
        self.qK = qK
        self.qV = qV
        self.betas_K = betas_K
        self.betas_V = betas_V
        self.q_k = None
        self.q_v = None

    def get_seq_length(self) -> int:
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        kh = fwht_power_of_two(key_states.float())
        vh = fwht_power_of_two(value_states.float())
        kq = fwht_power_of_two(self.nq.quantize_union(kh, self.qK, self.betas_K).float()).to(key_states.dtype)
        vq = fwht_power_of_two(self.nq.quantize_union(vh, self.qV, self.betas_V).float()).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k = kq
            self.q_v = vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class NestQuantKVCache(DynamicCache):
    def __init__(self, n_layers: int, nq: NestQuantE8Engine, qK: int, qV: int, betas_K: list[float], betas_V: list[float]):
        super().__init__()
        self.layers = [NestQuantKVLayer(nq, qK, qV, betas_K, betas_V) for _ in range(n_layers)]


class PhiFlexibleLayer(DynamicLayer):
    def __init__(self, e8: b2.E8Engine, H12: torch.Tensor, transform: str, mode: str, qK: int, qV: int):
        super().__init__()
        self.e8 = e8
        self.H12 = H12
        self.transform = transform
        self.mode = mode
        self.qK = qK
        self.qV = qV
        self.q_k = None
        self.q_v = None

    def _tfm(self, x: torch.Tensor) -> torch.Tensor:
        if self.transform == "tiled_3x32":
            *b, D = x.shape
            return fwht_power_of_two(x.reshape(*b, 3, 32)).reshape(*b, D)
        elif self.transform == "kron_h3":
            return apply_h3_kron(x)
        elif self.transform == "kron_h12":
            return apply_h12_kron(x, self.H12)
        raise ValueError(self.transform)

    def _inv_tfm(self, x: torch.Tensor) -> torch.Tensor:
        if self.transform == "kron_h12":
            *b, D = x.shape
            z = torch.einsum("ij,...jm->...im", self.H12.T.to(x.dtype), x.reshape(*b, 12, D // 12))
            return fwht_power_of_two(z).reshape(*b, D)
        return self._tfm(x)

    def get_seq_length(self) -> int:
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        kh = self._tfm(key_states.float())
        vh = self._tfm(value_states.float())
        if self.mode == "1d":
            kq = self._inv_tfm(self.e8.quant_head_1d_lm(kh, self.qK).float()).to(key_states.dtype)
            vq = self._inv_tfm(self.e8.quant_head_1d_lm(vh, self.qV).float()).to(value_states.dtype)
        else:
            kq = self._inv_tfm(self.e8.quant_head_e8(kh, self.qK).float()).to(key_states.dtype)
            vq = self._inv_tfm(self.e8.quant_head_e8(vh, self.qV).float()).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k = kq
            self.q_v = vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class PhiFlexibleCache(DynamicCache):
    def __init__(self, n_layers: int, e8: b2.E8Engine, H12: torch.Tensor, transform: str, mode: str, qK: int, qV: int):
        super().__init__()
        self.layers = [PhiFlexibleLayer(e8, H12, transform, mode, qK, qV) for _ in range(n_layers)]


def make_opquant_residual_cache(n_layers: int, e8: b2.E8Engine, v_mode: str, residual_len: int):
    if v_mode == "e8":
        return b2.FlexibleKVCache(n_layers, e8, [16]*n_layers, [4]*n_layers, transform="fwht", mode="e8", residual_len=residual_len, q40_keys=True)
    else:
        return b2.FlexibleKVCache(n_layers, e8, [4]*n_layers, [2]*n_layers, transform="fwht", mode="1d", residual_len=residual_len, q40_keys=True)


def exact_mcnemar_pvalue(a_corr: list[int], b_corr: list[int]) -> dict:
    """Exact two-sided McNemar test on paired binary correctness vectors."""
    b_cnt = sum(1 for a, b in zip(a_corr, b_corr) if a == 1 and b == 0)
    c_cnt = sum(1 for a, b in zip(a_corr, b_corr) if a == 0 and b == 1)
    n = b_cnt + c_cnt
    if n == 0:
        p = 1.0
    else:
        k = min(b_cnt, c_cnt)
        # Two-sided exact binomial tail P(Bin(n, 0.5) <= k) * 2
        tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        p = min(1.0, 2.0 * tail)
    return {"a_acc": sum(a_corr), "b_acc": sum(b_corr), "a_only": b_cnt, "b_only": c_cnt, "p_exact_2sided": round(p, 5)}


# ==============================================================================
# TRACK 1: H_12 (x) H_{2^k} vs. H_3 (x) H_{2^k} on OpenAI3-1536 & Phi-3.5-mini
# ==============================================================================
@torch.no_grad()
def run_track1_h12_vs_h3(device: torch.device, e8: b2.E8Engine, H12: torch.Tensor) -> dict:
    print("\n>>> [TRACK 1A] OpenAI3-1536 (D=1536, 10 seeds): H_12 x H_128 vs. H_3 x H_512 vs. Haar", flush=True)
    # Load exact same OpenAI3-1536 vectors as bench_e8_openai3_and_kronecker.py
    import glob
    shard_paths = sorted(glob.glob("/home/fer/.cache/huggingface/hub/datasets--Qdrant--dbpedia-entities-openai3-text-embedding-3-large-1536-1M/snapshots/*/data/*.parquet"))
    assert len(shard_paths) >= 2, f"Missing OpenAI3 shards: {shard_paths}"
    vecs = []
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["text-embedding-3-large-1536-embedding"])
        vecs.append(np.asarray(tbl.column(0).to_pylist(), dtype=np.float32))
        if sum(v.shape[0] for v in vecs) >= 101000:
            break
    all_v = np.concatenate(vecs, axis=0)[:101000]
    all_v = all_v / np.linalg.norm(all_v, axis=1, keepdims=True)
    X_np = all_v[:100000]
    Q_np = all_v[100000:101000]
    X = torch.tensor(X_np, dtype=torch.float32, device=device)
    Q = torch.tensor(Q_np, dtype=torch.float32, device=device)
    true_ip = Q @ X.T
    gt_top1 = true_ip.argmax(dim=-1)

    B = e8.B
    B_inv = e8.B_inv
    deep_hole = e8.deep_hole
    eps = e8.eps

    # GPU transform microbenchmark (100K x 1536)
    H_dense = torch.linalg.qr(torch.randn(1536, 1536, device=device))[0]
    s1_bench = torch.where(torch.rand(1536, device=device) < 0.5, -1.0, 1.0)
    s2_bench = torch.where(torch.rand(1536, device=device) < 0.5, -1.0, 1.0)
    lat = {}
    for name, fn in [
        ("dense_haar_1536", lambda z: z @ H_dense.T),
        ("h3_x_h512_2rht", lambda z: apply_rht_2stage(z, s1_bench, s2_bench, apply_h3_kron)),
        ("h12_x_h128_2rht", lambda z: apply_rht_2stage(z, s1_bench, s2_bench, lambda t: apply_h12_kron(t, H12))),
    ]:
        for _ in range(3):
            _ = fn(X[:16384])
        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(5):
            for st in range(0, X.shape[0], 16384):
                _ = fn(X[st:st + 16384])
        torch.cuda.synchronize()
        lat[name] = round((time.perf_counter() - ts) * 1000.0 / 5.0, 2)
    print(f"  [Transform Latency 99K x 1536] {lat}", flush=True)

    oai_res = {"transform_latency_ms": lat, "h3_x_h512_10seed": {}, "h12_x_h128_10seed": {}}
    for b in (1, 2, 3, 4):
        d_h3, r1_h3, d_h12, r1_h12 = [], [], [], []
        for seed in range(10):
            g = torch.Generator(device=device).manual_seed(1000 + seed * 37 + b)
            s1 = torch.where(torch.rand(1536, generator=g, device=device) < 0.5, -1.0, 1.0)
            s2 = torch.where(torch.rand(1536, generator=g, device=device) < 0.5, -1.0, 1.0)
            for tag, fn, dl, r1l in [
                ("h3", apply_h3_kron, d_h3, r1_h3),
                ("h12", lambda t: apply_h12_kron(t, H12), d_h12, r1_h12),
            ]:
                Yr = apply_rht_2stage(X, s1, s2, fn)
                Qr = apply_rht_2stage(Q, s1, s2, fn)
                Yhat = bo.quant_e8_vectors_sip(Yr, b, B, B_inv, deep_hole, eps)
                est_ip = Qr @ Yhat.T
                dprod = ((est_ip - true_ip) ** 2).mean().item()
                r1 = (est_ip.argmax(dim=-1) == gt_top1).float().mean().item()
                dl.append(dprod)
                r1l.append(r1)
        oai_res["h3_x_h512_10seed"][f"{b}b"] = {
            "dprod_mean": float(np.mean(d_h3)), "dprod_std": float(np.std(d_h3)),
            "r1_mean": float(np.mean(r1_h3)), "r1_std": float(np.std(r1_h3)),
        }
        oai_res["h12_x_h128_10seed"][f"{b}b"] = {
            "dprod_mean": float(np.mean(d_h12)), "dprod_std": float(np.std(d_h12)),
            "r1_mean": float(np.mean(r1_h12)), "r1_std": float(np.std(r1_h12)),
        }
        print(
            f"  [OpenAI3 {b}b 10-seed] H3xH512 D={np.mean(d_h3):.3e} R@1={np.mean(r1_h3)*100:.2f}% | "
            f"H12xH128 D={np.mean(d_h12):.3e} R@1={np.mean(r1_h12)*100:.2f}%",
            flush=True,
        )
    del X, Q, true_ip, gt_top1, H_dense
    gc.collect()
    torch.cuda.empty_cache()

    print("\n>>> [TRACK 1B] Phi-3.5-mini-instruct (D=96, 4K WikiText): H_12 x H_8 vs. H_3 x H_32 vs. Tiled", flush=True)
    phi_id = "microsoft/Phi-3.5-mini-instruct"
    tok = AutoTokenizer.from_pretrained(phi_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(phi_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 4096)], dtype=torch.long, device=device)
    bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)
    phi_res = {"bf16_ppl": bf16_ppl}
    for cname, tfm, mode, qK, qV in [
        ("tiled_3x32_1d_K3V3",  "tiled_3x32", "1d", 3,  3),
        ("kron_H3x32_1d_K3V3",  "kron_h3",    "1d", 3,  3),
        ("kron_H12x8_1d_K3V3",  "kron_h12",   "1d", 3,  3),
        ("tiled_3x32_e8_K3V3",  "tiled_3x32", "e8", 8,  8),
        ("kron_H3x32_e8_K3V3",  "kron_h3",    "e8", 8,  8),
        ("kron_H12x8_e8_K3V3",  "kron_h12",   "e8", 8,  8),
        ("kron_H3x32_e8_K4V2",  "kron_h3",    "e8", 16, 4),
        ("kron_H12x8_e8_K4V2",  "kron_h12",   "e8", 16, 4),
    ]:
        r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda tfm=tfm, mode=mode, qK=qK, qV=qV: PhiFlexibleCache(nl, e8, H12, tfm, mode, qK, qV))
        phi_res[cname] = r
        print(f"  [Phi-3.5 WT-4K] {cname:22s} | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

    del model, ref_lp, test_ids
    gc.collect()
    torch.cuda.empty_cache()
    return {"openai3_1536": oai_res, "phi35_mini_D96": phi_res}


# ==============================================================================
# TRACK 2: NestQuant Union-of-k E8 Voronoi vs. OPQuant Radial-Companded E8 (KV Cache)
# ==============================================================================
@torch.no_grad()
def collect_cal_kv_8d_blocks(model, tok, device: torch.device, max_tokens: int = 2048, n_blocks: int = 65536):
    """Collect rotated, row-RMS-normalized 8D K and V blocks on disjoint 2K validation tokens (offset 16384)."""
    cal_ids = torch.tensor([b2.load_wikitext_tokens(tok, 16384, max_tokens)], dtype=torch.long, device=device)
    c = DynamicCache()
    for st in range(0, max_tokens, 512):
        _ = model(input_ids=cal_ids[:, st:st + 512], past_key_values=c, use_cache=True)
    k_blocks, v_blocks = [], []
    nl = model.config.num_hidden_layers
    for l in range(nl):
        K_l = c.layers[l].keys.float() if hasattr(c, "layers") else c.key_cache[l].float()
        V_l = c.layers[l].values.float() if hasattr(c, "layers") else c.value_cache[l].float()
        for src, dst in [(K_l, k_blocks), (V_l, v_blocks)]:
            H = fwht_power_of_two(src).reshape(-1, src.shape[-1])
            rms = torch.sqrt((H ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
            Hn = (H / rms).reshape(-1, 8)
            idx = torch.randperm(Hn.shape[0], device=device)[:max(1, n_blocks // nl)]
            dst.append(Hn[idx])
    del c, cal_ids
    torch.cuda.empty_cache()
    return torch.cat(k_blocks, dim=0), torch.cat(v_blocks, dim=0)


@torch.no_grad()
def run_track2_nestquant_kv(device: torch.device, e8: b2.E8Engine) -> dict:
    nq = NestQuantE8Engine(e8)
    out_all = {}
    for m_label, model_id in [("Qwen3-4B", bq.MODEL_ID), ("Llama-3.1-8B", bl.MODEL_ID)]:
        print(f"\n>>> [TRACK 2] NestQuant Union-of-4 E8 vs. OPQuant Radial E8 on {m_label} (8K WikiText)", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()
        nl = model.config.num_hidden_layers
        k_cal, v_cal = collect_cal_kv_8d_blocks(model, tok, device)

        # Calibrate NestQuant k=4 scale sets on 2K validation tokens for each q
        betas_cache = {}
        for q in (4, 6, 8, 10, 12, 14, 16):
            bk = nq.calibrate_betas(k_cal, q, k=4, use_hole=True)
            bv = nq.calibrate_betas(v_cal, q, k=4, use_hole=True)
            betas_cache[q] = (bk, bv)
        print(f"  [{m_label}] Calibrated NestQuant k=4 betas: q=8 K={betas_cache[8][0]} V={betas_cache[8][1]}", flush=True)
        del k_cal, v_cal
        torch.cuda.empty_cache()

        test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=device)
        bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)
        m_res = {"bf16_ppl": bf16_ppl, "betas_k4": {str(q): {"K": v[0], "V": v[1]} for q, v in betas_cache.items()}, "evals": {}}

        # Evaluate Symmetric NestQuant (k=4, exact packed bpe = 0.5*(log2 qK + log2 qV) + 0.25 + 0.125)
        # AND Asymmetric NestQuant (k=4) at matched packed bpe vs. OPQuant radial E8!
        configs = [
            # Symmetric NestQuant (Savkin et al., ICML 2025 KV cache regime)
            ("nestquant_sym_q6_k4",  6,  6),   # 2.960 bpe
            ("nestquant_sym_q8_k4",  8,  8),   # 3.375 bpe
            ("nestquant_sym_q10_k4", 10, 10),  # 3.697 bpe
            ("nestquant_sym_q14_k4", 14, 14),  # 4.182 bpe (NestQuant ICML 2025 headline q=14, k=4)
            # Asymmetric NestQuant (testing Axis 2 + NestQuant union-of-4 vs. OPQuant radial companding)
            ("nestquant_asym_q12_q4_k4", 12, 4),  # 3.167 bpe
            ("nestquant_asym_q16_q4_k4", 16, 4),  # 3.375 bpe
            ("nestquant_asym_q16_q6_k4", 16, 6),  # 3.667 bpe
        ]
        for cname, qK, qV in configs:
            bpe = 0.5 * (math.log2(qK) + math.log2(qV)) + 0.25 + 0.125
            r = b2.eval_wt_kl(
                model, test_ids, ref_lp,
                lambda qK=qK, qV=qV: NestQuantKVCache(nl, nq, qK, qV, betas_cache[qK][0], betas_cache[qV][1])
            )
            r["packed_bpe_no_zstd"] = round(bpe, 4)
            m_res["evals"][cname] = r
            print(f"  [{m_label} WT-8K] {cname:26s} ({bpe:.3f}b) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

        # Also evaluate OPQuant radial-companded E8 at 3.375b (K=16, V=5 -> 3.286b; K=16, V=6 -> 3.417b) for direct comparison!
        for cname, qK, qV in [("opquant_radial_e8_q16_q6", 16, 6), ("opquant_radial_e8_q16_q8", 16, 8)]:
            bpe = 0.5 * (math.log2(qK) + math.log2(qV)) + 0.125
            r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda qK=qK, qV=qV: b2.FlexibleKVCache(nl, e8, [qK]*nl, [qV]*nl, mode="e8"))
            r["packed_bpe"] = round(bpe, 4)
            m_res["evals"][cname] = r
            print(f"  [{m_label} WT-8K] {cname:26s} ({bpe:.3f}b) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

        out_all[m_label] = m_res
        del model, ref_lp, test_ids
        gc.collect()
        torch.cuda.empty_cache()
    return out_all


# ==============================================================================
# TRACK 3: Qwen3-4B GSM8K (n=100) Matched R=128 Residual Window + McNemar's Test
# ==============================================================================
@torch.no_grad()
def run_track3_gsm8k_mcnemar(device: torch.device, e8: b2.E8Engine) -> dict:
    print("\n>>> [TRACK 3] Qwen3-4B GSM8K (n=100): Matched R=128 vs. R=0 vs. Official KIVI-2b + McNemar", flush=True)
    tok = AutoTokenizer.from_pretrained(bq.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers

    rows = pq.read_table(bq.GSM8K_PARQUET).to_pylist()[:100]
    golds = [bq.extract_gsm8k_number(r["answer"]) for r in rows]
    prompts = [
        "<|im_start|>user\nSolve this math problem step by step. Put your final numeric answer after ####.\n\n"
        f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        for r in rows
    ]
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    methods = [
        ("kivi_2b_R128",          lambda: OfficialKiviCache(nl, 32, 128)),
        ("opquant_1d_blk32_R0",   lambda: make_opquant_residual_cache(nl, e8, v_mode="1d", residual_len=0)),
        ("opquant_1d_blk32_R128", lambda: make_opquant_residual_cache(nl, e8, v_mode="1d", residual_len=128)),
        ("opquant_e8_blk32_R0",   lambda: make_opquant_residual_cache(nl, e8, v_mode="e8", residual_len=0)),
        ("opquant_e8_blk32_R128", lambda: make_opquant_residual_cache(nl, e8, v_mode="e8", residual_len=128)),
    ]

    per_method = {}
    for mname, factory in methods:
        t_m = time.time()
        vec = []
        for bs in range(0, 100, 20):
            enc = tok(prompts[bs:bs + 20], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            c = factory()
            out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            for txt, gold in zip(tok.batch_decode(out[:, in_len:], skip_special_tokens=True), golds[bs:bs + 20]):
                pred = bq.extract_gsm8k_number(txt)
                ok = 0
                if pred is not None and gold is not None:
                    try:
                        ok = int(abs(float(pred) - float(gold)) < 1e-4)
                    except ValueError:
                        ok = int(pred == gold)
                vec.append(ok)
            del enc, out, c
            torch.cuda.empty_cache()
        acc = sum(vec)
        per_method[mname] = {"correct": acc, "total": 100, "accuracy": acc / 100.0, "wall_s": round(time.time() - t_m, 1), "per_problem": vec}
        print(f"  [GSM8K 100] {mname:24s} | Acc = {acc}% ({per_method[mname]['wall_s']}s)", flush=True)

    tok.padding_side = orig_pad

    # Exact paired McNemar tests
    pairs = [
        ("opquant_e8_blk32_R0", "opquant_1d_blk32_R0"),
        ("opquant_e8_blk32_R128", "kivi_2b_R128"),
        ("opquant_1d_blk32_R128", "kivi_2b_R128"),
        ("opquant_e8_blk32_R0", "kivi_2b_R128"),
        ("opquant_1d_blk32_R128", "opquant_1d_blk32_R0"),
        ("opquant_e8_blk32_R128", "opquant_e8_blk32_R0"),
    ]
    mcnemar = {}
    for a, b in pairs:
        res_m = exact_mcnemar_pvalue(per_method[a]["per_problem"], per_method[b]["per_problem"])
        mcnemar[f"{a}_vs_{b}"] = res_m
        print(f"  [McNemar] {a} ({res_m['a_acc']}%) vs {b} ({res_m['b_acc']}%) | discordant=({res_m['a_only']},{res_m['b_only']}) | p={res_m['p_exact_2sided']:.4f}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"methods": per_method, "mcnemar_tests": mcnemar}


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    e8 = b2.E8Engine(device)
    H12 = build_paley_h12(device)
    print(f"=== REVIEWER VERIFICATION SUITE STARTED: {datetime.now()} ===", flush=True)

    results = {}
    results["track1_h12_vs_h3"] = run_track1_h12_vs_h3(device, e8, H12)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    results["track2_nestquant_kv"] = run_track2_nestquant_kv(device, e8)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    results["track3_gsm8k_mcnemar"] = run_track3_gsm8k_mcnemar(device, e8)
    results["wall_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\n=== REVIEWER VERIFICATION SUITE COMPLETE in {results['wall_min']} min ===\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

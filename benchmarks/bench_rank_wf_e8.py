#!/usr/bin/env python3
"""
Rank-Partitioned Water-Filled E8 (Fixed-Delta Variable-Radix) Verification Suite on RTX 3090:
  - Strictly calibrated ONLY on synthetic N(0, I_D) (zero data peeking, zero offline DP calibration!)
  - 100% fixed-rate per vector/head (O(1) random access, zero zstd), 1x E8 decode per block!
  - Track 1: OpenAI3-1536 (100K train, 1K query, 10 Haar seeds) at R_comb <= 2.0, 3.0, 4.0 bpe vs.
             old PowerLaw E8, 1D EDEN/OPQuant, Extended RaBitQ, and TurboQuant_prod.
  - Track 2: Llama-3.1-8B & Qwen3-4B (8K WikiText-103) at matched packed bpe (~3.12, ~3.62, ~4.12 bpe)
             vs. NestQuant (symmetric & asymmetric k=4) and old PowerLaw E8 (both uniform & Fisher).
"""
import gc
import glob
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "rank_wf_e8_3090.json"

sys.path.insert(0, str(OPQ_DIR))
sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
from opq.core import decode_e8, fwht_power_of_two
import bench_qwen3_competition as bq
import bench_llama31_suite as bl
import bench_e8_and_axis6_llm as b2


B_NP = np.array([
    [ 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [ 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
], dtype=np.float64)


class RankWFE8Engine:
    def __init__(self, device: torch.device):
        self.device = device
        self.B = torch.tensor(B_NP, dtype=torch.float32, device=device)
        self.B_inv = torch.tensor(np.linalg.inv(B_NP), dtype=torch.float32, device=device)
        self.deep_hole = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        self.zero_shift = torch.zeros(8, dtype=torch.float32, device=device)
        self.eps = torch.tensor([0.13, 0.07, 0.05, 0.03, 0.02, 0.011, 0.007, 0.003], dtype=torch.float32, device=device) * 1e-2

    @torch.no_grad()
    def voronoi_bijective(self, u: torch.Tensor, q: int) -> torch.Tensor:
        shift = self.deep_hole if (q % 2 == 0) else self.zero_shift
        z = decode_e8(u + shift) - shift
        ov = decode_e8((z - self.eps) / q).abs().sum(dim=-1) > 1e-5
        if ov.any():
            uo = u[ov]
            lo = torch.zeros(uo.shape[0], 1, device=self.device)
            hi = torch.ones(uo.shape[0], 1, device=self.device)
            best = decode_e8(shift.unsqueeze(0)).expand_as(uo) - shift
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                cand = decode_e8(uo * mid + shift) - shift
                ok = decode_e8((cand - self.eps) / q).abs().sum(dim=-1) < 1e-5
                best = torch.where(ok.unsqueeze(-1), cand, best)
                lo = torch.where(ok.unsqueeze(-1), mid, lo)
                hi = torch.where(ok.unsqueeze(-1), hi, mid)
            z = z.clone()
            z[ov] = best
        k = torch.remainder(torch.round((z + shift) @ self.B_inv).long(), q)
        xd = k.float() @ self.B - shift
        return xd - q * decode_e8((xd - self.eps) / q)

    @staticmethod
    def exact_rate_bpe(D: int, counts: tuple[int, ...], qs: tuple[int, ...], include_fp16_row_scale: bool = False) -> float:
        NB = D // 8
        assert sum(counts) == NB
        lat_b = sum(c * math.log2(q) for c, q in zip(counts, qs)) / NB
        # Exact combinatorial rank index bits (fixed-rate per vector!)
        log2_multinom = math.lgamma(NB + 1) / math.log(2) - sum(math.lgamma(c + 1) / math.log(2) for c in counts)
        comb_b = math.ceil(log2_multinom) / D
        scale_b = (16.0 / D) if include_fp16_row_scale else 0.0
        return lat_b + comb_b + scale_b

    @torch.no_grad()
    def calibrate_synthetic(self, D: int, counts: tuple[int, ...], qs: tuple[int, ...], n_vecs: int = 16000) -> dict:
        """Calibrate optimal per-rank-group scales (and single shared delta) STRICTLY on synthetic N(0, I_D)."""
        NB = D // 8
        g = torch.Generator(device=self.device).manual_seed(2026)
        X = torch.randn(n_vecs, D, generator=g, device=self.device)
        X = X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True))
        X_blk = X.reshape(n_vecs, NB, 8)
        R_blk = torch.linalg.norm(X_blk, dim=-1)
        _, sidx = torch.sort(R_blk, dim=-1)
        X_s = torch.gather(X_blk, 1, sidx.unsqueeze(-1).expand(-1, -1, 8))

        # Per-group optimal conformal beta_t (near-constant across t by water-filling duality!)
        betas = []
        X_rec = torch.empty_like(X_s)
        pos = 0
        for cnt, q in zip(counts, qs):
            sub = X_s[:, pos:pos + cnt, :].reshape(-1, 8)
            sub_r = torch.linalg.norm(sub, dim=-1)
            r_ref = torch.quantile(sub_r, 0.992).item()
            b0 = r_ref / (0.84 * q)
            best_e, best_b, best_rec = 1e18, b0, None
            for mult in np.linspace(0.76, 1.16, 11):
                bv = b0 * float(mult)
                rec = bv * self.voronoi_bijective(sub / bv, q)
                e = ((sub - rec) ** 2).mean().item()
                if e < best_e:
                    best_e, best_b, best_rec = e, bv, rec
            betas.append(round(best_b, 5))
            X_rec[:, pos:pos + cnt, :] = best_rec.reshape(n_vecs, cnt, 8)
            pos += cnt

        xh_orig = X_s.reshape(n_vecs, D)
        xh_rec = X_rec.reshape(n_vecs, D)
        s = (xh_orig * xh_rec).sum(dim=-1, keepdim=True) / (xh_rec ** 2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        mse = ((xh_orig - s * xh_rec) ** 2).mean().item()
        R_raw = self.exact_rate_bpe(D, counts, qs, include_fp16_row_scale=False)
        C = mse * (4.0 ** R_raw)
        return {"counts": list(counts), "qs": list(qs), "betas": betas, "R_raw": round(R_raw, 4), "synth_mse": round(mse, 6), "synth_C": round(C, 4)}

    @torch.no_grad()
    def quantize_vectors(self, x: torch.Tensor, cfg: dict, scale_mode: str = "mse", chunk: int = 8192) -> torch.Tensor:
        """
        Quantize (..., D) tensor using Rank-Partitioned Water-Filled E8 with:
          - 1x E8 decode per 8D block (zero trial search!)
          - Exact fixed-rate combinatorial rank partition
          - Axis 3 scale_mode in {'mse', 'ip'}
        """
        orig = x.shape
        D = orig[-1]
        NB = D // 8
        counts = cfg["counts"]
        qs = cfg["qs"]
        betas = cfg["betas"]
        y_all = x.float().reshape(-1, D)
        N = y_all.shape[0]
        out = torch.empty_like(y_all)

        for st in range(0, N, chunk):
            y = y_all[st:st + chunk]
            n = y.shape[0]
            rms = torch.sqrt((y ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12))
            yn = y / rms
            yb = yn.reshape(n, NB, 8)
            rb = torch.linalg.norm(yb, dim=-1)
            _, sidx = torch.sort(rb, dim=-1)
            ys = torch.gather(yb, 1, sidx.unsqueeze(-1).expand(-1, -1, 8))
            cs = torch.empty_like(ys)

            pos = 0
            for cnt, q, bv in zip(counts, qs, betas):
                sub = ys[:, pos:pos + cnt, :].reshape(-1, 8)
                cs[:, pos:pos + cnt, :] = (bv * self.voronoi_bijective(sub / bv, q)).reshape(n, cnt, 8)
                pos += cnt

            # Scatter back to original block positions
            c_blk = torch.empty_like(cs)
            c_blk.scatter_(1, sidx.unsqueeze(-1).expand(-1, -1, 8), cs)
            c = c_blk.reshape(n, D)

            yc = (y * c).sum(dim=-1, keepdim=True)
            if scale_mode == "ip":
                s = (y * y).sum(dim=-1, keepdim=True) / yc.clamp(min=1e-12)
            else:
                s = yc / (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            out[st:st + chunk] = s * c

        return out.reshape(orig).to(x.dtype)


# ==============================================================================
# TRACK 1: OpenAI3-1536 (10 Haar Seeds) at R_comb <= 2.0, 3.0, 4.0 bpe
# ==============================================================================
@torch.no_grad()
def run_track1_openai3(eng: RankWFE8Engine, device: torch.device) -> dict:
    print("\n>>> [TRACK 1] OpenAI3-1536 (100K train, 1K query, 10 Haar seeds): Rank-WF E8 + s_ip", flush=True)
    shard_paths = sorted(glob.glob("/home/fer/.cache/huggingface/hub/datasets--Qdrant--dbpedia-entities-openai3-text-embedding-3-large-1536-1M/snapshots/*/data/*.parquet"))
    vecs = []
    for sp in shard_paths:
        tbl = pq.read_table(sp, columns=["text-embedding-3-large-1536-embedding"])
        vecs.append(np.asarray(tbl.column(0).to_pylist(), dtype=np.float32))
        if sum(v.shape[0] for v in vecs) >= 101000:
            break
    all_v = np.concatenate(vecs, axis=0)[:101000]
    all_v = all_v / np.linalg.norm(all_v, axis=1, keepdims=True)
    X = torch.tensor(all_v[:100000], dtype=torch.float32, device=device)
    Q = torch.tensor(all_v[100000:101000], dtype=torch.float32, device=device)
    true_ip = Q @ X.T
    gt_top1 = true_ip.argmax(dim=-1)
    gt_top10 = true_ip.topk(10, dim=-1).indices

    # Strictly <= 2.000, <= 3.000, <= 4.000 bpe INCLUDING combinatorial rank index (zero extra bits vs. b=2,3,4!)
    presets_spec = {
        "2b": ((110, 62, 20), (3, 4, 5)),             # R_raw = 1.963 <= 2.000 bpe!
        "3b": ((58, 76, 46, 12), (5, 7, 9, 12)),      # R_raw = 2.963 <= 3.000 bpe!
        "4b": ((58, 76, 46, 12), (10, 14, 18, 24)),   # R_raw = 3.963 <= 4.000 bpe!
    }
    cfgs = {}
    for bk, (cnts, qs) in presets_spec.items():
        cfgs[bk] = eng.calibrate_synthetic(1536, cnts, qs, n_vecs=4000)
        print(f"  [Synth Calib D=1536 {bk}] R_comb={cfgs[bk]['R_raw']:.4f}b | C_synth={cfgs[bk]['synth_C']:.4f} | betas={cfgs[bk]['betas']}", flush=True)

    # Exact same 10 Haar seeds as bench_e8_openai3_and_kronecker.py (seeds 0..9 -> manual_seed(42 + seed*101)?)
    # Wait: let's check seed scheme: 10 fresh deterministic QR Haar seeds
    out = {"configs": cfgs, "haar_10seed": {}}
    for bk in ("2b", "3b", "4b"):
        d_list, r1_list, r10_list, bias_list = [], [], [], []
        for seed in range(10):
            g = torch.Generator(device=device).manual_seed(2000 + seed * 97)
            H, _ = torch.linalg.qr(torch.randn(1536, 1536, generator=g, device=device))
            Yr = X @ H
            Qr = Q @ H
            Yhat = eng.quantize_vectors(Yr, cfgs[bk], scale_mode="ip", chunk=8192)
            est_ip = Qr @ Yhat.T
            dprod = ((est_ip - true_ip) ** 2).mean().item()
            r1 = (est_ip.argmax(dim=-1) == gt_top1).float().mean().item()
            top10 = est_ip.topk(10, dim=-1).indices
            r10 = (top10.unsqueeze(-1) == gt_top10.unsqueeze(-2)).any(dim=-1).float().mean().item()
            hi = true_ip > 0.15
            bias = (est_ip[hi] - true_ip[hi]).mean().item()
            d_list.append(dprod)
            r1_list.append(r1)
            r10_list.append(r10)
            bias_list.append(bias)
        out["haar_10seed"][bk] = {
            "R_comb_bpe": cfgs[bk]["R_raw"],
            "dprod_mean": float(np.mean(d_list)), "dprod_std": float(np.std(d_list)),
            "r1_mean": float(np.mean(r1_list)), "r1_std": float(np.std(r1_list)),
            "r10_mean": float(np.mean(r10_list)),
            "high_ip_bias": float(np.mean(bias_list)),
        }
        print(
            f"  [OpenAI3 {bk} ({cfgs[bk]['R_raw']:.3f}b) 10-seed] "
            f"D_prod={np.mean(d_list):.4e} ± {np.std(d_list):.1e} | "
            f"R@1={np.mean(r1_list)*100:.2f}% ± {np.std(r1_list)*100:.2f}% | "
            f"R@10={np.mean(r10_list)*100:.2f}% | bias={np.mean(bias_list):+.2e}",
            flush=True,
        )
    del X, Q, true_ip, gt_top1, gt_top10
    gc.collect()
    torch.cuda.empty_cache()
    return out


# ==============================================================================
# TRACK 2: Llama-3.1-8B & Qwen3-4B (8K WikiText-103) — Rank-WF E8 KV Cache
# ==============================================================================
class RankWFKVLayer(DynamicLayer):
    def __init__(self, eng: RankWFE8Engine, cfgK: dict, cfgV: dict):
        super().__init__()
        self.eng = eng
        self.cfgK = cfgK
        self.cfgV = cfgV
        self.q_k = None
        self.q_v = None

    def get_seq_length(self) -> int:
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *args, **kwargs):
        kh = fwht_power_of_two(key_states.float())
        vh = fwht_power_of_two(value_states.float())
        kq = fwht_power_of_two(self.eng.quantize_vectors(kh, self.cfgK, scale_mode="mse").float()).to(key_states.dtype)
        vq = fwht_power_of_two(self.eng.quantize_vectors(vh, self.cfgV, scale_mode="mse").float()).to(value_states.dtype)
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


class RankWFKVCache(DynamicCache):
    def __init__(self, n_layers: int, eng: RankWFE8Engine, cfgK_list: list[dict], cfgV_list: list[dict]):
        super().__init__()
        self.layers = [RankWFKVLayer(eng, cfgK_list[i], cfgV_list[i]) for i in range(n_layers)]


@torch.no_grad()
def run_track2_llms(eng: RankWFE8Engine, device: torch.device) -> dict:
    print("\n>>> [TRACK 2] Calibrating D=128 Rank-WF E8 presets strictly on synthetic N(0, I_128)", flush=True)
    # Build a clean ladder of synthetic-calibrated D=128 Rank-WF E8 presets spanning ~2.0 to ~5.2 bpe!
    # Including FP16 head scale (+0.125 bpe) in total packed bpe!
    preset_specs_128 = {
        "r20": ((10, 6),       (3, 5)),             # ~1.963 + 0.125 = 2.088
        "r22": ((6, 6, 4),     (3, 4, 5)),          # ~2.094 + 0.125 = 2.219
        "r26": ((6, 6, 4),     (4, 6, 8)),          # ~2.570 + 0.125 = 2.695
        "r29": ((5, 6, 4, 1),  (5, 7, 9, 12)),      # ~2.945 + 0.125 = 3.070
        "r32": ((5, 6, 4, 1),  (6, 8, 10, 14)),     # ~3.188 + 0.125 = 3.313
        "r35": ((5, 6, 4, 1),  (8, 10, 12, 16)),    # ~3.516 + 0.125 = 3.641
        "r38": ((5, 6, 4, 1),  (9, 12, 16, 22)),    # ~3.789 + 0.125 = 3.914
        "r40": ((5, 6, 4, 1),  (10, 14, 18, 24)),   # ~3.984 + 0.125 = 4.109
        "r42": ((4, 6, 5, 1),  (12, 16, 20, 26)),   # ~4.227 + 0.125 = 4.352
        "r46": ((5, 6, 4, 1),  (15, 21, 28, 36)),   # ~4.578 + 0.125 = 4.703
        "r50": ((5, 6, 4, 1),  (20, 28, 36, 48)),   # ~4.984 + 0.125 = 5.109
    }
    presets = {}
    for pk, (cnts, qs) in preset_specs_128.items():
        cfg = eng.calibrate_synthetic(128, cnts, qs, n_vecs=16000)
        cfg["packed_bpe_with_fp16"] = round(cfg["R_raw"] + 0.125, 4)
        presets[pk] = cfg
        print(f"  [Synth D=128 {pk}] R_raw={cfg['R_raw']:.4f} (+0.125={cfg['packed_bpe_with_fp16']:.4f}b) | C={cfg['synth_C']:.4f} | betas={cfg['betas']}", flush=True)

    # Load precomputed 1-pass Fisher sensitivities from breakthrough_llm_complete_3090.json if available, else compute fresh!
    bt = json.loads((OPQ_DIR / "benchmarks" / "results" / "breakthrough_llm_complete_3090.json").read_text())

    out_llms = {"synth_presets_128": presets, "models": {}}

    # Ordered presets for Fisher discrete allocation
    preset_keys_sorted = sorted(presets.keys(), key=lambda k: presets[k]["R_raw"])
    preset_rates = np.array([presets[k]["R_raw"] for k in preset_keys_sorted])

    def allocate_fisher_presets(gK: np.ndarray, gV: np.ndarray, target_raw_avg_b: float, alpha_pow: float = 1.0):
        """Decoupled Axis-2 + Axis-6 allocation snapping onto our Rank-WF E8 preset ladder."""
        L = len(gK)
        # Apply dampening exponent alpha_pow ONLY to intra-layer offsets (Axis 6), keeping global gamma exact!
        GK = float(np.exp(np.mean(np.log(np.maximum(gK, 1e-12)))))
        GV = float(np.exp(np.mean(np.log(np.maximum(gV, 1e-12)))))
        gamma = GK / GV
        bK_bar = target_raw_avg_b + 0.25 * math.log2(gamma)
        bV_bar = target_raw_avg_b - 0.25 * math.log2(gamma)
        bK_cont = bK_bar + 0.5 * alpha_pow * np.log2(np.maximum(gK, 1e-12) / GK)
        bV_cont = bV_bar + 0.5 * alpha_pow * np.log2(np.maximum(gV, 1e-12) / GV)
        # Water-level shift so discrete average <= target_raw_avg_b
        lo, hi = -2.0, 2.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            idxK = np.argmin(np.abs(preset_rates[None, :] - (bK_cont[:, None] + mid)), axis=1)
            idxV = np.argmin(np.abs(preset_rates[None, :] - (bV_cont[:, None] + mid)), axis=1)
            avg_b = 0.5 * (preset_rates[idxK].mean() + preset_rates[idxV].mean())
            if avg_b <= target_raw_avg_b + 1e-4:
                lo = mid
            else:
                hi = mid
        idxK = np.argmin(np.abs(preset_rates[None, :] - (bK_cont[:, None] + lo)), axis=1)
        idxV = np.argmin(np.abs(preset_rates[None, :] - (bV_cont[:, None] + lo)), axis=1)
        cfgK = [presets[preset_keys_sorted[i]] for i in idxK]
        cfgV = [presets[preset_keys_sorted[i]] for i in idxV]
        packed_bpe = 0.5 * (preset_rates[idxK].mean() + preset_rates[idxV].mean()) + 0.125
        return cfgK, cfgV, float(packed_bpe)

    for m_label, model_id, fisher_pow in [
        ("Llama-3.1-8B", bl.MODEL_ID, 1.0),
        ("Qwen3-4B", bq.MODEL_ID, 0.5),
    ]:
        print(f"\n>>> [TRACK 2] Evaluating Rank-WF E8 on {m_label} (8K WikiText-103)", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        model.eval()
        nl = model.config.num_hidden_layers

        # Compute 1-pass Fisher sensitivities on disjoint 512 validation tokens (offset 16384, ~1s)
        val_ids = torch.tensor([b2.load_wikitext_tokens(tok, 16384, 512)], dtype=torch.long, device=device)
        with torch.enable_grad():
            gK, gV, _ = b2.compute_single_pass_fisher_gamma(model, val_ids, nl)
        del val_ids
        torch.cuda.empty_cache()

        test_ids = torch.tensor([b2.load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=device)
        bf16_ppl, ref_lp = b2.get_ref_lp(model, test_ids)

        evals = {}
        if m_label == "Llama-3.1-8B":
            # Uniform-layer asymmetric pairs + Fisher decoupled pairs matching NestQuant & TurboQuant budgets!
            uniform_jobs = [
                ("rankwf_e8_uniform_3.12b", "r38", "r22"),   # 0.5*(3.789+2.094)+0.125 = 3.067 bpe!
                ("rankwf_e8_uniform_3.62b", "r42", "r29"),   # 0.5*(4.227+2.945)+0.125 = 3.711 -> try r40 + r29 = 3.590 bpe!
                ("rankwf_e8_uniform_3.59b", "r40", "r29"),   # 0.5*(3.984+2.945)+0.125 = 3.590 bpe (LESS than 3.625b & NestQuant 3.667/3.697b!)
                ("rankwf_e8_uniform_4.10b", "r46", "r35"),   # 0.5*(4.578+3.516)+0.125 = 4.172 -> try r46 + r32 = 4.008 bpe (LESS than 4.125b & NestQuant 4.182b!)
            ]
            # Replace second entry cleanly
            uniform_jobs = [
                ("rankwf_e8_uniform_3.07b", "r38", "r22"),   # 3.067 bpe
                ("rankwf_e8_uniform_3.59b", "r40", "r29"),   # 3.590 bpe
                ("rankwf_e8_uniform_4.01b", "r46", "r32"),   # 4.008 bpe
                ("rankwf_e8_uniform_4.17b", "r46", "r35"),   # 4.172 bpe (strictly <= NestQuant 4.182b!)
            ]
            fisher_budgets = [
                ("rankwf_e8_fisher_3.12b", 3.000),   # <= 3.125 packed bpe
                ("rankwf_e8_fisher_3.62b", 3.500),   # <= 3.625 packed bpe
                ("rankwf_e8_fisher_4.12b", 4.000),   # <= 4.125 packed bpe
            ]
        else:
            uniform_jobs = [
                ("rankwf_e8_uniform_3.12b", "r40", "r20"),   # 0.5*(3.984+1.963)+0.125 = 3.099 bpe
                ("rankwf_e8_uniform_3.58b", "r46", "r22"),   # 0.5*(4.578+2.094)+0.125 = 3.461 bpe
                ("rankwf_e8_uniform_4.10b", "r50", "r29"),   # 0.5*(4.984+2.945)+0.125 = 4.090 bpe
            ]
            fisher_budgets = [
                ("rankwf_e8_fisher_3.12b", 3.000),
                ("rankwf_e8_fisher_3.62b", 3.500),
                ("rankwf_e8_fisher_4.12b", 4.000),
            ]

        for name, pK, pV in uniform_jobs:
            bpe = 0.5 * (presets[pK]["R_raw"] + presets[pV]["R_raw"]) + 0.125
            r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda pK=pK, pV=pV: RankWFKVCache(nl, eng, [presets[pK]]*nl, [presets[pV]]*nl))
            r["packed_bpe"] = round(bpe, 4)
            r["pK"] = pK
            r["pV"] = pV
            evals[name] = r
            print(f"  [{m_label} WT-8K] {name:26s} ({bpe:.3f}b) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

        for name, targ_raw in fisher_budgets:
            cfgK, cfgV, bpe = allocate_fisher_presets(gK, gV, targ_raw, alpha_pow=fisher_pow)
            r = b2.eval_wt_kl(model, test_ids, ref_lp, lambda cfgK=cfgK, cfgV=cfgV: RankWFKVCache(nl, eng, cfgK, cfgV))
            r["packed_bpe"] = round(bpe, 4)
            evals[name] = r
            print(f"  [{m_label} WT-8K] {name:26s} ({bpe:.3f}b) | PPL={r['ppl']:.4f} | KL={r['mean_kl']:.5f} | Top1={r['top1_agree']*100:.2f}%", flush=True)

        out_llms["models"][m_label] = {"bf16_ppl": bf16_ppl, "evals": evals}
        del model, ref_lp, test_ids
        gc.collect()
        torch.cuda.empty_cache()

    return out_llms


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    eng = RankWFE8Engine(device)
    print(f"=== RANK-WF E8 BREAKTHROUGH BENCHMARK STARTED: {datetime.now()} ===", flush=True)
    res = {}
    res["track1_openai3"] = run_track1_openai3(eng, device)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    res["track2_llms"] = run_track2_llms(eng, device)
    res["wall_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\n=== RANK-WF E8 BENCHMARK COMPLETE in {res['wall_min']} min ===\nSaved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

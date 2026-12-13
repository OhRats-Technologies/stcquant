#!/usr/bin/env python3
"""
Self-Contained Canonical RTX 3090 Benchmark Suite for Platonic OPQuant (SS-TCQ)
===============================================================================
Zero dependencies on legacy benchmark scripts. Uses only `opq` + PyTorch/Transformers.

  Track 1: Synthetic N(0, I_D) Shannon-gap scaling across D in {64, 128, 256, 1536},
           S in {16, 64, 256}, R in {1, 2, 3, 4, 5}, plus Triton throughput.
  Track 2: Real OpenAI3-1536 (100K train / 1K query): 10-seed Haar-1536 + 3-seed
           zero-matrix 2-stage Kronecker H_3 x H_512 for SS-TCQ-16 and SS-TCQ-64 + s_ip.
  Track 3: Paired 0-exact-sink Dense LLMs (Qwen3-4B & Llama-3.1-8B, 8K WikiText-103 +
           4K GSM8K): SS-TCQ-16 and SS-TCQ-64 (uniform & continuous-rate 1/128-bit
           Layer Fisher water-filling) at matched budgets.
"""
import gc
import glob
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
from scipy import special
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

OPQ_DIR = Path(__file__).resolve().parent.parent
RES_DIR = OPQ_DIR / "benchmarks" / "results"
sys.path.insert(0, str(OPQ_DIR))

from stcquant import (
    SSTCQQuantizer,
    apply_inverse_transform,
    apply_transform,
    center_keys_prefix,
    find_kmax_for_rate,
    make_rht_signs,
    solve_waterfilling_rates,
)

dev = torch.device("cuda:0")

QWEN3_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
LLAMA31_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


# ==============================================================================
# Self-Contained Evaluation Helpers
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
def eval_wt_kl(model, input_ids: torch.Tensor, ref_lp, cache_fn, chunk: int = 512) -> dict:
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


def compute_single_pass_fisher_gamma(model, val_ids: torch.Tensor, num_layers: int):
    t0 = time.time()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    k_caps, v_caps, hooks = {}, {}, []
    for li, layer in enumerate(model.model.layers):
        def mk_hook(store, idx):
            def fn(_mod, _inp, out):
                out.requires_grad_(True)
                out.retain_grad()
                store[idx] = out
                return out
            return fn
        hooks.append(layer.self_attn.k_proj.register_forward_hook(mk_hook(k_caps, li)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(mk_hook(v_caps, li)))
    gK = np.zeros(num_layers, dtype=np.float64)
    gV = np.zeros(num_layers, dtype=np.float64)
    T = val_ids.shape[1] - 1
    try:
        for st in range(0, T, 512):
            en = min(st + 512, T)
            k_caps.clear()
            v_caps.clear()
            out = model(input_ids=val_ids[:, st:en], use_cache=False)
            logits = out.logits.float()
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                y_samp = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(logits.shape[0], logits.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_samp.reshape(-1))
            loss.backward()
            for li in range(num_layers):
                kd, kg = k_caps[li].detach().float(), k_caps[li].grad.detach().float()
                vd, vg = v_caps[li].detach().float(), v_caps[li].grad.detach().float()
                gK[li] += ((kd ** 2).mean(dim=-1) * (kg ** 2).sum(dim=-1)).sum().item()
                gV[li] += ((vd ** 2).mean(dim=-1) * (vg ** 2).sum(dim=-1)).sum().item()
            del out, logits, probs, y_samp, loss
            k_caps.clear()
            v_caps.clear()
            torch.cuda.empty_cache()
    finally:
        for h in hooks:
            h.remove()
    return gK, gV, round(time.time() - t0, 2)


# ==============================================================================
# TRACK 1: Synthetic N(0, I_D) Shannon Gap & Triton Throughput
# ==============================================================================
def sphere_cap_lb2(D: int, R: float) -> float:
    """Exact finite-D antipodal spherical-cap NMSE lower bound for 2 * 2^(R*D) directions on S^{D-1}."""
    log_target = -R * D * math.log(2.0) - math.log(2.0)
    a = (D - 1) / 2.0
    rhs = log_target + math.log(2.0) + float(special.betaln(a, 0.5))

    def log_Bx(x: float, alpha: float) -> float:
        acc, term = 0.0, 1.0
        for k in range(200):
            add = term / (alpha + k)
            acc += add
            if add < 1e-16 * acc:
                break
            term *= (k + 0.5) / (k + 1.0) * x
        return alpha * math.log(x) + math.log(acc)

    log_lo = (rhs + math.log(a)) / a - 2.0
    log_hi = -1e-15
    if log_hi < log_lo:
        log_lo = log_hi - 50.0
    for _ in range(100):
        mid = 0.5 * (log_lo + log_hi)
        if log_Bx(math.exp(mid), a) < rhs:
            log_lo = mid
        else:
            log_hi = mid
    x = math.exp(0.5 * (log_lo + log_hi))
    return math.exp(log_Bx(x, a + 1.0) - log_Bx(x, a))


@torch.no_grad()
def run_track1() -> dict:
    print("=== [TRACK 1] Synthetic N(0, I_D): SS-TCQ Gap to Shannon + Triton Speed ===", flush=True)
    out = {}
    q16 = SSTCQQuantizer(nu=4, device=dev)
    q64 = SSTCQQuantizer(nu=6, device=dev)
    q256 = SSTCQQuantizer(nu=8, device=dev)

    scaling = {}
    for D in [64, 128, 256, 1536]:
        n_vecs = 4096 if D <= 256 else 1024
        g = torch.Generator(device=dev).manual_seed(999)
        X = torch.randn(n_vecs, D, generator=g, device=dev)
        X = X / torch.sqrt((X ** 2).mean(dim=-1, keepdim=True))
        d_res = {}
        engines = [("S16", q16), ("S64", q64)] + ([("S256", q256)] if D == 128 else [])
        rates = [1.0, 2.0, 3.0, 4.0, 5.0] if D <= 256 else [1.0, 2.0, 3.0, 4.0]
        for sname, eng in engines:
            s_res = {}
            for R in rates:
                K_max, ex_R = find_kmax_for_rate(D, R)
                _ = eng.quantize_rotated(X[:64], R, mu=0.0)
                torch.cuda.synchronize()
                t0 = time.time()
                rec = eng.quantize_rotated(X, R, mu=0.0)
                torch.cuda.synchronize()
                dt_ms = (time.time() - t0) * 1000.0
                mse = ((X - rec) ** 2).mean().item()
                C = mse * (4.0 ** ex_R)
                gap_db = 10.0 * math.log10(C)
                lb2 = sphere_cap_lb2(D, ex_R)
                gap_sph_db = 10.0 * math.log10(mse / lb2)
                sph_lb2_vs_4mR_db = 10.0 * math.log10(lb2 * (4.0 ** ex_R))
                rec_ip = eng.quantize_rotated(X, R, mu=float('inf'))
                mse_ip = ((X - rec_ip) ** 2).mean().item()
                shan_ip = 1.0 / (4.0 ** ex_R - 1.0)
                gap_ip_db = 10.0 * math.log10(mse_ip / shan_ip)
                s_res[f"R{int(R)}"] = {
                    "K_max": K_max,
                    "exact_R": round(ex_R, 5),
                    "mse": round(mse, 6),
                    "C_mse": round(C, 4),
                    "gap_db": round(gap_db, 3),
                    "gap_sph_db": round(gap_sph_db, 3),
                    "sph_lb2_vs_4mR_db": round(sph_lb2_vs_4mR_db, 3),
                    "gap_ip_db": round(gap_ip_db, 3),
                    "ms": round(dt_ms, 2),
                }
                print(f"  D={D:4d} {sname:4s} R={int(R)}: vs 4^-R={gap_db:+.3f} dB | vs SphLB2={gap_sph_db:+.3f} dB ({dt_ms:.1f} ms)", flush=True)
            d_res[sname] = s_res
        scaling[f"D{D}"] = d_res

    tp = {}
    for label, N, D, R in [("LLM_8K_Layer_65536x128_R3", 65536, 128, 3.0), ("OpenAI3_100Kx1536_R3", 100000, 1536, 3.0)]:
        X_tp = torch.randn(N, D, device=dev)
        K_max, _ = find_kmax_for_rate(D, R)
        tp[label] = {}
        Z_tp = X_tp * (math.sqrt(2.0 * K_max) / torch.linalg.norm(X_tp, dim=-1, keepdim=True).clamp(min=1e-12))
        chunk_tp = 65536 if D <= 256 else 25000
        for sname, eng in [("S16", q16), ("S64", q64)]:
            _ = eng.quantize_rotated(X_tp, R, mu=0.0)
            torch.cuda.synchronize()
            reps = 5 if N == 65536 else 3
            t0 = time.time()
            for _ in range(reps):
                _ = eng.quantize_rotated(X_tp, R, mu=0.0)
            torch.cuda.synchronize()
            ms = (time.time() - t0) * 1000.0 / reps
            # Raw single-pass Joint Antipodal Dual-Split Viterbi
            for st in range(0, N, chunk_tp):
                _ = eng.viterbi(Z_tp[st : st + chunk_tp])
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(reps):
                for st in range(0, N, chunk_tp):
                    _ = eng.viterbi(Z_tp[st : st + chunk_tp])
            torch.cuda.synchronize()
            ms_vit = (time.time() - t0) * 1000.0 / reps
            tp[label][sname] = {
                "ms": round(ms, 2),
                "M_vecs_per_s": round(N / (ms / 1000.0) / 1e6, 2),
                "viterbi_ms": round(ms_vit, 2),
                "viterbi_M_vecs_per_s": round(N / (ms_vit / 1000.0) / 1e6, 2),
            }
            print(f"  TP {label} {sname}: full={ms:.2f} ms ({tp[label][sname]['M_vecs_per_s']:.2f}M/s), viterbi={ms_vit:.2f} ms ({tp[label][sname]['viterbi_M_vecs_per_s']:.2f}M/s)", flush=True)
        del Z_tp
        del X_tp
    torch.cuda.empty_cache()
    out["scaling"] = scaling
    out["throughput"] = tp
    return out


# ==============================================================================
# TRACK 2: OpenAI3-1536 (10-Seed Haar-1536 + 3-Seed Kronecker H3 x H512)
# ==============================================================================
@torch.no_grad()
def run_track2() -> dict:
    t0 = time.time()
    print("\n=== [TRACK 2] OpenAI3-1536 (10-Seed Haar-1536 + 3-Seed H3xH512): SS-TCQ-16 & SS-TCQ-64 ===", flush=True)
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

    q16 = SSTCQQuantizer(nu=4, device=dev)
    q64 = SSTCQQuantizer(nu=6, device=dev)
    kmax_map = {R: find_kmax_for_rate(1536, float(R)) for R in [1, 2, 3, 4]}

    def eval_ip(QR, XH):
        ip_hat = QR @ XH.T
        dprod = ((ip_hat - gt_ip) ** 2).mean().item()
        r1 = (ip_hat.argmax(dim=-1) == gt_top1).float().mean().item()
        r10 = (ip_hat.topk(10, dim=-1).indices == gt_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
        bias = (ip_hat[hi_mask] - gt_ip[hi_mask]).mean().item()
        return dprod, r1, r10, bias

    methods = [f"sstcq{S}_{R}b" for S in [16, 64] for R in [1, 2, 3, 4]]
    haar_raw = {m: {"dprod": [], "r1": [], "r10": [], "bias": []} for m in methods}

    for seed in range(101, 111):
        gen = torch.Generator(device=dev).manual_seed(seed)
        R_haar, _ = torch.linalg.qr(torch.randn(1536, 1536, generator=gen, device=dev))
        XR, QR = X @ R_haar, Q @ R_haar
        for S, eng in [(16, q16), (64, q64)]:
            for R in [1, 2, 3, 4]:
                K_max, _ = kmax_map[R]
                XH = eng.quantize_rotated(XR, R, mu=float('inf'))
                dp, r1, r10, bi = eval_ip(QR, XH)
                m = f"sstcq{S}_{R}b"
                haar_raw[m]["dprod"].append(dp); haar_raw[m]["r1"].append(r1); haar_raw[m]["r10"].append(r10); haar_raw[m]["bias"].append(bi)

    haar_summary = {}
    for m in methods:
        R = int(m.split("_")[1][0])
        K_max, ex_R = kmax_map[R]
        d = haar_raw[m]
        haar_summary[m] = {
            "K_max": K_max, "exact_R": round(ex_R, 5),
            "dprod_mean": float(np.mean(d["dprod"])), "dprod_std": float(np.std(d["dprod"], ddof=1)),
            "r1_mean": float(np.mean(d["r1"])), "r1_std": float(np.std(d["r1"], ddof=1)),
            "r10_mean": float(np.mean(d["r10"])), "bias_mean": float(np.mean(d["bias"])),
        }

    kron_summary = {}
    for S, eng in [(16, q16), (64, q64)]:
        for R in [1, 2, 3, 4]:
            m = f"sstcq{S}_{R}b"
            K_max, ex_R = kmax_map[R]
            dps, r1s, r10s, bis = [], [], [], []
            for kseed in [101, 102, 103]:
                signs = make_rht_signs(1536, seed=kseed * 17, device=dev)
                XK, QK = apply_transform(X, signs=signs), apply_transform(Q, signs=signs)
                XH = eng.quantize_rotated(XK, R, mu=float('inf'))
                dp, r1, r10, bi = eval_ip(QK, XH)
                dps.append(dp); r1s.append(r1); r10s.append(r10); bis.append(bi)
            kron_summary[m] = {
                "K_max": K_max, "exact_R": round(ex_R, 5),
                "dprod_mean": float(np.mean(dps)), "r1_mean": float(np.mean(r1s)),
                "r10_mean": float(np.mean(r10s)), "bias_mean": float(np.mean(bis)),
            }

    del X, Q, gt_ip
    gc.collect()
    torch.cuda.empty_cache()
    return {"wall_s": round(time.time() - t0, 1), "haar_10seed": haar_summary, "kronecker_h3_h512_3seed": kron_summary}


# ==============================================================================
# TRACK 3: Paired 0-Exact-Sink Dense LLMs (Qwen3-4B & Llama-3.1-8B)
# ==============================================================================
class SSTCQKVLayer(DynamicLayer):
    def __init__(self, rate_k: float, rate_v: float, eng: SSTCQQuantizer, signs):
        super().__init__()
        self.rate_k, self.rate_v = rate_k, rate_v
        self.eng, self.signs = eng, signs
        self.c_k = None
        self.q_k = None
        self.q_v = None

    def get_seq_length(self, *a, **kw):
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *a, **kw):
        kf, vf = key_states.float(), value_states.float()
        if self.c_k is None:
            kc, self.c_k = center_keys_prefix(kf, skip_sinks=4, window=256)
        else:
            kc = kf - self.c_k
        kq = self.eng.quantize(kc, self.rate_k, mu=0.0, signs=self.signs).to(key_states.dtype)
        vq = self.eng.quantize(vf, self.rate_v, mu=0.0, signs=self.signs).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class SSTCQKVCache(DynamicCache):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


@torch.no_grad()
def run_track3() -> dict:
    t0 = time.time()
    print("\n=== [TRACK 3] Paired 0-Exact-Sink Dense LLMs (Qwen3-4B & Llama-3.1-8B) ===", flush=True)
    q16 = SSTCQQuantizer(nu=4, device=dev)
    q64 = SSTCQQuantizer(nu=6, device=dev)

    specs = [
        ("Qwen3-4B", QWEN3_MODEL_ID, True, [(3.98, 1.96, "3.10b"), (4.24, 2.62, "3.56b"), (5.00, 2.96, "4.11b")]),
        ("Llama-3.1-8B", LLAMA31_MODEL_ID, False, [(3.74, 2.15, "3.07b"), (3.98, 2.96, "3.61b"), (4.56, 3.21, "4.01b")]),
    ]

    out = {}
    for mname, mid, use_2rht, rate_pairs in specs:
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
        nl = model.config.num_hidden_layers
        wt_ids = torch.tensor([load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=dev)
        gsm = pq.read_table(GSM8K_PARQUET).to_pylist()
        gsm_ids = torch.tensor([tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm), add_special_tokens=False)[:4097]], dtype=torch.long, device=dev)
        bf16_wt, ref_wt = get_ref_lp(model, wt_ids)
        bf16_gsm, ref_gsm = get_ref_lp(model, gsm_ids)
        signs_per_layer = [make_rht_signs(128, seed=2026 + i, device=dev) if use_2rht else None for i in range(nl)]

        val_ids = torch.tensor([load_wikitext_tokens(tok, 16384, 1025)], dtype=torch.long, device=dev)
        torch.manual_seed(2026)
        with torch.enable_grad():
            gK, gV, _ = compute_single_pass_fisher_gamma(model, val_ids, nl)
        del val_ids
        torch.cuda.empty_cache()

        m_evals = {}
        for rK, rV, tag in rate_pairs:
            KK, exK = find_kmax_for_rate(128, rK)
            KV, exV = find_kmax_for_rate(128, rV)
            bpe_u = 0.5 * (exK + exV) + 0.125
            for sname, eng in [("sstcq16_unif", q16), ("sstcq64_unif", q64)]:
                def mk_c(rK=rK, rV=rV, eng=eng):
                    return SSTCQKVCache([SSTCQKVLayer(rK, rV, eng, signs_per_layer[i]) for i in range(nl)])
                rw = eval_wt_kl(model, wt_ids, ref_wt, mk_c)
                rg = eval_wt_kl(model, gsm_ids, ref_gsm, mk_c)
                m_evals[f"{sname}_{tag}"] = {
                    "packed_bpe": round(bpe_u, 4), "R_K_raw": round(exK, 4), "R_V_raw": round(exV, 4),
                    "wt8k_kl": rw["mean_kl"], "wt8k_ppl": rw["ppl"], "wt8k_top1": rw["top1_agree"],
                    "gsm4k_kl": rg["mean_kl"], "gsm4k_ppl": rg["ppl"], "gsm4k_top1": rg["top1_agree"],
                }
            # Continuous-rate layer Fisher water-filling (zero snapping loss)
            gamma_kv = 4.0 ** (rK - rV)
            rK_list, rV_list = solve_waterfilling_rates(0.5 * (rK + rV), gamma_global=gamma_kv, key_sensitivities=gK, value_sensitivities=gV, fisher_power=0.5)
            kK_f = [find_kmax_for_rate(128, r)[0] for r in rK_list]
            kV_f = [find_kmax_for_rate(128, r)[0] for r in rV_list]
            avgK_f = float(np.mean([find_kmax_for_rate(128, r)[1] for r in rK_list]))
            avgV_f = float(np.mean([find_kmax_for_rate(128, r)[1] for r in rV_list]))
            def mk_f(rK_list=rK_list, rV_list=rV_list):
                return SSTCQKVCache([SSTCQKVLayer(rK_list[i], rV_list[i], q64, signs_per_layer[i]) for i in range(nl)])
            rw = eval_wt_kl(model, wt_ids, ref_wt, mk_f)
            rg = eval_wt_kl(model, gsm_ids, ref_gsm, mk_f)
            m_evals[f"sstcq64_fisher_{tag}"] = {
                "packed_bpe": round(0.5 * (avgK_f + avgV_f) + 0.125, 4),
                "R_K_raw": round(avgK_f, 4), "R_V_raw": round(avgV_f, 4),
                "wt8k_kl": rw["mean_kl"], "wt8k_ppl": rw["ppl"], "wt8k_top1": rw["top1_agree"],
                "gsm4k_kl": rg["mean_kl"], "gsm4k_ppl": rg["ppl"], "gsm4k_top1": rg["top1_agree"],
            }
        out[mname] = {"bf16_wt_ppl": bf16_wt, "bf16_gsm_ppl": bf16_gsm, "evals": m_evals}
        del model, wt_ids, gsm_ids, ref_wt, ref_gsm
        gc.collect()
        torch.cuda.empty_cache()

    out["wall_s"] = round(time.time() - t0, 1)
    return out




# ==============================================================================
# TRACK 4: 1M-Token (1,048,576) SS-TCQ Memory, Latency & Retrieval Benchmark
# ==============================================================================
@torch.no_grad()
def run_track4_1m() -> dict:
    t0 = time.time()
    n_tokens = 1_048_576
    d_head = 128
    print(f"\n=== [TRACK 4] 1M-Token ({n_tokens:,}) SS-TCQ Memory, Speed & Retrieval ===", flush=True)
    q64 = SSTCQQuantizer(nu=6, device=dev)
    signs = make_rht_signs(d_head, seed=2026, device=dev)

    # Asymmetric KV rates (e.g., K at 3.50 bpe, V at 2.00 bpe -> 2.75 bpe average payload)
    rK_target, rV_target = 3.50, 2.00
    kmax_k, ex_rK = find_kmax_for_rate(d_head, rK_target)
    kmax_v, ex_rV = find_kmax_for_rate(d_head, rV_target)
    avg_payload_bpe = 0.5 * (ex_rK + ex_rV)
    packed_bpe = avg_payload_bpe + 0.125  # +0.125 bpe scale metadata

    # Exact stream & full-layout memory accounting (24 GiB = 24,576 MiB RTX 3090 reference)
    num_layers = 36
    kv_heads = 8
    mib = 1024.0 ** 2
    gib = 1024.0 ** 3
    # Measured 1,048,576 x 128 single-head K+V stream
    stream_bf16_mib = (n_tokens * d_head * 2.0 * 2.0) / mib
    stream_sstcq_mib = (n_tokens * d_head * 2.0 * (packed_bpe / 8.0)) / mib
    # Full 36-layer x 8-head x 128-dim x 1,048,576-token K+V layout (exceeds 24 GiB if non-resident)
    total_elems_per_side = n_tokens * num_layers * kv_heads * d_head
    bf16_kv_gib = (2.0 * total_elems_per_side * 2.0) / gib
    sstcq_packed_gib = (total_elems_per_side * 2.0 * (packed_bpe / 8.0)) / gib
    # Resident 20,480-cell/layer KV footprint (fits comfortably inside 24 GiB VRAM)
    resident_20k_gib = (20480 * num_layers * kv_heads * d_head * 2.0 * (packed_bpe / 8.0)) / gib
    savings_vs_bf16_pct = (1.0 - sstcq_packed_gib / bf16_kv_gib) * 100.0
    fits_full_in_24gib = sstcq_packed_gib < 24.0

    # Quantize 1,048,576 vectors (N = 1,048,576, D = 128) in 65,536-token chunks
    g = torch.Generator(device=dev).manual_seed(42)
    X_1m = torch.randn(n_tokens, d_head, generator=g, device=dev)
    X_1m = X_1m / torch.sqrt((X_1m ** 2).mean(dim=-1, keepdim=True))
    # Plant 16 distinct "needle" keys at known positions across the 1M stream
    needle_positions = [i * (n_tokens // 16) + 7 for i in range(16)]
    needles = X_1m[needle_positions].clone()

    # Warmup on first chunk
    _ = q64.quantize(X_1m[:65536], 3.5, mu=0.0, signs=signs)
    torch.cuda.synchronize()

    t_q0 = time.time()
    Q_1m = torch.empty_like(X_1m)
    for st in range(0, n_tokens, 65536):
        en = min(st + 65536, n_tokens)
        Q_1m[st:en] = q64.quantize(
            X_1m[st:en], 3.5, mu=0.0, signs=signs
        )
    torch.cuda.synchronize()
    quant_1m_s = time.time() - t_q0

    # Evaluate cosine similarity and top-1 recall on all 16 planted needles across the full 1M stream
    sims = needles @ Q_1m.T  # [16, 1,048,576]
    pred_pos = sims.argmax(dim=-1).tolist()
    top1_hits = sum(1 for p_gt, p_pr in zip(needle_positions, pred_pos) if p_gt == p_pr)
    needle_cos = torch.nn.functional.cosine_similarity(needles, Q_1m[needle_positions], dim=-1).mean().item()

    del X_1m, Q_1m, sims, needles
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "n_tokens": n_tokens,
        "gpu_vram_gib": 24.0,
        "layout_sim": {"num_layers": num_layers, "kv_heads": kv_heads, "head_dim": d_head},
        "r_k_exact": round(ex_rK, 4),
        "r_v_exact": round(ex_rV, 4),
        "packed_bpe": round(packed_bpe, 4),
        "stream_1m_x_128_bf16_mib": round(stream_bf16_mib, 2),
        "stream_1m_x_128_sstcq_mib": round(stream_sstcq_mib, 2),
        "resident_20k_cells_per_layer_gib": round(resident_20k_gib, 3),
        "full_36x8x128_bf16_gib": round(bf16_kv_gib, 3),
        "full_36x8x128_sstcq_packed_gib": round(sstcq_packed_gib, 3),
        "fits_full_36x8x128_in_24gib_alone": fits_full_in_24gib,
        "saved_gib_vs_bf16": round(bf16_kv_gib - sstcq_packed_gib, 3),
        "savings_pct_vs_bf16": round(savings_vs_bf16_pct, 2),
        "quant_1m_tokens_s": round(quant_1m_s, 3),
        "throughput_m_vecs_per_s": round((n_tokens / quant_1m_s) / 1e6, 2),
        "needle_top1_hits": f"{top1_hits}/16",
        "needle_mean_cosine": round(needle_cos, 6),
        "wall_s": round(time.time() - t0, 2),
    }
    print(
        f"  1M Stream (1,048,576 x 128, {packed_bpe:.3f} bpe): {stream_sstcq_mib:.2f} MiB vs {stream_bf16_mib:.2f} MiB BF16 | "
        f"Full 36x8x128={sstcq_packed_gib:.2f} GiB (fits_in_24GiB={fits_full_in_24gib}; 20k/layer resident={resident_20k_gib:.3f} GiB; saves {res['saved_gib_vs_bf16']:.2f} GiB / {savings_vs_bf16_pct:.1f}%) | "
        f"1M quant={quant_1m_s:.2f}s ({res['throughput_m_vecs_per_s']:.2f} M vecs/s) | Needles={top1_hits}/16 (cos={needle_cos:.5f})",
        flush=True,
    )

    # Also evaluate real local GGUF + Strata pack KV-cache telemetry if available on disk
    gguf_path = Path("/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4-35b-a3b-heretic-tier1-trunk40.gguf")
    strata_pack = Path("/home/fer/Projects/jepa-loop-world-model/artifacts/strata_pack_tier1")
    strata_bin = Path("/home/fer/Documents/Strata/engine/strata")
    if gguf_path.exists() and strata_pack.exists() and strata_bin.exists():
        import subprocess, re
        t_g0 = time.time()
        cmd = [
            str(strata_bin), "generate",
            "--pack", str(strata_pack),
            "--native-dense-gguf", str(gguf_path),
            "--tokens", "1,2,3,4,5,6,7,8",
            "--max-context", "65536",
            "--max-new", "8",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            combined = proc.stdout + "\n" + proc.stderr
            m_free = re.search(r"(\d+)\s+MiB\s+of\s+VRAM\s+free", combined)
            m_pf = re.search(r"prefill\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s", combined)
            m_dec = re.search(r"decode\s+(\d+)\s+tokens\s+in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s", combined)
            res["strata_qwen4_gguf_probe"] = {
                "gguf_file": gguf_path.name,
                "gguf_size_gib": round(gguf_path.stat().st_size / gib, 2),
                "returncode": proc.returncode,
                "free_vram_mib": int(m_free.group(1)) if m_free else None,
                "prefill_tok_s": float(m_pf.group(3)) if m_pf else None,
                "decode_tok_s": float(m_dec.group(3)) if m_dec else None,
                "elapsed_s": round(time.time() - t_g0, 2),
            }
            print(
                f"  Strata Qwen4 GGUF probe ({gguf_path.name}, {res['strata_qwen4_gguf_probe']['gguf_size_gib']:.1f} GiB): "
                f"rc={proc.returncode}, free_vram={res['strata_qwen4_gguf_probe']['free_vram_mib']} MiB, "
                f"pf={res['strata_qwen4_gguf_probe']['prefill_tok_s']} tok/s, dec={res['strata_qwen4_gguf_probe']['decode_tok_s']} tok/s",
                flush=True,
            )
        except Exception as exc:
            res["strata_qwen4_gguf_probe"] = {"gguf_file": gguf_path.name, "error": str(exc)}
    return res

if __name__ == "__main__":
    t_all = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    res_path = RES_DIR / "canonical_sstcq_3090.json"
    data = json.loads(res_path.read_text()) if res_path.exists() else {}
    data["timestamp"] = datetime.now().isoformat()
    if mode in ("1", "12", "all"):
        data["track1_synthetic"] = run_track1()
        res_path.write_text(json.dumps(data, indent=2))
    if mode in ("2", "12", "all"):
        data["track2_openai3_1536"] = run_track2()
        res_path.write_text(json.dumps(data, indent=2))
    if mode in ("3", "all"):
        data["track3_dense_llms"] = run_track3()
        res_path.write_text(json.dumps(data, indent=2))
    if mode in ("4", "all"):
        data["track4_1m_scale"] = run_track4_1m()
        res_path.write_text(json.dumps(data, indent=2))
    data["total_wall_s"] = round(time.time() - t_all, 1)
    res_path.write_text(json.dumps(data, indent=2))
    print(f"Saved canonical results to {res_path} (wall={data['total_wall_s']}s)", flush=True)

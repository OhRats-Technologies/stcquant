#!/usr/bin/env python3
"""
Exact KVarN (arXiv:2606.03458v1) vs. STCQuant (C*) Head-to-Head Benchmark
=========================================================================
Implements paper-faithful KVarN (Muller et al., Huawei, June 2026):
  - Channel-wise Fast Walsh-Hadamard Transform (QuaRot layout)
  - Algorithm 1 (Appendix H): 8-iteration alternating log-domain dual-scale
    variance normalization (VarN) on (G=128 x D=128) tiles
  - Asymmetric b-bit RTN quantization (K per-channel, V per-token, KIVI layout)
  - Both KVarN's Appendix D three-region layout (S=128 FP16 sinks, R=128 FP16
    trailing residual, G=128 groups) AND strict all-tokens-quantized (S=0, R=0)
  - Pseudo-decode error accumulation protocol (Section 3.2, chunk=128 tokens)

Compares against STCQuant (S=64, 2-stage RHT, key-centered, tol_delta=0.02) at
matched effective bitrates (~2.125 / 2.25 / 2.30 bpe and ~3.125 / 3.25 bpe) on:
  1. Synthetic N(0, I_128) + log-normal token-norm stress test (NMSE + E_M/E_T)
  2. Qwen3-4B-Instruct-2507 (8K WikiText-103 & 4K GSM8K, pseudo-decode chunk=128)
  3. Llama-3.1-8B-Instruct (8K WikiText-103 & 4K GSM8K, pseudo-decode chunk=128)
"""
from __future__ import annotations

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
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT))

from stcquant.conformal import center_keys_prefix, fwht_power_of_two, make_rht_signs
from stcquant.sstcq import SSTCQQuantizer

dev = torch.device("cuda:0")

QWEN3_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
LLAMA31_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


# ==============================================================================
# 1. Exact KVarN Algorithm 1 (Appendix H) + KIVI / QuaRot / KVarN Quantizers
# ==============================================================================

@torch.no_grad()
def varn_balance_tiles(
    T: torch.Tensor,
    iters: int = 8,
    c_min: float = 1e-6,
    c_max: float = 1e6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Algorithm 1 from KVarN (arXiv:2606.03458v1, Appendix H).
    T: (N, R, C) float32 batched tiles (R=token group size 128, C=head_dim 128).
    Returns: (T_bal, S_c_star (N, 1, C), S_r_star (N, R, 1)).
    """
    N, R, C_dim = T.shape
    L_c = torch.zeros((N, 1, C_dim), dtype=torch.float32, device=T.device)
    L_r = torch.zeros((N, R, 1), dtype=torch.float32, device=T.device)

    def imbalance(X: torch.Tensor) -> torch.Tensor:
        # Var along dim 1 (rows -> per-col var) and dim 2 (cols -> per-row var)
        v_c = X.var(dim=1, unbiased=False)  # (N, C)
        v_r = X.var(dim=2, unbiased=False)  # (N, R)
        imb_c = v_c.max(dim=-1).values / v_c.min(dim=-1).values.clamp(min=1e-8)
        imb_r = v_r.max(dim=-1).values / v_r.min(dim=-1).values.clamp(min=1e-8)
        return imb_c + imb_r

    C = T.clone()
    I_best = imbalance(C)
    S_c_star = torch.ones_like(L_c)
    S_r_star = torch.ones_like(L_r)

    for _ in range(iters):
        # Update column log-scales from variance along rows (dim=1)
        v_col = C.var(dim=1, keepdim=True, unbiased=False).clamp(min=c_min, max=c_max)
        L_c = (L_c + 0.5 * torch.log(v_col)).clamp(min=-0.3, max=10.0)
        C = (T * torch.exp(-L_c)) * torch.exp(-L_r)

        # Update row log-scales from variance along columns (dim=2)
        v_row = C.var(dim=2, keepdim=True, unbiased=False).clamp(min=c_min, max=c_max)
        L_r = (L_r + 0.5 * torch.log(v_row)).clamp(min=-0.3, max=10.0)
        C = (T * torch.exp(-L_c)) * torch.exp(-L_r)

        I_curr = imbalance(C)
        better = I_curr <= I_best
        if better.any():
            I_best = torch.where(better, I_curr, I_best)
            b_mask = better.view(N, 1, 1)
            S_c_star = torch.where(b_mask, torch.exp(L_c), S_c_star)
            S_r_star = torch.where(b_mask, torch.exp(L_r), S_r_star)

    T_bal = (T / S_c_star) / S_r_star
    return T_bal, S_c_star, S_r_star


@torch.no_grad()
def asymmetric_rtn(x: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Asymmetric uniform b-bit RTN along `dim` with FP16 scale & zero-point."""
    qmax = (1 << bits) - 1
    xmin = x.amin(dim=dim, keepdim=True)
    xmax = x.amax(dim=dim, keepdim=True)
    scale = ((xmax - xmin) / float(qmax)).clamp(min=1e-8).half().float()
    zp = xmin.half().float()
    q = torch.round((x - zp) / scale).clamp(0, qmax)
    return q * scale + zp


@torch.no_grad()
def quantize_tile_kivi_family(
    x: torch.Tensor,
    kind: str,
    bits: int,
    *,
    use_hadamard: bool,
    use_varn: bool,
    varn_iters: int = 8,
) -> torch.Tensor:
    """
    Quantize a tile x of shape (B, H, T_blk, D) using KIVI / QuaRot / KVarN.
    K is quantized per-channel (dim=-2 across tokens in group);
    V is quantized per-token (dim=-1 across channels).
    """
    B, H, T_blk, D = x.shape
    y = fwht_power_of_two(x.float()) if use_hadamard else x.float()
    if use_varn:
        tiles = y.reshape(B * H, T_blk, D)
        t_bal, s_c, s_r = varn_balance_tiles(tiles, iters=varn_iters)
        # Store scales in FP8/FP16-like precision (paper: two FP8 scales, one absorbed into RTN scale)
        q_dim = 1 if kind == "k" else 2
        t_q = asymmetric_rtn(t_bal, bits=bits, dim=q_dim)
        y_hat = (t_q * s_c * s_r).reshape(B, H, T_blk, D)
    else:
        q_dim = -2 if kind == "k" else -1
        y_hat = asymmetric_rtn(y, bits=bits, dim=q_dim)
    return fwht_power_of_two(y_hat) if use_hadamard else y_hat


# ==============================================================================
# 2. Pseudo-Decode KV Cache with Optional S-Sink / R-Residual FP16 Layout
# ==============================================================================

class PseudoDecodeKVLayer(DynamicLayer):
    """
    Implements KVarN Section 3.2 pseudo-decode & Appendix D three-region layout:
      - First `s_sinks` tokens stay in FP16/BF16 (if s_sinks > 0)
      - Body tokens are quantized in groups of `group_size` (default 128)
      - Last up to `r_residual` tokens stay in FP16/BF16 until a full group forms
    Supports both KVarN-family quantizers and STCQuant on the EXACT same layout.
    """

    def __init__(
        self,
        layer_idx: int,
        mode: str,
        bits: float,
        *,
        s_sinks: int = 128,
        r_residual: int = 128,
        group_size: int = 128,
        stc_quantizer: SSTCQQuantizer | None = None,
        center_keys: bool = True,
        tol_delta: float = 0.02,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.mode = mode
        self.bits = bits
        self.s_sinks = s_sinks
        self.r_residual = r_residual
        self.group_size = group_size
        self.stc_quantizer = stc_quantizer
        self.center_keys = center_keys
        self.tol_delta = tol_delta

        self.c_k: torch.Tensor | None = None
        self._signs: tuple[torch.Tensor, ...] | None = None

        self.k_sinks: torch.Tensor | None = None
        self.v_sinks: torch.Tensor | None = None
        self.k_quant: torch.Tensor | None = None
        self.v_quant: torch.Tensor | None = None
        self.k_res: torch.Tensor | None = None
        self.v_res: torch.Tensor | None = None
        self._seq_len: int = 0

    def get_seq_length(self, *a, **kw) -> int:
        return self._seq_len

    def _quantize_block(self, k_blk: torch.Tensor, v_blk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "kivi":
            kq = quantize_tile_kivi_family(k_blk, "k", int(self.bits), use_hadamard=False, use_varn=False)
            vq = quantize_tile_kivi_family(v_blk, "v", int(self.bits), use_hadamard=False, use_varn=False)
            return kq.to(k_blk.dtype), vq.to(v_blk.dtype)
        if self.mode == "quarot":
            kq = quantize_tile_kivi_family(k_blk, "k", int(self.bits), use_hadamard=True, use_varn=False)
            vq = quantize_tile_kivi_family(v_blk, "v", int(self.bits), use_hadamard=True, use_varn=False)
            return kq.to(k_blk.dtype), vq.to(v_blk.dtype)
        if self.mode == "kvarn":
            kq = quantize_tile_kivi_family(k_blk, "k", int(self.bits), use_hadamard=True, use_varn=True, varn_iters=8)
            vq = quantize_tile_kivi_family(v_blk, "v", int(self.bits), use_hadamard=True, use_varn=True, varn_iters=8)
            return kq.to(k_blk.dtype), vq.to(v_blk.dtype)
        if self.mode == "stcquant":
            D = int(k_blk.shape[-1])
            if self._signs is None:
                self._signs = make_rht_signs(D, seed=2026 + 31 * self.layer_idx, device=k_blk.device)
            kf, vf = k_blk.float(), v_blk.float()
            if self.center_keys:
                if self.c_k is None:
                    kc, self.c_k = center_keys_prefix(kf, skip_sinks=4 if self.s_sinks == 0 else 0, window=256)
                else:
                    kc = kf - self.c_k
            else:
                kc = kf
            kq = self.stc_quantizer.quantize(kc.reshape(-1, D), rate_bpe=self.bits, mu=0.0, signs=self._signs, tol_delta=self.tol_delta).reshape_as(kf)
            vq = self.stc_quantizer.quantize(vf.reshape(-1, D), rate_bpe=self.bits, mu=0.0, signs=self._signs, tol_delta=self.tol_delta).reshape_as(vf)
            if self.center_keys and self.c_k is not None:
                kq = kq + self.c_k
            return kq.to(k_blk.dtype), vq.to(v_blk.dtype)
        raise ValueError(f"Unknown mode: {self.mode}")

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *a, **kw):
        T_new = int(key_states.shape[-2])
        self._seq_len += T_new

        # 1. Fill FP16 sinks first (if s_sinks > 0)
        rem_k, rem_v = key_states, value_states
        have_sinks = 0 if self.k_sinks is None else int(self.k_sinks.shape[-2])
        if have_sinks < self.s_sinks:
            take = min(self.s_sinks - have_sinks, int(rem_k.shape[-2]))
            sk, sv = rem_k[:, :, :take, :], rem_v[:, :, :take, :]
            self.k_sinks = sk if self.k_sinks is None else torch.cat([self.k_sinks, sk], dim=-2)
            self.v_sinks = sv if self.v_sinks is None else torch.cat([self.v_sinks, sv], dim=-2)
            rem_k, rem_v = rem_k[:, :, take:, :], rem_v[:, :, take:, :]

        # 2. Append remainder to FP16 residual buffer
        if rem_k.shape[-2] > 0:
            self.k_res = rem_k if self.k_res is None else torch.cat([self.k_res, rem_k], dim=-2)
            self.v_res = rem_v if self.v_res is None else torch.cat([self.v_res, rem_v], dim=-2)

        # 3. Flush complete groups of size `group_size` whenever residual exceeds `r_residual`
        while self.k_res is not None and int(self.k_res.shape[-2]) >= self.r_residual + self.group_size:
            blk_k = self.k_res[:, :, : self.group_size, :]
            blk_v = self.v_res[:, :, : self.group_size, :]
            kq, vq = self._quantize_block(blk_k, blk_v)
            self.k_quant = kq if self.k_quant is None else torch.cat([self.k_quant, kq], dim=-2)
            self.v_quant = vq if self.v_quant is None else torch.cat([self.v_quant, vq], dim=-2)
            if int(self.k_res.shape[-2]) == self.group_size:
                self.k_res = None
                self.v_res = None
            else:
                self.k_res = self.k_res[:, :, self.group_size :, :]
                self.v_res = self.v_res[:, :, self.group_size :, :]

        # Assemble full K, V for attention
        ks = [t for t in (self.k_sinks, self.k_quant, self.k_res) if t is not None]
        vs = [t for t in (self.v_sinks, self.v_quant, self.v_res) if t is not None]
        k_full = ks[0] if len(ks) == 1 else torch.cat(ks, dim=-2)
        v_full = vs[0] if len(vs) == 1 else torch.cat(vs, dim=-2)

        if not self.is_initialized:
            self.lazy_initialization(k_full, v_full)
            self.keys = None
            self.values = None
        return k_full, v_full


class PseudoDecodeKVCache(DynamicCache):
    def __init__(self, n_layers: int, **layer_kw):
        super().__init__()
        self.layers = [PseudoDecodeKVLayer(i, **layer_kw) for i in range(n_layers)]


# ==============================================================================
# 3. Synthetic Rate-Distortion & Token-Magnitude Decomposition (KVarN Eq. 3)
# ==============================================================================

@torch.no_grad()
def run_synthetic_comparison(stc_q: SSTCQQuantizer) -> dict:
    print("\n=== PART 1: Synthetic N(0, I_128) + Heavy-Tailed Token-Norm Stress Test ===", flush=True)
    g = torch.Generator(device=dev).manual_seed(2026)
    D = 128
    # 64 tiles of (128 tokens x 128 channels) = 8192 vectors
    x_iso = torch.randn((1, 64, 128, D), generator=g, device=dev, dtype=torch.float32)
    # Heavy-tailed token norms (log-normal sigma=1.0) + channel outliers (10x on 4 channels)
    tok_scales = torch.exp(torch.randn((1, 64, 128, 1), generator=g, device=dev) * 0.8)
    ch_scales = torch.ones((1, 1, 1, D), device=dev)
    ch_scales[..., :4] = 8.0
    x_het = x_iso * tok_scales * ch_scales

    signs = make_rht_signs(D, seed=2026, device=dev)

    def metrics(x_ref: torch.Tensor, x_hat: torch.Tensor) -> dict:
        diff = x_ref - x_hat
        nmse = float((diff * diff).sum().item() / (x_ref * x_ref).sum().item())
        # KVarN Eq. 3 decomposition: E_M = (||K|| - ||K_dq||)^2, E_T = ||K - K_dq||^2
        n_ref = torch.linalg.norm(x_ref, dim=-1)
        n_hat = torch.linalg.norm(x_hat, dim=-1)
        e_t = (diff * diff).sum(dim=-1)
        e_m = (n_ref - n_hat) ** 2
        mag_frac = float(e_m.sum().item() / max(e_t.sum().item(), 1e-12))
        max_mag_err = float((n_ref - n_hat).abs().max().item())
        return {
            "nmse": round(nmse, 6),
            "db_vs_4m2": round(10.0 * math.log10(nmse / (4.0 ** -2.0)), 3),
            "mag_err_frac": round(mag_frac, 4),
            "max_norm_err": round(max_mag_err, 3),
        }

    out = {}
    for label, X in [("isotropic_N0I", x_iso), ("heavy_tail_token_and_channel", x_het)]:
        out[label] = {}
        for name, fn in [
            ("kivi_2b_2.30bpe", lambda t: quantize_tile_kivi_family(t, "k", 2, use_hadamard=False, use_varn=False)),
            ("quarot_2b_2.30bpe", lambda t: quantize_tile_kivi_family(t, "k", 2, use_hadamard=True, use_varn=False)),
            ("kvarn_2b_2.25bpe", lambda t: quantize_tile_kivi_family(t, "k", 2, use_hadamard=True, use_varn=True, varn_iters=8)),
            ("stcquant_S64_2.00b_2.125bpe", lambda t: stc_q.quantize(t.reshape(-1, D), rate_bpe=2.0, mu=0.0, signs=signs, tol_delta=0.02).reshape_as(t)),
            ("stcquant_S64_2.25b_2.375bpe", lambda t: stc_q.quantize(t.reshape(-1, D), rate_bpe=2.25, mu=0.0, signs=signs, tol_delta=0.02).reshape_as(t)),
            ("kvarn_3b_3.25bpe", lambda t: quantize_tile_kivi_family(t, "k", 3, use_hadamard=True, use_varn=True, varn_iters=8)),
            ("stcquant_S64_3.00b_3.125bpe", lambda t: stc_q.quantize(t.reshape(-1, D), rate_bpe=3.0, mu=0.0, signs=signs, tol_delta=0.02).reshape_as(t)),
        ]:
            xh = fn(X)
            m = metrics(X, xh)
            out[label][name] = m
            print(f"  [{label:28s}] {name:28s} | NMSE={m['nmse']:.6f} | mag_frac={m['mag_err_frac']:.4f} | max_norm_err={m['max_norm_err']:.2f}", flush=True)
    return out


# ==============================================================================
# 4. LLM Pseudo-Decode Evaluation (Qwen3-4B & Llama-3.1-8B, WT-8K & GSM8K-4K)
# ==============================================================================

def load_text_corpus(parquet_path: str, kind: str) -> str:
    tbl = pq.read_table(parquet_path)
    if kind == "wt":
        lines = [x for x in tbl["text"].to_pylist() if x and x.strip()]
        return "\n\n".join(lines)
    qs = tbl["question"].to_pylist()
    ans = tbl["answer"].to_pylist()
    return "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(qs, ans))


@torch.no_grad()
def eval_pseudo_decode(model, input_ids: torch.Tensor, cache_obj, ref_lp=None, chunk: int = 128) -> dict:
    """Exact KVarN Section 3.2 pseudo-decode evaluation with chunk=128 tokens."""
    T = int(input_ids.shape[1])
    nll_sum = 0.0
    kl_sum = 0.0
    count = 0
    lp_chunks = [] if ref_lp is None else None
    for idx, s in enumerate(range(0, T - 1, chunk)):
        e = min(s + chunk, T - 1)
        out = model(input_ids[:, s:e], past_key_values=cache_obj, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        tgt = input_ids[:, s + 1 : e + 1]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(nll.sum().item())
        if ref_lp is None:
            lp_chunks.append(lp.cpu())
        else:
            rlp = ref_lp[idx].to(dev)
            p = rlp.exp()
            kl = (p * (rlp - lp)).sum(dim=-1)
            kl_sum += float(kl.sum().item())
        count += int(tgt.numel())
    ppl = math.exp(nll_sum / max(count, 1))
    res = {"ppl": round(ppl, 4), "tokens": count}
    if ref_lp is not None:
        res["kl"] = round(kl_sum / max(count, 1), 6)
    else:
        res["ref_lp"] = lp_chunks
    return res


def run_llm_suite(stc_q: SSTCQQuantizer) -> dict:
    wt_text = load_text_corpus(WIKITEXT_PARQUET, "wt")
    gsm_text = load_text_corpus(GSM8K_PARQUET, "gsm")

    models = [
        ("Qwen3-4B", QWEN3_MODEL_ID),
        ("Llama-3.1-8B", LLAMA31_MODEL_ID),
    ]
    out = {}

    for short, mid in models:
        print(f"\n=== PART 2: [{short}] Loading {mid} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        ).eval()
        n_layers = int(model.config.num_hidden_layers)
        out[short] = {}

        for task_name, text, seq_len in [("wt8k", wt_text, 8192), ("gsm4k", gsm_text, 4096)]:
            ids = tok.encode(text, add_special_tokens=False)[: seq_len + 1]
            input_ids = torch.tensor([ids], dtype=torch.long, device=dev)

            # BF16 reference
            bf16_res = eval_pseudo_decode(model, input_ids, DynamicCache(), ref_lp=None, chunk=128)
            ref_lp = bf16_res.pop("ref_lp")
            print(f"  [{short} | {task_name}] BF16 PPL={bf16_res['ppl']:.4f}", flush=True)
            out[short][task_name] = {"bf16": bf16_res, "policies": {}}

            # Run BOTH policies:
            #   1. kvarn_layout: S=128 FP16 sinks, R=128 FP16 residual, G=128 (exact KVarN Appendix D)
            #   2. all_tokens:   S=0, R=0, G=128 (strict all-tokens quantized)
            for pol_name, s_sinks, r_res in [("kvarn_S128_R128", 128, 128), ("all_tokens_S0_R0", 0, 0)]:
                out[short][task_name]["policies"][pol_name] = {}
                configs = [
                    ("kivi_2b", "kivi", 2.0),
                    ("quarot_2b", "quarot", 2.0),
                    ("kvarn_2b", "kvarn", 2.0),
                    ("stcquant_S64_2.00b", "stcquant", 2.0),
                    ("stcquant_S64_2.25b", "stcquant", 2.25),
                    ("kvarn_3b", "kvarn", 3.0),
                    ("stcquant_S64_3.00b", "stcquant", 3.0),
                ]
                for cname, mode, bits in configs:
                    t0 = time.perf_counter()
                    cache = PseudoDecodeKVCache(
                        n_layers,
                        mode=mode,
                        bits=bits,
                        s_sinks=s_sinks,
                        r_residual=r_res,
                        group_size=128,
                        stc_quantizer=stc_q if mode == "stcquant" else None,
                        center_keys=True,
                        tol_delta=0.02,
                    )
                    r = eval_pseudo_decode(model, input_ids, cache, ref_lp=ref_lp, chunk=128)
                    r["wall_s"] = round(time.perf_counter() - t0, 2)
                    out[short][task_name]["policies"][pol_name][cname] = r
                    print(
                        f"    [{short} | {task_name} | {pol_name:16s}] {cname:20s} | "
                        f"KL={r['kl']:.6f} | PPL={r['ppl']:.4f} | {r['wall_s']:5.1f}s",
                        flush=True,
                    )
                    del cache
                    torch.cuda.empty_cache()

            del ref_lp
            torch.cuda.empty_cache()

        del model
        gc.collect()
        torch.cuda.empty_cache()

    return out


def main():
    t_all = time.perf_counter()
    stc_q = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)
    results = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "paper_ref": "KVarN (Muller et al., Huawei, arXiv:2606.03458v1, June 2026)",
        "synthetic": run_synthetic_comparison(stc_q),
        "llms_pseudo_decode": run_llm_suite(stc_q),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_path = RES_DIR / "kvarn_vs_stcquant_3090.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path} (total {results['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()

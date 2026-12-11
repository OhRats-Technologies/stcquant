#!/usr/bin/env python3
"""
OPQuant vs. Competition on Dense GQA Model (Qwen3-4B-Instruct-2507)
===================================================================
Evaluates OPQuant against BF16, OPQuant-Rev (K2/V4), Uniform-FWHT-Q3,
TurboQuant_prod (3.5b, 3.0b, 2.5b), KIVI (2b, g=64), and PolyKV (K8/V3) on:
  1. WikiText-103 Long-Context Perplexity + Token KL Divergence (4K & 16K context)
  2. GSM8K Math Reasoning (100-problem batched greedy eval, max_new=512)
  3. Dense GQA RULER at 32K (MK-NIAH, VT-5hop, FWE-Top3, max_new=1024)
  4. Isolated RTX 3090 Quantization + Dequant Microbenchmark

Mathematically exact implementations:
  - FWHT-128 via precomputed orthonormal Sylvester-Hadamard matrix H (H^T H = I, H^2 = I).
  - TurboQuant_prod uses the exact algebraic equivalence:
      <q_rot, k_mse> + sqrt(pi/2)/d * ||r||_2 * <S q_rot, sign(S r)>
      == <q_rot, k_mse + sqrt(pi/2)/d * ||r||_2 * S^T sign(S r)>
    so SDPA/FlashAttention computes the exact unbiased TurboQuant_prod logits at native GPU speed.
"""

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"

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


def make_hadamard(d: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(d)
    return h.to(device=device, dtype=dtype)


class KVQuantizer:
    def __init__(self, method: str, head_dim: int, num_layers: int, device: torch.device, seed: int = 2026):
        self.method = method
        self.d = head_dim
        self.device = device
        self.H = make_hadamard(head_dim, device, torch.float32)
        self.centroids = {
            b: torch.tensor(vals, device=device, dtype=torch.float32)
            for b, vals in LLOYD_CENTROIDS.items()
        }
        # Per-layer deterministic Rademacher sign flips & QJL Gaussian sketch matrices for TurboQuant
        self.signs = []
        self.qjl_S = []
        for l in range(num_layers):
            gen = torch.Generator(device=device).manual_seed(seed + l * 997)
            s = torch.randint(0, 2, (head_dim,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0
            self.signs.append(s)
            S = torch.randn((head_dim, head_dim), generator=gen, device=device, dtype=torch.float32)
            self.qjl_S.append(S)

    @staticmethod
    def _q4_0_blk32(x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        xb = x.reshape(*sh[:-1], sh[-1] // 32, 32)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 7.0
        q = torch.round(xb / sc).clamp(-8.0, 7.0)
        return (q * sc).reshape(sh)

    @staticmethod
    def _q3_0_blk32(x: torch.Tensor) -> torch.Tensor:
        sh = x.shape
        xb = x.reshape(*sh[:-1], sh[-1] // 32, 32)
        amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 3.0
        q = torch.round(xb / sc).clamp(-4.0, 3.0)
        return (q * sc).reshape(sh)

    @staticmethod
    def _q8_per_head(x: torch.Tensor) -> torch.Tensor:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / 127.0
        return torch.round(x / sc).clamp(-127.0, 127.0) * sc

    @staticmethod
    def _opquant_v2_voronoi(x_rot: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((x_rot * x_rot).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        d_sc = OPQ_V2_SCALE * rms
        tau = OPQ_V2_THRESH * rms
        codes = torch.where(
            x_rot < 0.0,
            torch.where(x_rot < -tau, -10.0, -3.0),
            torch.where(x_rot < tau, 3.0, 10.0),
        )
        return codes * d_sc

    def _lloyd_max(self, x_rot: torch.Tensor, bits: int) -> torch.Tensor:
        rms = torch.sqrt((x_rot * x_rot).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        z = x_rot / rms
        cents = self.centroids[bits]
        idx = (z.unsqueeze(-1) - cents).abs().argmin(dim=-1)
        return cents[idx] * rms

    def _lloyd_max_half_split(self, x_rot: torch.Tensor, avg_bits: float) -> torch.Tensor:
        if avg_bits in (1.0, 2.0, 3.0, 4.0):
            return self._lloyd_max(x_rot, int(avg_bits))
        lo = int(math.floor(avg_bits))
        hi = lo + 1
        half = x_rot.shape[-1] // 2
        out = torch.empty_like(x_rot)
        out[..., :half] = self._lloyd_max(x_rot[..., :half], hi)
        out[..., half:] = self._lloyd_max(x_rot[..., half:], lo)
        return out

    def _turboquant_prod_key(self, k_f: torch.Tensor, layer_idx: int, total_bits: float) -> torch.Tensor:
        sgn = self.signs[layer_idx]
        S = self.qjl_S[layer_idx]
        # Randomized Hadamard rotation: k_rot = (k * sgn) @ H
        k_rot = (k_f * sgn) @ self.H
        k_mse = self._lloyd_max_half_split(k_rot, max(1.0, total_bits - 1.0))
        r = k_rot - k_mse
        r_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
        proj_sign = torch.sign(r @ S.T)
        proj_sign[proj_sign == 0] = 1.0
        # Exact unbiased linear reconstruction in rotated space
        k_hat_rot = k_mse + (math.sqrt(math.pi / 2.0) / self.d) * r_norm * (proj_sign @ S)
        return (k_hat_rot @ self.H) * sgn

    def _turboquant_mse_val(self, v_f: torch.Tensor, layer_idx: int, total_bits: float) -> torch.Tensor:
        sgn = self.signs[layer_idx]
        v_rot = (v_f * sgn) @ self.H
        v_hat_rot = self._lloyd_max_half_split(v_rot, total_bits)
        return (v_hat_rot @ self.H) * sgn

    @staticmethod
    def _kivi_val_per_tok(v_f: torch.Tensor, bits: int = 2, group_size: int = 64) -> torch.Tensor:
        sh = v_f.shape
        vg = v_f.reshape(*sh[:-1], sh[-1] // group_size, group_size)
        vmin = vg.amin(dim=-1, keepdim=True)
        vmax = vg.amax(dim=-1, keepdim=True)
        levels = float((1 << bits) - 1)
        sc = (vmax - vmin).clamp(min=1e-12) / levels
        q = torch.round((vg - vmin) / sc).clamp(0.0, levels)
        return (q * sc + vmin).reshape(sh)

    @staticmethod
    def _kivi_key_per_channel(k_f: torch.Tensor, bits: int = 2, group_size: int = 64) -> torch.Tensor:
        # k_f: (B, H, T_multiple_of_g, D)
        sh = k_f.shape
        B, H, T, D = sh
        ng = T // group_size
        kg = k_f.reshape(B, H, ng, group_size, D)
        kmin = kg.amin(dim=-2, keepdim=True)
        kmax = kg.amax(dim=-2, keepdim=True)
        levels = float((1 << bits) - 1)
        sc = (kmax - kmin).clamp(min=1e-12) / levels
        q = torch.round((kg - kmin) / sc).clamp(0.0, levels)
        return (q * sc + kmin).reshape(sh)

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.method == "bf16":
            return k, v
        dt = k.dtype
        kf = k.float()
        vf = v.float()

        if self.method == "opquant":
            kh = self._q4_0_blk32(kf @ self.H) @ self.H
            vh = self._opquant_v2_voronoi(vf @ self.H) @ self.H
        elif self.method == "opquant_k4v3":
            kh = self._q4_0_blk32(kf @ self.H) @ self.H
            vh = self._lloyd_max(vf @ self.H, 3) @ self.H
        elif self.method == "opquant_rev":
            kh = self._opquant_v2_voronoi(kf @ self.H) @ self.H
            vh = self._q4_0_blk32(vf @ self.H) @ self.H
        elif self.method == "uniform_fwht_q3":
            kh = self._q3_0_blk32(kf @ self.H) @ self.H
            vh = self._q3_0_blk32(vf @ self.H) @ self.H
        elif self.method == "turboquant_prod_3.5":
            kh = self._turboquant_prod_key(kf, layer_idx, 3.5)
            vh = self._turboquant_mse_val(vf, layer_idx, 3.5)
        elif self.method == "turboquant_prod_3.0":
            kh = self._turboquant_prod_key(kf, layer_idx, 3.0)
            vh = self._turboquant_mse_val(vf, layer_idx, 3.0)
        elif self.method == "turboquant_prod_2.5":
            kh = self._turboquant_prod_key(kf, layer_idx, 2.5)
            vh = self._turboquant_mse_val(vf, layer_idx, 2.5)
        elif self.method == "polykv_k8v3":
            kh = self._q8_per_head(kf)
            vh = self._lloyd_max(vf @ self.H, 3) @ self.H
        else:
            raise ValueError(f"Unknown method: {self.method}")

        return kh.to(dt), vh.to(dt)


class QuantizedDynamicLayer(DynamicLayer):
    def __init__(self, quantizer: KVQuantizer, layer_idx: int):
        super().__init__()
        self.quantizer = quantizer
        self.layer_idx = layer_idx
        self.kivi_res_k = None
        self.kivi_res_v = None
        self.kivi_quant_k = None
        self.kivi_quant_v = None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if self.quantizer.method == "kivi_2b":
            return self._update_kivi(key_states, value_states)
        kq, vq = self.quantizer.quantize_chunk(key_states, value_states, self.layer_idx)
        return super().update(kq, vq, *args, **kwargs)

    def get_seq_length(self) -> int:
        if self.quantizer.method == "kivi_2b":
            if not self.is_initialized:
                return 0
            q_len = self.kivi_quant_k.shape[-2] if self.kivi_quant_k is not None else 0
            r_len = self.kivi_res_k.shape[-2] if self.kivi_res_k is not None else 0
            return q_len + r_len
        return super().get_seq_length()

    def _update_kivi(self, key_states: torch.Tensor, value_states: torch.Tensor):
        g = 64
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.keys = None
            self.values = None
            self.kivi_res_k = key_states
            self.kivi_res_v = value_states
        else:
            self.kivi_res_k = torch.cat([self.kivi_res_k, key_states], dim=-2)
            self.kivi_res_v = torch.cat([self.kivi_res_v, value_states], dim=-2)

        res_len = self.kivi_res_k.shape[-2]
        n_full = (res_len // g) * g
        if n_full > 0:
            dt = key_states.dtype
            k_blk = self.quantizer._kivi_key_per_channel(self.kivi_res_k[:, :, :n_full, :].float(), 2, g).to(dt)
            v_blk = self.quantizer._kivi_val_per_tok(self.kivi_res_v[:, :, :n_full, :].float(), 2, g).to(dt)
            if self.kivi_quant_k is None:
                self.kivi_quant_k = k_blk
                self.kivi_quant_v = v_blk
            else:
                self.kivi_quant_k = torch.cat([self.kivi_quant_k, k_blk], dim=-2)
                self.kivi_quant_v = torch.cat([self.kivi_quant_v, v_blk], dim=-2)
            self.kivi_res_k = self.kivi_res_k[:, :, n_full:, :]
            self.kivi_res_v = self.kivi_res_v[:, :, n_full:, :]

        # Do NOT store duplicate self.keys/self.values alongside kivi_quant_k/v (halves VRAM!)
        if self.kivi_quant_k is None:
            return self.kivi_res_k, self.kivi_res_v
        elif self.kivi_res_k.shape[-2] == 0:
            return self.kivi_quant_k, self.kivi_quant_v
        else:
            return (
                torch.cat([self.kivi_quant_k, self.kivi_res_k], dim=-2),
                torch.cat([self.kivi_quant_v, self.kivi_res_v], dim=-2),
            )


class QuantizedDynamicCache(DynamicCache):
    def __init__(self, quantizer: KVQuantizer, num_layers: int):
        super().__init__()
        self.layers = [QuantizedDynamicLayer(quantizer, i) for i in range(num_layers)]
        self.layer_class_to_replicate = None

    def snapshot_cpu(self) -> list[dict]:
        snap = []
        for src in self.layers:
            if not src.is_initialized:
                snap.append({"init": False})
            else:
                snap.append({
                    "init": True,
                    "device": src.device,
                    "keys": src.keys.detach().cpu() if src.keys is not None else None,
                    "values": src.values.detach().cpu() if src.values is not None else None,
                    "kivi_res_k": src.kivi_res_k.detach().cpu() if src.kivi_res_k is not None else None,
                    "kivi_res_v": src.kivi_res_v.detach().cpu() if src.kivi_res_v is not None else None,
                    "kivi_quant_k": src.kivi_quant_k.detach().cpu() if src.kivi_quant_k is not None else None,
                    "kivi_quant_v": src.kivi_quant_v.detach().cpu() if src.kivi_quant_v is not None else None,
                })
        return snap

    @classmethod
    def from_cpu_snapshot(cls, quantizer: KVQuantizer, snap: list[dict]) -> "QuantizedDynamicCache":
        c = cls(quantizer, len(snap))
        for dst, item in zip(c.layers, snap):
            if item["init"]:
                dev = item["device"]
                dst.is_initialized = True
                dst.device = dev
                dst.keys = item["keys"].to(dev) if item["keys"] is not None else None
                dst.values = item["values"].to(dev) if item["values"] is not None else None
                if item["kivi_res_k"] is not None:
                    dst.kivi_res_k = item["kivi_res_k"].to(dev)
                    dst.kivi_res_v = item["kivi_res_v"].to(dev)
                if item["kivi_quant_k"] is not None:
                    dst.kivi_quant_k = item["kivi_quant_k"].to(dev)
                    dst.kivi_quant_v = item["kivi_quant_v"].to(dev)
        return c


METHODS = [
    ("bf16", 16.000),
    ("opquant", 3.313),
    ("opquant_rev", 3.313),
    ("uniform_fwht_q3", 3.500),
    ("turboquant_prod_3.5", 3.500),
    ("turboquant_prod_3.0", 3.000),
    ("turboquant_prod_2.5", 2.500),
    ("kivi_2b", 2.500),
    ("polykv_k8v3", 5.500),
]


@torch.no_grad()
def eval_wikitext_ppl_kl(model, tok, num_layers: int, head_dim: int, device: torch.device, eval_tokens: int = 8192, chunk_size: int = 512):
    """
    Evaluate streaming chunked perplexity and exact token-level KL divergence vs. BF16
    on WikiText-103 test split (every previous chunk's KV is quantized in cache before scoring the next chunk).
    """
    print(f"\n=== [1] WikiText-103 Streaming Perplexity & KL Divergence ({eval_tokens:,} tokens, chunk={chunk_size}) ===", flush=True)
    wt_rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[: eval_tokens + 1]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    ref_logprobs = None
    results = {}

    for method, bpe in METHODS:
        t0 = time.time()
        quantizer = KVQuantizer(method, head_dim, num_layers, device)
        cache = QuantizedDynamicCache(quantizer, num_layers)
        nll_sum = 0.0
        tok_count = 0
        chunk_logprobs = []

        # Process in chunks of chunk_size so KV cache quantization impacts all subsequent tokens
        for start in range(0, eval_tokens, chunk_size):
            end = min(start + chunk_size, eval_tokens)
            inp = input_ids[:, start:end]
            tgt = input_ids[:, start + 1 : end + 1]
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)
            logits = out.logits.float()  # (1, C, V)
            logp = F.log_softmax(logits, dim=-1)
            nll = F.nll_loss(logp.reshape(-1, logp.shape[-1]), tgt.reshape(-1), reduction="sum").item()
            nll_sum += nll
            tok_count += tgt.numel()
            # Keep top-128 or full logp on CPU? Full logp for 8192 tokens would be big; store probs/logp on chunks for KL!
            # Better: compute exact KL on the fly against ref_logprobs stored in fp16 on CPU!
            chunk_logprobs.append(logp.squeeze(0).half().cpu())
            del out, logits, logp

        ppl = math.exp(nll_sum / tok_count)
        if method == "bf16":
            ref_logprobs = chunk_logprobs
            mean_kl = 0.0
            top1_agree = 1.0
        else:
            kl_sum = 0.0
            agree_sum = 0
            for lp_ref_h, lp_hat_h in zip(ref_logprobs, chunk_logprobs):
                lp_ref = lp_ref_h.to(device=device, dtype=torch.float32)
                lp_hat = lp_hat_h.to(device=device, dtype=torch.float32)
                p_ref = lp_ref.exp()
                kl = (p_ref * (lp_ref - lp_hat)).sum(dim=-1)
                kl_sum += kl.sum().item()
                agree_sum += (lp_ref.argmax(dim=-1) == lp_hat.argmax(dim=-1)).sum().item()
                del lp_ref, lp_hat, p_ref, kl
            mean_kl = kl_sum / tok_count
            top1_agree = agree_sum / tok_count
            del chunk_logprobs

        dt_s = time.time() - t0
        results[method] = {
            "packed_bpe": bpe,
            "ppl": round(ppl, 4),
            "ppl_delta": round(ppl - results["bf16"]["ppl"], 4) if "bf16" in results else 0.0,
            "mean_kl": round(mean_kl, 6),
            "top1_agree": round(top1_agree, 5),
            "wall_s": round(dt_s, 1),
        }
        print(
            f"  {method:20s} ({bpe:5.3f} bpe) | PPL={ppl:7.4f} (Δ={results[method]['ppl_delta']:+7.4f}) | KL={mean_kl:.5f} | Top1={top1_agree*100:6.2f}% | {dt_s:.1f}s",
            flush=True,
        )
        del cache, quantizer
        gc.collect()
        torch.cuda.empty_cache()

    del ref_logprobs
    return results


def extract_gsm8k_number(text: str) -> str | None:
    # Prefer #### <num> or \boxed{<num>} or last number
    m = re.findall(r"####\s*([-+]?[\d,]+\.?\d*)", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?[\d,]+\.?\d*", m[-1])
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?[\d,]+\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


@torch.no_grad()
def eval_gsm8k(model, tok, num_layers: int, head_dim: int, device: torch.device, n_problems: int = 100, batch_size: int = 20, max_new: int = 512):
    """Batched greedy GSM8K accuracy comparison across all KV quantization methods."""
    print(f"\n=== [2] GSM8K Math Reasoning ({n_problems} problems, batch={batch_size}, max_new={max_new}) ===", flush=True)
    rows = pq.read_table(GSM8K_PARQUET).to_pylist()[:n_problems]
    prompts = []
    golds = []
    for r in rows:
        gold = extract_gsm8k_number(r["answer"])
        golds.append(gold)
        msg = (
            "<|im_start|>user\nSolve this math problem step by step. Put your final numeric answer after ####.\n\n"
            f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        prompts.append(msg)

    orig_padding_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    results = {}
    for method, bpe in METHODS:
        t0 = time.time()
        correct = 0
        total_out_toks = 0
        sample_preds = []

        for b_start in range(0, n_problems, batch_size):
            b_prompts = prompts[b_start : b_start + batch_size]
            b_golds = golds[b_start : b_start + batch_size]
            enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]

            quantizer = KVQuantizer(method, head_dim, num_layers, device)
            cache = QuantizedDynamicCache(quantizer, num_layers)

            out = model.generate(
                **enc,
                past_key_values=cache,
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
            gen_ids = out[:, in_len:]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for idx, (txt, gold) in enumerate(zip(texts, b_golds)):
                pred_num = extract_gsm8k_number(txt)
                ok = False
                if pred_num is not None and gold is not None:
                    try:
                        ok = abs(float(pred_num) - float(gold)) < 1e-4
                    except ValueError:
                        ok = pred_num == gold
                correct += int(ok)
                total_out_toks += int((gen_ids[idx] != tok.pad_token_id).sum().item())
                if len(sample_preds) < 5:
                    sample_preds.append({"gold": gold, "pred": pred_num, "ok": ok})
            del enc, out, cache, quantizer
            torch.cuda.empty_cache()

        dt_s = time.time() - t0
        acc = correct / n_problems
        results[method] = {
            "packed_bpe": bpe,
            "correct": correct,
            "total": n_problems,
            "accuracy": round(acc, 4),
            "avg_out_tokens": round(total_out_toks / n_problems, 1),
            "wall_s": round(dt_s, 1),
            "sample_preds": sample_preds,
        }
        print(
            f"  {method:20s} ({bpe:5.3f} bpe) | Acc={acc*100:5.1f}% ({correct:3d}/{n_problems}) | avg_tok={total_out_toks/n_problems:5.1f} | {dt_s:.1f}s",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    tok.padding_side = orig_padding_side
    return results


def build_dense_ruler_suite(tok, target_tokens: int, seed: int):
    rng = random.Random(seed)
    mk_pairs = [
        ("K-ALPHA-91", f"{rng.randint(1000000, 9999999)}"),
        ("K-BETA-44", f"{rng.randint(1000000, 9999999)}"),
        ("K-GAMMA-77", f"{rng.randint(1000000, 9999999)}"),
        ("K-DELTA-23", f"{rng.randint(1000000, 9999999)}"),
    ]
    vt_val = f"{rng.randint(10000, 99999)}"
    vt_hops = [
        f"ASSIGNMENT LOG: VAR X0 = {vt_val}.",
        "ASSIGNMENT LOG: VAR X1 = X0.",
        "ASSIGNMENT LOG: VAR X2 = X1.",
        "ASSIGNMENT LOG: VAR X3 = X2.",
        "ASSIGNMENT LOG: VAR X4 = X3.",
        "ASSIGNMENT LOG: VAR X5 = X4.",
    ]
    fwe_targets = [("zephyrine", 16), ("quasaric", 13), ("velveteen", 10)]
    fwe_distractors = ["boulder", "lantern", "cistern", "spindle", "granite", "thicket", "mariner", "cobble"]

    filler_tpl = [
        "Archive record #{i}: Regional telemetry station S-{a} logged pressure {b} hPa and wind {c} km/h under standard operating watch.",
        "Archive record #{i}: Municipal ledger entry L-{a} reconciled batch {b} with audit code {c} and zero pending discrepancies.",
        "Archive record #{i}: Transit corridor T-{a} dispatched freight consist {b} past milepost {c} on nominal schedule.",
    ]

    def build_lines(n_lines: int):
        r = random.Random(seed)
        lines = [
            filler_tpl[i % 3].format(i=i, a=r.randint(100, 999), b=r.randint(1000, 9999), c=r.randint(100, 999))
            for i in range(n_lines)
        ]
        for idx, (k, v) in enumerate(mk_pairs):
            lines[int(n_lines * [0.10, 0.35, 0.65, 0.90][idx])] = f"SPECIAL RECORD: The magic number for key {k} is {v}."
        for idx, stmt in enumerate(vt_hops):
            lines[int(n_lines * (0.14 + idx * 0.145))] = stmt
        used = set()
        for word, count in fwe_targets:
            for c in range(count):
                pos = max(2, min(n_lines - 3, int(n_lines * (0.04 + 0.92 * (c + 0.5) / count)) + r.randint(-2, 2)))
                while pos in used or lines[pos].startswith(("SPECIAL", "ASSIGNMENT")):
                    pos = (pos + 1) % (n_lines - 2)
                used.add(pos)
                lines[pos] = f"CODED WORD ENTRY: {word}."
        for word in fwe_distractors:
            for c in range(3):
                pos = r.randint(5, n_lines - 5)
                while pos in used or lines[pos].startswith(("SPECIAL", "ASSIGNMENT")):
                    pos = (pos + 7) % (n_lines - 5)
                used.add(pos)
                lines[pos] = f"CODED WORD ENTRY: {word}."
        return lines

    header = "<|im_start|>user\nBelow is a long archive of records.\n\n"
    n_lines = max(120, int(target_tokens / 28))
    prefix_ids = tok.encode(header + "\n".join(build_lines(n_lines)), add_special_tokens=False)
    if len(prefix_ids) > target_tokens - 300:
        scale = ((target_tokens - 300) / len(prefix_ids)) * 0.96
        prefix_ids = tok.encode(header + "\n".join(build_lines(max(100, int(n_lines * scale)))), add_special_tokens=False)

    queries = [
        {
            "task": "MK-NIAH",
            "suffix": "\n\nQuestion: From the SPECIAL RECORD entries above, list the exact magic numbers for keys K-ALPHA-91, K-BETA-44, K-GAMMA-77, and K-DELTA-23.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": [v for _, v in mk_pairs],
        },
        {
            "task": "VT-5hop",
            "suffix": f"\n\nQuestion: From the ASSIGNMENT LOG entries above, trace all variable assignments and list EVERY variable name (X0 through X5) that holds the value {vt_val}.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": ["X0", "X1", "X2", "X3", "X4", "X5"],
        },
        {
            "task": "FWE-Top3",
            "suffix": "\n\nQuestion: From the CODED WORD ENTRY lines above, what are the 3 most frequently occurring coded words? List them.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": [w for w, _ in fwe_targets],
        },
    ]
    return {"prefix_ids": prefix_ids, "queries": queries}


def score_ruler_task(task: str, ans: str, targets: list[str]) -> float:
    low = ans.lower()
    hits = sum(1 for t in targets if t.lower() in low)
    return hits / len(targets)


@torch.no_grad()
def eval_dense_ruler(model, tok, num_layers: int, head_dim: int, device: torch.device, ctx_len: int = 32768, seeds=(101, 202), max_new: int = 1024):
    """Dense GQA RULER (MK-NIAH, VT-5hop, FWE-Top3) with chunked prefill + prefix KV reuse."""
    print(f"\n=== [3] Dense GQA RULER ({ctx_len:,} tokens, {len(seeds)} seeds x 3 tasks, max_new={max_new}) ===", flush=True)
    suites = [build_dense_ruler_suite(tok, ctx_len, s) for s in seeds]
    print(f"  Prefix lengths: {[len(s['prefix_ids']) for s in suites]}", flush=True)

    results = {}
    for method, bpe in METHODS:
        t0 = time.time()
        task_scores = {"MK-NIAH": [], "VT-5hop": [], "FWE-Top3": []}
        details = []

        for s_idx, suite in enumerate(suites):
            quantizer = KVQuantizer(method, head_dim, num_layers, device, seed=2026 + s_idx * 17)
            prefix_cache = QuantizedDynamicCache(quantizer, num_layers)
            pref_tensor = torch.tensor([suite["prefix_ids"]], dtype=torch.long, device=device)

            # Chunked prefill (2048 tokens/chunk) to stay comfortably within 24 GB VRAM
            pref_len = pref_tensor.shape[1]
            for st in range(0, pref_len, 2048):
                en = min(st + 2048, pref_len)
                _ = model(input_ids=pref_tensor[:, st:en], past_key_values=prefix_cache, use_cache=True)

            cpu_snap = prefix_cache.snapshot_cpu()
            del prefix_cache
            torch.cuda.empty_cache()

            for q in suite["queries"]:
                q_cache = QuantizedDynamicCache.from_cpu_snapshot(quantizer, cpu_snap)
                suf_ids = tok.encode(q["suffix"], add_special_tokens=False)
                suf_tensor = torch.tensor([suf_ids], dtype=torch.long, device=device)
                # Manual greedy loop reusing q_cache cleanly across transformers versions
                out = model(input_ids=suf_tensor, past_key_values=q_cache, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_tokens = [int(next_tok.item())]
                eos_ids = {tok.eos_token_id}
                if isinstance(model.generation_config.eos_token_id, list):
                    eos_ids.update(model.generation_config.eos_token_id)
                elif model.generation_config.eos_token_id is not None:
                    eos_ids.add(model.generation_config.eos_token_id)

                for _ in range(max_new - 1):
                    if gen_tokens[-1] in eos_ids:
                        break
                    out = model(input_ids=next_tok, past_key_values=q_cache, use_cache=True)
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen_tokens.append(int(next_tok.item()))

                ans = tok.decode(gen_tokens, skip_special_tokens=True)
                sc = score_ruler_task(q["task"], ans, q["targets"])
                task_scores[q["task"]].append(sc)
                details.append({"seed": seeds[s_idx], "task": q["task"], "score": sc, "out_tok": len(gen_tokens), "pred": ans[:300]})
                del q_cache, out
                torch.cuda.empty_cache()

            del cpu_snap, quantizer
            gc.collect()
            torch.cuda.empty_cache()

        dt_s = time.time() - t0
        avg_mk = sum(task_scores["MK-NIAH"]) / len(task_scores["MK-NIAH"])
        avg_vt = sum(task_scores["VT-5hop"]) / len(task_scores["VT-5hop"])
        avg_fwe = sum(task_scores["FWE-Top3"]) / len(task_scores["FWE-Top3"])
        avg_all = (avg_mk + avg_vt + avg_fwe) / 3.0
        results[method] = {
            "packed_bpe": bpe,
            "MK-NIAH": round(avg_mk, 4),
            "VT-5hop": round(avg_vt, 4),
            "FWE-Top3": round(avg_fwe, 4),
            "mean": round(avg_all, 4),
            "wall_s": round(dt_s, 1),
            "details": details,
        }
        print(
            f"  {method:20s} ({bpe:5.3f} bpe) | MK={avg_mk*100:5.1f}% | VT={avg_vt*100:5.1f}% | FWE={avg_fwe*100:5.1f}% | Mean={avg_all*100:5.1f}% | {dt_s:.1f}s",
            flush=True,
        )
    return results


@torch.no_grad()
def eval_gpu_microbench(device: torch.device):
    """Measure GPU quantization latency per 4,096 heads (d=256) on RTX 3090."""
    print("\n=== [4] GPU Quantization Throughput Microbenchmark (4,096 heads x 256 dim) ===", flush=True)
    D = 256
    N = 4096
    x = torch.randn((N, D), device=device, dtype=torch.float32)
    H = make_hadamard(D, device, torch.float32)
    S = torch.randn((D, D), device=device, dtype=torch.float32)
    cents2 = torch.tensor(LLOYD_CENTROIDS[2], device=device, dtype=torch.float32)
    cents3 = torch.tensor(LLOYD_CENTROIDS[3], device=device, dtype=torch.float32)

    def bench(fn, iters=50):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    def opq_v2():
        xr = x @ H
        rms = torch.sqrt((xr * xr).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        tau = OPQ_V2_THRESH * rms
        codes = torch.where(xr < 0.0, torch.where(xr < -tau, -10.0, -3.0), torch.where(xr < tau, 3.0, 10.0))
        return codes * (OPQ_V2_SCALE * rms)

    def tq_mse_3b():
        xr = x @ H
        rms = torch.sqrt((xr * xr).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        z = xr / rms
        idx = (z.unsqueeze(-1) - cents3).abs().argmin(dim=-1)
        return cents3[idx] * rms

    def tq_prod_3b():
        xr = x @ H
        rms = torch.sqrt((xr * xr).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        z = xr / rms
        idx = (z.unsqueeze(-1) - cents2).abs().argmin(dim=-1)
        kmse = cents2[idx] * rms
        r = xr - kmse
        return kmse, torch.sign(r @ S.T), torch.linalg.norm(r, dim=-1)

    def opq_k4():
        xr = x @ H
        xb = xr.reshape(N, D // 32, 32)
        sc = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.0
        return (torch.round(xb / sc).clamp(-8.0, 7.0) * sc).reshape(N, D)

    res = {
        "opquant_v2_voronoi_ms": round(bench(opq_v2), 3),
        "opquant_k4_q4_0_ms": round(bench(opq_k4), 3),
        "turboquant_mse_3b_ms": round(bench(tq_mse_3b), 3),
        "turboquant_prod_3b_ms": round(bench(tq_prod_3b), 3),
    }
    for k, v in res.items():
        print(f"  {k:26s}: {v:7.3f} ms", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/fer/Documents/OhRats-Technologies/opq/benchmarks/results/qwen3_4b_vs_competition_3090.json")
    ap.add_argument("--wikitext-tokens", type=int, default=8192)
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--ruler-ctx", type=int, default=32768)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID} in BF16 on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    print(f"Loaded: layers={num_layers}, kv_heads={model.config.num_key_value_heads}, head_dim={head_dim}", flush=True)

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "num_layers": num_layers,
        "kv_heads": model.config.num_key_value_heads,
        "head_dim": head_dim,
    }

    report["wikitext_ppl_kl"] = eval_wikitext_ppl_kl(model, tok, num_layers, head_dim, device, eval_tokens=args.wikitext_tokens)
    out_path.write_text(json.dumps(report, indent=2))

    report["gsm8k"] = eval_gsm8k(model, tok, num_layers, head_dim, device, n_problems=args.gsm8k_n, batch_size=20, max_new=512)
    out_path.write_text(json.dumps(report, indent=2))

    report["ruler_32k"] = eval_dense_ruler(model, tok, num_layers, head_dim, device, ctx_len=args.ruler_ctx, seeds=(101, 202), max_new=1024)
    out_path.write_text(json.dumps(report, indent=2))

    report["gpu_microbench"] = eval_gpu_microbench(device)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"\nALL QWEN3-4B COMPETITION BENCHMARKS COMPLETE! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

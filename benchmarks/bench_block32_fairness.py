#!/usr/bin/env python3
"""
Fairness Ablation (Reviewer Point 4): Decoupling Asymmetric Ridge vs. Block-32 Key Scaling
==========================================================================================
Compares OPQuant against symmetric and competing baselines on Qwen3-4B-Instruct-2507
(WikiText-103 8,192 tok PPL + exact KL + Top-1 agree, and GSM8K 100 problems) under BOTH:
  (A) Matched per-head scaling (3.125 bpe):
        - opquant_k4lm_v2       (K4 Lloyd-Max per-head / V2-Voronoi per-head, 3.125 bpe)
        - grid_k3_v3            (K3 Lloyd-Max per-head / V3 Lloyd-Max per-head, 3.125 bpe)
        - turboquant_mse_3.0    (K3 / V3 Haar-rotated Lloyd-Max per-head, 3.125 bpe)
  (B) Matched block-32 scaling on Keys (giving baselines the exact same block-32 advantage as q4_0!):
        - opquant_k4_q40_v2     (K4 block-32 q4_0 / V2-Voronoi per-head, 3.313 bpe)
        - sym_k3_blk32_v3_blk32 (K3 block-32 uniform / V3 block-32 uniform, 3.500 bpe)
        - tq_mse_3.0_blk32      (K3 block-32 Lloyd-Max / V3 block-32 Lloyd-Max, 3.500 bpe)
        - tq_mse_3.5_blk32      (K3.5 block-32 Lloyd-Max / V3.5 block-32 Lloyd-Max, 4.000 bpe)
        - opquant_k4_lm_blk32_v2(K4 block-32 Lloyd-Max / V2-Voronoi per-head, 3.313 bpe)
"""

import gc
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "qwen3_4b_block32_fairness_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq


class Block32FairnessQuantizer(bq.KVQuantizer):
    def __init__(self, method: str, head_dim: int, num_layers: int, device: torch.device, seed: int = 2026):
        super().__init__(method, head_dim, num_layers, device, seed=seed)
        self.lloyd_centroids = self.centroids
        self.tq_Q = []
        for l in range(num_layers):
            gen = torch.Generator(device="cpu").manual_seed(seed + l * 1009)
            G = torch.randn((head_dim, head_dim), generator=gen, dtype=torch.float32)
            Q, _ = torch.linalg.qr(G)
            self.tq_Q.append(Q.to(device))

    def _lloyd_blk32(self, y: torch.Tensor, bits: int) -> torch.Tensor:
        orig_shape = y.shape
        yb = y.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
        rms = torch.sqrt((yb * yb).mean(dim=-1, keepdim=True).clamp(min=1e-24))
        z = yb / rms
        c = self.lloyd_centroids[bits]
        idx = (z.unsqueeze(-1) - c).abs().argmin(dim=-1)
        return (c[idx] * rms).reshape(orig_shape)

    def _unif_blk32(self, y: torch.Tensor, bits: int) -> torch.Tensor:
        orig_shape = y.shape
        yb = y.reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
        qmax = float((1 << (bits - 1)) - 1)
        qmin = float(-(1 << (bits - 1)))
        sc = yb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        q = torch.round(yb / sc).clamp(qmin, qmax)
        return (q * sc).reshape(orig_shape)

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.method
        if m == "bf16":
            return k, v
        dt = k.dtype
        kf, vf = k.float(), v.float()

        if m == "opquant_k4_q40_v2":
            kh = self._q4_0_blk32(kf @ self.H) @ self.H
            vh = self._opquant_v2_voronoi(vf @ self.H) @ self.H
        elif m == "opquant_k4_lm_blk32_v2":
            kh = self._lloyd_blk32(kf @ self.H, 4) @ self.H
            vh = self._opquant_v2_voronoi(vf @ self.H) @ self.H
        elif m == "opquant_k4_lm_head_v2":
            kh = self._lloyd_max(kf @ self.H, 4) @ self.H
            vh = self._opquant_v2_voronoi(vf @ self.H) @ self.H
        elif m == "sym_k3_lm_head_v3":
            kh = self._lloyd_max(kf @ self.H, 3) @ self.H
            vh = self._lloyd_max(vf @ self.H, 3) @ self.H
        elif m == "sym_k3_blk32_unif":
            kh = self._unif_blk32(kf @ self.H, 3) @ self.H
            vh = self._unif_blk32(vf @ self.H, 3) @ self.H
        elif m == "tq_mse_3.0_blk32":
            Q = self.tq_Q[layer_idx]
            kh = self._lloyd_blk32(kf @ Q.T, 3) @ Q
            vh = self._lloyd_blk32(vf @ Q.T, 3) @ Q
        elif m == "tq_mse_3.5_blk32":
            Q = self.tq_Q[layer_idx]
            rk, rv = kf @ Q.T, vf @ Q.T
            half = rk.shape[-1] // 2
            kh = torch.cat([self._lloyd_blk32(rk[..., :half], 4), self._lloyd_blk32(rk[..., half:], 3)], dim=-1) @ Q
            vh = torch.cat([self._lloyd_blk32(rv[..., :half], 4), self._lloyd_blk32(rv[..., half:], 3)], dim=-1) @ Q
        elif m == "tq_mse_3.0_head":
            Q = self.tq_Q[layer_idx]
            kh = self._lloyd_max(kf @ Q.T, 3) @ Q
            vh = self._lloyd_max(vf @ Q.T, 3) @ Q
        else:
            raise ValueError(f"Unknown method: {m}")
        return kh.to(dt), vh.to(dt)


SPECS = [
    ("bf16", 16.000),
    ("opquant_k4_lm_head_v2", 3.125),
    ("sym_k3_lm_head_v3", 3.125),
    ("tq_mse_3.0_head", 3.125),
    ("opquant_k4_q40_v2", 3.313),
    ("opquant_k4_lm_blk32_v2", 3.313),
    ("sym_k3_blk32_unif", 3.500),
    ("tq_mse_3.0_blk32", 3.500),
    ("tq_mse_3.5_blk32", 4.000),
]


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== BLOCK-32 VS PER-HEAD FAIRNESS ABLATION (Qwen3-4B) STARTED: {datetime.now()} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bq.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # 1. WikiText-103 (8,192 tok)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[:8193]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    ref_lp, wt_res = None, {}
    for method, bpe in SPECS:
        q = Block32FairnessQuantizer(method, hd, nl, device)
        c = bq.QuantizedDynamicCache(q, nl)
        nll, clp = 0.0, []
        for st in range(0, 8192, 512):
            en = min(st + 512, 8192)
            out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st+1:en+1].reshape(-1), reduction="sum").item()
            clp.append(lp.squeeze(0).half().cpu())
            del out, lp
        ppl = math.exp(nll / 8192)
        if method == "bf16":
            ref_lp = clp
            mkl, top1 = 0.0, 1.0
        else:
            ks, ag = 0.0, 0
            for lrh, lhh in zip(ref_lp, clp):
                lr, lh = lrh.to(device=device, dtype=torch.float32), lhh.to(device=device, dtype=torch.float32)
                ks += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
                ag += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
                del lr, lh
            mkl, top1 = ks / 8192, ag / 8192
            del clp
        wt_res[method] = {"packed_bpe": bpe, "ppl": round(ppl, 4), "ppl_delta": round(ppl - wt_res["bf16"]["ppl"], 4) if "bf16" in wt_res else 0.0, "mean_kl": round(mkl, 6), "top1_agree": round(top1, 5)}
        print(f"  {method:26s} ({bpe:5.3f}b) | PPL={ppl:7.4f} | KL={mkl:.5f} | Top1={top1*100:6.2f}%", flush=True)
        del c, q
        torch.cuda.empty_cache()
    del ref_lp

    # 2. GSM8K (100 problems) on the new block-32 baselines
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

    gsm_res = {}
    for method, bpe in [
        ("opquant_k4_lm_blk32_v2", 3.313),
        ("tq_mse_3.0_blk32", 3.500),
        ("tq_mse_3.5_blk32", 4.000),
    ]:
        correct = 0
        for bs in range(0, 100, 20):
            enc = tok(prompts[bs:bs+20], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            q = Block32FairnessQuantizer(method, hd, nl, device)
            c = bq.QuantizedDynamicCache(q, nl)
            out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
            for txt, gold in zip(tok.batch_decode(out[:, in_len:], skip_special_tokens=True), golds[bs:bs+20]):
                pred = bq.extract_gsm8k_number(txt)
                if pred is not None and gold is not None:
                    try:
                        correct += int(abs(float(pred) - float(gold)) < 1e-4)
                    except ValueError:
                        correct += int(pred == gold)
            del enc, out, c, q
            torch.cuda.empty_cache()
        gsm_res[method] = {"packed_bpe": bpe, "correct": correct, "accuracy": round(correct / 100.0, 4)}
        print(f"  [GSM8K] {method:26s} ({bpe:5.3f}b) | Acc={correct}%", flush=True)
    tok.padding_side = orig_pad

    payload = {"model": bq.MODEL_ID, "gpu": torch.cuda.get_device_name(0), "wikitext_8k": wt_res, "gsm8k_100": gsm_res, "wall_min": round((time.time()-t0)/60.0, 2)}
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved block-32 fairness results to {OUT_PATH} in {payload['wall_min']} min", flush=True)


if __name__ == "__main__":
    main()

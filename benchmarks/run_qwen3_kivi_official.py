#!/usr/bin/env python3
"""
Official-Config KIVI-2b Baseline on Qwen3-4B-Instruct-2507 (group_size=32, residual_length=128)
===============================================================================================
Re-runs KIVI-2b on Qwen3-4B with published settings (Liu et al., ICML 2024: group_size=32,
persistent residual_length=128) across WikiText-103 8K, GSM8K (n=100), and Clean RULER 32K
(2 seeds x 3 tasks = 6 queries), replacing the earlier non-standard g=64/R<=64 KIVI run.
"""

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
from transformers.cache_utils import DynamicCache

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "qwen3_4b_kivi_official_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_qwen3_followup as bf
from run_llama31_kivi_official import OfficialKiviCache


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== OFFICIAL KIVI-2b (g=32, R=128) ON QWEN3-4B STARTED: {datetime.now()} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bq.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    nl = model.config.num_hidden_layers
    hd = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # 1. WikiText-103 8K
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[:8193]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    def run_wt(use_kivi: bool):
        c = OfficialKiviCache(nl, 32, 128) if use_kivi else DynamicCache()
        nll, clp = 0.0, []
        for st in range(0, 8192, 512):
            en = min(st + 512, 8192)
            out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1:en + 1].reshape(-1), reduction="sum").item()
            clp.append(lp.squeeze(0).half().cpu())
            del out, lp
        del c
        torch.cuda.empty_cache()
        return math.exp(nll / 8192), clp

    ppl_bf16, ref_lp = run_wt(False)
    ppl_kivi, kivi_lp = run_wt(True)
    ks, ag = 0.0, 0
    for lrh, lhh in zip(ref_lp, kivi_lp):
        lr, lh = lrh.to(device, torch.float32), lhh.to(device, torch.float32)
        ks += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
        ag += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
        del lr, lh
    del ref_lp, kivi_lp
    wt_res = {"bf16_ppl": round(ppl_bf16, 4), "ppl": round(ppl_kivi, 4), "mean_kl": round(ks / 8192, 6), "top1_agree": round(ag / 8192, 5)}
    print(f"  [WikiText 8K] Qwen3-4B KIVI-2b(g=32,R=128) | PPL={wt_res['ppl']:.4f} | KL={wt_res['mean_kl']:.5f} | Top1={wt_res['top1_agree']*100:.2f}%", flush=True)

    # 2. GSM8K (n=100)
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
    correct = 0
    for bs in range(0, 100, 20):
        enc = tok(prompts[bs:bs + 20], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        c = OfficialKiviCache(nl, 32, 128)
        out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
        for txt, gold in zip(tok.batch_decode(out[:, in_len:], skip_special_tokens=True), golds[bs:bs + 20]):
            pred = bq.extract_gsm8k_number(txt)
            if pred is not None and gold is not None:
                try:
                    correct += int(abs(float(pred) - float(gold)) < 1e-4)
                except ValueError:
                    correct += int(pred == gold)
        del enc, out, c
        torch.cuda.empty_cache()
    tok.padding_side = orig_pad
    gsm_res = {"correct": correct, "total": 100, "accuracy": round(correct / 100.0, 4)}
    print(f"  [GSM8K 100] Qwen3-4B KIVI-2b(g=32,R=128) | Acc={correct}%", flush=True)

    # 3. Clean RULER 32K (exact same harness as bench_qwen3_followup.py via cache hook!)
    orig_cache_cls = bq.QuantizedDynamicCache

    def cache_factory(quantizer, num_layers):
        if quantizer.method == "kivi_2b":
            return OfficialKiviCache(num_layers, group_size=32, residual_len=128)
        return orig_cache_cls(quantizer, num_layers)

    bq.QuantizedDynamicCache = cache_factory
    try:
        ruler_out = bf.eval_clean_ruler_32k(model, tok, nl, hd, device, [("kivi_2b", 3.219)])
    finally:
        bq.QuantizedDynamicCache = orig_cache_cls

    payload = {
        "model": bq.MODEL_ID,
        "config": {"bits": 2, "group_size": 32, "residual_length": 128, "packed_bpe_at_8k": 3.219},
        "wikitext_8k": wt_res,
        "gsm8k_100": gsm_res,
        "ruler_32k_clean": ruler_out["kivi_2b"],
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved Qwen3-4B official KIVI-2b results to {OUT_PATH} in {payload['wall_min']} min", flush=True)


if __name__ == "__main__":
    main()

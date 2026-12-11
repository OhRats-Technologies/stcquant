#!/usr/bin/env python3
"""
Axis 3 Experiment: Decoupled Gain-Shape Scale Invariants (s_mse, s_norm, s_ip) on Live LLM KV Keys
==================================================================================================
Tests our Lean-verified scale family s(lambda) = s_mse^(1-lambda) * s_ip^lambda directly inside
live Transformer KV-cache Keys (keeping Values at V2-Voronoi with s_mse, and also checking BF16 Values
to isolate pure Key distortion):
  - Models: Qwen/Qwen3-4B-Instruct-2507 and unsloth/Meta-Llama-3.1-8B-Instruct
  - Key precisions: bK in {2, 3, 4} (FWHT-128 + Lloyd-Max / OPQuant int8 V2 codes)
  - Scale invariants on Keys:
      * raw_rms : standard RMS-scaled codebook
      * s_mse   : <y, c> / ||c||^2  (lambda = 0, exact MSE minimizer)
      * s_norm  : ||y|| / ||c||     (lambda = 1/2, exact norm preservation)
      * s_ip    : ||y||^2 / <y, c>  (lambda = 1, zero-bit unbiased inner product)
  - Metrics: WikiText-103 (8,192 tok PPL + exact KL vs BF16 + Top-1 agree) + GSM8K (100 problems)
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
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"
OUT_PATH = RESULTS_DIR / "axis3_kv_scale_invariants_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq


class Axis3ScaleQuantizer(bq.KVQuantizer):
    """FWHT-128 Key quantizer with selectable gain-shape scale mode: raw_rms, s_mse, s_norm, s_ip."""

    def __init__(self, bK: int, scale_mode: str, v_mode: str, head_dim: int, num_layers: int, device: torch.device):
        super().__init__(f"k{bK}_{scale_mode}_{v_mode}", head_dim, num_layers, device)
        self.bK = bK
        self.scale_mode = scale_mode
        self.v_mode = v_mode

    def _quant_with_scale(self, x_f: torch.Tensor, b: int, mode: str) -> torch.Tensor:
        y = x_f @ self.H
        if b == 2:
            c = self._opquant_v2_voronoi(y)
        else:
            c = self._lloyd_max(y, b)

        if mode == "raw_rms":
            y_hat = c
        else:
            dot_yc = (y * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            y_n2 = (y * y).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            c_n2 = (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            if mode == "s_mse":
                s = dot_yc / c_n2
            elif mode == "s_norm":
                s = torch.sqrt(y_n2 / c_n2)
            elif mode == "s_ip":
                s = y_n2 / dot_yc
            else:
                raise ValueError(f"Unknown scale_mode: {mode}")
            y_hat = c * s
        return y_hat @ self.H

    def quantize_chunk(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        dt = k.dtype
        kh = self._quant_with_scale(k.float(), self.bK, self.scale_mode).to(dt)
        if self.v_mode == "bf16":
            vh = v
        elif self.v_mode == "v2_mse":
            vh = self._quant_with_scale(v.float(), 2, "s_mse").to(dt)
        elif self.v_mode == "v2_rms":
            vh = (self._opquant_v2_voronoi(v.float() @ self.H) @ self.H).to(dt)
        else:
            raise ValueError(f"Unknown v_mode: {self.v_mode}")
        return kh, vh


@torch.no_grad()
def eval_model_axis3(model_id: str, short_name: str, is_llama: bool, device: torch.device):
    print(f"\n================ AXIS 3 LIVE KV SCALE TEST: {model_id} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    # 1. WikiText-103 (8,192 tokens)
    wt_rows = pq.read_table(bq.WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    all_ids = tok.encode(wt_text, add_special_tokens=False)[:8193]
    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)

    # BF16 reference
    ref_cache = bq.QuantizedDynamicCache(bq.KVQuantizer("bf16", head_dim, num_layers, device), num_layers)
    ref_lp = []
    ref_nll = 0.0
    for st in range(0, 8192, 512):
        en = min(st + 512, 8192)
        out = model(input_ids=input_ids[:, st:en], past_key_values=ref_cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        ref_nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
        ref_lp.append(lp.squeeze(0).half().cpu())
        del out, lp
    bf16_ppl = math.exp(ref_nll / 8192)
    del ref_cache
    torch.cuda.empty_cache()
    print(f"  [BF16 ref] PPL={bf16_ppl:.4f}", flush=True)

    wt_results = {"bf16_ppl": round(bf16_ppl, 4), "configs": {}}
    configs = []
    # Pure Key isolation (V=bf16) + realistic OPQuant (V=v2_mse) across bK in {2, 3, 4}
    for v_mode in ("bf16", "v2_mse"):
        for bK in (2, 3, 4):
            for sm in ("raw_rms", "s_mse", "s_norm", "s_ip"):
                configs.append((bK, sm, v_mode))

    for bK, sm, vm in configs:
        tag = f"k{bK}_{sm}_v_{vm}"
        t0 = time.time()
        q = Axis3ScaleQuantizer(bK, sm, vm, head_dim, num_layers, device)
        c = bq.QuantizedDynamicCache(q, num_layers)
        nll, kl_s, ag_s = 0.0, 0.0, 0
        for idx, st in enumerate(range(0, 8192, 512)):
            en = min(st + 512, 8192)
            out = model(input_ids=input_ids[:, st:en], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            nll += F.nll_loss(lp.reshape(-1, lp.shape[-1]), input_ids[:, st + 1 : en + 1].reshape(-1), reduction="sum").item()
            lr = ref_lp[idx].to(device=device, dtype=torch.float32)
            lh = lp.squeeze(0)
            kl_s += (lr.exp() * (lr - lh)).sum(dim=-1).sum().item()
            ag_s += (lr.argmax(dim=-1) == lh.argmax(dim=-1)).sum().item()
            del out, lp, lr, lh
        ppl = math.exp(nll / 8192)
        wt_results["configs"][tag] = {
            "bK": bK, "scale_mode": sm, "v_mode": vm,
            "ppl": round(ppl, 4), "ppl_delta": round(ppl - bf16_ppl, 4),
            "mean_kl": round(kl_s / 8192, 6), "top1_agree": round(ag_s / 8192, 5),
            "wall_s": round(time.time() - t0, 1),
        }
        print(f"  {tag:24s} | PPL={ppl:8.4f} (Δ={ppl-bf16_ppl:+8.4f}) | KL={kl_s/8192:.5f} | Top1={ag_s/8192*100:6.2f}%", flush=True)
        del c, q
        gc.collect()
        torch.cuda.empty_cache()
    del ref_lp

    # 2. GSM8K (100 problems) comparing s_mse vs s_norm vs s_ip at bK=3 and bK=4 (with V=v2_mse)
    print(f"\n--- GSM8K (100 problems, V=v2_mse): {short_name} ---", flush=True)
    rows = pq.read_table(bq.GSM8K_PARQUET).to_pylist()[:100]
    golds = [bq.extract_gsm8k_number(r["answer"]) for r in rows]
    prompts = []
    for r in rows:
        if is_llama:
            msgs = [{"role": "user", "content": f"Solve this math problem step by step. Put your final numeric answer after ####.\n\nQuestion: {r['question']}"}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        else:
            prompts.append(
                "<|im_start|>user\nSolve this math problem step by step. Put your final numeric answer after ####.\n\n"
                f"Question: {r['question']}<|im_end|>\n<|im_start|>assistant\n<think></think>"
            )

    orig_pad = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    batch_size = 10 if is_llama else 20
    gsm_results = {}
    for bK in (3, 4):
        for sm in ("s_mse", "s_norm", "s_ip"):
            tag = f"k{bK}_{sm}_v_v2_mse"
            t0 = time.time()
            correct, tot_tok = 0, 0
            for bs in range(0, 100, batch_size):
                enc = tok(prompts[bs:bs+batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                in_len = enc["input_ids"].shape[1]
                q = Axis3ScaleQuantizer(bK, sm, "v2_mse", head_dim, num_layers, device)
                c = bq.QuantizedDynamicCache(q, num_layers)
                out = model.generate(**enc, past_key_values=c, max_new_tokens=512, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
                gen_ids = out[:, in_len:]
                for idx, (txt, gold) in enumerate(zip(tok.batch_decode(gen_ids, skip_special_tokens=True), golds[bs:bs+batch_size])):
                    pred = bq.extract_gsm8k_number(txt)
                    ok = False
                    if pred is not None and gold is not None:
                        try:
                            ok = abs(float(pred) - float(gold)) < 1e-4
                        except ValueError:
                            ok = pred == gold
                    correct += int(ok)
                    tot_tok += int((gen_ids[idx] != tok.pad_token_id).sum().item())
                del enc, out, c, q
                torch.cuda.empty_cache()
            gsm_results[tag] = {
                "bK": bK, "scale_mode": sm, "correct": correct, "total": 100,
                "accuracy": round(correct / 100.0, 4), "avg_out_tokens": round(tot_tok / 100.0, 1),
                "wall_s": round(time.time() - t0, 1),
            }
            print(f"  {tag:24s} | Acc={correct:5.1f}% ({correct}/100) | avg_tok={tot_tok/100:.1f} | {time.time()-t0:.1f}s", flush=True)

    tok.padding_side = orig_pad
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_id, "wikitext_8k": wt_results, "gsm8k_100": gsm_results}


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== AXIS 3 LIVE KV SCALE SUITE STARTED: {datetime.now()} ===", flush=True)
    payload = {"gpu": torch.cuda.get_device_name(0), "models": {}}

    payload["models"]["qwen3_4b"] = eval_model_axis3("Qwen/Qwen3-4B-Instruct-2507", "qwen3_4b", False, device)
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    payload["models"]["llama31_8b"] = eval_model_axis3("unsloth/Meta-Llama-3.1-8B-Instruct", "llama31_8b", True, device)
    payload["wall_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\n=== AXIS 3 SUITE COMPLETE in {payload['wall_min']} min -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Official-Config KIVI-2b Baseline on Llama-3.1-8B-Instruct (group_size=32, residual_length=128)
=============================================================================================
Implements KIVI's published configuration (Liu et al., ICML 2024):
  - group_size = 32 (per-channel Keys along T in groups of 32; per-token Values along D in groups of 32)
  - residual_length = 128 (ALWAYS retains at least the most recent R = 128 tokens in BF16;
    never flushes the final 128 tokens into 2-bit on chunk/prefill boundaries).
Reuses `bench_llama31_suite.eval_longbench_e` directly so prompt formatting, chunked prefill,
greedy decode, and LongBench-E scoring are byte-for-byte identical to all other baselines.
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
from transformers.cache_utils import DynamicCache, DynamicLayer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "llama31_8b_kivi_official_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_llama31_suite as bl


class OfficialKiviLayer(DynamicLayer):
    def __init__(self, group_size: int = 32, residual_len: int = 128):
        super().__init__()
        self.g = group_size
        self.R = residual_len
        self.q_k = None
        self.q_v = None
        self.res_k = None
        self.res_v = None

    def get_seq_length(self) -> int:
        if not self.is_initialized:
            return 0
        ql = self.q_k.shape[-2] if self.q_k is not None else 0
        rl = self.res_k.shape[-2] if self.res_k is not None else 0
        return ql + rl

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
            self.keys = None
            self.values = None
            self.res_k = key_states
            self.res_v = value_states
        else:
            self.res_k = torch.cat([self.res_k, key_states], dim=-2)
            self.res_v = torch.cat([self.res_v, value_states], dim=-2)

        # Official KIVI rule: ALWAYS keep at least `residual_len` (128) recent tokens in BF16!
        res_len = self.res_k.shape[-2]
        if res_len > self.R:
            excess = res_len - self.R
            n_flush = (excess // self.g) * self.g
            if n_flush > 0:
                dt = key_states.dtype
                k_blk = bq.KVQuantizer._kivi_key_per_channel(self.res_k[:, :, :n_flush, :].float(), 2, self.g).to(dt)
                v_blk = bq.KVQuantizer._kivi_val_per_tok(self.res_v[:, :, :n_flush, :].float(), 2, self.g).to(dt)
                if self.q_k is None:
                    self.q_k = k_blk
                    self.q_v = v_blk
                else:
                    self.q_k = torch.cat([self.q_k, k_blk], dim=-2)
                    self.q_v = torch.cat([self.q_v, v_blk], dim=-2)
                self.res_k = self.res_k[:, :, n_flush:, :]
                self.res_v = self.res_v[:, :, n_flush:, :]

        if self.q_k is None:
            return self.res_k, self.res_v
        return torch.cat([self.q_k, self.res_k], dim=-2), torch.cat([self.q_v, self.res_v], dim=-2)


class OfficialKiviCache(DynamicCache):
    def __init__(self, num_layers: int, group_size: int = 32, residual_len: int = 128):
        super().__init__()
        self.group_size = group_size
        self.residual_len = residual_len
        self.layers = [OfficialKiviLayer(group_size, residual_len) for _ in range(num_layers)]

    def snapshot_cpu(self):
        snap = []
        for lyr in self.layers:
            snap.append((
                lyr.q_k.cpu().clone() if lyr.q_k is not None else None,
                lyr.q_v.cpu().clone() if lyr.q_v is not None else None,
                lyr.res_k.cpu().clone() if lyr.res_k is not None else None,
                lyr.res_v.cpu().clone() if lyr.res_v is not None else None,
            ))
        return snap

    @classmethod
    def from_cpu_snapshot(cls, snap, device, group_size: int = 32, residual_len: int = 128):
        c = cls(len(snap), group_size=group_size, residual_len=residual_len)
        for lyr, (qk, qv, rk, rv) in zip(c.layers, snap):
            lyr.is_initialized = True
            lyr.keys = None
            lyr.values = None
            lyr.q_k = qk.to(device).clone() if qk is not None else None
            lyr.q_v = qv.to(device).clone() if qv is not None else None
            lyr.res_k = rk.to(device).clone() if rk is not None else None
            lyr.res_v = rv.to(device).clone() if rv is not None else None
        return c


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== OFFICIAL KIVI-2b (g=32, R=128) ON LLAMA-3.1-8B STARTED: {datetime.now()} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bl.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bl.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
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
    print(f"  [WikiText 8K] KIVI-2b(g=32,R=128) | PPL={wt_res['ppl']:.4f} | KL={wt_res['mean_kl']:.5f} | Top1={wt_res['top1_agree']*100:.2f}%", flush=True)

    # 2. LongBench-E (n=312, exact same harness as all other methods via OfficialKiviCache hook!)
    orig_cache_cls = bq.QuantizedDynamicCache

    def cache_factory(quantizer, num_layers):
        if quantizer.method == "kivi_2b":
            return OfficialKiviCache(num_layers, group_size=32, residual_len=128)
        return orig_cache_cls(quantizer, num_layers)

    bq.QuantizedDynamicCache = cache_factory
    try:
        gsm_out = bl.eval_gsm8k(model, tok, nl, hd, device, [("kivi_2b", 3.219)], n_problems=100)
        lb_out = bl.eval_longbench_e(model, tok, nl, hd, device, [("kivi_2b", 3.219)], per_bucket=8)
    finally:
        bq.QuantizedDynamicCache = orig_cache_cls

    payload = {
        "model": bl.MODEL_ID,
        "config": {"bits": 2, "group_size": 32, "residual_length": 128, "packed_bpe_at_8k": 3.219},
        "wikitext_8k": wt_res,
        "gsm8k_100": gsm_out["kivi_2b"],
        "longbench_e": lb_out["kivi_2b"],
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved official KIVI-2b results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

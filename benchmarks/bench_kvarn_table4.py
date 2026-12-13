#!/usr/bin/env python3
"""
Exact Table 4 Protocol Benchmark for KVarN 3-bit (3.250 bpc) and 4-bit (4.250 bpc)
on Qwen3-4B-Instruct and Llama-3.1-8B-Instruct (8,192-token WikiText-103 & 4,096-token GSM8K,
all tokens quantized, chunk=512 split into G=128 KVarN tiles).
Writes: benchmarks/results/kvarn_table4_3090.json
"""
from __future__ import annotations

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
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_kvarn_vs_stcquant import quantize_tile_kivi_family
from stcquant.conformal import center_keys_prefix

dev = torch.device("cuda:0")
QWEN3_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
LLAMA31_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct"
WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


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


class KVarNTable4Layer(DynamicLayer):
    def __init__(self, bits: int, center_keys: bool = False, group_size: int = 128):
        super().__init__()
        self.bits = bits
        self.center_keys = center_keys
        self.group_size = group_size
        self.c_k = None
        self.q_k = None
        self.q_v = None

    def get_seq_length(self, *a, **kw):
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def _quant_tiles(self, x: torch.Tensor, kind: str) -> torch.Tensor:
        B, H, T, D = x.shape
        out_chunks = []
        for s in range(0, T, self.group_size):
            blk = x[:, :, s : s + self.group_size, :]
            out_chunks.append(quantize_tile_kivi_family(blk, kind, self.bits, use_hadamard=True, use_varn=True, varn_iters=8))
        return torch.cat(out_chunks, dim=-2)

    def update(self, key_states, value_states, *a, **kw):
        kf, vf = key_states.float(), value_states.float()
        if self.center_keys:
            if self.c_k is None:
                kc, self.c_k = center_keys_prefix(kf, skip_sinks=4, window=256)
            else:
                kc = kf - self.c_k
            kq = (self._quant_tiles(kc, "k") + self.c_k).to(key_states.dtype)
        else:
            kq = self._quant_tiles(kf, "k").to(key_states.dtype)
        vq = self._quant_tiles(vf, "v").to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


@torch.no_grad()
def main() -> None:
    t0 = time.perf_counter()
    results = {"timestamp": datetime.now().isoformat(), "gpu": torch.cuda.get_device_name(0), "models": {}}

    for mname, mid in [("Qwen3-4B", QWEN3_MODEL_ID), ("Llama-3.1-8B", LLAMA31_MODEL_ID)]:
        print(f"\n=== [{mname}] Exact Table 4 Protocol (all tokens quantized, G=128) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
        nl = int(model.config.num_hidden_layers)

        wt_ids = torch.tensor([load_wikitext_tokens(tok, 0, 8192)], dtype=torch.long, device=dev)
        gsm = pq.read_table(GSM8K_PARQUET).to_pylist()
        gsm_ids = torch.tensor([tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm), add_special_tokens=False)[:4097]], dtype=torch.long, device=dev)

        bf16_wt, ref_wt = get_ref_lp(model, wt_ids)
        bf16_gsm, ref_gsm = get_ref_lp(model, gsm_ids)
        print(f"  BF16 reference: WT8K PPL={bf16_wt:.4f}, GSM4K PPL={bf16_gsm:.4f}", flush=True)

        evals = {}
        specs = [
            ("kvarn_3b", 3, 3.250, False),
            ("kvarn_4b", 4, 4.250, False),
        ]
        if mname == "Qwen3-4B":
            specs.extend([
                ("kvarn_3b_centered", 3, 3.250, True),
                ("kvarn_4b_centered", 4, 4.250, True),
            ])

        for name, bits, bpe, ck in specs:
            def mk_cache(bits=bits, ck=ck):
                c = DynamicCache()
                c.layers = [KVarNTable4Layer(bits=bits, center_keys=ck, group_size=128) for _ in range(nl)]
                return c

            rw = eval_kl(model, wt_ids, ref_wt, mk_cache)
            rg = eval_kl(model, gsm_ids, ref_gsm, mk_cache)
            evals[name] = {
                "packed_bpe": bpe,
                "wt8k_kl": rw["mean_kl"],
                "wt8k_ppl": rw["ppl"],
                "wt8k_top1": rw["top1_agree"],
                "gsm4k_kl": rg["mean_kl"],
                "gsm4k_ppl": rg["ppl"],
                "gsm4k_top1": rg["top1_agree"],
            }
            print(
                f"  {name:20s} ({bpe:.3f}b) | WT8K KL={rw['mean_kl']:.5f} PPL={rw['ppl']:.3f} | "
                f"GSM4K KL={rg['mean_kl']:.5f} PPL={rg['ppl']:.3f}",
                flush=True,
            )

        results["models"][mname] = {"bf16_wt_ppl": bf16_wt, "bf16_gsm_ppl": bf16_gsm, "evals": evals}
        del model, wt_ids, gsm_ids, ref_wt, ref_gsm
        gc.collect()
        torch.cuda.empty_cache()

    results["wall_s"] = round(time.perf_counter() - t0, 1)
    out_p = RES_DIR / "kvarn_table4_3090.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_p} in {results['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()

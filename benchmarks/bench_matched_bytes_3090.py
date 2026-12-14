#!/usr/bin/env python3
"""Exact matched-byte GPU benchmark of deployed STCQuant2SymCodec on RTX 3090.

Tests three zero-overflow fixed-slot operating points with coset-preserving M_cap
and tight W_max = floor((exact_max_bits + ov) / 16):
  1. 36 B/vec (2.250 b/coord, 7.11x vs FP16, R=1.75, m_cap=5) -- exact byte match to KVarN 2b (36 B/vec)
  2. 40 B/vec (2.500 b/coord, 6.40x vs FP16, R=2.00, m_cap=6) -- full R=2.0 ball (-8 B vs prior 48 B/vec)
  3. 48 B/vec (3.000 b/coord, 5.33x vs FP16, R=2.40, m_cap=8) -- strictly smaller than KVarN 3b (52 B/vec)

Measures exact packed bytes, Gaussian NMSE, 128-token encode latency, 4K-32K GQA-4
FlashDecode vs native FP16 SDPA, and real Qwen3-4B 8K WikiText-103 KL divergence.
"""

from __future__ import annotations

import gc
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_unified_exact_stcquant import (
    QWEN3_MODEL_ID,
    WIKITEXT_PARQUET,
    UnifiedExactPseudoDecodeLayer,
    bench_ms,
)
from stcquant.fused_attention import STCQuant2SymCodec

OUT_JSON = ROOT / "benchmarks" / "results" / "matched_bytes_stcquant_3090.json"

CONFIGS = [
    {"name": "stcquant_36B_2.25bpe", "rate_bpe": 1.75, "m_cap": 5},
    {"name": "stcquant_40B_2.50bpe", "rate_bpe": 2.00, "m_cap": 6},
    {"name": "stcquant_48B_3.00bpe", "rate_bpe": 2.40, "m_cap": 8},
]


@torch.no_grad()
def main() -> None:
    dev = torch.device("cuda")
    D = 128
    g = torch.Generator(device=dev).manual_seed(42)
    Y_val = torch.randn((16384, D), generator=g, device=dev)
    Y_enc = Y_val[:2048].contiguous()

    results: dict = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "D": D,
        "points": {},
    }

    # 1. Measure systems & Gaussian NMSE for all 3 exact-byte operating points
    codecs: dict[str, STCQuant2SymCodec] = {}
    for cfg in CONFIGS:
        name = cfg["name"]
        codec = STCQuant2SymCodec(D=D, rate_bpe=cfg["rate_bpe"], nu=4, m_cap=cfg["m_cap"], device="cuda")
        codecs[name] = codec

        tiles, scales, st = codec.encode_rotated_fast(Y_val, antipodal=True, return_stats=True)
        Y_hat = codec.decode_to_float(tiles, scales, Y_val.shape[0])
        nmse = float(((Y_val - Y_hat).pow(2).sum(-1) / Y_val.pow(2).sum(-1)).mean().item())

        enc_ap_ms = bench_ms(lambda: codec.encode_rotated_fast(Y_enc, antipodal=True), warmup=10, reps=50)
        enc_1s_ms = bench_ms(lambda: codec.encode_rotated_fast(Y_enc, antipodal=False), warmup=10, reps=50)

        # GQA-4 FlashDecode at 16K and 32K (H_kv=8, G_rep=4, FP16)
        H_kv, G_rep = 8, 4
        gqa = {}
        for ctx_k in [16, 32]:
            T = ctx_k * 1024
            kt_s, ks_s = codec.encode_rotated_fast(torch.randn((H_kv * 256, D), generator=g, device=dev), antipodal=True)
            vt_s, vs_s = codec.encode_rotated_fast(torch.randn((H_kv * 256, D), generator=g, device=dev), antipodal=True)
            rep = T // 256
            kt = kt_s.repeat(rep, 1, 1).contiguous()
            ks = ks_s.repeat(rep).contiguous()
            vt = vt_s.repeat(rep, 1, 1).contiguous()
            vs = vs_s.repeat(rep).contiguous()
            Q_g = torch.randn((H_kv, G_rep, D), generator=g, device=dev, dtype=torch.float16)
            K_fp16 = torch.randn((1, H_kv * G_rep, T, D), generator=g, device=dev, dtype=torch.float16)
            V_fp16 = torch.randn((1, H_kv * G_rep, T, D), generator=g, device=dev, dtype=torch.float16)
            Q_fp16 = Q_g.view(1, H_kv * G_rep, 1, D)

            t_sdpa_us = bench_ms(lambda: F.scaled_dot_product_attention(Q_fp16, K_fp16, V_fp16), warmup=10, reps=40) * 1000.0
            t_dec_us = bench_ms(lambda: codec.fused_gqa_decode_warptiled(Q_g, kt, ks, vt, vs, T, out_dtype=torch.float16), warmup=10, reps=40) * 1000.0
            gqa[f"{ctx_k}k"] = {
                "fp16_sdpa_us": round(t_sdpa_us, 1),
                "stcquant_us": round(t_dec_us, 1),
                "speedup_vs_fp16": round(t_sdpa_us / t_dec_us, 3),
            }
            del kt, ks, vt, vs, K_fp16, V_fp16
        torch.cuda.empty_cache()

        results["points"][name] = {
            "rate_bpe_codebook": cfg["rate_bpe"],
            "m_cap": cfg["m_cap"],
            "K_max": codec.K_max,
            "slot_u16": codec.slot_u16,
            "bytes_per_vec": codec.bytes_per_vec,
            "packed_bpe": round(codec.bytes_per_vec * 8.0 / D, 4),
            "compression_vs_fp16": round(256.0 / codec.bytes_per_vec, 3),
            "gaussian_nmse": round(nmse, 6),
            "pass1_feas_pct": round(st["pass1_feas_pct"], 2),
            "all_feasible": st["all_feasible"],
            "encode_128tok_ms": {
                "antipodal": round(enc_ap_ms, 4),
                "single_sign": round(enc_1s_ms, 4),
            },
            "gqa4_flashdecode": gqa,
        }
        print(
            f"[{name}] {codec.bytes_per_vec} B/vec ({codec.bytes_per_vec*8/D:.3f} bpe, {256/codec.bytes_per_vec:.2f}x) | "
            f"NMSE={nmse:.5f} | enc={enc_ap_ms:.3f} ms | "
            f"32K dec={gqa['32k']['stcquant_us']:.1f} us ({gqa['32k']['speedup_vs_fp16']:.2f}x FP16)",
            flush=True,
        )

    # 2. Real Qwen3-4B 8K WikiText-103 KL & PPL (exact kvarn_S128_R128 protocol!)
    print("\nLoading Qwen3-4B-Instruct for 8K WikiText-103 KL & PPL...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN3_MODEL_ID, local_files_only=True)
    wt_rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    T_max = 8192
    ids = tok.encode(wt_text, add_special_tokens=False)[: T_max + 1]
    seq = torch.tensor([ids], dtype=torch.long, device=dev)

    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_MODEL_ID, dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    ).to(dev).eval()
    n_layers = int(model.config.num_hidden_layers)

    ref_lps = []
    bf_nll = []
    bf_cache = DynamicCache()
    for s in range(0, T_max, 128):
        out = model(seq[:, s : s + 128], past_key_values=bf_cache, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        ref_lps.append(lp.cpu())
        tgt = seq[:, s + 1 : s + 129]
        nll = F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), reduction="mean")
        bf_nll.append(float(nll.item()))
    results["qwen3_4b_wt8k_bf16_ppl"] = round(float(np.exp(np.mean(bf_nll))), 4)
    del bf_cache
    torch.cuda.empty_cache()

    for cfg in CONFIGS:
        name = cfg["name"]
        codec = codecs[name]
        c = DynamicCache()
        c.layers = [UnifiedExactPseudoDecodeLayer(i, codec, antipodal=True, s_sinks=128, r_res=128) for i in range(n_layers)]
        chunk_kls = []
        chunk_nlls = []
        for idx, s in enumerate(range(0, T_max, 128)):
            out = model(seq[:, s : s + 128], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            rlp = ref_lps[idx].to(dev)
            ckl = float((rlp.exp() * (rlp - lp)).sum(dim=-1).mean().item())
            chunk_kls.append(ckl)
            tgt = seq[:, s + 1 : s + 129]
            nll = F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), reduction="mean")
            chunk_nlls.append(float(nll.item()))
        kl_mean = float(np.mean(chunk_kls))
        ppl = float(np.exp(np.mean(chunk_nlls)))
        results["points"][name]["qwen3_4b_wt8k"] = {
            "kl": round(kl_mean, 6),
            "ppl": round(ppl, 4),
        }
        print(f"  [{name}] Qwen3-4B WT8K: KL={kl_mean:.5f}, PPL={ppl:.4f} (BF16={results['qwen3_4b_wt8k_bf16_ppl']:.4f})", flush=True)
        del c
        gc.collect()
        torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()

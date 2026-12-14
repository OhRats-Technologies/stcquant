#!/usr/bin/env python3
"""
Unified Exact Spherical C* Benchmark Suite (RTX 3090)
=====================================================
Measures all four axes of the Unified Exact STCQuant codec
(`STCQuant2SymCodec(D=128, rate_bpe=2.0, nu=4)` with Dual-Seam Optimal Boundary-Pinned
1-Pass Analytic-Radius Viterbi + Safeguarded Energy-Ratio Retry + Warp-Tiled 2-Symbol
Gibbs-rANS + K=8 Zero-Materialization GQA FlashDecode):

  1. Exact Gaussian 2-bit NMSE & Mathematical Invariants (100% ball feasibility, s*(inf) bias).
  2. Online 128-Token Encode Latency (2,048 vecs = 1 Qwen3-4B layer K+V) vs KVarN 8-iter RTN.
  3. End-to-End 4K..32K GQA-4 FlashDecode Latency vs Native FP16 SDPA.
  4. Real 16K Qwen3-4B-Instruct WikiText-103 KL Drift Curve (exact E3 protocol: S=128, R=128, chunk=128),
     passing through the actual compressed 48 B/vec warp-tiled 2-symbol Gibbs-rANS tiles.

Writes: benchmarks/results/unified_stcquant_3090.json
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
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from stcquant import (
    STCQuant2SymCodec,
    apply_inverse_transform,
    apply_transform,
    center_keys_prefix,
    make_rht_signs,
)
from bench_kvarn_vs_stcquant import (
    QWEN3_MODEL_ID,
    WIKITEXT_PARQUET,
    asymmetric_rtn,
    varn_balance_tiles,
)

dev = torch.device("cuda:0")


def bench_ms(fn, warmup: int = 10, reps: int = 40) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=reps, return_mode="median"))


class UnifiedExactPseudoDecodeLayer(DynamicLayer):
    """Exact E3 protocol layer (S=128 sinks, R=128 residual, 128-tok quantized blocks) using actual 48 B/vec tiles."""

    def __init__(self, layer_idx: int, codec: STCQuant2SymCodec, *, antipodal: bool = True, s_sinks: int = 128, r_res: int = 128):
        super().__init__()
        self.layer_idx = layer_idx
        self.codec = codec
        self.antipodal = antipodal
        self.s_sinks = s_sinks
        self.r_res = r_res
        self.k_sinks = self.v_sinks = None
        self.k_quant = self.v_quant = None
        self.k_res = self.v_res = None
        self.c_k = None
        self._signs = None
        self._seq_len = 0

    def get_seq_length(self, *a, **kw):
        return self._seq_len

    def _quant_block(self, kb: torch.Tensor, vb: torch.Tensor):
        B, H, T, D = kb.shape
        kf, vf = kb.float(), vb.float()
        if self._signs is None:
            self._signs = make_rht_signs(D, seed=2026 + 31 * self.layer_idx, device=kb.device)
        if self.c_k is None:
            kc, self.c_k = center_keys_prefix(kf, skip_sinks=4 if self.s_sinks == 0 else 0, window=256)
        else:
            kc = kf - self.c_k

        yk = apply_transform(kc, signs=self._signs).reshape(-1, D)
        yv = apply_transform(vf, signs=self._signs).reshape(-1, D)
        kt, ks = self.codec.encode_rotated_fast(yk, antipodal=self.antipodal, mu=0.0)
        vt, vs = self.codec.encode_rotated_fast(yv, antipodal=self.antipodal, mu=0.0)
        kq = apply_inverse_transform(self.codec.decode_to_float(kt, ks, yk.shape[0]).reshape_as(kf), signs=self._signs) + self.c_k
        vq = apply_inverse_transform(self.codec.decode_to_float(vt, vs, yv.shape[0]).reshape_as(vf), signs=self._signs)
        return kq.to(kb.dtype), vq.to(vb.dtype)

    def update(self, key_states, value_states, *a, **kw):
        self._seq_len += int(key_states.shape[-2])
        rk, rv = key_states, value_states
        hs = 0 if self.k_sinks is None else int(self.k_sinks.shape[-2])
        if hs < self.s_sinks:
            take = min(self.s_sinks - hs, int(rk.shape[-2]))
            self.k_sinks = rk[:, :, :take, :] if self.k_sinks is None else torch.cat([self.k_sinks, rk[:, :, :take, :]], dim=-2)
            self.v_sinks = rv[:, :, :take, :] if self.v_sinks is None else torch.cat([self.v_sinks, rv[:, :, :take, :]], dim=-2)
            rk, rv = rk[:, :, take:, :], rv[:, :, take:, :]
        if rk.shape[-2] > 0:
            self.k_res = rk if self.k_res is None else torch.cat([self.k_res, rk], dim=-2)
            self.v_res = rv if self.v_res is None else torch.cat([self.v_res, rv], dim=-2)
        while self.k_res is not None and int(self.k_res.shape[-2]) >= self.r_res + 128:
            kq, vq = self._quant_block(self.k_res[:, :, :128, :], self.v_res[:, :, :128, :])
            self.k_quant = kq if self.k_quant is None else torch.cat([self.k_quant, kq], dim=-2)
            self.v_quant = vq if self.v_quant is None else torch.cat([self.v_quant, vq], dim=-2)
            if int(self.k_res.shape[-2]) == 128:
                self.k_res = self.v_res = None
            else:
                self.k_res = self.k_res[:, :, 128:, :]
                self.v_res = self.v_res[:, :, 128:, :]
        ks = [t for t in (self.k_sinks, self.k_quant, self.k_res) if t is not None]
        vs = [t for t in (self.v_sinks, self.v_quant, self.v_res) if t is not None]
        kf = ks[0] if len(ks) == 1 else torch.cat(ks, dim=-2)
        vf = vs[0] if len(vs) == 1 else torch.cat(vs, dim=-2)
        if not self.is_initialized:
            self.lazy_initialization(kf, vf)
            self.keys = self.values = None
        return kf, vf


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    D = 128
    codec = STCQuant2SymCodec(D=D, rate_bpe=2.0, nu=4, q_bits=11, device="cuda")
    g = torch.Generator(device=dev).manual_seed(2026)

    # 1. Gaussian 2-bit NMSE & Mathematical Invariants
    Y_eval = torch.randn((4096, D), generator=g, device=dev)
    tiles_ap, scales_ap, st_ap = codec.encode_rotated_fast(Y_eval, antipodal=True, mu=0.0, return_stats=True)
    Y_hat_ap = codec.decode_to_float(tiles_ap, scales_ap, Y_eval.shape[0])
    nmse_ap = float(((Y_eval - Y_hat_ap).pow(2).sum(-1) / Y_eval.pow(2).sum(-1)).mean().item())

    tiles_1s, scales_1s, st_1s = codec.encode_rotated_fast(Y_eval, antipodal=False, mu=0.0, return_stats=True)
    Y_hat_1s = codec.decode_to_float(tiles_1s, scales_1s, Y_eval.shape[0])
    nmse_1s = float(((Y_eval - Y_hat_1s).pow(2).sum(-1) / Y_eval.pow(2).sum(-1)).mean().item())

    # 2. Online 128-Token Encode Latency (2,048 vecs = 1 Qwen3-4B layer K+V)
    Y_128 = torch.randn((2048, D), generator=g, device=dev)
    Y_tiles = Y_128.view(16, 128, 128)

    def kvarn_enc():
        x_b, s_r, s_c = varn_balance_tiles(Y_tiles, iters=8)
        return asymmetric_rtn(x_b, bits=2, dim=-2)

    t_kvarn_ms = bench_ms(kvarn_enc, warmup=5, reps=25)
    t_uni_ap_ms = bench_ms(lambda: codec.encode_rotated_fast(Y_128, antipodal=True), warmup=10, reps=40)
    t_uni_1s_ms = bench_ms(lambda: codec.encode_rotated_fast(Y_128, antipodal=False), warmup=10, reps=40)

    print(
        f"[1-2] Gaussian NMSE: antipodal={nmse_ap:.5f} ({nmse_ap/0.0625:.4f}x Shannon, pass1={st_ap['pass1_feas_pct']:.2f}%) | "
        f"1-sign={nmse_1s:.5f} ({nmse_1s/0.0625:.4f}x Shannon)",
        flush=True,
    )
    print(
        f"[1-2] 128-tok Encode (2048 vecs): KVarN={t_kvarn_ms:.3f}ms | "
        f"Unified-ap={t_uni_ap_ms:.3f}ms ({t_kvarn_ms/t_uni_ap_ms:.2f}x) | "
        f"Unified-1s={t_uni_1s_ms:.3f}ms ({t_kvarn_ms/t_uni_1s_ms:.2f}x)",
        flush=True,
    )

    # 3. End-to-End 4K..32K GQA-4 FlashDecode (H_kv=8, H_q=32, D=128, FP16)
    H_kv, G_rep = 8, 4
    gqa_res = {}
    for ctx_k in [4, 8, 16, 32]:
        T = ctx_k * 1024
        # Build 256-token tile and repeat to T tokens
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
        t_uni_us = bench_ms(lambda: codec.fused_gqa_decode_warptiled(Q_g, kt, ks, vt, vs, T, out_dtype=torch.float16), warmup=10, reps=40) * 1000.0
        gqa_res[f"{ctx_k}k"] = {
            "fp16_sdpa_us": round(t_sdpa_us, 1),
            "unified_warptiled_us": round(t_uni_us, 1),
            "speedup_vs_fp16": round(t_sdpa_us / t_uni_us, 3),
        }
        print(f"[3] GQA-4 {ctx_k:2d}K: FP16 SDPA={t_sdpa_us:6.1f} us | Unified Exact C*={t_uni_us:6.1f} us ({t_sdpa_us/t_uni_us:.2f}x)", flush=True)
        del kt, ks, vt, vs, K_fp16, V_fp16
    torch.cuda.empty_cache()

    # 4. Real 16K Qwen3-4B-Instruct WikiText-103 KL Drift Curve (exact E3 protocol)
    print("\n[4] Loading Qwen3-4B-Instruct for 16K WikiText-103 KL drift evaluation...", flush=True)
    tok = AutoTokenizer.from_pretrained(QWEN3_MODEL_ID, local_files_only=True)
    wt_rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    wt_text = "\n\n".join(r["text"] for r in wt_rows if r["text"].strip())
    T_max = 16384
    ids = tok.encode(wt_text, add_special_tokens=False)[: T_max + 1]
    seq = torch.tensor([ids], dtype=torch.long, device=dev)

    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_MODEL_ID, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(dev).eval()
    n_layers = int(model.config.num_hidden_layers)

    ref_lps = []
    bf_cache = DynamicCache()
    for s in range(0, T_max, 128):
        out = model(seq[:, s : s + 128], past_key_values=bf_cache, use_cache=True)
        ref_lps.append(F.log_softmax(out.logits.float(), dim=-1).cpu())
    del bf_cache
    torch.cuda.empty_cache()

    checkpoints = [1024, 2048, 4096, 8192, 12288, 16384]
    c = DynamicCache()
    c.layers = [UnifiedExactPseudoDecodeLayer(i, codec, antipodal=True, s_sinks=128, r_res=128) for i in range(n_layers)]
    chunk_kls = []
    for idx, s in enumerate(range(0, T_max, 128)):
        out = model(seq[:, s : s + 128], past_key_values=c, use_cache=True)
        lp = F.log_softmax(out.logits.float(), dim=-1)
        rlp = ref_lps[idx].to(dev)
        ckl = float((rlp.exp() * (rlp - lp)).sum(dim=-1).mean().item())
        chunk_kls.append(ckl)
    del c, ref_lps, model
    gc.collect()
    torch.cuda.empty_cache()

    cp_stats = {}
    for cp in checkpoints:
        n_ch = cp // 128
        cp_stats[str(cp)] = {
            "cum_kl": round(float(np.mean(chunk_kls[:n_ch])), 6),
            "window_1k_kl": round(float(np.mean(chunk_kls[max(0, n_ch - 8) : n_ch])), 6),
        }
    print(
        f"[4] Unified Exact C* 16K Qwen3-4B KL: "
        f"1K={cp_stats['1024']['window_1k_kl']:.5f} | 4K={cp_stats['4096']['window_1k_kl']:.5f} | "
        f"8K={cp_stats['8192']['window_1k_kl']:.5f} | 16K={cp_stats['16384']['window_1k_kl']:.5f} "
        f"(cum16K={cp_stats['16384']['cum_kl']:.5f})",
        flush=True,
    )

    out_json = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "codec": "STCQuant2SymCodec(D=128, rate_bpe=2.0, nu=4, Dual-Seam Boundary-Pinned)",
        "bytes_per_vec": codec.bytes_per_vec,
        "analytic_gamma1": round(codec.analytic_gamma1(), 6),
        "gaussian_2b": {
            "antipodal_nmse": round(nmse_ap, 6),
            "antipodal_shannon_ratio": round(nmse_ap / 0.0625, 4),
            "antipodal_pass1_feas_pct": round(st_ap["pass1_feas_pct"], 2),
            "antipodal_mean_k_ratio": round(st_ap["mean_k_ratio"], 4),
            "antipodal_all_feasible": st_ap["all_feasible"],
            "single_sign_nmse": round(nmse_1s, 6),
            "single_sign_shannon_ratio": round(nmse_1s / 0.0625, 4),
            "single_sign_pass1_feas_pct": round(st_1s["pass1_feas_pct"], 2),
            "single_sign_all_feasible": st_1s["all_feasible"],
        },
        "encode_128tok_ms": {
            "kvarn_8iter_rtn_ms": round(t_kvarn_ms, 3),
            "unified_exact_antipodal_ms": round(t_uni_ap_ms, 3),
            "unified_exact_1sign_ms": round(t_uni_1s_ms, 3),
            "speedup_antipodal_vs_kvarn": round(t_kvarn_ms / t_uni_ap_ms, 2),
            "speedup_1sign_vs_kvarn": round(t_kvarn_ms / t_uni_1s_ms, 2),
        },
        "gqa4_flashdecode": gqa_res,
        "qwen3_16k_kl": {
            "model": QWEN3_MODEL_ID,
            "layout": "S=128, R=128, chunk=128",
            "chunk_kls": [round(x, 6) for x in chunk_kls],
            "checkpoints": cp_stats,
        },
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p = RES_DIR / "unified_stcquant_3090.json"
    p.write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {p} ({out_json['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()

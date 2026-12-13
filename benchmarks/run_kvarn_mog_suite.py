#!/usr/bin/env python3
"""
Master KVarN-Comparison Experiment Suite on Idle RTX 3090
Writes 4 clean JSON artifacts to benchmarks/results/:
  E1: flashdecode_vs_kvarn_3090.json          (~1.5 min)
  E2: kvarn_fig1b_norm_hist_3090.json         (~2.0 min)
  E3: kvarn_fig5_accum_3090.json              (~5.0 min)
  E4: kvarn_table4_line_retrieval_3090.json   (~6.0 min)
"""
from __future__ import annotations

import gc
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from stcquant import (
    GibbsRANSCodec,
    SSTCQQuantizer,
    STCQuant2SymCodec,
    STCQuantTurboCodec,
    apply_inverse_transform,
    apply_transform,
    center_keys_prefix,
    find_kmax_for_rate,
    make_rht_signs,
)
from bench_kvarn_vs_stcquant import (
    QWEN3_MODEL_ID,
    WIKITEXT_PARQUET,
    quantize_tile_kivi_family,
    varn_balance_tiles,
    asymmetric_rtn,
)

dev = torch.device("cuda:0")



def _call_kivi_family(x_4d: torch.Tensor, method_name: str, kind: str) -> torch.Tensor:
    if method_name == "kivi_2b":
        return quantize_tile_kivi_family(x_4d, kind, 2, use_hadamard=False, use_varn=False)
    elif method_name == "quarot_2b":
        return quantize_tile_kivi_family(x_4d, kind, 2, use_hadamard=True, use_varn=False)
    elif method_name == "kvarn_2b":
        return quantize_tile_kivi_family(x_4d, kind, 2, use_hadamard=True, use_varn=True, varn_iters=8)
    raise ValueError(f"Unknown KIVI-family method: {method_name}")

@triton.jit
def kvarn_2b_dequant_fp16_kernel(Q2_ptr, SC_ptr, SR_ptr, ZP_ptr, OUT_ptr, N_vecs, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = row < N_vecs
    tile = row >> 7
    sr = tl.load(SR_ptr + row, mask=rmask, other=1.0).to(tl.float32)[:, None]
    c16 = tl.arange(0, 16)
    shifts = (c16 * 2).to(tl.int32)[None, :]
    for w in range(8):
        word = tl.load(Q2_ptr + w * N_vecs + row, mask=rmask, other=0)[:, None]
        q2 = ((word >> shifts) & 3).to(tl.float32)
        col = w * 16 + c16
        sc = tl.load(SC_ptr + tile[:, None] * 128 + col[None, :], mask=rmask[:, None], other=1.0).to(tl.float32)
        zp = tl.load(ZP_ptr + tile[:, None] * 128 + col[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        tl.store(OUT_ptr + row[:, None] * 128 + col[None, :], ((q2 * sc + zp) * sr).to(tl.float16), mask=rmask[:, None])


def bench_us(fn, warmup: int = 25, reps: int = 100) -> float:
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=reps, return_mode="median") * 1000.0)


# ==============================================================================
# E1: Idle-GPU Systems Latency Suite (Encode + 4K..32K GQA-4 FlashDecode)
# ==============================================================================
@torch.no_grad()
def run_e1_flashdecode() -> None:
    t0 = time.perf_counter()
    print("\n=== [E1] Starting Idle-GPU FlashDecode & Encode Systems Benchmark ===", flush=True)
    aw = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    for _ in range(25):
        aw = aw @ aw
    torch.cuda.synchronize()
    del aw

    D = 128
    K_max, _ = find_kmax_for_rate(D, 2.0)
    g = torch.Generator(device=dev).manual_seed(2026)

    # 1. Online 128-token encode latency (2,048 vecs = 16 tiles of 128x128 = 1 Qwen3-4B layer K+V)
    Y_128 = torch.randn((2048, D), generator=g, device=dev)
    Y_tiles = Y_128.view(16, 128, 128)
    turbo4 = STCQuantTurboCodec(D=D, nu=4, device="cuda")
    codec1 = GibbsRANSCodec.fast_kv(D=D, K_max=K_max, nu=6, device="cuda")
    codec2 = STCQuant2SymCodec(D=D, rate_bpe=2.0, nu=6, q_bits=11, device="cuda")
    turbo6 = STCQuantTurboCodec(D=D, nu=6, device="cuda")
    q_s64 = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)

    def kvarn_enc():
        x_b, s_r, s_c = varn_balance_tiles(Y_tiles, iters=8)
        return asymmetric_rtn(x_b, bits=2, dim=-2)

    t_kv_enc = bench_us(kvarn_enc, 5, 25) / 1000.0
    t_tu_1s = bench_us(lambda: turbo4.encode_rotated(Y_128, antipodal=False), 5, 25) / 1000.0
    t_tu_ap = bench_us(lambda: turbo4.encode_rotated(Y_128, antipodal=True), 5, 25) / 1000.0

    def exact_enc():
        u_tb, sgn = q_s64._encode_ball_with_sign_certified(Y_128, K_max, tol_delta=0.02, gap_tol=0.02)
        m = ((u_tb.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
        return codec2.pack_magnitudes(m)

    t_ex_enc = bench_us(exact_enc, 2, 8) / 1000.0
    enc_out = {
        "kvarn_8iter_rtn_ms": round(t_kv_enc, 3),
        "stcquant_turbo_S16_1sign_ms": round(t_tu_1s, 3),
        "stcquant_turbo_S16_antipodal_ms": round(t_tu_ap, 3),
        "stcquant_exact_S64_cert_ms": round(t_ex_enc, 3),
        "turbo_1sign_vs_kvarn_speedup": round(t_kv_enc / t_tu_1s, 2),
        "turbo_antipodal_vs_kvarn_speedup": round(t_kv_enc / t_tu_ap, 2),
    }
    print(f"  Encode (2048 vecs): KVarN={t_kv_enc:.3f}ms | Turbo-1s={t_tu_1s:.3f}ms ({t_kv_enc/t_tu_1s:.2f}x) | Turbo-ap={t_tu_ap:.3f}ms ({t_kv_enc/t_tu_ap:.2f}x) | Exact-cert={t_ex_enc:.3f}ms", flush=True)

    # 2. End-to-End GQA-4 FlashDecode across 4K, 8K, 16K, 32K (H_kv=8, H_q=32, D=128, FP16)
    H_s, T_s = 8, 256
    N_s = H_s * T_s
    Xk = torch.randn((N_s, D), generator=g, device=dev)
    Xv = torch.randn((N_s, D), generator=g, device=dev)
    uk, sk = q_s64._encode_ball_with_sign_certified(Xk, K_max, tol_delta=0.02, gap_tol=0.01)
    uv, sv = q_s64._encode_ball_with_sign_certified(Xv, K_max, tol_delta=0.02, gap_tol=0.01)
    mk = ((uk.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
    mv = ((uv.abs() * 2.0 - 1.0) * 0.5).round().to(torch.int16)
    sck = (torch.randn((N_s,), generator=g, device=dev).abs().clamp(min=0.1) * sk.float()).half()
    scv = (torch.randn((N_s,), generator=g, device=dev).abs().clamp(min=0.1) * sv.float()).half()

    k_sl1 = codec1.encode_gpu_soa(mk)
    v_sl1 = codec1.encode_gpu_soa(mv)
    k_t2 = codec2.pack_magnitudes(mk)
    v_t2 = codec2.pack_magnitudes(mv)
    km_t, ksc_t, ks0_t = turbo6.encode_rotated(Xk, antipodal=False)
    vm_t, vsc_t, vs0_t = turbo6.encode_rotated(Xv, antipodal=False)

    gqa_out = {}
    for ctx_k in [4, 8, 16, 32]:
        H, T = 8, ctx_k * 1024
        N = H * T
        rep = N // N_s
        ksl1 = k_sl1.repeat(1, rep).contiguous()
        vsl1 = v_sl1.repeat(1, rep).contiguous()
        kt2 = k_t2.repeat(rep, 1, 1).contiguous()
        vt2 = v_t2.repeat(rep, 1, 1).contiguous()
        ksc = sck.repeat(rep).contiguous()
        vsc = scv.repeat(rep).contiguous()
        kmt = km_t.repeat(1, rep).contiguous()
        vmt = vm_t.repeat(1, rep).contiguous()
        ks0 = ks0_t.repeat(rep).contiguous()
        vs0 = vs0_t.repeat(rep).contiguous()

        q_fp16 = torch.randn((H, 4, D), device=dev, dtype=torch.float16)
        k_fp16 = torch.randn((H, T, D), device=dev, dtype=torch.float16)
        v_fp16 = torch.randn((H, T, D), device=dev, dtype=torch.float16)
        q_sdpa = q_fp16.unsqueeze(2)

        q2_k = torch.randint(0, 1 << 30, (8, N), device=dev, dtype=torch.int32)
        q2_v = torch.randint(0, 1 << 30, (8, N), device=dev, dtype=torch.int32)
        sc_kv = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
        zp_kv = torch.randn((N // 128, 128), device=dev, dtype=torch.float16)
        out_k = torch.empty((H, T, D), device=dev, dtype=torch.float16)
        out_v = torch.empty((H, T, D), device=dev, dtype=torch.float16)

        def fn_kvarn_e2e():
            bn = 64
            kvarn_2b_dequant_fp16_kernel[(triton.cdiv(N, bn),)](q2_k, sc_kv, ksc, zp_kv, out_k, N, BLOCK_N=bn, num_warps=4)
            kvarn_2b_dequant_fp16_kernel[(triton.cdiv(N, bn),)](q2_v, sc_kv, vsc, zp_kv, out_v, N, BLOCK_N=bn, num_warps=4)
            return F.scaled_dot_product_attention(q_sdpa, out_k.unsqueeze(1).expand(-1, 4, -1, -1), out_v.unsqueeze(1).expand(-1, 4, -1, -1))

        t_fp16 = bench_us(lambda: F.scaled_dot_product_attention(q_sdpa, k_fp16.unsqueeze(1).expand(-1, 4, -1, -1), v_fp16.unsqueeze(1).expand(-1, 4, -1, -1)))
        t_kv = bench_us(fn_kvarn_e2e)
        t_1s = min(bench_us(lambda bn=bn, nw=nw: codec1.fused_gqa_decode_soa(q_fp16, ksl1, ksc, vsl1, vsc, T, block_n=bn, num_warps=nw)) for bn in (128, 256) for nw in (2, 4))
        t_2s = min(bench_us(lambda bn=bn, nw=nw: codec2.fused_gqa_decode_warptiled(q_fp16, kt2, ksc, vt2, vsc, T, block_n=bn, num_warps=nw)) for bn in (128, 256) for nw in (2, 4))
        t_tb = min(bench_us(lambda bn=bn, nw=nw: turbo6.fused_gqa_decode_turbo(q_fp16, kmt, ksc, ks0, vmt, vsc, vs0, T, block_n=bn, num_warps=nw)) for bn in (128, 256) for nw in (2, 4))

        gqa_out[f"{ctx_k}k"] = {
            "fp16_sdpa_us": round(t_fp16, 1),
            "kvarn_2b_e2e_us": round(t_kv, 1),
            "stc_1sym_soa_us": round(t_1s, 1),
            "stc_2sym_wt_46B_us": round(t_2s, 1),
            "stc_turbo_35B_us": round(t_tb, 1),
            "exact_2sym_vs_fp16": round(t_fp16 / t_2s, 2),
            "exact_2sym_vs_kvarn": round(t_kv / t_2s, 2),
            "turbo_vs_fp16": round(t_fp16 / t_tb, 2),
            "turbo_vs_kvarn": round(t_kv / t_tb, 2),
        }
        print(
            f"  GQA-4 {ctx_k:2d}k | FP16={t_fp16:5.1f}us | KVarN={t_kv:5.1f}us | 1Sym={t_1s:5.1f}us | "
            f"Exact-2Sym(46B)={t_2s:5.1f}us ({t_fp16/t_2s:.2f}x FP16, {t_kv/t_2s:.2f}x KVarN) | "
            f"Turbo(35B)={t_tb:5.1f}us ({t_fp16/t_tb:.2f}x FP16, {t_kv/t_tb:.2f}x KVarN)",
            flush=True,
        )

    out = {
        "timestamp": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "exact_2sym_slot_bytes": codec2.slot_bytes,
        "turbo_bytes_per_vec": turbo6.bytes_per_vec,
        "encode_128t": enc_out,
        "gqa4_flashdecode": gqa_out,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p = RES_DIR / "flashdecode_vs_kvarn_3090.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} ({out['wall_s']}s)", flush=True)


# ==============================================================================
# E2: Exact KVarN Fig. 1(b) Norm-Error Density Histogram on Qwen3-4B (8K)
# ==============================================================================
@torch.no_grad()
def run_e2_norm_hist(model, tok, wt_ids: torch.Tensor) -> None:
    t0 = time.perf_counter()
    print("\n=== [E2] Starting KVarN Fig. 1(b) Per-Token Key Norm-Error Histogram on Qwen3-4B (4K) ===", flush=True)
    # Extract true BF16 KV cache on 4,096 tokens of WikiText-103 (36 layers x 8 KV heads x 4096 = 1,179,648 key vectors!)
    cache = DynamicCache()
    seq = wt_ids[:, :4096]
    for s in range(0, 4096, 512):
        model(seq[:, s : s + 512], past_key_values=cache, use_cache=True)

    stc_q = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)
    turbo4 = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    edges = np.linspace(-40.0, 40.0, 161)

    methods = ["kivi_2b", "quarot_2b", "kvarn_2b", "stcquant_turbo_2b", "stcquant_exact_2b_mse", "stcquant_exact_2b_norm"]
    hists = {m: np.zeros(160, dtype=np.int64) for m in methods}
    abs_errs = {m: [] for m in methods}
    em_sum = {m: 0.0 for m in methods}
    et_sum = {m: 0.0 for m in methods}
    tot_vecs = 0

    n_layers = len(cache.layers)
    # Sample every 2nd layer (18 layers x 8 heads x 3840 non-sink tokens = 552,960 real key vectors!)
    for l_idx in range(0, n_layers, 2):
        K_all = cache.layers[l_idx].keys[:, :, 128 : 4096 - 128, :].float()  # (1, 8, 3840, 128)
        B, H, T, D = K_all.shape
        n_tiles = T // 128
        K_tiles = K_all[:, :, : n_tiles * 128, :].view(H * n_tiles, 128, D)  # (H*n_tiles, 128, 128)
        K_flat = K_tiles.reshape(-1, D)
        norms_true = torch.linalg.norm(K_flat, dim=-1)
        tot_vecs += K_flat.shape[0]

        signs = make_rht_signs(D, seed=2026 + 31 * l_idx, device=dev)
        kc_all, c_k = center_keys_prefix(K_all[:, :, : n_tiles * 128, :], skip_sinks=0, window=256)
        kc_flat = kc_all.reshape(-1, D)

        for m in methods:
            if m in ("kivi_2b", "quarot_2b", "kvarn_2b"):
                # K_tiles is (H*n_tiles, 128, D) -> view as (1, H*n_tiles, 128, D)
                kh = _call_kivi_family(K_tiles.unsqueeze(0), m, "k").reshape(-1, D)
            elif m == "stcquant_turbo_2b":
                yk = apply_transform(kc_flat, signs=signs)
                mt, sc, s0 = turbo4.encode_rotated(yk, antipodal=True)
                ykh = turbo4.decode_to_float(mt, sc, s0)
                kh = (apply_inverse_transform(ykh, signs=signs).view_as(kc_all) + c_k).reshape(-1, D)
            elif m == "stcquant_exact_2b_mse":
                kh = (stc_q.quantize(kc_flat, rate_bpe=2.0, mu=0.0, signs=signs, tol_delta=0.02).view_as(kc_all) + c_k).reshape(-1, D)
            elif m == "stcquant_exact_2b_norm":
                # Exact norm-preserving scaling s = ||y||_2 / ||c||_2 (mu = 1/a -> E_M == 0 identically!)
                # Apply directly on uncentered K so ||quant(K_t)||_2 == ||K_t||_2 bit-for-bit!
                yk = apply_transform(K_flat, signs=signs)
                K_max, _ = find_kmax_for_rate(D, 2.0)
                u_tb, sgn = stc_q._encode_ball_with_sign_certified(yk, K_max, tol_delta=0.02, gap_tol=0.02)
                c_vec = u_tb * sgn.float().unsqueeze(-1)
                s_norm = torch.linalg.norm(yk, dim=-1, keepdim=True) / torch.linalg.norm(c_vec, dim=-1, keepdim=True).clamp(min=1e-12)
                kh = apply_inverse_transform(c_vec * s_norm, signs=signs)

            norms_hat = torch.linalg.norm(kh, dim=-1)
            delta = (norms_hat - norms_true).cpu().numpy()
            cnts, _ = np.histogram(delta, bins=edges)
            hists[m] += cnts
            abs_errs[m].append(np.abs(delta))
            em_sum[m] += float(((norms_hat - norms_true) ** 2).sum().item())
            et_sum[m] += float(((kh - K_flat) ** 2).sum().item())

    summary = {}
    for m in methods:
        ae = np.concatenate(abs_errs[m])
        summary[m] = {
            "mean_abs_norm_err": round(float(ae.mean()), 4),
            "p99_abs_norm_err": round(float(np.quantile(ae, 0.99)), 4),
            "p999_abs_norm_err": round(float(np.quantile(ae, 0.999)), 4),
            "max_abs_norm_err": round(float(ae.max()), 4),
            "mag_err_frac": round(em_sum[m] / max(et_sum[m], 1e-12), 5),
            "total_mse": round(et_sum[m] / tot_vecs, 4),
            "hist_counts": hists[m].tolist(),
        }
        print(
            f"  [{m:22s}] mean|d|={summary[m]['mean_abs_norm_err']:6.3f} | p99={summary[m]['p99_abs_norm_err']:6.3f} | "
            f"p99.9={summary[m]['p999_abs_norm_err']:6.3f} | max={summary[m]['max_abs_norm_err']:6.3f} | E_M/E_T={summary[m]['mag_err_frac']:.4f}",
            flush=True,
        )

    out = {
        "timestamp": datetime.now().isoformat(),
        "model": QWEN3_MODEL_ID,
        "n_key_vectors": tot_vecs,
        "bin_edges": edges.tolist(),
        "methods": summary,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p = RES_DIR / "kvarn_fig1b_norm_hist_3090.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} ({out['wall_s']}s)", flush=True)
    del cache
    torch.cuda.empty_cache()


# ==============================================================================
# E3: Exact KVarN Fig. 5 Context-Length Accumulation Curve (1K..16K on Qwen3-4B)
# ==============================================================================
class MogPseudoDecodeLayer(DynamicLayer):
    def __init__(self, layer_idx: int, method: str, stc_q: SSTCQQuantizer | None, turbo: STCQuantTurboCodec | None,
                 s_sinks: int = 128, r_res: int = 128):
        super().__init__()
        self.layer_idx = layer_idx
        self.method = method
        self.stc_q = stc_q
        self.turbo = turbo
        self.s_sinks = s_sinks
        self.r_res = r_res
        self.c_k = None
        self._signs = None
        self.k_sinks = self.v_sinks = None
        self.k_quant = self.v_quant = None
        self.k_res = self.v_res = None
        self._seq_len = 0

    def get_seq_length(self, *a, **kw):
        return self._seq_len

    def _quant_block(self, kb: torch.Tensor, vb: torch.Tensor):
        B, H, T, D = kb.shape
        kf, vf = kb.float(), vb.float()
        if self.method in ("kivi_2b", "quarot_2b", "kvarn_2b"):
            kq = _call_kivi_family(kf, self.method, "k")
            vq = _call_kivi_family(vf, self.method, "v")
            return kq.to(kb.dtype), vq.to(vb.dtype)
        if self._signs is None:
            self._signs = make_rht_signs(D, seed=2026 + 31 * self.layer_idx, device=kb.device)
        if self.c_k is None:
            kc, self.c_k = center_keys_prefix(kf, skip_sinks=4 if self.s_sinks == 0 else 0, window=256)
        else:
            kc = kf - self.c_k
        if self.method == "stcquant_turbo_2b":
            yk = apply_transform(kc, signs=self._signs)
            yv = apply_transform(vf, signs=self._signs)
            mk, sck, s0k = self.turbo.encode_rotated(yk, antipodal=True)
            mv, scv, s0v = self.turbo.encode_rotated(yv, antipodal=True)
            kq = apply_inverse_transform(self.turbo.decode_to_float(mk, sck, s0k).reshape_as(yk), signs=self._signs) + self.c_k
            vq = apply_inverse_transform(self.turbo.decode_to_float(mv, scv, s0v).reshape_as(yv), signs=self._signs)
            return kq.to(kb.dtype), vq.to(vb.dtype)
        else:
            kq = self.stc_q.quantize(kc.reshape(-1, D), rate_bpe=2.0, mu=0.0, signs=self._signs, tol_delta=0.02).reshape_as(kf) + self.c_k
            vq = self.stc_q.quantize(vf.reshape(-1, D), rate_bpe=2.0, mu=0.0, signs=self._signs, tol_delta=0.02).reshape_as(vf)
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
def run_e3_accumulation(model, wt_ids: torch.Tensor) -> None:
    t0 = time.perf_counter()
    print("\n=== [E3] Starting KVarN Fig. 5 Context-Length Accumulation Curve (1K..16K on Qwen3-4B) ===", flush=True)
    T_max = 16384
    seq = wt_ids[:, : T_max + 1]
    n_layers = int(model.config.num_hidden_layers)
    stc_q = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)
    turbo4 = STCQuantTurboCodec(D=128, nu=4, device="cuda")

    # Capture BF16 reference logprobs per 128-token chunk (128 chunks = 16K)
    ref_lps = []
    bf_cache = DynamicCache()
    for s in range(0, T_max, 128):
        out = model(seq[:, s : s + 128], past_key_values=bf_cache, use_cache=True)
        ref_lps.append(F.log_softmax(out.logits.float(), dim=-1).cpu())
    del bf_cache
    torch.cuda.empty_cache()

    checkpoints = [1024, 2048, 4096, 8192, 12288, 16384]
    methods = ["kivi_2b", "kvarn_2b", "stcquant_turbo_2b", "stcquant_exact_2b"]
    res_curves = {}
    for m in methods:
        c = DynamicCache()
        c.layers = [MogPseudoDecodeLayer(i, m, stc_q, turbo4, s_sinks=128, r_res=128) for i in range(n_layers)]
        chunk_kls = []
        for idx, s in enumerate(range(0, T_max, 128)):
            out = model(seq[:, s : s + 128], past_key_values=c, use_cache=True)
            lp = F.log_softmax(out.logits.float(), dim=-1)
            rlp = ref_lps[idx].to(dev)
            ckl = float((rlp.exp() * (rlp - lp)).sum(dim=-1).mean().item())
            chunk_kls.append(ckl)
        del c
        torch.cuda.empty_cache()
        cp_stats = {}
        for cp in checkpoints:
            n_ch = cp // 128
            # Cumulative mean KL up to cp AND window KL on the last 1K tokens before cp
            cp_stats[str(cp)] = {
                "cum_kl": round(float(np.mean(chunk_kls[:n_ch])), 6),
                "window_1k_kl": round(float(np.mean(chunk_kls[max(0, n_ch - 8) : n_ch])), 6),
            }
        res_curves[m] = {"chunk_kls": [round(x, 6) for x in chunk_kls], "checkpoints": cp_stats}
        print(
            f"  [{m:18s}] 1K={cp_stats['1024']['window_1k_kl']:.5f} | 4K={cp_stats['4096']['window_1k_kl']:.5f} | "
            f"8K={cp_stats['8192']['window_1k_kl']:.5f} | 16K={cp_stats['16384']['window_1k_kl']:.5f} (cum16K={cp_stats['16384']['cum_kl']:.5f})",
            flush=True,
        )

    out = {
        "timestamp": datetime.now().isoformat(),
        "model": QWEN3_MODEL_ID,
        "layout": "S=128, R=128, chunk=128",
        "checkpoints": checkpoints,
        "methods": res_curves,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p = RES_DIR / "kvarn_fig5_accum_3090.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} ({out['wall_s']}s)", flush=True)
    del ref_lps
    torch.cuda.empty_cache()


# ==============================================================================
# E4: Exact KVarN Table 4 Long-Context Line Retrieval (100..600 lines, Qwen3-4B)
# ==============================================================================
def make_line_retrieval_prompt(n_lines: int, seed: int) -> tuple[str, str]:
    rng = random.Random(seed)
    keys = [f"line-{rng.randint(100000, 999999)}" for _ in range(n_lines)]
    vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(n_lines)]
    target_idx = rng.randint(int(0.1 * n_lines), int(0.9 * n_lines))
    lines = [f"line {k}: REGISTER_CONTENT is <{v}>" for k, v in zip(keys, vals)]
    prompt = (
        "Below is a list of lines, each containing a key and a 7-digit value.\n"
        + "\n".join(lines)
        + f"\nQuestion: What is the exact 7-digit value for line {keys[target_idx]}? "
        + "Answer with ONLY the 7-digit number.\nAnswer: <"
    )
    return prompt, vals[target_idx]


@torch.no_grad()
def run_e4_line_retrieval(model, tok) -> None:
    t0 = time.perf_counter()
    print("\n=== [E4] Starting KVarN Table 4 Long-Context Line Retrieval (100..600 lines on Qwen3-4B) ===", flush=True)
    n_layers = int(model.config.num_hidden_layers)
    stc_q = SSTCQQuantizer(nu=6, device=dev, tol_delta=0.02)
    turbo4 = STCQuantTurboCodec(D=128, nu=4, device="cuda")

    line_counts = [100, 200, 300, 400, 500, 600]
    n_prompts = 30  # 30 prompts x 6 lengths = 180 prompts/method
    methods = ["bf16", "kivi_2b", "kvarn_2b", "stcquant_turbo_2b", "stcquant_exact_2b"]
    acc_table = {m: {} for m in methods}

    for n_lines in line_counts:
        prompts = [make_line_retrieval_prompt(n_lines, seed=10000 * n_lines + i) for i in range(n_prompts)]
        for m in methods:
            correct = 0
            for prompt, gold in prompts:
                ids = tok.encode(prompt, add_special_tokens=True)
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                if m == "bf16":
                    cache = DynamicCache()
                else:
                    cache = DynamicCache()
                    cache.layers = [MogPseudoDecodeLayer(i, m, stc_q, turbo4, s_sinks=128, r_res=128) for i in range(n_layers)]
                # Prefill in 128-token chunks (exact pseudo-decode!)
                T = inp.shape[1]
                out = None
                for s in range(0, T, 128):
                    out = model(inp[:, s : min(s + 128, T)], past_key_values=cache, use_cache=True)
                # Greedy decode 10 tokens
                gen_ids = []
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                for _ in range(10):
                    tok_id = int(nxt.item())
                    gen_ids.append(tok_id)
                    if tok_id == tok.eos_token_id:
                        break
                    out = model(nxt, past_key_values=cache, use_cache=True)
                    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                pred = tok.decode(gen_ids, skip_special_tokens=True)
                if gold in pred:
                    correct += 1
                del cache
            acc = round(100.0 * correct / n_prompts, 1)
            acc_table[m][str(n_lines)] = acc
        print(
            f"  lines={n_lines:3d} | BF16={acc_table['bf16'][str(n_lines)]:5.1f}% | "
            f"KIVI={acc_table['kivi_2b'][str(n_lines)]:5.1f}% | KVarN={acc_table['kvarn_2b'][str(n_lines)]:5.1f}% | "
            f"Turbo={acc_table['stcquant_turbo_2b'][str(n_lines)]:5.1f}% | Exact-C*={acc_table['stcquant_exact_2b'][str(n_lines)]:5.1f}%",
            flush=True,
        )

    out = {
        "timestamp": datetime.now().isoformat(),
        "model": QWEN3_MODEL_ID,
        "n_prompts_per_length": n_prompts,
        "line_counts": line_counts,
        "accuracy_pct": acc_table,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    p = RES_DIR / "kvarn_table4_line_retrieval_3090.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} ({out['wall_s']}s)", flush=True)


def main() -> None:
    t_all = time.perf_counter()
    only_e1 = "--only-e1" in sys.argv
    skip_e1 = "--skip-e1" in sys.argv
    if not skip_e1:
        run_e1_flashdecode()
    if only_e1:
        return

    # Load Qwen3-4B once for E2, E3, E4
    print("\n=== Loading Qwen3-4B-Instruct-2507 for E2, E3, E4 ===", flush=True)
    tbl = pq.read_table(WIKITEXT_PARQUET)
    wt_text = "\n\n".join(x for x in tbl["text"].to_pylist() if x and x.strip())
    tok = AutoTokenizer.from_pretrained(QWEN3_MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        QWEN3_MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    ).eval()
    wt_ids = torch.tensor([tok.encode(wt_text, add_special_tokens=False)[: 16384 + 1]], dtype=torch.long, device=dev)

    run_e2_norm_hist(model, tok, wt_ids)
    run_e3_accumulation(model, wt_ids)
    run_e4_line_retrieval(model, tok)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nALL E1-E4 COMPLETE in {round(time.perf_counter() - t_all, 1)}s", flush=True)


if __name__ == "__main__":
    main()

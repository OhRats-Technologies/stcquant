#!/usr/bin/env python3
"""
Systems Latency, Centering Symmetry, and Downstream Generative GSM8K Suite
==========================================================================
Resumable RTX 3090 benchmark saving incrementally to:
  benchmarks/results/systems_and_downstream_3090.json

  Part A: PolarQuant (L=7, +center) on Qwen3-4B (8K WikiText-103 & 4K GSM8K)
  Part B: Head-to-head RTX 3090 encode & reconstruct latency (ms, M vecs/s) for
          C* (S=16, 64) with fused Triton FWHT/2-RHT/H3xFWHT, fused O(D) trellis
          reconstruction, and 32-bit fixed-slot Gibbs-rANS GPU decode+trellis,
          versus TurboQuant-MSE, PolarQuant, and Rotated Nested E8.
  Part C: Downstream generative GSM8K exact-match accuracy (100 test problems,
          greedy decoding, max_new_tokens=512) on Qwen3-4B and Llama-3.1-8B.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import DynamicLayer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "benchmarks" / "results"
OUT_PATH = RES_DIR / "systems_and_downstream_3090.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

from stcquant import (
    EnumerativeBallCodec,
    GibbsRANSCodec,
    SphericalTrellisQuantizer,
    apply_inverse_transform,
    apply_transform,
    build_trellis_tables,
    center_keys_prefix,
    find_kmax_for_rate,
    make_rht_signs,
    tail_biting_inverse_matrix,
    trellis_reconstruct_from_magnitudes,
)
from stcquant.triton_kernels import tb_reconstruct_kernel
import bench_modern_baselines as bmb

dev = torch.device("cuda:0")


def load_json() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text())
    return {}


def save_json(payload: dict) -> None:
    OUT_PATH.write_text(json.dumps(payload, indent=2))


def make_gpu_reconstruct_fn(nu: int, D: int):
    _, _, next_s, next_c = build_trellis_tables(nu)
    inv_mat = tail_biting_inverse_matrix(nu, D)
    inv_rows = [sum(int(inv_mat[j, k]) << k for k in range(nu)) for j in range(nu)]
    ns_t = torch.tensor(next_s, dtype=torch.int32, device=dev).contiguous()
    nc_t = torch.tensor(next_c, dtype=torch.int32, device=dev).contiguous()
    ir_t = torch.tensor(inv_rows, dtype=torch.int32, device=dev).contiguous()

    @torch.no_grad()
    def reconstruct(m_i16: torch.Tensor, sgn: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        N = m_i16.shape[0]
        U = torch.empty((N, D), dtype=torch.float32, device=dev)
        BLOCK_N = 128
        tb_reconstruct_kernel[(triton.cdiv(N, BLOCK_N),)](
            m_i16, sgn, scale, U, ns_t, nc_t, ir_t, N, D, NU=nu, BLOCK_N=BLOCK_N, num_warps=4,
        )
        return U

    return reconstruct


@torch.no_grad()
def _decode_d8(x: torch.Tensor) -> torch.Tensor:
    z = torch.round(x)
    odd = (z.sum(dim=-1).long() & 1).bool()
    if odd.any():
        diff = x - z
        idx = diff.abs().argmax(dim=-1)
        z = z.clone()
        z[odd, idx[odd]] += torch.where(diff[odd, idx[odd]] >= 0, 1.0, -1.0)
    return z


@torch.no_grad()
def decode_e8_batch(x: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    xr = x.reshape(-1, 8)
    c1 = _decode_d8(xr)
    c2 = _decode_d8(xr - 0.5) + 0.5
    d1 = ((xr - c1) ** 2).sum(dim=-1)
    d2 = ((xr - c2) ** 2).sum(dim=-1)
    return torch.where((d1 <= d2).unsqueeze(-1), c1, c2).reshape(orig)


@torch.no_grad()
def run_part_b_latency() -> dict:
    print("\n=== [PART B] Head-to-Head RTX 3090 Encode & Reconstruct Latency (with Fused Morphisms) ===", flush=True)
    out = {}

    # Warm GPU clocks to full P0 state before timing
    _w = torch.randn(2048, 2048, device=dev)
    for _ in range(10): _w = _w @ _w.T / 2048.0
    torch.cuda.synchronize()
    del _w

    def bench_gpu(fn, n_vecs: int, warmup: int = 5, iters: int = 15) -> dict:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        return {"ms": round(ms, 3), "M_vecs_s": round((n_vecs / (ms * 1e-3)) / 1e6, 3)}

    for D, N, pq_L, pq_bits in [
        (128, 65536, 7, [4, 2, 2, 2, 2, 2, 2]),
        (1536, 4096, 9, [4] + [2] * 8),
    ]:
        key = f"D{D}_N{N}_R3"
        print(f"\n--- {key} ---", flush=True)
        g = torch.Generator(device=dev).manual_seed(2026)
        X = torch.randn(N, D, generator=g, device=dev, dtype=torch.float32)
        Q_haar = bmb.make_haar_orthogonal(D, 77, dev)
        signs = make_rht_signs(D, seed=2026, device=dev)

        # 1. TurboQuant-MSE (Haar, b=3)
        cb_tq = torch.tensor(bmb.turboquant_spherical_centroids(D, 3), device=dev)
        bounds_tq = 0.5 * (cb_tq[:-1] + cb_tq[1:])

        def tq_encode():
            y = X @ Q_haar.T
            norm = torch.linalg.norm(y, dim=-1, keepdim=True).clamp(min=1e-12)
            idx = torch.bucketize((y / norm).contiguous(), bounds_tq)
            return idx.to(torch.uint8), norm.half()

        idx_tq, norm_tq = tq_encode()

        def tq_reconstruct():
            y_hat = cb_tq[idx_tq.long()] * norm_tq.float()
            return y_hat @ Q_haar

        res_d = {
            "turboquant_mse_haar": {
                "encode": bench_gpu(tq_encode, N),
                "reconstruct": bench_gpu(tq_reconstruct, N),
            }
        }

        # 2. PolarQuant (Haar)
        pq_cbs = [torch.tensor(bmb.polarquant_angle_centroids(ell, pq_bits[ell - 1]), device=dev) for ell in range(1, pq_L + 1)]
        pq_bounds = [0.5 * (cb[:-1] + cb[1:]) for cb in pq_cbs]
        K0 = 1 << pq_bits[0]

        def pq_encode():
            r = X @ Q_haar.T
            idxs = []
            for ell in range(1, pq_L + 1):
                pairs = r.reshape(N, -1, 2)
                a, b = pairs[..., 0], pairs[..., 1]
                r = torch.hypot(a, b)
                psi = torch.atan2(b, a)
                if ell == 1:
                    psi = torch.remainder(psi, 2.0 * math.pi)
                    idxs.append(torch.floor(psi * (K0 / (2.0 * math.pi))).long().clamp(0, K0 - 1).to(torch.uint8))
                else:
                    idxs.append(torch.bucketize(psi.contiguous(), pq_bounds[ell - 1]).to(torch.uint8))
            return idxs, r.half()

        pq_idxs, pq_r = pq_encode()

        def pq_reconstruct():
            r = pq_r.float()
            for ell in range(pq_L, 0, -1):
                psi_q = pq_cbs[ell - 1][pq_idxs[ell - 1].long()]
                r = torch.stack([r * torch.cos(psi_q), r * torch.sin(psi_q)], dim=-1).reshape(N, -1)
            return r @ Q_haar

        res_d["polarquant_haar"] = {
            "encode": bench_gpu(pq_encode, N),
            "reconstruct": bench_gpu(pq_reconstruct, N),
        }

        # 3. Rotated Nested E8 (with fused Triton 2-stage RHT)
        def e8_encode():
            y = apply_transform(X, signs=signs)
            norm = torch.linalg.norm(y, dim=-1, keepdim=True).clamp(min=1e-12)
            u = decode_e8_batch((y / norm) * (2.0 * math.sqrt(D / 8.0)))
            return u, norm.half()

        u_e8, norm_e8 = e8_encode()

        def e8_reconstruct():
            return apply_inverse_transform(u_e8 * norm_e8.float(), signs=signs)

        res_d["rotated_nested_e8_2rht"] = {
            "encode": bench_gpu(e8_encode, N),
            "reconstruct": bench_gpu(e8_reconstruct, N),
        }

        # 4. C* (S=16 & S=64) with Fused 2-RHT, Fused O(D) Trellis, and Fused 32-Bit Gibbs-rANS
        K_max, _ = find_kmax_for_rate(D, 3.0)
        Y_rot = apply_transform(X, signs=signs)
        Z_raw = Y_rot * (math.sqrt((D + 8.0 * K_max) / 4.0) / torch.linalg.norm(Y_rot, dim=-1, keepdim=True))

        for nu in [4, 6]:
            S = 1 << nu
            q_ex = SphericalTrellisQuantizer(nu=nu, device=dev, tol_delta=0.0)
            q_d05 = SphericalTrellisQuantizer(nu=nu, device=dev, tol_delta=0.05)
            reconstruct_tb = make_gpu_reconstruct_fn(nu, D)
            grans = GibbsRANSCodec(D=D, K_max=K_max, nu=nu, device=str(dev))

            u_sample = q_ex._encode_ball(Y_rot[:min(N, 4096)], K_max, 0.0)
            if N > 4096:
                u_sample = u_sample.repeat(N // 4096, 1)
            m_i16 = ((torch.floor(2.0 * u_sample.abs() + 0.5).long() - 1) >> 1).to(torch.int16).contiguous()
            sgn_t = torch.ones(N, dtype=torch.int8, device=dev)
            sc_t = torch.ones(N, dtype=torch.float32, device=dev)
            slots = grans.encode_gpu(m_i16)

            # Verify bit-exactness of GPU reconstruct and fused Gibbs-rANS decode+trellis
            u_gpu_check = reconstruct_tb(m_i16[:16], sgn_t[:16], sc_t[:16]).cpu().numpy()
            u_rans_check = grans.decode_reconstruct_gpu(slots[:16], sgn_t[:16], sc_t[:16]).cpu().numpy()
            u_cpu_check = trellis_reconstruct_from_magnitudes(m_i16[:16].cpu().numpy(), nu=nu)
            assert np.allclose(u_gpu_check, u_cpu_check, atol=1e-5)
            assert np.allclose(u_rans_check, u_cpu_check, atol=1e-5)

            res_d[f"cstar_S{S}"] = {
                "viterbi_exact_d0": bench_gpu(lambda: q_ex.viterbi(Z_raw, tol_delta=0.0), N),
                "viterbi_cert_d005": bench_gpu(lambda: q_d05.viterbi(Z_raw, tol_delta=0.05), N),
                "encode_e2e_exact_d0": bench_gpu(lambda: q_ex.quantize(X, 3.0, mu=0.0, signs=signs), N, warmup=2, iters=5),
                "gibbs_rans_pack": bench_gpu(lambda: grans.encode_gpu(m_i16), N),
                "reconstruct_trellis_plus_2rht": bench_gpu(lambda: apply_inverse_transform(reconstruct_tb(m_i16, sgn_t, sc_t), signs=signs), N),
                "reconstruct_gibbs_rans_plus_2rht": bench_gpu(lambda: apply_inverse_transform(grans.decode_reconstruct_gpu(slots, sgn_t, sc_t), signs=signs), N),
                "gibbs_rans_slot_bpe": round(grans.slot_rate_bpe, 4),
            }

        for mname, mv in res_d.items():
            parts = []
            for k, v in mv.items():
                if isinstance(v, dict):
                    parts.append(f"{k}={v['ms']:.2f}ms ({v['M_vecs_s']:.2f}M/s)")
                else:
                    parts.append(f"{k}={v}")
            print(f"  {mname:24s}: " + " | ".join(parts), flush=True)
        out[key] = res_d

    # Isolated CPU big-int Schalkwijk timing (D=128, R=3, nu=6, 256 vectors)
    K128_3, _ = find_kmax_for_rate(128, 3.0)
    codec = EnumerativeBallCodec(D=128, K_max=K128_3, nu=6)
    q64 = SphericalTrellisQuantizer(nu=6, device=dev)
    X_sub = torch.randn(256, 128, device=dev)
    u_sub = q64._encode_ball(X_sub, K128_3, 0.0).cpu().numpy()
    m_sub = ((np.abs(np.rint(2.0 * u_sub).astype(np.int64)) - 1) // 2)
    t0 = time.perf_counter()
    ranks = [codec.encode_magnitudes(m_sub[i]) for i in range(256)]
    t_enc_us = (time.perf_counter() - t0) * 1e6 / 256.0
    t0 = time.perf_counter()
    dec_m = [codec.decode_magnitudes(ranks[i]) for i in range(256)]
    t_dec_us = (time.perf_counter() - t0) * 1e6 / 256.0
    assert np.array_equal(m_sub[0], dec_m[0])
    out["cpu_schalkwijk_bigint_D128_R3"] = {
        "total_bits": codec.total_bits,
        "encode_us_per_vec_single_core": round(t_enc_us, 1),
        "decode_us_per_vec_single_core": round(t_dec_us, 1),
    }
    print(f"\n  CPU Schalkwijk big-int ({codec.total_bits}-bit, single-core Python): rank={t_enc_us:.1f} us/vec, unrank={t_dec_us:.1f} us/vec", flush=True)
    return out


def extract_gsm8k_number(text: str) -> str | None:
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


class CStarKVLayer(DynamicLayer):
    def __init__(self, rate_k: float, rate_v: float, eng: SphericalTrellisQuantizer, signs):
        super().__init__()
        self.rate_k, self.rate_v = rate_k, rate_v
        self.eng, self.signs = eng, signs
        self.c_k = None
        self.q_k = None
        self.q_v = None

    def get_seq_length(self, *a, **kw):
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def update(self, key_states, value_states, *a, **kw):
        kf, vf = key_states.float(), value_states.float()
        if self.c_k is None:
            kc, self.c_k = center_keys_prefix(kf, skip_sinks=4, window=256)
        else:
            kc = kf - self.c_k
        kq = self.eng.quantize(kc, self.rate_k, mu=0.0, signs=self.signs).to(key_states.dtype)
        vq = self.eng.quantize(vf, self.rate_v, mu=0.0, signs=self.signs).to(value_states.dtype)
        if not self.is_initialized:
            self.lazy_initialization(kq, vq)
            self.keys = None
            self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2)
            self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class CStarKVCache(DynamicCache):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


@torch.no_grad()
def eval_gsm8k_model(
    mname: str,
    mid: str,
    use_2rht: bool,
    rate_pairs: list[tuple[float, float, str, float]],
    payload: dict,
    n_problems: int = 100,
    batch_size: int = 25,
) -> dict:
    existing = payload.setdefault("part_c_gsm8k_generative", {}).setdefault(mname, {})
    print(f"\n=== [PART C] Generative GSM8K ({mname}, {n_problems} problems, greedy, max_new=512) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    nl = model.config.num_hidden_layers

    rows = pq.read_table(bmb.GSM8K_PARQUET).to_pylist()[:n_problems]
    golds = [extract_gsm8k_number(r["answer"]) for r in rows]
    prompts = []
    for r in rows:
        user_msg = (
            "Solve this math problem step by step. Put your final numeric answer after ####.\n\n"
            f"Question: {r['question']}"
        )
        if mname == "Qwen3-4B":
            prompts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think></think>")
        else:
            prompts.append(
                tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
            )

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    q64 = SphericalTrellisQuantizer(nu=6, device=dev, tol_delta=0.0)
    signs_per_layer = [make_rht_signs(128, seed=2026 + i, device=dev) if use_2rht else None for i in range(nl)]
    Q128 = [bmb.make_haar_orthogonal(128, 2026 + i * 31, dev) for i in range(nl)]
    Q32 = [bmb.make_haar_orthogonal(32, 3026 + i * 31, dev) for i in range(nl)]
    Q96 = [bmb.make_haar_orthogonal(96, 4026 + i * 31, dev) for i in range(nl)]

    tq_cb3 = torch.tensor(bmb.turboquant_spherical_centroids(128, 3), device=dev)
    tq_cb32_4 = torch.tensor(bmb.turboquant_spherical_centroids(32, 4), device=dev)
    tq_cb96_3 = torch.tensor(bmb.turboquant_spherical_centroids(96, 3), device=dev)
    pq_cb_31 = [torch.tensor(bmb.polarquant_angle_centroids(ell, b), device=dev) for ell, b in enumerate([4, 2, 2, 2, 2, 2, 2], 1)]
    pq_cb_36 = [torch.tensor(bmb.polarquant_angle_centroids(ell, b), device=dev) for ell, b in enumerate([4, 3, 3, 3, 3, 3, 3], 1)]

    methods: list[tuple[str, float, object]] = [
        ("bf16", 16.0, lambda: DynamicCache()),
        ("turboquant_mse_3b", 3.125, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_turboquant_mse_fn(Q128[i], 3, tq_cb3), center_keys=False) for i in range(nl)])),
    ]
    if mname == "Qwen3-4B":
        methods.append(("turboquant_mse_3b_centered", 3.125, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_turboquant_mse_fn(Q128[i], 3, tq_cb3), center_keys=True) for i in range(nl)])))
    methods.append(("turboquant_outlier_32x4_96x3", 3.500, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_turboquant_outlier_fn(Q32[i], Q96[i], 32, 4, 3, tq_cb32_4, tq_cb96_3), center_keys=False) for i in range(nl)])))
    methods.append(("polarquant_L7_3.109b", 3.1094, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_polarquant_fn(Q128[i], 7, [4, 2, 2, 2, 2, 2, 2], pq_cb_31), center_keys=False) for i in range(nl)])))
    if mname == "Qwen3-4B":
        methods.append(("polarquant_L7_3.109b_centered", 3.1094, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_polarquant_fn(Q128[i], 7, [4, 2, 2, 2, 2, 2, 2], pq_cb_31), center_keys=True) for i in range(nl)])))
    methods.append(("polarquant_L7_3.602b", 3.6016, lambda: bmb.BaselineKVCache([bmb.BaselineKVLayer(bmb.make_polarquant_fn(Q128[i], 7, [4, 3, 3, 3, 3, 3, 3], pq_cb_36), center_keys=(mname == "Qwen3-4B")) for i in range(nl)])))

    for rK, rV, tag, bpe in rate_pairs:
        methods.append((
            f"cstar_S64_{tag}",
            bpe,
            lambda rK=rK, rV=rV: CStarKVCache([CStarKVLayer(rK, rV, q64, signs_per_layer[i]) for i in range(nl)]),
        ))

    for name, bpe, cache_fn in methods:
        if name in existing:
            v = existing[name]
            print(f"  [SKIP saved] {name:30s} ({bpe:5.3f}b) | Acc={v['correct']:3d}/{v['total']} ({100*v['accuracy']:5.1f}%)", flush=True)
            continue
        t1 = time.time()
        correct, tot_tok = 0, 0
        for bs in range(0, n_problems, batch_size):
            enc = tok(prompts[bs : bs + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            in_len = enc["input_ids"].shape[1]
            c = cache_fn()
            out = model.generate(
                **enc, past_key_values=c, max_new_tokens=512, do_sample=False,
                use_cache=True, pad_token_id=tok.pad_token_id,
            )
            gen_ids = out[:, in_len:]
            texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
            for idx, (txt, gold) in enumerate(zip(texts, golds[bs : bs + batch_size])):
                pred = extract_gsm8k_number(txt)
                ok = False
                if pred is not None and gold is not None:
                    try:
                        ok = abs(float(pred) - float(gold)) < 1e-4
                    except ValueError:
                        ok = pred == gold
                correct += int(ok)
                tot_tok += int((gen_ids[idx] != tok.pad_token_id).sum().item())
            print(f"    [{name}] batch {bs+batch_size}/{n_problems} done ({time.time()-t1:.1f}s, running_acc={correct}/{bs+batch_size})", flush=True)
            del enc, out, c
            torch.cuda.empty_cache()
        wall = round(time.time() - t1, 1)
        existing[name] = {
            "packed_bpe": round(bpe, 4),
            "correct": correct,
            "total": n_problems,
            "accuracy": round(correct / n_problems, 4),
            "avg_out_tokens": round(tot_tok / n_problems, 1),
            "wall_s": wall,
        }
        save_json(payload)
        print(f"  {name:30s} ({bpe:5.3f}b) | Acc={correct:3d}/{n_problems} ({100*correct/n_problems:5.1f}%) | avg_tok={tot_tok/n_problems:5.1f} | {wall}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return existing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part-b-only", action="store_true")
    ap.add_argument("--resume-part-c", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    payload = load_json()
    payload["timestamp"] = datetime.now().isoformat()
    payload["gpu"] = torch.cuda.get_device_name(0)

    if not args.resume_part_c:
        payload["part_b_latency"] = run_part_b_latency()
        save_json(payload)
        if args.part_b_only:
            return

    eval_gsm8k_model(
        "Qwen3-4B", bmb.QWEN3_MODEL_ID, True,
        [(3.98, 1.96, "3.09b", 3.090), (4.24, 2.62, "3.55b", 3.551)],
        payload, n_problems=100, batch_size=100,
    )
    eval_gsm8k_model(
        "Llama-3.1-8B", bmb.LLAMA31_MODEL_ID, False,
        [(3.74, 2.15, "3.07b", 3.066), (3.98, 2.96, "3.59b", 3.590)],
        payload, n_problems=100, batch_size=50,
    )
    payload["resume_wall_s"] = round(time.time() - t0, 1)
    save_json(payload)
    print(f"\nALL PARTS COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

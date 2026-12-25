#!/usr/bin/env python3
"""Evaluate NemoChonk-Nano-95B-Water (m1.5d4.0..m4.0d4.0) vs native MXFP4+BF16 reference
on held-out WikiText-2 (2x1024 = 2,046 next-token predictions).

Streams 1 block at a time on GPU so both the 59.0 GiB native MXFP4+BF16 reference
and the 25.4-51.6 GiB Water Trellis2D checkpoints run cleanly within 24 GB VRAM
in a single pass over each checkpoint.

Writes `benchmarks/results/nemochonk_nano_95b_calibration.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from scripts.pack.mistral_mxfp4 import _MXFP4_LUT, dequant_mxfp4_gpu
from water.models import nemochonk_kernels as nk
from water.codecs.codegen import get_moe_grouped_prefill_i8_fn, quantize_codebook_i8
from water.models.nemochonk_runner import NemoChonkConfig
from water.models.tekken import TekkenTokenizer
from water.codecs.trellis2d.encode import get_universal_codebooks
from water.codecs.trellis2d.kernels import cuda_fns
from water.codecs.trellis2d.linear import Trellis2DLinear

DEFAULT_PARQUET = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
DEFAULT_REF_DIR = "/home/fer/models/NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_OUT_JSON = os.path.join(REPO_ROOT, "benchmarks/results/nemochonk_nano_95b_calibration.json")

PACKS = [
    {"name": "m1.5d4.0", "moe_bpw": 1.5, "local_dir": "/models/NemoChonk-Nano-95B-Water-m1.5d4.0", "meas_tok_s": 103.8},
    {"name": "m2.0d4.0", "moe_bpw": 2.0, "local_dir": "/home/fer/water_cal_out/nemochonk_95b/m2.0d4.0", "meas_tok_s": None},
    {"name": "m3.0d4.0", "moe_bpw": 3.0, "local_dir": "/home/fer/water_cal_out/nemochonk_95b/m3.0d4.0", "meas_tok_s": None},
    {"name": "m4.0d4.0", "moe_bpw": 4.0, "local_dir": "/home/fer/water_cal_out/nemochonk_95b/m4.0d4.0", "meas_tok_s": None},
]


def _load_heldout_chunks(tekken_path: str, parquet_path: str, n_chunks: int = 2, n_ctx: int = 1024) -> torch.Tensor:
    tok = TekkenTokenizer(tekken_path)
    table = pq.read_table(parquet_path)
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
    eval_texts = texts[len(texts) // 2 :]
    joined = "\n\n".join(eval_texts)
    ids = tok.encode(joined, add_bos=False)
    chunks = []
    for ci in range(n_chunks):
        s = ci * n_ctx
        if s + n_ctx > len(ids):
            raise RuntimeError(f"Not enough held-out WikiText-2 tokens ({len(ids)}) for {n_chunks}x{n_ctx}")
        chunks.append(torch.tensor(ids[s : s + n_ctx], dtype=torch.long))
    return torch.stack(chunks, dim=0)


def _dir_safetensors_gib(path: str) -> float:
    total = 0
    for fn in os.listdir(path):
        if fn.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(path, fn))
    return total / float(1024 ** 3)


def _gpu_weights_gib(path: str) -> float:
    from water.planning.kv_math import compute_gpu_weight_bytes
    return compute_gpu_weight_bytes(path, cpu_embed=True)["gpu_bytes"] / float(1024 ** 3)


def _compute_metrics(
    logits_all: torch.Tensor,
    targets_all: torch.Tensor,
    ref_log_probs: Optional[torch.Tensor] = None,
    ref_top1: Optional[torch.Tensor] = None,
    ref_top5: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    # logits_all: (N, V) float32/bf16 on CPU or GPU; evaluate chunked on GPU to stay fast & low VRAM
    N, V = logits_all.shape
    dev = torch.device("cuda")
    has_nan_or_inf = bool(not torch.isfinite(logits_all).all().item())

    nll_sum = 0.0
    kl_list: List[torch.Tensor] = []
    top1_hits = 0
    top5_hits = 0

    bs = 256
    for s in range(0, N, bs):
        e = min(N, s + bs)
        lg = logits_all[s:e].to(dev, dtype=torch.float32)
        tg = targets_all[s:e].to(dev, dtype=torch.long)
        lp = F.log_softmax(lg, dim=-1)
        nll_sum += float(F.nll_loss(lp, tg, reduction="sum").item())

        if ref_log_probs is not None:
            rlp = ref_log_probs[s:e].to(dev, dtype=torch.float32)
            rp = torch.exp(rlp)
            kl = (rp * (rlp - lp)).sum(dim=-1).clamp_min(0.0)
            kl_list.append(kl.cpu())
            pred1 = lg.argmax(dim=-1)
            top1_hits += int((pred1 == ref_top1[s:e].to(dev)).sum().item())  # type: ignore[index]
            top5_hits += int((ref_top5[s:e].to(dev) == pred1.unsqueeze(-1)).any(dim=-1).sum().item())  # type: ignore[index]

    ppl = math.exp(nll_sum / N)
    out: Dict[str, Any] = {"ppl": round(ppl, 4), "has_nan_or_inf": has_nan_or_inf}
    if ref_log_probs is not None:
        kl_all = torch.cat(kl_list, dim=0)
        mean_kl = float(kl_all.mean().item())
        p99_kl = float(torch.quantile(kl_all, 0.99).item())
        pinsker_lb = max(0.0, 1.0 - math.sqrt(0.5 * mean_kl)) * 100.0
        out.update(
            {
                "meas_kl_nats": round(mean_kl, 5),
                "kl_p99_nats": round(p99_kl, 5),
                "top1_pct": round(100.0 * top1_hits / N, 2),
                "top5_pct": round(100.0 * top5_hits / N, 2),
                "pinsker_top1_lb_pct": round(pinsker_lb, 2),
            }
        )
    return out


@torch.no_grad()
def eval_streaming_native(model_dir: str, chunks: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Layer-streaming forward pass for native MXFP4+BF16 NemoChonk-Nano-95B."""
    t0 = time.time()
    cfg = NemoChonkConfig.from_params(os.path.join(model_dir, "params.json"))
    with open(os.path.join(model_dir, "consolidated.safetensors.index.json"), "r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    handles: Dict[str, object] = {}

    def get_t(key: str, dtype: Optional[torch.dtype] = None, to_dev: bool = True) -> torch.Tensor:
        fn = weight_map[key]
        h = handles.get(fn)
        if h is None:
            h = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
            handles[fn] = h
        t = h.get_tensor(key)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(dev, non_blocking=True).contiguous() if to_dev else t

    k = nk.get_kernels(dev)
    lut_gpu = _MXFP4_LUT.to(dev)
    st = torch.cuda.current_stream(dev).cuda_stream
    B, T = chunks.shape
    H = cfg.dim

    # Embeddings
    emb_cpu = get_t("tok_embeddings.weight", torch.bfloat16, to_dev=False)
    res_list = []
    for bi in range(B):
        emb = emb_cpu[chunks[bi]].to(dev).contiguous()
        res = torch.empty((T, 3, H), device=dev, dtype=torch.float32)
        nk.launch(k["wide_init_bf16"], ((H + 255) // 256, T, 1), (256, 1, 1), (emb, res, T, H), stream=st)
        res_list.append(res)
    del emb_cpu

    # Pending update per chunk: (pw, pret, pupd, pext)
    pending_list: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = [None] * B

    x = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    routed_in = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    xf = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    gdp_out = torch.empty((T, cfg.gdp_n_heads * cfg.gdp_v_dim), device=dev, dtype=torch.bfloat16)
    e_ids = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.int32)
    e_wts = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.float32)
    lat_sum = torch.empty((T, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)

    pat = cfg.pattern
    n_blk = 0
    for i, ch in enumerate(pat):
        if ch == "E":
            continue
        p = f"layers.{i}"
        has_moe = (i + 1 < len(pat) and pat[i + 1] == "E")

        # Load block weights
        if ch == "-":
            ffn_read = get_t(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = get_t(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = get_t(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = get_t(f"{p}.ffn_norm.weight", torch.bfloat16)
            ffn_w1 = get_t(f"{p}.ffn.ffn.w1.weight", torch.bfloat16)
            ffn_w2 = get_t(f"{p}.ffn.ffn.w2.weight", torch.bfloat16)
            for bi in range(B):
                pend = pending_list[bi]
                pw, pret, pupd, pext = pend if pend is not None else (None, None, None, None)
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext, ffn_read, ffn_norm, x, None, None, None,
                     1 if pend is not None else 0, 1, T, H),
                    stream=st,
                )
                h_ffn = F.linear(x, ffn_w1)
                nk.launch(k["relu2_clamp_bf16"], ((h_ffn.numel() + 255) // 256, 1, 1), (256, 1, 1), (h_ffn, h_ffn.numel()), stream=st)
                y_ffn = F.linear(h_ffn, ffn_w2)
                pending_list[bi] = (ffn_write, ffn_ret, y_ffn, None)
            del ffn_read, ffn_norm, ffn_w1, ffn_w2
            n_blk += 1
            continue

        attn_read = get_t(f"{p}.attention_connection.reader.read_logit", torch.bfloat16)
        attn_write = get_t(f"{p}.attention_connection.writer.write_logit", torch.bfloat16)
        attn_ret = get_t(f"{p}.attention_connection.writer.discount.retention_logit", torch.bfloat16)
        attn_norm = get_t(f"{p}.attention_norm.weight", torch.bfloat16)

        if ch == "M":
            wq = get_t(f"{p}.attention.wq.weight", torch.bfloat16)
            wk = get_t(f"{p}.attention.wk.weight", torch.bfloat16)
            wv = get_t(f"{p}.attention.wv.weight", torch.bfloat16)
            wg = get_t(f"{p}.attention.wo_gate.weight", torch.bfloat16)
            wo = get_t(f"{p}.attention.wo.weight", torch.bfloat16)
            q_conv = get_t(f"{p}.attention.q_conv1d.weight", torch.bfloat16)
            k_conv = get_t(f"{p}.attention.k_conv1d.weight", torch.bfloat16)
            v_conv = get_t(f"{p}.attention.v_conv1d.weight", torch.bfloat16)
            wb = get_t(f"{p}.attention.w_beta.weight", torch.bfloat16)
            wd = get_t(f"{p}.attention.w_decay.weight", torch.bfloat16)
            wb_wd = torch.cat([wb, wd], dim=0).contiguous()
            del wb, wd
            a_log = get_t(f"{p}.attention.decay.A_log", torch.bfloat16)
            dt_bias = get_t(f"{p}.attention.decay.dt_bias", torch.bfloat16)
            o_norm = get_t(f"{p}.attention.o_norm.weight", torch.bfloat16)
        else:
            wq = get_t(f"{p}.attention.wq.weight", torch.bfloat16)
            wk = get_t(f"{p}.attention.wk.weight", torch.bfloat16)
            wv = get_t(f"{p}.attention.wv.weight", torch.bfloat16)
            wo = get_t(f"{p}.attention.wo.weight", torch.bfloat16)

        if has_moe:
            ffn_read = get_t(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = get_t(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = get_t(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = get_t(f"{p}.ffn_norm.weight", torch.bfloat16)
            shortcut_read = get_t(f"{p}.shortcut_moe_reader.read_logit", torch.bfloat16)
            shortcut_pre_norm = get_t(f"{p}.shortcut_moe_pre_norm.weight", torch.bfloat16)
            gate_w = get_t(f"{p}.gate.weight", torch.bfloat16)
            down_w = get_t(f"{p}.routed_expert_down_proj.weight", torch.bfloat16)
            router_bias = get_t(f"{p}.router_biases", torch.float32)
            latent_norm = get_t(f"{p}.routed_expert_norm.weight", torch.bfloat16)
            up_w = get_t(f"{p}.routed_expert_up_proj.weight", torch.bfloat16)
            sh_w1 = get_t(f"{p}.shared_experts.w1.weight", torch.bfloat16)
            sh_w2 = get_t(f"{p}.shared_experts.w2.weight", torch.bfloat16)

            # Dequantize 256 MXFP4 experts for w1 and w2 into 3D BF16 (256, N, K)
            E = cfg.moe_num_experts
            w1_list = []
            w2_list = []
            for ei in range(E):
                w1_u8 = get_t(f"{p}.experts.{ei}.w1.weight")
                s1_u8 = get_t(f"{p}.experts.{ei}.w1.weight_scale")
                w1_list.append(dequant_mxfp4_gpu(w1_u8, s1_u8, lut_gpu).to(torch.bfloat16))
                w2_u8 = get_t(f"{p}.experts.{ei}.w2.weight")
                s2_u8 = get_t(f"{p}.experts.{ei}.w2.weight_scale")
                w2_list.append(dequant_mxfp4_gpu(w2_u8, s2_u8, lut_gpu).to(torch.bfloat16))
            w1_3d = torch.stack(w1_list, dim=0)  # (E, ew, lat)
            w2_3d = torch.stack(w2_list, dim=0)  # (E, lat, ew)
            del w1_list, w2_list

        for bi in range(B):
            pend = pending_list[bi]
            pw, pret, pupd, pext = pend if pend is not None else (None, None, None, None)
            has_w = 1 if pend is not None else 0
            if has_moe:
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext,
                     shortcut_read, shortcut_pre_norm, routed_in,
                     attn_read, attn_norm, x,
                     has_w, 2, T, H),
                    stream=st,
                )
                r_logits = F.linear(routed_in, gate_w)
                down_in = F.linear(routed_in, down_w)
                nk.launch(
                    k["route_norm_sigmoid_top10"], (T, 1, 1), (512, 1, 1),
                    (r_logits, router_bias, e_ids, e_wts, T, cfg.moe_routed_scale),
                    stream=st,
                )
            else:
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext,
                     attn_read, attn_norm, x, None, None, None,
                     has_w, 1, T, H),
                    stream=st,
                )

            if ch == "M":
                q = F.linear(x, wq)
                kk = F.linear(x, wk)
                v = F.linear(x, wv)
                g = F.linear(x, wg)
                bd = F.linear(x, wb_wd)
                beta_raw = bd[:, :72].contiguous()
                decay_raw = bd[:, 72:].contiguous()
                gdp_state = torch.zeros((cfg.gdp_n_heads, cfg.gdp_v_dim, cfg.gdp_qk_dim), device=dev, dtype=torch.float32)
                conv_q = torch.zeros((3, 3072), device=dev, dtype=torch.bfloat16)
                conv_k = torch.zeros((3, 9216), device=dev, dtype=torch.bfloat16)
                conv_v = torch.zeros((3, 4608), device=dev, dtype=torch.bfloat16)
                nk.launch(
                    k["causal_conv1d_qkv_silu_prefill_bf16"], (66, 1, 1), (256, 1, 1),
                    (q, q_conv, conv_q, kk, k_conv, conv_k, v, v_conv, conv_v, T),
                    stream=st,
                )
                nk.launch(
                    k["gdp_step_bf16"], (cfg.gdp_v_dim // 8, cfg.gdp_n_heads, 1), (256, 1, 1),
                    (q, kk, v, beta_raw, decay_raw, a_log, dt_bias, gdp_state, gdp_out, T, cfg.gdp_n_heads, cfg.gdp_v_dim),
                    stream=st,
                )
                nk.launch(
                    k["mamba2_gate_rmsnorm_bf16"], (T * cfg.gdp_n_heads, 1, 1), (cfg.gdp_v_dim, 1, 1),
                    (gdp_out, g, o_norm, T, cfg.gdp_n_heads, cfg.gdp_v_dim),
                    stream=st,
                )
                y_mix = F.linear(gdp_out, wo)
                pend_mid = (attn_write, attn_ret, y_mix, None)
            else:
                q = F.linear(x, wq)
                kk = F.linear(x, wk)
                v = F.linear(x, wv)
                q_4d = q.view(1, T, 16, 256).transpose(1, 2)
                k_4d = kk.view(1, 1, T, 256).expand(1, 16, T, 256)
                v_4d = v.view(1, 1, T, 256).expand(1, 16, T, 256)
                attn_out = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, is_causal=True, scale=0.0625)
                y_mix = F.linear(attn_out.transpose(1, 2).reshape(T, 4096), wo)
                pend_mid = (attn_write, attn_ret, y_mix, None)

            if has_moe:
                pw2, pret2, pupd2, pext2 = pend_mid
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw2, pret2, pupd2, pext2,
                     ffn_read, ffn_norm, xf, None, None, None,
                     1, 1, T, H),
                    stream=st,
                )
                sh_h = F.linear(xf, sh_w1)
                nk.launch(k["relu2_clamp_bf16"], ((sh_h.numel() + 255) // 256, 1, 1), (256, 1, 1), (sh_h, sh_h.numel()), stream=st)
                y_shared = F.linear(sh_h, sh_w2)

                # Exact BF16 MoE grouped by expert
                P = T * cfg.moe_top_k
                p_out = torch.empty((P, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)
                e_flat = e_ids.reshape(-1)
                tok_base = torch.arange(T, device=dev, dtype=torch.long).repeat_interleave(cfg.moe_top_k)
                sorted_e, perm = torch.sort(e_flat)
                counts = torch.bincount(sorted_e, minlength=cfg.moe_num_experts).tolist()
                off = 0
                for ei, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    idx_p = perm[off : off + cnt]
                    idx_t = tok_base[idx_p]
                    h_e = F.linear(down_in[idx_t], w1_3d[ei])
                    nk.launch(k["relu2_clamp_bf16"], ((h_e.numel() + 255) // 256, 1, 1), (256, 1, 1), (h_e, h_e.numel()), stream=st)
                    p_out[idx_p] = F.linear(h_e, w2_3d[ei])
                    off += cnt

                nk.launch(
                    k["combine_latent_rmsnorm_bf16"], (T, 1, 1), (256, 1, 1),
                    (p_out, e_wts, latent_norm, lat_sum, T, cfg.moe_top_k, cfg.moe_latent_dim),
                    stream=st,
                )
                y_routed = F.linear(lat_sum, up_w)
                pending_list[bi] = (ffn_write, ffn_ret, y_shared, y_routed)
            else:
                pending_list[bi] = pend_mid

        # Free block weights
        del attn_read, attn_norm, wq, wk, wv, wo
        if ch == "M":
            del wg, q_conv, k_conv, v_conv, wb_wd, a_log, dt_bias, o_norm
        if has_moe:
            del ffn_read, ffn_norm, shortcut_read, shortcut_pre_norm, gate_w, down_w
            del router_bias, latent_norm, up_w, sh_w1, sh_w2, w1_3d, w2_3d
        n_blk += 1
        if n_blk % 7 == 0:
            torch.cuda.synchronize(dev)
            print(f"  [native] block {n_blk} done ({time.time() - t0:.1f}s)", flush=True)

    # Final readout + output head
    readout_logit = get_t("wide_residual_readout.read_logit", torch.bfloat16)
    final_norm = get_t("norm.weight", torch.bfloat16)
    output_weight = get_t("output.weight", torch.bfloat16)
    logits_chunks = []
    for bi in range(B):
        pw, pret, pupd, pext = pending_list[bi]  # type: ignore[misc]
        nk.launch(
            k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
            (res_list[bi], pw, pret, pupd, pext, readout_logit, final_norm, x, None, None, None, 1, 1, T, H),
            stream=st,
        )
        lg = F.linear(x[:-1], output_weight).cpu()  # (T-1, V) BF16
        logits_chunks.append(lg)

    handles.clear()
    del res_list, pending_list, readout_logit, final_norm, output_weight
    torch.cuda.empty_cache()
    gc.collect()
    print(f"[native] Finished streaming forward in {time.time() - t0:.1f}s", flush=True)
    return torch.cat(logits_chunks, dim=0)  # (B*(T-1), V) BF16


@torch.no_grad()
def eval_streaming_water(model_dir: str, moe_bpw: float, chunks: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Layer-streaming forward pass for Water Trellis2D NemoChonk-Nano-95B."""
    t0 = time.time()
    cfg = NemoChonkConfig.from_params(os.path.join(model_dir, "params.json"))
    with open(os.path.join(model_dir, "trellis2d_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    handles: Dict[str, object] = {}
    key_to_shard: Dict[str, str] = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            h = safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
            handles[fn] = h
            for kk in h.keys():
                key_to_shard[kk] = fn

    def get_raw(shard: str, key: str) -> torch.Tensor:
        actual = key_to_shard.get(key, shard)
        return handles[actual].get_tensor(key)

    def load_dense(name: str) -> Trellis2DLinear:
        entry = manifest["quantized"][name]
        packed = {pk: get_raw(entry["shard"], fk) for pk, fk in entry["keys"].items()}
        return Trellis2DLinear(packed, bias=None, dtype=torch.bfloat16, device=dev)

    def load_pass(name: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        sh = manifest["passthrough"][name]
        t = get_raw(sh, name)
        if dtype is not None:
            t = t.to(dtype)
        return t.to(dev, non_blocking=True).contiguous()

    def load_moe(name: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        entry = manifest["moe_quantized"][name]
        ks = entry["keys"]
        sh = entry["shard"]
        w = get_raw(sh, ks["W_packed"]).to(dev, non_blocking=True).contiguous()
        rs = get_raw(sh, ks["row_inv"]).to(dev, dtype=torch.float32, non_blocking=True).contiguous()
        s1 = get_raw(sh, ks["s1_k"]).to(dev, dtype=torch.float32, non_blocking=True).contiguous()
        s2 = get_raw(sh, ks["s2_k"]).to(dev, dtype=torch.float32, non_blocking=True).contiguous()
        meta = [int(x) for x in get_raw(sh, ks["meta"]).tolist()]
        return w, rs, s1, s2, meta

    k = nk.get_kernels(dev)
    t2d_fns = cuda_fns()
    fn_moe_grouped_i8 = get_moe_grouped_prefill_i8_fn(moe_bpw, device=dev)
    cbs = get_universal_codebooks(dev)
    moe_cb_u32 = cbs[moe_bpw].to(torch.float16).contiguous().view(torch.uint32).reshape(-1)
    moe_cb_i8_u16, moe_cb_scale = quantize_codebook_i8(moe_cb_u32)

    st = torch.cuda.current_stream(dev).cuda_stream
    B, T = chunks.shape
    H = cfg.dim
    P = T * cfg.moe_top_k

    # Embeddings
    emb_sh = manifest["passthrough"]["tok_embeddings.weight"]
    emb_cpu = get_raw(emb_sh, "tok_embeddings.weight").to(torch.bfloat16).contiguous()
    res_list = []
    for bi in range(B):
        emb = emb_cpu[chunks[bi]].to(dev).contiguous()
        res = torch.empty((T, 3, H), device=dev, dtype=torch.float32)
        nk.launch(k["wide_init_bf16"], ((H + 255) // 256, T, 1), (256, 1, 1), (emb, res, T, H), stream=st)
        res_list.append(res)
    del emb_cpu

    pending_list: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = [None] * B

    x = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    routed_in = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    xf = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    gdp_out = torch.empty((T, cfg.gdp_n_heads * cfg.gdp_v_dim), device=dev, dtype=torch.bfloat16)
    e_ids = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.int32)
    e_wts = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.float32)
    xp_w1 = torch.empty((T, cfg.moe_latent_dim), device=dev, dtype=torch.float16)
    xp_w1_i8 = torch.empty((T, cfg.moe_latent_dim), device=dev, dtype=torch.int8)
    xs_w1 = torch.empty((T,), device=dev, dtype=torch.float32)
    h_sorted = torch.empty((P, cfg.moe_expert_hidden_dim), device=dev, dtype=torch.bfloat16)
    xp_w2_i8 = torch.empty((P, cfg.moe_expert_hidden_dim), device=dev, dtype=torch.int8)
    xs_w2 = torch.empty((P,), device=dev, dtype=torch.float32)
    p_out = torch.empty((P, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)
    lat_sum = torch.empty((T, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)
    tok_base = torch.arange(T, device=dev, dtype=torch.int32).repeat_interleave(cfg.moe_top_k)
    offsets_buf = torch.zeros((cfg.moe_num_experts + 1,), device=dev, dtype=torch.int32)

    pat = cfg.pattern
    n_blk = 0
    for i, ch in enumerate(pat):
        if ch == "E":
            continue
        p = f"layers.{i}"
        has_moe = (i + 1 < len(pat) and pat[i + 1] == "E")

        if ch == "-":
            ffn_read = load_pass(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = load_pass(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = load_pass(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = load_pass(f"{p}.ffn_norm.weight", torch.bfloat16)
            ffn_w1 = load_dense(f"{p}.ffn.ffn.w1.weight")
            ffn_w2 = load_dense(f"{p}.ffn.ffn.w2.weight")
            for bi in range(B):
                pend = pending_list[bi]
                pw, pret, pupd, pext = pend if pend is not None else (None, None, None, None)
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext, ffn_read, ffn_norm, x, None, None, None,
                     1 if pend is not None else 0, 1, T, H),
                    stream=st,
                )
                h_ffn = ffn_w1(x)
                nk.launch(k["relu2_clamp_bf16"], ((h_ffn.numel() + 255) // 256, 1, 1), (256, 1, 1), (h_ffn, h_ffn.numel()), stream=st)
                y_ffn = ffn_w2(h_ffn)
                pending_list[bi] = (ffn_write, ffn_ret, y_ffn, None)
            del ffn_read, ffn_norm, ffn_w1, ffn_w2
            n_blk += 1
            continue

        attn_read = load_pass(f"{p}.attention_connection.reader.read_logit", torch.bfloat16)
        attn_write = load_pass(f"{p}.attention_connection.writer.write_logit", torch.bfloat16)
        attn_ret = load_pass(f"{p}.attention_connection.writer.discount.retention_logit", torch.bfloat16)
        attn_norm = load_pass(f"{p}.attention_norm.weight", torch.bfloat16)

        if ch == "M":
            wq = load_dense(f"{p}.attention.wq.weight")
            wk = load_dense(f"{p}.attention.wk.weight")
            wv = load_dense(f"{p}.attention.wv.weight")
            wg = load_dense(f"{p}.attention.wo_gate.weight")
            wo = load_dense(f"{p}.attention.wo.weight")
            q_conv = load_pass(f"{p}.attention.q_conv1d.weight", torch.bfloat16)
            k_conv = load_pass(f"{p}.attention.k_conv1d.weight", torch.bfloat16)
            v_conv = load_pass(f"{p}.attention.v_conv1d.weight", torch.bfloat16)
            wb = load_pass(f"{p}.attention.w_beta.weight", torch.bfloat16)
            wd = load_pass(f"{p}.attention.w_decay.weight", torch.bfloat16)
            wb_wd = torch.cat([wb, wd], dim=0).contiguous()
            del wb, wd
            a_log = load_pass(f"{p}.attention.decay.A_log", torch.bfloat16)
            dt_bias = load_pass(f"{p}.attention.decay.dt_bias", torch.bfloat16)
            o_norm = load_pass(f"{p}.attention.o_norm.weight", torch.bfloat16)
        else:
            wq = load_dense(f"{p}.attention.wq.weight")
            wk = load_dense(f"{p}.attention.wk.weight")
            wv = load_dense(f"{p}.attention.wv.weight")
            wo = load_dense(f"{p}.attention.wo.weight")

        if has_moe:
            ffn_read = load_pass(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = load_pass(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = load_pass(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = load_pass(f"{p}.ffn_norm.weight", torch.bfloat16)
            shortcut_read = load_pass(f"{p}.shortcut_moe_reader.read_logit", torch.bfloat16)
            shortcut_pre_norm = load_pass(f"{p}.shortcut_moe_pre_norm.weight", torch.bfloat16)
            gate_lin = load_dense(f"{p}.gate.weight")
            down_lin = load_dense(f"{p}.routed_expert_down_proj.weight")
            router_bias = load_pass(f"{p}.router_biases", torch.float32)
            latent_norm = load_pass(f"{p}.routed_expert_norm.weight", torch.bfloat16)
            up_proj = load_dense(f"{p}.routed_expert_up_proj.weight")
            sh_w1 = load_dense(f"{p}.shared_experts.w1.weight")
            sh_w2 = load_dense(f"{p}.shared_experts.w2.weight")
            w1_W, w1_rs, w1_s1, w1_s2, m1 = load_moe(f"{p}.experts.w1.weight")
            w2_W, w2_rs, w2_s1, w2_s2, m2 = load_moe(f"{p}.experts.w2.weight")

        for bi in range(B):
            pend = pending_list[bi]
            pw, pret, pupd, pext = pend if pend is not None else (None, None, None, None)
            has_w = 1 if pend is not None else 0
            if has_moe:
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext,
                     shortcut_read, shortcut_pre_norm, routed_in,
                     attn_read, attn_norm, x,
                     has_w, 2, T, H),
                    stream=st,
                )
                r_logits = gate_lin(routed_in)
                down_in = down_lin(routed_in)
                nk.launch(
                    k["route_norm_sigmoid_top10"], (T, 1, 1), (512, 1, 1),
                    (r_logits, router_bias, e_ids, e_wts, T, cfg.moe_routed_scale),
                    stream=st,
                )
            else:
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw, pret, pupd, pext,
                     attn_read, attn_norm, x, None, None, None,
                     has_w, 1, T, H),
                    stream=st,
                )

            if ch == "M":
                q = wq(x)
                kk = wk(x)
                v = wv(x)
                g = wg(x)
                bd = F.linear(x, wb_wd)
                beta_raw = bd[:, :72].contiguous()
                decay_raw = bd[:, 72:].contiguous()
                gdp_state = torch.zeros((cfg.gdp_n_heads, cfg.gdp_v_dim, cfg.gdp_qk_dim), device=dev, dtype=torch.float32)
                conv_q = torch.zeros((3, 3072), device=dev, dtype=torch.bfloat16)
                conv_k = torch.zeros((3, 9216), device=dev, dtype=torch.bfloat16)
                conv_v = torch.zeros((3, 4608), device=dev, dtype=torch.bfloat16)
                nk.launch(
                    k["causal_conv1d_qkv_silu_prefill_bf16"], (66, 1, 1), (256, 1, 1),
                    (q, q_conv, conv_q, kk, k_conv, conv_k, v, v_conv, conv_v, T),
                    stream=st,
                )
                nk.launch(
                    k["gdp_step_bf16"], (cfg.gdp_v_dim // 8, cfg.gdp_n_heads, 1), (256, 1, 1),
                    (q, kk, v, beta_raw, decay_raw, a_log, dt_bias, gdp_state, gdp_out, T, cfg.gdp_n_heads, cfg.gdp_v_dim),
                    stream=st,
                )
                nk.launch(
                    k["mamba2_gate_rmsnorm_bf16"], (T * cfg.gdp_n_heads, 1, 1), (cfg.gdp_v_dim, 1, 1),
                    (gdp_out, g, o_norm, T, cfg.gdp_n_heads, cfg.gdp_v_dim),
                    stream=st,
                )
                y_mix = wo(gdp_out)
                pend_mid = (attn_write, attn_ret, y_mix, None)
            else:
                q = wq(x)
                kk = wk(x)
                v = wv(x)
                q_4d = q.view(1, T, 16, 256).transpose(1, 2)
                k_4d = kk.view(1, 1, T, 256).expand(1, 16, T, 256)
                v_4d = v.view(1, 1, T, 256).expand(1, 16, T, 256)
                attn_out = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, is_causal=True, scale=0.0625)
                y_mix = wo(attn_out.transpose(1, 2).reshape(T, 4096))
                pend_mid = (attn_write, attn_ret, y_mix, None)

            if has_moe:
                pw2, pret2, pupd2, pext2 = pend_mid
                nk.launch(
                    k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
                    (res_list[bi], pw2, pret2, pupd2, pext2,
                     ffn_read, ffn_norm, xf, None, None, None,
                     1, 1, T, H),
                    stream=st,
                )
                sh_h = sh_w1(xf)
                nk.launch(k["relu2_clamp_bf16"], ((sh_h.numel() + 255) // 256, 1, 1), (256, 1, 1), (sh_h, sh_h.numel()), stream=st)
                y_shared = sh_w2(sh_h)

                e_flat = e_ids.reshape(-1)
                sorted_e, perm = torch.sort(e_flat)
                perm_i32 = perm.to(torch.int32)
                sorted_tok = tok_base[perm]
                counts = torch.bincount(sorted_e, minlength=cfg.moe_num_experts)
                offsets_buf[1:].copy_(torch.cumsum(counts, dim=0, dtype=torch.int32))

                n_blks_k1 = m1[2] // m1[3]
                nt_k1 = max(32, min(256, m1[3] // 2))
                nk.launch(
                    t2d_fns["rht_pre_gemm_bf16"], (T * n_blks_k1, 1, 1), (nt_k1, 1, 1),
                    (down_in, None, None, w1_s1, w1_s2, xp_w1, T, m1[2], m1[2], m1[3]),
                    smem=m1[3] * 4, stream=st,
                )
                nk.launch(
                    t2d_fns["fp16_to_i8_row_quant"], (T, 1, 1), (256, 1, 1),
                    (xp_w1, xp_w1_i8, xs_w1, T, m1[2]),
                    stream=st,
                )
                n_m_blks_1 = (((m1[1] + 31) // 32) + 3) // 4
                nk.launch(
                    fn_moe_grouped_i8, (n_m_blks_1, cfg.moe_num_experts, 1), (128, 1, 1),
                    (w1_W, moe_cb_i8_u16, w1_rs, xp_w1_i8, xs_w1, float(moe_cb_scale),
                     sorted_tok, None, offsets_buf, h_sorted,
                     m1[1], m1[2], cfg.moe_num_experts),
                    stream=st,
                )
                nk.launch(
                    k["expert_relu2_rht_i8"], (P, 1, 1), (256, 1, 1),
                    (h_sorted, w2_s1, w2_s2, xp_w2_i8, xs_w2, P, m2[2], m2[3]),
                    smem=m2[3] * 4, stream=st,
                )
                n_m_blks_2 = (((m2[1] + 31) // 32) + 3) // 4
                nk.launch(
                    fn_moe_grouped_i8, (n_m_blks_2, cfg.moe_num_experts, 1), (128, 1, 1),
                    (w2_W, moe_cb_i8_u16, w2_rs, xp_w2_i8, xs_w2, float(moe_cb_scale),
                     None, perm_i32, offsets_buf, p_out,
                     m2[1], m2[2], cfg.moe_num_experts),
                    stream=st,
                )
                nk.launch(
                    k["combine_latent_rmsnorm_bf16"], (T, 1, 1), (256, 1, 1),
                    (p_out, e_wts, latent_norm, lat_sum, T, cfg.moe_top_k, cfg.moe_latent_dim),
                    stream=st,
                )
                y_routed = up_proj(lat_sum)
                pending_list[bi] = (ffn_write, ffn_ret, y_shared, y_routed)
            else:
                pending_list[bi] = pend_mid

        del attn_read, attn_norm, wq, wk, wv, wo
        if ch == "M":
            del wg, q_conv, k_conv, v_conv, wb_wd, a_log, dt_bias, o_norm
        if has_moe:
            del ffn_read, ffn_norm, shortcut_read, shortcut_pre_norm, gate_lin, down_lin
            del router_bias, latent_norm, up_proj, sh_w1, sh_w2
            del w1_W, w1_rs, w1_s1, w1_s2, w2_W, w2_rs, w2_s1, w2_s2
        n_blk += 1

    readout_logit = load_pass("wide_residual_readout.read_logit", torch.bfloat16)
    final_norm = load_pass("norm.weight", torch.bfloat16)
    output_weight = load_pass("output.weight", torch.bfloat16)
    logits_chunks = []
    for bi in range(B):
        pw, pret, pupd, pext = pending_list[bi]  # type: ignore[misc]
        nk.launch(
            k["wide_write_read_bf16"], (T, 1, 1), (256, 1, 1),
            (res_list[bi], pw, pret, pupd, pext, readout_logit, final_norm, x, None, None, None, 1, 1, T, H),
            stream=st,
        )
        lg = F.linear(x[:-1], output_weight).cpu()
        logits_chunks.append(lg)

    handles.clear()
    del res_list, pending_list, readout_logit, final_norm, output_weight
    torch.cuda.empty_cache()
    gc.collect()
    print(f"[water moe={moe_bpw}] Finished streaming forward in {time.time() - t0:.1f}s", flush=True)
    return torch.cat(logits_chunks, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", default=DEFAULT_REF_DIR)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda")
    chunks = _load_heldout_chunks(os.path.join(args.ref_dir, "tekken.json"), args.parquet, n_chunks=2, n_ctx=1024)
    targets = chunks[:, 1:].reshape(-1)
    n_eval = int(targets.numel())
    print(f"[eval] Loaded {chunks.shape[0]}x{chunks.shape[1]} WikiText-2 held-out chunks ({n_eval} eval tokens)", flush=True)

    # 1. Native MXFP4+BF16 reference (cached in /tmp)
    ref_cache = "/tmp/nemochonk_wikitext2_2x1024_ref.pt"
    if os.path.isfile(ref_cache):
        print(f"[native] Loading cached reference from {ref_cache}...", flush=True)
        cached = torch.load(ref_cache, map_location="cpu", weights_only=False)
        ref_metrics = cached["ref_metrics"]
        ref_log_probs = cached["ref_log_probs"]
        ref_top1 = cached["ref_top1"]
        ref_top5 = cached["ref_top5"]
        print(f"[native] Cached PPL={ref_metrics['ppl']:.4f} nan={ref_metrics['has_nan_or_inf']}", flush=True)
    else:
        ref_logits = eval_streaming_native(args.ref_dir, chunks, dev)
        ref_metrics = _compute_metrics(ref_logits, targets)
        print(f"[native] PPL={ref_metrics['ppl']:.4f} nan={ref_metrics['has_nan_or_inf']}", flush=True)

        # Precompute reference log_probs, top1, top5 on CPU
        ref_lp_list = []
        ref_t1_list = []
        ref_t5_list = []
        for s in range(0, n_eval, 256):
            e = min(n_eval, s + 256)
            lg = ref_logits[s:e].to(dev, dtype=torch.float32)
            ref_lp_list.append(F.log_softmax(lg, dim=-1).cpu())
            ref_t1_list.append(lg.argmax(dim=-1).cpu())
            ref_t5_list.append(lg.topk(5, dim=-1).indices.cpu())
        ref_log_probs = torch.cat(ref_lp_list, dim=0)
        ref_top1 = torch.cat(ref_t1_list, dim=0)
        ref_top5 = torch.cat(ref_t5_list, dim=0)
        del ref_logits, ref_lp_list, ref_t1_list, ref_t5_list
        gc.collect()
        torch.save(
            {"ref_metrics": ref_metrics, "ref_log_probs": ref_log_probs, "ref_top1": ref_top1, "ref_top5": ref_top5},
            ref_cache,
        )

    # 2. Evaluate all 4 Water packs
    pack_results: List[Dict[str, Any]] = []
    for pcfg in PACKS:
        pdir = pcfg["local_dir"]
        name = pcfg["name"]
        moe_bpw = float(pcfg["moe_bpw"])
        print(f"\n[eval] Evaluating {name} ({pdir})...", flush=True)
        q_logits = eval_streaming_water(pdir, moe_bpw, chunks, dev)
        m = _compute_metrics(q_logits, targets, ref_log_probs=ref_log_probs, ref_top1=ref_top1, ref_top5=ref_top5)
        del q_logits
        gc.collect()
        disk_gib = round(_dir_safetensors_gib(pdir), 4)
        gpu_w_gib = round(_gpu_weights_gib(pdir), 4)
        entry = {
            "name": name,
            "local_dir": pdir,
            "avg_dense_bpw": 4.0,
            "moe_bpw": moe_bpw,
            "mode": 4,
            "disk_gib": disk_gib,
            "gpu_weights_gib": gpu_w_gib,
            "meas_kl_nats": m["meas_kl_nats"],
            "kl_p99_nats": m["kl_p99_nats"],
            "ppl": m["ppl"],
            "top1_pct": m["top1_pct"],
            "top5_pct": m["top5_pct"],
            "pinsker_top1_lb_pct": m["pinsker_top1_lb_pct"],
            "meas_tok_s": pcfg["meas_tok_s"],
            "has_nan_or_inf": m["has_nan_or_inf"],
        }
        pack_results.append(entry)
        print(
            f"  [{name}] disk={disk_gib:.2f} GiB | gpu_w={gpu_w_gib:.2f} GiB | "
            f"KL={m['meas_kl_nats']:.5f} | Top-1={m['top1_pct']:.2f}% | Top-5={m['top5_pct']:.2f}% | PPL={m['ppl']:.4f}",
            flush=True,
        )

    out = {
        "model": "NemoChonk-Nano-95B",
        "reference_dir": args.ref_dir,
        "protocol": "matched 2x1024 (2,046-token) WikiText-2 test split",
        "n_eval_tokens": n_eval,
        "source_gib": round(_dir_safetensors_gib(args.ref_dir), 2),
        "reference": {
            "format": "native_mxfp4_bf16",
            "ppl": ref_metrics["ppl"],
            "has_nan_or_inf": ref_metrics["has_nan_or_inf"],
            "note": "58.98 GiB native MXFP4+BF16 checkpoint exceeds 24 GB VRAM; reference computed with layer-by-layer streaming",
        },
        "packs": pack_results,
        "seconds": round(time.time() - t_start, 1),
    }
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {args.out_json} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()

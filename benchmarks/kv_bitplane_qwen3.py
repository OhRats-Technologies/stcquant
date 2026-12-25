#!/usr/bin/env python3
"""Benchmark lookup-free bit-plane + BMS + Cross-Layer K/V Water-Filling on Qwen3-4B
(WikiText-2) under SealKV's exact causal frame:
  - 128-token BF16 sink
  - 256-token BF16 recent window (exact causal query-tiled attention)
  - B=16 sealed blocks, RHT-128 + INT4 BMS (0.28125 bpw metadata, SealKV Eq. 10)
  - Compare Scalar INT, Uniform bit-plane, and Cross-Layer K/V Water-Filling bit-plane
    at exact matched budgets: 2.41 bpw (K2V2), 3.41 bpw (K4V2), 4.41 bpw (K4V4).
"""
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, apply_rotary_pos_emb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from water.kv.bitplane import (
    allocate_lagrangian,
    encode_reconstruct_bitplane,
    rht_fwd,
    rht_inv,
)

SINK = 128
WINDOW = 256
BLOCK_B = 16
SEED_RHT = 424242

NMSE_BITPLANE = {
    1: 0.2967,
    2: 0.0780,
    3: 0.0231,
    4: 0.00608,
    5: 0.00180,
    6: 0.000474,
}


def bms_int4_quantize_blocks(x_rot: torch.Tensor, B: int = BLOCK_B) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact SealKV Eq. 10 INT4 Block-Mean Subtraction on (H, T, D) where T % B == 0.
    Returns (residual e = x_rot - mu_hat, mu_hat expanded to (H, T, D))."""
    H, T, D = x_rot.shape
    nblk = T // B
    xb = x_rot.float().view(H, nblk, B, D)
    mu = xb.mean(dim=2)  # (H, nblk, D)
    m = (mu.abs().amax(dim=-1, keepdim=True) / 7.0).to(torch.bfloat16).float()
    u = torch.where(
        m > 0,
        torch.clamp(torch.round(mu / m.clamp_min(1e-30)) + 8.0, 0.0, 15.0),
        torch.full_like(mu, 8.0),
    )
    mu_hat = m * (u - 8.0)  # (H, nblk, D)
    mu_exp = mu_hat.unsqueeze(2).expand(H, nblk, B, D).reshape(H, T, D)
    e = x_rot.float() - mu_exp
    return e, mu_exp


def quant_scalar_int(e: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-token RTN INT quantization on (N, D)."""
    qmax = (1 << (bits - 1)) - 1
    if bits == 2:
        # 4 levels: {-1.5, -0.5, 0.5, 1.5} scaled by absmax / 1.5
        s = e.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 1.5
        q = torch.clamp(torch.round(e / s - 0.5) + 0.5, -1.5, 1.5)
        return q * s
    s = e.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / float(qmax)
    q = torch.clamp(torch.round(e / s), -qmax, qmax)
    return q * s


@torch.no_grad()
def seal_compress_kv(
    x: torch.Tensor,
    bits: int,
    codec: str,
    use_bms: bool = True,
) -> torch.Tensor:
    """Compress (1, H, T, D) KV tensor on sealed region [SINK, T_seal) using RHT + BMS + codec.
    Returns reconstructed (1, H, T, D) in BF16 (sink [0, SINK) stays exact)."""
    _, H, T, D = x.shape
    out = x.clone()
    # Seal all complete B-token blocks after SINK
    t_end = SINK + ((T - SINK) // BLOCK_B) * BLOCK_B
    if t_end <= SINK:
        return out
    seg = x[0, :, SINK:t_end, :]  # (H, Ts, D)
    Ts = t_end - SINK
    # Apply orthogonal RHT across D=128
    seg_rot = rht_fwd(seg.reshape(H * Ts, D).float(), D, SEED_RHT).reshape(H, Ts, D)
    if use_bms:
        e, mu_exp = bms_int4_quantize_blocks(seg_rot, BLOCK_B)
    else:
        e = seg_rot
        mu_exp = torch.zeros_like(seg_rot)

    e_2d = e.reshape(H * Ts, D)
    if codec == "int":
        e_hat_2d = quant_scalar_int(e_2d, bits)
    elif codec == "bitplane":
        # bit-plane on the already-rotated residual (fresh RHT per stage, joint Gram LS)
        e_hat_2d = encode_reconstruct_bitplane(
            e_2d, bits, b_rht=D, D_c=D,
            rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=False,
        ).float()
    else:
        raise ValueError(codec)

    rec_rot = (e_hat_2d.reshape(H, Ts, D) + mu_exp).reshape(H * Ts, D)
    rec = rht_inv(rec_rot, D, SEED_RHT).reshape(H, Ts, D).to(x.dtype)
    out[0, :, SINK:t_end, :] = rec
    return out


def tiled_sealkv_attention(
    q: torch.Tensor,      # (1, Hq, T, D)
    k_bf16: torch.Tensor, # (1, Hkv, T, D)
    v_bf16: torch.Tensor, # (1, Hkv, T, D)
    k_q: torch.Tensor,    # (1, Hkv, T, D)
    v_q: torch.Tensor,    # (1, Hkv, T, D)
    scaling: float,
    tile: int = 256,
) -> torch.Tensor:
    """Exact causal attention under SealKV's frame:
    For query tile [t0, t1), keys in [0, SINK) and [max(SINK, t0-WINDOW), t1) are BF16;
    keys in [SINK, max(SINK, t0-WINDOW)) are compressed (k_q, v_q)."""
    _, Hq, T, D = q.shape
    Hkv = k_bf16.shape[1]
    n_rep = Hq // Hkv
    out = torch.empty_like(q)

    def rep(x):
        if n_rep == 1:
            return x
        return x.unsqueeze(2).expand(1, Hkv, n_rep, x.shape[2], D).reshape(1, Hq, x.shape[2], D)

    k_b_rep, v_b_rep = rep(k_bf16), rep(v_bf16)
    k_q_rep, v_q_rep = rep(k_q), rep(v_q)

    for t0 in range(0, T, tile):
        t1 = min(T, t0 + tile)
        qt = q[:, :, t0:t1, :]  # (1, Hq, Lq, D)
        seal_end = max(SINK, t0 - WINDOW)
        if seal_end <= SINK:
            kt = k_b_rep[:, :, :t1, :]
            vt = v_b_rep[:, :, :t1, :]
        else:
            kt = torch.cat([k_b_rep[:, :, :SINK, :], k_q_rep[:, :, SINK:seal_end, :], k_b_rep[:, :, seal_end:t1, :]], dim=2)
            vt = torch.cat([v_b_rep[:, :, :SINK, :], v_q_rep[:, :, SINK:seal_end, :], v_b_rep[:, :, seal_end:t1, :]], dim=2)
        Lq = t1 - t0
        Lk = t1
        # Causal mask: query pos t0 + i can attend to key pos j <= t0 + i
        q_pos = torch.arange(t0, t1, device=q.device)[:, None]
        k_pos = torch.arange(0, Lk, device=q.device)[None, :]
        mask = k_pos <= q_pos  # (Lq, Lk)
        out[:, :, t0:t1, :] = F.scaled_dot_product_attention(
            qt, kt, vt, attn_mask=mask, scale=scaling, is_causal=False
        )
    return out


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda")
    model_id = "Qwen/Qwen3-4B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()
    n_layers = model.config.num_hidden_layers
    print(f"[kv] loaded {model_id} ({n_layers} layers) in {time.time()-t0:.1f}s", flush=True)

    # Load WikiText-2 test tokens -> 4 chunks x 4096 = 16,384 tokens
    pq_path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(pq_path)
    text = "\n\n".join(x for x in tbl["text"].to_pylist() if x.strip())
    all_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    seq_len = 4096
    n_chunks = 4
    chunks = [all_ids[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(device) for i in range(n_chunks)]
    print(f"[kv] prepared {n_chunks} x {seq_len} = {n_chunks*seq_len} WikiText-2 tokens", flush=True)

    # Pass 1: BF16 reference logits + collect per-layer post-BMS residual stats (zero external dataset:
    # computed purely on chunk 0 prompt statistics, then evaluated across all 4 chunks!)
    stats = {
        "k_var": np.zeros(n_layers, dtype=np.float64),
        "v_var": np.zeros(n_layers, dtype=np.float64),
        "q_norm2": np.zeros(n_layers, dtype=np.float64),
        "k_bms_drop": np.zeros(n_layers, dtype=np.float64),
        "v_bms_drop": np.zeros(n_layers, dtype=np.float64),
    }

    orig_forward = Qwen3Attention.forward
    state = {"mode": "ref", "plan_k": None, "plan_v": None, "codec": "bitplane", "use_bms": True, "collect_stats": False}

    def patched_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        L = self.layer_idx
        if state["collect_stats"]:
            # Measure post-BMS residual variance on sealed region of chunk 0
            _, H, T, D = k.shape
            t_end = SINK + ((T - SINK) // BLOCK_B) * BLOCK_B
            Ts = t_end - SINK
            kr = rht_fwd(k[0, :, SINK:t_end, :].reshape(H * Ts, D).float(), D, SEED_RHT).reshape(H, Ts, D)
            vr = rht_fwd(v[0, :, SINK:t_end, :].reshape(H * Ts, D).float(), D, SEED_RHT).reshape(H, Ts, D)
            ek, _ = bms_int4_quantize_blocks(kr, BLOCK_B)
            ev, _ = bms_int4_quantize_blocks(vr, BLOCK_B)
            stats["k_var"][L] = float((ek ** 2).mean().item())
            stats["v_var"][L] = float((ev ** 2).mean().item())
            stats["k_bms_drop"][L] = float(1.0 - (ek ** 2).mean().item() / (kr ** 2).mean().clamp_min(1e-12).item())
            stats["v_bms_drop"][L] = float(1.0 - (ev ** 2).mean().item() / (vr ** 2).mean().clamp_min(1e-12).item())
            stats["q_norm2"][L] = float((q.float() ** 2).sum(dim=-1).mean().item() / D)

        if state["mode"] == "ref":
            attn_output = tiled_sealkv_attention(q, k, v, k, v, self.scaling)
        else:
            bk = int(state["plan_k"][L])
            bv = int(state["plan_v"][L])
            kq = seal_compress_kv(k, bk, state["codec"], use_bms=state["use_bms"])
            vq = seal_compress_kv(v, bv, state["codec"], use_bms=state["use_bms"])
            attn_output = tiled_sealkv_attention(q, k, v, kq, vq, self.scaling)

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), None

    Qwen3Attention.forward = patched_forward

    # Reference pass
    ref_logp = []
    for ci, ch in enumerate(chunks):
        state["mode"] = "ref"
        state["collect_stats"] = (ci == 0)
        logits = model(ch, use_cache=False).logits[0, :-1].float()
        ref_logp.append(F.log_softmax(logits, dim=-1).cpu())
    state["collect_stats"] = False
    print(f"[kv] BF16 ref done at {time.time()-t0:.1f}s | BMS energy removed: K={stats['k_bms_drop'].mean()*100:.1f}%, V={stats['v_bms_drop'].mean()*100:.1f}%", flush=True)
    print(f"[kv] residual var ratio max/min: K={stats['k_var'].max()/stats['k_var'].min():.1f}x, V={stats['v_var'].max()/stats['v_var'].min():.1f}x", flush=True)

    def build_waterfill_plan(mean_bits: float, kv_mode: str = "qnorm") -> Tuple[List[int], List[int]]:
        """Allocate integer rates in {1..6} across all 2*L (K, V) streams at exact mean_bits budget."""
        cand = (1, 2, 3, 4, 5, 6)
        options = []
        for L in range(n_layers):
            if kv_mode == "qnorm":
                wk = stats["q_norm2"][L] * stats["k_var"][L]
                wv = stats["v_var"][L]
            elif kv_mode == "k4v1":
                wk = 4.0 * stats["k_var"][L]
                wv = stats["v_var"][L]
            elif kv_mode == "k8v1_sqrt":
                wk = 8.0 * math.sqrt(stats["k_var"][L])
                wv = math.sqrt(stats["v_var"][L])
            else:
                raise ValueError(kv_mode)
            options.append([(wk * NMSE_BITPLANE[r], float(r)) for r in cand])
            options.append([(wv * NMSE_BITPLANE[r], float(r)) for r in cand])
        budget = 2.0 * n_layers * mean_bits
        chosen, used, _ = allocate_lagrangian(options, budget)
        pk = [cand[chosen[2 * L]] for L in range(n_layers)]
        pv = [cand[chosen[2 * L + 1]] for L in range(n_layers)]
        return pk, pv

    # Evaluate arms: (name, codec, use_bms, plan_k, plan_v)
    arms = [
        ("INT-K2V2-BMS", "int", True, [2] * n_layers, [2] * n_layers),
        ("INT-K4V2-BMS", "int", True, [4] * n_layers, [2] * n_layers),
        ("INT-K4V4-BMS", "int", True, [4] * n_layers, [4] * n_layers),
        ("Bitplane-K2V2-BMS", "bitplane", True, [2] * n_layers, [2] * n_layers),
        ("Bitplane-K3V2-BMS", "bitplane", True, [3] * n_layers, [2] * n_layers),
        ("Bitplane-K4V2-BMS", "bitplane", True, [4] * n_layers, [2] * n_layers),
        ("Bitplane-K4V4-BMS", "bitplane", True, [4] * n_layers, [4] * n_layers),
        ("Bitplane-WF-2.0b-BMS", "bitplane", True, *build_waterfill_plan(2.0, "qnorm")),
        ("Bitplane-WF-3.0b-BMS", "bitplane", True, *build_waterfill_plan(3.0, "qnorm")),
        ("Bitplane-WF-4.0b-BMS", "bitplane", True, *build_waterfill_plan(4.0, "qnorm")),
        ("Bitplane-WFk4-2.0b-BMS", "bitplane", True, *build_waterfill_plan(2.0, "k4v1")),
        ("Bitplane-WFk4-3.0b-BMS", "bitplane", True, *build_waterfill_plan(3.0, "k4v1")),
        ("Bitplane-WFk4-4.0b-BMS", "bitplane", True, *build_waterfill_plan(4.0, "k4v1")),
    ]

    results = []
    # Score positions >= SINK + WINDOW (where sealed middle is active!) AND all positions
    for name, codec, use_bms, pk, pv in arms:
        ta = time.time()
        state["mode"] = "quant"
        state["codec"] = codec
        state["use_bms"] = use_bms
        state["plan_k"] = pk
        state["plan_v"] = pv

        kl_all_sum, kl_sealed_sum = 0.0, 0.0
        n_all, n_sealed = 0, 0
        t1_all, t1_sealed = 0, 0
        for ci, ch in enumerate(chunks):
            logits = model(ch, use_cache=False).logits[0, :-1].float()
            q_logp = F.log_softmax(logits, dim=-1)
            r_logp = ref_logp[ci].to(device)
            r_p = r_logp.exp()
            kl = (r_p * (r_logp - q_logp)).sum(dim=-1)
            eq = (logits.argmax(dim=-1) == r_logp.argmax(dim=-1))

            kl_all_sum += float(kl.sum().item())
            n_all += kl.numel()
            t1_all += int(eq.sum().item())

            # Sealed-active positions: pos >= SINK + WINDOW (384..4094)
            s_idx = SINK + WINDOW
            kl_sealed_sum += float(kl[s_idx:].sum().item())
            n_sealed += kl[s_idx:].numel()
            t1_sealed += int(eq[s_idx:].sum().item())

        mean_payload = 0.5 * (sum(pk) + sum(pv)) / n_layers
        stored_bpw = mean_payload + 0.125 + (0.28125 if use_bms else 0.0)
        rec = {
            "name": name,
            "codec": codec,
            "mean_payload_bits": round(mean_payload, 4),
            "stored_bits_per_val": round(stored_bpw, 4),
            "kl_all_x1e3": round(kl_all_sum / n_all * 1e3, 4),
            "kl_sealed_x1e3": round(kl_sealed_sum / n_sealed * 1e3, 4),
            "top1_all_pct": round(100.0 * t1_all / n_all, 3),
            "top1_sealed_pct": round(100.0 * t1_sealed / n_sealed, 3),
            "k_mean_bits": round(sum(pk) / n_layers, 3),
            "v_mean_bits": round(sum(pv) / n_layers, 3),
            "plan_k": pk,
            "plan_v": pv,
            "seconds": round(time.time() - ta, 1),
        }
        results.append(rec)
        print(
            f"  {name:20s} | {stored_bpw:5.2f} bpw (K={rec['k_mean_bits']:.2f}, V={rec['v_mean_bits']:.2f}) | "
            f"KL_all={rec['kl_all_x1e3']:7.3f}e-3  KL_sealed={rec['kl_sealed_x1e3']:7.3f}e-3 | "
            f"Top1_sealed={rec['top1_sealed_pct']:6.2f}% ({rec['seconds']:.1f}s)",
            flush=True,
        )

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen3_4b_kv_bitplane.json")
    json.dump({
        "model": model_id,
        "dataset": "WikiText-2 test (4 x 4096 = 16,384 tokens)",
        "frame": {"sink": SINK, "window": WINDOW, "block_B": BLOCK_B, "bms": "INT4 SealKV Eq.10 (0.28125 bpw)"},
        "sealkv_table6_qwen3_4b_ref": {
            "K4V4_4.41bpw_kl_x1e3": 1.797,
            "K4V2_3.41bpw_kl_x1e3": 5.803,
        },
        "bms_energy_removed_pct": {
            "k_mean": round(stats["k_bms_drop"].mean() * 100, 2),
            "v_mean": round(stats["v_bms_drop"].mean() * 100, 2),
        },
        "results": results,
    }, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

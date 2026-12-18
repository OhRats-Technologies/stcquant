#!/usr/bin/env python3
"""Single-pass breakthrough sweep on Qwen4-35B-A3B with BOTH exact matched 2,046-token
llama.cpp protocol metrics (directly comparable to Unsloth UD-Q4/Q5/Q6_K_XL) and full
4,094-token WikiText-103 metrics.

Tests three zero-external-dataset breakthroughs in one 40-layer pass:
  1. p_self variable-rate F2BP-{1,2} across Low/Mid/Upper-Mid (20 GB to 44 GB) vs uniform F2BP-{1,2}.
  2. Exact lossless BF16 prefix (Engram + Dense + K early layers, 10.50 bpw verified)
     + p_self F2BP-{1,2} tail strictly under Unsloth UD-Q6_K_XL (52.21 GB) and UD-Q8_K_XL (62.3 GB).
  3. Direct matched-protocol evaluation of key uniform F2BP-{1,2} and Hybrid-K18 baselines.
"""
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import (
    ENGRAM_NUMEL,
    ENGRAM_TOTAL_ROWS,
    NUM_EXPERTS,
    NUM_LAYERS,
    Qwen4StreamingHarness,
    build_piso_routed_plan,
    eval_metrics_rich,
)
from benchmarks.run_qwen4_frontier_batched import (
    CRITICAL_DENSE,
    _solve_gram_recon_f16,
    classify_dense,
)
from stcquant.f2bp_codec import (
    _encode_single_stage,
    allocate_lagrangian,
    encode_reconstruct_f2bp,
    f2bp_tensor_bytes,
    int_rot_tensor_bytes,
    largest_pow2_divisor,
    quant_int_rot,
    rht_fwd,
    rht_inv,
)

# Verified lossless BF16 packed byte sizes from benchmarks/results/qwen4_hybrid_packed_size.json (0 mismatches)
EXACT_ENGRAM_BYTES = 26_800_982_925
EXACT_DENSE_EMBED_BYTES = 3_777_664_133
EXACT_ROUTED_PER_LAYER_BYTES = int(round(19_028_240_511 / 18.0))  # 1,057,124,473 B/layer (10.5016 bpw)

NMSE_F2BP = {
    1: 0.2967,
    2: 0.0780,
    3: 0.0231,
    4: 0.00608,
    5: 0.00180,
    6: 0.000474,
}


def build_tail_pself_plan(
    p_self: np.ndarray,
    exact_prefix_k: int,
    tail_budget_bytes: float,
    candidate_rates: Tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    alpha_exp: float = 0.5,
) -> np.ndarray:
    """Plan with layers 0..exact_prefix_k-1 set to 16 (exact BF16) and tail allocated by p_self."""
    plan = np.full((NUM_LAYERS, NUM_EXPERTS), 16, dtype=np.int32)
    tail_layers = NUM_LAYERS - exact_prefix_k
    if tail_layers <= 0:
        return plan
    bytes_per_exp = {
        R: f2bp_tensor_bytes(1024 * 2048, 1024, R) + f2bp_tensor_bytes(2048 * 512, 2048, R)
        for R in candidate_rates
    }
    options = []
    for L in range(exact_prefix_k, NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            gamma = float(p_self[L, e]) ** alpha_exp
            options.append([(gamma * NMSE_F2BP[R], float(bytes_per_exp[R])) for R in candidate_rates])
    chosen, _, _ = allocate_lagrangian(options, tail_budget_bytes)
    idx = 0
    for L in range(exact_prefix_k, NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            plan[L, e] = candidate_rates[chosen[idx]]
            idx += 1
    return plan


def eval_matched_2046(ref_logits: List[torch.Tensor], q_logits: List[torch.Tensor], targets: List[torch.Tensor]) -> Dict[str, float]:
    """Exact 2,046-token matched llama.cpp protocol: rows 1024..2046 of each 2,048-token chunk."""
    ref_sub = [r[1024:2047] for r in ref_logits]
    q_sub = [q[1024:2047] for q in q_logits]
    tgt_sub = [t[1024:2047] for t in targets]
    m = eval_metrics_rich(ref_sub, q_sub, tgt_sub)
    return {
        "matched_tokens": m["tokens"],
        "matched_kl_mean": m["kl_mean"],
        "matched_kl_p99": m["kl_p99"],
        "matched_top1_agreement": m["top1_agreement"],
        "matched_top5_agreement": m["top5_agreement"],
        "matched_topp_agreement": m["topp_agreement"],
        "matched_ppl_ref": m["ppl_ref"],
        "matched_ppl_quant": m["ppl_quant"],
    }


@torch.no_grad()
def encode_progressive_routed_1to6(W_cpu: torch.Tensor, device: torch.device) -> Dict[int, torch.Tensor]:
    """Incrementally encode (256, M, K) BF16 tensor into rates {1, 2, 3, 4, 5, 6} + exact 16."""
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {R: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu") for R in (1, 2, 3, 4, 5, 6)}
    out[16] = W_cpu

    e_step = 16 if K == 2048 else 32
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        ne = e1 - e0
        N = ne * M
        wf = W_cpu[e0:e1].to(device, dtype=torch.float32).reshape(N, K)
        row_sign = torch.where((torch.arange(N, device=device) & 1) == 0, 1.0, -1.0)[:, None]
        wfs = wf * row_sign

        # Stage 1 seed 1: R=1 and R=2
        so1 = 100003 * 1
        Wr1 = rht_fwd(wfs, b_rht, so1)
        sc1_1, U1_1 = _encode_single_stage(Wr1, 1, D_use, balanced=True)
        V1_1 = rht_inv(U1_1, b_rht, so1)
        out[1][e0:e1] = ((sc1_1[:, None] * V1_1) * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        del sc1_1, U1_1, V1_1

        sc1, U1 = _encode_single_stage(Wr1, 2, D_use, balanced=True)
        V1 = rht_inv(U1, b_rht, so1)
        rec2 = sc1[:, None] * V1
        out[2][e0:e1] = (rec2 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        res1 = wfs - rec2
        del Wr1, U1, rec2

        # Stage 2 seed 2: R=3 [2,1] and R=4 [2,2]
        so2 = 100003 * 2
        Wr2 = rht_fwd(res1, b_rht, so2)
        _, U2_1 = _encode_single_stage(Wr2, 1, D_use, balanced=True)
        V2_1 = rht_inv(U2_1, b_rht, so2)
        rec3 = _solve_gram_recon_f16(wfs, [V1, V2_1])
        out[3][e0:e1] = (rec3 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        del U2_1, V2_1, rec3

        _, U2 = _encode_single_stage(Wr2, 2, D_use, balanced=True)
        V2 = rht_inv(U2, b_rht, so2)
        rec4 = _solve_gram_recon_f16(wfs, [V1, V2])
        out[4][e0:e1] = (rec4 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        res2 = wfs - rec4
        del Wr2, U2, rec4

        # Stage 3 seed 3: R=5 [2,2,1] and R=6 [2,2,2]
        so3 = 100003 * 3
        Wr3 = rht_fwd(res2, b_rht, so3)
        _, U3_1 = _encode_single_stage(Wr3, 1, D_use, balanced=True)
        V3_1 = rht_inv(U3_1, b_rht, so3)
        rec5 = _solve_gram_recon_f16(wfs, [V1, V2, V3_1])
        out[5][e0:e1] = (rec5 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        del U3_1, V3_1, rec5

        _, U3 = _encode_single_stage(Wr3, 2, D_use, balanced=True)
        V3 = rht_inv(U3, b_rht, so3)
        rec6 = _solve_gram_recon_f16(wfs, [V1, V2, V3])
        out[6][e0:e1] = (rec6 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        del Wr3, U3, V3, rec6, res2, V2, V1, res1, wf, wfs, row_sign

    return out


def assemble_layer_from_plan(bank: Dict[int, torch.Tensor], plan_L: np.ndarray, device: torch.device) -> torch.Tensor:
    uniq = np.unique(plan_L)
    if len(uniq) == 1:
        return bank[int(uniq[0])].to(device, dtype=torch.bfloat16)
    first = bank[int(uniq[0])]
    out = torch.empty_like(first, dtype=torch.bfloat16, device=device)
    for r in uniq:
        idx = torch.from_numpy(np.where(plan_L == r)[0])
        out[idx] = bank[int(r)][idx].to(device, dtype=torch.bfloat16)
    return out


def plan_routed_bytes(plan: np.ndarray) -> int:
    total = 0
    for L in range(NUM_LAYERS):
        if np.all(plan[L] == 16):
            total += EXACT_ROUTED_PER_LAYER_BYTES
        else:
            for e in range(NUM_EXPERTS):
                r = int(plan[L, e])
                if r == 16:
                    total += int(round(EXACT_ROUTED_PER_LAYER_BYTES / NUM_EXPERTS))
                else:
                    total += f2bp_tensor_bytes(1024 * 2048, 1024, r) + f2bp_tensor_bytes(2048 * 512, 2048, r)
    return total


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    def uniform_plan(r: int) -> np.ndarray:
        return np.full((NUM_LAYERS, NUM_EXPERTS), r, dtype=np.int32)

    def pself_full_plan(mean_r: float, alpha: float = 0.5) -> np.ndarray:
        # Exact target routed bytes corresponding to mean_r bpw
        b_lo = f2bp_tensor_bytes(1024 * 2048, 1024, int(math.floor(mean_r))) + f2bp_tensor_bytes(2048 * 512, 2048, int(math.floor(mean_r)))
        b_hi = f2bp_tensor_bytes(1024 * 2048, 1024, int(math.ceil(mean_r))) + f2bp_tensor_bytes(2048 * 512, 2048, int(math.ceil(mean_r)))
        frac = mean_r - math.floor(mean_r)
        budget = NUM_LAYERS * NUM_EXPERTS * (b_lo * (1.0 - frac) + b_hi * frac)
        return build_piso_routed_plan(p_self, float(budget), candidate_rates=(1, 2, 3, 4, 5, 6), alpha_exp=alpha)

    def hybrid_k18_plan() -> np.ndarray:
        pl = np.full((NUM_LAYERS, NUM_EXPERTS), 16, dtype=np.int32)
        pl[18:29, :] = 6
        pl[29:40, :] = 5
        return pl

    # Configs: (name, routed_plan, engram_rate (16=exact), trunk_profile)
    # trunk_profile: 'prot_int6_emb8', 'prot_int8_emb8', 'law2_emb_bf16', 'bf16_exact_pack'
    configs = [
        # --- Low/Mid: uniform vs p_self at matched bytes ---
        ("Uniform-G3D3E2", uniform_plan(3), 2, "prot_int6_emb8"),
        ("Pself-G3D3E2-A0.5", pself_full_plan(3.0, 0.5), 2, "prot_int6_emb8"),
        ("Uniform-G4D4E2", uniform_plan(4), 2, "prot_int6_emb8"),
        ("Pself-G4D4E2-A0.5", pself_full_plan(4.0, 0.5), 2, "prot_int6_emb8"),
        # --- Q4 tier (~34.5-36.0 GB vs Unsloth UD-Q4_K_XL 36.24 GB: 0.04354 / 90.47%) ---
        ("Uniform-G5D5E4", uniform_plan(5), 4, "prot_int8_emb8"),
        ("Pself-Q4-R5E4-A0.5", pself_full_plan(5.0, 0.5), 4, "prot_int8_emb8"),
        ("Pself-Q4-R5.3E4-A0.5", pself_full_plan(5.3, 0.5), 4, "prot_int8_emb8"),
        # --- Q5 tier (~41-43 GB vs Unsloth UD-Q5_K_XL 43.20 GB: 0.03434 / 91.45%) ---
        ("Uniform-G6D6E5-Law2", uniform_plan(6), 5, "law2_emb_bf16"),
        ("Pself-Q5-R5.6E4-BF16T", pself_full_plan(5.6, 0.5), 4, "bf16_exact_pack"),
        ("Pself-Q5-R5.8E5-BF16T", pself_full_plan(5.8, 0.5), 5, "bf16_exact_pack"),
        # --- Q6 tier (<=52.0 GB vs Unsloth UD-Q6_K_XL 52.21 GB: 0.03202 / 91.89%) ---
        # Exact Engram (26.80G) + Exact Dense (3.78G) + K exact layers + p_self F2BP tail!
        ("Hybrid-Q6-K6-PselfR4.2", build_tail_pself_plan(p_self, 6, 14.5e9, alpha_exp=0.5), 16, "bf16_exact_pack"),
        ("Hybrid-Q6-K10-PselfR3.5", build_tail_pself_plan(p_self, 10, 10.6e9, alpha_exp=0.5), 16, "bf16_exact_pack"),
        ("Hybrid-Q6-K12-PselfR3.0", build_tail_pself_plan(p_self, 12, 8.5e9, alpha_exp=0.5), 16, "bf16_exact_pack"),
        # --- Q8 tier (~62.1 GB vs Unsloth Q8_K_XL 62.3 GB) ---
        ("Hybrid-K18-11R6-11R5", hybrid_k18_plan(), 16, "bf16_exact_pack"),
    ]

    # Precompute Engram tables
    eng_rates = sorted({c[2] for c in configs})
    engram_tables = {}
    for r in eng_rates:
        if r == 16:
            engram_tables[16] = h.engram_orig_cpu.to(h.device)
        else:
            engram_tables[r] = encode_reconstruct_f2bp(
                h.engram_orig_cpu.to(h.device), r, b_rht=128, D_c=128,
                rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
            )
    print(f"[matched] encoded Engram rates {eng_rates} at {time.time()-t0:.1f}s", flush=True)

    # Precompute quantized trunk weights
    q_int8, q_int6 = {}, {}
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        orig = h.trunk_orig_cpu[mk].to(h.device)
        q_int8[mk] = quant_int_rot(orig, 8, group_size=0, rotate=False).cpu()
        q_int6[mk] = quant_int_rot(orig, 6, group_size=128, rotate=True).cpu()
        del orig
    torch.cuda.empty_cache()

    def trunk_mode_for_key(profile: str, mk: str) -> str:
        if profile == "bf16_exact_pack":
            return "bf16"
        if profile == "law2_emb_bf16":
            if mk == "model.embed_tokens.weight":
                return "bf16"
            if mk == "lm_head.weight":
                return "int8"
            return "bf16" if classify_dense(mk) in CRITICAL_DENSE else "int8"
        if mk in ("model.embed_tokens.weight", "lm_head.weight"):
            return "int8"
        if classify_dense(mk) in CRITICAL_DENSE:
            return "bf16"
        return "int6rot" if profile == "prot_int6_emb8" else "int8"

    def get_trunk_w(profile: str, mk: str) -> torch.Tensor:
        md = trunk_mode_for_key(profile, mk)
        if md == "bf16":
            return h.trunk_orig_cpu[mk]
        elif md == "int8":
            return q_int8[mk]
        return q_int6[mk]

    def trunk_bytes_for_profile(profile: str) -> int:
        if profile == "bf16_exact_pack":
            return EXACT_DENSE_EMBED_BYTES
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode_for_key(profile, mk)
            if md == "bf16":
                tb += t.numel() * 2
            elif md == "int8":
                tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0)
            else:
                tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
        return tb

    layer_dense_keys = {L: [] for L in range(NUM_LAYERS)}
    extra_dense_keys = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense_keys[int(mk.split(".")[2])].append(mk)
        else:
            extra_dense_keys.append(mk)

    # Masks & RoPE
    pos_embs, attn_masks, conv_masks, ple_ids_list = [], [], [], []
    for ch in h.chunks:
        inp = ch.to(h.device)
        emb = h.model.model.embed_tokens(inp)
        seq_len = emb.shape[1]
        pos_ids = torch.arange(seq_len, device=h.device).view(1, 1, -1).expand(3, 1, -1)
        mask_kwargs = {"config": h.text_cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        c_map = {
            "indexed_attention": create_compression_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        cm = c_map.get("linear_attention")
        ple_ids = inp
        if cm is not None:
            eos_id = h.text_cfg.eos_token_id
            eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
            ple_ids = torch.where(cm.bool(), ple_ids, eos_id)
        pos_embs.append(h.model.model.rotary_emb(emb, pos_ids))
        attn_masks.append(c_map["indexed_attention"])
        conv_masks.append(cm)
        ple_ids_list.append(ple_ids)

    # Initial hidden states
    h_states = {}
    for name, _, _, prof in configs:
        h._set_trunk_param("model.embed_tokens.weight", get_trunk_w(prof, "model.embed_tokens.weight").to(h.device))
        h_states[name] = []
        for ch in h.chunks:
            emb = h.model.model.embed_tokens(ch.to(h.device))
            h_states[name].append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    print(f"[matched] starting 40-layer pass for {len(configs)} configs", flush=True)
    t_pass = time.time()
    for L in range(NUM_LAYERS):
        tl = time.time()
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        w_gu_cpu = h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu)
        w_dn_cpu = h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn)

        gu_bank = encode_progressive_routed_1to6(w_gu_cpu, h.device)
        dn_bank = encode_progressive_routed_1to6(w_dn_cpu, h.device)
        lyr = h.model.model.layers[L]

        for name, plan, r_eng, prof in configs:
            q_gu = assemble_layer_from_plan(gu_bank, plan[L], h.device)
            q_dn = assemble_layer_from_plan(dn_bank, plan[L], h.device)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
            for mk in layer_dense_keys[L]:
                h._set_trunk_param(mk, get_trunk_w(prof, mk).to(h.device))
            if L == 1:
                h.engram_active_gpu = engram_tables[r_eng]
            for ci in range(len(h.chunks)):
                h._active_chunk_idx = ci
                h_states[name][ci] = lyr(
                    h_states[name][ci].to(h.device),
                    position_embeddings=pos_embs[ci],
                    attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci],
                    cache=None,
                    ple_input_ids=ple_ids_list[ci],
                ).cpu()
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn

        del gu_bank, dn_bank, w_gu_cpu, w_dn_cpu
        if (L + 1) % 4 == 0 or L == 0:
            elapsed = time.time() - t_pass
            eta = elapsed / (L + 1) * (NUM_LAYERS - L - 1)
            print(f"[matched] L{L+1:2d}/{NUM_LAYERS} ({time.time()-tl:.1f}s) | elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    print("\n=== MATCHED 2,046-TOKEN & FULL 4,094-TOKEN BREAKTHROUGH RESULTS ===", flush=True)
    results = []
    for name, plan, r_eng, prof in configs:
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, get_trunk_w(prof, mk).to(h.device))
        h._set_trunk_param("lm_head.weight", get_trunk_w(prof, "lm_head.weight").to(h.device))
        q_logits = []
        for ci in range(len(h.chunks)):
            hh = h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device))
            q_logits.append(h.model.lm_head(hh)[0, :-1].to(torch.bfloat16).cpu())
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        m_match = eval_matched_2046(h.ref_logits, q_logits, h.targets)

        routed_b = plan_routed_bytes(plan)
        engram_b = EXACT_ENGRAM_BYTES if r_eng == 16 else f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, r_eng)
        trunk_b = trunk_bytes_for_profile(prof)
        text_b = routed_b + engram_b + trunk_b + h.other_unquant_bytes
        hist = {int(r): int((plan == r).sum()) for r in np.unique(plan)}

        rec = {
            "name": name,
            "size_gb": text_b / 1e9,
            "routed_gb": routed_b / 1e9,
            "engram_gb": engram_b / 1e9,
            "trunk_gb": trunk_b / 1e9,
            "r_eng": r_eng,
            "trunk_profile": prof,
            "plan_hist": hist,
            **m_full,
            **m_match,
        }
        results.append(rec)
        print(
            f"  {name:24s} | {rec['size_gb']:5.2f}G | "
            f"MATCH(2046): KL={rec['matched_kl_mean']:.5f} Top1={rec['matched_top1_agreement']*100:6.2f}% | "
            f"FULL(4094): KL={rec['kl_mean']:.5f} Top1={rec['top1_agreement']*100:6.2f}%",
            flush=True,
        )

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    json.dump({
        "protocol": "Exact matched 2,046-token llama.cpp subset (rows 1024..2046 per chunk) + full 4,094-token WikiText-103",
        "unsloth_matched_reference": {
            "UD-Q4_K_XL": {"size_gb": 36.239, "matched_kl_mean": 0.043540, "matched_top1_percent": 90.469},
            "UD-Q5_K_XL": {"size_gb": 43.199, "matched_kl_mean": 0.034336, "matched_top1_percent": 91.447},
            "UD-Q6_K_XL": {"size_gb": 52.211, "matched_kl_mean": 0.032015, "matched_top1_percent": 91.887},
        },
        "results": results,
    }, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

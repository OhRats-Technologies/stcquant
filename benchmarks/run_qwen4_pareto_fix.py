#!/usr/bin/env python3
"""Verify the two new ParetoSolver.lean theorems on Qwen4-35B-A3B:
  1. Floor-saturated Engram skipping (`floor_saturated_never_lagrangian_optimal`):
     keep Engram at E3 (8.32 GB) + promote trunk to lossless BF16 (3.78 GB) at >= 30 GB.
  2. Uncapped p_self water-filling (`box_cap_strictly_suboptimal`):
     lift the routed cap from R_max = 6 to R_max = 8 across 30 to 51.4 GB.

Appends results to benchmarks/results/qwen4_breakthrough_matched_2046.json and
regenerates benchmarks/results/f2bp_vs_unsloth.{png,svg}.
"""
import json
import os
import subprocess
import sys
import time
from typing import Dict

import numpy as np
import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import (
    ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, NUM_EXPERTS, NUM_LAYERS,
    Qwen4StreamingHarness, eval_metrics_rich,
)
from benchmarks.run_qwen4_frontier_batched import _solve_gram_recon_f16
from benchmarks.run_qwen4_breakthrough_matched import (
    EXACT_DENSE_EMBED_BYTES, EXACT_ENGRAM_BYTES,
    assemble_layer_from_plan, eval_matched_2046, plan_routed_bytes,
)
from stcquant.f2bp_codec import (
    _encode_single_stage, encode_reconstruct_f2bp,
    f2bp_tensor_bytes, largest_pow2_divisor, rht_fwd, rht_inv,
)
from stcquant.pareto_solver import solve_pareto_plan


@torch.no_grad()
def encode_progressive_routed_1to8(W_cpu: torch.Tensor, device: torch.device, needed_rates) -> Dict[int, torch.Tensor]:
    """Incrementally encode (256, M, K) BF16 tensor into requested rates in {1..8} + exact 16."""
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    need = set(int(r) for r in needed_rates if r != 16)
    max_r = max(need) if need else 0
    out = {R: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu") for R in need}
    out[16] = W_cpu
    if max_r == 0:
        return out

    e_step = 16 if K == 2048 else 32
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        ne = e1 - e0
        N = ne * M
        wf = W_cpu[e0:e1].to(device, dtype=torch.float32).reshape(N, K)
        row_sign = torch.where((torch.arange(N, device=device) & 1) == 0, 1.0, -1.0)[:, None]
        wfs = wf * row_sign

        # Stage 1: R=1, R=2
        so1 = 100003 * 1
        Wr1 = rht_fwd(wfs, b_rht, so1)
        if 1 in need:
            sc1_1, U1_1 = _encode_single_stage(Wr1, 1, D_use, balanced=True)
            V1_1 = rht_inv(U1_1, b_rht, so1)
            out[1][e0:e1] = ((sc1_1[:, None] * V1_1) * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del sc1_1, U1_1, V1_1
        sc1, U1 = _encode_single_stage(Wr1, 2, D_use, balanced=True)
        V1 = rht_inv(U1, b_rht, so1)
        rec2 = sc1[:, None] * V1
        if 2 in need:
            out[2][e0:e1] = (rec2 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        res1 = wfs - rec2
        del Wr1, U1, rec2

        if max_r <= 2:
            del res1, V1, wf, wfs, row_sign
            continue

        # Stage 2: R=3, R=4
        so2 = 100003 * 2
        Wr2 = rht_fwd(res1, b_rht, so2)
        if 3 in need:
            _, U2_1 = _encode_single_stage(Wr2, 1, D_use, balanced=True)
            V2_1 = rht_inv(U2_1, b_rht, so2)
            rec3 = _solve_gram_recon_f16(wfs, [V1, V2_1])
            out[3][e0:e1] = (rec3 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del U2_1, V2_1, rec3
        _, U2 = _encode_single_stage(Wr2, 2, D_use, balanced=True)
        V2 = rht_inv(U2, b_rht, so2)
        rec4 = _solve_gram_recon_f16(wfs, [V1, V2])
        if 4 in need:
            out[4][e0:e1] = (rec4 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        res2 = wfs - rec4
        del Wr2, U2, rec4, res1

        if max_r <= 4:
            del res2, V2, V1, wf, wfs, row_sign
            continue

        # Stage 3: R=5, R=6
        so3 = 100003 * 3
        Wr3 = rht_fwd(res2, b_rht, so3)
        if 5 in need:
            _, U3_1 = _encode_single_stage(Wr3, 1, D_use, balanced=True)
            V3_1 = rht_inv(U3_1, b_rht, so3)
            rec5 = _solve_gram_recon_f16(wfs, [V1, V2, V3_1])
            out[5][e0:e1] = (rec5 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del U3_1, V3_1, rec5
        _, U3 = _encode_single_stage(Wr3, 2, D_use, balanced=True)
        V3 = rht_inv(U3, b_rht, so3)
        rec6 = _solve_gram_recon_f16(wfs, [V1, V2, V3])
        if 6 in need:
            out[6][e0:e1] = (rec6 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        res3 = wfs - rec6
        del Wr3, U3, rec6, res2

        if max_r <= 6:
            del res3, V3, V2, V1, wf, wfs, row_sign
            continue

        # Stage 4: R=7 [2,2,2,1] and R=8 [2,2,2,2]
        so4 = 100003 * 4
        Wr4 = rht_fwd(res3, b_rht, so4)
        if 7 in need:
            _, U4_1 = _encode_single_stage(Wr4, 1, D_use, balanced=True)
            V4_1 = rht_inv(U4_1, b_rht, so4)
            rec7 = _solve_gram_recon_f16(wfs, [V1, V2, V3, V4_1])
            out[7][e0:e1] = (rec7 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del U4_1, V4_1, rec7
        if 8 in need:
            _, U4 = _encode_single_stage(Wr4, 2, D_use, balanced=True)
            V4 = rht_inv(U4, b_rht, so4)
            rec8 = _solve_gram_recon_f16(wfs, [V1, V2, V3, V4])
            out[8][e0:e1] = (rec8 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del U4, V4, rec8
        del Wr4, res3, V3, V2, V1, wf, wfs, row_sign

    return out


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    targets_gb = [
        ("Solver-30G", 30.4),
        ("Solver-34G", 34.4),
        ("Solver-36G", 35.7),
        ("Solver-39G", 39.0),
        ("Solver-42G", 42.0),
        ("Solver-51G", 51.4),
    ]
    plans = [solve_pareto_plan(gb, p_self, alpha_exp=0.5, name=nm) for nm, gb in targets_gb]
    for pl in plans:
        hist = {int(r): int((pl.routed_plan == r).sum()) for r in np.unique(pl.routed_plan)}
        print(f"[solver] {pl.name:12s} | target={pl.target_gb:4.1f}G pred={pl.predicted_gb:5.2f}G "
              f"eng=E{pl.engram_rate} K={pl.exact_prefix_k} trunk={pl.trunk_profile} hist={hist}", flush=True)

    # All configs here use bf16_exact_pack trunk! Keep exact BF16 trunk loaded on GPU.
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        h._set_trunk_param(mk, h.trunk_orig_cpu[mk].to(h.device))

    engram_tables = {
        3: encode_reconstruct_f2bp(
            h.engram_orig_cpu.to(h.device), 3, b_rht=128, D_c=128,
            rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
        ),
        16: h.engram_orig_cpu.to(h.device),
    }
    print(f"[solver] encoded Engram [3, 16] at {time.time()-t0:.1f}s", flush=True)

    pos_embs, attn_masks, conv_masks, ple_ids_list, init_states = [], [], [], [], []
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
        init_states.append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    h_states = {pl.name: [s.clone() for s in init_states] for pl in plans}

    t_pass = time.time()
    for L in range(NUM_LAYERS):
        tl = time.time()
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        needed_L = set()
        for pl in plans:
            needed_L.update(int(r) for r in np.unique(pl.routed_plan[L]))
        gu_bank = encode_progressive_routed_1to8(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), h.device, needed_L)
        dn_bank = encode_progressive_routed_1to8(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), h.device, needed_L)
        lyr = h.model.model.layers[L]

        for pl in plans:
            q_gu = assemble_layer_from_plan(gu_bank, pl.routed_plan[L], h.device)
            q_dn = assemble_layer_from_plan(dn_bank, pl.routed_plan[L], h.device)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
            if L == 1:
                h.engram_active_gpu = engram_tables[pl.engram_rate]
            for ci in range(len(h.chunks)):
                h._active_chunk_idx = ci
                h_states[pl.name][ci] = lyr(
                    h_states[pl.name][ci].to(h.device),
                    position_embeddings=pos_embs[ci],
                    attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci],
                    cache=None,
                    ple_input_ids=ple_ids_list[ci],
                ).cpu()
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn
        del gu_bank, dn_bank
        if (L + 1) % 8 == 0 or L == 0:
            elapsed = time.time() - t_pass
            eta = elapsed / (L + 1) * (NUM_LAYERS - L - 1)
            print(f"[solver] L{L+1:2d}/{NUM_LAYERS} ({time.time()-tl:.1f}s) | elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    data = json.load(open(out_path))
    existing = {r["name"]: r for r in data["results"]}

    print("\n=== PARETO SOLVER BREAKTHROUGH RESULTS ===", flush=True)
    for pl in plans:
        q_logits = [
            h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[pl.name][ci].to(h.device)))[0, :-1].to(torch.bfloat16).cpu()
            for ci in range(len(h.chunks))
        ]
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        m_match = eval_matched_2046(h.ref_logits, q_logits, h.targets)
        routed_b = plan_routed_bytes(pl.routed_plan)
        engram_b = EXACT_ENGRAM_BYTES if pl.engram_rate == 16 else f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, pl.engram_rate)
        trunk_b = EXACT_DENSE_EMBED_BYTES
        text_b = routed_b + engram_b + trunk_b + h.other_unquant_bytes
        rec = {
            "name": pl.name,
            "size_gb": text_b / 1e9,
            "routed_gb": routed_b / 1e9,
            "engram_gb": engram_b / 1e9,
            "trunk_gb": trunk_b / 1e9,
            "r_eng": pl.engram_rate,
            "exact_prefix_k": pl.exact_prefix_k,
            "trunk_profile": pl.trunk_profile,
            "plan_hist": {int(r): int((pl.routed_plan == r).sum()) for r in np.unique(pl.routed_plan)},
            **m_full,
            **m_match,
        }
        existing[pl.name] = rec
        print(
            f"  {pl.name:14s} | {rec['size_gb']:5.2f}G | "
            f"MATCH(2046): KL={rec['matched_kl_mean']:.5f} Top1={rec['matched_top1_agreement']*100:6.2f}% | "
            f"FULL(4094): KL={rec['kl_mean']:.5f} Top1={rec['top1_agreement']*100:6.2f}%",
            flush=True,
        )

    data["results"] = sorted(existing.values(), key=lambda x: x["size_gb"])
    json.dump(data, open(out_path, "w"), indent=1)
    subprocess.run(["/usr/bin/python3", os.path.join(ROOT, "benchmarks", "plot_f2bp_ladder.py")], check=False)
    print(f"Updated {out_path} and regenerated plots in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

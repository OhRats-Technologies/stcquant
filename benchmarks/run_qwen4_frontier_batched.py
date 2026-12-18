#!/usr/bin/env python3
"""Single-pass incremental F2BP-{1,2} zero-dataset dynamic frontier sweep on Qwen4-35B-A3B.

Reads each of the 40 routed expert layers ONCE from NVMe, encodes progressive
fresh-rotation balanced F2BP-{1,2} stages R in {2, 3, 4, 5, 6} with joint SxS Gram
LS FP16 scales and alternating row signs, and evaluates 12 decoupled frontier configs
from ~13.7 GB to ~40.9 GB (text-only) against exact local BF16 reference logits.
"""
import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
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
    OUT_JSON,
    Qwen4StreamingHarness,
    eval_metrics_rich,
    save_result,
)
from stcquant.f2bp_codec import (
    _encode_single_stage,
    encode_reconstruct_f2bp,
    f2bp_tensor_bytes,
    int_rot_tensor_bytes,
    largest_pow2_divisor,
    quant_int_rot,
    rht_fwd,
    rht_inv,
)

CRITICAL_DENSE = {"layer0", "hyper", "ple", "indexer"}


def classify_dense(mk: str) -> str:
    if mk.startswith("model.layers.0."):
        return "layer0"
    if "hyper_connection" in mk:
        return "hyper"
    if ".ple." in mk:
        return "ple"
    if "indexer" in mk:
        return "indexer"
    if "shared_expert" in mk:
        return "shared"
    if "linear_attn" in mk:
        return "linear_attn"
    if "self_attn" in mk:
        return "self_attn"
    return "other"


@torch.no_grad()
def _solve_gram_recon_f16(wf: torch.Tensor, Vs: List[torch.Tensor]) -> torch.Tensor:
    """Exact joint S x S Gram least-squares FP16 scale projection."""
    S = len(Vs)
    V_stack = torch.stack(Vs, dim=1)  # (N, S, K)
    G = torch.bmm(V_stack, V_stack.transpose(1, 2))
    G = G + 1e-12 * torch.eye(S, device=wf.device, dtype=torch.float32)[None, :, :]
    rhs = torch.bmm(V_stack, wf[:, :, None])
    alpha = torch.linalg.solve(G, rhs).squeeze(-1).to(torch.float16).float()
    rec = torch.zeros_like(wf)
    for j in range(S):
        rec = rec + alpha[:, j : j + 1] * Vs[j]
    return rec


@torch.no_grad()
def encode_progressive_routed_3d(
    W_cpu: torch.Tensor,
    rates_needed: Tuple[int, ...],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Incrementally encode (256, M, K) BF16 tensor into all rates in rates_needed subset of {2,3,4,5,6}.

    Reuses stage 1 [2] for R=2,3,4,5,6 and stage 2 [2] for R=4,5,6.
    Uses balanced s_init (3 for F2BP-2, 1 for F2BP-1), fresh per-stage RHT,
    joint S x S Gram LS FP16 scales, and alternating row signs.
    """
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {R: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu") for R in rates_needed}
    need_r3 = 3 in rates_needed
    need_r4_plus = any(R >= 4 for R in rates_needed)
    need_r5 = 5 in rates_needed
    need_r6 = any(R >= 6 for R in rates_needed)
    need_r7 = 7 in rates_needed
    need_r8 = 8 in rates_needed

    e_step = 16 if K == 2048 else 32
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        ne = e1 - e0
        N = ne * M
        wf = W_cpu[e0:e1].to(device, dtype=torch.float32).reshape(N, K)
        row_sign = torch.where((torch.arange(N, device=device) & 1) == 0, 1.0, -1.0)[:, None]
        wfs = wf * row_sign

        # Stage 1: F2BP-2 (seed 1)
        so1 = 100003 * 1
        Wr1 = rht_fwd(wfs, b_rht, so1)
        sc1, U1 = _encode_single_stage(Wr1, 2, D_use, balanced=True)
        V1 = rht_inv(U1, b_rht, so1)
        rec2 = sc1[:, None] * V1
        del Wr1, U1
        if 2 in out:
            out[2][e0:e1] = (rec2 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()

        res1 = wfs - rec2
        del rec2

        # R=3: [2, 1] (seed 2, F2BP-1 + joint 2x2 Gram LS)
        if need_r3:
            so2 = 100003 * 2
            Wr2_1 = rht_fwd(res1, b_rht, so2)
            _, U2_1 = _encode_single_stage(Wr2_1, 1, D_use, balanced=True)
            V2_1 = rht_inv(U2_1, b_rht, so2)
            rec3 = _solve_gram_recon_f16(wfs, [V1, V2_1])
            out[3][e0:e1] = (rec3 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
            del Wr2_1, U2_1, V2_1, rec3

        # Stage 2: F2BP-2 (seed 2) -> R=4 [2, 2]
        if need_r4_plus:
            so2 = 100003 * 2
            Wr2 = rht_fwd(res1, b_rht, so2)
            _, U2 = _encode_single_stage(Wr2, 2, D_use, balanced=True)
            V2 = rht_inv(U2, b_rht, so2)
            rec4 = _solve_gram_recon_f16(wfs, [V1, V2])
            del Wr2, U2
            if 4 in out:
                out[4][e0:e1] = (rec4 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()

            if need_r5 or need_r6 or need_r7 or need_r8:
                res2 = wfs - rec4
                del rec4
                so3 = 100003 * 3
                if need_r5:
                    Wr3_1 = rht_fwd(res2, b_rht, so3)
                    _, U3_1 = _encode_single_stage(Wr3_1, 1, D_use, balanced=True)
                    V3_1 = rht_inv(U3_1, b_rht, so3)
                    rec5 = _solve_gram_recon_f16(wfs, [V1, V2, V3_1])
                    out[5][e0:e1] = (rec5 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                    del Wr3_1, U3_1, V3_1, rec5
                if need_r6 or need_r7 or need_r8:
                    Wr3 = rht_fwd(res2, b_rht, so3)
                    _, U3 = _encode_single_stage(Wr3, 2, D_use, balanced=True)
                    V3 = rht_inv(U3, b_rht, so3)
                    rec6 = _solve_gram_recon_f16(wfs, [V1, V2, V3])
                    if 6 in out:
                        out[6][e0:e1] = (rec6 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                    if need_r7 or need_r8:
                        res3 = wfs - rec6
                        so4 = 100003 * 4
                        if need_r7:
                            Wr4_1 = rht_fwd(res3, b_rht, so4)
                            _, U4_1 = _encode_single_stage(Wr4_1, 1, D_use, balanced=True)
                            V4_1 = rht_inv(U4_1, b_rht, so4)
                            rec7 = _solve_gram_recon_f16(wfs, [V1, V2, V3, V4_1])
                            out[7][e0:e1] = (rec7 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                            del Wr4_1, U4_1, V4_1, rec7
                        if need_r8:
                            Wr4 = rht_fwd(res3, b_rht, so4)
                            _, U4 = _encode_single_stage(Wr4, 2, D_use, balanced=True)
                            V4 = rht_inv(U4, b_rht, so4)
                            rec8 = _solve_gram_recon_f16(wfs, [V1, V2, V3, V4])
                            out[8][e0:e1] = (rec8 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                            del Wr4, U4, V4, rec8
                        del res3
                    del Wr3, U3, V3, rec6
                del res2
            else:
                del rec4
            del V2

        del wf, wfs, row_sign, V1, res1

    return out


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()

    # Zero-dataset decoupled dynamic F2BP-{1,2} frontier configs:
    # (name, r_gu, r_dn, r_eng, trunk_profile)
    # trunk_profile:
    #   'prot_int6_emb6': critical dense BF16 (0.82G), other dense int6rot, embed int6rot, lmhead int8  (~2.83 GB)
    #   'prot_int6_emb8': critical dense BF16 (0.82G), other dense int6rot, embed int8, lmhead int8     (~2.95 GB)
    #   'prot_int8_emb8': critical dense BF16 (0.82G), other dense int8, embed int8, lmhead int8        (~3.27 GB)
    #   'bf16_trunk':     all dense + embed + lmhead BF16                                               (~5.65 GB)
    configs = [
        ("F2BP-Dyn-G2D2E1", 2, 2, 1, "prot_int6_emb8"),  # ~13.9 GB text
        ("F2BP-Dyn-G2D2E2", 2, 2, 2, "prot_int6_emb8"),  # ~16.5 GB text
        ("F2BP-Dyn-G2D3E2", 2, 3, 2, "prot_int6_emb8"),  # ~17.9 GB text
        ("F2BP-Dyn-G3D3E2", 3, 3, 2, "prot_int6_emb8"),  # ~20.6 GB text
        ("F2BP-Dyn-G3D4E2", 3, 4, 2, "prot_int6_emb8"),  # ~22.0 GB text
        ("F2BP-Dyn-G4D4E2", 4, 4, 2, "prot_int6_emb8"),  # ~24.6 GB text
        ("F2BP-Dyn-G4D4E3", 4, 4, 3, "prot_int8_emb8"),  # ~27.8 GB text
        ("F2BP-Dyn-G4D5E3", 4, 5, 3, "prot_int8_emb8"),  # ~29.2 GB text
        ("F2BP-Dyn-G5D5E3", 5, 5, 3, "prot_int8_emb8"),  # ~31.9 GB text
        ("F2BP-Dyn-G5D5E4", 5, 5, 4, "prot_int8_emb8"),  # ~34.5 GB text
        ("F2BP-Dyn-G6D6E4", 6, 6, 4, "prot_int8_emb8"),  # ~38.5 GB text
        ("F2BP-Fresh-S2-BF16T", 4, 4, 4, "bf16_trunk"),  # ~32.8 GB text (34.2 GB old-style, direct S2 control)
        ("F2BP-Fresh-S3-BF16T", 6, 6, 6, "bf16_trunk"),  # ~46.3 GB text (47.9 GB old-style, direct S3 control)
        ("F2BP-Dyn-G6D6E5-BF16T", 6, 6, 5, "bf16_trunk"), # ~43.8 GB text (checks if BF16 trunk breaks 0.025 KL!)
    ]

    # Precompute Engram tables for R in {1, 2, 3, 4, 5, 6}
    eng_rates = sorted({c[3] for c in configs})
    engram_tables = {}
    for r in eng_rates:
        engram_tables[r] = encode_reconstruct_f2bp(
            h.engram_orig_cpu.to(h.device), r, b_rht=128, D_c=128,
            rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
        )
    print(f"[frontier] encoded Engram rates {eng_rates} at {time.time()-t0:.1f}s", flush=True)

    # Precompute trunk weights per profile on CPU
    q_int8, q_int6 = {}, {}
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        orig = h.trunk_orig_cpu[mk].to(h.device)
        q_int8[mk] = quant_int_rot(orig, 8, group_size=0, rotate=False).cpu()
        q_int6[mk] = quant_int_rot(orig, 6, group_size=128, rotate=True).cpu()
        del orig
    torch.cuda.empty_cache()

    def trunk_mode_for_key(profile: str, mk: str) -> str:
        if profile == "bf16_trunk":
            return "bf16"
        if mk in ("model.embed_tokens.weight", "lm_head.weight"):
            return "int8"
        cat = classify_dense(mk)
        if cat in CRITICAL_DENSE:
            return "bf16"
        return "int6rot" if profile == "prot_int6_emb8" else "int8"

    def get_trunk_w(profile: str, mk: str) -> torch.Tensor:
        md = trunk_mode_for_key(profile, mk)
        if md == "bf16":
            return h.trunk_orig_cpu[mk]
        elif md == "int8":
            return q_int8[mk]
        return q_int6[mk]

    def trunk_bytes_for_profile(profile: str) -> Tuple[int, int]:
        db, eb = 0, 0
        for mk in h.dense_linear_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode_for_key(profile, mk)
            if md == "bf16": db += t.numel() * 2
            elif md == "int8": db += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0)
            else: db += int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
        for mk in h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode_for_key(profile, mk)
            if md == "bf16": eb += t.numel() * 2
            else: eb += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0)
        return db, eb

    layer_dense_keys = {L: [] for L in range(NUM_LAYERS)}
    extra_dense_keys = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense_keys[int(mk.split(".")[2])].append(mk)
        else:
            extra_dense_keys.append(mk)

    # Masks & RoPE shared across all configs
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

    # Initial hidden states per config
    h_states = {}
    for name, _, _, _, prof in configs:
        h._set_trunk_param("model.embed_tokens.weight", get_trunk_w(prof, "model.embed_tokens.weight").to(h.device))
        h_states[name] = []
        for ch in h.chunks:
            emb = h.model.model.embed_tokens(ch.to(h.device))
            h_states[name].append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    gu_rates_needed = tuple(sorted({c[1] for c in configs}))
    dn_rates_needed = tuple(sorted({c[2] for c in configs}))
    print(f"[frontier] starting 40-layer pass | gu_rates={gu_rates_needed} dn_rates={dn_rates_needed} | {len(configs)} configs", flush=True)

    # Group configs by (r_gu, r_dn) to minimize GPU expert copies
    by_routed_pair: Dict[Tuple[int, int], List] = {}
    for cfg in configs:
        by_routed_pair.setdefault((cfg[1], cfg[2]), []).append(cfg)

    t_pass = time.time()
    for L in range(NUM_LAYERS):
        tl = time.time()
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        w_gu_cpu = h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu)
        w_dn_cpu = h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn)

        gu_bank = encode_progressive_routed_3d(w_gu_cpu, gu_rates_needed, h.device)
        dn_bank = encode_progressive_routed_3d(w_dn_cpu, dn_rates_needed, h.device)
        del w_gu_cpu, w_dn_cpu

        lyr = h.model.model.layers[L]
        for (r_gu, r_dn), group in by_routed_pair.items():
            q_gu = gu_bank[r_gu].to(h.device)
            q_dn = dn_bank[r_dn].to(h.device)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)

            for name, _, _, r_eng, prof in group:
                for mk in layer_dense_keys[L]:
                    h._set_trunk_param(mk, get_trunk_w(prof, mk).to(h.device))
                if L == 1:
                    h.engram_active_gpu = engram_tables[r_eng]
                for ci in range(len(h.chunks)):
                    h._active_chunk_idx = ci
                    h_out = lyr(
                        h_states[name][ci].to(h.device),
                        position_embeddings=pos_embs[ci],
                        attention_mask=attn_masks[ci],
                        conv_mask=conv_masks[ci],
                        cache=None,
                        ple_input_ids=ple_ids_list[ci],
                    )
                    h_states[name][ci] = h_out.cpu()

            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn

        del gu_bank, dn_bank
        if (L + 1) % 4 == 0 or L == 0:
            elapsed = time.time() - t_pass
            eta = elapsed / (L + 1) * (NUM_LAYERS - L - 1)
            print(f"[frontier] L{L+1:2d}/{NUM_LAYERS} ({time.time()-tl:.1f}s) | elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    # Final mixer + lm_head + save
    print("\n=== ZERO-DATASET DYNAMIC F2BP-{1,2} FRONTIER RESULTS ===", flush=True)
    frontier_rows = []
    for name, r_gu, r_dn, r_eng, prof in configs:
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, get_trunk_w(prof, mk).to(h.device))
        h._set_trunk_param("lm_head.weight", get_trunk_w(prof, "lm_head.weight").to(h.device))
        q_logits = []
        for ci in range(len(h.chunks)):
            hh = h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device))
            q_logits.append(h.model.lm_head(hh)[0, :-1].to(torch.bfloat16).cpu())
        m = eval_metrics_rich(h.ref_logits, q_logits, h.targets)

        routed_b = NUM_LAYERS * NUM_EXPERTS * (
            f2bp_tensor_bytes(1024 * 2048, 1024, r_gu) + f2bp_tensor_bytes(2048 * 512, 2048, r_dn)
        )
        engram_b = f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, r_eng)
        dense_b, emb_b = trunk_bytes_for_profile(prof)
        text_b = routed_b + engram_b + dense_b + emb_b + h.other_unquant_bytes
        # Also compute old-manifest equivalent size (text + quantized MTP routed + BF16 visual/MTP dense = +1.34 GB)
        # and full-BF16-extras size (text + 2.61 GB visual+MTP BF16)
        mtp_routed_b = NUM_EXPERTS * (f2bp_tensor_bytes(1024 * 2048, 1024, 2) + f2bp_tensor_bytes(2048 * 512, 2048, 2))
        other_vis_mtp_b = h.visual_mtp_bf16_bytes - NUM_EXPERTS * (1024 * 2048 + 2048 * 512) * 2
        old_manifest_equiv_b = text_b + mtp_routed_b + other_vis_mtp_b

        m.update({
            "name": name,
            "size_gb": text_b / 1e9,
            "manifest_equiv_gb": old_manifest_equiv_b / 1e9,
            "full_bf16_extras_gb": (text_b + h.visual_mtp_bf16_bytes) / 1e9,
            "routed_gb": routed_b / 1e9,
            "engram_gb": engram_b / 1e9,
            "dense_gb": dense_b / 1e9,
            "embed_lmhead_gb": emb_b / 1e9,
            "r_gu": r_gu,
            "r_dn": r_dn,
            "r_eng": r_eng,
            "trunk_profile": prof,
            "routed_mean_bpw": routed_b * 8.0 / (NUM_LAYERS * NUM_EXPERTS * (1024 * 2048 + 2048 * 512)),
            "engram_bpw": engram_b * 8.0 / ENGRAM_NUMEL,
        })
        save_result(m, OUT_JSON)
        frontier_rows.append(m)
        print(
            f"  {name:24s} | text={m['size_gb']:5.2f}G (mfg={m['manifest_equiv_gb']:5.2f}G) | "
            f"KL={m['kl_mean']:.5f} Top1={m['top1_agreement']*100:6.2f}% "
            f"Top5={m['top5_agreement']*100:6.2f}% Top-p={m['topp_agreement']*100:6.2f}% PPL={m['ppl_quant']:.3f}",
            flush=True,
        )

    out_frontier = os.path.join(ROOT, "benchmarks", "results", "f2bp_breakthrough_frontier.json")
    json.dump(frontier_rows, open(out_frontier, "w"), indent=1)
    print(f"Saved {out_frontier} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

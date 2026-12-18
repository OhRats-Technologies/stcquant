#!/usr/bin/env python3
"""Extend the exact matched 2,046-token llama.cpp protocol frontier to the low end
(13.9 GB to 31.9 GB) with p_self variable-rate F2BP-{1,2}, plus K=4 Hybrid at 51.4 GB.
Appends results directly into benchmarks/results/qwen4_breakthrough_matched_2046.json.
"""
import json
import math
import os
import sys
import time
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
    Qwen4StreamingHarness, build_piso_routed_plan, eval_metrics_rich,
)
from benchmarks.run_qwen4_frontier_batched import CRITICAL_DENSE, classify_dense
from benchmarks.run_qwen4_breakthrough_matched import (
    EXACT_DENSE_EMBED_BYTES, EXACT_ENGRAM_BYTES,
    assemble_layer_from_plan, build_tail_pself_plan,
    encode_progressive_routed_1to6, eval_matched_2046, plan_routed_bytes,
)
from stcquant.f2bp_codec import (
    encode_reconstruct_f2bp, f2bp_tensor_bytes, int_rot_tensor_bytes, quant_int_rot,
)


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    def pself_full_plan(mean_r: float, alpha: float = 0.5) -> np.ndarray:
        b_lo = f2bp_tensor_bytes(1024 * 2048, 1024, int(math.floor(mean_r))) + f2bp_tensor_bytes(2048 * 512, 2048, int(math.floor(mean_r)))
        b_hi = f2bp_tensor_bytes(1024 * 2048, 1024, int(math.ceil(mean_r))) + f2bp_tensor_bytes(2048 * 512, 2048, int(math.ceil(mean_r)))
        frac = mean_r - math.floor(mean_r)
        budget = NUM_LAYERS * NUM_EXPERTS * (b_lo * (1.0 - frac) + b_hi * frac)
        return build_piso_routed_plan(p_self, float(budget), candidate_rates=(1, 2, 3, 4, 5, 6), alpha_exp=alpha)

    configs = [
        ("Pself-R2.0-E1", pself_full_plan(2.0, 0.5), 1, "prot_int6_emb8"),
        ("Pself-R2.0-E2", pself_full_plan(2.0, 0.5), 2, "prot_int6_emb8"),
        ("Pself-R2.5-E2", pself_full_plan(2.5, 0.5), 2, "prot_int6_emb8"),
        ("Pself-R3.5-E2", pself_full_plan(3.5, 0.5), 2, "prot_int6_emb8"),
        ("Pself-R4.5-E3", pself_full_plan(4.5, 0.5), 3, "prot_int8_emb8"),
        ("Hybrid-Q6-K4-PselfR4.5", build_tail_pself_plan(p_self, 4, 16.5e9, alpha_exp=0.5), 16, "bf16_exact_pack"),
    ]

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
        if mk in ("model.embed_tokens.weight", "lm_head.weight"):
            return "int8"
        if classify_dense(mk) in CRITICAL_DENSE:
            return "bf16"
        return "int6rot" if profile == "prot_int6_emb8" else "int8"

    def get_trunk_w(profile: str, mk: str) -> torch.Tensor:
        md = trunk_mode_for_key(profile, mk)
        return h.trunk_orig_cpu[mk] if md == "bf16" else (q_int8[mk] if md == "int8" else q_int6[mk])

    def trunk_bytes_for_profile(profile: str) -> int:
        if profile == "bf16_exact_pack":
            return EXACT_DENSE_EMBED_BYTES
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode_for_key(profile, mk)
            tb += t.numel() * 2 if md == "bf16" else (
                int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0) if md == "int8"
                else int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
            )
        return tb

    layer_dense_keys = {L: [] for L in range(NUM_LAYERS)}
    extra_dense_keys = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense_keys[int(mk.split(".")[2])].append(mk)
        else:
            extra_dense_keys.append(mk)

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

    h_states = {}
    for name, _, _, prof in configs:
        h._set_trunk_param("model.embed_tokens.weight", get_trunk_w(prof, "model.embed_tokens.weight").to(h.device))
        h_states[name] = [
            h.model.model.embed_tokens(ch.to(h.device)).repeat(1, 1, h.text_cfg.hc_count).cpu()
            for ch in h.chunks
        ]

    t_pass = time.time()
    for L in range(NUM_LAYERS):
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        gu_bank = encode_progressive_routed_1to6(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), h.device)
        dn_bank = encode_progressive_routed_1to6(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), h.device)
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
        del gu_bank, dn_bank
        if (L + 1) % 8 == 0 or L == 0:
            print(f"[lowend] L{L+1:2d}/{NUM_LAYERS} at {time.time()-t_pass:.0f}s", flush=True)

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    data = json.load(open(out_path))
    existing = {r["name"]: r for r in data["results"]}

    for name, plan, r_eng, prof in configs:
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, get_trunk_w(prof, mk).to(h.device))
        h._set_trunk_param("lm_head.weight", get_trunk_w(prof, "lm_head.weight").to(h.device))
        q_logits = [
            h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device)))[0, :-1].to(torch.bfloat16).cpu()
            for ci in range(len(h.chunks))
        ]
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        m_match = eval_matched_2046(h.ref_logits, q_logits, h.targets)
        routed_b = plan_routed_bytes(plan)
        engram_b = EXACT_ENGRAM_BYTES if r_eng == 16 else f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, r_eng)
        trunk_b = trunk_bytes_for_profile(prof)
        text_b = routed_b + engram_b + trunk_b + h.other_unquant_bytes
        rec = {
            "name": name,
            "size_gb": text_b / 1e9,
            "routed_gb": routed_b / 1e9,
            "engram_gb": engram_b / 1e9,
            "trunk_gb": trunk_b / 1e9,
            "r_eng": r_eng,
            "trunk_profile": prof,
            "plan_hist": {int(r): int((plan == r).sum()) for r in np.unique(plan)},
            **m_full,
            **m_match,
        }
        existing[name] = rec
        print(
            f"  {name:24s} | {rec['size_gb']:5.2f}G | "
            f"MATCH(2046): KL={rec['matched_kl_mean']:.5f} Top1={rec['matched_top1_agreement']*100:6.2f}% | "
            f"FULL(4094): KL={rec['kl_mean']:.5f} Top1={rec['top1_agreement']*100:6.2f}%",
            flush=True,
        )

    data["results"] = sorted(existing.values(), key=lambda x: x["size_gb"])
    json.dump(data, open(out_path, "w"), indent=1)
    print(f"Updated {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

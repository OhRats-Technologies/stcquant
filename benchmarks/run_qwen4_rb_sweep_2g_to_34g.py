#!/usr/bin/env python3
"""Checkpointed rb_0.03 (Rao-Blackwellized soft-boundary routing) sweep across
Qwen4-35B-A3B tiers from 2 GB up to 34 GB on the exact matched 2,046-token
llama.cpp protocol.

Saves per-layer checkpoints to artifacts/rb_sweep_2g_34g/ckpt/layer_XX.pt,
writes tier manifests to artifacts/rb_sweep_2g_34g/manifests/, appends
*-RB0.03 records to benchmarks/results/qwen4_breakthrough_matched_2046.json,
and regenerates benchmarks/results/f2bp_vs_unsloth_2g_to_34g.png.
"""
import json
import math
import os
import subprocess
import sys
import time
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
    ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, NUM_EXPERTS, NUM_LAYERS,
    Qwen4StreamingHarness, build_piso_routed_plan, eval_metrics_rich,
)
from benchmarks.run_qwen4_frontier_batched import CRITICAL_DENSE, classify_dense
from benchmarks.run_qwen4_breakthrough_matched import (
    EXACT_DENSE_EMBED_BYTES, EXACT_ENGRAM_BYTES,
    assemble_layer_from_plan, eval_matched_2046, plan_routed_bytes,
)
from benchmarks.run_qwen4_pareto_fix import encode_progressive_routed_1to8
from stcquant.f2bp_codec import (
    encode_reconstruct_f2bp, encode_reconstruct_f2bp_frac,
    f2bp_frac_tensor_bytes, f2bp_tensor_bytes,
    int_rot_tensor_bytes, largest_pow2_divisor, quant_int_rot,
)
from stcquant.pareto_solver import solve_pareto_plan

RB_SIGMA = 0.03
GU_N, GU_R = 1024 * 2048, 1024
DN_N, DN_R = 2048 * 512, 2048
EXP_BYTES = {
    0: 0,
    -8: f2bp_frac_tensor_bytes(GU_N, GU_R, 8, True) + f2bp_frac_tensor_bytes(DN_N, DN_R, 8, True),
    -4: f2bp_frac_tensor_bytes(GU_N, GU_R, 4, True) + f2bp_frac_tensor_bytes(DN_N, DN_R, 4, True),
    -2: f2bp_frac_tensor_bytes(GU_N, GU_R, 2, True) + f2bp_frac_tensor_bytes(DN_N, DN_R, 2, True),
    1: f2bp_tensor_bytes(GU_N, GU_R, 1) + f2bp_tensor_bytes(DN_N, DN_R, 1),
    2: f2bp_tensor_bytes(GU_N, GU_R, 2) + f2bp_tensor_bytes(DN_N, DN_R, 2),
    3: f2bp_tensor_bytes(GU_N, GU_R, 3) + f2bp_tensor_bytes(DN_N, DN_R, 3),
}
EXP_DIST = {0: 1.0, -8: 0.8758, -4: 0.7640, -2: 0.5661, 1: 0.2970, 2: 0.0781, 3: 0.0250}


def build_rescue_plan(p_self: np.ndarray, budget_bytes: float, candidate_rates=(-4, -2, 1, 2, 3), alpha_exp=0.5):
    rates = sorted(candidate_rates, key=lambda r: EXP_BYTES[r])
    L, E = p_self.shape
    w = np.power(np.maximum(p_self, 1e-12), alpha_exp).reshape(-1)
    n = w.size
    plan = np.full(n, rates[0], dtype=np.int32)
    cur = n * EXP_BYTES[rates[0]]
    hull = [rates[0]]
    for r in rates[1:]:
        while len(hull) >= 2:
            r0, r1 = hull[-2], hull[-1]
            if (EXP_DIST[r1] - EXP_DIST[r]) / (EXP_BYTES[r] - EXP_BYTES[r1]) >= (EXP_DIST[r0] - EXP_DIST[r1]) / (EXP_BYTES[r1] - EXP_BYTES[r0]):
                hull.pop()
            else:
                break
        hull.append(r)
    upgrades = []
    for i in range(len(hull) - 1):
        r0, r1 = hull[i], hull[i + 1]
        db = EXP_BYTES[r1] - EXP_BYTES[r0]
        dd = EXP_DIST[r0] - EXP_DIST[r1]
        score = w * (dd / db)
        for idx in range(n):
            upgrades.append((float(score[idx]), idx, r1, db))
    upgrades.sort(key=lambda x: x[0], reverse=True)
    for _, idx, r_new, db in upgrades:
        if cur + db <= budget_bytes:
            plan[idx] = r_new
            cur += db
    return plan.reshape(L, E)


@torch.no_grad()
def encode_routed_bank_any(W_cpu: torch.Tensor, rates_needed, device: torch.device):
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {}
    if 0 in rates_needed:
        out[0] = torch.zeros((E, M, K), dtype=torch.bfloat16, device="cpu")
    for m, rc in [(8, -8), (4, -4), (2, -2)]:
        if rc in rates_needed:
            buf = torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu")
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                ne = e1 - e0
                wf = W_cpu[e0:e1].to(device, dtype=torch.bfloat16).reshape(ne * M, K)
                buf[e0:e1] = encode_reconstruct_f2bp_frac(wf, m=m, b_rht=b_rht, D_c=D_use, const_scale=True).reshape(ne, M, K).cpu()
            out[rc] = buf
    int_rates = [r for r in rates_needed if r in (1, 2, 3, 4, 5, 6, 7, 8, 16)]
    if int_rates:
        prog = encode_progressive_routed_1to8(W_cpu, device, int_rates)
        out.update(prog)
    return out


def make_rb_gate_hook(gate_mod, pruned_mask_gpu=None, rb_sigma: float = RB_SIGMA):
    orig_fwd = gate_mod.forward

    def _fwd(hidden_states):
        logits, topk_w, topk_i = orig_fwd(hidden_states)
        if pruned_mask_gpu is not None:
            masked_logits = logits.masked_fill(pruned_mask_gpu.unsqueeze(0), float("-inf"))
            probs = F.softmax(masked_logits, dim=-1, dtype=torch.float32)
            k = gate_mod.top_k
            top_vals, top_idx = torch.topk(masked_logits.float(), k + 1, dim=-1)
            w_kp1 = probs.gather(-1, top_idx)
            M = (top_vals[:, k - 1] - top_vals[:, k]).clamp_min(0.0)
            finite_std = masked_logits.float().masked_fill(~torch.isfinite(masked_logits), 0.0).std(dim=-1)
            sig = (rb_sigma * finite_std).clamp_min(1e-6)
            q = 0.5 * (1.0 + torch.erf(M / (2.0 * sig)))
            w_new = w_kp1.clone()
            w_b = w_kp1[:, k - 1]
            w_new[:, k - 1] = w_b * q
            w_new[:, k] = w_b * (1.0 - q)
            if gate_mod.norm_topk_prob:
                w_new = w_new / w_new.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return masked_logits, w_new.to(hidden_states.dtype), top_idx

        k = gate_mod.top_k
        top_vals, top_idx = torch.topk(logits.float(), k + 1, dim=-1)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w_kp1 = probs.gather(-1, top_idx)
        M = (top_vals[:, k - 1] - top_vals[:, k]).clamp_min(0.0)
        sig = (rb_sigma * logits.float().std(dim=-1)).clamp_min(1e-6)
        q = 0.5 * (1.0 + torch.erf(M / (2.0 * sig)))
        w_new = w_kp1.clone()
        w_b = w_kp1[:, k - 1]
        w_new[:, k - 1] = w_b * q
        w_new[:, k] = w_b * (1.0 - q)
        if gate_mod.norm_topk_prob:
            w_new = w_new / w_new.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return logits, w_new.to(hidden_states.dtype), top_idx

    return orig_fwd, _fwd


@torch.no_grad()
def main():
    t0 = time.time()
    art_dir = os.path.join(ROOT, "artifacts/rb_sweep_2g_34g")
    ckpt_dir = os.path.join(art_dir, "ckpt")
    man_dir = os.path.join(art_dir, "manifests")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(man_dir, exist_ok=True)

    resume_after = -1
    for L in range(NUM_LAYERS - 1, -1, -1):
        if os.path.exists(os.path.join(ckpt_dir, f"layer_{L:02d}.pt")):
            resume_after = L
            break
    start_L = resume_after + 1
    print(f"[ckpt] resume_after={resume_after} start_layer={start_L}/{NUM_LAYERS}", flush=True)

    h = Qwen4StreamingHarness()
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    # Trunk variants
    q_int4, q_int3, q_int6, q_int8 = {}, {}, {}, {}
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        orig = h.trunk_orig_cpu[mk].to(h.device)
        is_emb = mk == "model.embed_tokens.weight"
        is_head = mk == "lm_head.weight"
        crit = (not is_emb and not is_head and classify_dense(mk) in CRITICAL_DENSE)
        q_int4[mk] = quant_int_rot(orig, 4, group_size=128, rotate=True).cpu()
        q_int3[mk] = quant_int_rot(orig, 3, group_size=128, rotate=True).cpu()
        q_int6[mk] = (orig if crit else quant_int_rot(orig, 6, group_size=128, rotate=True)).cpu()
        q_int8[mk] = (orig if crit else quant_int_rot(orig, 8, group_size=128, rotate=True)).cpu()
        del orig
    torch.cuda.empty_cache()

    def trunk_mode(prof, mk):
        is_emb = mk == "model.embed_tokens.weight"
        is_head = mk == "lm_head.weight"
        if prof == "bf16_exact_pack":
            return "bf16"
        if prof == "prot_int8_emb8":
            return "bf16" if is_emb or is_head else "int8"
        if prof == "prot_int6_emb8":
            return "bf16" if is_emb or is_head else "int6"
        if prof == "prot_int4_emb4":
            return "bf16" if (not is_emb and not is_head and classify_dense(mk) in CRITICAL_DENSE) else "int4"
        if prof == "all_int4_emb4":
            return "int4"
        if prof == "d3_e2_h4":
            return "int4" if is_head else ("int4" if is_emb else "int3")
        raise ValueError(prof)

    def get_trunk(prof, mk):
        md = trunk_mode(prof, mk)
        if md == "bf16": return h.trunk_orig_cpu[mk]
        if md == "int8": return q_int8[mk]
        if md == "int6": return q_int6[mk]
        if md == "int4": return q_int4[mk]
        return q_int3[mk]

    def trunk_bytes(prof):
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode(prof, mk)
            if md == "bf16": tb += t.numel() * 2
            elif md == "int8": tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 128)
            elif md == "int6": tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
            elif md == "int4": tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 4, 128)
            else: tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 3, 128)
        return tb

    E_bf16 = h.engram_orig_cpu.to(h.device)
    engram_tables = {
        -8: encode_reconstruct_f2bp_frac(E_bf16, m=8, b_rht=128, D_c=128, const_scale=True),
        -4: encode_reconstruct_f2bp_frac(E_bf16, m=4, b_rht=128, D_c=128, const_scale=True),
        -2: encode_reconstruct_f2bp_frac(E_bf16, m=2, b_rht=128, D_c=128, const_scale=True),
        2: encode_reconstruct_f2bp(E_bf16, 2, b_rht=128, D_c=128, rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True),
        3: encode_reconstruct_f2bp(E_bf16, 3, b_rht=128, D_c=128, rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True),
        4: encode_reconstruct_f2bp(E_bf16, 4, b_rht=128, D_c=128, rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True),
    }
    eng_bytes = {
        -8: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 8, True),
        -4: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 4, True),
        -2: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 2, True),
        2: f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 2),
        3: f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 3),
        4: f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 4),
    }

    def pself_plan(mean_r, alpha=0.5):
        b_lo = f2bp_tensor_bytes(GU_N, GU_R, int(math.floor(mean_r))) + f2bp_tensor_bytes(DN_N, DN_R, int(math.floor(mean_r)))
        b_hi = f2bp_tensor_bytes(GU_N, GU_R, int(math.ceil(mean_r))) + f2bp_tensor_bytes(DN_N, DN_R, int(math.ceil(mean_r)))
        frac = mean_r - math.floor(mean_r)
        budget = NUM_LAYERS * NUM_EXPERTS * (b_lo * (1.0 - frac) + b_hi * frac)
        return build_piso_routed_plan(p_self, float(budget), candidate_rates=(1, 2, 3, 4, 5, 6), alpha_exp=alpha)

    pl_34 = solve_pareto_plan(34.4, p_self, alpha_exp=0.5, name="Solver-34G")
    pl_30 = solve_pareto_plan(30.4, p_self, alpha_exp=0.5, name="Solver-30G")

    tb_a4 = trunk_bytes("all_int4_emb4") + h.other_unquant_bytes
    tb_p4 = trunk_bytes("prot_int4_emb4") + h.other_unquant_bytes
    tb_d3 = trunk_bytes("d3_e2_h4") + h.other_unquant_bytes

    configs = [
        ("Rescue-2G-E0.25-RB0.03",  build_rescue_plan(p_self, 2.0e9 - tb_d3 - eng_bytes[-4], (0, -8, -4, -2), 0.5), -4, "d3_e2_h4"),
        ("Rescue-4G-RB0.03",       build_rescue_plan(p_self, 4.0e9 - tb_a4 - eng_bytes[-4], (-4, -2, 1), 0.5), -4, "all_int4_emb4"),
        ("Rescue-6G-RB0.03",       build_rescue_plan(p_self, 6.0e9 - tb_a4 - eng_bytes[-2], (-4, -2, 1, 2), 0.5), -2, "all_int4_emb4"),
        ("Rescue-8G-RB0.03",       build_rescue_plan(p_self, 8.0e9 - tb_a4 - eng_bytes[-2], (-2, 1, 2, 3), 0.5), -2, "all_int4_emb4"),
        ("Rescue-10G-RB0.03",      build_rescue_plan(p_self, 10.0e9 - tb_p4 - eng_bytes[-2], (-2, 1, 2, 3), 0.5), -2, "prot_int4_emb4"),
        ("Pself-R2.0-E1-RB0.03",   pself_plan(2.0, 0.5), 2, "prot_int6_emb8"),
        ("Pself-G3D3E2-RB0.03",    pself_plan(3.0, 0.5), 2, "prot_int6_emb8"),
        ("Pself-G4D4E2-RB0.03",    pself_plan(4.0, 0.5), 2, "prot_int6_emb8"),
        ("Pself-R4.5-E3-RB0.03",   pself_plan(4.5, 0.5), 3, "bf16_exact_pack"),
        ("Solver-30G-RB0.03",      pl_30.routed_plan, pl_30.engram_rate, "bf16_exact_pack"),
        ("Pself-Q4-R5E4-RB0.03",   pself_plan(5.0, 0.5), 4, "prot_int8_emb8"),
        ("Solver-34G-RB0.03",      pl_34.routed_plan, pl_34.engram_rate, "bf16_exact_pack"),
    ]

    meta = []
    for name, plan, r_eng, prof in configs:
        rb = plan_routed_bytes(plan)
        eb = eng_bytes[r_eng]
        tb = trunk_bytes(prof) + h.other_unquant_bytes
        rec = {
            "name": name,
            "rb_sigma": RB_SIGMA,
            "size_gb": (rb + eb + tb) / 1e9,
            "routed_gb": rb / 1e9,
            "engram_gb": eb / 1e9,
            "trunk_gb": tb / 1e9,
            "r_eng": r_eng,
            "trunk_profile": prof,
            "pruned_experts": int((plan == 0).sum()),
        }
        meta.append(rec)
        json.dump(rec, open(os.path.join(man_dir, f"{name}.json"), "w"), indent=2)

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

    if resume_after >= 0:
        ckpt_last = torch.load(os.path.join(ckpt_dir, f"layer_{resume_after:02d}.pt"), map_location="cpu", weights_only=False)
        h_states = ckpt_last["h_states"]
        del ckpt_last
    else:
        h_states = {}
        for name, _, _, prof in configs:
            h._set_trunk_param("model.embed_tokens.weight", get_trunk(prof, "model.embed_tokens.weight").to(h.device))
            h_states[name] = [
                h.model.model.embed_tokens(ch.to(h.device)).repeat(1, 1, h.text_cfg.hc_count).cpu()
                for ch in h.chunks
            ]

    t_pass = time.time()
    for L in range(start_L, NUM_LAYERS):
        rates_L = set()
        for _, plan, _, _ in configs:
            for r in np.unique(plan[L]):
                rates_L.add(int(r))
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        gu_bank = encode_routed_bank_any(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), rates_L, h.device)
        dn_bank = encode_routed_bank_any(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), rates_L, h.device)
        lyr = h.model.model.layers[L]
        for name, plan, r_eng, prof in configs:
            q_gu = assemble_layer_from_plan(gu_bank, plan[L], h.device)
            q_dn = assemble_layer_from_plan(dn_bank, plan[L], h.device)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
            pruned_L = (plan[L] == 0)
            pruned_gpu = torch.tensor(pruned_L, dtype=torch.bool, device=h.device) if pruned_L.any() else None
            orig_fwd, rb_fwd = make_rb_gate_hook(lyr.mlp.gate, pruned_mask_gpu=pruned_gpu, rb_sigma=RB_SIGMA)
            lyr.mlp.gate.forward = rb_fwd
            for mk in layer_dense_keys[L]:
                h._set_trunk_param(mk, get_trunk(prof, mk).to(h.device))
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
            lyr.mlp.gate.forward = orig_fwd
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn
        del gu_bank, dn_bank
        tmp_path = os.path.join(ckpt_dir, f"layer_{L:02d}.pt.tmp")
        final_path = os.path.join(ckpt_dir, f"layer_{L:02d}.pt")
        torch.save({"layer": L, "h_states": h_states}, tmp_path)
        os.replace(tmp_path, final_path)
        print(f"[rb-sweep] L{L+1:2d}/{NUM_LAYERS} checkpointed at {time.time()-t_pass:.0f}s", flush=True)

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    data = json.load(open(out_path))
    existing = {r["name"]: r for r in data["results"]}

    print("\n=== RB_0.03 SWEEP (2 GB TO 34 GB, MATCHED 2,046-TOKEN PROTOCOL) ===", flush=True)
    for rec in meta:
        name = rec["name"]
        prof = rec["trunk_profile"]
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, get_trunk(prof, mk).to(h.device))
        h._set_trunk_param("lm_head.weight", get_trunk(prof, "lm_head.weight").to(h.device))
        q_logits = [
            h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device)))[0, :-1].to(torch.bfloat16).cpu()
            for ci in range(len(h.chunks))
        ]
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        m_match = eval_matched_2046(h.ref_logits, q_logits, h.targets)
        entry = {**rec, **m_full, **m_match}
        existing[name] = entry
        print(
            f"  {name:24s} | {rec['size_gb']:5.2f}G | KL={entry['matched_kl_mean']:.5f} "
            f"Top1={entry['matched_top1_agreement']*100:6.2f}% PPL={entry['matched_ppl_quant']:6.2f}",
            flush=True,
        )

    data["results"] = sorted(existing.values(), key=lambda x: x["size_gb"])
    json.dump(data, open(out_path, "w"), indent=1)
    subprocess.run(["/usr/bin/python3", os.path.join(ROOT, "benchmarks/plot_f2bp_2g_to_34g.py")], check=True)
    print(f"Completed RB_0.03 sweep in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

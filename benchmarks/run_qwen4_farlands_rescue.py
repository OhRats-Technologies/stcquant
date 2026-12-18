#!/usr/bin/env python3
"""Far Lands Rescue for Qwen4-35B-A3B (10G, 8G, 6G, 4G, 2G) on the exact matched
2,046-token llama.cpp protocol, grounded in STCQuant.F2BP.SubBitRateDistortion:

  1. Rate-1/m GF(2)-linear bitplane trellis (F2BP-1/2, F2BP-1/4, F2BP-1/8) with
     exact Shannon backward test-channel scaling sigma_tc = sqrt(1 - 4^(-1/m))
     and constant per-tensor scale (0 scale bytes/row).
  2. Discrete marginal-distortion-per-byte water-filling over p_self^0.5 across
     fractional + integer rates {0, 0.125, 0.25, 0.5, 1, 2, 3}.
  3. Zero-byte router masking (logit[e] = -inf for rate-0 pruned experts).

Appends results into benchmarks/results/qwen4_breakthrough_matched_2046.json.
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
    Qwen4StreamingHarness, eval_metrics_rich,
)
from benchmarks.run_qwen4_frontier_batched import CRITICAL_DENSE, classify_dense
from benchmarks.run_qwen4_breakthrough_matched import eval_matched_2046
from stcquant.f2bp_codec import (
    _encode_single_stage,
    encode_reconstruct_f2bp,
    encode_reconstruct_f2bp_frac,
    f2bp_frac_tensor_bytes,
    f2bp_tensor_bytes,
    int_rot_tensor_bytes,
    largest_pow2_divisor,
    quant_int_rot,
    rht_fwd,
    rht_inv,
)

# Rate codes (integers for easy numpy plans):
#  0 -> pruned (0 bpw)
# -8 -> F2BP-1/8 (0.125 bpw, const scale)
# -4 -> F2BP-1/4 (0.250 bpw, const scale)
# -2 -> F2BP-1/2 (0.500 bpw, const scale)
#  1 -> F2BP-1   (1.000 bpw + fp16 row scale)
#  2 -> F2BP-2   (2.000 bpw + fp16 row scale)
#  3 -> F2BP-3   (3.000 bpw + 2x fp16 row scale)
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
# Exact measured Triton rel_MSE for each rate code (convex in EXP_BYTES!)
EXP_DIST = {
    0: 1.0000,
    -8: 0.8758,
    -4: 0.7640,
    -2: 0.5661,
    1: 0.2970,
    2: 0.0781,
    3: 0.0250,
}
RATE_LABEL = {0: "0", -8: "1/8", -4: "1/4", -2: "1/2", 1: "1", 2: "2", 3: "3"}


def build_rescue_routed_plan(p_self: np.ndarray, budget_bytes: float,
                             candidate_rates=(-4, -2, 1, 2), alpha_exp: float = 0.5) -> np.ndarray:
    """Discrete marginal-distortion-per-byte convex-hull water-filling over p_self^alpha."""
    rates = sorted(candidate_rates, key=lambda r: EXP_BYTES[r])
    L, E = p_self.shape
    w = np.power(np.maximum(p_self, 1e-12), alpha_exp).reshape(-1)
    n = w.size
    r_min = rates[0]
    plan = np.full(n, r_min, dtype=np.int32)
    cur_bytes = n * EXP_BYTES[r_min]
    if cur_bytes >= budget_bytes:
        return plan.reshape(L, E)

    # Check convexity / prune dominated intermediate points on lower convex hull of (B, D)
    hull = [rates[0]]
    for r in rates[1:]:
        while len(hull) >= 2:
            r0, r1 = hull[-2], hull[-1]
            s_prev = (EXP_DIST[r0] - EXP_DIST[r1]) / (EXP_BYTES[r1] - EXP_BYTES[r0])
            s_cur = (EXP_DIST[r1] - EXP_DIST[r]) / (EXP_BYTES[r] - EXP_BYTES[r1])
            if s_cur >= s_prev:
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
        if cur_bytes + db <= budget_bytes:
            plan[idx] = r_new
            cur_bytes += db
    return plan.reshape(L, E)


def plan_routed_bytes(plan: np.ndarray) -> int:
    total = 0
    for r, cnt in zip(*np.unique(plan, return_counts=True)):
        total += int(cnt) * EXP_BYTES[int(r)]
    return total


@torch.no_grad()
def encode_routed_bank(W_cpu: torch.Tensor, rates_needed, device: torch.device):
    """Encode (256, M, K) BF16 experts for only the rates needed in this layer."""
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {}
    if 0 in rates_needed:
        out[0] = torch.zeros((E, M, K), dtype=torch.bfloat16, device="cpu")
    for m, rc in [(8, -8), (4, -4), (2, -2)]:
        if rc in rates_needed:
            buf = torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu")
            e_step = 32
            for e0 in range(0, E, e_step):
                e1 = min(E, e0 + e_step)
                ne = e1 - e0
                wf = W_cpu[e0:e1].to(device, dtype=torch.bfloat16).reshape(ne * M, K)
                buf[e0:e1] = encode_reconstruct_f2bp_frac(wf, m=m, b_rht=b_rht, D_c=D_use, const_scale=True).reshape(ne, M, K).cpu()
            out[rc] = buf

    need_int = any(r in rates_needed for r in (1, 2, 3))
    if need_int:
        for r in (1, 2, 3):
            if r in rates_needed:
                out[r] = torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu")
        e_step = 16 if K == 2048 else 32
        for e0 in range(0, E, e_step):
            e1 = min(E, e0 + e_step)
            ne = e1 - e0
            N = ne * M
            wf = W_cpu[e0:e1].to(device, dtype=torch.float32).reshape(N, K)
            row_sign = torch.where((torch.arange(N, device=device) & 1) == 0, 1.0, -1.0)[:, None]
            wfs = wf * row_sign
            so1 = 100003 * 1
            Wr1 = rht_fwd(wfs, b_rht, so1)
            if 1 in rates_needed:
                sc1_1, U1_1 = _encode_single_stage(Wr1, 1, D_use, balanced=True)
                V1_1 = rht_inv(U1_1, b_rht, so1)
                out[1][e0:e1] = ((sc1_1[:, None] * V1_1) * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                del sc1_1, U1_1, V1_1
            if 2 in rates_needed or 3 in rates_needed:
                sc1, U1 = _encode_single_stage(Wr1, 2, D_use, balanced=True)
                V1 = rht_inv(U1, b_rht, so1)
                rec2 = sc1[:, None] * V1
                if 2 in rates_needed:
                    out[2][e0:e1] = (rec2 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                if 3 in rates_needed:
                    res1 = wfs - rec2
                    so2 = 100003 * 2
                    Wr2 = rht_fwd(res1, b_rht, so2)
                    _, U2_1 = _encode_single_stage(Wr2, 1, D_use, balanced=True)
                    V2_1 = rht_inv(U2_1, b_rht, so2)
                    g11 = (V1 * V1).sum(dim=1); g22 = (V2_1 * V2_1).sum(dim=1); g12 = (V1 * V2_1).sum(dim=1)
                    b1 = (wfs * V1).sum(dim=1); b2 = (wfs * V2_1).sum(dim=1)
                    det = (g11 * g22 - g12 * g12).clamp_min(1e-12)
                    a1 = (g22 * b1 - g12 * b2) / det; a2 = (-g12 * b1 + g11 * b2) / det
                    rec3 = a1[:, None] * V1 + a2[:, None] * V2_1
                    out[3][e0:e1] = (rec3 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
                    del res1, Wr2, U2_1, V2_1, rec3
                del sc1, U1, V1, rec2
            del Wr1, wf, wfs
    return out


def assemble_layer_from_plan(bank, plan_L: np.ndarray, device: torch.device) -> torch.Tensor:
    uniq = np.unique(plan_L)
    if len(uniq) == 1:
        return bank[int(uniq[0])].to(device, dtype=torch.bfloat16)
    first = bank[int(uniq[0])]
    out = torch.empty_like(first, dtype=torch.bfloat16, device=device)
    for r in uniq:
        idx = torch.from_numpy(np.where(plan_L == r)[0])
        out[idx] = bank[int(r)][idx].to(device, dtype=torch.bfloat16)
    return out


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    # Install zero-byte router masking hook on all 40 MoE gates (active only when _pruned_mask_gpu is set)
    for L in range(NUM_LAYERS):
        gate_mod = h.model.model.layers[L].mlp.gate
        orig_fwd = gate_mod.forward
        gate_mod._pruned_mask_gpu = None

        def _make_masked_gate(orig, mod):
            def _fwd(hidden_states):
                out = orig(hidden_states)
                mask = mod._pruned_mask_gpu
                if mask is None:
                    return out
                # Recompute top-k with pruned expert logits masked to -inf!
                logits = torch.nn.functional.linear(hidden_states.reshape(-1, hidden_states.shape[-1]), mod.weight)
                logits = logits.masked_fill(mask.unsqueeze(0), float("-inf"))
                probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
                topk_w, topk_i = torch.topk(probs, mod.top_k, dim=-1)
                if mod.norm_topk_prob:
                    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return logits, topk_w.to(hidden_states.dtype), topk_i
            return _fwd

        gate_mod.forward = _make_masked_gate(orig_fwd, gate_mod)

    # Pre-quantize trunk variants: int4, int3, f2bp2, f2bp1 (for embed only)
    q_int4, q_int3, q_f2bp2 = {}, {}, {}
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        orig = h.trunk_orig_cpu[mk].to(h.device)
        q_int4[mk] = quant_int_rot(orig, 4, group_size=128, rotate=True).cpu()
        q_int3[mk] = quant_int_rot(orig, 3, group_size=128, rotate=True).cpu()
        if mk == "model.embed_tokens.weight":
            K = orig.shape[1]
            b_rht = largest_pow2_divisor(K, cap=2048)
            out_cpu = torch.empty(orig.shape, dtype=torch.bfloat16, device="cpu")
            for r0 in range(0, orig.shape[0], 16384):
                r1 = min(orig.shape[0], r0 + 16384)
                out_cpu[r0:r1] = encode_reconstruct_f2bp(orig[r0:r1], 2, b_rht=b_rht, D_c=min(512, b_rht), rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True).cpu()
            q_f2bp2[mk] = out_cpu
        del orig
    torch.cuda.empty_cache()

    def trunk_mode(prof: str, mk: str) -> str:
        is_emb = mk == "model.embed_tokens.weight"
        is_head = mk == "lm_head.weight"
        if prof == "prot_int4_emb4":
            if not is_emb and not is_head and classify_dense(mk) in CRITICAL_DENSE:
                return "bf16"
            return "int4"
        if prof == "all_int4_emb4":
            return "int4"
        if prof == "d3_e3_h4":
            return "int4" if is_head else "int3"
        if prof == "d3_e2_h4":
            if is_head: return "int4"
            if is_emb: return "f2bp2"
            return "int3"
        raise ValueError(prof)

    def get_trunk(prof: str, mk: str) -> torch.Tensor:
        md = trunk_mode(prof, mk)
        if md == "bf16": return h.trunk_orig_cpu[mk]
        if md == "int4": return q_int4[mk]
        if md == "int3": return q_int3[mk]
        return q_f2bp2[mk]

    def trunk_bytes(prof: str) -> int:
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode(prof, mk)
            if md == "bf16": tb += t.numel() * 2
            elif md == "int4": tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 4, 128)
            elif md == "int3": tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 3, 128)
            else: tb += f2bp_tensor_bytes(t.numel(), t.shape[0], 2)
        return tb

    # Engram fractional tables (nu=6 Triton, 0 scale bytes/row!)
    E_bf16 = h.engram_orig_cpu.to(h.device)
    engram_tables = {
        -2: encode_reconstruct_f2bp_frac(E_bf16, m=2, b_rht=128, D_c=128, const_scale=True),
        -4: encode_reconstruct_f2bp_frac(E_bf16, m=4, b_rht=128, D_c=128, const_scale=True),
        -8: encode_reconstruct_f2bp_frac(E_bf16, m=8, b_rht=128, D_c=128, const_scale=True),
    }
    eng_bytes = {
        -2: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 2, True),
        -4: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 4, True),
        -8: f2bp_frac_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 8, True),
    }
    for rc, tbl in engram_tables.items():
        mse = ((E_bf16.float() - tbl.float()).pow(2).sum() / E_bf16.float().pow(2).sum()).item()
        print(f"[engram] F2BP-{RATE_LABEL[rc]}: {eng_bytes[rc]/1e9:.3f}G | rel_MSE={mse:.4f}", flush=True)

    tb_p4 = trunk_bytes("prot_int4_emb4") + h.other_unquant_bytes
    tb_a4 = trunk_bytes("all_int4_emb4") + h.other_unquant_bytes
    tb_334 = trunk_bytes("d3_e3_h4") + h.other_unquant_bytes
    tb_324 = trunk_bytes("d3_e2_h4") + h.other_unquant_bytes
    print(f"[trunk] prot_int4_emb4={tb_p4/1e9:.3f}G | all_int4_emb4={tb_a4/1e9:.3f}G | d3_e3_h4={tb_334/1e9:.3f}G | d3_e2_h4={tb_324/1e9:.3f}G", flush=True)

    configs = [
        ("Rescue-10G",      build_rescue_routed_plan(p_self, 10.0e9 - tb_p4  - eng_bytes[-2], (-2, 1, 2, 3), 0.5), -2, "prot_int4_emb4"),
        ("Rescue-8G",       build_rescue_routed_plan(p_self,  8.0e9 - tb_a4  - eng_bytes[-2], (-2, 1, 2, 3), 0.5), -2, "all_int4_emb4"),
        ("Rescue-6G",       build_rescue_routed_plan(p_self,  6.0e9 - tb_a4  - eng_bytes[-2], (-4, -2, 1, 2), 0.5), -2, "all_int4_emb4"),
        ("Rescue-4G",       build_rescue_routed_plan(p_self,  4.0e9 - tb_a4  - eng_bytes[-4], (-4, -2, 1),    0.5), -4, "all_int4_emb4"),
        ("Rescue-4G-E0.5",  build_rescue_routed_plan(p_self,  4.0e9 - tb_334 - eng_bytes[-2], (-4, -2, 1),    0.5), -2, "d3_e3_h4"),
        ("Rescue-2G-Live",  build_rescue_routed_plan(p_self,  2.0e9 - tb_324 - eng_bytes[-8], (-8, -4, -2),   0.5), -8, "d3_e2_h4"),
        ("Rescue-2G-E0.25", build_rescue_routed_plan(p_self,  2.0e9 - tb_324 - eng_bytes[-4], (0, -8, -4, -2), 0.5), -4, "d3_e2_h4"),
    ]

    for name, plan, r_eng, prof in configs:
        rb = plan_routed_bytes(plan)
        eb = eng_bytes[r_eng]
        tb = trunk_bytes(prof) + h.other_unquant_bytes
        hist = {RATE_LABEL[int(r)]: int((plan == r).sum()) for r in np.unique(plan)}
        print(f"[plan] {name:16s}: total={(rb+eb+tb)/1e9:5.2f}G (routed={rb/1e9:.2f}G, eng={eb/1e9:.2f}G, trunk={tb/1e9:.2f}G) | hist={hist}", flush=True)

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
        h._set_trunk_param("model.embed_tokens.weight", get_trunk(prof, "model.embed_tokens.weight").to(h.device))
        h_states[name] = [
            h.model.model.embed_tokens(ch.to(h.device)).repeat(1, 1, h.text_cfg.hc_count).cpu()
            for ch in h.chunks
        ]

    t_pass = time.time()
    for L in range(NUM_LAYERS):
        rates_L = set()
        for _, plan, _, _ in configs:
            for r in np.unique(plan[L]):
                rates_L.add(int(r))
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        gu_bank = encode_routed_bank(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), rates_L, h.device)
        dn_bank = encode_routed_bank(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), rates_L, h.device)
        lyr = h.model.model.layers[L]
        for name, plan, r_eng, prof in configs:
            q_gu = assemble_layer_from_plan(gu_bank, plan[L], h.device)
            q_dn = assemble_layer_from_plan(dn_bank, plan[L], h.device)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
            pruned_L = (plan[L] == 0)
            lyr.mlp.gate._pruned_mask_gpu = torch.tensor(pruned_L, dtype=torch.bool, device=h.device) if pruned_L.any() else None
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
            lyr.mlp.gate._pruned_mask_gpu = None
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
            del q_gu, q_dn
        del gu_bank, dn_bank
        if (L + 1) % 8 == 0 or L == 0:
            print(f"[rescue] L{L+1:2d}/{NUM_LAYERS} at {time.time()-t_pass:.0f}s", flush=True)

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    data = json.load(open(out_path))
    existing = {r["name"]: r for r in data["results"]}

    print("\n=== FAR LANDS RESCUE RESULTS (EXACT MATCHED 2,046-TOKEN PROTOCOL) ===", flush=True)
    for name, plan, r_eng, prof in configs:
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, get_trunk(prof, mk).to(h.device))
        h._set_trunk_param("lm_head.weight", get_trunk(prof, "lm_head.weight").to(h.device))
        q_logits = [
            h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device)))[0, :-1].to(torch.bfloat16).cpu()
            for ci in range(len(h.chunks))
        ]
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        m_match = eval_matched_2046(h.ref_logits, q_logits, h.targets)
        routed_b = plan_routed_bytes(plan)
        engram_b = eng_bytes[r_eng]
        trunk_b = trunk_bytes(prof)
        text_b = routed_b + engram_b + trunk_b + h.other_unquant_bytes
        rec = {
            "name": name,
            "size_gb": text_b / 1e9,
            "routed_gb": routed_b / 1e9,
            "engram_gb": engram_b / 1e9,
            "trunk_gb": trunk_b / 1e9,
            "r_eng": RATE_LABEL[r_eng],
            "trunk_profile": prof,
            "plan_hist": {RATE_LABEL[int(r)]: int((plan == r).sum()) for r in np.unique(plan)},
            **m_full,
            **m_match,
        }
        existing[name] = rec
        print(
            f"  {name:16s} | {rec['size_gb']:5.2f}G | "
            f"MATCH(2046): KL={rec['matched_kl_mean']:.5f} Top1={rec['matched_top1_agreement']*100:6.2f}% Top5={rec['matched_top5_agreement']*100:6.2f}% PPL={rec['matched_ppl_quant']:6.2f} | "
            f"FULL(4094): KL={rec['kl_mean']:.5f} Top1={rec['top1_agreement']*100:6.2f}% PPL={rec['ppl_quant']:6.2f}",
            flush=True,
        )

    data["results"] = sorted(existing.values(), key=lambda x: x["size_gb"])
    json.dump(data, open(out_path, "w"), indent=1)
    print(f"Updated {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

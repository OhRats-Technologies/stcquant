#!/usr/bin/env python3
"""Explore the 'Far Lands' of Qwen4-35B-A3B: F2BP-10G, F2BP-8G, F2BP-4G, F2BP-2G
on the exact matched 2,046-token llama.cpp protocol.

Uses discrete marginal-distortion-per-byte water-filling over p_self^0.5 with
rates {0, 1, 2, 3} (rate 0 = pruned cold expert, 0 bytes) and evaluates both
Engram-1bit vs Engram-0bit (dropped) at 10G and 8G.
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
    f2bp_tensor_bytes,
    int_rot_tensor_bytes,
    largest_pow2_divisor,
    quant_int_rot,
    rht_fwd,
    rht_inv,
)

# Exact per-expert byte costs for rates 0, 1, 2, 3
EXP_BYTES = {
    0: 0,
    1: f2bp_tensor_bytes(1024 * 2048, 1024, 1) + f2bp_tensor_bytes(2048 * 512, 2048, 1),
    2: f2bp_tensor_bytes(1024 * 2048, 1024, 2) + f2bp_tensor_bytes(2048 * 512, 2048, 2),
    3: f2bp_tensor_bytes(1024 * 2048, 1024, 3) + f2bp_tensor_bytes(2048 * 512, 2048, 3),
}
# Empirical Gaussian-like F2BP MSE per rate (r=0 drops expert -> 1.0 relative MSE)
EXP_DIST = {0: 1.0, 1: 0.3634, 2: 0.1112, 3: 0.0365}


def build_farlands_routed_plan(p_self: np.ndarray, budget_bytes: float,
                               candidate_rates=(0, 1, 2, 3), alpha_exp: float = 0.5) -> np.ndarray:
    """Exact discrete marginal-distortion-per-byte greedy allocation over p_self^alpha."""
    rates = sorted(candidate_rates)
    L, E = p_self.shape
    w = np.power(np.maximum(p_self, 1e-12), alpha_exp).reshape(-1)
    n = w.size
    r_min = rates[0]
    plan = np.full(n, r_min, dtype=np.int32)
    cur_bytes = n * EXP_BYTES[r_min]
    if cur_bytes >= budget_bytes:
        return plan.reshape(L, E)

    # For each transition r_i -> r_{i+1}, compute marginal gain per byte = w * (D(r_i) - D(r_{i+1})) / (B(r_{i+1}) - B(r_i)).
    # Since D(r) is strictly convex in B(r), marginal gains per byte are strictly decreasing per expert,
    # so sorting all (expert, step) upgrades globally by gain/byte gives the exact convex-hull optimum!
    upgrades = []
    for i in range(len(rates) - 1):
        r0, r1 = rates[i], rates[i + 1]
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


def plan_routed_bytes_farlands(plan: np.ndarray) -> int:
    total = 0
    for r, cnt in zip(*np.unique(plan, return_counts=True)):
        total += int(cnt) * EXP_BYTES[int(r)]
    return total


@torch.no_grad()
def encode_progressive_routed_0to3(W_cpu: torch.Tensor, device: torch.device):
    """Incrementally encode (256, M, K) BF16 tensor into rates {0, 1, 2, 3}."""
    E, M, K = W_cpu.shape
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(512, b_rht)
    out = {
        0: torch.zeros((E, M, K), dtype=torch.bfloat16, device="cpu"),
        1: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu"),
        2: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu"),
        3: torch.empty((E, M, K), dtype=torch.bfloat16, device="cpu"),
    }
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

        # Stage 2 seed 2: R=3 [2, 1]
        so2 = 100003 * 2
        Wr2 = rht_fwd(res1, b_rht, so2)
        _, U2_1 = _encode_single_stage(Wr2, 1, D_use, balanced=True)
        V2_1 = rht_inv(U2_1, b_rht, so2)
        # Joint LS refinement of [V1, V2_1]
        g11 = (V1 * V1).sum(dim=1)
        g22 = (V2_1 * V2_1).sum(dim=1)
        g12 = (V1 * V2_1).sum(dim=1)
        b1 = (wfs * V1).sum(dim=1)
        b2 = (wfs * V2_1).sum(dim=1)
        det = (g11 * g22 - g12 * g12).clamp_min(1e-12)
        a1 = (g22 * b1 - g12 * b2) / det
        a2 = (-g12 * b1 + g11 * b2) / det
        rec3 = a1[:, None] * V1 + a2[:, None] * V2_1
        out[3][e0:e1] = (rec3 * row_sign).to(torch.bfloat16).reshape(ne, M, K).cpu()
        del res1, Wr2, U2_1, V2_1, V1, rec3, wf, wfs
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

    # Pre-quantize trunk dense + embed/lm_head into int4 (RHT-128) and F2BP-2
    q_int4, q_f2bp2 = {}, {}
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        orig = h.trunk_orig_cpu[mk].to(h.device)
        q_int4[mk] = quant_int_rot(orig, 4, group_size=128, rotate=True).cpu()
        K = orig.shape[1]
        b_rht = largest_pow2_divisor(K, cap=2048)
        D_use = min(512, b_rht)
        if orig.shape[0] > 16384:
            out_cpu = torch.empty(orig.shape, dtype=torch.bfloat16, device="cpu")
            for r0 in range(0, orig.shape[0], 16384):
                r1 = min(orig.shape[0], r0 + 16384)
                out_cpu[r0:r1] = encode_reconstruct_f2bp(
                    orig[r0:r1], 2, b_rht=b_rht, D_c=D_use,
                    rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
                ).cpu()
            q_f2bp2[mk] = out_cpu
        else:
            q_f2bp2[mk] = encode_reconstruct_f2bp(
                orig, 2, b_rht=b_rht, D_c=D_use,
                rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
            ).cpu()
        del orig
    torch.cuda.empty_cache()

    def trunk_mode_for_key(profile: str, mk: str) -> str:
        if profile == "prot_int4_emb4":
            if mk in ("model.embed_tokens.weight", "lm_head.weight"):
                return "int4rot"
            if classify_dense(mk) in CRITICAL_DENSE:
                return "bf16"
            return "int4rot"
        if profile == "all_int4_emb4":
            return "int4rot"
        if profile == "all_f2bp2_emb2":
            return "f2bp2"
        raise ValueError(profile)

    def get_trunk_w(profile: str, mk: str) -> torch.Tensor:
        md = trunk_mode_for_key(profile, mk)
        if md == "bf16":
            return h.trunk_orig_cpu[mk]
        if md == "int4rot":
            return q_int4[mk]
        return q_f2bp2[mk]

    def trunk_bytes_for_profile(profile: str) -> int:
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            md = trunk_mode_for_key(profile, mk)
            if md == "bf16":
                tb += t.numel() * 2
            elif md == "int4rot":
                tb += int_rot_tensor_bytes(t.numel(), t.shape[0], 4, 128)
            else:
                tb += f2bp_tensor_bytes(t.numel(), t.shape[0], 2)
        return tb

    eng1_bytes = f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, 1)
    tb_p4 = trunk_bytes_for_profile("prot_int4_emb4") + h.other_unquant_bytes
    tb_a4 = trunk_bytes_for_profile("all_int4_emb4") + h.other_unquant_bytes
    tb_f2 = trunk_bytes_for_profile("all_f2bp2_emb2") + h.other_unquant_bytes

    configs = [
        ("FarLands-10G-E1", build_farlands_routed_plan(p_self, 10.0e9 - tb_p4 - eng1_bytes, (1, 2, 3), 0.5), 1, "prot_int4_emb4"),
        ("FarLands-10G-E0", build_farlands_routed_plan(p_self, 10.0e9 - tb_p4,              (1, 2, 3), 0.5), 0, "prot_int4_emb4"),
        ("FarLands-8G-E1",  build_farlands_routed_plan(p_self,  8.0e9 - tb_a4 - eng1_bytes, (0, 1, 2), 0.5), 1, "all_int4_emb4"),
        ("FarLands-8G-E0",  build_farlands_routed_plan(p_self,  8.0e9 - tb_p4,              (1, 2, 3), 0.5), 0, "prot_int4_emb4"),
        ("FarLands-4G-E0",  build_farlands_routed_plan(p_self,  4.0e9 - tb_a4,              (0, 1, 2), 0.5), 0, "all_int4_emb4"),
        ("FarLands-2G-E0",  build_farlands_routed_plan(p_self,  2.0e9 - tb_f2,              (0, 1, 2), 0.5), 0, "all_f2bp2_emb2"),
    ]

    for name, plan, r_eng, prof in configs:
        rb = plan_routed_bytes_farlands(plan)
        eb = eng1_bytes if r_eng == 1 else 0
        tb = trunk_bytes_for_profile(prof) + h.other_unquant_bytes
        hist = {int(r): int((plan == r).sum()) for r in np.unique(plan)}
        kept_mass = float(p_self[plan > 0].sum() / p_self.sum()) * 100.0
        print(f"[plan] {name:16s}: total={(rb+eb+tb)/1e9:5.2f}G (routed={rb/1e9:.2f}G, eng={eb/1e9:.2f}G, trunk={tb/1e9:.2f}G) | hist={hist} | kept_mass={kept_mass:.2f}%", flush=True)

    engram_tables = {
        0: torch.zeros_like(h.engram_orig_cpu, device=h.device),
        1: encode_reconstruct_f2bp(
            h.engram_orig_cpu.to(h.device), 1, b_rht=128, D_c=128,
            rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
        ),
    }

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
        gu_bank = encode_progressive_routed_0to3(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), h.device)
        dn_bank = encode_progressive_routed_0to3(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), h.device)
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
            print(f"[farlands] L{L+1:2d}/{NUM_LAYERS} at {time.time()-t_pass:.0f}s", flush=True)

    out_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")
    data = json.load(open(out_path))
    existing = {r["name"]: r for r in data["results"]}

    print("\n=== FAR LANDS RESULTS (EXACT MATCHED 2,046-TOKEN PROTOCOL) ===", flush=True)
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
        routed_b = plan_routed_bytes_farlands(plan)
        engram_b = eng1_bytes if r_eng == 1 else 0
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
            f"  {name:16s} | {rec['size_gb']:5.2f}G | "
            f"MATCH(2046): KL={rec['matched_kl_mean']:.5f} Top1={rec['matched_top1_agreement']*100:6.2f}% | "
            f"FULL(4094): KL={rec['kl_mean']:.5f} Top1={rec['top1_agreement']*100:6.2f}%",
            flush=True,
        )

    data["results"] = sorted(existing.values(), key=lambda x: x["size_gb"])
    json.dump(data, open(out_path, "w"), indent=1)
    print(f"Updated {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

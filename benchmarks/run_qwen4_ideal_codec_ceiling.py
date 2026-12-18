#!/usr/bin/env python3
"""Ideal-codec ceiling: how much headroom does the codec leave at each model size?

For each frontier configuration, run two paths with the same rate allocation and the
same stored bytes per tensor:
  actual  the measured codec (F2BP routed experts and Engram, RHT int trunk)
  ideal   every quantized tensor replaced by the Gaussian backward test channel at the
          same effective rate R_eff = 8 * bytes / numel (scale overhead included):
              W_hat = (1 - D) W + sqrt(D (1 - D)) * sigma_row * z,   D = 4^(-R_eff)
          This MSE, D * sigma_row^2, is achievable for any source of that variance
          (the Gaussian source is the worst case for MSE). The error law itself is a
          modelling choice.
Exact (BF16) and pruned (rate 0) tensors are identical in both paths. Routing is hard top-8.
All paths are scored against the in-run BF16 path (same kernels) and, for continuity,
against the stored reference. Paired 64-token block bootstrap for actual vs ideal.

Writes benchmarks/results/qwen4_ideal_codec_ceiling.json and checkpoints the latest
layer to artifacts/ideal_codec_ceiling/latest.pt.
"""
import argparse
import json
import math
import os
import re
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
    ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, NUM_EXPERTS, NUM_LAYERS, Qwen4StreamingHarness, build_piso_routed_plan,
)
from benchmarks.run_qwen4_breakthrough_matched import (
    EXACT_DENSE_EMBED_BYTES, EXACT_ENGRAM_BYTES, assemble_layer_from_plan, build_tail_pself_plan, plan_routed_bytes,
)
from benchmarks.run_qwen4_frontier_batched import CRITICAL_DENSE, classify_dense
from benchmarks.qwen4_codecs import encode_routed_bank_any
from benchmarks.run_qwen4_farlands_rescue import build_rescue_routed_plan as build_rescue_plan
from stcquant.f2bp_codec import (
    encode_reconstruct_f2bp, encode_reconstruct_f2bp_frac, largest_pow2_divisor, f2bp_frac_tensor_bytes, f2bp_tensor_bytes,
    int_rot_tensor_bytes, quant_int_rot,
)
from stcquant.pareto_solver import solve_pareto_plan

GU_SHAPE, DN_SHAPE = (1024, 2048), (2048, 512)
GROUP = 128


def tensor_bytes(code, numel, rows):
    if code == 0:
        return 0
    if code == 16:
        return numel * 2
    if code < 0:
        return f2bp_frac_tensor_bytes(numel, rows, -code, True)
    return f2bp_tensor_bytes(numel, rows, code)


def r_eff(code, numel, rows):
    return 8.0 * tensor_bytes(code, numel, rows) / numel


@torch.no_grad()
def ideal(W, R, seed):
    """Gaussian backward test channel per row. R: float or tensor broadcastable to rows."""
    Wf = W.float()
    D = torch.as_tensor(4.0, device=W.device).pow(-torch.as_tensor(R, device=W.device, dtype=torch.float32))
    s2 = Wf.pow(2).mean(-1, keepdim=True)
    g = torch.Generator(device=W.device).manual_seed(int(seed))
    z = torch.randn(Wf.shape, generator=g, device=W.device)
    return ((1.0 - D) * Wf + (D * (1.0 - D) * s2).sqrt() * z).to(torch.bfloat16)


@torch.no_grad()
def ideal_experts(orig, plan_L, shape, seed):
    """orig: (E, M, K) bf16 on GPU; per-expert rate codes plan_L."""
    out = torch.empty_like(orig)
    M, K = shape
    for e0 in range(0, orig.shape[0], 32):
        codes = plan_L[e0:e0 + 32]
        R = torch.tensor([r_eff(int(c), M * K, M) if c not in (0, 16) else 0.0 for c in codes],
                         device=orig.device).view(-1, 1, 1)
        blk = ideal(orig[e0:e0 + 32], R, seed + e0)
        for j, c in enumerate(codes):
            if c == 16:
                blk[j] = orig[e0 + j]
            elif c == 0:
                blk[j].zero_()
        out[e0:e0 + 32] = blk
    return out


def rel_mse(a, b):
    num = den = 0.0
    for e0 in range(0, a.shape[0], 32):
        af, bf = a[e0:e0 + 32].float(), b[e0:e0 + 32].float()
        num += float((af - bf).pow(2).sum())
        den += float(bf.pow(2).sum())
    return num / max(den, 1e-30)


F2BP2 = ("f2bp", 2, None)  # F2BP rate-2 embedding of the d3_e2_h4 rescue trunk
F2BP4 = ("f2bp", 4, None)  # all_f2bp4 trunk: 2.8 dB from ideal vs 6.2 dB for RTN int4 (qwen4_trunk4_codec_mse.json)


def spec_bytes(sp, t):
    if sp[0] == "f2bp":
        return f2bp_tensor_bytes(t.numel(), t.shape[0], sp[1])
    return int_rot_tensor_bytes(t.numel(), t.shape[0], sp[0], sp[1])


def trunk_spec(prof, mk):
    """(bits, group_size, rotate) for an int trunk tensor, or None when it stays BF16.

    Matches benchmarks/run_qwen4_breakthrough_matched.py (prot_int6_emb8, bf16_exact_pack)
    and the rescue runner (all_int4_emb4).
    """
    is_eh = mk in ("model.embed_tokens.weight", "lm_head.weight")
    if prof == "bf16_exact_pack":
        return None
    if prof == "prot_int6_emb8":
        if is_eh:
            return (8, 0, False)
        return None if classify_dense(mk) in CRITICAL_DENSE else (6, GROUP, True)
    if prof == "prot_int8_emb8":
        return None if not is_eh and classify_dense(mk) in CRITICAL_DENSE else (8, 0, False)
    if prof == "all_int4_emb4":
        return (4, GROUP, True)
    if prof == "all_f2bp4":
        return F2BP4
    if prof == "prot_int4_emb4":
        return None if not is_eh and classify_dense(mk) in CRITICAL_DENSE else (4, GROUP, True)
    if prof == "d3_e2_h4":
        if mk == "lm_head.weight":
            return (4, GROUP, True)
        return F2BP2 if mk == "model.embed_tokens.weight" else (3, GROUP, True)
    raise ValueError(prof)


def comp(codec, part):
    """Codec used for one component: 'ideal' for the all-ideal path or 'ideal:<part>'."""
    return "ideal" if codec in ("ideal", f"ideal:{part}") else "actual"


def stable_seed(*parts):
    s = 1469598103
    for p in parts:
        for ch in str(p):
            s = (s * 1099511628211 + ord(ch)) % (2 ** 31 - 1)
    return s


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default=os.path.join(ROOT, "artifacts", "ideal_codec_ceiling"))
    ap.add_argument("--max-layers", type=int, default=NUM_LAYERS)
    ap.add_argument("--attribute", action="store_true",
                    help="add one-component-ideal paths (routed, engram, trunk) per configuration")
    ap.add_argument("--out-name", default="qwen4_ideal_codec_ceiling.json")
    ap.add_argument("--trunk-test", action="store_true", help="Rescue-4/6/8G with RTN int4 vs F2BP-4 trunk at equal bytes")
    ap.add_argument("--wall", action="store_true", help="every recipe on the Pareto wall (21 sizes, 2 to 62 GB)")
    ap.add_argument("--dry-run", action="store_true", help="print config sizes and exit")
    args = ap.parse_args()
    os.makedirs(args.art_dir, exist_ok=True)
    ck_path = os.path.join(args.art_dir, "latest.pt")
    t0 = time.time()

    h = Qwen4StreamingHarness()
    dev = h.device
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]

    def trunk_bytes(prof):
        if prof == "bf16_exact_pack":
            return EXACT_DENSE_EMBED_BYTES + h.other_unquant_bytes
        tb = 0
        for mk in h.dense_linear_names + h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            sp = trunk_spec(prof, mk)
            tb += t.numel() * 2 if sp is None else spec_bytes(sp, t)
        return tb + h.other_unquant_bytes

    eng_bytes = lambda c: EXACT_ENGRAM_BYTES if c == 16 else tensor_bytes(c, ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS)

    def pself_plan(mean_r, alpha=0.5):
        lo, hi = int(math.floor(mean_r)), int(math.ceil(mean_r))
        b = lambda r: f2bp_tensor_bytes(GU_SHAPE[0] * GU_SHAPE[1], GU_SHAPE[0], r) + \
            f2bp_tensor_bytes(DN_SHAPE[0] * DN_SHAPE[1], DN_SHAPE[0], r)
        frac = mean_r - lo
        budget = NUM_LAYERS * NUM_EXPERTS * (b(lo) * (1.0 - frac) + b(hi) * frac)
        return build_piso_routed_plan(p_self, float(budget), candidate_rates=(1, 2, 3, 4, 5, 6), alpha_exp=alpha)

    sv = {g: solve_pareto_plan(g, p_self, alpha_exp=0.5, name=f"Solver-{g}G") for g in (30.4, 34.4, 35.7, 51.4)}
    pl30, pl34 = sv[30.4], sv[34.4]
    if args.trunk_test:
        tb = trunk_bytes
        # Same total bytes per pair; the F2BP-4 trunk's saved bytes go to the routed plan.
        configs = []
        for g, e, rates in ((4.0, -4, (-4, -2, 1)), (6.0, -2, (-4, -2, 1, 2)), (8.0, -2, (-2, 1, 2, 3))):
            for prof, tag in (("all_int4_emb4", ""), ("all_f2bp4", "-T4F")):
                configs.append((f"Rescue-{g:.0f}G{tag}", build_rescue_plan(p_self, g * 1e9 - tb(prof) - eng_bytes(e), rates, 0.5),
                                e, prof))
    elif args.wall:
        tb = trunk_bytes
        k18 = np.full((NUM_LAYERS, NUM_EXPERTS), 16, dtype=np.int32)
        k18[18:29], k18[29:40] = 6, 5
        # Every recipe on the KL wall of benchmarks/results/qwen4_pareto_wall.json, rebuilt by its original builder.
        configs = [
            ("Rescue-2G-E0.25", build_rescue_plan(p_self, 2.0e9 - tb("d3_e2_h4") - eng_bytes(-4), (0, -8, -4, -2), 0.5), -4, "d3_e2_h4"),
            ("Rescue-4G", build_rescue_plan(p_self, 4.0e9 - tb("all_int4_emb4") - eng_bytes(-4), (-4, -2, 1), 0.5), -4, "all_int4_emb4"),
            ("Rescue-6G", build_rescue_plan(p_self, 6.0e9 - tb("all_int4_emb4") - eng_bytes(-2), (-4, -2, 1, 2), 0.5), -2, "all_int4_emb4"),
            ("Rescue-8G", build_rescue_plan(p_self, 8.0e9 - tb("all_int4_emb4") - eng_bytes(-2), (-2, 1, 2, 3), 0.5), -2, "all_int4_emb4"),
            ("Rescue-10G", build_rescue_plan(p_self, 10.0e9 - tb("prot_int4_emb4") - eng_bytes(-2), (-2, 1, 2, 3), 0.5), -2, "prot_int4_emb4"),
            ("Pself-R2.0-E1", pself_plan(2.0), 1, "prot_int6_emb8"),
            ("Pself-R2.0-E2", pself_plan(2.0), 2, "prot_int6_emb8"),
            ("Pself-R2.5-E2", pself_plan(2.5), 2, "prot_int6_emb8"),
            ("Pself-G3D3E2-A0.5", pself_plan(3.0), 2, "prot_int6_emb8"),
            ("Pself-R3.5-E2", pself_plan(3.5), 2, "prot_int6_emb8"),
            ("Pself-G4D4E2-A0.5", pself_plan(4.0), 2, "prot_int6_emb8"),
            ("Pself-R4.5-E3", pself_plan(4.5), 3, "prot_int8_emb8"),
            ("Solver-30G", pl30.routed_plan, pl30.engram_rate, "bf16_exact_pack"),
            ("Solver-34G", pl34.routed_plan, pl34.engram_rate, "bf16_exact_pack"),
            ("Pself-Q4-R5.3E4-A0.5", pself_plan(5.3), 4, "prot_int8_emb8"),
            ("Solver-36G", sv[35.7].routed_plan, sv[35.7].engram_rate, "bf16_exact_pack"),
            ("Pself-Q5-R5.6E4-BF16T", pself_plan(5.6), 4, "bf16_exact_pack"),
            ("Pself-Q5-R5.8E5-BF16T", pself_plan(5.8), 5, "bf16_exact_pack"),
            ("Hybrid-Q6-K4-PselfR4.5", build_tail_pself_plan(p_self, 4, 16.5e9, alpha_exp=0.5), 16, "bf16_exact_pack"),
            ("Solver-51G", sv[51.4].routed_plan, sv[51.4].engram_rate, "bf16_exact_pack"),
            ("Hybrid-K18-11R6-11R5", k18, 16, "bf16_exact_pack"),
        ]
    else:
      configs = [
        ("Rescue-8G", build_rescue_plan(p_self, 8.0e9 - trunk_bytes("all_int4_emb4") - eng_bytes(-2), (-2, 1, 2, 3), 0.5),
         -2, "all_int4_emb4"),
        ("Pself-R2.0-E1", pself_plan(2.0), 1, "prot_int6_emb8"),
        ("Pself-G3D3E2-A0.5", pself_plan(3.0), 2, "prot_int6_emb8"),
        ("Solver-30G", pl30.routed_plan, pl30.engram_rate, "bf16_exact_pack"),
        ("Solver-34G", pl34.routed_plan, pl34.engram_rate, "bf16_exact_pack"),
      ]
    meta = {}
    for name, plan, r_eng, prof in configs:
        rb = plan_routed_bytes(plan) if (plan > 0).all() else \
            sum(tensor_bytes(int(c), GU_SHAPE[0] * GU_SHAPE[1], GU_SHAPE[0]) +
                tensor_bytes(int(c), DN_SHAPE[0] * DN_SHAPE[1], DN_SHAPE[0]) for c in plan.reshape(-1))
        u, n = np.unique(plan, return_counts=True)
        meta[name] = {"size_gb": (rb + eng_bytes(r_eng) + trunk_bytes(prof)) / 1e9, "r_eng": r_eng,
                      "trunk_profile": prof, "plan_hist": {int(a): int(b) for a, b in zip(u, n)}}
        print(f"[cfg] {name:18s} {meta[name]['size_gb']:6.2f} GB eng={r_eng} trunk={prof} hist={meta[name]['plan_hist']}", flush=True)

    if args.dry_run:
        return
    codecs = ("actual", "ideal") + (("ideal:routed", "ideal:engram", "ideal:trunk") if args.attribute else ())
    paths = ["bf16"] + [f"{n}|{c}" for n, _, _, prof in configs for c in codecs
                        if not (c == "ideal:trunk" and prof == "bf16_exact_pack")]

    # Engram tables (active rows only).
    E0 = h.engram_orig_cpu.to(dev)
    eng = {}
    for _, _, r, _ in configs:
        if r in eng:
            continue
        if r == 16:  # exact lossless pack: both paths keep BF16
            eng[r] = {"actual": E0, "ideal": E0}
            continue
        act = encode_reconstruct_f2bp_frac(E0, m=-r, b_rht=128, D_c=128, const_scale=True) if r < 0 else \
            encode_reconstruct_f2bp(E0, r, b_rht=128, D_c=128, rot_mode="fresh", joint_ls=True, balanced=True,
                                    alt_row_sign=True)
        idl = ideal(E0, 8.0 * eng_bytes(r) / ENGRAM_NUMEL, stable_seed("engram", r))
        eng[r] = {"actual": act, "ideal": idl}
        print(f"[engram] r={r} R_eff={8.0*eng_bytes(r)/ENGRAM_NUMEL:.3f} relMSE actual={rel_mse(act[None], E0[None]):.4e} "
              f"ideal={rel_mse(idl[None], E0[None]):.4e}", flush=True)

    trunk_cache = {}

    def trunk_tensor(prof, codec, mk):
        sp = trunk_spec(prof, mk)
        if sp is None:
            return h.trunk_orig_cpu[mk].to(dev)
        b, grp, rot = sp
        key = (sp, codec, mk)
        if key not in trunk_cache:
            o = h.trunk_orig_cpu[mk]
            rr = 8.0 * spec_bytes(sp, o) / o.numel()
            out = torch.empty(o.shape, dtype=torch.bfloat16)
            b_rht = largest_pow2_divisor(o.shape[1])
            # Rows are independent (groups and RHT act along columns); blocks bound GPU temporaries.
            for r0 in range(0, o.shape[0], 16384):
                blk = o[r0:r0 + 16384].to(dev)
                if codec != "actual":
                    q = ideal(blk, rr, stable_seed(mk, b, r0))
                elif sp[0] == "f2bp":
                    q = encode_reconstruct_f2bp(blk, sp[1], b_rht=b_rht, D_c=min(512, b_rht), rot_mode="fresh",
                                                joint_ls=True, balanced=True, alt_row_sign=True)
                else:
                    q = quant_int_rot(blk, b, group_size=grp, rotate=rot)
                out[r0:r0 + 16384] = q.to(torch.bfloat16).cpu()
            # CPU-resident: the wall run touches five trunk codecs, too many to keep on the GPU.
            trunk_cache[key] = out
        return trunk_cache[key].to(dev, non_blocking=True)

    def path_cfg(p):
        if p == "bf16":
            return None, None
        n, c = p.split("|")
        return next(x for x in configs if x[0] == n), c

    layer_keys = {L: [] for L in range(NUM_LAYERS)}
    extra_keys = []
    for mk in h.dense_linear_names:
        m = re.match(r"model\.layers\.(\d+)\.", mk)
        (layer_keys[int(m.group(1))] if m else extra_keys).append(mk)

    pos_embs, attn_masks, conv_masks, ple_ids_list = [], [], [], []
    for ch in h.chunks:
        inp = ch.to(dev)
        emb = h.model.model.embed_tokens(inp)
        pos_ids = torch.arange(emb.shape[1], device=dev).view(1, 1, -1).expand(3, 1, -1)
        kw = {"config": h.text_cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        cm = create_recurrent_attention_mask(**kw)
        ple_ids = inp
        if cm is not None:
            eos_id = h.text_cfg.eos_token_id
            eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
            ple_ids = torch.where(cm.bool(), ple_ids, eos_id)
        pos_embs.append(h.model.model.rotary_emb(emb, pos_ids))
        attn_masks.append(create_compression_mask(**kw))
        conv_masks.append(cm)
        ple_ids_list.append(ple_ids)
    n_ch = len(h.chunks)

    start = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        h_states, diag, start = ck["h_states"], ck["diag"], ck["layer"] + 1
    else:
        h_states, diag = {}, []
        for p in paths:
            cfg, codec = path_cfg(p)
            prof = "bf16_exact_pack" if cfg is None else cfg[3]
            h._set_trunk_param("model.embed_tokens.weight", trunk_tensor(prof, comp(codec, "trunk"), "model.embed_tokens.weight"))
            h_states[p] = [h.model.model.embed_tokens(ch.to(dev)).repeat(1, 1, h.text_cfg.hc_count).cpu()
                           for ch in h.chunks]
    print(f"[ckpt] start_layer={start}/{NUM_LAYERS}", flush=True)

    t_pass = time.time()
    for L in range(start, min(NUM_LAYERS, args.max_layers)):
        trunk_cache.clear()
        rates = set()
        for _, plan, _, _ in configs:
            rates.update(int(r) for r in np.unique(plan[L]))
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        W_gu = h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu)
        W_dn = h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn)
        gu_bank = encode_routed_bank_any(W_gu, rates | {16}, dev)
        dn_bank = encode_routed_bank_any(W_dn, rates | {16}, dev)
        o_gu, o_dn = W_gu.to(dev, torch.bfloat16), W_dn.to(dev, torch.bfloat16)
        lyr = h.model.model.layers[L]
        drow = {"layer": L}
        for p in paths:
            cfg, codec = path_cfg(p)
            if cfg is None:
                g_, d_, prof, r_eng = o_gu, o_dn, "bf16_exact_pack", None
            else:
                name, plan, r_eng, prof = cfg
                if comp(codec, "routed") == "actual":
                    g_ = assemble_layer_from_plan(gu_bank, plan[L], dev)
                    d_ = assemble_layer_from_plan(dn_bank, plan[L], dev)
                else:
                    g_ = ideal_experts(o_gu, plan[L], GU_SHAPE, stable_seed("gu", L))
                    d_ = ideal_experts(o_dn, plan[L], DN_SHAPE, stable_seed("dn", L))
                drow[f"{p}|routed_relmse"] = 0.5 * (rel_mse(g_, o_gu) + rel_mse(d_, o_dn))
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(g_, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(d_, requires_grad=False)
            for mk in layer_keys[L]:
                h._set_trunk_param(mk, trunk_tensor(prof, comp(codec, "trunk"), mk))
            h.engram_active_gpu = E0 if r_eng is None else eng[r_eng][comp(codec, "engram")]
            for ci in range(n_ch):
                h._active_chunk_idx = ci
                h_states[p][ci] = lyr(
                    h_states[p][ci].to(dev), position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci],
                ).cpu()
            if cfg is not None:
                del g_, d_
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        for mk in layer_keys[L]:
            h._set_trunk_param(mk, h.trunk_orig_cpu[mk].to(dev))
        del gu_bank, dn_bank, o_gu, o_dn
        torch.cuda.empty_cache()
        diag.append(drow)
        tmp = ck_path + ".tmp"
        torch.save({"layer": L, "h_states": h_states, "diag": diag}, tmp)
        os.replace(tmp, ck_path)
        gaps = " ".join(
            f"{n.split('-')[0][:6]}{10*math.log10(max(drow[f'{n}|actual|routed_relmse'], 1e-30)/max(drow[f'{n}|ideal|routed_relmse'], 1e-30)):+.2f}dB"
            for n, _, _, _ in configs)
        print(f"[ceil] L{L+1:2d}/{NUM_LAYERS} {time.time()-t_pass:.0f}s routed actual/ideal MSE gap: {gaps}", flush=True)

    if args.max_layers < NUM_LAYERS:
        print("[smoke] stopping before readout", flush=True)
        return

    def logits(p, ci):
        cfg, codec = path_cfg(p)
        prof = "bf16_exact_pack" if cfg is None else cfg[3]
        trunk_cache.clear()
        for mk in extra_keys + ["lm_head.weight"]:
            h._set_trunk_param(mk, trunk_tensor(prof, comp(codec, "trunk"), mk))
        return h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[p][ci].to(dev)))[0, 1024:2047].float()

    # Stream one chunk at a time: full-vocabulary log-probs are ~1 GB each.
    acc = {p: {k: [] for k in ("kl_run", "t1_run", "kl_ref", "t1_ref")} for p in paths[1:]}
    for ci in range(n_ch):
        lp_run = F.log_softmax(logits("bf16", ci), -1)
        lp_ref = F.log_softmax(h.ref_logits[ci][1024:2047].to(dev).float(), -1)
        for p in paths[1:]:
            lq = F.log_softmax(logits(p, ci), -1)
            for lp, tag in ((lp_run, "run"), (lp_ref, "ref")):
                acc[p][f"kl_{tag}"].append((lp.exp() * (lp - lq)).sum(-1).cpu())
                acc[p][f"t1_{tag}"].append((lp.argmax(-1) == lq.argmax(-1)).float().cpu())
            del lq
            trunk_cache.clear()
            torch.cuda.empty_cache()
        del lp_run, lp_ref
    arr = {p: {k: torch.cat(v).numpy() for k, v in d.items()} for p, d in acc.items()}

    rng = np.random.default_rng(0)
    B = 64
    res = {"configs": meta, "diag": diag, "rows": []}
    for name, _, _, _ in configs:
        a, i = arr[f"{name}|actual"], arr[f"{name}|ideal"]
        row = {"name": name, "size_gb": meta[name]["size_gb"]}
        for k in ("kl_run", "t1_run", "kl_ref", "t1_ref"):
            row[f"actual_{k}"], row[f"ideal_{k}"] = float(a[k].mean()), float(i[k].mean())
        for k in ("kl_run", "t1_run"):
            dl = i[k] - a[k]
            nb = len(dl) // B
            blk = dl[:nb * B].reshape(nb, B).mean(1)
            bs = np.array([blk[rng.integers(0, nb, nb)].mean() for _ in range(5000)])
            row[f"ideal_minus_actual_{k}"] = float(dl.mean())
            row[f"ideal_minus_actual_{k}_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        res["rows"].append(row)
        print(f"  {name:18s} {row['size_gb']:6.2f}G | vs in-run BF16: actual KL={row['actual_kl_run']:.5f} "
              f"T1={row['actual_t1_run']*100:6.2f}% ideal KL={row['ideal_kl_run']:.5f} T1={row['ideal_t1_run']*100:6.2f}% "
              f"dKL={row['ideal_minus_actual_kl_run']:+.5f} CI{[round(x, 5) for x in row['ideal_minus_actual_kl_run_ci95']]} "
              f"| vs stored ref: actual {row['actual_kl_ref']:.5f} ideal {row['ideal_kl_ref']:.5f}", flush=True)
    for name, _, _, _ in configs:
        a = arr[f"{name}|actual"]
        for c in codecs[2:]:
            if f"{name}|{c}" not in arr:
                continue
            i = arr[f"{name}|{c}"]
            dl = i["kl_run"] - a["kl_run"]
            nb = len(dl) // B
            blk = dl[:nb * B].reshape(nb, B).mean(1)
            bs = np.array([blk[rng.integers(0, nb, nb)].mean() for _ in range(5000)])
            ci95 = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res.setdefault("attribution", []).append({
                "name": name, "codec": c, "kl_run": float(i["kl_run"].mean()), "t1_run": float(i["t1_run"].mean()),
                "dkl_vs_actual": float(dl.mean()), "dkl_ci95": ci95,
                "dt1_vs_actual": float((i["t1_run"] - a["t1_run"]).mean())})
            print(f"    {name:18s} {c:13s} KL={i['kl_run'].mean():.5f} T1={i['t1_run'].mean()*100:6.2f}% "
                  f"dKL={dl.mean():+.5f} CI[{ci95[0]:+.5f},{ci95[1]:+.5f}] dT1={(i['t1_run']-a['t1_run']).mean()*100:+.2f}pp",
                  flush=True)
    out = os.path.join(ROOT, "benchmarks", "results", args.out_name)
    json.dump(res, open(out, "w"), indent=1)
    np.savez(os.path.join(args.art_dir, "per_token.npz"), **{f"{p}|{k}": v for p, d in arr.items() for k, v in d.items()})
    print(f"Wrote {out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

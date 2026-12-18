#!/usr/bin/env python3
"""One-multiplier Platonic wall for Qwen4-35B-A3B.

Every unit (dense tensor, embed, lm_head, each expert's gate_up and down, Engram table)
is encoded at slope lam = mu / w_u, where w_u is its measured Fisher sensitivity
(`benchmarks/probe_qwen4_fisher_sensitivity.py`) and mu is one multiplier per size tier.
The encoder returns the operating point minimizing squared error + lam * bits among
zero, lossless, RHT-ECTCQ and KLT-ECTCQ (`STCQuant/F2BP/LagrangianWall.lean`). mu is set by
bisection on the predicted size (`stcquant/lagrangian_plan.py`); reported sizes are
measured code lengths. No rate grid, rounding, rate floor, size threshold or class gap.

Inputs: unit statistics (`scripts/qwen4_unit_stats.py`), sensitivities, measured lossless
rates per class (`benchmarks/results/qwen4_hybrid_packed_size.json`), ECTCQ calibration.
Evaluation: matched 2,046-token protocol against the stored reference and the in-run BF16 path.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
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

from benchmarks.bench_f2bp_dynamic_qwen4 import (  # noqa: E402
    ENGRAM_NUMEL,
    NUM_EXPERTS,
    NUM_LAYERS,
)
from stcquant.lagrangian_plan import (
    CHOICES, Units, load_probit_flip_model, solve, solve_probit_mm, subtract_frozen_floor,
)  # noqa: E402

DEFAULT_TARGETS = "2,4,6,8,10,13.94,16.5,18.55,20.59,24.62,30.4,34.4,37.45,51.4,61.95"


def load_units(stats_path: str, sens_path: str, packed_json: str) -> Units:
    st = np.load(stats_path)
    sens = json.load(open(sens_path))
    su = sens["units"]
    w_exp = np.load(sens["experts_npz"])["w_expert"]
    pk = json.load(open(packed_json))["pack"]
    eng_bpw, routed_bpw, trunk_bpw = pk["category_bits_per_weight"]
    names, kinds = st["names"], st["kinds"]
    w = np.zeros(len(names))
    ll = np.zeros(len(names))
    for i, (n, k) in enumerate(zip(names, kinds)):
        k = str(k)
        if k.startswith("expert."):
            _, L, e = k.split(".")
            w[i], ll[i] = w_exp[int(L), int(e)], routed_bpw
        elif k == "engram":
            w[i], ll[i] = su["engram"]["w_per_weight"], eng_bpw
        elif k == "head":
            w[i], ll[i] = su["embed" if str(n) == "model.embed_tokens.weight" else "lm_head"]["w_per_weight"], trunk_bpw
        else:  # trunk.L or head_dense
            w[i], ll[i] = su[k]["w_per_weight"], trunk_bpw
    numel = st["rows"].astype(np.float64) * st["cols"].astype(np.float64)
    return Units(names=names, kinds=kinds, numel=numel, mean_sq=st["mean_sq"], quantiles=st["quantiles"],
                 w=w, lossless_bpw=ll)


def summarize(units: Units, plan: Dict) -> Dict:
    out = {}
    groups = {"trunk": np.array([str(k).startswith("trunk.") or str(k) in ("head", "head_dense") for k in units.kinds]),
              "routed": np.array([str(k).startswith("expert.") for k in units.kinds]),
              "engram": np.array([str(k) == "engram" for k in units.kinds])}
    for g, m in groups.items():
        out[g] = {
            "bpw": float(plan["bits"][m].sum() / units.numel[m].sum()),
            **{c: int((plan["choice"][m] == j).sum()) for j, c in enumerate(CHOICES)},
        }
    em = groups["routed"]
    # An expert is pruned when both of its tensors choose zero.
    ek = units.kinds[em]
    zero = plan["choice"][em] == 0
    per_expert: Dict[str, int] = {}
    for k, z in zip(ek, zero):
        per_expert[str(k)] = per_expert.get(str(k), 0) + int(z)
    out["pruned_experts"] = sum(1 for v in per_expert.values() if v == 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=os.path.join(ROOT, "artifacts", "lagrangian_wall", "unit_stats.npz"))
    ap.add_argument("--sensitivity", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_fisher_sensitivity.json"))
    ap.add_argument("--packed-json", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_hybrid_packed_size.json"))
    ap.add_argument("--targets-gb", default=DEFAULT_TARGETS)
    ap.add_argument("--bisect-iters", type=int, required=True)
    ap.add_argument("--expert-slopes", default=None,
                    help="comma-separated unit-RMS slopes: the measured operating set of every expert "
                         "(required unless --dry-run)")
    ap.add_argument("--em-passes", type=int, default=None,
                    help="cap on ECTCQ table passes per encode, a compute budget (required unless --dry-run)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--control-frozen", default=None,
                    help="zero-noise frozen control JSON for BF16 rounding floor subtraction")
    ap.add_argument("--route-flip-npz", default=None,
                    help="route-flip Jacobian/margin NPZ for Probit-Margin MM tangent solver")
    ap.add_argument("--free-sensitivity", default=None,
                    help="free-routing sensitivity JSON used to fit the single Probit-Margin constant alpha")
    ap.add_argument("--control-free", default=None,
                    help="comma-separated zero-noise free-routing control JSONs for Probit-Margin alpha fit")
    ap.add_argument("--mm-iters", type=int, default=None,
                    help="number of Probit-Margin MM tangent iterations (required when --route-flip-npz is set)")
    ap.add_argument("--linearity-tol", type=float, required=True,
                    help="max |log(KL ratio / predicted ratio)| allowed in the sensitivity file's check units")
    ap.add_argument("--art-dir", default=os.path.join(ROOT, "artifacts", "lagrangian_wall"))
    ap.add_argument("--max-layers", type=int, default=NUM_LAYERS)
    ap.add_argument("--model-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--eval-dir", default="/models/Qwen4-35B-A3B-f2bp-eval")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_platonic_wall.json"))
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=1)
    args = ap.parse_args()

    sens = json.load(open(args.sensitivity))
    ctrl_fr = json.load(open(args.control_frozen))["units"] if args.control_frozen else None
    ratios_checked = {}
    for u, r in sens["linearity_ratio"].items():
        if ctrl_fr is not None and u in ctrl_fr:
            kl1 = sens["units"][u]["kl"]
            kl4 = kl1 * r
            c = ctrl_fr[u]["kl"]
            r = (kl4 - c) / max(kl1 - c, 1e-12)
        ratios_checked[u] = r
    bad = {u: r for u, r in ratios_checked.items()
           if abs(np.log(max(r, 1e-12) / sens["linearity_expected"])) > args.linearity_tol}
    if bad:
        msg = f"sensitivity file fails the second-order check {bad} (expected {sens['linearity_expected']})"
        if not args.dry_run:
            sys.exit(msg)
        print("WARNING (dry run continues):", msg)

    units_raw = load_units(args.stats, args.sensitivity, args.packed_json)
    units = (
        subtract_frozen_floor(units_raw, args.sensitivity, args.control_frozen)
        if args.control_frozen else units_raw
    )
    flip_model = None
    if args.route_flip_npz is not None:
        if not (args.control_frozen and args.free_sensitivity and args.control_free and args.mm_iters is not None):
            ap.error("--route-flip-npz requires --control-frozen, --free-sensitivity, --control-free, and --mm-iters")
        cf_paths = [x.strip() for x in args.control_free.split(",") if x.strip()]
        flip_model = load_probit_flip_model(
            units_raw, args.sensitivity, args.control_frozen, args.free_sensitivity, cf_paths, args.route_flip_npz
        )
        print(f"[probit-mm] fitted single universal constant alpha={flip_model.alpha:.4f} (mm_iters={args.mm_iters})",
              flush=True)

    fixed = float(json.load(open(args.packed_json))["other_unquant_bytes"])
    targets = [float(x) for x in args.targets_gb.split(",")]
    t_plan = time.time()
    n_plan_workers = max(1, min(len(targets), os.cpu_count() or 1))
    print(f"[plan] solving {len(targets)} tiers in parallel across {n_plan_workers} CPU workers...", flush=True)

    def _plan_one(g: float):
        if flip_model is not None:
            p_i = solve_probit_mm(units, g * 1e9, fixed, args.bisect_iters, flip_model, args.mm_iters)
            l_str = f"{p_i['probit_loss']:.5f} ({p_i['smooth_loss']:.5f}+{p_i['flip_loss']:.5f})"
        else:
            p_i = solve(units, g * 1e9, fixed, args.bisect_iters)
            l_str = f"{float(p_i['weighted_err'].sum()):.5f}"
        s_i = summarize(units, p_i)
        p_i.update(name=f"Lagrange-{g:g}G", target_gb=g, summary=s_i)
        return g, p_i, s_i, l_str

    with ThreadPoolExecutor(max_workers=n_plan_workers) as plan_pool:
        solved = list(plan_pool.map(_plan_one, targets))

    plans = []
    eng_mask = [str(k) == "engram" for k in units.kinds]
    print(f"[plan] solved {len(targets)} tiers in {time.time() - t_plan:.1f}s", flush=True)
    print(f"{'tier':>8s} {'mu':>10s} {'pred GB':>8s} | {'trunk bpw':>9s} z/L | {'routed bpw':>10s} z/L pruned | "
          f"{'engram bpw':>10s} choice | pred_L")
    for g, p, s, loss_str in solved:
        plans.append(p)
        eng_choice = CHOICES[int(p["choice"][eng_mask][0])]
        print(f"{g:8.2f} {p['mu']:10.3e} {p['pred_bytes'] / 1e9:8.2f} | {s['trunk']['bpw']:9.3f} "
              f"{s['trunk']['zero']}/{s['trunk']['lossless']} | {s['routed']['bpw']:10.3f} "
              f"{s['routed']['zero']}/{s['routed']['lossless']} {s['pruned_experts']:6d} | "
              f"{s['engram']['bpw']:10.3f} {eng_choice:8s} | {loss_str}", flush=True)
    if args.dry_run:
        return
    if args.expert_slopes is None or args.em_passes is None:
        ap.error("--expert-slopes and --em-passes are required for a run")
    run(args, units, plans)


@torch.no_grad()
def run(args, units: Units, plans):
    from stcquant.triton_causal_conv1d import install_triton_causal_conv1d
    install_triton_causal_conv1d()
    from benchmarks.bench_f2bp_dynamic_qwen4 import Qwen4StreamingHarness, eval_metrics_rich
    from benchmarks.run_qwen4_breakthrough_matched import eval_matched_2046
    from stcquant.platonic_codec import encode_group_at_slope, encode_platonic_at_slope
    slopes = [float(x) for x in args.expert_slopes.split(",")]

    idx = {str(n): i for i, n in enumerate(units.names)}
    t0 = time.time()
    os.makedirs(args.art_dir, exist_ok=True)
    ck_path = os.path.join(args.art_dir, "latest.pt")
    h = Qwen4StreamingHarness(model_dir=args.model_dir, eval_dir=args.eval_dir)
    dev = h.device
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
    high_vram = vram_gb >= 80.0
    print(f"[wall] GPU={torch.cuda.get_device_name(dev)} ({vram_gb:.1f} GB VRAM) | high_vram={high_vram}", flush=True)

    def enc(W: torch.Tensor, unit: str, plan: Dict, tcache: Dict = None):
        """Encode W for `plan`; returns (reconstruction, bits, choice)."""
        i = idx[unit]
        w_vec = plan.get("w_eff", units.w)
        if w_vec[i] <= 0.0:
            return torch.zeros_like(W), 0.0, "zero"
        rec, st = encode_platonic_at_slope(W, plan["mu"] / w_vec[i], float(units.lossless_bpw[i]), device=dev,
                                           n_em=args.em_passes, tensor_cache=tcache)
        return rec, st.bits, st.choice

    layer_dense = {L: [] for L in range(NUM_LAYERS)}
    extra_dense = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense[int(mk.split(".")[2])].append(mk)
        else:
            extra_dense.append(mk)

    pos_embs, attn_masks, conv_masks, ple_ids_list = [], [], [], []
    for ch in h.chunks:
        inp = ch.to(dev)
        emb = h.model.model.embed_tokens(inp)
        pos_ids = torch.arange(emb.shape[1], device=dev).view(1, 1, -1).expand(3, 1, -1)
        mk_kw = {"config": h.text_cfg, "inputs_embeds": emb, "attention_mask": None, "cache": None}
        cm = create_recurrent_attention_mask(**mk_kw)
        ple_ids = inp
        if cm is not None:
            eos_id = h.text_cfg.eos_token_id
            eos_id = eos_id[0] if isinstance(eos_id, list) else eos_id
            ple_ids = torch.where(cm.bool(), ple_ids, eos_id)
        pos_embs.append(h.model.model.rotary_emb(emb, pos_ids))
        attn_masks.append(create_compression_mask(**mk_kw))
        conv_masks.append(cm)
        ple_ids_list.append(ple_ids)

    names = [p["name"] for p in plans]
    E_active = h.engram_orig_cpu.to(dev)
    hc = h.text_cfg.hc_count
    if (not args.no_ckpt) and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        start_L, h_states, bits_acc, choices = ck["layer"] + 1, ck["h_states"], ck["bits_acc"], ck["choices"]
        if high_vram:
            h_states = {k: [t.to(dev) for t in v] for k, v in h_states.items()}
        print(f"[ckpt] resumed after layer {ck['layer']}", flush=True)
    else:
        start_L = 0
        bits_acc = {n: {"trunk": 0.0, "routed": 0.0, "engram": 0.0} for n in names}
        choices = {n: {} for n in names}
        emb_w = h.trunk_orig_cpu["model.embed_tokens.weight"]
        emb_cache: Dict = {}
        h._set_trunk_param("model.embed_tokens.weight", emb_w.to(dev))
        st_dev = dev if high_vram else "cpu"
        h_states = {"BF16": [h.model.model.embed_tokens(c.to(dev)).repeat(1, 1, hc).to(st_dev) for c in h.chunks]}
        for p in plans:
            rec, b, c = enc(emb_w, "model.embed_tokens.weight", p, emb_cache)
            bits_acc[p["name"]]["trunk"] += b
            choices[p["name"]][c] = choices[p["name"]].get(c, 0) + 1
            h._set_trunk_param("model.embed_tokens.weight", rec.to(dev))
            h_states[p["name"]] = [h.model.model.embed_tokens(c_.to(dev)).repeat(1, 1, hc).to(st_dev) for c_ in h.chunks]
        h._set_trunk_param("model.embed_tokens.weight", emb_w.to(dev))
        del emb_cache

    def run_layer(lyr, xs):
        out = []
        for ci in range(len(h.chunks)):
            h._active_chunk_idx = ci
            y = lyr(xs[ci].to(dev), position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci])
            out.append(y if high_vram else y.cpu())
        return out

    def _save_ckpt_atomic(path: str, payload: dict):
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load_pair(L):
        kg, kd = (f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                  f"model.language_model.layers.{L}.mlp.experts.down_proj")
        return (h._get_handle(h.weight_map[kg]).get_tensor(kg), h._get_handle(h.weight_map[kd]).get_tensor(kd))

    end_L = min(NUM_LAYERS, args.max_layers)
    pool = ThreadPoolExecutor(max_workers=2)
    fut = pool.submit(load_pair, start_L) if start_L < end_L else None
    ckpt_fut = None
    engram_cache: Dict = {}
    for L in range(start_L, end_L):
        tL = time.time()
        gu_c, dn_c = fut.result()
        if L + 1 < end_L:
            fut = pool.submit(load_pair, L + 1)
        gu, dn = gu_c.to(dev, non_blocking=True), dn_c.to(dev, non_blocking=True)
        del gu_c, dn_c
        lyr = h.model.model.layers[L]
        dense = {mk: h.trunk_orig_cpu[mk].to(dev, non_blocking=True) for mk in layer_dense[L]}
        dense_caches = {mk: {} for mk in layer_dense[L]}
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(gu, requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(dn, requires_grad=False)
        for mk, W in dense.items():
            h._set_trunk_param(mk, W)
        h.engram_active_gpu = E_active
        h_states["BF16"] = run_layer(lyr, h_states["BF16"])

        # Measured operating set of every expert tensor: zero, lossless, and one encode per
        # shared slope. Keep bank directly in H100/H200 VRAM when high_vram=True!
        banks = {}
        for part, src in (("gate_up_proj", gu), ("down_proj", dn)):
            ui = np.array([idx[f"layers.{L}.experts.{e}.{part}"] for e in range(NUM_EXPERTS)])
            n_e = float(src[0].numel())
            energy = src.float().pow(2).sum(dim=(1, 2), dtype=torch.float64).cpu().numpy()
            errs = [energy, np.zeros(NUM_EXPERTS)]
            bits = [np.zeros(NUM_EXPERTS), units.lossless_bpw[ui] * n_e]
            recs = [None, None]
            for lam_u in slopes:
                rec, err, b = encode_group_at_slope(src, lam_u, args.em_passes)
                recs.append(rec if high_vram else rec.cpu())
                errs.append(err)
                bits.append(b)
                if not high_vram:
                    del rec
            banks[part] = (ui, np.stack(errs, 1), np.stack(bits, 1), recs)
        if not high_vram:
            torch.cuda.empty_cache()

        q_gu, q_dn = torch.empty_like(gu), torch.empty_like(dn)
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)
        for p in plans:
            n = p["name"]
            for mk, W in dense.items():
                rec, b, c = enc(W, mk, p, dense_caches[mk])
                h._set_trunk_param(mk, rec.to(dev))
                bits_acc[n]["trunk"] += b
                choices[n][c] = choices[n].get(c, 0) + 1
            for part, src, dst in (("gate_up_proj", gu, q_gu), ("down_proj", dn, q_dn)):
                ui, errs, bits, recs = banks[part]
                w_vec = p.get("w_eff", units.w)
                Jm = w_vec[ui][:, None] * errs + p["mu"] * bits
                pick = Jm.argmin(axis=1)
                for j in np.unique(pick):
                    ji = int(j)
                    e_ids = np.where(pick == ji)[0]
                    e_t = torch.from_numpy(e_ids).to(dev)
                    if ji == 0:
                        dst.index_fill_(0, e_t, 0.0)
                    elif ji == 1:
                        dst.index_copy_(0, e_t, src.index_select(0, e_t))
                    else:
                        if high_vram:
                            dst.index_copy_(0, e_t, recs[ji].index_select(0, e_t))
                        else:
                            dst.index_copy_(0, e_t, recs[ji][torch.from_numpy(e_ids)].to(dev, non_blocking=True))
                    c = ("zero", "lossless")[ji] if ji < 2 else f"slope{ji - 2}"
                    choices[n][c] = choices[n].get(c, 0) + len(e_ids)
                bits_acc[n]["routed"] += float(bits[np.arange(NUM_EXPERTS), pick].sum())
            if L == 1:
                rec, b, c = enc(E_active, "engram", p, engram_cache)
                h.engram_active_gpu = rec.to(dev)
                bits_acc[n]["engram"] += b * ENGRAM_NUMEL / float(E_active.numel())
                choices[n][c] = choices[n].get(c, 0) + 1
            h_states[n] = run_layer(lyr, h_states[n])
            h.engram_active_gpu = E_active

        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        for mk in dense:
            h._set_trunk_param(mk, torch.empty(0, device="meta"))
        del gu, dn, q_gu, q_dn, dense, dense_caches, banks
        if not high_vram:
            torch.cuda.empty_cache()
        if (not args.no_ckpt) and (((L + 1) % max(1, args.ckpt_every) == 0) or (L + 1 == end_L)):
            if ckpt_fut is not None:
                ckpt_fut.result()
            payload = {
                "layer": L,
                "h_states": {k: [t.detach().cpu().clone() for t in v] for k, v in h_states.items()},
                "bits_acc": {k: dict(v) for k, v in bits_acc.items()},
                "choices": {k: dict(v) for k, v in choices.items()},
            }
            ckpt_fut = pool.submit(_save_ckpt_atomic, ck_path, payload)
        print(f"[wall] L{L + 1}/{NUM_LAYERS} {time.time() - tL:.1f}s (total {time.time() - t0:.0f}s)", flush=True)
    if ckpt_fut is not None:
        ckpt_fut.result()
    pool.shutdown(wait=True)

    head_names = extra_dense + ["lm_head.weight"]
    head_orig = {mk: h.trunk_orig_cpu[mk] for mk in head_names}

    def logits(states):
        return [h.model.lm_head(h.model.model.hyper_connection_mixer(x.to(dev)))[0, :-1].to(torch.bfloat16).cpu()
                for x in states]

    for mk, W in head_orig.items():
        h._set_trunk_param(mk, W.to(dev))
    bf16_logits = logits(h_states["BF16"])
    bf16_vs_ref = eval_matched_2046(h.ref_logits, bf16_logits, h.targets)
    rows = []
    head_caches = {mk: {} for mk in head_names}
    for p in plans:
        n = p["name"]
        for mk, W in head_orig.items():
            rec, b, c = enc(W.to(dev), mk, p, head_caches[mk])
            h._set_trunk_param(mk, rec.to(dev))
            bits_acc[n]["trunk"] += b
            choices[n][c] = choices[n].get(c, 0) + 1
        q_logits = logits(h_states[n])
        m_ref = eval_matched_2046(h.ref_logits, q_logits, h.targets)
        m_run = eval_matched_2046(bf16_logits, q_logits, h.targets)
        m_full = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        coded = sum(bits_acc[n].values()) / 8.0
        fixed = float(json.load(open(args.packed_json))["other_unquant_bytes"])
        row = {
            "name": n, "target_gb": p["target_gb"], "mu": p["mu"], "predicted_gb": p["pred_bytes"] / 1e9,
            "size_gb": (coded + fixed) / 1e9,
            **{f"{k}_gb": v / 8e9 for k, v in bits_acc[n].items()}, "other_gb": fixed / 1e9,
            "choices": choices[n], "plan_summary": p["summary"],
            "matched_kl_ref": m_ref["matched_kl_mean"], "matched_top1_ref": m_ref["matched_top1_agreement"],
            "matched_ppl_ref": m_ref["matched_ppl_quant"],
            "matched_kl_run": m_run["matched_kl_mean"], "matched_top1_run": m_run["matched_top1_agreement"],
            "full_kl_ref": m_full["kl_mean"], "full_top1_ref": m_full["top1_agreement"],
        }
        rows.append(row)
        print(f"  {n:18s} {row['size_gb']:6.2f} GB (pred {row['predicted_gb']:.2f}) | KL_ref={row['matched_kl_ref']:.5f} "
              f"T1={row['matched_top1_ref'] * 100:6.2f}% | KL_run={row['matched_kl_run']:.5f}", flush=True)
        for mk, W in head_orig.items():
            h._set_trunk_param(mk, W.to(dev))
    json.dump({"protocol": "matched 2,046-token llama.cpp protocol; one Lagrange multiplier per tier; "
                           "Fisher sensitivities by isotropic probe; measured code lengths",
               "inputs": {"stats": args.stats, "sensitivity": args.sensitivity, "packed_json": args.packed_json,
                          "expert_slopes": slopes, "em_passes": args.em_passes},
               "inrun_bf16_vs_stored_ref": bf16_vs_ref, "rows": rows, "seconds": time.time() - t0},
              open(args.out_json, "w"), indent=1)
    print("wrote", args.out_json)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure per-unit Fisher sensitivities of Qwen4-35B-A3B by isotropic noise probes.

For a unit c with N_c weights, add i.i.d. Gaussian noise of variance p_c to every
weight of c and nothing else. To second order, E[KL(p || p_noisy)] = (p_c / 2) tr(F_cc)
(`unit_probe_measures_trace`, `STCQuant/F2BP/LagrangianWall.lean`), so

    w_c = KL_c / (p_c * N_c) = tr(F_cc) / (2 N_c)

is the per-weight sensitivity that multiplies squared weight error in the allocation
Lagrangian. Units: dense linears of each layer, routed experts of each layer, the
Engram table, embed_tokens, lm_head and the remaining dense head tensors.

Contexts are the model's own samples (`qwen4_pself_ref_tokens.npz`), the same text
that defines `p_self`; the Fisher is taken with respect to the model's own
predictive distribution, so no labels enter. Routed layers are split across
experts by the measured second moment m2_e = sum_t g_{t,e}^2 ||x_t||^2 over tokens
routed to e, smoothed with the Jeffreys add-1/2 count prior and the layer mean.

The probe variance is p_c = eps * mean(W_c^2). `--eps` and `--eps-check` are
required: the script re-probes `--check-units` at `eps-check` and reports
KL(eps-check) / KL(eps) against the second-order prediction eps-check / eps.
"""
import argparse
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
from stcquant.triton_causal_conv1d import install_triton_causal_conv1d  # noqa: E402
install_triton_causal_conv1d()

from benchmarks.bench_f2bp_dynamic_qwen4 import (  # noqa: E402
    ENGRAM_NUMEL,
    NUM_EXPERTS,
    NUM_LAYERS,
    Qwen4StreamingHarness,
)


def noisy(W: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    n = torch.randn(W.shape, device=W.device, dtype=torch.float32, generator=gen)
    return (W.float() + math.sqrt(p) * n).to(W.dtype)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, required=True, help="probe variance / mean W^2")
    ap.add_argument("--eps-check", type=float, required=True)
    ap.add_argument("--check-units", required=True, help="comma-separated unit names re-probed at eps-check")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--freeze-routing", action="store_true",
                    help="probe streams use the reference top-k expert indices and attention-indexer "
                         "token selections; gate weights stay continuous in the perturbed logits "
                         "(removes discrete selection flips from the KL)")
    ap.add_argument("--base-plan-gb", type=float, default=None,
                    help="probe at an operating point: every unit carries the error of the planned tier "
                         "(zero, lossless, or i.i.d. Gaussian error of the planned variance); each probe "
                         "adds noise to one unit and is scored by KL(probe) - KL(base)")
    ap.add_argument("--plan-sensitivity", default=None, help="sensitivity file that defines the base plan")
    ap.add_argument("--stats", default=os.path.join(ROOT, "artifacts", "lagrangian_wall", "unit_stats.npz"))
    ap.add_argument("--packed-json", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_hybrid_packed_size.json"))
    ap.add_argument("--bisect-iters", type=int, default=None)
    ap.add_argument("--tokens", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_tokens.npz"))
    ap.add_argument("--model-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_fisher_sensitivity.json"))
    a = ap.parse_args()
    t0 = time.time()

    tok = torch.from_numpy(np.load(a.tokens)["token_ids"]).long()
    chunks = [tok[i:i + 1] for i in range(tok.shape[0])]
    h = Qwen4StreamingHarness(model_dir=a.model_dir, chunks=chunks)
    dev = h.device
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    hc = h.text_cfg.hc_count

    layer_dense = {L: [] for L in range(NUM_LAYERS)}
    extra_dense = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense[int(mk.split(".")[2])].append(mk)
        else:
            extra_dense.append(mk)

    # Unit definitions: name -> (start layer, numel). "start" is the first layer whose
    # forward differs from the reference; -1 means the embedding output differs.
    units = {}
    for L in range(NUM_LAYERS):
        units[f"trunk.{L}"] = L
        units[f"routed.{L}"] = L
    units["engram"] = 1
    units["embed"] = -1
    units["lm_head"] = NUM_LAYERS
    units["head_dense"] = NUM_LAYERS
    checks = [u for u in a.check_units.split(",") if u]
    for u in checks:
        assert u in units, u
    probes = [(u, a.eps) for u in units] + [(u, a.eps_check) for u in checks]

    # Operating point. var[name] = per-weight error variance of the planned tier
    # (None = lossless, "zero" = pruned). Without --base-plan-gb the base is BF16.
    base_mode = a.base_plan_gb is not None
    var = {}
    plan_info = None
    if base_mode:
        from benchmarks.run_qwen4_platonic_wall import load_units
        from stcquant.lagrangian_plan import solve
        pu = load_units(a.stats, a.plan_sensitivity, a.packed_json)
        fixed = float(json.load(open(a.packed_json))["other_unquant_bytes"])
        pl = solve(pu, a.base_plan_gb * 1e9, fixed, a.bisect_iters)
        for i, nm in enumerate(pu.names):
            c = int(pl["choice"][i])
            var[str(nm)] = "zero" if c == 0 else (None if c == 1 else float(pl["err"][i] / pu.numel[i]))
        plan_info = {"target_gb": a.base_plan_gb, "mu": pl["mu"], "pred_gb": pl["pred_bytes"] / 1e9,
                     "plan_sensitivity": a.plan_sensitivity}
        probes = [("base", 0.0)] + probes
        units["base"] = -1

    def base_w(W, name):
        if not base_mode:
            return W
        v = var[name]
        if v is None:
            return W
        if v == "zero":
            return torch.zeros_like(W)
        return noisy(W, v, gen)

    def base_experts(W, L, part):
        if not base_mode:
            return W
        vs = [var[f"layers.{L}.experts.{e}.{part}"] for e in range(W.shape[0])]
        std = torch.tensor([0.0 if (v is None or v == "zero") else math.sqrt(v) for v in vs],
                           device=W.device, dtype=torch.float32).view(-1, 1, 1)
        keep = torch.tensor([0.0 if v == "zero" else 1.0 for v in vs], device=W.device).view(-1, 1, 1)
        n = torch.randn(W.shape, device=W.device, dtype=torch.float32, generator=gen)
        return ((W.float() + std * n) * keep).to(W.dtype)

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

    def mean_sq(ts):
        s, n = 0.0, 0
        for t in ts:
            s += float(t.float().pow(2).sum().item())
            n += t.numel()
        return s / n, n

    numel, msq = {}, {}
    # Reference and probe states. Probes start as a copy of the reference at their start layer.
    emb_w = h.trunk_orig_cpu["model.embed_tokens.weight"]
    h._set_trunk_param("model.embed_tokens.weight", emb_w.to(dev))
    ref = [h.model.model.embed_tokens(ch.to(dev)).repeat(1, 1, hc).cpu() for ch in h.chunks]
    msq["embed"], numel["embed"] = mean_sq([emb_w])
    states = {}
    emb_b = base_w(emb_w.to(dev), "model.embed_tokens.weight")
    for (u, eps) in probes:
        if units[u] == -1:
            Wn = noisy(emb_b, eps * msq["embed"], gen) if u == "embed" else emb_b
            h._set_trunk_param("model.embed_tokens.weight", Wn)
            states[(u, eps)] = [h.model.model.embed_tokens(ch.to(dev)).repeat(1, 1, hc).cpu() for ch in h.chunks]
            del Wn
    h._set_trunk_param("model.embed_tokens.weight", emb_w.to(dev))

    E_active = h.engram_orig_cpu.to(dev)
    msq["engram"], _ = mean_sq([E_active])
    numel["engram"] = ENGRAM_NUMEL
    m2 = np.zeros((NUM_LAYERS, NUM_EXPERTS))
    cnt = np.zeros((NUM_LAYERS, NUM_EXPERTS))

    def run_layer(lyr, xs):
        out = []
        for ci in range(len(h.chunks)):
            h._active_chunk_idx = ci
            out.append(lyr(xs[ci].to(dev), position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                           conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci]).cpu())
        return out

    for L in range(NUM_LAYERS):
        tL = time.time()
        lyr = h.model.model.layers[L]
        kg, kd = (f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                  f"model.language_model.layers.{L}.mlp.experts.down_proj")
        gu = h._get_handle(h.weight_map[kg]).get_tensor(kg).to(dev, dtype=torch.bfloat16)
        dn = h._get_handle(h.weight_map[kd]).get_tensor(kd).to(dev, dtype=torch.bfloat16)
        dense = {mk: h.trunk_orig_cpu[mk].to(dev) for mk in layer_dense[L]}
        msq[f"trunk.{L}"], numel[f"trunk.{L}"] = mean_sq(list(dense.values()))
        msq[f"routed.{L}"], numel[f"routed.{L}"] = mean_sq([gu, dn])
        # One draw of the operating-point error per layer, shared by the base and every probe stream.
        dense_b = {mk: base_w(W, mk) for mk, W in dense.items()}
        gu_b, dn_b = base_experts(gu, L, "gate_up_proj"), base_experts(dn, L, "down_proj")
        if L == 1:
            E_b = base_w(E_active, "engram") if base_mode else E_active

        def set_base():
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(gu_b, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(dn_b, requires_grad=False)
            for mk, W in dense_b.items():
                h._set_trunk_param(mk, W)
            h.engram_active_gpu = E_b if L == 1 else E_active

        def set_clean():
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(dn, requires_grad=False)
            for mk, W in dense.items():
                h._set_trunk_param(mk, W)
            h.engram_active_gpu = E_active

        set_clean()

        def hook(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            _, rw, sel = out
            xx = x.pow(2).sum(-1, keepdim=True).expand_as(rw)
            acc = torch.zeros(NUM_EXPERTS, device=dev, dtype=torch.float64)
            acc.scatter_add_(0, sel.reshape(-1), (rw.float().pow(2) * xx).reshape(-1).double())
            m2[L] += acc.cpu().numpy()
            cnt[L] += torch.bincount(sel.reshape(-1), minlength=NUM_EXPERTS).cpu().numpy()

        ref_sel = []

        def rec_hook(mod, inp, out):
            ref_sel.append(out[2].detach().clone())

        idx_mod = getattr(getattr(lyr, "self_attn", None), "indexer", None)
        ref_idx = []

        def rec_idx(mod, inp, out):
            ref_idx.append(out.detach().clone())

        hd = lyr.mlp.gate.register_forward_hook(hook)
        hr = lyr.mlp.gate.register_forward_hook(rec_hook)
        hi = idx_mod.register_forward_hook(rec_idx) if idx_mod is not None else None
        ref_in = ref
        ref = run_layer(lyr, ref_in)
        hd.remove()
        hr.remove()
        if hi is not None:
            hi.remove()
        hf = None
        hfi = None
        if a.freeze_routing and idx_mod is not None:
            hfi = idx_mod.register_forward_hook(lambda mod, inp, out: ref_idx[h._active_chunk_idx])
        if a.freeze_routing:
            g = lyr.mlp.gate

            def freeze_hook(mod, inp, out):
                logits = out[0]
                sel = ref_sel[h._active_chunk_idx]
                w_ = torch.softmax(logits.float(), dim=-1).gather(-1, sel)
                if g.norm_topk_prob:
                    w_ = w_ / w_.sum(dim=-1, keepdim=True)
                return logits, w_.to(logits.dtype), sel

            hf = g.register_forward_hook(freeze_hook)

        # Streams that have not diverged yet equal the base stream (BF16 reference without a plan).
        base_in = states[("base", 0.0)] if base_mode else ref_in
        set_base()
        for (u, eps) in probes:
            start = units[u]
            if start > L:
                continue
            xs = states[(u, eps)] if (u, eps) in states else base_in
            if start == L:
                if u == f"trunk.{L}":
                    for mk, W in dense_b.items():
                        h._set_trunk_param(mk, noisy(W, eps * msq[u], gen))
                elif u == f"routed.{L}":
                    lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(noisy(gu_b, eps * msq[u], gen), requires_grad=False)
                    lyr.mlp.experts.down_proj = torch.nn.Parameter(noisy(dn_b, eps * msq[u], gen), requires_grad=False)
                elif u == "engram":
                    h.engram_active_gpu = noisy(E_b, eps * msq[u], gen)
            states[(u, eps)] = run_layer(lyr, xs)
            if start == L:
                set_base()
        if hf is not None:
            hf.remove()
        if hfi is not None:
            hfi.remove()
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        del gu, dn, dense, dense_b, gu_b, dn_b
        torch.cuda.empty_cache()
        print(f"[probe] L{L + 1}/{NUM_LAYERS} {time.time() - tL:.1f}s (total {time.time() - t0:.0f}s)", flush=True)

    head_names = ["lm_head.weight"]
    lm_w = h.trunk_orig_cpu["lm_head.weight"].to(dev)
    extra_w = {mk: h.trunk_orig_cpu[mk].to(dev) for mk in extra_dense}
    msq["lm_head"], numel["lm_head"] = mean_sq([lm_w])
    if extra_w:
        msq["head_dense"], numel["head_dense"] = mean_sq(list(extra_w.values()))
    else:
        units.pop("head_dense")
        probes = [pp for pp in probes if pp[0] != "head_dense"]

    def logits(xs):
        # BF16 logits on CPU; KL is computed in GPU position blocks to bound memory.
        return [h.model.lm_head(h.model.model.hyper_connection_mixer(x.to(dev)))[0, :-1].cpu()
                for x in xs]

    lm_b = base_w(lm_w, "lm_head.weight")
    extra_b = {mk: base_w(W, mk) for mk, W in extra_w.items()}

    def set_head(lm=None, extra=None):
        h._set_trunk_param("lm_head.weight", lm if lm is not None else lm_b)
        for mk, W in extra_b.items():
            h._set_trunk_param(mk, extra[mk] if extra is not None else W)

    set_head(lm=lm_w, extra=extra_w)
    ref_logits = logits(ref)
    set_head()
    blk = 256  # positions per GPU block; memory bound only, the sum is exact

    def kl_to_ref(lg):
        tot, n = 0.0, 0
        for zr, zq in zip(ref_logits, lg):
            for s0 in range(0, zr.shape[0], blk):
                lr = torch.log_softmax(zr[s0:s0 + blk].to(dev).float(), -1)
                lq = torch.log_softmax(zq[s0:s0 + blk].to(dev).float(), -1)
                tot += float((lr.exp() * (lr - lq)).sum().item())
                n += lr.shape[0]
        return tot / n

    kl = {}
    for (u, eps) in probes:
        head_in = states[("base", 0.0)] if base_mode else ref
        if u == "lm_head":
            set_head(lm=noisy(lm_b, eps * msq[u], gen))
            kl[(u, eps)] = kl_to_ref(logits(head_in))
        elif u == "head_dense":
            set_head(extra={mk: noisy(W, eps * msq[u], gen) for mk, W in extra_b.items()})
            kl[(u, eps)] = kl_to_ref(logits(head_in))
        else:
            kl[(u, eps)] = kl_to_ref(logits(states[(u, eps)]))
        set_head()
        torch.cuda.empty_cache()

    # Per-weight sensitivity w = (KL - KL_base) / (p N), p = eps * mean W^2 (KL_base = 0 without a plan).
    kl_base = kl.pop(("base", 0.0)) if base_mode else 0.0
    probes = [pp for pp in probes if pp[0] != "base"]
    units.pop("base", None)
    dkl = {k: v - kl_base for k, v in kl.items()}
    w = {u: dkl[(u, a.eps)] / (a.eps * msq[u] * numel[u]) for u in units}
    lin = {u: dkl[(u, a.eps_check)] / dkl[(u, a.eps)] if dkl[(u, a.eps)] > 0 else float("nan") for u in checks}

    # Expert split of routed.L: w_e N_e = w_L N_L * m2hat_e / sum m2hat, m2hat with Jeffreys counts.
    T_tok = float(tok.numel())
    w_exp = np.zeros((NUM_LAYERS, NUM_EXPERTS))
    exp_numel = numel["routed.0"] / NUM_EXPERTS
    for L in range(NUM_LAYERS):
        cond = np.where(cnt[L] > 0, m2[L] / np.maximum(cnt[L], 1.0), m2[L].sum() / cnt[L].sum())
        p_hat = (cnt[L] + 0.5) / (cnt[L].sum() + 0.5 * NUM_EXPERTS)
        m2hat = p_hat * cond
        w_exp[L] = w[f"routed.{L}"] * numel[f"routed.{L}"] * (m2hat / m2hat.sum()) / exp_numel

    np.savez(a.out.replace(".json", "_experts.npz"), w_expert=w_exp, m2=m2, counts=cnt)
    json.dump({
        "method": "isotropic noise probe, KL to the in-run BF16 path on model-sampled contexts",
        "freeze_routing": a.freeze_routing,
        "operating_point": plan_info, "kl_base": kl_base,
        "tokens": a.tokens, "num_tokens": int(T_tok), "eps": a.eps, "eps_check": a.eps_check, "seed": a.seed,
        "units": {u: {"w_per_weight": w[u], "kl": kl[(u, a.eps)], "dkl": dkl[(u, a.eps)],
                      "numel": numel[u], "mean_sq": msq[u]}
                  for u in units},
        "linearity_ratio": lin, "linearity_expected": a.eps_check / a.eps,
        "experts_npz": a.out.replace(".json", "_experts.npz"),
        "seconds": time.time() - t0,
    }, open(a.out, "w"), indent=1)
    for u in checks:
        print(f"[linearity] {u}: KL ratio {lin[u]:.3f} (second order predicts {a.eps_check / a.eps:.3f})")
    print("wrote", a.out, f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

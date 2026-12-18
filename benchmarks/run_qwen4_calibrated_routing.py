#!/usr/bin/env python3
"""Calibrated soft-boundary routing on Solver-34G (STCQuant/F2BP/RoutingCalibration.lean).

Blend weight at the (k, k+1) boundary: q = Phi(M / s), with margin-noise scale
  s^2 = eps^2 * ||u||^2 * ||w_a - w_b||^2 / d     (isotropic router-input error)
where u is the router input and w_a, w_b the router rows of the boundary experts.

Configs, all in one pass on identical tokens (paired):
  bf16        reference path (BF16 experts and Engram, hard routing); supplies u_bf16
  base        Solver-34G, hard top-8
  rb_0.03     Solver-34G, previous swept scale sigma = 0.03 * std_e(g)
  cal_oracle  eps^2 = ||u - u_bf16||^2 / ||u_bf16||^2 per token (tests the law, not deployable)
  cal_recursion  eps^2 = V / ||x||^2 with the depth recursion V <- V + U (gain rho = 1):
                PLE:  U = E||PLE(E_hat + xi) - PLE(E_hat)||^2, xi ~ codec noise law
                      (per-row isotropic, energy D_eng * ||row||^2), 4 probes; this
                      self-simulates the codec through the sqrt-gate nonlinearity
                MoE:  U = sum_c iw_c^2 * (sum_slots w^2 E||dy||^2 + q (1-q) w_k^2 ||y_a - y_b||^2)
              E||dy||^2 uses per-expert weight distortion D = ||W_hat - W||^2 / ||W||^2
              (weight-only, storable) under isotropic codec error. No data, no tuned constant.

  shadow      Solver-34G weights plus one fresh draw of the codec noise law (per-row
              isotropic, energy D * ||row||^2 for experts and Engram), hard routing
  cal_shadow  eps^2 = ||u_shadow - u||^2 / ||u||^2: self-simulated codec error propagated
              through the exact network (one extra forward, no data, no constant)

Per layer it logs mean true vs predicted eps^2 on the cal_recursion and cal_shadow paths.
Writes benchmarks/results/qwen4_calibrated_routing_34g.json and per-token arrays (.npz).
Checkpoints the latest layer atomically to artifacts/calibrated_routing_34g/latest.pt.
"""
import argparse
import json
import math
import os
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

from benchmarks.bench_f2bp_dynamic_qwen4 import NUM_LAYERS, Qwen4StreamingHarness
from benchmarks.run_qwen4_breakthrough_matched import assemble_layer_from_plan
from benchmarks.run_qwen4_pareto_fix import encode_progressive_routed_1to8
from stcquant.f2bp_codec import encode_reconstruct_f2bp
from stcquant.pareto_solver import solve_pareto_plan

CONFIGS = ["bf16", "base", "rb_0.03", "cal_oracle", "cal_recursion", "shadow", "cal_shadow"]
SQRT2 = math.sqrt(2.0)
PLE_PROBES = 4


def atomic_save(payload, path):
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def per_expert_stats(q, o):
    """Relative distortion per expert and squared row norms of q. q, o: (E, M, K) on GPU."""
    E = q.shape[0]
    D = torch.empty(E, device=q.device)
    for e0 in range(0, E, 32):
        qf, of = q[e0:e0 + 32].float(), o[e0:e0 + 32].float()
        D[e0:e0 + 32] = (qf - of).pow(2).sum((1, 2)) / of.pow(2).sum((1, 2)).clamp_min(1e-30)
    return D


def boundary_blend(w_kp1, q, k, norm_topk):
    w_new = w_kp1.clone()
    w_b = w_kp1[:, k - 1]
    w_new[:, k - 1] = w_b * q
    w_new[:, k] = w_b * (1.0 - q)
    if norm_topk:
        w_new = w_new / w_new.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return w_new


@torch.no_grad()
def moe_error_energy(u, idx, w, q, k, W_gu, W_dn, D_gu, D_dn, rn_gu, cn_dn):
    """Per-token injected error energy (before the hyper-connection factor).

    u: (T, d) router input (float32). idx, w: (T, k+1). Returns (T,) float32.
    """
    T, d = u.shape
    I = W_dn.shape[2]
    u2 = u.pow(2).sum(-1)
    codec = torch.zeros(T, device=u.device)
    y_a = torch.zeros(T, d, device=u.device)
    y_b = torch.zeros(T, d, device=u.device)
    for e in torch.unique(idx).tolist():
        tok, slot = torch.where(idx == e)
        x = u[tok]
        gu = x @ W_gu[e].float().t()
        g, up = gu[:, :I], gu[:, I:]
        sg = torch.sigmoid(g)
        act = g * sg
        h = act * up
        y = h @ W_dn[e].float().t()
        dact = sg * (1.0 + g * (1.0 - sg))
        rg, ru = rn_gu[e, :I], rn_gu[e, I:]
        var_g = D_gu[e] * rg[None, :] * u2[tok, None] / d
        var_u = D_gu[e] * ru[None, :] * u2[tok, None] / d
        var_h = (dact * up).pow(2) * var_g + act.pow(2) * var_u
        e_dn_in = (var_h * cn_dn[e][None, :]).sum(-1)
        e_dn_w = D_dn[e] * cn_dn[e].sum() * h.pow(2).sum(-1) / I
        codec.index_add_(0, tok, w[tok, slot].float().pow(2) * (e_dn_in + e_dn_w))
        ma, mb = slot == k - 1, slot == k
        y_a[tok[ma]] = y[ma]
        y_b[tok[mb]] = y[mb]
    w8 = (w[:, k - 1] + w[:, k]).float()
    blend = q * (1.0 - q) * w8.pow(2) * (y_a - y_b).pow(2).sum(-1)
    return codec + blend


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default=os.path.join(ROOT, "artifacts", "calibrated_routing_34g"))
    ap.add_argument("--max-layers", type=int, default=NUM_LAYERS, help="smoke test: stop after N layers")
    args = ap.parse_args()
    os.makedirs(args.art_dir, exist_ok=True)
    ck_path = os.path.join(args.art_dir, "latest.pt")
    t0 = time.time()

    h = Qwen4StreamingHarness()
    dev = h.device
    p_self = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"))["p_self"]
    pl = solve_pareto_plan(34.4, p_self, alpha_exp=0.5, name="Solver-34G")
    print(f"[34G] pred={pl.predicted_gb:.2f}G eng=E{pl.engram_rate} K={pl.exact_prefix_k} trunk={pl.trunk_profile}", flush=True)
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        h._set_trunk_param(mk, h.trunk_orig_cpu[mk].to(dev))

    eng_orig = h.engram_orig_cpu.to(dev)
    eng_q = encode_reconstruct_f2bp(eng_orig, pl.engram_rate, b_rht=128, D_c=128, rot_mode="fresh",
                                    joint_ls=True, balanced=True, alt_row_sign=True)
    D_eng = float((eng_q.float() - eng_orig.float()).pow(2).sum() / eng_orig.float().pow(2).sum())
    g_eng = torch.Generator(device=dev).manual_seed(1299709)
    eng_row_std = (D_eng * eng_q.float().pow(2).sum(-1, keepdim=True) / eng_q.shape[1]).sqrt()
    eng_s = (eng_q.float() + torch.randn(eng_q.shape, generator=g_eng, device=dev) * eng_row_std).to(eng_q.dtype)
    print(f"[engram] E{pl.engram_rate} D_eng={D_eng:.3e}", flush=True)

    pos_embs, attn_masks, conv_masks, ple_ids_list, init_states = [], [], [], [], []
    for ch in h.chunks:
        inp = ch.to(dev)
        emb = h.model.model.embed_tokens(inp)
        seq_len = emb.shape[1]
        pos_ids = torch.arange(seq_len, device=dev).view(1, 1, -1).expand(3, 1, -1)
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
        init_states.append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())
    n_ch = len(h.chunks)

    start = 0
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        h_states, V, diag = ck["h_states"], ck["V"], ck["diag"]
        start = ck["layer"] + 1
    else:
        h_states = {n: [s.clone() for s in init_states] for n in CONFIGS}
        V = [torch.zeros(s.shape[1]) for s in init_states]
        diag = []
    print(f"[ckpt] start_layer={start}/{NUM_LAYERS}", flush=True)

    ctx = {}
    u_bf16 = [None] * n_ch
    u_shadow = [None] * n_ch
    x_bf16 = [None] * n_ch
    ple_bf16 = [None] * n_ch
    t_pass = time.time()
    for L in range(start, min(NUM_LAYERS, args.max_layers)):
        rates_l = np.unique(pl.routed_plan[L])
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        gu_bank = encode_progressive_routed_1to8(h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu), dev, rates_l)
        dn_bank = encode_progressive_routed_1to8(h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn), dev, rates_l)
        q_gu = assemble_layer_from_plan(gu_bank, pl.routed_plan[L], dev)
        q_dn = assemble_layer_from_plan(dn_bank, pl.routed_plan[L], dev)
        o_gu = gu_bank[16].to(dev, dtype=torch.bfloat16)
        o_dn = dn_bank[16].to(dev, dtype=torch.bfloat16)
        del gu_bank, dn_bank
        D_gu, D_dn = per_expert_stats(q_gu, o_gu), per_expert_stats(q_dn, o_dn)
        def noisy(qw, D):
            g = torch.Generator(device=dev).manual_seed(104729 + L)
            out = torch.empty_like(qw)
            for e in range(0, qw.shape[0], 32):
                qf = qw[e:e + 32].float()
                std = (D[e:e + 32, None, None] * qf.pow(2).sum(-1, keepdim=True) / qf.shape[-1]).sqrt()
                out[e:e + 32] = (qf + torch.randn(qf.shape, generator=g, device=dev) * std).to(qw.dtype)
            return out

        s_gu, s_dn = noisy(q_gu, D_gu), noisy(q_dn, D_dn)
        rn_gu = torch.cat([q_gu[e:e + 32].float().pow(2).sum(-1) for e in range(0, q_gu.shape[0], 32)])
        cn_dn = torch.cat([q_dn[e:e + 32].float().pow(2).sum(1) for e in range(0, q_dn.shape[0], 32)])

        lyr = h.model.model.layers[L]
        gate = lyr.mlp.gate
        Wr = gate.weight.float()
        d = Wr.shape[1]
        k = gate.top_k
        orig_gate, orig_hc = gate.forward, lyr.mlp_hyper_connection.forward
        orig_ple = lyr.ple.forward if lyr.ple is not None else None

        def hc_fwd(x):
            out = orig_hc(x)
            ctx["x2"] = x.float().pow(2).sum(-1).reshape(-1)      # residual stream energy
            xf = x.float().reshape(-1, x.shape[-1])
            if ctx["mode"] == "bf16":
                x_bf16[ctx["ci"]] = xf.clone()
            elif ctx["mode"] == "cal_recursion":
                ctx["xerr_true"] = (xf - x_bf16[ctx["ci"]]).pow(2).sum(-1)
                ctx["V_at_mlp"] = V[ctx["ci"]].to(xf.device).clone()
            ctx["iw2"] = out[2].float().pow(2).sum(-1).reshape(-1)
            return out

        def ple_fwd(*a, **kw):
            out = orig_ple(*a, **kw)
            of = out.float().reshape(-1, out.shape[-1])
            if ctx["mode"] == "bf16":
                ple_bf16[ctx["ci"]] = of.clone()
            if ctx["mode"] == "cal_recursion":
                ctx["ple_true"] = (of - ple_bf16[ctx["ci"]]).pow(2).sum(-1)
                v_before = V[ctx["ci"]].clone()
                gen = torch.Generator(device=dev).manual_seed(7919 * L + ctx["ci"])
                row_std = (D_eng * eng_q.float().pow(2).sum(-1, keepdim=True) / eng_q.shape[1]).sqrt()
                acc = torch.zeros(out.shape[1], device=dev)
                for _ in range(PLE_PROBES):
                    xi = torch.randn(eng_q.shape, generator=gen, device=dev) * row_std
                    h.engram_active_gpu = (eng_q.float() + xi).to(eng_q.dtype)
                    acc += (orig_ple(*a, **kw).float() - out.float()).pow(2).sum(-1).reshape(-1)
                h.engram_active_gpu = eng_q
                V[ctx["ci"]] += (acc / PLE_PROBES).cpu()
                ctx["ple_pred"] = (V[ctx["ci"]] - v_before)
            return out

        def gate_fwd(hs):
            logits, topk_w, topk_i = orig_gate(hs)
            mode, ci = ctx["mode"], ctx["ci"]
            u = hs.reshape(-1, d).float()
            if mode == "bf16":
                u_bf16[ci] = u.clone()
                return logits, topk_w, topk_i
            if mode == "shadow":
                u_shadow[ci] = u.clone()
                return logits, topk_w, topk_i
            ub = u_bf16[ci]
            eps2_true = (u - ub).pow(2).sum(-1) / ub.pow(2).sum(-1).clamp_min(1e-30)
            ctx["eps2_true"] = eps2_true
            if mode == "base":
                return logits, topk_w, topk_i
            lf = logits.float()
            top_vals, top_idx = torch.topk(lf, k + 1, dim=-1)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            w_kp1 = probs.gather(-1, top_idx)
            margin = (top_vals[:, k - 1] - top_vals[:, k]).clamp_min(0.0)
            if mode == "rb_0.03":
                sig = (0.03 * lf.std(dim=-1)).clamp_min(1e-6)
                q = 0.5 * (1.0 + torch.erf(margin / (2.0 * sig)))
            else:
                if mode == "cal_oracle":
                    eps2 = eps2_true
                elif mode == "cal_shadow":
                    eps2 = (u_shadow[ci] - u).pow(2).sum(-1) / u.pow(2).sum(-1).clamp_min(1e-30)
                    ctx["eps2_pred"] = eps2
                else:
                    eps2 = V[ci].to(u.device) / ctx["x2"].clamp_min(1e-30)
                    ctx["eps2_pred"] = eps2
                dw2 = (Wr[top_idx[:, k - 1]] - Wr[top_idx[:, k]]).pow(2).sum(-1)
                s = (eps2 * u.pow(2).sum(-1) * dw2 / d).sqrt().clamp_min(1e-12)
                q = 0.5 * (1.0 + torch.erf(margin / (SQRT2 * s)))
                # Zero input error: the reference decision, ties included, is the observed one.
                q = torch.where(eps2 > 0, q, torch.ones_like(q))
            w_new = boundary_blend(w_kp1, q, k, gate.norm_topk_prob)
            if mode == "cal_recursion":
                U = moe_error_energy(u, top_idx, w_new, q, k, lyr.mlp.experts.gate_up_proj,
                                     lyr.mlp.experts.down_proj, D_gu, D_dn, rn_gu, cn_dn)
                ctx["U_moe"] = U * ctx["iw2"]
                ctx["q"] = q
            return logits, w_new.to(hs.dtype), top_idx

        gate.forward = gate_fwd
        lyr.mlp_hyper_connection.forward = hc_fwd
        if orig_ple is not None:
            lyr.ple.forward = ple_fwd

        drow = {"layer": L}
        for name in CONFIGS:
            is_ref = name == "bf16"
            w_gu = o_gu if is_ref else (s_gu if name == "shadow" else q_gu)
            w_dn = o_dn if is_ref else (s_dn if name == "shadow" else q_dn)
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(w_gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(w_dn, requires_grad=False)
            h.engram_active_gpu = eng_orig if is_ref else (eng_s if name == "shadow" else eng_q)
            ctx["mode"] = name
            et, ep, qs = [], [], []
            for ci in range(n_ch):
                ctx["ci"] = ci
                h._active_chunk_idx = ci
                h_states[name][ci] = lyr(
                    h_states[name][ci].to(dev), position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                    conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci],
                ).cpu()
                if not is_ref:
                    et.append(ctx["eps2_true"])
                if name == "cal_shadow":
                    ep_s = ctx.setdefault("ep_s", [])
                    ep_s.append(ctx["eps2_pred"])
                if name == "cal_recursion":
                    for key in ("xerr_true", "V_at_mlp", "ple_true", "ple_pred"):
                        if key in ctx:
                            drow[key] = drow.get(key, 0.0) + float(ctx.pop(key).float().mean()) / n_ch
                    ep.append(ctx["eps2_pred"])
                    qs.append(ctx["q"])
                    V[ci] += ctx["U_moe"].cpu()
            if et:
                drow[f"{name}_eps2_true"] = float(torch.cat(et).mean())
            if name == "cal_shadow":
                pt, pp = torch.cat(et), torch.cat(ctx.pop("ep_s"))
                drow["cal_shadow_eps2_pred"] = float(pp.mean())
                drow["cal_shadow_logeps_corr"] = float(torch.corrcoef(torch.stack([pt.clamp_min(1e-30).log(), pp.clamp_min(1e-30).log()]))[0, 1])
            if name == "cal_recursion":
                pt, pp = torch.cat(et), torch.cat(ep)
                lt, lp = pt.clamp_min(1e-30).log(), pp.clamp_min(1e-30).log()
                drow["cal_recursion_eps2_pred"] = float(pp.mean())
                drow["cal_recursion_logeps_corr"] = float(torch.corrcoef(torch.stack([lt, lp]))[0, 1])
                drow["cal_recursion_soft_frac"] = float((torch.cat(qs) < 0.99).float().mean())

        gate.forward, lyr.mlp_hyper_connection.forward = orig_gate, orig_hc
        if orig_ple is not None:
            lyr.ple.forward = orig_ple
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        del q_gu, q_dn, o_gu, o_dn, s_gu, s_dn, rn_gu, cn_dn
        torch.cuda.empty_cache()
        diag.append(drow)
        atomic_save({"layer": L, "h_states": h_states, "V": V, "diag": diag}, ck_path)
        print(f"[cal] L{L+1:2d}/{NUM_LAYERS} {time.time()-t_pass:.0f}s eps2 true/pred="
              f"{drow.get('cal_recursion_eps2_true', 0):.2e}/{drow.get('cal_recursion_eps2_pred', 0):.2e} "
              f"corr={drow.get('cal_recursion_logeps_corr', 0):.2f} soft={drow.get('cal_recursion_soft_frac', 0):.3f} "
              f"base={drow.get('base_eps2_true', 0):.2e} | xerr true/V={drow.get('xerr_true', 0):.3e}/"
              f"{drow.get('V_at_mlp', 0):.3e} | shadow eps2 true/pred={drow.get('cal_shadow_eps2_true', 0):.2e}/"
              f"{drow.get('cal_shadow_eps2_pred', 0):.2e} corr={drow.get('cal_shadow_logeps_corr', 0):.2f} ple true/pred={drow.get('ple_true', 0):.3e}/{drow.get('ple_pred', 0):.3e}",
              flush=True)

    if args.max_layers < NUM_LAYERS:
        print("[smoke] stopping before readout", flush=True)
        return

    res = {"configs": {}, "diag": diag, "D_eng": D_eng}
    arrays = {}
    for name in CONFIGS:
        kl, t1, nll = [], [], []
        for ci in range(n_ch):
            ql = h.model.lm_head(h.model.model.hyper_connection_mixer(h_states[name][ci].to(dev)))[0, 1024:2047].float()
            r = h.ref_logits[ci][1024:2047].to(dev).float()
            t = h.targets[ci][1024:2047].to(dev).long()
            lp, lq = F.log_softmax(r, -1), F.log_softmax(ql, -1)
            kl.append((lp.exp() * (lp - lq)).sum(-1).cpu())
            t1.append((r.argmax(-1) == ql.argmax(-1)).float().cpu())
            nll.append((-lq.gather(-1, t[:, None])[:, 0]).cpu())
        kl, t1, nll = torch.cat(kl).numpy(), torch.cat(t1).numpy(), torch.cat(nll).numpy()
        arrays.update({f"{name}_kl": kl, f"{name}_t1": t1, f"{name}_nll": nll})
        res["configs"][name] = {"matched_kl_mean": float(kl.mean()), "matched_top1": float(t1.mean()),
                                "matched_ppl": float(np.exp(nll.mean()))}
        print(f"  {name:11s} KL={kl.mean():.5f} Top1={t1.mean()*100:6.2f}% PPL={np.exp(nll.mean()):.3f}", flush=True)

    rng = np.random.default_rng(0)
    B = 64
    nb = len(arrays["base_kl"]) // B
    res["paired"] = []
    for a, b in [("rb_0.03", "base"), ("cal_oracle", "base"), ("cal_shadow", "base"),
                 ("cal_recursion", "base"), ("cal_oracle", "rb_0.03"), ("cal_shadow", "rb_0.03"),
                 ("cal_shadow", "cal_oracle")]:
        for m in ("kl", "t1"):
            dl = arrays[f"{a}_{m}"][:nb * B] - arrays[f"{b}_{m}"][:nb * B]
            blk = dl.reshape(nb, B).mean(1)
            bs = np.array([blk[rng.integers(0, nb, nb)].mean() for _ in range(5000)])
            ci95 = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["paired"].append({"a": a, "b": b, "metric": m, "delta": float(dl.mean()), "ci95": ci95})
            print(f"  {a}-{b} d{m}={dl.mean():+.5f} CI[{ci95[0]:+.5f},{ci95[1]:+.5f}]", flush=True)

    out = os.path.join(ROOT, "benchmarks", "results", "qwen4_calibrated_routing_34g.json")
    json.dump(res, open(out, "w"), indent=1)
    np.savez(os.path.join(args.art_dir, "per_token.npz"), **arrays)
    print(f"Wrote {out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

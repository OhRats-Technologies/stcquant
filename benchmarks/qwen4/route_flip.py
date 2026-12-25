#!/usr/bin/env python3
"""Measure the ingredients of the route-flip loss model of Qwen4-35B-A3B.

Model (per token t, routed layer L): the weakest selected and best unselected experts swap when the
router margin m_tL = logit_(8) - logit_(9) is crossed by the margin error
dm_tL = (w_(8) - w_(9)) . dx_tL. With router-input error per coordinate of variance
v_L, dm has std sigma_tL = ||w_(8) - w_(9)|| sqrt(v_L), the swap probability is
Phi(-m_tL / sigma_tL), and a swap costs C_L in KL. Hence

    KL_flip = sum_L C_L sum_t Phi(-m_tL / sigma_tL),  v_L = v0_L + sum_c G_cL D_c.

One streaming pass on model-sampled tokens measures, all low-variance:
  * m_tL and ||w_(8) - w_(9)||^2 from the BF16 reference;
  * G_cL: router-input error energy per coordinate at layer L per unit of squared
    weight error injected into class c (isotropic probe, routing frozen so that no
    flip adds error), and v0_L from a stream that differs only by a 1-ulp-scale probe
    (the BF16 rounding floor);
  * the margin-error check: measured mean dm^2 against mean ||dw||^2 * ||dx||^2 / d
    (isotropic-direction hypothesis);
  * C_L: KL per forced swap, swapping them on every `--swap-stride`-th
    token at layer L only (downstream routing frozen), and on `--swap-stride / 4`
    for `--swap-check-layers` as a linearity check.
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from water.models.triton_causal_conv1d import install_triton_causal_conv1d  # noqa: E402
install_triton_causal_conv1d()

from benchmarks.qwen4.harness import (  # noqa: E402
    ENGRAM_NUMEL,
    NUM_EXPERTS,
    NUM_LAYERS,
    Qwen4StreamingHarness,
)


def noisy(W, p, gen):
    n = torch.randn(W.shape, device=W.device, dtype=torch.float32, generator=gen)
    return (W.float() + math.sqrt(p) * n).to(W.dtype)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, required=True, help="probe variance / mean W^2 for G")
    ap.add_argument("--eps-floor", type=float, required=True, help="probe variance of the floor stream")
    ap.add_argument("--swap-stride", type=int, required=True)
    ap.add_argument("--swap-check-layers", required=True)
    ap.add_argument("--check-classes", required=True, help="classes re-probed at eps/4 (margin-error linearity)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokens", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_self_tokens.npz"))
    ap.add_argument("--model-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "results", "qwen4_route_flip_model.npz"))
    a = ap.parse_args()
    t0 = time.time()
    tok = torch.from_numpy(np.load(a.tokens)["token_ids"]).long()
    chunks = [tok[i:i + 1] for i in range(tok.shape[0])]
    h = Qwen4StreamingHarness(model_dir=a.model_dir, chunks=chunks)
    dev = h.device
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    hc = h.text_cfg.hc_count
    top_k = h.text_cfg.num_experts_per_tok

    layer_dense = {L: [] for L in range(NUM_LAYERS)}
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            layer_dense[int(mk.split(".")[2])].append(mk)

    classes = ["embed", "engram"] + [f"trunk.{L}" for L in range(NUM_LAYERS)] + [f"routed.{L}" for L in range(NUM_LAYERS)]
    start = {"embed": -1, "engram": 1, **{f"trunk.{L}": L for L in range(NUM_LAYERS)},
             **{f"routed.{L}": L for L in range(NUM_LAYERS)}}
    checks = [int(x) for x in a.swap_check_layers.split(",") if x]
    chk = [c for c in a.check_classes.split(",") if c]
    streams = ([("probe", c) for c in classes] + [("probe4", c) for c in chk] + [("floor", "embed")]
               + [("swap", (L, a.swap_stride)) for L in range(NUM_LAYERS)]
               + [("swap", (L, max(1, a.swap_stride // 4))) for L in checks])
    s_start = {}
    for s in streams:
        s_start[s] = start[s[1]] if s[0] in ("probe", "probe4", "floor") else s[1][0]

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

    def msq(ts):
        s, n = 0.0, 0
        for t in ts:
            s += float(t.float().pow(2).sum().item())
            n += t.numel()
        return s / n, n

    inj = {}  # class -> injected total squared error p * N
    emb_w = h.trunk_orig_cpu["model.embed_tokens.weight"].to(dev)
    ms, n = msq([emb_w])
    ref = [h.model.model.embed_tokens(c.to(dev)).repeat(1, 1, hc).cpu() for c in h.chunks]
    states = {}
    for s in streams:
        if s[0] in ("probe", "probe4", "floor") and s[1] == "embed":
            eps = {"probe": a.eps, "probe4": a.eps / 4, "floor": a.eps_floor}[s[0]]
            h._set_trunk_param("model.embed_tokens.weight", noisy(emb_w, eps * ms, gen))
            states[s] = [h.model.model.embed_tokens(c.to(dev)).repeat(1, 1, hc).cpu() for c in h.chunks]
            if s[0] == "probe":
                inj["embed"] = a.eps * ms * n
    h._set_trunk_param("model.embed_tokens.weight", emb_w)
    E_active = h.engram_orig_cpu.to(dev)
    ms_e, _ = msq([E_active])
    inj["engram"] = a.eps * ms_e * ENGRAM_NUMEL * (E_active.numel() / ENGRAM_NUMEL)  # active rows carry the noise

    T_all = sum(c.shape[1] for c in h.chunks)
    margin = np.zeros((NUM_LAYERS, T_all), dtype=np.float32)
    margin32 = np.zeros((NUM_LAYERS, T_all), dtype=np.float32)  # same expert pair, FP32 logits
    dw2 = np.zeros((NUM_LAYERS, T_all), dtype=np.float32)
    v = {s: np.zeros(NUM_LAYERS) for s in streams}          # mean ||dx||^2 / d
    dm2 = {s: np.zeros(NUM_LAYERS) for s in streams}         # mean dm^2
    dm2_pred = {s: np.zeros(NUM_LAYERS) for s in streams}    # mean ||dw||^2 ||dx||^2 / d
    n_swaps = {}

    def run_layer(lyr, xs):
        out = []
        for ci in range(len(h.chunks)):
            h._active_chunk_idx = ci
            out.append(lyr(xs[ci].to(dev), position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                           conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci]).cpu())
        return out

    offs = np.cumsum([0] + [c.shape[1] for c in h.chunks])
    for L in range(NUM_LAYERS):
        tL = time.time()
        lyr = h.model.model.layers[L]
        g = lyr.mlp.gate
        kg, kd = (f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                  f"model.language_model.layers.{L}.mlp.experts.down_proj")
        gu = h._get_handle(h.weight_map[kg]).get_tensor(kg).to(dev, dtype=torch.bfloat16)
        dn = h._get_handle(h.weight_map[kd]).get_tensor(kd).to(dev, dtype=torch.bfloat16)
        dense = {mk: h.trunk_orig_cpu[mk].to(dev) for mk in layer_dense[L]}
        ms_t, n_t = msq(list(dense.values()))
        ms_r, n_r = msq([gu, dn])
        inj[f"trunk.{L}"] = a.eps * ms_t * n_t
        inj[f"routed.{L}"] = a.eps * ms_r * n_r

        def set_clean():
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(gu, requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(dn, requires_grad=False)
            for mk, W in dense.items():
                h._set_trunk_param(mk, W)
            h.engram_active_gpu = E_active

        set_clean()
        ref_x, ref_sel9, ref_dw = [], [], []
        Wr = g.weight.float()

        def rec(mod, inp, out):
            # The reference's own selection (BF16 logits tie often; recomputing top-k changes tie-breaks).
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            lg = out[0].float()
            sel = out[2]
            lsel = lg.gather(-1, sel)
            weak = lsel.argmin(-1)
            rows = torch.arange(sel.shape[0], device=dev)
            e8 = sel[rows, weak]
            masked = lg.scatter(-1, sel, float("-inf"))
            l9, e9 = masked.max(-1)
            ci = h._active_chunk_idx
            margin[L, offs[ci]:offs[ci + 1]] = (lsel[rows, weak] - l9).cpu().numpy()
            dw = Wr[e8] - Wr[e9]
            margin32[L, offs[ci]:offs[ci + 1]] = (x * dw).sum(-1).cpu().numpy()
            dw2[L, offs[ci]:offs[ci + 1]] = dw.pow(2).sum(-1).cpu().numpy()
            ref_x.append(x)
            ref_sel9.append((sel.clone(), weak, e9))
            ref_dw.append(dw)

        hr = g.register_forward_hook(rec)
        ref_in = ref
        ref = run_layer(lyr, ref_in)
        hr.remove()

        cur = {"stream": None}

        def stream_hook(mod, inp, out):
            """Frozen routing (reference top-k) for every stream; records router-input error;
            for swap streams at their layer, replaces the 8th expert by the 9th on chosen tokens."""
            ci = h._active_chunk_idx
            s = cur["stream"]
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            dx = x - ref_x[ci]
            d = dx.shape[-1]
            dm = (ref_dw[ci] * dx).sum(-1)
            w_ = ref_x[ci].shape[0] / T_all
            v[s][L] += float(dx.pow(2).sum(-1).mean().item()) / d * w_
            dm2[s][L] += float(dm.pow(2).mean().item()) * w_
            dm2_pred[s][L] += float((ref_dw[ci].pow(2).sum(-1) * dx.pow(2).sum(-1) / d).mean().item()) * w_
            sel0, weak, e9 = ref_sel9[ci]
            sel = sel0.clone()
            if s[0] == "swap" and s[1][0] == L:
                stride = s[1][1]
                rows = torch.arange(sel.shape[0], device=dev)
                # Position 0 (attention sink) is never swapped: stride-s picks are a subset of stride-s/4 picks.
                pick = (rows + int(offs[ci])) % stride == stride // 2
                sel[rows[pick], weak[pick]] = e9[pick]
                n_swaps[s] = n_swaps.get(s, 0) + int(pick.sum().item())
            logits = out[0]
            wgt = torch.softmax(logits.float(), dim=-1).gather(-1, sel)
            if g.norm_topk_prob:
                wgt = wgt / wgt.sum(dim=-1, keepdim=True)
            return logits, wgt.to(logits.dtype), sel

        hs = g.register_forward_hook(stream_hook)
        for s in streams:
            st = s_start[s]
            if st > L:
                continue
            xs = states[s] if s in states else ref_in
            if st == L and s[0] in ("probe", "probe4"):
                c = s[1]
                eps = a.eps if s[0] == "probe" else a.eps / 4
                if c == f"trunk.{L}":
                    for mk, W in dense.items():
                        h._set_trunk_param(mk, noisy(W, eps * ms_t, gen))
                elif c == f"routed.{L}":
                    lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(noisy(gu, eps * ms_r, gen), requires_grad=False)
                    lyr.mlp.experts.down_proj = torch.nn.Parameter(noisy(dn, eps * ms_r, gen), requires_grad=False)
                elif c == "engram":
                    h.engram_active_gpu = noisy(E_active, eps * ms_e, gen)
            cur["stream"] = s
            states[s] = run_layer(lyr, xs)
            if st == L:
                set_clean()
        hs.remove()
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        del gu, dn, dense, ref_x, ref_dw, ref_sel9
        torch.cuda.empty_cache()
        print(f"[flip] L{L + 1}/{NUM_LAYERS} {time.time() - tL:.1f}s (total {time.time() - t0:.0f}s)", flush=True)

    def logits(xs):
        return [h.model.lm_head(h.model.model.hyper_connection_mixer(x.to(dev)))[0, :-1].cpu() for x in xs]

    ref_lg = logits(ref)

    def kl_sum(lg):
        tot, n = 0.0, 0
        for zr, zq in zip(ref_lg, lg):
            for s0 in range(0, zr.shape[0], 256):
                lr = torch.log_softmax(zr[s0:s0 + 256].to(dev).float(), -1)
                lq = torch.log_softmax(zq[s0:s0 + 256].to(dev).float(), -1)
                tot += float((lr.exp() * (lr - lq)).sum().item())
                n += lr.shape[0]
        return tot, n

    kl_mean = {}
    for s in streams:
        tot, n = kl_sum(logits(states[s]))
        kl_mean[s] = tot / n
    n_pos = n
    floor_kl = kl_mean[("floor", "embed")]
    v0 = v[("floor", "embed")]
    G = np.stack([(v[("probe", c)] - np.where(np.arange(NUM_LAYERS) >= max(start[c], 0), v0, 0.0)) / inj[c]
                  for c in classes])
    # C_L: KL (summed over scored positions) per forced swap. Swap streams equal the reference
    # exactly before layer L and differ only by the swap, so no floor is subtracted.
    C = np.array([kl_mean[("swap", (L, a.swap_stride))] * n_pos / n_swaps[("swap", (L, a.swap_stride))]
                  for L in range(NUM_LAYERS)])
    lin = {L: kl_mean[("swap", (L, max(1, a.swap_stride // 4)))] / kl_mean[("swap", (L, a.swap_stride))]
           for L in checks}
    dm2_lin = {c: (dm2[("probe", c)] / np.maximum(dm2[("probe4", c)], 1e-300)).tolist() for c in chk}
    np.savez(a.out, classes=np.array(classes), margin=margin, margin32=margin32,
             kl_probe=np.array([kl_mean[("probe", c)] for c in classes]), dw2=dw2, G=G, v0=v0, C=C, n_pos=n_pos,
             inj=np.array([inj[c] for c in classes]), floor_kl_frozen=floor_kl,
             dm2_probe=np.stack([dm2[("probe", c)] for c in classes]),
             dm2_pred_probe=np.stack([dm2_pred[("probe", c)] for c in classes]),
             dm2_floor=dm2[("floor", "embed")], dm2_pred_floor=dm2_pred[("floor", "embed")])
    json.dump({"swap_linearity": lin, "dm2_linearity_expected": 4.0, "dm2_linearity": dm2_lin, "swap_linearity_expected": float(a.swap_stride / max(1, a.swap_stride // 4)),
               "floor_kl_frozen": floor_kl, "eps": a.eps, "eps_floor": a.eps_floor, "swap_stride": a.swap_stride,
               "seconds": time.time() - t0}, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("swap linearity", lin)
    print("wrote", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

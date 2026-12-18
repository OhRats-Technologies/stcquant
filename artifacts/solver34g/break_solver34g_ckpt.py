"""Checkpointed Solver-34G floor-breaking evaluation.

Saves per-layer hidden states to disk after each layer L so a CUDA launch
failure or driver wedge does not discard completed layers. Also supports
atomic checkpoint writes, resume from the latest valid layer, and optional
CPU fallback for torch.linalg.solve when retrying after a launch fault.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = "/home/fer/Documents/OhRats-Technologies/stcquant"
sys.path.insert(0, ROOT)

from benchmarks.bench_f2bp_dynamic_qwen4 import (
    NUM_LAYERS,
    Qwen4StreamingHarness,
    eval_metrics_rich,
)
from benchmarks.run_qwen4_breakthrough_matched import (
    assemble_layer_from_plan,
    eval_matched_2046,
)
from benchmarks.run_qwen4_pareto_fix import encode_progressive_routed_1to8
from stcquant.f2bp_codec import encode_reconstruct_f2bp
from stcquant.pareto_solver import solve_pareto_plan


def build_configs():
    configs = [
        ("base", "normal", 0.0, 0),
        ("rb_0.03", "rb", 0.03, 0),
        ("rb_0.05", "rb", 0.05, 0),
        ("rb_0.08", "rb", 0.08, 0),
    ]
    for sig in (0.015, 0.040, 0.080):
        for s in range(8):
            configs.append((f"d{sig:.3f}_s{s}", "dither", sig, 1000 + 37 * s))
    return configs


def atomic_torch_save(payload, path: Path):
    tmp_path = path.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_save(payload, path: Path):
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_path, path)


def find_resume_layer(ckpt_dir: Path, config_names):
    completed = -1
    for layer_idx in range(NUM_LAYERS):
        ckpt_file = ckpt_dir / f"layer_{layer_idx:02d}.pt"
        if not ckpt_file.exists():
            break
        try:
            data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        except Exception:
            break
        if data.get("layer") != layer_idx:
            break
        states = data.get("h_states", {})
        if not all(name in states for name in config_names):
            break
        completed = layer_idx
    return completed


@torch.no_grad()
def eval_prob_mixture(ref_logits, q_logits_list, targets):
    num_branches = len(q_logits_list)
    kls, t1s, nlls = [], [], []
    for ci in range(len(ref_logits)):
        r = ref_logits[ci][1024:].float()
        t = targets[ci][1024:].long()
        p_ref = F.softmax(r, dim=-1)
        q_bar = torch.zeros_like(p_ref)
        for m in range(num_branches):
            q_bar += F.softmax(q_logits_list[m][ci][1024:].float(), dim=-1)
        q_bar /= num_branches
        log_q = torch.log(q_bar.clamp_min(1e-30))
        kl = (p_ref * (torch.log(p_ref.clamp_min(1e-30)) - log_q)).sum(dim=-1)
        nll = -log_q.gather(-1, t.unsqueeze(-1)).squeeze(-1)
        kls.append(kl)
        t1s.append((r.argmax(dim=-1) == q_bar.argmax(dim=-1)).float())
        nlls.append(nll)
    return (
        float(torch.cat(kls).mean()),
        float(torch.cat(t1s).mean()),
        math.exp(float(torch.cat(nlls).mean())),
    )


def maybe_patch_cpu_solve(enabled: bool):
    if not enabled:
        return
    import benchmarks.run_qwen4_frontier_batched as frontier_mod

    orig_solve = frontier_mod._solve_gram_recon_f16

    def _cpu_solve_gram_recon_f16(target_cpu_or_gpu, basis_list):
        if target_cpu_or_gpu.device.type == "cuda":
            try:
                return orig_solve(target_cpu_or_gpu, basis_list)
            except torch.AcceleratorError:
                target_cpu = target_cpu_or_gpu.cpu()
                basis_cpu = [b.cpu() for b in basis_list]
                return orig_solve(target_cpu, basis_cpu).to(target_cpu_or_gpu.device)
        return orig_solve(target_cpu_or_gpu, basis_list)

    frontier_mod._solve_gram_recon_f16 = _cpu_solve_gram_recon_f16


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt-dir",
        default="/home/fer/Documents/OhRats-Technologies/stcquant/artifacts/solver34g/ckpt",
        help="Directory for per-layer atomic checkpoints",
    )
    parser.add_argument(
        "--out-json",
        default="/home/fer/Documents/OhRats-Technologies/stcquant/artifacts/solver34g/results.json",
        help="Output JSON summary path",
    )
    parser.add_argument(
        "--cpu-gram-fallback",
        action="store_true",
        help="Retry Gram solve on CPU if CUDA launch fails",
    )
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out_json)

    maybe_patch_cpu_solve(args.cpu_gram_fallback)

    t0 = time.time()
    configs = build_configs()
    config_names = [name for name, _, _, _ in configs]

    last_completed = find_resume_layer(ckpt_dir, config_names)
    start_layer = last_completed + 1
    print(f"[ckpt] resume_after={last_completed} start_layer={start_layer}/{NUM_LAYERS}", flush=True)

    h = Qwen4StreamingHarness()
    p_self = np.load(
        os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz")
    )["p_self"]
    pl = solve_pareto_plan(34.4, p_self, alpha_exp=0.5, name="Solver-34G")
    print(
        f"[34G] pred={pl.predicted_gb:.2f}G eng=E{pl.engram_rate} "
        f"K={pl.exact_prefix_k} trunk={pl.trunk_profile}",
        flush=True,
    )

    for mk in h.dense_linear_names + h.embed_lmhead_names:
        h._set_trunk_param(mk, h.trunk_orig_cpu[mk].to(h.device))

    h.engram_active_gpu = encode_reconstruct_f2bp(
        h.engram_orig_cpu.to(h.device),
        pl.engram_rate,
        b_rht=128,
        D_c=128,
        rot_mode="fresh",
        joint_ls=True,
        balanced=True,
        alt_row_sign=True,
    )

    pos_embs, attn_masks, conv_masks, ple_ids_list, init_states = [], [], [], [], []
    for ch in h.chunks:
        inp = ch.to(h.device)
        emb = h.model.model.embed_tokens(inp)
        seq_len = emb.shape[1]
        pos_ids = torch.arange(seq_len, device=h.device).view(1, 1, -1).expand(3, 1, -1)
        mask_kwargs = {
            "config": h.text_cfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": None,
        }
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
        init_states.append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    if last_completed >= 0:
        resume_data = torch.load(
            ckpt_dir / f"layer_{last_completed:02d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        h_states = resume_data["h_states"]
    else:
        h_states = {name: [st.clone() for st in init_states] for name in config_names}

    t_pass = time.time()
    for layer_idx in range(start_layer, NUM_LAYERS):
        rates_l = np.unique(pl.routed_plan[layer_idx])
        k_gu = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        gu_bank = encode_progressive_routed_1to8(
            h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu),
            h.device,
            rates_l,
        )
        dn_bank = encode_progressive_routed_1to8(
            h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn),
            h.device,
            rates_l,
        )
        q_gu = assemble_layer_from_plan(gu_bank, pl.routed_plan[layer_idx], h.device)
        q_dn = assemble_layer_from_plan(dn_bank, pl.routed_plan[layer_idx], h.device)
        del gu_bank, dn_bank

        lyr = h.model.model.layers[layer_idx]
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)

        gate_mod = lyr.mlp.gate
        orig_gate_fwd = gate_mod.forward
        active = ["normal", 0.0, 0]

        def _gate_fwd(hidden_states):
            logits, topk_w, topk_i = orig_gate_fwd(hidden_states)
            mode, param, seed = active[0], active[1], active[2]
            if mode == "normal":
                return logits, topk_w, topk_i
            if mode == "rb":
                k = gate_mod.top_k
                top_vals, top_idx = torch.topk(logits.float(), k + 1, dim=-1)
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                w_kp1 = probs.gather(-1, top_idx)
                margin = (top_vals[:, k - 1] - top_vals[:, k]).clamp_min(0.0)
                sig = (param * logits.float().std(dim=-1)).clamp_min(1e-6)
                q = 0.5 * (1.0 + torch.erf(margin / (2.0 * sig)))
                w_new = w_kp1.clone()
                w_b = w_kp1[:, k - 1]
                w_new[:, k - 1] = w_b * q
                w_new[:, k] = w_b * (1.0 - q)
                if gate_mod.norm_topk_prob:
                    w_new = w_new / w_new.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return logits, w_new.to(hidden_states.dtype), top_idx
            if mode == "dither":
                gen = torch.Generator(device=logits.device).manual_seed(
                    seed * 131 + layer_idx * 17 + h._active_chunk_idx
                )
                sig = (param * logits.float().std(dim=-1, keepdim=True)).clamp_min(1e-6)
                eps = (
                    torch.randn(
                        logits.shape,
                        generator=gen,
                        device=logits.device,
                        dtype=torch.float32,
                    )
                    * sig
                )
                _, sel_i = torch.topk(logits.float() + eps, gate_mod.top_k, dim=-1)
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                sel_w = probs.gather(-1, sel_i)
                if gate_mod.norm_topk_prob:
                    sel_w = sel_w / sel_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return logits, sel_w.to(hidden_states.dtype), sel_i
            return logits, topk_w, topk_i

        gate_mod.forward = _gate_fwd
        for name, mode, param, seed in configs:
            active[0], active[1], active[2] = mode, param, seed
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

        gate_mod.forward = orig_gate_fwd
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(
            torch.empty(0, device="meta"), requires_grad=False
        )
        lyr.mlp.experts.down_proj = torch.nn.Parameter(
            torch.empty(0, device="meta"), requires_grad=False
        )
        del q_gu, q_dn
        torch.cuda.empty_cache()

        atomic_torch_save(
            {"layer": layer_idx, "h_states": h_states},
            ckpt_dir / f"layer_{layer_idx:02d}.pt",
        )
        print(
            f"[34G] L{layer_idx+1:2d}/{NUM_LAYERS} checkpointed at {time.time()-t_pass:.0f}s",
            flush=True,
        )

    all_logits = {}
    for name in config_names:
        all_logits[name] = [
            h.model.lm_head(
                h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device))
            )[0, :-1]
            .to(torch.bfloat16)
            .cpu()
            for ci in range(len(h.chunks))
        ]

    summary = {"single_pass": [], "jensen_mixture": []}

    print("\n=== SOLVER-34G (34.40 GB SINGLE CHECKPOINT) SINGLE-PASS RESULTS ===", flush=True)
    for name in ["base", "rb_0.03", "rb_0.05", "rb_0.08"]:
        m = eval_matched_2046(h.ref_logits, all_logits[name], h.targets)
        mf = eval_metrics_rich(h.ref_logits, all_logits[name], h.targets)
        row = {
            "name": name,
            "matched_2046": m,
            "full_4094": mf,
        }
        summary["single_pass"].append(row)
        print(
            f"  {name:14s} | MATCH(2046): KL={m['matched_kl_mean']:.5f} "
            f"Top1={m['matched_top1_agreement']*100:6.2f}% PPL={m['matched_ppl_quant']:.3f} | "
            f"FULL: KL={mf['kl_mean']:.5f} Top1={mf['top1_agreement']*100:6.2f}%",
            flush=True,
        )

    print("\n=== SOLVER-34G SINGLE-CHECKPOINT ROUTER-DITHERED JENSEN MIXTURE ===", flush=True)
    for sig in (0.015, 0.040, 0.080):
        lst = [all_logits[f"d{sig:.3f}_s{s}"] for s in range(8)]
        for num_m in (1, 2, 4, 8):
            kl_m, t1_m, ppl_m = eval_prob_mixture(h.ref_logits, lst[:num_m], h.targets)
            summary["jensen_mixture"].append(
                {"sigma": sig, "M": num_m, "include_base": False, "kl": kl_m, "top1": t1_m, "ppl": ppl_m}
            )
            print(
                f"  dither={sig:.3f} M={num_m} | MATCH(2046): KL={kl_m:.5f} "
                f"Top1={t1_m*100:6.2f}% PPL={ppl_m:.3f}",
                flush=True,
            )
        lst_b = [all_logits["base"]] + lst[:7]
        kl_b, t1_b, ppl_b = eval_prob_mixture(h.ref_logits, lst_b, h.targets)
        summary["jensen_mixture"].append(
            {"sigma": sig, "M": 8, "include_base": True, "kl": kl_b, "top1": t1_b, "ppl": ppl_b}
        )
        print(
            f"  base+7x{sig:.3f} M=8 | MATCH(2046): KL={kl_b:.5f} "
            f"Top1={t1_b*100:6.2f}% PPL={ppl_b:.3f}",
            flush=True,
        )

    atomic_json_save(summary, out_json)
    print(f"Wrote {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

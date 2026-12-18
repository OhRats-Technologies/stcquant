#!/usr/bin/env python3
"""Batched single-pass component ablation + p_iso vs held-out routing correlation on Qwen4-35B-A3B."""
import gc, json, math, os, sys, time
import numpy as np
import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import (
    ENGRAM_NUMEL,
    ENGRAM_TOTAL_ROWS,
    NUM_EXPERTS,
    NUM_LAYERS,
    OUT_JSON,
    Qwen4StreamingHarness,
    eval_metrics_rich,
    save_result,
)
from stcquant.f2bp_codec import encode_reconstruct_f2bp, f2bp_tensor_bytes, int_rot_tensor_bytes, quant_int_rot


@torch.no_grad()
def main():
    t0 = time.time()
    h = Qwen4StreamingHarness()

    # 1. Measure exact held-out routing frequency on BF16 pass + batched Engram R=0,1,2,3 + Dense/Embed ablations
    # Configs all use BF16 routed experts (read ONCE from NVMe!)
    # (name, engram_rate, dense_mode, embed_mode)
    configs = [
        ("ablate-engram-R0", 0, "bf16", "bf16"),
        ("ablate-engram-R1", 1, "bf16", "bf16"),
        ("ablate-engram-R2", 2, "bf16", "bf16"),
        ("ablate-engram-R3", 3, "bf16", "bf16"),
        ("ablate-dense_int6rot-emb_int8", None, "int6rot", "int8"),
        ("ablate-dense_int6rot-emb_int6rot", None, "int6rot", "int6rot"),
        ("ablate-dense_int8-emb_int8", None, "int8", "int8"),
        ("ablate-dense_f2bp4-emb_int8", None, "f2bp4", "int8"),
        ("ablate-dense_int6rot-emb_f2bp4", None, "int6rot", "f2bp4"),
    ]

    # Precompute quantized Engram tables for R=0,1,2,3
    engram_tables = {None: h.engram_orig_cpu.to(h.device)}
    engram_tables[0] = torch.zeros_like(h.engram_orig_cpu, device=h.device)
    for r in [1, 2, 3]:
        engram_tables[r] = encode_reconstruct_f2bp(
            h.engram_orig_cpu.to(h.device), r, b_rht=128, D_c=128,
            rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
        )

    # Precompute quantized embed_tokens and lm_head on CPU for each embed_mode
    embed_modes = sorted({c[3] for c in configs})
    emb_cache = {}
    for em in embed_modes:
        emb_cache[em] = {}
        for mk in h.embed_lmhead_names:
            orig = h.trunk_orig_cpu[mk].to(h.device)
            if em == "bf16":
                emb_cache[em][mk] = orig.cpu()
            elif em == "int8":
                emb_cache[em][mk] = quant_int_rot(orig, 8, group_size=0, rotate=False).cpu()
            elif em == "int6rot":
                emb_cache[em][mk] = quant_int_rot(orig, 6, group_size=128, rotate=True).cpu()
            elif em.startswith("f2bp"):
                R = int(em[4:])
                # chunk rows to fit in VRAM
                out = torch.empty_like(orig, device="cpu")
                for r0 in range(0, orig.shape[0], 32768):
                    r1 = min(orig.shape[0], r0 + 32768)
                    out[r0:r1] = encode_reconstruct_f2bp(
                        orig[r0:r1], R, b_rht=2048, D_c=512,
                        rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
                    ).cpu()
                emb_cache[em][mk] = out
            del orig
        torch.cuda.empty_cache()

    # Precompute dense layer linear weights per dense_mode on CPU
    dense_modes = sorted({c[2] for c in configs})
    # Map layer_idx -> list of dense_linear_names belonging to that layer
    layer_dense_keys = {L: [] for L in range(NUM_LAYERS)}
    extra_dense_keys = []
    for mk in h.dense_linear_names:
        if mk.startswith("model.layers."):
            L = int(mk.split(".")[2])
            layer_dense_keys[L].append(mk)
        else:
            extra_dense_keys.append(mk)

    dense_cache = {dm: {} for dm in dense_modes}
    for dm in dense_modes:
        for mk in h.dense_linear_names:
            if dm == "bf16":
                dense_cache[dm][mk] = h.trunk_orig_cpu[mk]
            else:
                orig = h.trunk_orig_cpu[mk].to(h.device)
                if dm == "int8":
                    q = quant_int_rot(orig, 8, group_size=0, rotate=False)
                elif dm == "int6rot":
                    q = quant_int_rot(orig, 6, group_size=128, rotate=True)
                elif dm.startswith("f2bp"):
                    R = int(dm[4:])
                    q = encode_reconstruct_f2bp(
                        orig, R, D_c=min(512, orig.shape[1] & -orig.shape[1]),
                        rot_mode="fresh", joint_ls=True, balanced=True, alt_row_sign=True,
                    )
                dense_cache[dm][mk] = q.cpu()
                del orig, q
    torch.cuda.empty_cache()
    print(f"[ablation] pre-quantized trunk variants in {time.time()-t0:.1f}s", flush=True)

    # Initial hidden states per config (and masks shared across all configs)
    pos_embs, attn_masks, conv_masks, ple_ids_list = [], [], [], []
    # Build masks once using BF16 embed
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

    # Also track a BF16 reference stream to log exact WikiText routing counts!
    all_runs = [("__bf16_route_probe__", None, "bf16", "bf16")] + configs
    h_states = {}
    for name, _, _, em in all_runs:
        h._set_trunk_param("model.embed_tokens.weight", emb_cache[em]["model.embed_tokens.weight"].to(h.device))
        h_states[name] = []
        for ch in h.chunks:
            emb = h.model.model.embed_tokens(ch.to(h.device))
            h_states[name].append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    wt_routing_counts = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    wt_routing_mass = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)

    t_pass = time.time()
    for L in range(NUM_LAYERS):
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        q_gu = h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu).to(h.device, dtype=torch.bfloat16)
        q_dn = h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn).to(h.device, dtype=torch.bfloat16)
        lyr = h.model.model.layers[L]
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)

        # Group runs by dense_mode so we swap layer L dense weights at most once per dense_mode
        by_dm = {}
        for item in all_runs:
            by_dm.setdefault(item[2], []).append(item)

        for dm, group in by_dm.items():
            for mk in layer_dense_keys[L]:
                h._set_trunk_param(mk, dense_cache[dm][mk].to(h.device))
            for name, r_eng, _, _ in group:
                if L == 1:
                    h.engram_active_gpu = engram_tables[r_eng]
                for ci in range(len(h.chunks)):
                    h._active_chunk_idx = ci
                    h_in = h_states[name][ci].to(h.device)
                    if name == "__bf16_route_probe__":
                        # Hook router output via pre-mlp state? Easier: compute gate logits inside a tiny forward hook!
                        def _hook(_mod, _inp, out):
                            _, rw, sel = out
                            cnt = torch.bincount(sel.reshape(-1), minlength=NUM_EXPERTS).cpu().numpy()
                            wt_routing_counts[L] += cnt
                            wsum = torch.zeros(NUM_EXPERTS, device=rw.device, dtype=torch.float32)
                            wsum.scatter_add_(0, sel.reshape(-1), rw.reshape(-1).float())
                            wt_routing_mass[L] += wsum.cpu().numpy()
                        hd = lyr.mlp.gate.register_forward_hook(_hook)
                        h_out = lyr(
                            h_in, position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                            conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci],
                        )
                        hd.remove()
                    else:
                        h_out = lyr(
                            h_in, position_embeddings=pos_embs[ci], attention_mask=attn_masks[ci],
                            conv_mask=conv_masks[ci], cache=None, ple_input_ids=ple_ids_list[ci],
                        )
                    h_states[name][ci] = h_out.cpu()
                    del h_in, h_out

        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        del q_gu, q_dn
        if (L + 1) % 10 == 0:
            print(f"[ablation] finished layer {L+1}/{NUM_LAYERS} at {time.time()-t_pass:.1f}s", flush=True)

    # Final mixer + lm_head + metrics
    for name, r_eng, dm, em in configs:
        for mk in extra_dense_keys:
            h._set_trunk_param(mk, dense_cache[dm][mk].to(h.device))
        h._set_trunk_param("lm_head.weight", emb_cache[em]["lm_head.weight"].to(h.device))
        q_logits = []
        for ci in range(len(h.chunks)):
            hh = h.model.model.hyper_connection_mixer(h_states[name][ci].to(h.device))
            q_logits.append(h.model.lm_head(hh)[0, :-1].to(torch.bfloat16).cpu())
        m = eval_metrics_rich(h.ref_logits, q_logits, h.targets)
        # Exact component byte sizes
        if r_eng is None:
            eng_b = ENGRAM_NUMEL * 2
        elif r_eng == 0:
            eng_b = 0
        else:
            eng_b = f2bp_tensor_bytes(ENGRAM_NUMEL, ENGRAM_TOTAL_ROWS, r_eng)
        dense_b = 0
        for mk in h.dense_linear_names:
            t = h.trunk_orig_cpu[mk]
            if dm == "bf16": dense_b += t.numel() * 2
            elif dm == "int8": dense_b += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0)
            elif dm == "int6rot": dense_b += int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
            elif dm.startswith("f2bp"): dense_b += f2bp_tensor_bytes(t.numel(), t.shape[0], int(dm[4:]))
        emb_b = 0
        for mk in h.embed_lmhead_names:
            t = h.trunk_orig_cpu[mk]
            if em == "bf16": emb_b += t.numel() * 2
            elif em == "int8": emb_b += int_rot_tensor_bytes(t.numel(), t.shape[0], 8, 0)
            elif em == "int6rot": emb_b += int_rot_tensor_bytes(t.numel(), t.shape[0], 6, 128)
            elif em.startswith("f2bp"): emb_b += f2bp_tensor_bytes(t.numel(), t.shape[0], int(em[4:]))
        m.update({
            "name": name,
            "engram_rate": r_eng,
            "dense_mode": dm,
            "embed_mode": em,
            "engram_gb": eng_b / 1e9,
            "dense_gb": dense_b / 1e9,
            "embed_lmhead_gb": emb_b / 1e9,
        })
        save_result(m, OUT_JSON)
        print(
            f"  {name:34s} | KL={m['kl_mean']:.5f} Top1={m['top1_agreement']*100:.2f}% "
            f"Top5={m['top5_agreement']*100:.2f}% Top-p={m['topp_agreement']*100:.2f}% "
            f"PPL={m['ppl_quant']:.3f} | eng={eng_b/1e9:.2f}G dense={dense_b/1e9:.2f}G emb={emb_b/1e9:.2f}G",
            flush=True,
        )

    # Analyze p_iso vs held-out WikiText routing correlation!
    wt_p = wt_routing_counts / np.maximum(wt_routing_counts.sum(axis=1, keepdims=True), 1)
    wt_m = wt_routing_mass / np.maximum(wt_routing_mass.sum(axis=1, keepdims=True), 1e-12)
    corrs_cnt, corrs_log, amgms_wt = [], [], []
    for L in range(NUM_LAYERS):
        c1 = float(np.corrcoef(h.p_iso[L], wt_p[L])[0, 1])
        c2 = float(np.corrcoef(np.log(h.p_iso[L] + 1e-6), np.log(wt_p[L] + 1e-6))[0, 1])
        p_nz = np.maximum(wt_p[L], 1e-6)
        amgm = float(p_nz.mean() / np.exp(np.log(p_nz).mean()))
        corrs_cnt.append(c1)
        corrs_log.append(c2)
        amgms_wt.append(amgm)
    # Also test Weight-Misspecification AM(w/w_hat)/GM(w/w_hat) of uniform vs p_iso vs p_iso^0.5!
    # Under continuous water-filling, distortion ratio vs oracle is AM(p_true / p_hat) / GM(p_true / p_hat)
    # Wait: compare distortion sum_e p_true * (p_hat)^{-1/2} vs uniform sum_e p_true!
    # In continuous water-filling, E_alloc / E_unif = (sum p_true / sqrt(p_hat)) * (mean sqrt(p_hat))?
    # Let's compute exact optimal continuous water-filling MSE ratio:
    # Optimal continuous R_e = R_bar + 0.5*log2(p_hat_e / GM(p_hat)) -> 4^{-R_e} = 4^{-R_bar} * GM(p_hat) / p_hat_e
    # Expected MSE = 4^{-R_bar} * GM(p_hat) * (1/E) sum_e (p_true_e / p_hat_e)  (vs uniform: 4^{-R_bar} * (1/E) sum_e p_true_e)
    ratios_by_alpha = {}
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        layer_ratios = []
        for L in range(NUM_LAYERS):
            pt = wt_p[L]
            ph = np.maximum(h.p_iso[L], 1e-6) ** alpha
            gm_ph = float(np.exp(np.log(ph).mean()))
            # Wait: uniform has ratio 1.0
            ratio = float(gm_ph * np.mean(pt / ph) / np.mean(pt))
            layer_ratios.append(ratio)
        ratios_by_alpha[str(alpha)] = {
            "mean_mse_ratio": float(np.mean(layer_ratios)),
            "median_mse_ratio": float(np.median(layer_ratios)),
            "db_gain": float(-10.0 * math.log10(np.mean(layer_ratios))),
        }

    # Oracle lower bound (knowing wt_p):
    oracle_ratios = []
    for L in range(NUM_LAYERS):
        pt = np.maximum(wt_p[L], 1e-6)
        oracle_ratios.append(float(np.exp(np.log(pt).mean()) / np.mean(pt)))
    ratios_by_alpha["oracle_wt"] = {
        "mean_mse_ratio": float(np.mean(oracle_ratios)),
        "db_gain": float(-10.0 * math.log10(np.mean(oracle_ratios))),
    }

    corr_summary = {
        "pearson_mean": float(np.mean(corrs_cnt)),
        "pearson_median": float(np.median(corrs_cnt)),
        "pearson_min": float(np.min(corrs_cnt)),
        "pearson_max": float(np.max(corrs_cnt)),
        "log_pearson_mean": float(np.mean(corrs_log)),
        "wt_amgm_mean": float(np.mean(amgms_wt)),
        "waterfill_mse_ratios": ratios_by_alpha,
        "per_layer_pearson": [round(x, 4) for x in corrs_cnt],
    }
    out_corr = os.path.join(ROOT, "benchmarks", "results", "qwen4_piso_routing_audit.json")
    json.dump(corr_summary, open(out_corr, "w"), indent=1)
    np.savez(
        os.path.join(ROOT, "benchmarks", "results", "qwen4_piso_vs_wt_routing.npz"),
        p_iso=h.p_iso,
        wt_counts=wt_routing_counts,
        wt_mass=wt_routing_mass,
    )
    print("\n=== Zero-Dataset p_iso vs Held-Out WikiText Routing Audit ===")
    print(json.dumps({k: v for k, v in corr_summary.items() if k != "per_layer_pearson"}, indent=2))
    print(f"Total ablation + audit time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

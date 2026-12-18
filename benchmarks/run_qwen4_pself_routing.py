#!/usr/bin/env python3
"""Self-bootstrapped routing audit for Qwen4-35B-A3B with no external dataset.

1. Generate a short self-rollout from synthetic prompts with the deployed F2BP
   runtime checkpoint, recording the generated token ids.
2. Run the uncompressed BF16 trunk and routed experts on those token chunks,
   hooking every layer router, to measure per-expert hit counts p_self(L, e).
3. Compare p_self against p_iso and held-out WikiText routing counts, and
   compute continuous water-filling MSE ratios for shrinkage exponents.

Writes benchmarks/results/qwen4_pself_tokens.npz,
benchmarks/results/qwen4_pself_routing.npz, and
benchmarks/results/qwen4_pself_routing_audit.json.
"""
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import (
    NUM_EXPERTS,
    NUM_LAYERS,
    Qwen4StreamingHarness,
)
from stcquant.conformal import make_rht_signs
from stcquant.qwen4_runtime import (
    load_model,
    load_swar_lib,
    patch_dense_int8,
)
import stcquant.qwen4_runtime.state as _st
from stcquant.qwen4_runtime.session import _make_static_cache

F2BP_MODEL_DIR = "/models/Qwen4-35B-A3B-F2BP"
PROMPTS = [
    "The study of computation and information begins with simple questions about how symbols can be represented and transformed.",
    "A careful analysis of numerical methods should separate exact identities from approximation error and rounding.",
    "In a large mixture of experts model, only a small subset of experts is active for each token.",
    "Compression methods trade storage against reconstruction error, and every claim needs a measured baseline.",
    "A trellis code constrains a sequence of symbols through a finite state machine with local parity checks.",
    "Careful experiments report held-out quality, storage bytes, peak memory, and runtime separately.",
    "Routing decisions determine which expert parameters are read for each token and therefore affect both speed and quality.",
    "The best representation preserves the predictions the caller needs while minimizing the cost of storing and evaluating it.",
]


@torch.no_grad()
def sample_from_prompt(model, tok, prompt: str, max_new: int, device, temperature: float,
                       top_p: float, seed: int):
    torch.manual_seed(seed)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    prompt_len = enc.shape[1]
    cache = _make_static_cache(model, device, prompt_len + max_new + 16)
    pos = torch.arange(prompt_len, device=device)
    out = model(enc, cache=cache, cache_position=pos, use_cache=True)

    def pick(logits):
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        if top_p < 1.0:
            sv, si = torch.sort(probs, descending=True)
            keep = (sv.cumsum(-1) - sv) < top_p
            sv = sv * keep
            probs = torch.zeros_like(probs).scatter_(0, si, sv)
            probs = probs / probs.sum().clamp_min(1e-12)
        return int(torch.multinomial(probs, 1).item())

    nxt = pick(out.logits[0, -1])
    generated = [nxt]
    cur = torch.tensor([[nxt]], device=device, dtype=torch.long)
    pos_cur = prompt_len
    for _ in range(max_new - 1):
        out = model(cur, cache=cache, cache_position=torch.tensor([pos_cur], device=device), use_cache=True)
        nxt = pick(out.logits[0, -1])
        generated.append(nxt)
        cur = torch.tensor([[nxt]], device=device, dtype=torch.long)
        pos_cur += 1
    return torch.tensor(generated, dtype=torch.long)


@torch.no_grad()
def generate_tokens(max_new: int = 512, temperature: float = 0.9, top_p: float = 0.95):
    device = torch.device("cuda")
    load_swar_lib()
    _st.SIGNS = make_rht_signs(128, seed=42, device=device)
    _st.QSA_FAST["allowed"] = True
    tok_path = F2BP_MODEL_DIR if os.path.exists(os.path.join(F2BP_MODEL_DIR, "tokenizer.json")) \
        else "Qwen/Qwen4-35B-A3B"
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    t0 = time.time()
    model = load_model(F2BP_MODEL_DIR, device, vision=False)
    model.eval()
    patch_dense_int8(model)
    print(f"[pself] loaded deployed F2BP runtime in {time.time() - t0:.1f}s", flush=True)
    seqs = []
    for i, prompt in enumerate(PROMPTS):
        t1 = time.time()
        seq = sample_from_prompt(model, tok, prompt, max_new, device, temperature, top_p, seed=100 + i)
        seqs.append(seq.cpu())
        print(f"[pself] generated sequence {i + 1}/{len(PROMPTS)} len={seq.numel()} in {time.time() - t1:.1f}s",
              flush=True)
    token_ids = torch.stack(seqs, dim=0)
    np.savez(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_tokens.npz"),
             token_ids=token_ids.numpy(), prompts=np.array(PROMPTS))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return token_ids


@torch.no_grad()
def routing_counts_from_tokens(token_ids: torch.Tensor):
    chunks = [token_ids[i:i + 1] for i in range(token_ids.shape[0])]
    h = Qwen4StreamingHarness(chunks=chunks)
    h.configure_trunk(dense_mode="bf16", embed_mode="bf16", engram_rate=None)

    pos_embs, attn_masks, conv_masks, ple_ids_list = [], [], [], []
    h_chunks = []
    for ch in chunks:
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
        h_chunks.append(emb.repeat(1, 1, h.text_cfg.hc_count).cpu())

    counts = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64)
    mass = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)
    t0 = time.time()
    for L in range(NUM_LAYERS):
        k_gu = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{L}.mlp.experts.down_proj"
        q_gu = h._get_handle(h.weight_map[k_gu]).get_tensor(k_gu).to(h.device, dtype=torch.bfloat16)
        q_dn = h._get_handle(h.weight_map[k_dn]).get_tensor(k_dn).to(h.device, dtype=torch.bfloat16)
        lyr = h.model.model.layers[L]
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(q_gu, requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(q_dn, requires_grad=False)

        def hook(_mod, _inp, out):
            _, rw, sel = out
            cnt = torch.bincount(sel.reshape(-1), minlength=NUM_EXPERTS).cpu().numpy()
            counts[L] += cnt
            wsum = torch.zeros(NUM_EXPERTS, device=rw.device, dtype=torch.float32)
            wsum.scatter_add_(0, sel.reshape(-1), rw.reshape(-1).float())
            mass[L] += wsum.cpu().numpy()

        hd = lyr.mlp.gate.register_forward_hook(hook)
        for ci in range(len(h_chunks)):
            h._active_chunk_idx = ci
            h_in = h_chunks[ci].to(h.device)
            h_out = lyr(
                h_in,
                position_embeddings=pos_embs[ci],
                attention_mask=attn_masks[ci],
                conv_mask=conv_masks[ci],
                cache=None,
                ple_input_ids=ple_ids_list[ci],
            )
            h_chunks[ci] = h_out.cpu()
            del h_in, h_out
        hd.remove()
        lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False)
        del q_gu, q_dn
        if (L + 1) % 8 == 0 or L == 0:
            print(f"[pself] routing layer {L + 1:2d}/{NUM_LAYERS} at {time.time() - t0:.0f}s", flush=True)
    torch.cuda.empty_cache()
    return counts, mass, h.p_iso


def main():
    t0 = time.time()
    token_ids = generate_tokens()
    counts, mass, p_iso = routing_counts_from_tokens(token_ids)

    # Laplace smoothing matching the p_iso estimator
    p_self = (counts.astype(np.float64) + 0.25) / (counts.sum(axis=1, keepdims=True) + 0.25 * NUM_EXPERTS)
    p_self_mass = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-12)

    wt_counts = None
    wt_path = os.path.join(ROOT, "benchmarks", "results", "qwen4_piso_vs_wt_routing.npz")
    if os.path.exists(wt_path):
        wt_counts = np.load(wt_path)["wt_counts"]
    corrs_self_iso, logcorrs_self_iso = [], []
    amgms_self, amgms_iso = [], []
    corrs_self_wt, logcorrs_self_wt = [], []
    for L in range(NUM_LAYERS):
        corrs_self_iso.append(float(np.corrcoef(p_self[L], p_iso[L])[0, 1]))
        logcorrs_self_iso.append(float(np.corrcoef(np.log(p_self[L] + 1e-6), np.log(p_iso[L] + 1e-6))[0, 1]))
        for arr, dst in ((p_self[L], amgms_self), (p_iso[L], amgms_iso)):
            a = np.maximum(arr, 1e-6)
            dst.append(float(a.mean() / np.exp(np.log(a).mean())))
        if wt_counts is not None:
            wt_p = (wt_counts[L].astype(np.float64) + 0.25) / (wt_counts[L].sum() + 0.25 * NUM_EXPERTS)
            corrs_self_wt.append(float(np.corrcoef(p_self[L], wt_p)[0, 1]))
            logcorrs_self_wt.append(float(np.corrcoef(np.log(p_self[L] + 1e-6), np.log(wt_p + 1e-6))[0, 1]))

    summaries = {
        "self_vs_iso_pearson_mean": float(np.mean(corrs_self_iso)),
        "self_vs_iso_pearson_median": float(np.median(corrs_self_iso)),
        "self_vs_iso_log_pearson_mean": float(np.mean(logcorrs_self_iso)),
        "self_amgm_mean": float(np.mean(amgms_self)),
        "iso_amgm_mean": float(np.mean(amgms_iso)),
    }
    if corrs_self_wt:
        summaries.update({
            "self_vs_wt_pearson_mean": float(np.mean(corrs_self_wt)),
            "self_vs_wt_pearson_median": float(np.median(corrs_self_wt)),
            "self_vs_wt_log_pearson_mean": float(np.mean(logcorrs_self_wt)),
            "wt_amgm_mean": float(np.mean([
                float((np.maximum((wt_counts[L] + 0.25) / (wt_counts[L].sum() + 0.25 * NUM_EXPERTS), 1e-6).mean())
                      / math.exp(np.log(np.maximum((wt_counts[L] + 0.25) / (wt_counts[L].sum() + 0.25 * NUM_EXPERTS), 1e-6)).mean()))
                for L in range(NUM_LAYERS)
            ])),
        })
    # Water-filling ratios against p_self itself and against WT if available
    waterfill = {}
    for target_name, target in (("self", p_self), ("wt", None if wt_counts is None else
                                (wt_counts.astype(np.float64) + 0.25) / (wt_counts.sum(axis=1, keepdims=True) + 0.25 * NUM_EXPERTS))):
        if target is None:
            continue
        per_alpha = {}
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            vals = []
            for L in range(NUM_LAYERS):
                pt = np.maximum(target[L], 1e-6)
                ph = np.maximum(p_self[L], 1e-6) ** alpha
                gm = float(np.exp(np.log(ph).mean()))
                vals.append(float(gm * np.mean(pt / ph) / np.mean(pt)))
            per_alpha[str(alpha)] = {
                "mean_mse_ratio": float(np.mean(vals)),
                "median_mse_ratio": float(np.median(vals)),
                "db_gain": float(-10.0 * math.log10(float(np.mean(vals)))),
            }
        oracle_vals = []
        for L in range(NUM_LAYERS):
            pt = np.maximum(target[L], 1e-6)
            oracle_vals.append(float(np.exp(np.log(pt).mean()) / np.mean(pt)))
        per_alpha["oracle"] = {
            "mean_mse_ratio": float(np.mean(oracle_vals)),
            "db_gain": float(-10.0 * math.log10(float(np.mean(oracle_vals)))),
        }
        waterfill[target_name] = per_alpha

    np.savez(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_routing.npz"),
             p_self=p_self, counts=counts, mass=mass, p_iso=p_iso,
             token_ids=token_ids.numpy())
    out = {
        "tokens": int(token_ids.numel()),
        "sequences": int(token_ids.shape[0]),
        "sequence_len": int(token_ids.shape[1]),
        "generator": "deployed F2BP checkpoint runtime, synthetic prompts, temperature 0.9 top-p 0.95",
        "routing_model": "uncompressed BF16 trunk and routed experts",
        "summaries": summaries,
        "waterfill_mse_ratios": waterfill,
        "per_layer_self_vs_iso_pearson": [round(x, 4) for x in corrs_self_iso],
        "per_layer_self_vs_wt_pearson": [round(x, 4) for x in corrs_self_wt],
        "seconds": time.time() - t0,
    }
    json.dump(out, open(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_routing_audit.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()

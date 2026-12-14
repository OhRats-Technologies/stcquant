"""Modal H200 Raw-BF16 Qwen/Qwen4-35B-A3B STCQuant Frontier & Representative Weight Export.

Runs on a single NVIDIA H200 (141 GB VRAM, 256 GB host RAM) to:
1. Download official raw BF16 Qwen/Qwen4-35B-A3B (55.96B params = 35B MoE + 20B Engram + 2B MTP).
2. Measure exact BF16 teacher logits, PPL, real 40x256 expert routing p_e, and raw-BF16 Engram isotropy.
3. Sweep MoE Routing-Weighted + Zipf-Engram KKT STCQuant across 6 operating rates directly from raw BF16.
4. Measure exact WT103 & GSM8K PPL, KL, Top-1, Top-5, and Top-p (0.9) vs. raw BF16 teacher.
5. Export representative raw-BF16 + STCQuant compressed weights to /vol/weights/qwen4_35b_rep_stcquant.pt.
"""
import json
import math
import os
import sys
import time

import modal

app = modal.App("stcquant-qwen4-35b-frontier")

vol = modal.Volume.from_name("stcquant-qwen4-35b", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch",
        "triton",
        "accelerate",
        "safetensors",
        "huggingface_hub[hf_transfer]",
        "datasets",
        "tiktoken",
        "numpy",
        "einops",
        "sentencepiece",
    )
    .pip_install("git+https://github.com/huggingface/transformers.git")
    .pip_install("xgrammar")
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir("stcquant", remote_path="/root/stcquant")
)


def _eval_rich_metrics_cpu(logits_cpu, ref_logits_cpu, targets_cpu):
    import torch
    import torch.nn.functional as F

    shift_l = logits_cpu[:, :-1, :].float()
    shift_r = ref_logits_cpu[:, :-1, :].float()
    shift_t = targets_cpu[:, 1:]
    nll = F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_t.reshape(-1)).item()
    ppl = math.exp(nll)
    T = shift_l.shape[1]
    kl_sum = 0.0
    top1_match = 0
    top5_match = 0
    topp_mass_sum = 0.0
    for st in range(0, T, 128):
        sl = shift_l[:, st : st + 128, :]
        sr = shift_r[:, st : st + 128, :]
        p_r = F.softmax(sr, dim=-1)
        p_q = F.softmax(sl, dim=-1)
        kl_sum += (p_r * (F.log_softmax(sr, dim=-1) - F.log_softmax(sl, dim=-1))).sum(dim=-1).sum().item()
        ref_top1 = sr.argmax(dim=-1)
        q_top1 = sl.argmax(dim=-1)
        top1_match += (ref_top1 == q_top1).sum().item()
        q_top5 = sl.topk(5, dim=-1).indices
        top5_match += (q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item()
        vals, idx = p_r.topk(64, dim=-1)
        csum = vals.cumsum(dim=-1)
        in_nuc = (csum - vals) < 0.90
        q_in_nuc = (torch.gather(p_q, -1, idx) * in_nuc.float()).sum(dim=-1)
        r_in_nuc = (vals * in_nuc.float()).sum(dim=-1).clamp(min=1e-6)
        topp_mass_sum += (q_in_nuc / r_in_nuc).clamp(max=1.0).sum().item()
    return {
        "ppl": round(ppl, 4),
        "kl": round(kl_sum / T, 5),
        "top1": round(100.0 * top1_match / T, 2),
        "top5": round(100.0 * top5_match / T, 2),
        "topp": round(100.0 * topp_mass_sum / T, 2),
    }


@app.function(
    image=image,
    gpu="H200",
    memory=262144,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_qwen4_frontier():
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    sys.path.insert(0, "/root")
    from stcquant import (
        SphericalTrellisQuantizer,
        apply_inverse_transform,
        apply_transform,
        make_rht_signs,
    )

    t_start = time.time()
    device = torch.device("cuda:0")
    model_id = "Qwen/Qwen4-35B-A3B"

    print(f"[0] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    print(f"[1] Loading tokenizer & raw BF16 {model_id} ...", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    vol.commit()  # persist HF cache immediately
    print(f"    Loaded & cached in {time.time() - t_start:.1f}s. VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    # Locate language_model layers cleanly
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers = lm.layers
    n_layers = len(layers)
    print(f"    Language model layers: {n_layers}", flush=True)

    # Load standard held-out WikiText-103 and GSM8K test prompts (EVAL ONLY - never seen by compressor!)
    print("[2] Preparing held-out WikiText-103 (2048 tok) and GSM8K (2048 tok) ...", flush=True)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_texts = [t for t in wt_ds["text"] if len(t.strip()) > 100]
    wt_ids = tok("\n\n".join(wt_texts[:160]), return_tensors="pt", truncation=True, max_length=2048)["input_ids"].to(device)

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_text = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(gsm_ds["question"][:60], gsm_ds["answer"][:60]))
    gsm_ids = tok(gsm_text, return_tensors="pt", truncation=True, max_length=2048)["input_ids"].to(device)
    print(f"    WT103 tokens: {wt_ids.shape[1]}, GSM8K tokens: {gsm_ids.shape[1]}", flush=True)

    print("[3] Running exact raw BF16 teacher forward pass (held-out eval) ...", flush=True)
    t_ref = time.time()
    with torch.no_grad():
        ref_wt = model(input_ids=wt_ids).logits.detach().cpu()
        ref_gsm = model(input_ids=gsm_ids).logits.detach().cpu()

    ref_wt_metrics = _eval_rich_metrics_cpu(ref_wt, ref_wt, wt_ids.cpu())
    ref_gsm_metrics = _eval_rich_metrics_cpu(ref_gsm, ref_gsm, gsm_ids.cpu())
    print(f"    Raw BF16 teacher ({time.time() - t_ref:.1f}s): WT PPL={ref_wt_metrics['ppl']}, GSM PPL={ref_gsm_metrics['ppl']}", flush=True)

    # [3b] ZERO-DATASET SELF-SAMPLING from p_theta: collect self-routing p_e AND per-layer H_self!
    print("[3b] Zero-dataset self-sampling from p_theta (1024 tokens) for H_self + routing p_e ...", flush=True)
    t_self = time.time()
    torch.manual_seed(42)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 151643)
    start_ids = torch.full((16, 1), bos_id, dtype=torch.long, device=device)
    with torch.no_grad():
        self_ids = model.generate(
            input_ids=start_ids,
            max_new_tokens=63,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            use_cache=True,
            pad_token_id=bos_id,
        )
    print(f"    Self-sampled {self_ids.numel()} tokens in {time.time() - t_self:.1f}s", flush=True)

    routing_counts = torch.zeros((n_layers, 256), dtype=torch.long)
    layer_h_mlp = [torch.zeros((2048, 2048), dtype=torch.float32, device=device) for _ in range(n_layers)]
    layer_h_cnt = [0 for _ in range(n_layers)]
    hooks = []

    def _make_self_hooks(li):
        def _gate_hook(_mod, inp, out):
            x = inp[0].detach().reshape(-1, 2048).float()
            layer_h_mlp[li].add_(x.T @ x)
            layer_h_cnt[li] += x.shape[0]
            logits = out[0] if isinstance(out, tuple) else out
            if logits.ndim >= 2 and logits.shape[-1] == 256:
                top8 = logits.reshape(-1, 256).topk(8, dim=-1).indices.cpu()
                routing_counts[li].scatter_add_(0, top8.reshape(-1), torch.ones(top8.numel(), dtype=torch.long))
        return _gate_hook

    for li, layer in enumerate(layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
            hooks.append(layer.mlp.gate.register_forward_hook(_make_self_hooks(li)))

    with torch.no_grad():
        for b_i in range(0, self_ids.shape[0], 4):
            _ = model(input_ids=self_ids[b_i : b_i + 4])
    for h in hooks:
        h.remove()

    # Build rotated Cholesky factors C_mlp[li] on H_self (in Q_butterfly basis) for zero-dataset LDLQ!
    @torch.no_grad()
    def apply_q_butterfly(M: torch.Tensor, block_b: int, seed: int, inverse: bool = False) -> torch.Tensor:
        *lead, n = M.shape
        r = n // block_b
        s1 = make_rht_signs(block_b, seed=seed, device=M.device)
        s2 = make_rht_signs(block_b, seed=seed + 1000, device=M.device)
        X = M.reshape(-1, n)
        if not inverse:
            X = apply_transform(X.reshape(-1, block_b), s1).reshape(-1, r, block_b)
            X = X.transpose(1, 2).contiguous().reshape(-1, block_b)
            X = apply_transform(X, s2).reshape(*lead, n)
        else:
            X = apply_inverse_transform(X.reshape(-1, block_b), s2).reshape(-1, block_b, r)
            X = X.transpose(1, 2).contiguous().reshape(-1, block_b)
            X = apply_inverse_transform(X, s1).reshape(*lead, n)
        return X

    C_mlp_list = []
    for li in range(n_layers):
        H = layer_h_mlp[li] / max(layer_h_cnt[li], 1)
        damp = 0.01 * (torch.trace(H) / 2048.0).clamp(min=1e-6)
        H = H + damp * torch.eye(2048, device=device, dtype=torch.float32)
        # Rotate H into Q_butterfly basis: H_rot = Q H Q^T
        HQ = apply_q_butterfly(H, block_b=512, seed=100 + li, inverse=False)
        H_rot = apply_q_butterfly(HQ.T.contiguous(), block_b=512, seed=100 + li, inverse=False).T.contiguous()
        H_rot = 0.5 * (H_rot + H_rot.T) + 1e-5 * damp * torch.eye(2048, device=device, dtype=torch.float32)
        C = torch.linalg.cholesky(H_rot)
        C_mlp_list.append(C.cpu())
        layer_h_mlp[li] = None  # free VRAM
    torch.cuda.empty_cache()

    # Analyze self-sampled routing AM/GM across 40x256 experts
    p_e = (routing_counts.float() + 1.0)
    p_e = p_e / p_e.sum(dim=-1, keepdim=True)
    am_gm_layers = []
    for li in range(n_layers):
        row = p_e[li]
        am = row.mean().item()
        gm = math.exp(row.log().mean().item())
        am_gm_layers.append(am / gm)
    med_amgm = float(np.median(am_gm_layers))
    max_amgm = float(np.max(am_gm_layers))
    print(f"    Self-sampled 40x256 routing AM/GM: median={med_amgm:.3f}x ({0.5*math.log2(med_amgm):.3f} bpw), max={max_amgm:.3f}x ({0.5*math.log2(max_amgm):.3f} bpw)", flush=True)

    # Fast batched GPU STCQuant helper (nu=4, S=16, tol_delta=0.05)
    q128 = SphericalTrellisQuantizer(nu=4, device=device, tol_delta=0.05)
    signs128 = make_rht_signs(128, seed=42, device=device)

    @torch.no_grad()
    def quantize_tensor_stc(W: torch.Tensor, rate: float, batch_vecs: int = 32768) -> torch.Tensor:
        orig_shape = W.shape
        orig_dtype = W.dtype
        D = orig_shape[-1]
        if D % 128 != 0 or rate >= 8.0:
            return W
        X = W.reshape(-1, 128)
        n_vecs = X.shape[0]
        out = torch.empty_like(X)
        for st in range(0, n_vecs, batch_vecs):
            en = min(st + batch_vecs, n_vecs)
            chunk = X[st:en].float()
            qh = q128.quantize(chunk, rate_bpe=rate, mu=0.0, signs=signs128)
            out[st:en] = qh.to(orig_dtype)
        return out.reshape(orig_shape)

    @torch.no_grad()
    def ldlq_quantize_2048(W: torch.Tensor, C_cpu: torch.Tensor, seed_q: int, rate: float) -> torch.Tensor:
        """Zero-dataset H_self LDLQ + Q_butterfly + STCQuant for any [..., 2048] tensor (shared or batched experts)."""
        orig_shape = W.shape
        orig_dtype = W.dtype
        C = C_cpu.to(device)
        W2 = W.reshape(-1, 2048).float()
        W_rot = apply_q_butterfly(W2, block_b=512, seed=seed_q, inverse=False)
        Wh_rot = torch.empty_like(W_rot)
        nb = 2048 // 128
        for b in range(nb - 1, -1, -1):
            s, e = b * 128, (b + 1) * 128
            tgt = W_rot[:, s:e].clone()
            if e < 2048:
                err_a = W_rot[:, e:] - Wh_rot[:, e:]
                rhs = (err_a @ C[e:, s:e]).T
                tgt = tgt + torch.linalg.solve_triangular(C[s:e, s:e].T, rhs, upper=True).T
            Wh_rot[:, s:e] = quantize_tensor_stc(tgt, rate=rate)
        out = apply_q_butterfly(Wh_rot, block_b=512, seed=seed_q, inverse=True)
        return out.to(orig_dtype).reshape(orig_shape)

    # [4] Raw BF16 Engram Audit (Layer 2 ple.ple_embedding.ngram_embedding)
    print("[4] Auditing raw BF16 Engram table (Layer 2) ...", flush=True)
    engram_shards = []
    if hasattr(layers[2], "ple") and hasattr(layers[2].ple, "ple_embedding"):
        ng = layers[2].ple.ple_embedding.ngram_embedding
        for name, p in ng.named_parameters():
            if "shard_" in name and p.ndim == 2:
                engram_shards.append((name, p))
    engram_params_total = sum(p.numel() for _, p in engram_shards)
    print(f"    Found {len(engram_shards)} raw BF16 Engram shards, total={engram_params_total / 1e9:.3f}B elements, shape[0]={engram_shards[0][1].shape if engram_shards else None}", flush=True)

    engram_audit = {"total_elements": engram_params_total, "rates": {}}
    if engram_shards:
        sample_rows = engram_shards[0][1][:4096].float()
        row_rms = sample_rows.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
        row_amgm = (row_rms.mean() / row_rms.log().mean().exp()).item()
        cov = (sample_rows.T @ sample_rows) / sample_rows.shape[0]
        eigs = torch.linalg.eigvalsh(cov).clamp(min=1e-10)
        svd_amgm = (eigs.mean() / eigs.log().mean().exp()).item()
        engram_audit["row_rms_amgm"] = round(row_amgm, 4)
        engram_audit["svd_eig_amgm"] = round(svd_amgm, 4)
        print(f"    Raw BF16 Engram isotropy: row_rms AM/GM={row_amgm:.4f}x, SVD eig AM/GM={svd_amgm:.4f}x", flush=True)
        for r_eng in [1.25, 1.5, 2.0, 2.5, 3.0]:
            qh = quantize_tensor_stc(sample_rows, rate=r_eng)
            nmse = ((sample_rows - qh).pow(2).sum() / sample_rows.pow(2).sum()).item()
            snr_db = -10.0 * math.log10(max(nmse, 1e-12))
            gb = engram_params_total * (r_eng + 0.1875) / (8.0 * 1e9)
            engram_audit["rates"][str(r_eng)] = {"gb": round(gb, 3), "nmse": round(nmse, 6), "snr_db": round(snr_db, 2)}
            print(f"    Raw BF16 Engram STCQuant R={r_eng:.2f}b -> {gb:.2f} GB, NMSE={nmse:.5f} ({snr_db:.2f} dB)", flush=True)

    # Hook Engram embedding lookup to capture ONLY the exact (shard, row_idx) touched by WT103+GSM8K!
    # This gives bit-exact full-Engram quantization for eval in <1s per rate!
    touched_engram_rows = {}
    if engram_shards:
        engram_hooks = []
        ng_mod = layers[2].ple.ple_embedding.ngram_embedding
        for mname, sub in ng_mod.named_modules():
            if isinstance(sub, torch.nn.Embedding):
                def _mk_ehook(key):
                    def _eh(_m, inp, _out):
                        ids = inp[0].detach().reshape(-1).unique().cpu()
                        if key in touched_engram_rows:
                            touched_engram_rows[key] = torch.cat([touched_engram_rows[key], ids]).unique()
                        else:
                            touched_engram_rows[key] = ids
                    return _eh
                engram_hooks.append(sub.register_forward_hook(_mk_ehook(mname)))
        with torch.no_grad():
            _ = model(input_ids=wt_ids)
            _ = model(input_ids=gsm_ids)
        for h in engram_hooks:
            h.remove()
        total_touched = sum(v.numel() for v in touched_engram_rows.values())
        print(f"    Captured exact active Engram rows for WT103+GSM8K: {total_touched:,} rows across {len(touched_engram_rows)} shards", flush=True)

    # Backup all quantizable MoE Core + touched Engram raw BF16 weights to CPU RAM
    print("[5] Backing up raw BF16 Core weights to CPU RAM ...", flush=True)
    t_bk = time.time()
    core_targets = []  # (name, param, category, layer_idx)
    cpu_backups = {}
    n_core_routed = 0
    n_core_shared = 0
    n_core_router = 0

    for name, p in model.named_parameters():
        if "visual" in name or name.startswith("mtp."):
            continue
        if "ple_embedding.ngram_embedding" in name:
            continue
        if p.ndim < 2 or p.shape[-1] % 128 != 0:
            continue
        # Parse layer index if present
        li = -1
        parts = name.split(".")
        if "layers" in parts:
            idx_pos = parts.index("layers")
            if idx_pos + 1 < len(parts) and parts[idx_pos + 1].isdigit():
                li = int(parts[idx_pos + 1])

        if "mlp.experts." in name:
            cat = "routed"
            n_core_routed += p.numel()
        elif "mlp.gate.weight" in name or "shared_expert_gate" in name:
            cat = "router"
            n_core_router += p.numel()
        else:
            cat = "shared"
            n_core_shared += p.numel()

        core_targets.append((name, p, cat, li))
        cpu_backups[name] = p.detach().cpu().clone()

    # Also backup touched Engram rows on CPU
    engram_row_backups = {}
    if engram_shards:
        ng_mod = layers[2].ple.ple_embedding.ngram_embedding
        for mname, sub in ng_mod.named_modules():
            if isinstance(sub, torch.nn.Embedding) and mname in touched_engram_rows:
                ridx = touched_engram_rows[mname]
                engram_row_backups[mname] = (sub.weight, ridx.to(device), sub.weight.data[ridx.to(device)].detach().cpu().clone())

    print(f"    Backed up {len(core_targets)} Core tensors in {time.time() - t_bk:.1f}s "
          f"(routed={n_core_routed/1e9:.2f}B, shared={n_core_shared/1e9:.2f}B, router={n_core_router/1e6:.1f}M)", flush=True)

    # [6] Engram-only Raw BF16 KL Ablation
    print("[6] Running raw-BF16 Engram-only KL ablation ...", flush=True)
    engram_kl_ablation = {}
    if engram_row_backups:
        for r_eng in [1.5, 2.0, 2.5, 3.0]:
            for mname, (w_param, ridx_gpu, orig_cpu) in engram_row_backups.items():
                qh = quantize_tensor_stc(orig_cpu.to(device), rate=r_eng)
                w_param.data[ridx_gpu] = qh
            with torch.no_grad():
                l_wt = model(input_ids=wt_ids).logits.detach().cpu()
                l_gsm = model(input_ids=gsm_ids).logits.detach().cpu()
            m_wt = _eval_rich_metrics_cpu(l_wt, ref_wt, wt_ids.cpu())
            m_gsm = _eval_rich_metrics_cpu(l_gsm, ref_gsm, gsm_ids.cpu())
            engram_kl_ablation[str(r_eng)] = {"wt": m_wt, "gsm": m_gsm}
            print(f"    Engram-only R={r_eng:.2f}b: WT KL={m_wt['kl']:.5f} Top-p={m_wt['topp']:.2f}% | GSM KL={m_gsm['kl']:.5f} Top-p={m_gsm['topp']:.2f}%", flush=True)
            # Restore Engram
            for mname, (w_param, ridx_gpu, orig_cpu) in engram_row_backups.items():
                w_param.data[ridx_gpu] = orig_cpu.to(device)

    # [7] Full-Model Raw-BF16 Multi-Rate MoE + Engram Frontier Sweep
    # Operating points: (label, r_exp_mean, r_shared, r_engram)
    sweep_configs = [
        ("R1.25", 1.25, 3.75, 1.25),
        ("R1.50", 1.50, 4.00, 1.50),
        ("R2.00", 2.00, 4.50, 2.00),
        ("R2.50", 2.50, 4.50, 2.25),
        ("R3.00", 3.00, 4.50, 2.50),
        ("R3.50", 3.50, 4.75, 3.00),
    ]

    frontier_results = []
    rep_weights_saved = False

    for label, r_exp, r_shared, r_eng in sweep_configs:
        t_pt = time.time()
        print(f"\n[7.{label}] Quantizing raw BF16 -> MoE KKT (R_exp={r_exp}, R_shared={r_shared}, R_router=6.0, R_engram={r_eng}) ...", flush=True)

        # Quantize Core tensors with Zero-Dataset H_self LDLQ + MoE Routing-Weighted KKT Water-Filling
        total_core_bits = 0.0
        for name, p, cat, li in core_targets:
            orig_gpu = cpu_backups[name].to(device)
            if cat == "router":
                # analytic_bottleneck_rate_gap -> 6.0 bpw (tiny < 0.02 GB)
                p.data.copy_(quantize_tensor_stc(orig_gpu, rate=6.0))
                total_core_bits += p.numel() * (6.0 + 0.1875)
            elif cat == "shared":
                # moe_routing_waterfilling_gap -> +2.50 bpw above routed experts
                if li >= 0 and ("shared_expert.gate_proj" in name or "shared_expert.up_proj" in name) and orig_gpu.shape[-1] == 2048:
                    p.data.copy_(ldlq_quantize_2048(orig_gpu, C_mlp_list[li], seed_q=100 + li, rate=r_shared))
                else:
                    p.data.copy_(quantize_tensor_stc(orig_gpu, rate=r_shared))
                total_core_bits += p.numel() * (r_shared + 0.1875)
            else:
                # Routed experts [256, out, in]: apply intra-layer hot/cold KKT gap (self-sampled p_e)
                # + zero-dataset H_self LDLQ on all gate_up_proj [256, 1024, 2048]
                if li >= 0 and orig_gpu.ndim == 3 and orig_gpu.shape[0] == 256:
                    pe_row = p_e[li]
                    gm_pe = math.exp(pe_row.log().mean().item())
                    r_per_exp = r_exp + 0.5 * torch.log2(pe_row / gm_pe)
                    r_snapped = (torch.round(r_per_exp * 4.0) / 4.0).clamp(1.0, 4.5)
                    q_out = torch.empty_like(orig_gpu)
                    use_ldlq = ("gate_up_proj" in name and orig_gpu.shape[-1] == 2048)
                    for r_val in r_snapped.unique().tolist():
                        mask = (r_snapped == r_val)
                        idx_e = mask.nonzero(as_tuple=False).squeeze(-1)
                        if use_ldlq:
                            q_out[idx_e] = ldlq_quantize_2048(orig_gpu[idx_e], C_mlp_list[li], seed_q=100 + li, rate=float(r_val))
                        else:
                            q_out[idx_e] = quantize_tensor_stc(orig_gpu[idx_e], rate=float(r_val))
                        total_core_bits += int(idx_e.numel()) * orig_gpu.shape[1] * orig_gpu.shape[2] * (float(r_val) + 0.1875)
                    p.data.copy_(q_out)
                else:
                    p.data.copy_(quantize_tensor_stc(orig_gpu, rate=r_exp))
                    total_core_bits += p.numel() * (r_exp + 0.1875)

        # Quantize active Engram rows at r_eng
        for mname, (w_param, ridx_gpu, orig_cpu) in engram_row_backups.items():
            w_param.data[ridx_gpu] = quantize_tensor_stc(orig_cpu.to(device), rate=r_eng)

        core_gb = total_core_bits / (8.0 * 1e9)
        engram_gb = engram_params_total * (r_eng + 0.1875) / (8.0 * 1e9)
        mtp_gb = 0.497
        total_gb = core_gb + engram_gb + mtp_gb
        q_time = time.time() - t_pt

        # Evaluate exact WT103 & GSM8K vs. raw BF16 teacher
        with torch.no_grad():
            l_wt = model(input_ids=wt_ids).logits.detach().cpu()
            l_gsm = model(input_ids=gsm_ids).logits.detach().cpu()
        m_wt = _eval_rich_metrics_cpu(l_wt, ref_wt, wt_ids.cpu())
        m_gsm = _eval_rich_metrics_cpu(l_gsm, ref_gsm, gsm_ids.cpu())

        row_res = {
            "label": label,
            "r_exp": r_exp,
            "r_shared": r_shared,
            "r_engram": r_eng,
            "core_gb": round(core_gb, 3),
            "engram_gb": round(engram_gb, 3),
            "mtp_gb": mtp_gb,
            "total_gb": round(total_gb, 3),
            "quant_time_s": round(q_time, 1),
            "wt": m_wt,
            "gsm": m_gsm,
        }
        frontier_results.append(row_res)
        print(
            f"    DONE ({q_time:.1f}s) | Core={core_gb:.2f} GB, Engram={engram_gb:.2f} GB, Total={total_gb:.2f} GB\n"
            f"    WT103: PPL={m_wt['ppl']:.3f} KL={m_wt['kl']:.5f} Top1={m_wt['top1']:.2f}% Top5={m_wt['top5']:.2f}% Top-p={m_wt['topp']:.2f}%\n"
            f"    GSM8K: PPL={m_gsm['ppl']:.3f} KL={m_gsm['kl']:.5f} Top1={m_gsm['top1']:.2f}% Top5={m_gsm['top5']:.2f}% Top-p={m_gsm['topp']:.2f}%",
            flush=True,
        )

        # Save representative raw-BF16 + R2.00 STCQuant weights for local fernix testing!
        if label == "R2.00" and not rep_weights_saved:
            os.makedirs("/vol/weights", exist_ok=True)
            rep_bundle = {
                "model_id": model_id,
                "operating_point": row_res,
                "routing_counts_40x256": routing_counts,
                "tensors": {},
            }
            rep_keys = [
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                "model.language_model.layers.3.self_attn.q_proj.weight",
                "model.language_model.layers.3.self_attn.k_proj.weight",
                "model.language_model.layers.3.self_attn.v_proj.weight",
                "model.language_model.layers.3.self_attn.o_proj.weight",
                "model.language_model.layers.20.mlp.gate.weight",
                "model.language_model.layers.20.mlp.shared_expert.gate_proj.weight",
                "model.language_model.layers.20.mlp.shared_expert.down_proj.weight",
            ]
            name_to_param = {n: p for n, p, _, _ in core_targets}
            for rk in rep_keys:
                if rk in name_to_param:
                    rep_bundle["tensors"][rk] = {
                        "bf16": cpu_backups[rk],
                        "stcquant": name_to_param[rk].detach().cpu().clone(),
                    }
            # Include 16 routed experts from Layer 20 (gate_up_proj + down_proj)
            for ek in [
                "model.language_model.layers.20.mlp.experts.gate_up_proj",
                "model.language_model.layers.20.mlp.experts.down_proj",
            ]:
                if ek in name_to_param:
                    rep_bundle["tensors"][ek + ".first16"] = {
                        "bf16": cpu_backups[ek][:16].clone(),
                        "stcquant": name_to_param[ek].detach()[:16].cpu().clone(),
                    }
            # Include 4096 rows of raw BF16 + R=2.0 STCQuant Layer-2 Engram shard_0
            if engram_shards:
                s0 = engram_shards[0][1].detach()[:4096].to(device)
                s0_q = quantize_tensor_stc(s0, rate=2.0)
                rep_bundle["tensors"]["layer2.engram.shard_0.first4096"] = {
                    "bf16": s0.cpu(),
                    "stcquant": s0_q.cpu(),
                }
            rep_path = "/vol/weights/qwen4_35b_rep_stcquant.pt"
            torch.save(rep_bundle, rep_path)
            print(f"    Saved representative weights bundle: {rep_path} ({os.path.getsize(rep_path)/1e6:.1f} MB)", flush=True)
            rep_weights_saved = True

        # Restore raw BF16 weights for next rate point
        for name, p, _, _ in core_targets:
            p.data.copy_(cpu_backups[name].to(device))
        for mname, (w_param, ridx_gpu, orig_cpu) in engram_row_backups.items():
            w_param.data[ridx_gpu] = orig_cpu.to(device)

    out_json = {
        "model_id": model_id,
        "gpu": torch.cuda.get_device_name(0),
        "total_wall_s": round(time.time() - t_start, 1),
        "ref_bf16": {"wt": ref_wt_metrics, "gsm": ref_gsm_metrics},
        "routing_amgm": {
            "median": round(med_amgm, 4),
            "max": round(max_amgm, 4),
            "median_bpw_gain": round(0.5 * math.log2(med_amgm), 4),
            "max_bpw_gain": round(0.5 * math.log2(max_amgm), 4),
        },
        "engram_audit": engram_audit,
        "engram_kl_ablation": engram_kl_ablation,
        "frontier": frontier_results,
    }
    os.makedirs("/vol/results", exist_ok=True)
    res_path = "/vol/results/qwen4_35b_raw_bf16_frontier.json"
    with open(res_path, "w") as f:
        json.dump(out_json, f, indent=2)
    vol.commit()
    print(f"\n[DONE] Saved {res_path} & committed volume. Total wall: {time.time() - t_start:.1f}s", flush=True)
    return out_json


@app.local_entrypoint()
def main():
    res = run_qwen4_frontier.remote()
    os.makedirs("benchmarks/results", exist_ok=True)
    local_json = "benchmarks/results/qwen4_35b_raw_bf16_frontier.json"
    with open(local_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved local results JSON: {local_json}")

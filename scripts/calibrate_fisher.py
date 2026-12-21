#!/usr/bin/env python3
"""Exact unbiased per-tensor true Fisher trace calibration for Water allocation.

Computes for every quantizable 2D linear tensor g:
    tr(F_g) = E_{x, y ~ p(.|x)} [ ||d log p(y|x) / dW_g||_F^2 ]
using the zero-mean score-function identity:
    E[ ||sum_{t=1}^T d log p(y_t|x_{<=t}) / dW_g||_F^2 ] / T = tr(F_g)
when y_t ~ p(.|x_{<=t}) are sampled from the model's own predictive distribution.

Stores `sens[name] = tr(F_g) * (||W_g||_F^2 / N_g^2)` in `water_fisher.json` so that
`water/size_math.py::solve_water_allocation` computes:
    E_g = sens[name] * N_g = tr(F_g) * (||W_g||_F^2 / N_g)
    kl_pred = 0.5 * sum_g E_g * RATE_MSE[r_g]
which is the exact second-order expected KL(p || q) in nats under isotropic RHT
quantization noise (`Water/Codec/Preconditioning.lean`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PARQUET = (
    "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)


def load_calibration_sequences(
    tokenizer,
    parquet_path: str,
    n_seqs: int,
    seq_len: int,
) -> List[torch.Tensor]:
    table = pq.read_table(parquet_path)
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
    # Strictly use first half for calibration; second half is reserved for held-out eval
    cal_texts = texts[: len(texts) // 2]
    joined = "\n\n".join(cal_texts)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    seqs: List[torch.Tensor] = []
    for i in range(n_seqs):
        start = i * seq_len
        if start + seq_len + 1 > len(ids):
            break
        seqs.append(torch.tensor(ids[start : start + seq_len], dtype=torch.long))
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--n-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--mc-draws", type=int, default=2, help="Monte Carlo y~p draws per sequence")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    seqs = load_calibration_sequences(tok, args.parquet, args.n_seqs, args.seq_len)
    if not seqs:
        raise RuntimeError("No calibration sequences extracted")
    print(f"[fisher] Loaded {len(seqs)} cal sequences x {args.seq_len} tok (mc_draws={args.mc_draws})")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    model.gradient_checkpointing_enable()

    # Identify all 2D quantizable linear parameters (excluding embed_tokens / lm_head)
    target_params: Dict[str, torch.nn.Parameter] = {}
    for name, p in model.named_parameters():
        p.requires_grad_(False)
        if p.ndim == 2 and name.endswith(".weight") and min(p.shape) >= 128:
            low = name.lower()
            if "embed_tokens" in low or "lm_head" in low:
                continue
            p.requires_grad_(True)
            target_params[name] = p

    print(f"[fisher] Tracking {len(target_params)} linear weight tensors")
    tr_f_accum: Dict[str, float] = {name: 0.0 for name in target_params}
    n_samples = 0

    for s_idx, seq in enumerate(seqs):
        inp = seq.unsqueeze(0).to(dev)
        T = inp.shape[1] - 1
        for d_idx in range(args.mc_draws):
            model.zero_grad(set_to_none=True)
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[:, :-1, :].float()  # (1, T, V)
            # Sample y_t ~ p(. | x_{<=t}) detached from graph for true Fisher
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                y_samp = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(1, T)
            log_probs = F.log_softmax(logits, dim=-1)
            nll_sum = -log_probs.gather(-1, y_samp.unsqueeze(-1)).squeeze(-1).sum()
            nll_sum.backward()

            # E[||grad(sum_t -log p(y_t))||_F^2] / T = tr(F_g)
            for name, p in target_params.items():
                if p.grad is not None:
                    tr_f_accum[name] += float(p.grad.float().pow(2).sum().item()) / float(T)
            n_samples += 1

        if (s_idx + 1) % 4 == 0 or (s_idx + 1) == len(seqs):
            print(f"[fisher] seq {s_idx + 1}/{len(seqs)} done ({time.time() - t0:.1f}s)")

    # Convert tr(F_g) -> sens[name] = tr(F_g) * (||W_g||_F^2 / N_g^2)
    # so that sens[name] * N_g = tr(F_g) * (||W_g||_F^2 / N_g) = E_g (nats / unit MSE)
    sens: Dict[str, float] = {}
    total_energy = 0.0
    for name, p in target_params.items():
        tr_f = tr_f_accum[name] / float(n_samples)
        w_frob2 = float(p.detach().float().pow(2).sum().item())
        numel = float(p.numel())
        e_g = tr_f * (w_frob2 / numel)
        sens[name] = e_g / numel
        total_energy += e_g

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2)

    print(
        f"[fisher] Saved {len(sens)} sensitivities to {args.out_json} in {time.time() - t0:.1f}s "
        f"(total_E={total_energy:.4f} nats/MSE -> est KL@3b={0.5 * total_energy * 0.02427:.4f}, "
        f"KL@4b={0.5 * total_energy * 0.00760:.4f})"
    )


if __name__ == "__main__":
    main()

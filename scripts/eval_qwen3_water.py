#!/usr/bin/env python3
"""End-to-end held-out KLD, Top-1/Top-5, exact bytes, and CUDA-graphed decode benchmark for Qwen3-4B.

Evaluates a list of packed Water checkpoints against the exact BF16 reference on the
strictly held-out second half of WikiText-2, and compares every measured metric against
`water/size_math.py`, `water/rd_math.py`, and `water_server/hardware.py` predictions.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Any, Dict, List

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from water.qwen3_runner import Qwen3WaterRunner
from water.rd_math import RATE_MSE
from water.size_math import scan_model_tensor_specs, solve_water_allocation
from water_server.hardware import estimate_quant_preflight, get_hardware_snapshot
from water_server.types import QuantJobConfig

DEFAULT_PARQUET = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)


def load_heldout_sequences(
    tokenizer,
    parquet_path: str,
    n_seqs: int,
    seq_len: int,
) -> List[torch.Tensor]:
    table = pq.read_table(parquet_path)
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
    # Strictly second half (disjoint from calibration split)
    eval_texts = texts[len(texts) // 2 :]
    joined = "\n\n".join(eval_texts)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    seqs: List[torch.Tensor] = []
    for i in range(n_seqs):
        start = i * seq_len
        if start + seq_len + 1 > len(ids):
            break
        seqs.append(torch.tensor(ids[start : start + seq_len], dtype=torch.long))
    return seqs


def _dir_safetensors_gib(path: str) -> float:
    total = 0
    for name in os.listdir(path):
        if name.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(path, name))
    return total / float(1024 ** 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--fisher-json", required=True)
    ap.add_argument("--packed-dirs", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--decode-steps", type=int, default=128)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.bf16_dir, trust_remote_code=True)
    seqs = load_heldout_sequences(tok, args.parquet, args.n_seqs, args.seq_len)
    print(f"[eval] Loaded {len(seqs)} held-out sequences x {args.seq_len} tok")

    with open(args.fisher_json, "r", encoding="utf-8") as f:
        fisher_sens = json.load(f)

    # 1. Run BF16 reference: cache exact reference log_probs / probs + benchmark decode
    print("[eval] Loading BF16 reference...")
    bf16_runner = Qwen3WaterRunner(args.bf16_dir, max_seq_len=2048)
    bf16_tok_s, bf16_ms = bf16_runner.benchmark_decode(n_steps=args.decode_steps)
    print(f"[eval] BF16 CUDA-graphed decode: {bf16_tok_s:.1f} tok/s ({bf16_ms:.2f} ms/tok)")

    ref_log_probs: List[torch.Tensor] = []
    ref_top1: List[torch.Tensor] = []
    ref_nll_sum = 0.0
    ref_n_tok = 0
    for seq in seqs:
        inp = seq.unsqueeze(0)
        logits = bf16_runner.forward_logits(inp)[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = seq[1:].to(lp.device).unsqueeze(0)
        ref_nll_sum += float(F.nll_loss(lp.view(-1, lp.shape[-1]), targets.view(-1), reduction="sum").item())
        ref_n_tok += targets.numel()
        ref_log_probs.append(lp.cpu())
        ref_top1.append(logits.argmax(dim=-1).cpu())
    bf16_ppl = math.exp(ref_nll_sum / ref_n_tok)
    print(f"[eval] BF16 held-out PPL: {bf16_ppl:.3f} ({ref_n_tok} tokens)")

    del bf16_runner
    gc.collect()
    torch.cuda.empty_cache()

    hw = get_hardware_snapshot()
    results: Dict[str, Any] = {
        "model": "Qwen3-4B",
        "n_eval_tokens": ref_n_tok,
        "bf16": {
            "ppl": round(bf16_ppl, 4),
            "tok_s": round(bf16_tok_s, 2),
            "ms_per_tok": round(bf16_ms, 3),
        },
        "packs": [],
    }

    # 2. Evaluate each packed checkpoint
    for pdir in args.packed_dirs:
        name = os.path.basename(pdir.rstrip("/"))
        man_path = os.path.join(pdir, "trellis2d_manifest.json")
        if not os.path.isfile(man_path):
            print(f"[eval] Skipping {name}: no trellis2d_manifest.json")
            continue
        with open(man_path, "r", encoding="utf-8") as f:
            man = json.load(f)

        # Compute exact Fisher-calibrated KL prediction for the actual rates in manifest
        q_entries = man.get("quantized", {})
        spec_numels = {t_name: math.prod(t_shape) for t_name, t_shape, _dt in scan_model_tensor_specs(args.bf16_dir)}

        pred_kl = 0.0
        for tname, info in q_entries.items():
            r = float(info["rate"])
            numel = spec_numels.get(tname, 0)
            if tname in fisher_sens and numel > 0:
                pred_kl += 0.5 * (float(fisher_sens[tname]) * numel) * RATE_MSE[r]

        # Also get preflight speed prediction
        avg_dense_r = float(man.get("avg_bpw", 3.0))
        actual_disk_gib = _dir_safetensors_gib(pdir)
        cfg = QuantJobConfig(
            source_path=args.bf16_dir,
            output_name=name,
            dense_rate=avg_dense_r,
            moe_rate=3.0,
            mode="fast_decode",
            max_threads=8,
            max_ram_gb=16.0,
            gpu_offload=True,
            target_gib=actual_disk_gib,
        )
        pf = estimate_quant_preflight(cfg, 7.49, hw)

        print(f"\n[eval] Loading {name} (disk={actual_disk_gib:.3f} GiB, pred_kl={pred_kl:.4f}, pred_tok_s={pf.est_tok_s:.1f})...")
        runner = Qwen3WaterRunner(pdir, max_seq_len=2048)
        tok_s, ms_tok = runner.benchmark_decode(n_steps=args.decode_steps)

        kl_sum = 0.0
        nll_sum = 0.0
        top1_hits = 0
        top5_hits = 0
        for s_idx, seq in enumerate(seqs):
            inp = seq.unsqueeze(0)
            logits = runner.forward_logits(inp)[:, :-1, :].float()
            lp_q = F.log_softmax(logits, dim=-1)
            lp_p = ref_log_probs[s_idx].to(lp_q.device)
            p_p = lp_p.exp()
            # KL(p || q) = sum p * (log p - log q)
            kl_sum += float((p_p * (lp_p - lp_q)).sum().item())
            targets = seq[1:].to(lp_q.device).unsqueeze(0)
            nll_sum += float(F.nll_loss(lp_q.view(-1, lp_q.shape[-1]), targets.view(-1), reduction="sum").item())

            r_t1 = ref_top1[s_idx].to(lp_q.device)
            q_t1 = logits.argmax(dim=-1)
            top1_hits += int((q_t1 == r_t1).sum().item())
            q_t5 = logits.topk(5, dim=-1).indices
            top5_hits += int((q_t5 == r_t1.unsqueeze(-1)).any(dim=-1).sum().item())

        kl_meas = kl_sum / ref_n_tok
        ppl_meas = math.exp(nll_sum / ref_n_tok)
        top1_pct = 100.0 * top1_hits / ref_n_tok
        top5_pct = 100.0 * top5_hits / ref_n_tok
        pinsker_lb = max(0.0, 1.0 - math.sqrt(kl_meas / 2.0)) * 100.0

        row = {
            "name": name,
            "avg_dense_bpw": round(avg_dense_r, 3),
            "disk_gib": round(actual_disk_gib, 4),
            "pred_kl_nats": round(pred_kl, 5),
            "meas_kl_nats": round(kl_meas, 5),
            "kl_ratio_meas_over_pred": round(kl_meas / max(pred_kl, 1e-9), 3),
            "ppl": round(ppl_meas, 4),
            "top1_pct": round(top1_pct, 2),
            "top5_pct": round(top5_pct, 2),
            "pinsker_top1_lb_pct": round(pinsker_lb, 2),
            "pred_tok_s": round(pf.est_tok_s, 1),
            "meas_tok_s": round(tok_s, 1),
            "speedup_vs_bf16": round(tok_s / bf16_tok_s, 2),
            "ms_per_tok": round(ms_tok, 3),
        }
        results["packs"].append(row)
        print(
            f"[eval] {name}: KL meas={kl_meas:.4f} vs pred={pred_kl:.4f} (ratio={row['kl_ratio_meas_over_pred']:.2f}x) | "
            f"Top1={top1_pct:.1f}% (Pinsker>={pinsker_lb:.1f}%) | PPL={ppl_meas:.3f} | "
            f"Decode={tok_s:.1f} tok/s vs pred={pf.est_tok_s:.1f} ({row['speedup_vs_bf16']:.2f}x BF16)"
        )

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Saved full calibration results to {args.out_json}")


if __name__ == "__main__":
    main()

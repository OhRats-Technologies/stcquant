#!/usr/bin/env python3
"""Evaluate Muse-Glimmer-1.5-30B Water Trellis2D packs against the exact BF16 2x2048 reference.

Computes exact BF16 reference log-probs once using CPU+GPU offload (`load_model_generic`),
then frees BF16 and evaluates every packed Trellis2D checkpoint 100% resident on RTX 3090.
Matches the 2x2048 (2,046-token) WikiText-2 protocol of `muse_glimmer_water_matched_2x2048.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval_model_calibration import _dir_safetensors_gib, load_fisher_flat
from scripts.eval_water_lm import _input_device, load_model_generic
from water.generic_runner import GenericWaterRunner
from water.rd_math import RATE_MSE
from water.size_math import scan_model_tensor_specs
from water_server.hardware import estimate_quant_preflight, get_hardware_snapshot
from water_server.types import QuantJobConfig


def _wrap_cpu_embed(model, cuda_dev: torch.device) -> None:
    """Route `embed_tokens` lookup through CPU and return hidden states on `cuda_dev`."""
    emb = None
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "embed_tokens"):
        emb = model.model.language_model.embed_tokens
    elif hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        emb = model.model.embed_tokens
    if emb is None:
        raise RuntimeError("Could not locate embed_tokens module for CPU embedding offload")
    orig_fwd = emb.forward

    def _cpu_fwd(input_ids, *args, **kwargs):
        return orig_fwd(input_ids.to("cpu"), *args, **kwargs).to(cuda_dev)

    emb.forward = _cpu_fwd


def _run_muse_pack(pdir: str, ids: torch.Tensor, args):
    cpu_embed = bool(args.cpu_embed)
    rx = "vision_tower|multi_modal_projector|embed_tokens" if cpu_embed else "vision_tower|multi_modal_projector"
    if cpu_embed:
        print(f"[muse-eval] {os.path.basename(pdir)}: loading with vision+embed_tokens on CPU (all quantized layers on CUDA)", flush=True)
    runner = GenericWaterRunner(
        pdir,
        max_seq_len=2048,
        cpu_passthrough_regex=rx,
    )
    if cpu_embed:
        _wrap_cpu_embed(runner.model, torch.device("cuda"))
    q_lp, q_nll, _ = _forward_second_half_logprobs(runner.model, ids, torch.device("cuda"))
    return runner, q_lp, q_nll, cpu_embed


@torch.no_grad()
def _forward_second_half_logprobs(model, ids: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, float, int]:
    n_chunk, n_ctx = ids.shape
    first = n_ctx // 2
    n_tok = n_ctx - first - 1
    chunks = []
    nll_sum = 0.0
    tot_tok = 0
    for ci in range(n_chunk):
        inp = ids[ci : ci + 1].to(dev)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, first : first + n_tok, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = inp[0, first + 1 : first + 1 + n_tok]
        nll_sum += float(F.nll_loss(lp, targets, reduction="sum").item())
        tot_tok += int(targets.numel())
        chunks.append(lp.cpu())
        del out, logits, lp
    return torch.cat(chunks, dim=0), nll_sum, tot_tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="/models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--ids", default=os.path.expanduser("~/.cache/muse_wikitext_2x2048_ids.pt"))
    ap.add_argument("--fisher-json", default=os.path.expanduser("~/water_muse_out/sensitivities.json"))
    ap.add_argument("--packed-dirs", nargs="+", required=True)
    ap.add_argument("--out-json", default="benchmarks/results/muse_glimmer_1_5_calibration.json")
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--append-existing", action="store_true", help="Preserve prior packs and update matching names")
    ap.add_argument("--cpu-embed", action="store_true", help="Keep embed_tokens on CPU so >20 GiB text-only packs fit on 24 GB VRAM")
    args = ap.parse_args()

    t0 = time.time()
    ids = torch.load(args.ids, map_location="cpu", weights_only=True)
    print(f"[muse-eval] Loaded {tuple(ids.shape)} from {args.ids}", flush=True)

    fisher_sens = load_fisher_flat(args.fisher_json)
    print(f"[muse-eval] Loaded {len(fisher_sens)} Fisher sensitivities from {args.fisher_json}", flush=True)

    spec_numels = {t_name: math.prod(t_shape) for t_name, t_shape, _dt in scan_model_tensor_specs(args.bf16_dir)}

    # 1. Exact BF16 reference (offloaded CPU+GPU)
    print("[muse-eval] Loading BF16 Muse-Glimmer-1.5-30B reference (CPU+GPU offload)...", flush=True)
    m_ref = load_model_generic(args.bf16_dir)
    m_ref.eval()
    ref_dev = _input_device(m_ref)
    t_ref = time.time()
    ref_lp, ref_nll, n_tok = _forward_second_half_logprobs(m_ref, ids, ref_dev)
    ref_p = ref_lp.exp()
    ref_top1 = ref_lp.argmax(dim=-1)
    bf16_ppl = math.exp(ref_nll / n_tok)
    print(f"[muse-eval] BF16 ref done: PPL={bf16_ppl:.4f} ({n_tok} tokens) in {time.time() - t_ref:.1f}s", flush=True)

    del m_ref
    gc.collect()
    torch.cuda.empty_cache()

    hw = get_hardware_snapshot()
    existing_packs: Dict[str, Dict[str, Any]] = {}
    if args.append_existing and os.path.isfile(args.out_json):
        prev = json.load(open(args.out_json, encoding="utf-8"))
        for row in prev.get("packs", []):
            existing_packs[row["name"]] = row

    results: Dict[str, Any] = {
        "model": "Muse-Glimmer-1.5-30B",
        "bf16_dir": args.bf16_dir,
        "protocol": "matched 2x2048 (2,046-token) WikiText-2 test split",
        "n_eval_tokens": n_tok,
        "bf16": {
            "ppl": round(bf16_ppl, 4),
            "tok_s": None,
            "note": "56 GB BF16 exceeds 24 GB VRAM; reference computed with CPU+GPU offload",
        },
        "packs": [],
    }

    # 2. Evaluate each packed Trellis2D checkpoint 100% resident on RTX 3090
    for pdir in args.packed_dirs:
        name = os.path.basename(pdir.rstrip("/"))
        man_path = os.path.join(pdir, "trellis2d_manifest.json")
        if not os.path.isfile(man_path):
            print(f"[muse-eval] Skipping {name}: missing trellis2d_manifest.json", flush=True)
            continue
        man = json.load(open(man_path, encoding="utf-8"))
        q_entries = man.get("quantized", {})
        pred_kl = 0.0
        n_matched = 0
        rate_hist: Dict[str, int] = {}
        for tname, info in q_entries.items():
            r = float(info["rate"])
            rk = f"{r:.1f}"
            rate_hist[rk] = rate_hist.get(rk, 0) + 1
            numel = spec_numels.get(tname, 0)
            if tname in fisher_sens and numel > 0 and r in RATE_MSE:
                pred_kl += 0.5 * (float(fisher_sens[tname]) * numel) * RATE_MSE[r]
                n_matched += 1

        avg_dense_r = float(man.get("avg_bpw", 3.0))
        actual_disk_gib = _dir_safetensors_gib(pdir)
        cfg = QuantJobConfig(
            source_path=args.bf16_dir,
            output_name=name,
            dense_rate=avg_dense_r,
            moe_rate=3.0,
            mode="fast_decode",
            max_threads=8,
            max_ram_gb=32.0,
            gpu_offload=True,
            target_gib=actual_disk_gib,
        )
        pf = estimate_quant_preflight(cfg, 52.0, hw)

        print(
            f"\n[muse-eval] Loading {name} (disk={actual_disk_gib:.3f} GiB, avg={avg_dense_r:.3f} bpw, "
            f"pred_kl={pred_kl:.4f} [{n_matched}/{len(q_entries)} sens], pred_tok_s={pf.est_tok_s:.1f})...",
            flush=True,
        )
        runner, q_lp, q_nll, cpu_embed = _run_muse_pack(pdir, ids, args)
        has_nan = bool(torch.isnan(q_lp).any().item() or torch.isinf(q_lp).any().item())

        kl_tok = (ref_p * (ref_lp - q_lp)).sum(dim=-1)
        kl_meas = float(kl_tok.mean().item())
        kl_p99 = float(torch.quantile(kl_tok, 0.99).item())
        ppl_meas = math.exp(min(q_nll / n_tok, 50.0))
        top1_pct = float((q_lp.argmax(dim=-1) == ref_top1).float().mean().item()) * 100.0
        top5_pct = float((ref_top1.unsqueeze(-1) == q_lp.topk(5, dim=-1).indices).any(dim=-1).float().mean().item()) * 100.0
        pinsker_lb = max(0.0, 1.0 - math.sqrt(max(kl_meas, 0.0) / 2.0)) * 100.0

        tok_s, ms_tok = 0.0, 0.0
        decode_backend = "skipped"
        if cpu_embed:
            try:
                tok_in = torch.tensor([[1]], device="cuda", dtype=torch.long)
                out = runner.model(input_ids=tok_in, use_cache=True)
                past = out.past_key_values
                tok = out.logits[:, -1:, :].argmax(dim=-1)
                for _ in range(4):
                    out = runner.model(input_ids=tok, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                t_dec = time.perf_counter()
                n_dec = min(args.decode_steps, 32)
                for _ in range(n_dec):
                    out = runner.model(input_ids=tok, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    tok = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                dt_dec = time.perf_counter() - t_dec
                tok_s = n_dec / dt_dec
                ms_tok = (dt_dec / n_dec) * 1000.0
                decode_backend = "cpu_embed_eager_kv"
            except Exception as exc:
                print(f"[muse-eval] cpu_embed decode benchmark failed for {name}: {exc}", flush=True)
        else:
            try:
                tok_s, ms_tok = runner.benchmark_decode(n_steps=args.decode_steps, warmup=8)
                decode_backend = runner.decode_backend
            except Exception as exc:
                print(f"[muse-eval] decode benchmark failed for {name}: {exc}", flush=True)

        row = {
            "name": name,
            "avg_dense_bpw": round(avg_dense_r, 3),
            "disk_gib": round(actual_disk_gib, 4),
            "rate_counts": dict(sorted(rate_hist.items(), key=lambda kv: float(kv[0]))),
            "pred_kl_nats": round(pred_kl, 5),
            "meas_kl_nats": round(kl_meas, 5),
            "kl_p99_nats": round(kl_p99, 5),
            "kl_ratio_meas_over_pred": round(kl_meas / max(pred_kl, 1e-9), 3),
            "ppl": round(ppl_meas, 4),
            "top1_pct": round(top1_pct, 2),
            "top5_pct": round(top5_pct, 2),
            "pinsker_top1_lb_pct": round(pinsker_lb, 2),
            "pred_tok_s": round(pf.est_tok_s, 1),
            "meas_tok_s": round(tok_s, 1),
            "ms_per_tok": round(ms_tok, 3),
            "decode_backend": decode_backend,
            "has_nan_or_inf": has_nan,
        }
        existing_packs[name] = row
        results["packs"] = sorted(existing_packs.values(), key=lambda r: (r["disk_gib"], r["name"]))
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(
            f"[muse-eval] {name}: KL meas={kl_meas:.4f} vs pred={pred_kl:.4f} (ratio={row['kl_ratio_meas_over_pred']:.2f}x) | "
            f"Top1={top1_pct:.2f}% (Pinsker>={pinsker_lb:.2f}%) | PPL={ppl_meas:.3f} | "
            f"Decode={tok_s:.1f} tok/s ({decode_backend}) vs pred={pf.est_tok_s:.1f} | NaN={has_nan}",
            flush=True,
        )
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    results["packs"] = sorted(existing_packs.values(), key=lambda r: (r["disk_gib"], r["name"]))
    results["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[muse-eval] Saved {args.out_json} in {results['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

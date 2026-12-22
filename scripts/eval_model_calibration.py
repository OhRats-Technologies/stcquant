#!/usr/bin/env python3
"""Unified held-out KLD, Top-1/Top-5, PPL, exact disk GiB, and decode speed evaluator.

Evaluates Water Trellis2D checkpoints against their exact BF16 reference on the strictly
held-out second half of WikiText-2, comparing measured metrics against:
- Fisher-calibrated second-order KL prediction: 0.5 * sum_g E_g * RATE_MSE[r_g]
- Pinsker Top-1 agreement lower bound: max(0, 1 - sqrt(KL / 2))
- Hardware preflight decode tok/s: water_server.hardware.estimate_quant_preflight

Supports:
- `--runner qwen3`: fast CUDA-graphed static-KV runner (Qwen3ForCausalLM, LlamaForCausalLM)
- `--runner hf`: generic HF runner via `load_trellis2d_into_model` (multimodal/hybrid/custom models)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from water.generic_runner import GenericWaterRunner
from water.qwen3_runner import Qwen3WaterRunner
from water.rd_math import RATE_MSE
from water.size_math import scan_model_tensor_specs
from water.trellis2d import load_trellis2d_into_model
from water_server.hardware import estimate_quant_preflight, get_hardware_snapshot
from water_server.types import QuantJobConfig

DEFAULT_PARQUET = (
    "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)

_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


def load_heldout_sequences(
    tokenizer,
    parquet_path: str,
    n_seqs: int,
    seq_len: int,
) -> List[torch.Tensor]:
    table = pq.read_table(parquet_path)
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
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


def load_fisher_flat(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("tensors") or data.get("units") or data
    out: Dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            val = v.get("w_per_weight", v.get("sens"))
            if val is not None:
                out[k] = float(val)
        elif isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _dir_safetensors_gib(path: str) -> float:
    total = 0
    for name in os.listdir(path):
        if name.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(path, name))
    return total / float(1024 ** 3)


def _source_gib(model_dir: str, exclude_re: Optional[re.Pattern]) -> float:
    total = 0
    for name, shape, dtype in scan_model_tensor_specs(model_dir):
        if exclude_re and exclude_re.search(name):
            continue
        total += math.prod(shape) * _DTYPE_BYTES.get(dtype, 2)
    return total / float(1024 ** 3)


def _resolve_loader(model_dir: str, model_class: str):
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    archs = " ".join(str(a) for a in (getattr(cfg, "architectures", None) or []))
    cls_choice = model_class
    if cls_choice == "auto":
        if "ForConditionalGeneration" in archs or "ImageTextToText" in archs:
            cls_choice = "img2txt"
        elif "ForCausalLM" in archs or "LMHeadModel" in archs:
            cls_choice = "causal"
        else:
            cls_choice = "model"
    return {"causal": AutoModelForCausalLM, "img2txt": AutoModelForImageTextToText, "model": AutoModel}[cls_choice], cfg


def _materialize_meta_buffers(model: torch.nn.Module, cfg, device: torch.device) -> None:
    """Recompute common non-persistent meta buffers (e.g. rotary inv_freq) after meta loading."""
    for mod in model.modules():
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.is_meta:
                if "inv_freq" in bname:
                    tc = getattr(cfg, "text_config", cfg)
                    head_dim = int(getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads))
                    rp = getattr(tc, "rope_parameters", None) or {}
                    theta = float(rp.get("rope_theta", getattr(tc, "rope_theta", 1000000.0)))
                    dim = buf.numel() * 2 if buf.ndim == 1 else head_dim
                    inv_f = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
                    if inv_f.numel() == buf.numel():
                        mod.register_buffer(bname, inv_f, persistent=False)
                        continue
                mod.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=device), persistent=False)


class HFGenericRunner:
    """Generic BF16/Trellis2D runner for multimodal, hybrid SSM, or custom HF models."""

    def __init__(
        self,
        model_dir: str,
        model_class: str = "auto",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        skip_regex: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.is_water = os.path.isfile(os.path.join(model_dir, "trellis2d_manifest.json"))
        loader, cfg = _resolve_loader(model_dir, model_class)
        self.cfg = cfg

        if self.is_water:
            with torch.device("meta"):
                self.model = loader.from_config(cfg, trust_remote_code=True)
            load_trellis2d_into_model(self.model, model_dir, self.device, dtype=dtype)
            # Tie embeddings if applicable
            tc = getattr(cfg, "text_config", cfg)
            if getattr(tc, "tie_word_embeddings", False) or getattr(cfg, "tie_word_embeddings", False):
                if hasattr(self.model, "tie_weights"):
                    try:
                        self.model.tie_weights()
                    except Exception:
                        pass
            _materialize_meta_buffers(self.model, cfg, self.device)
        else:
            self.model = loader.from_pretrained(
                model_dir,
                dtype=dtype,
                device_map=device,
                trust_remote_code=True,
                use_kernels=False,
            )
        self.model.eval()

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=input_ids.to(self.device), use_cache=False)
        return out.logits if hasattr(out, "logits") else out[0]

    @torch.no_grad()
    def benchmark_decode(self, n_steps: int = 64, warmup: int = 8) -> Tuple[float, float]:
        """Measure eager HF single-token decode speed with KV cache (if supported)."""
        inp = torch.tensor([[1]], device=self.device, dtype=torch.long)
        try:
            out = self.model(input_ids=inp, use_cache=True)
            past = out.past_key_values
            logits = out.logits if hasattr(out, "logits") else out[0]
            tok = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(warmup):
                out = self.model(input_ids=tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits if hasattr(out, "logits") else out[0]
                tok = logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            for _ in range(n_steps):
                out = self.model(input_ids=tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits if hasattr(out, "logits") else out[0]
                tok = logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - t0
            return n_steps / dt, (dt / n_steps) * 1000.0
        except Exception as exc:
            print(f"[eval] decode benchmark unavailable on HFGenericRunner: {exc}")
            return 0.0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--fisher-json", required=True)
    ap.add_argument("--packed-dirs", nargs="+", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--runner", default="generic", choices=["generic", "qwen3", "hf"])
    ap.add_argument("--model-class", default="auto", choices=["auto", "causal", "img2txt", "model"])
    ap.add_argument("--exclude", default=None, help="Regex excluded from source_gib preflight")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--decode-steps", type=int, default=128)
    ap.add_argument("--append-existing", action="store_true", help="Keep prior BF16/packs and update matching names")
    args = ap.parse_args()

    excl_re = re.compile(args.exclude) if args.exclude else None
    tok = AutoTokenizer.from_pretrained(args.bf16_dir, trust_remote_code=True)
    seqs = load_heldout_sequences(tok, args.parquet, args.n_seqs, args.seq_len)
    if not seqs:
        raise RuntimeError("No held-out sequences extracted")
    print(f"[eval] {args.model_name}: loaded {len(seqs)} held-out sequences x {args.seq_len} tok", flush=True)

    fisher_sens = load_fisher_flat(args.fisher_json)
    print(f"[eval] Loaded {len(fisher_sens)} Fisher tensor sensitivities from {args.fisher_json}", flush=True)

    src_gib = _source_gib(args.bf16_dir, excl_re)
    spec_numels = {t_name: math.prod(t_shape) for t_name, t_shape, _dt in scan_model_tensor_specs(args.bf16_dir)}

    def make_runner(path: str):
        if args.runner == "generic":
            return GenericWaterRunner(path, max_seq_len=max(2048, args.seq_len + args.decode_steps + 64))
        if args.runner == "qwen3":
            return Qwen3WaterRunner(path, max_seq_len=max(2048, args.seq_len + args.decode_steps + 64))
        return HFGenericRunner(path, model_class=args.model_class)

    print(f"[eval] Loading BF16 reference ({args.bf16_dir}, src={src_gib:.2f} GiB)...", flush=True)
    bf16_runner = make_runner(args.bf16_dir)
    bf16_tok_s, bf16_ms = bf16_runner.benchmark_decode(n_steps=args.decode_steps)
    decode_backend = getattr(bf16_runner, "decode_backend", "cuda_graph" if args.runner == "qwen3" else "hf_eager_kv")
    print(f"[eval] BF16 decode ({args.runner}/{decode_backend}): {bf16_tok_s:.1f} tok/s ({bf16_ms:.2f} ms/tok)", flush=True)

    ref_log_probs: List[torch.Tensor] = []
    ref_top1: List[torch.Tensor] = []
    ref_nll_sum = 0.0
    ref_n_tok = 0
    for seq in seqs:
        logits = bf16_runner.forward_logits(seq.unsqueeze(0))[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = seq[1:].to(lp.device).unsqueeze(0)
        ref_nll_sum += float(F.nll_loss(lp.view(-1, lp.shape[-1]), targets.view(-1), reduction="sum").item())
        ref_n_tok += targets.numel()
        ref_log_probs.append(lp.cpu())
        ref_top1.append(logits.argmax(dim=-1).cpu())
    bf16_ppl = math.exp(ref_nll_sum / ref_n_tok)
    print(f"[eval] BF16 held-out PPL: {bf16_ppl:.3f} ({ref_n_tok} tokens)", flush=True)

    del bf16_runner
    gc.collect()
    torch.cuda.empty_cache()

    hw = get_hardware_snapshot()
    existing_packs: Dict[str, Dict[str, Any]] = {}
    if args.append_existing and os.path.isfile(args.out_json):
        prev = json.load(open(args.out_json, encoding="utf-8"))
        for row in prev.get("packs", []):
            existing_packs[row["name"]] = row

    results: Dict[str, Any] = {
        "model": args.model_name,
        "bf16_dir": args.bf16_dir,
        "runner": args.runner,
        "decode_mode": decode_backend,
        "source_gib": round(src_gib, 4),
        "n_eval_tokens": ref_n_tok,
        "bf16": {
            "ppl": round(bf16_ppl, 4),
            "tok_s": round(bf16_tok_s, 2),
            "ms_per_tok": round(bf16_ms, 3),
        },
        "packs": [],
    }

    for pdir in args.packed_dirs:
        name = os.path.basename(pdir.rstrip("/"))
        man_path = os.path.join(pdir, "trellis2d_manifest.json")
        if not os.path.isfile(man_path):
            print(f"[eval] Skipping {name}: no trellis2d_manifest.json", flush=True)
            continue
        man = json.load(open(man_path, encoding="utf-8"))
        q_entries = man.get("quantized", {})
        pred_kl = 0.0
        n_matched_sens = 0
        rate_hist: Dict[str, int] = {}
        for tname, info in q_entries.items():
            r = float(info["rate"])
            rk = f"{r:.1f}"
            rate_hist[rk] = rate_hist.get(rk, 0) + 1
            numel = spec_numels.get(tname, 0)
            if tname in fisher_sens and numel > 0 and r in RATE_MSE:
                pred_kl += 0.5 * (float(fisher_sens[tname]) * numel) * RATE_MSE[r]
                n_matched_sens += 1

        avg_dense_r = float(man.get("avg_bpw", 3.0))
        actual_disk_gib = _dir_safetensors_gib(pdir)
        cfg = QuantJobConfig(
            source_path=args.bf16_dir,
            output_name=name,
            dense_rate=avg_dense_r,
            moe_rate=float(man.get("moe_rate") or 3.0),
            mode="fast_decode",
            max_threads=8,
            max_ram_gb=16.0,
            gpu_offload=True,
            target_gib=actual_disk_gib,
        )
        pf = estimate_quant_preflight(cfg, src_gib, hw)

        pred_tok_s_val = float(pf.est_tok_s) if pf.est_tok_s is not None else None
        pred_tok_s_str = f"{pred_tok_s_val:.1f}" if pred_tok_s_val is not None else "n/a"
        print(
            f"\n[eval] Loading {name} (disk={actual_disk_gib:.3f} GiB, pred_kl={pred_kl:.4f} "
            f"[{n_matched_sens}/{len(q_entries)} sens], pred_tok_s={pred_tok_s_str})...",
            flush=True,
        )
        runner = make_runner(pdir)
        tok_s, ms_tok = runner.benchmark_decode(n_steps=args.decode_steps)
        pack_backend = getattr(runner, "decode_backend", decode_backend)

        kl_sum = 0.0
        nll_sum = 0.0
        top1_hits = 0
        top5_hits = 0
        has_nan = False
        for s_idx, seq in enumerate(seqs):
            logits = runner.forward_logits(seq.unsqueeze(0))[:, :-1, :].float()
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                has_nan = True
            lp_q = F.log_softmax(logits, dim=-1)
            lp_p = ref_log_probs[s_idx].to(lp_q.device)
            p_p = lp_p.exp()
            kl_sum += float((p_p * (lp_p - lp_q)).sum().item())
            targets = seq[1:].to(lp_q.device).unsqueeze(0)
            nll_sum += float(F.nll_loss(lp_q.view(-1, lp_q.shape[-1]), targets.view(-1), reduction="sum").item())

            r_t1 = ref_top1[s_idx].to(lp_q.device)
            q_t1 = logits.argmax(dim=-1)
            top1_hits += int((q_t1 == r_t1).sum().item())
            q_t5 = logits.topk(5, dim=-1).indices
            top5_hits += int((q_t5 == r_t1.unsqueeze(-1)).any(dim=-1).sum().item())

        kl_meas = kl_sum / ref_n_tok
        ppl_meas = math.exp(min(nll_sum / ref_n_tok, 50.0))
        top1_pct = 100.0 * top1_hits / ref_n_tok
        top5_pct = 100.0 * top5_hits / ref_n_tok
        pinsker_lb = max(0.0, 1.0 - math.sqrt(max(kl_meas, 0.0) / 2.0)) * 100.0

        row = {
            "name": name,
            "avg_dense_bpw": round(avg_dense_r, 3),
            "disk_gib": round(actual_disk_gib, 4),
            "rate_counts": dict(sorted(rate_hist.items(), key=lambda kv: float(kv[0]))),
            "pred_kl_nats": round(pred_kl, 5),
            "meas_kl_nats": round(kl_meas, 5),
            "kl_ratio_meas_over_pred": round(kl_meas / max(pred_kl, 1e-9), 3),
            "ppl": round(ppl_meas, 4),
            "top1_pct": round(top1_pct, 2),
            "top5_pct": round(top5_pct, 2),
            "pinsker_top1_lb_pct": round(pinsker_lb, 2),
            "pred_tok_s": round(pred_tok_s_val, 1) if pred_tok_s_val is not None else None,
            "meas_tok_s": round(tok_s, 1),
            "speedup_vs_bf16": round(tok_s / bf16_tok_s, 2) if bf16_tok_s > 0 else 0.0,
            "ms_per_tok": round(ms_tok, 3),
            "decode_backend": pack_backend,
            "has_nan_or_inf": has_nan,
        }
        existing_packs[name] = row
        print(
            f"[eval] {name}: KL meas={kl_meas:.4f} vs pred={pred_kl:.4f} (ratio={row['kl_ratio_meas_over_pred']:.2f}x) | "
            f"Top1={top1_pct:.1f}% (Pinsker>={pinsker_lb:.1f}%) | PPL={ppl_meas:.3f} | "
            f"Decode={tok_s:.1f} tok/s vs pred={pred_tok_s_str} ({row['speedup_vs_bf16']:.2f}x BF16) | NaN={has_nan}",
            flush=True,
        )

        del runner
        gc.collect()
        torch.cuda.empty_cache()

    results["packs"] = sorted(existing_packs.values(), key=lambda r: (r["disk_gib"], r["name"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Saved full calibration results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()

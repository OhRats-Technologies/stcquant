#!/usr/bin/env python3
"""Evaluate Qwen4-35B-A3B Water Trellis2D packs on held-out WikiText-2 (2x2048 = 2,046 tokens).

Computes exact BF16 reference log-probs once by streaming each layer's 3D MoE experts
from NVMe safetensors (<9 GiB VRAM, <6 GiB RAM) with OnDemandNgramEmbedding for PLE,
then evaluates each packed Trellis2D checkpoint 100% resident on RTX 3090:
  - Exact held-out KL(BF16 || quant), KL p99, Top-1, Top-5, Pinsker LB, PPL, zero-NaN check
  - Exact packed disk GiB and live RTX 3090 allocated / peak VRAM GiB
  - Exact fused `Qwen4FastRunner` decode throughput (tok/s, median of 3 trials)

Writes `benchmarks/results/qwen4_35b_a3b_calibration.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, List

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from water.models.qwen4_runner import Qwen4FastRunner
from water.serving.engine import OnDemandNgramEmbedding
from water.codecs.trellis2d import load_trellis2d_into_model

DEFAULT_PARQUET = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
DEFAULT_REF_CACHE = os.path.expanduser("~/.cache/qwen4_wikitext2_2x2048_bf16_ref.pt")


def _load_tokenizer(model_dir: str):
    try:
        return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    except (ImportError, OSError):
        compat = os.path.join(model_dir, "tokenizer-compat")
        if os.path.isdir(compat):
            return AutoTokenizer.from_pretrained(compat)
        raise


def _load_heldout_2x2048(tokenizer, parquet_path: str, n_chunks: int = 2, n_ctx: int = 2048) -> torch.Tensor:
    table = pq.read_table(parquet_path)
    texts = [t for t in table["text"].to_pylist() if isinstance(t, str) and len(t.strip()) > 40]
    eval_texts = texts[len(texts) // 2 :]
    joined = "\n\n".join(eval_texts)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    chunks = []
    for ci in range(n_chunks):
        s = ci * n_ctx
        if s + n_ctx > len(ids):
            raise RuntimeError(f"Not enough held-out WikiText-2 tokens ({len(ids)}) for {n_chunks}x{n_ctx}")
        chunks.append(torch.tensor(ids[s : s + n_ctx], dtype=torch.long))
    return torch.stack(chunks, dim=0)


def _dir_safetensors_gib(path: str) -> float:
    total = 0
    for fn in os.listdir(path):
        if fn.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(path, fn))
    return total / float(1024 ** 3)


def _attach_ple_ondemand(model: nn.Module, cfg, source_dir: str, weight_map: Dict[str, str], dev: torch.device) -> None:
    tc = getattr(cfg, "text_config", cfg)
    for ple_layer_num in (tc.ple_layer_ids or []):
        layer_idx = int(ple_layer_num) - 1
        ple_emb = model.model.layers[layer_idx].ple.ple_embedding
        old_ng = ple_emb.ngram_embedding
        total_rows = int(old_ng.num_embeddings)
        emb_dim = int(old_ng.embedding_dim)
        key_prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
        n_shards = sum(1 for k in weight_map if k.startswith(key_prefix) and k.endswith(".weight"))
        rows_per_shard = total_rows // n_shards
        key_template = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{{shard}}.weight"
        ple_emb.ngram_embedding = OnDemandNgramEmbedding(
            source_dir=source_dir,
            weight_map=weight_map,
            key_template=key_template,
            num_embeddings=total_rows,
            embedding_dim=emb_dim,
            rows_per_shard=rows_per_shard,
            device=dev,
            dtype=torch.bfloat16,
        )


class _StreamingBF16Experts(nn.Module):
    """Stream 3D BF16 expert tensors from NVMe safetensors per layer call to keep VRAM <9 GiB."""

    def __init__(self, orig: nn.Module, source_dir: str, weight_map: Dict[str, str], layer_idx: int, dev: torch.device):
        super().__init__()
        self.num_experts = orig.num_experts
        self.act_fn = orig.act_fn
        self.source_dir = source_dir
        self.dev = dev
        self.gu_key = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        self.dn_key = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        self.gu_file = os.path.join(source_dir, weight_map[self.gu_key])
        self.dn_file = os.path.join(source_dir, weight_map[self.dn_key])

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        with safe_open(self.gu_file, framework="pt", device="cpu") as f:
            gu_w = f.get_tensor(self.gu_key).to(self.dev, dtype=torch.bfloat16, non_blocking=True)
        with safe_open(self.dn_file, framework="pt", device="cpu") as f:
            dn_w = f.get_tensor(self.dn_key).to(self.dev, dtype=torch.bfloat16, non_blocking=True)

        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx_t in expert_hit:
            expert_idx = expert_idx_t[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, gu_w[expert_idx]).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = F.linear(cur, dn_w[expert_idx])
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))

        del gu_w, dn_w
        return final_hidden_states


@torch.no_grad()
def _forward_second_half_logprobs(model: nn.Module, ids: torch.Tensor, dev: torch.device, lm_chunk: int = 128) -> tuple[torch.Tensor, float, int]:
    n_chunk, n_ctx = ids.shape
    first = n_ctx // 2
    n_tok = n_ctx - first - 1
    chunks = []
    nll_sum = 0.0
    tot_tok = 0
    for ci in range(n_chunk):
        inp = ids[ci : ci + 1].to(dev)
        hidden = model.model(input_ids=inp, use_cache=False).last_hidden_state[0, first : first + n_tok, :]
        targets = inp[0, first + 1 : first + 1 + n_tok]
        for s0 in range(0, n_tok, lm_chunk):
            s1 = min(n_tok, s0 + lm_chunk)
            logits = model.lm_head(hidden[s0:s1]).float()
            lp = F.log_softmax(logits, dim=-1)
            nll_sum += float(F.nll_loss(lp, targets[s0:s1], reduction="sum").item())
            tot_tok += int(s1 - s0)
            chunks.append(lp.cpu())
            del logits, lp
        del hidden
    return torch.cat(chunks, dim=0), nll_sum, tot_tok


def _set_module_param_or_buf(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        setattr(parent, leaf, tensor)


def _compute_bf16_ref(bf16_dir: str, ids: torch.Tensor, cache_path: str, dev: torch.device) -> tuple[torch.Tensor, float, int]:
    if os.path.isfile(cache_path):
        blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        if torch.equal(blob["ids"], ids):
            lp = blob["ref_lp"].float()
            print(f"[qwen4-eval] Reused cached BF16 reference from {cache_path} (PPL={math.exp(blob['nll']/blob['n_tok']):.4f})", flush=True)
            return lp, float(blob["nll"]), int(blob["n_tok"])

    t0 = time.time()
    print("[qwen4-eval] Computing exact streaming BF16 reference for Qwen4-35B-A3B...", flush=True)
    cfg = AutoConfig.from_pretrained(bf16_dir, trust_remote_code=True)
    with open(os.path.join(bf16_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    # Load all non-expert, non-ngram, non-vision, non-mtp tensors onto GPU (~5.26 GiB)
    by_file: Dict[str, List[str]] = {}
    for k, fn in weight_map.items():
        if "ngram_embedding.shard_" in k or "visual" in k or "vision" in k or k.startswith("mtp."):
            continue
        if ".mlp.experts." in k:
            continue
        by_file.setdefault(fn, []).append(k)

    loaded = 0
    for fn, keys in sorted(by_file.items()):
        with safe_open(os.path.join(bf16_dir, fn), framework="pt", device="cpu") as sf:
            for k in keys:
                m_key = k.replace("model.language_model.", "model.")
                t = sf.get_tensor(k)
                target_dtype = t.dtype if t.dtype in (torch.float32, torch.int64, torch.int32) else torch.bfloat16
                _set_module_param_or_buf(model, m_key, t.to(dev, dtype=target_dtype))
                loaded += 1

    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=model.config).to(dev)
    _attach_ple_ondemand(model, cfg, bf16_dir, weight_map, dev)

    for li, layer in enumerate(model.model.layers):
        layer.mlp.experts = _StreamingBF16Experts(layer.mlp.experts, bf16_dir, weight_map, li, dev)

    model.eval()
    print(f"[qwen4-eval] BF16 non-expert loaded ({loaded} tensors, VRAM={torch.cuda.memory_allocated(dev)/1024**3:.2f} GiB)", flush=True)
    ref_lp, ref_nll, n_tok = _forward_second_half_logprobs(model, ids, dev)
    print(f"[qwen4-eval] BF16 ref done: PPL={math.exp(ref_nll/n_tok):.4f} ({n_tok} tokens) in {time.time()-t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save({"ids": ids.cpu(), "ref_lp": ref_lp.to(torch.float16).cpu(), "nll": ref_nll, "n_tok": n_tok}, cache_path)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ref_lp, ref_nll, n_tok


def _benchmark_q4_runner(target: nn.Module, tok, dev: torch.device, n_steps: int = 64, trials: int = 3) -> tuple[float, float, List[float], float, float]:
    runner = Qwen4FastRunner(target, max_seq_len=2048, block_size=8, device=dev)
    torch.cuda.synchronize(dev)
    vram_alloc = torch.cuda.memory_allocated(dev) / float(1024 ** 3)
    torch.cuda.reset_peak_memory_stats(dev)

    prompt_ids = tok.encode("The future of neural network quantization relies on", add_special_tokens=False)
    trial_rates: List[float] = []
    for ti in range(trials):
        runner.reset()
        logits, _ = runner.prefill(prompt_ids)
        nxt = int(logits[0, -1].argmax())
        for _ in range(8 if ti == 0 else 4):
            logits, _ = runner.prefill([nxt])
            nxt = int(logits[0, -1].argmax())
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            logits, _ = runner.prefill([nxt])
            nxt = int(logits[0, -1].argmax())
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        trial_rates.append(round(n_steps / dt, 2))

    vram_peak = torch.cuda.max_memory_allocated(dev) / float(1024 ** 3)
    med_tok_s = float(statistics.median(trial_rates))
    ms_tok = 1000.0 / med_tok_s if med_tok_s > 0 else 0.0
    del runner
    return med_tok_s, ms_tok, trial_rates, vram_alloc, vram_peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--ref-cache", default=DEFAULT_REF_CACHE)
    ap.add_argument("--packs", nargs="+", required=True, help="List of LABEL=DIR entries")
    ap.add_argument("--out-json", default="benchmarks/results/qwen4_35b_a3b_calibration.json")
    ap.add_argument("--decode-steps", type=int, default=64)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--append-existing", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda")
    try:
        from water.models.triton_causal_conv1d import install_triton_causal_conv1d
        install_triton_causal_conv1d()
    except Exception:
        pass

    tok = _load_tokenizer(args.bf16_dir)
    ids = _load_heldout_2x2048(tok, args.parquet, n_chunks=2, n_ctx=2048)
    print(f"[qwen4-eval] Loaded held-out WikiText-2 {tuple(ids.shape)} from {args.parquet}", flush=True)

    ref_lp, ref_nll, n_tok = _compute_bf16_ref(args.bf16_dir, ids, args.ref_cache, dev)
    ref_p = ref_lp.exp()
    ref_top1 = ref_lp.argmax(dim=-1)
    bf16_ppl = math.exp(ref_nll / n_tok)

    with open(os.path.join(args.bf16_dir, "model.safetensors.index.json"), encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    packs_out: List[Dict[str, Any]] = []
    if args.append_existing and os.path.isfile(args.out_json):
        prev = json.load(open(args.out_json, encoding="utf-8"))
        packs_out = list(prev.get("packs", []))
    by_name = {r["name"]: r for r in packs_out}
    for spec in args.packs:
        if "=" in spec:
            label, pdir = spec.split("=", 1)
        else:
            pdir = spec
            label = os.path.basename(pdir.rstrip("/"))
        man = json.load(open(os.path.join(pdir, "trellis2d_manifest.json"), encoding="utf-8"))
        q_rates = sorted(set(float(v["rate"]) for v in man.get("quantized", {}).values()))
        m_rates = sorted(set(float(v["rate"]) for v in man.get("moe_quantized", {}).values()))
        disk_gib = _dir_safetensors_gib(pdir)

        print(f"\n[qwen4-eval] Loading {label} from {pdir} (disk={disk_gib:.3f} GiB, dense={q_rates}, moe={m_rates})...", flush=True)
        cfg = AutoConfig.from_pretrained(pdir, trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        info = load_trellis2d_into_model(
            model, pdir, device=dev, dtype=torch.bfloat16,
            key_prefix_replace=("model.language_model.", "model."),
        )
        model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=model.config).to(dev)
        _attach_ple_ondemand(model, cfg, man.get("source_model") or args.bf16_dir, weight_map, dev)
        model.eval()

        # 1. Exact held-out WikiText-2 quality BEFORE Qwen4FastRunner mutates model modules
        q_lp, q_nll, _ = _forward_second_half_logprobs(model, ids, dev)
        has_nan = bool(torch.isnan(q_lp).any().item() or torch.isinf(q_lp).any().item())
        kl_tok = (ref_p * (ref_lp - q_lp)).sum(dim=-1)
        kl_meas = float(kl_tok.mean().item())
        kl_p99 = float(torch.quantile(kl_tok, 0.99).item())
        ppl_meas = math.exp(min(q_nll / n_tok, 50.0))
        top1_pct = float((q_lp.argmax(dim=-1) == ref_top1).float().mean().item()) * 100.0
        top5_pct = float((ref_top1.unsqueeze(-1) == q_lp.topk(5, dim=-1).indices).any(dim=-1).float().mean().item()) * 100.0
        pinsker_lb = max(0.0, 1.0 - math.sqrt(max(kl_meas, 0.0) / 2.0)) * 100.0
        del q_lp, kl_tok
        torch.cuda.empty_cache()

        # 2. Fused Qwen4FastRunner VRAM & decode tok/s
        tok_s, ms_tok, trials_tok_s, vram_alloc, vram_peak = _benchmark_q4_runner(
            model, tok, dev, n_steps=args.decode_steps, trials=args.trials
        )

        row = {
            "name": label,
            "local_dir": pdir,
            "avg_dense_bpw": float(q_rates[0]) if len(q_rates) == 1 else float(man.get("avg_bpw", 4.0)),
            "moe_bpw": float(m_rates[0]) if len(m_rates) == 1 else None,
            "mode": 4,
            "quantized_count": int(info["quantized"]),
            "passthrough_count": int(info["passthrough"]),
            "disk_gib": round(disk_gib, 4),
            "vram_alloc_gib": round(vram_alloc, 3),
            "vram_peak_gib": round(vram_peak, 3),
            "meas_kl_nats": round(kl_meas, 5),
            "kl_p99_nats": round(kl_p99, 5),
            "ppl": round(ppl_meas, 4),
            "top1_pct": round(top1_pct, 2),
            "top5_pct": round(top5_pct, 2),
            "pinsker_top1_lb_pct": round(pinsker_lb, 2),
            "meas_tok_s": round(tok_s, 1),
            "ms_per_tok": round(ms_tok, 3),
            "trials_tok_s": trials_tok_s,
            "decode_backend": "qwen4_fast_fused_prefill1",
            "has_nan_or_inf": has_nan,
        }
        by_name[label] = row
        packs_out = list(by_name.values())
        print(
            f"[qwen4-eval] {label}: disk={disk_gib:.2f} GiB | VRAM={vram_alloc:.2f}/{vram_peak:.2f} GiB | "
            f"KL={kl_meas:.4f} (p99={kl_p99:.4f}) | Top1={top1_pct:.2f}% | PPL={ppl_meas:.3f} | "
            f"Decode={tok_s:.1f} tok/s ({trials_tok_s}) | NaN={has_nan}",
            flush=True,
        )

        # Save incrementally
        out_obj = {
            "model": "Qwen4-35B-A3B",
            "bf16_dir": args.bf16_dir,
            "protocol": "matched 2x2048 (2,046-token) WikiText-2 test split",
            "n_eval_tokens": n_tok,
            "source_gib": 65.26,
            "note": "Text model BF16 is 65.26 GiB (excluding 38.15 GiB sparse PLE ngram table streamed from disk, 0.83 GiB vision, 1.60 GiB MTP); total HF checkpoint is 105.84 GiB.",
            "bf16": {
                "ppl": round(bf16_ppl, 4),
                "tok_s": None,
                "note": "65.26 GiB BF16 text exceeds 24 GB VRAM; reference computed with layer-by-layer streaming",
            },
            "packs": sorted(packs_out, key=lambda r: (r["disk_gib"], r["name"])),
            "seconds": round(time.time() - t_start, 1),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[qwen4-eval] Saved {args.out_json} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

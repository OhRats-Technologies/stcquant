#!/usr/bin/env python3
"""Evaluate Water-v1 checkpoints against BF16 reference: KL divergence, Top-1 & Top-5 agreement.

Supports either cached `--tokens` (.pt) or held-out WikiText-2 test split (`--wikitext2`).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.quantize import _DTYPE_MAP, load_generic_units, solve_generic_plan  # noqa: E402
from water.codecs.rans import unpack_rht_ectcq  # noqa: E402


def load_model_generic(model_dir: str, dtype: torch.dtype = torch.bfloat16):
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a or "Vision" in a for a in archs)
    os.makedirs("/tmp/water_probe_offload", exist_ok=True)
    kwargs = dict(
        dtype=dtype,
        device_map="auto",
        max_memory={0: "13GiB", "cpu": "48GiB"},
        offload_folder="/tmp/water_probe_offload",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if is_vlm and AutoModelForImageTextToText is not None:
        return AutoModelForImageTextToText.from_pretrained(model_dir, **kwargs)
    return AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)


def load_wikitext2_contexts(model_dir: str, n_seqs: int = 8, seq_len: int = 256) -> torch.Tensor:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    pq_path = hf_hub_download(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    texts = pq.read_table(pq_path).column("text").to_pylist()
    joined = "\n\n".join(t for t in texts if t and t.strip())
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    ids = tok.encode(joined, add_special_tokens=False)
    need = n_seqs * seq_len
    if len(ids) < need:
        raise RuntimeError(f"WikiText-2 test split only yielded {len(ids)} tokens, need {need}")
    return torch.tensor(ids[:need], dtype=torch.long).reshape(n_seqs, seq_len)


def _input_device(model) -> torch.device:
    try:
        emb = model.get_input_embeddings()
        if emb is not None and emb.weight.device.type in ("cuda", "cpu"):
            return emb.weight.device
    except Exception:
        pass
    for p in model.parameters():
        if p.device.type in ("cuda", "cpu"):
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_offload_hook(model, full_param_name: str):
    parts = full_param_name.split(".")
    for cut in range(len(parts) - 1, -1, -1):
        mod_path = ".".join(parts[:cut])
        rel_key = ".".join(parts[cut:])
        mod = model.get_submodule(mod_path) if mod_path else model
        hook = getattr(mod, "_hf_hook", None)
        wmap = getattr(hook, "weights_map", None) if hook is not None else None
        if wmap is not None:
            try:
                if rel_key in wmap:
                    return hook, rel_key
            except Exception:
                pass
    raise RuntimeError(f"Could not locate weights_map for meta parameter: {full_param_name}")


@torch.no_grad()
def forward_logprobs(model, input_ids: torch.Tensor, batch_size: int = 4) -> torch.Tensor:
    dev = _input_device(model)
    chunks = []
    for i in range(0, input_ids.shape[0], batch_size):
        out = model(input_ids=input_ids[i:i + batch_size].to(dev), use_cache=False)
        logits = out.logits[:, :-1, :].float()
        chunks.append(F.log_softmax(logits, dim=-1).cpu())
        del out, logits
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def apply_water_checkpoint_inplace(model, water_dir: str, dev: torch.device) -> dict:
    manifest = json.load(open(os.path.join(water_dir, "water_manifest.json")))
    wmap: Dict[str, str] = manifest["weight_map"]
    tmeta: Dict[str, dict] = manifest["tensors"]
    param_map = dict(model.named_parameters())

    by_shard: Dict[str, List[str]] = {}
    for name, sh in wmap.items():
        if tmeta.get(name, {}).get("mode", "raw") != "raw":
            by_shard.setdefault(sh, []).append(name)

    n_unpacked = 0
    for sh, names in sorted(by_shard.items()):
        with safe_open(os.path.join(water_dir, sh), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for name in names:
                if name not in param_map:
                    continue
                meta = tmeta[name]
                prefix = f"{name}.__water__."
                packed = {k[len(prefix):]: f.get_tensor(k) for k in keys if k.startswith(prefix)}
                dt = _DTYPE_MAP.get(str(meta.get("dtype", "bfloat16")), torch.bfloat16)
                rec = unpack_rht_ectcq(packed, dtype=dt, device=dev)
                param = param_map[name]
                if param.device.type == "meta":
                    hook, rel_key = _find_offload_hook(model, name)
                    hook.weights_map[rel_key].copy_(rec.cpu())
                else:
                    param.data.copy_(rec.to(param.device))
                del rec, packed
                n_unpacked += 1
        torch.cuda.empty_cache()
    return {"manifest": manifest, "n_unpacked": n_unpacked}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--water-dirs", required=True, help="Comma-separated water-v1 directories")
    ap.add_argument("--tokens", default=None, help="Path to cached token tensor (.pt)")
    ap.add_argument("--wikitext2", action="store_true", help="Evaluate on held-out WikiText-2 test split")
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--unit-stats", required=True)
    ap.add_argument("--sensitivities", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.wikitext2:
        ctx = load_wikitext2_contexts(args.model_dir, args.n_seqs, args.seq_len)
        n_pred = ctx.shape[0] * (ctx.shape[1] - 1)
        protocol = f"held-out {n_pred:,}-token WikiText-2 test split"
        print(f"[eval] Loaded {protocol} shape={tuple(ctx.shape)}", flush=True)
    elif args.tokens:
        ctx = torch.load(args.tokens, map_location="cpu", weights_only=True)
        n_pred = ctx.shape[0] * (ctx.shape[1] - 1)
        protocol = f"{n_pred:,} self-sampled tokens"
        print(f"[eval] Loaded contexts {tuple(ctx.shape)} from {args.tokens}", flush=True)
    else:
        raise ValueError("Provide either --wikitext2 or --tokens")

    sens = json.load(open(args.sensitivities))
    ctrls = [v["ctrl_kl"] for v in sens.get("prefixes", {}).values() if v.get("ctrl_kl", 0) > 0]
    bf16_floor_kl = float(statistics.median(ctrls)) if ctrls else 0.00036

    print(f"[eval] Loading BF16 reference {args.model_dir} ...", flush=True)
    model = load_model_generic(args.model_dir)
    model.eval()

    tRef = time.time()
    ref_lp = forward_logprobs(model, ctx)
    ref_p = ref_lp.exp()
    ref_top1 = ref_lp.argmax(dim=-1)
    print(f"[eval] Reference BF16 forward pass done in {time.time()-tRef:.1f}s", flush=True)

    units, fixed_bytes, _ = load_generic_units(args.unit_stats, args.sensitivities)
    pred_curve = []
    for gb in [8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 28, 30]:
        plan = solve_generic_plan(units, gb * 1e9, fixed_bytes, 48)
        pred_curve.append({
            "size_gb": float(gb),
            "avg_bpw": float(plan["bits"].sum() / units.numel.sum()),
            "pred_kl": float(plan["weighted_err"].sum()),
            "pruned": int((plan["choice"] == 0).sum()),
        })

    rows = []
    for wdir in [s.strip() for s in args.water_dirs.split(",") if s.strip()]:
        if not os.path.isfile(os.path.join(wdir, "water_manifest.json")):
            print(f"[eval] SKIP {wdir}: missing water_manifest.json", flush=True)
            continue
        tW = time.time()
        print(f"[eval] Unpacking {wdir} ...", flush=True)
        info = apply_water_checkpoint_inplace(model, wdir, dev)
        t_unpack = time.time() - tW
        tF = time.time()
        q_lp = forward_logprobs(model, ctx)
        t_fwd = time.time() - tF

        kl = float((ref_p * (ref_lp - q_lp)).sum(dim=-1).mean().item())
        top1 = float((q_lp.argmax(dim=-1) == ref_top1).float().mean().item())
        top5 = float((ref_top1.unsqueeze(-1) == q_lp.topk(5, dim=-1).indices).any(dim=-1).float().mean().item())
        m = info["manifest"]
        size_gb = float(m["total_bytes"]) / 1e9
        target_gb = float(m["target_bytes"]) / 1e9

        plan = solve_generic_plan(units, m["target_bytes"], fixed_bytes, 48)
        pred_kl = float(plan["weighted_err"].sum())
        avg_bpw = float(plan["bits"].sum() / units.numel.sum())

        row = {
            "name": os.path.basename(wdir.rstrip("/")),
            "target_gb": target_gb,
            "size_gb": size_gb,
            "avg_bpw": avg_bpw,
            "pred_kl": pred_kl,
            "measured_kl": kl,
            "top1": top1,
            "top5": top5,
            "n_unpacked": info["n_unpacked"],
            "unpack_s": round(t_unpack, 1),
            "fwd_s": round(t_fwd, 1),
        }
        rows.append(row)
        print(
            f"  [result] {row['name']:10s} | size={size_gb:5.2f} GB | bpw={avg_bpw:.3f} | "
            f"pred_KL={pred_kl:.4e} | meas_KL={kl:.4e} | top1={top1*100:5.2f}% | top5={top5*100:5.2f}% "
            f"(unpack {t_unpack:.1f}s, fwd {t_fwd:.1f}s)",
            flush=True,
        )

    rows.sort(key=lambda r: r["size_gb"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(
            {
                "model": args.model_dir,
                "protocol": protocol,
                "tokens_shape": list(ctx.shape),
                "bf16_floor_kl": bf16_floor_kl,
                "fixed_bytes": int(fixed_bytes),
                "rows": rows,
                "pred_curve": pred_curve,
                "seconds": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    os.replace(args.out + ".tmp", args.out)
    print(f"[DONE] Wrote {args.out} in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()

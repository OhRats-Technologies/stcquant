#!/usr/bin/env python3
"""Checkpointed evaluation of Water-v1 checkpoints on the exact 2x2048 (2,046-token) WikiText-2 split.

Reports Mean KL, 99% KL, 99.9% KL, Top-1 agreement, and Top-5 agreement against the BF16 reference.
Checkpoints after every tier to `<out>.partial.json` (keyed by tier manifest mtime) for clean resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.eval.eval_water_lm import (  # noqa: E402
    _input_device,
    apply_water_checkpoint_inplace,
    load_model_generic,
)


@torch.no_grad()
def forward_second_half_logprobs(model, ids: torch.Tensor) -> torch.Tensor:
    """Match llama-perplexity: evaluate positions [n_ctx//2 .. n_ctx-2] per 2048-token chunk."""
    dev = _input_device(model)
    n_chunk, n_ctx = ids.shape
    first = n_ctx // 2
    n_tok = n_ctx - first - 1
    chunks = []
    for ci in range(n_chunk):
        out = model(input_ids=ids[ci:ci + 1].to(dev), use_cache=False)
        logits = out.logits[0, first:first + n_tok, :].float()
        chunks.append(F.log_softmax(logits, dim=-1).cpu())
        del out, logits
    return torch.cat(chunks, dim=0)  # (2046, V)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--ids", default="/home/fer/.cache/muse_wikitext_2x2048_ids.pt")
    ap.add_argument("--water-dirs", required=True, help="Comma-separated label=dir entries")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = torch.load(args.ids, map_location="cpu", weights_only=True)
    print(f"[eval-2x2048] Loaded {tuple(ids.shape)} from {args.ids}", flush=True)

    ckpt_path = args.out + ".partial.json"
    cached_by_label = {}
    if os.path.isfile(ckpt_path):
        for r in json.load(open(ckpt_path)).get("rows", []):
            cached_by_label[r["name"]] = r

    specs = []
    for spec in [s.strip() for s in args.water_dirs.split(",") if s.strip()]:
        if "=" in spec:
            label, wdir = spec.split("=", 1)
        else:
            wdir = spec
            label = os.path.basename(wdir.rstrip("/"))
        mpath = os.path.join(wdir, "water_manifest.json")
        if not os.path.isfile(mpath):
            print(f"[eval-2x2048] SKIP {label}: missing {mpath}", flush=True)
            continue
        mtime = round(os.path.getmtime(mpath), 2)
        specs.append((label, wdir, mtime))

    todo = [
        (label, wdir, mtime)
        for (label, wdir, mtime) in specs
        if cached_by_label.get(label, {}).get("manifest_mtime") != mtime
    ]
    rows_map = {
        label: cached_by_label[label]
        for (label, _, mtime) in specs
        if cached_by_label.get(label, {}).get("manifest_mtime") == mtime
    }
    if rows_map:
        print(f"[eval-2x2048] Reusing {len(rows_map)} cached tier evals from {ckpt_path}", flush=True)

    n_tokens = 2046
    if todo:
        model = load_model_generic(args.model_dir)
        model.eval()

        tRef = time.time()
        ref_lp = forward_second_half_logprobs(model, ids)
        ref_p = ref_lp.exp()
        ref_top1 = ref_lp.argmax(dim=-1)
        n_tokens = int(ref_lp.shape[0])
        print(f"[eval-2x2048] BF16 reference done ({n_tokens} tokens) in {time.time()-tRef:.1f}s", flush=True)

        for label, wdir, mtime in todo:
            tW = time.time()
            print(f"[eval-2x2048] Unpacking {label} ({wdir}) ...", flush=True)
            info = apply_water_checkpoint_inplace(model, wdir, dev)
            t_unp = time.time() - tW
            tF = time.time()
            q_lp = forward_second_half_logprobs(model, ids)
            t_fwd = time.time() - tF

            kl_tok = (ref_p * (ref_lp - q_lp)).sum(dim=-1)
            kl_mean = float(kl_tok.mean().item())
            kl_p99 = float(torch.quantile(kl_tok, 0.99).item())
            kl_p999 = float(torch.quantile(kl_tok, 0.999).item())
            top1 = float((q_lp.argmax(dim=-1) == ref_top1).float().mean().item())
            top5 = float((ref_top1.unsqueeze(-1) == q_lp.topk(5, dim=-1).indices).any(dim=-1).float().mean().item())

            m = info["manifest"]
            total_gb = float(m["total_bytes"]) / 1e9
            fixed_gb = float(m.get("fixed_bytes", 3846473728)) / 1e9
            row = {
                "name": label,
                "path": wdir,
                "manifest_mtime": mtime,
                "total_size_gb": round(total_gb, 3),
                "text_size_gb": round(total_gb - fixed_gb, 3),
                "kl_mean": kl_mean,
                "kl_p99": kl_p99,
                "kl_p999": kl_p999,
                "top1_percent": round(100.0 * top1, 3),
                "top5_percent": round(100.0 * top5, 3),
                "unpack_s": round(t_unp, 1),
                "fwd_s": round(t_fwd, 1),
            }
            rows_map[label] = row
            print(
                f"  [water] {label:12s} | text={row['text_size_gb']:5.2f} GB (tot={total_gb:5.2f} GB) | "
                f"KL={kl_mean:.5f} | p99={kl_p99:.4f} | p99.9={kl_p999:.4f} | top1={row['top1_percent']:6.2f}% | "
                f"top5={row['top5_percent']:6.2f}% ({t_unp:.0f}s+{t_fwd:.0f}s)",
                flush=True,
            )
            os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
            with open(ckpt_path + ".tmp", "w") as f:
                json.dump({"rows": sorted(rows_map.values(), key=lambda r: r["total_size_gb"])}, f, indent=2)
            os.replace(ckpt_path + ".tmp", ckpt_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".tmp", "w") as f:
        json.dump(
            {
                "model": args.model_dir,
                "protocol": "matched 2x2048 (2,046-token) WikiText-2 test split",
                "n_tokens": n_tokens,
                "rows": sorted(rows_map.values(), key=lambda r: r["total_size_gb"]),
                "seconds": round(time.time() - t0, 1),
            },
            f,
            indent=2,
        )
    os.replace(args.out + ".tmp", args.out)
    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)
    print(f"[DONE] Wrote {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

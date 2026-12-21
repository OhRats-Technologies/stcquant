#!/usr/bin/env python3
"""Publish verified Pareto-optimal Water Trellis2D checkpoints to Hugging Face (`OhRats/*-Water`)
with auto-generated model cards containing exact measured KLD, Top-1, PPL, and RTX 3090 tok/s.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent

PUBLISH_TARGETS: List[Dict[str, str]] = [
    {
        "repo_id": "OhRats/Qwen3-4B-Water-3bpw",
        "base_model": "Qwen/Qwen3-4B",
        "local_dir": "/home/fer/water_qwen3_out/qwen3-4b-everett-fisher-2.0g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_4b_calibration.json"),
        "pack_name": "qwen3-4b-everett-fisher-2.0g",
    },
    {
        "repo_id": "OhRats/Qwen3-4B-Water-4bpw",
        "base_model": "Qwen/Qwen3-4B",
        "local_dir": "/home/fer/water_qwen3_out/qwen3-4b-everett-fisher-2.42g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_4b_calibration.json"),
        "pack_name": "qwen3-4b-everett-fisher-2.42g",
    },
    {
        "repo_id": "OhRats/Qwen3-4B-Water-5bpw",
        "base_model": "Qwen/Qwen3-4B",
        "local_dir": "/home/fer/water_qwen3_out/qwen3-4b-everett-fisher-2.84g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_4b_calibration.json"),
        "pack_name": "qwen3-4b-everett-fisher-2.84g",
    },
    {
        "repo_id": "OhRats/Qwen3-4B-Water-6bpw",
        "base_model": "Qwen/Qwen3-4B",
        "local_dir": "/home/fer/water_qwen3_out/qwen3-4b-everett-fisher-3.27g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_4b_calibration.json"),
        "pack_name": "qwen3-4b-everett-fisher-3.27g",
    },
    {
        "repo_id": "OhRats/Qwen3-4B-Water-8bpw",
        "base_model": "Qwen/Qwen3-4B",
        "local_dir": "/home/fer/water_qwen3_out/qwen3-4b-everett-fisher-4.11g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_4b_calibration.json"),
        "pack_name": "qwen3-4b-everett-fisher-4.11g",
    },
    {
        "repo_id": "OhRats/MiniCPM5-2B-Water-4bpw",
        "base_model": "openbmb/MiniCPM5-2B",
        "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-high",
        "cal_json": str(REPO_ROOT / "benchmarks/results/minicpm5_2b_calibration.json"),
        "pack_name": "minicpm5-2b-everett-high",
    },
    {
        "repo_id": "OhRats/MiniCPM5-2B-Water-5bpw",
        "base_model": "openbmb/MiniCPM5-2B",
        "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-5.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/minicpm5_2b_calibration.json"),
        "pack_name": "minicpm5-2b-everett-5.0b",
    },
    {
        "repo_id": "OhRats/MiniCPM5-2B-Water-6bpw",
        "base_model": "openbmb/MiniCPM5-2B",
        "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-6.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/minicpm5_2b_calibration.json"),
        "pack_name": "minicpm5-2b-everett-6.0b",
    },
    {
        "repo_id": "OhRats/MiniCPM5-2B-Water-8bpw",
        "base_model": "openbmb/MiniCPM5-2B",
        "local_dir": "/home/fer/water_cal_out/minicpm5_2b/minicpm5-2b-everett-8.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/minicpm5_2b_calibration.json"),
        "pack_name": "minicpm5-2b-everett-8.0b",
    },
    {
        "repo_id": "OhRats/LFM3-Omni-2B-Water-4bpw",
        "base_model": "LiquidAI/LFM3-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-high",
        "cal_json": str(REPO_ROOT / "benchmarks/results/lfm3_omni_2b_calibration.json"),
        "pack_name": "lfm3-omni-2b-everett-high",
    },
    {
        "repo_id": "OhRats/LFM3-Omni-2B-Water-5bpw",
        "base_model": "LiquidAI/LFM3-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-5.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/lfm3_omni_2b_calibration.json"),
        "pack_name": "lfm3-omni-2b-everett-5.0b",
    },
    {
        "repo_id": "OhRats/LFM3-Omni-2B-Water-6bpw",
        "base_model": "LiquidAI/LFM3-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-6.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/lfm3_omni_2b_calibration.json"),
        "pack_name": "lfm3-omni-2b-everett-6.0b",
    },
    {
        "repo_id": "OhRats/LFM3-Omni-2B-Water-8bpw",
        "base_model": "LiquidAI/LFM3-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/lfm3_omni_2b/lfm3-omni-2b-everett-8.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/lfm3_omni_2b_calibration.json"),
        "pack_name": "lfm3-omni-2b-everett-8.0b",
    },
    {
        "repo_id": "OhRats/d1-Omni-2B-Water-4bpw",
        "base_model": "LiquidAI/d1-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-high",
        "cal_json": str(REPO_ROOT / "benchmarks/results/d1_omni_2b_calibration.json"),
        "pack_name": "d1-omni-2b-everett-high",
    },
    {
        "repo_id": "OhRats/d1-Omni-2B-Water-5bpw",
        "base_model": "LiquidAI/d1-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-5.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/d1_omni_2b_calibration.json"),
        "pack_name": "d1-omni-2b-everett-5.0b",
    },
    {
        "repo_id": "OhRats/d1-Omni-2B-Water-6bpw",
        "base_model": "LiquidAI/d1-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-6.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/d1_omni_2b_calibration.json"),
        "pack_name": "d1-omni-2b-everett-6.0b",
    },
    {
        "repo_id": "OhRats/d1-Omni-2B-Water-8bpw",
        "base_model": "LiquidAI/d1-Omni-2B",
        "local_dir": "/home/fer/water_cal_out/d1_omni_2b/d1-omni-2b-everett-8.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/d1_omni_2b_calibration.json"),
        "pack_name": "d1-omni-2b-everett-8.0b",
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water-3bpw",
        "base_model": "Qwen/Qwen3.5-9B",
        "local_dir": "/models/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-mid",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "pack_name": "qwen3.5-9b-everett-mid",
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water-4bpw",
        "base_model": "Qwen/Qwen3.5-9B",
        "local_dir": "/models/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-high",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "pack_name": "qwen3.5-9b-everett-high",
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water-5bpw",
        "base_model": "Qwen/Qwen3.5-9B",
        "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-5.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "pack_name": "qwen3.5-9b-everett-5.0b",
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water-6bpw",
        "base_model": "Qwen/Qwen3.5-9B",
        "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-6.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "pack_name": "qwen3.5-9b-everett-6.0b",
    },
    {
        "repo_id": "OhRats/Qwen3.5-9B-Water-8bpw",
        "base_model": "Qwen/Qwen3.5-9B",
        "local_dir": "/home/fer/water_cal_out/qwen3_5_9b/qwen3.5-9b-everett-8.0b",
        "cal_json": str(REPO_ROOT / "benchmarks/results/qwen3_5_9b_calibration.json"),
        "pack_name": "qwen3.5-9b-everett-8.0b",
    },
    {
        "repo_id": "OhRats/Muse-Glimmer-1.5-30B-Water-3bpw",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "local_dir": "/models/water_cal_out/muse_glimmer/muse-1.5-everett-mid",
        "cal_json": str(REPO_ROOT / "benchmarks/results/muse_glimmer_1_5_calibration.json"),
        "pack_name": "muse-1.5-everett-mid",
    },
    {
        "repo_id": "OhRats/Muse-Glimmer-1.5-30B-Water-3.9bpw",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "local_dir": "/models/water_cal_out/muse_glimmer/muse-1.5-everett-14.5g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/muse_glimmer_1_5_calibration.json"),
        "pack_name": "muse-1.5-everett-14.5g",
    },
    {
        "repo_id": "OhRats/Muse-Glimmer-1.5-30B-Water-5bpw",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "local_dir": "/home/fer/water_cal_out/muse_glimmer/muse-1.5-everett-18.0g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/muse_glimmer_1_5_calibration.json"),
        "pack_name": "muse-1.5-everett-18.0g",
    },
    {
        "repo_id": "OhRats/Muse-Glimmer-1.5-30B-Water-6bpw",
        "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        "local_dir": "/home/fer/water_cal_out/muse_glimmer/muse-1.5-everett-21.0g",
        "cal_json": str(REPO_ROOT / "benchmarks/results/muse_glimmer_1_5_calibration.json"),
        "pack_name": "muse-1.5-everett-21.0g",
    },
]


def _build_model_card(target: Dict[str, str]) -> str:
    cal = json.loads(Path(target["cal_json"]).read_text(encoding="utf-8"))
    bf16 = cal.get("bf16", {})
    packs = cal.get("packs", [])
    this_pack = next((p for p in packs if p.get("name") == target["pack_name"]), {})
    n_tok = cal.get("n_eval_tokens", 4088)

    has_dflash = any(p.get("dflash2_tree16_tok_s") for p in packs if "legacy" not in str(p.get("name", "")) and float(p.get("meas_kl_nats", 0.0)) <= 10.0)
    rows = []
    for p in packs:
        if "legacy" in str(p.get("name", "")) or float(p.get("meas_kl_nats", 0.0)) > 10.0:
            continue
        mark = " **(this repo)**" if p.get("name") == target["pack_name"] else ""
        df_cell = f" {p['dflash2_tree16_tok_s']:.1f} tok/s (tau={p.get('dflash2_tree16_tau', 0):.2f}) |" if has_dflash and p.get("dflash2_tree16_tok_s") else (" - |" if has_dflash else "")
        rows.append(
            f"| `{p['name']}`{mark} | {p.get('disk_gib', 0):.3f} GiB | {p.get('avg_dense_bpw', 0):.3f} bpw | "
            f"{p.get('meas_kl_nats', 0):.4f} nats | {p.get('top1_pct', 0):.2f}% | "
            f"{p.get('ppl', 0):.3f} | {p.get('meas_tok_s', 0):.1f} tok/s |{df_cell}"
        )
    table = "\n".join(rows)
    df_hdr = " DFlash-2 TREE16 |" if has_dflash else ""
    df_sep = "---:|" if has_dflash else ""
    df_bullet = ""
    if this_pack.get("dflash2_tree16_tok_s"):
        df_bullet = (
            f"\n- **DFlash-2 Speculative Decode (TREE16, median of 3 prompts):** "
            f"`{this_pack['dflash2_tree16_tok_s']:.1f} tok/s` "
            f"(tau=`{this_pack.get('dflash2_tree16_tau', 0):.2f}`, "
            f"step=`{this_pack.get('dflash2_tree16_step_ms', 0):.2f} ms`, "
            f"trials=`{this_pack.get('dflash2_tree16_trials_tok_s', [])}`)"
        )

    return f"""---
base_model: {target['base_model']}
tags:
  - water
  - trellis2d
  - quantization
  - everett-lagrangian
  - fisher
library_name: water
---

# {target['repo_id']}

Fisher-calibrated **Water Trellis2D (mode=4)** quantization of `{target['base_model']}` using Everett's single-multiplier Lagrangian bit allocation.

## Measured Results (RTX 3090, {n_tok} held-out WikiText-2 tokens)

- **Disk / GPU Weight Size:** `{this_pack.get('disk_gib', 0):.3f} GiB` (avg `{this_pack.get('avg_dense_bpw', 0):.3f} bpw`)
- **Held-Out KL(BF16 || Water):** `{this_pack.get('meas_kl_nats', 0):.4f} nats` (Fisher-predicted: `{this_pack.get('pred_kl_nats', 0):.4f} nats`)
- **Top-1 Token Agreement:** `{this_pack.get('top1_pct', 0):.2f}%`
- **Held-Out Perplexity:** `{this_pack.get('ppl', 0):.3f}` (BF16 reference: `{bf16.get('ppl', 0):.3f}`)
- **CUDA-Graphed Decode Speed (RTX 3090):** `{this_pack.get('meas_tok_s', 0):.1f} tok/s`{df_bullet}

### Full Pareto Sweep on `{target['base_model']}`

| Checkpoint | Disk Size | Avg Rate | Held-Out KL | Top-1 | PPL | RTX 3090 Decode |{df_hdr}
|---|---:|---:|---:|---:|---:|---:|{df_sep}
{table}

## Running with Water

```bash
git clone https://github.com/OhRats-Technologies/stcquant.git
cd stcquant
python -m water.serving.http_api --model-dir /path/to/{target['repo_id'].split('/')[-1]}
```
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--readme-only", action="store_true", help="Upload only README.md to existing HF repos")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    api = HfApi()
    for target in PUBLISH_TARGETS:
        if args.only and target["repo_id"] not in args.only:
            continue
        local_dir = Path(target["local_dir"])
        if not (local_dir / "trellis2d_manifest.json").is_file():
            print(f"[skip] Missing trellis2d_manifest.json in {local_dir}")
            continue

        readme = _build_model_card(target)
        readme_path = local_dir / "README.md"
        if readme_path.exists():
            os.chmod(readme_path, 0o644)
        readme_path.write_text(readme, encoding="utf-8")

        if args.dry_run:
            mode = "README.md" if args.readme_only else "folder"
            print(f"[dry-run] Would upload ({mode}) {local_dir} -> https://huggingface.co/{target['repo_id']}")
            continue

        if args.readme_only:
            print(f"[upload-readme] Updating README.md on https://huggingface.co/{target['repo_id']}...")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=target["repo_id"],
                repo_type="model",
                commit_message=f"Update model card decode speed ({target['pack_name']})",
            )
            print(f"[done] https://huggingface.co/{target['repo_id']}")
            continue

        print(f"[upload] Creating/updating https://huggingface.co/{target['repo_id']} from {local_dir}...")
        api.create_repo(repo_id=target["repo_id"], repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=target["repo_id"],
            repo_type="model",
            commit_message=f"Upload verified Water Trellis2D (mode=4) checkpoint ({target['pack_name']})",
        )
        print(f"[done] https://huggingface.co/{target['repo_id']}")


if __name__ == "__main__":
    main()

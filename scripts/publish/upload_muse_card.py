#!/usr/bin/env python3
"""Update OhRats/Muse-Glimmer-1.5-30B-Water model card, badges, and matched plots in 1 Hub commit."""
import json
import os
import shutil
import statistics
import subprocess
from huggingface_hub import HfApi

REPO_ID = "OhRats/Muse-Glimmer-1.5-30B-Water"
STAGE = "/tmp/water_muse_hub_card_stage"
WATER_JSON = "benchmarks/results/muse_glimmer_water_matched_2x2048.json"
GGUF_JSON = "benchmarks/results/muse_glimmer_matched_baselines.json"
SENS_FD = "/home/fer/water_muse_out/sensitivities_layer_fd.json"


def make_badge(left: str, right: str, right_color: str, out_path: str):
    lw = max(len(left) * 6.8 + 14, 36)
    rw = max(len(right) * 6.8 + 14, 44)
    tw = lw + rw
    lx = lw / 2
    rx = lw + rw / 2
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{tw:.0f}" height="22" role="img" aria-label="{left}: {right}">
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#bbb" stop-opacity=".1"/>
    <stop offset="1" stop-opacity=".1"/>
  </linearGradient>
  <clipPath id="r">
    <rect width="{tw:.0f}" height="22" rx="3" fill="#fff"/>
  </clipPath>
  <g clip-path="url(#r)">
    <rect width="{lw:.0f}" height="22" fill="#374151"/>
    <rect x="{lw:.0f}" width="{rw:.0f}" height="22" fill="{right_color}"/>
    <rect width="{tw:.0f}" height="22" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" text-rendering="geometricPrecision" font-size="11">
    <text x="{lx:.1f}" y="15.5" fill="#010101" fill-opacity=".3">{left}</text>
    <text x="{lx:.1f}" y="14.5" fill="#fff">{left}</text>
    <text x="{rx:.1f}" y="15.5" fill="#010101" fill-opacity=".3">{right}</text>
    <text x="{rx:.1f}" y="14.5" fill="#fff">{right}</text>
  </g>
</svg>'''
    with open(out_path, "w") as f:
        f.write(svg)


def main():
    origin = subprocess.check_output(["git", "remote", "get-url", "origin"], text=True).strip()
    repo_url = origin[:-4] if origin.endswith(".git") else origin
    org_url = repo_url.rsplit("/", 1)[0]

    wdata = json.load(open(WATER_JSON))
    gdata = json.load(open(GGUF_JSON))["gguf_matched"]
    wrows = sorted(wdata["rows"], key=lambda r: -r["total_size_gb"])

    fl_kl = 0.000356
    if os.path.isfile(SENS_FD):
        s = json.load(open(SENS_FD))
        ctrls = [v["ctrl_kl"] for v in s.get("prefixes", {}).values() if v.get("ctrl_kl", 0) > 0]
        if ctrls:
            fl_kl = float(statistics.median(ctrls))

    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(f"{STAGE}/assets/badges", exist_ok=True)

    badges = [
        ("code", "Water Quants", "#0284c7", "code.svg"),
        ("Lean 4", "143 proofs", "#2563eb", "lean4.svg"),
        ("OhRats", "GitHub", "#1e3a8a", "ohrats.svg"),
        ("license", "Apache 2.0", "#16a34a", "license.svg"),
    ]
    for left, right, color, fname in badges:
        make_badge(left, right, color, f"{STAGE}/assets/badges/{fname}")

    for fn in [
        "muse_glimmer_water_wall.png",
        "muse_glimmer_water_wall_dark.png",
        "muse_glimmer_water_excess_kl_wall.png",
        "muse_glimmer_water_excess_kl_wall_dark.png",
    ]:
        shutil.copy2(f"benchmarks/results/{fn}", f"{STAGE}/assets/{fn}")

    # Build combined sorted table (Water + Official NVFP4 + Unsloth UD GGUFs)
    entries = []
    for r in wrows:
        entries.append((
            r["kl_mean"],
            f"| **`{r['name']}`** | **{r['text_size_gb']:.2f} GB** | **{r['total_size_gb']:.2f} GB** | "
            f"**{r['kl_mean']:.5f}** | **{r['kl_p99']:.4f}** | **{r['kl_p999']:.4f}** | **{r['top1_percent']:.2f}%** |",
        ))
    for k in ["NVFP4", "UD-Q4_K_XL", "UD-IQ4_XS", "UD-Q3_K_XL", "UD-Q2_K_XL", "UD-IQ2_XXS"]:
        if k not in gdata or gdata[k].get("kl_mean") is None:
            continue
        r = gdata[k]
        lbl = "`NVFP4` (official)" if k == "NVFP4" else f"`{k}` (Unsloth)"
        entries.append((
            r["kl_mean"],
            f"| {lbl} | {r['text_size_gb']:.2f} GB | {r['total_with_bf16_mmproj_gb']:.2f} GB | "
            f"{r['kl_mean']:.5f} | {r['kl_p99']:.4f} | {r['kl_p999']:.4f} | {r['top1_percent']:.2f}% |",
        ))
    entries.sort(key=lambda x: x[0])

    table_lines = [
        "| Model / Tier | Text Size | Total Size (+3.85 GB Vision) | Mean KL vs. BF16 | p99 KL | p99.9 KL | Top-1 Agreement |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ] + [line for _, line in entries]
    table_md = "\n".join(table_lines)

    readme = f"""---
base_model: meta-models/Muse-Glimmer-1.5-30B
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
  - quantization
  - water-quants
  - mixed-precision
  - ectcq
  - rans
  - muse-glimmer
  - multimodal
  - ohrats
---

## Muse-Glimmer-1.5-30B: Water Quants

<p align="center">
  <strong>Reverse water-filling quantizations</strong> of <code>meta-models/Muse-Glimmer-1.5-30B</code> (dense 30B multimodal VLM, BF16 source), produced with per-tensor Rademacher-Score Fisher allocation, Cauchy-Schwarz diagonal preconditioning, two-sided permuted RHT, Anisotropic Fisher debiasing, and <strong>256-state (nu = 8) ECTCQ-rANS</strong>. All 3.85 GB of vision tower and vision adapter weights are preserved verbatim in BF16.
</p>

<div style="display: flex; justify-content: center; align-items: center; gap: 6px; flex-wrap: wrap; margin: 12px 0;">
  <a href="{repo_url}"><img src="assets/badges/code.svg" alt="Code" style="display: inline-block; margin: 0;"/></a>
  <a href="{repo_url}/tree/main/Water"><img src="assets/badges/lean4.svg" alt="Lean 4 Proofs" style="display: inline-block; margin: 0;"/></a>
  <a href="{org_url}"><img src="assets/badges/ohrats.svg" alt="OhRats GitHub" style="display: inline-block; margin: 0;"/></a>
  <a href="{repo_url}/blob/main/LICENSE"><img src="assets/badges/license.svg" alt="Apache 2.0" style="display: inline-block; margin: 0;"/></a>
</div>

![Muse-Glimmer-1.5-30B Water Quants vs. Unsloth UD GGUF & Official NVFP4](assets/muse_glimmer_water_wall.png)

## Benchmark Comparison vs. Official NVFP4 & Unsloth UD GGUF

Evaluated on the matched 2,046-token held-out WikiText-2 test split (`2x2048` protocol) against the BF16 reference (`meta-models/Muse-Glimmer-1.5-30B`). Unsloth GGUF total sizes add the matching `3.85 GB` BF16 `mmproj` file for an apples-to-apples comparison.

{table_md}

## Floor-Subtracted Rate-Distortion Wall

Subtracting the measured BF16 1-ULP floor (`{fl_kl:.6f}`) isolates quantization distortion across the full bitrate ladder:

![Muse-Glimmer-1.5-30B Water Quants Floor-Subtracted Wall](assets/muse_glimmer_water_excess_kl_wall.png)

## Fast Serving Checkpoints (Water Trellis2D + DFlash-2)

For real-time Tensor Core inference on a single `24 GB` GPU (e.g., RTX 3090), this repository also includes `trellis2d-12g` (1-sided RHT + per-row scaled `3.0/4.0 bpw` 2D Bitshift-Trellis LUT, `3.677 bpw` avg, `14.90 GB` on disk / `15.12 GB` VRAM) paired with `dflash2-trellis2d-3bpw` (`1.21 GB`, `3.0 bpw` DFlash-2 block-diffusion drafter).

| Serving Checkpoint | Avg Rate | Mean KL (`2x2048`) | Top-1 | Top-5 | RTX 3090 Prefill (`2048` tok) | RTX 3090 Live Coding Decode (`TREE16`) | Steady VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`trellis2d-12g` + `dflash2-trellis2d-3bpw`** | **`3.677 bpw`** | **`0.04195`** | **`91.69%`** | **`99.76%`** | **`1,523.6 tok/s`** | **`124.7 tok/s`** (`tau = 5.05`) | **`16.16 GB`** |

```bash
huggingface-cli download OhRats/Muse-Glimmer-1.5-30B-Water \
    --include "trellis2d-12g/*" "dflash2-trellis2d-3bpw/*" --local-dir ./muse-water

PYTHONPATH=. python scripts/serve_water.py \
    --model-dir ./muse-water/trellis2d-12g \
    --draft-dir ./muse-water/dflash2-trellis2d-3bpw \
    --host 0.0.0.0 --port 8000
```

## Method

| Component | Description |
|---|---|
| **O(1)-Pass Rademacher-Score Fisher** ([code]({repo_url}/blob/main/scripts/pack/water_probe_lm.py), [proof]({repo_url}/blob/main/Water/Allocation/Lagrangian.lean)) | Exact per-tensor Fisher trace estimation via Gram-matrix contraction with zero external calibration data. |
| **Cauchy-Schwarz Preconditioning + Two-Sided Permuted RHT** ([code]({repo_url}/blob/main/water/codecs/rht.py), [proofs]({repo_url}/blob/main/Water/Codec/Preconditioning.lean)) | Closed-form channel scaling `d*_j = sqrt(s_j / c_j)` combined with `H_N P_N (W diag(d*)) P_K H_K` orthogonal mixing, mapping every matrix to an isotropic Gaussian channel. |
| **Anisotropic Fisher Debiasing + ECTCQ-rANS (`nu = 8`)** ([code]({repo_url}/blob/main/water/codecs/quantize.py), [proofs]({repo_url}/blob/main/Water/Codec/TestChannel.lean)) | Zero-bit radial debiasing (`alpha = 1 / (1 - rho)`) with convex `rho / (1 - rho)` allocation barrier and bit-exact GPU-verified 256-state ECTCQ-rANS coding. |

Developed by [OhRats Technologies]({org_url}).
"""
    with open(f"{STAGE}/README.md", "w") as f:
        f.write(readme)

    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=STAGE,
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update Muse-Glimmer-1.5-30B Water Quants model card and matched comparison plots",
    )
    print(f"Uploaded model card + badges + plots to https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()

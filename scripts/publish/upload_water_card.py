#!/usr/bin/env python3
"""Upload the Water Quants model card, banner, SVG badges, and plots in 1 single Hub commit."""
import os
import shutil
import subprocess
from huggingface_hub import HfApi

REPO_ID = "OhRats/Qwen4-35B-A3B-Water"
STAGE = "/tmp/water_hub_card_stage"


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

    if os.path.exists(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(f"{STAGE}/assets/badges", exist_ok=True)

    badges = [
        ("code", "Water Quants", "#0284c7", "code.svg"),
        ("Lean 4", "1,035 proofs", "#2563eb", "lean4.svg"),
        ("OhRats", "GitHub", "#1e3a8a", "ohrats.svg"),
        ("license", "Apache 2.0", "#16a34a", "license.svg"),
    ]
    for left, right, color, fname in badges:
        make_badge(left, right, color, f"{STAGE}/assets/badges/{fname}")

    shutil.copy2("benchmarks/results/qwen4_water_banner.png", f"{STAGE}/assets/banner.png")
    for fn in [
        "qwen4_pareto_wall.png",
        "qwen4_pareto_wall_dark.png",
        "qwen4_water_excess_kl_wall.png",
        "qwen4_water_excess_kl_wall_dark.png",
    ]:
        shutil.copy2(f"benchmarks/results/{fn}", f"{STAGE}/assets/{fn}")

    readme = f"""---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
tags:
  - quantization
  - water-quants
  - mixed-precision
  - ectcq
  - rans
  - qwen4
  - ohrats
---

<p align="center">
  <img src="assets/banner.png" alt="Qwen4-35B-A3B Water Quants" width="100%"/>
</p>

## Qwen4-35B-A3B: Water Quants

<p align="center">
  <strong>Reverse water-filling quantizations</strong> of a 35B-parameter, 256-expert hybrid-attention MoE, produced with <strong>Probit-MM</strong> allocation and <strong>256-state (nu = 8) ECTCQ-rANS</strong>.
</p>

<div style="display: flex; justify-content: center; align-items: center; gap: 6px; flex-wrap: wrap; margin: 12px 0;">
  <a href="{repo_url}"><img src="assets/badges/code.svg" alt="Code" style="display: inline-block; margin: 0;"/></a>
  <a href="{repo_url}/tree/main/Water"><img src="assets/badges/lean4.svg" alt="Lean 4 Proofs" style="display: inline-block; margin: 0;"/></a>
  <a href="{org_url}"><img src="assets/badges/ohrats.svg" alt="OhRats GitHub" style="display: inline-block; margin: 0;"/></a>
  <a href="{repo_url}/blob/main/LICENSE"><img src="assets/badges/license.svg" alt="Apache 2.0" style="display: inline-block; margin: 0;"/></a>
</div>

> ***Recommended:*** *We recommend **`water-20.6g`** for 24 GB GPUs (beats `UD-Q4_K_XL` at 1.74x smaller size) and **`water-34.4g`** for maximum fidelity (beats `UD-Q8_K_XL` at 1.80x smaller size). For 16 GB GPUs, **`water-13.9g`** beats `UD-Q2_K_XL` at nearly half the size; when memory is tight, **`water-10g`** beats `UD-IQ2_XS` at 2.40x smaller size, down to **`water-8g`** as the smallest build.*

![Qwen4-35B-A3B Water Quants vs. Unsloth UD GGUF](assets/qwen4_pareto_wall.png)

## Benchmark Comparison vs. Unsloth UD GGUF

Evaluated on the matched 2,046-token WikiText protocol against the stored BF16 reference logits (BF16 cross-kernel floor: `KL = 0.02424`, `Top-1 = 93.35%`). All bytes are counted in the reported model sizes.

| Water Quant Tier | Water Size | Matched Unsloth Tier | Unsloth Size | Size Advantage | Water KL (vs. BF16) | Unsloth KL (vs. BF16) | Water Top-1 | Unsloth Top-1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`water-37.5g`** | **37.70 GB** | BF16 Floor / `UD-Q8_K_XL` | 62.29 GB | **1.65x smaller** | **0.02441** | 0.02611 | **92.96%** | 92.82% |
| **`water-34.4g`** | **34.65 GB** | **`UD-Q8_K_XL`** (beats) | 62.29 GB | **1.80x smaller** | **0.02511** | 0.02611 | **92.82%** | 92.82% |
| **`water-30.4g`** | **30.71 GB** | **`UD-Q6_K_XL`** (beats) | 52.21 GB | **1.70x smaller** | **0.03151** | 0.03202 | **92.47%** | 91.89% |
| **`water-24.6g`** | **24.85 GB** | **`UD-Q5_K_XL`** (matched) | 43.20 GB | **1.74x smaller** | 0.03462 | 0.03434 | **91.98%** | 91.45% |
| **`water-20.6g`** | **20.84 GB** | **`UD-Q4_K_XL`** (beats) | 36.24 GB | **1.74x smaller** | **0.04206** | 0.04354 | **91.40%** | 90.47% |
| **`water-18.6g`** | **19.40 GB** | **`UD-Q3_K_XL`** (beats+) | 30.88 GB | **1.59x smaller** | **0.05179** | 0.06575 | **89.98%** | 89.20% |
| **`water-16.5g`** | **17.13 GB** | **`UD-Q3_K_XL`** (beats) | 30.88 GB | **1.80x smaller** | **0.05807** | 0.06575 | **89.69%** | 89.20% |
| **`water-13.9g`** | **14.32 GB** | **`UD-Q2_K_XL`** (beats) | 27.68 GB | **1.93x smaller** | **0.08046** | 0.10844 | **88.22%** | 86.41% |
| **`water-10g`** | **10.19 GB** | **`UD-IQ2_XS`** (beats) | 24.47 GB | **2.40x smaller** | **0.14493** | 0.17300 | **84.51%** | 82.85% |
| **`water-8g`** | **8.20 GB** | Ultra-compact (< `IQ2_XS`) | 24.47 GB | **2.98x smaller** | 0.20241 | 0.17300 | 80.69% | 82.85% |

## Floor-Subtracted Rate-Distortion Wall

Subtracting the irreducible BF16 cross-kernel disagreement (`0.02424`) isolates true quantization distortion across the full bitrate range:

![Qwen4-35B-A3B Water Quants Floor-Subtracted Wall](assets/qwen4_water_excess_kl_wall.png)

## Method

> ***Method summary.*** *Reverse water-filling (Probit-MM) assigns exact bitrates across every trunk tensor, routed expert, and Engram table under a total byte budget; 256-state (nu = 8) ECTCQ-rANS encodes each tensor to its assigned rate with bit-exact GPU round-trip verification. No private calibration datasets and no closed-source algorithms are used.*

| Method | Description |
|---|---|
| **Reverse Water-Filling (Probit-MM)** ([code]({repo_url}/blob/main/water/planning/plan.py), [proofs]({repo_url}/blob/main/Water/Allocation/Lagrangian.lean)) | One-multiplier Lagrangian allocation derived from Fisher-Rao energy sensitivity and a 1-parameter Probit-Margin MoE routing law, solved in 4 Majorize-Minimize tangent iterations. Replaces heuristic gap rules and per-layer tuning tables with formally verified optimality conditions. |
| **ECTCQ-rANS (`nu = 8`)** ([code]({repo_url}/blob/main/water/codecs/rans.py)) | 256-state Entropy-Constrained Trellis Coded Quantization with Ungerboeck coset partitioning and conditional rANS entropy coding. Packed and verified bit-exact on GPU via NVRTC/Triton kernels. |

Developed by [OhRats Technologies]({org_url}).
"""
    with open(f"{STAGE}/README.md", "w") as f:
        f.write(readme)

    api = HfApi()
    api.upload_folder(
        folder_path=STAGE,
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Redesign Water Quants model card with banner, badges, and clean method summary",
    )
    print("Uploaded redesigned model card + banner + badges + plots in 1 single commit to", REPO_ID)


if __name__ == "__main__":
    main()

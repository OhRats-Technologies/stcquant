# OPQuant (`opq`) - OhRats Pack Quantization

Formally verified asymmetric KV-cache and tensor pack quantization (`FWHT-256` + `K4` exact `q4_0` + `V2-Voronoi` integer-ratio `{-10, -3, +3, +10} * d` + per-row `Q8` sparse indexer).

## Overview

OPQuant exploits the structural asymmetry between Keys and Values in long-context attention:

1. **Orthonormal `FWHT-256` rotation:** Spreads outlier energy across 256 coordinates while preserving inner products and head RMS exactly.
2. **Keys (`q4_0`, 144 B/head):** Kept at 4-bit block-32 precision to survive $\sqrt{2 \ln N}$ softmax extreme-value noise up to 1M tokens.
3. **Values (`V2-Voronoi`, 68 B/head):** Compressed to 2-bit RMS-scaled Gaussian Lloyd-Max Voronoi centroids using exact `int8_t` integer ratios `{-10, -3, +3, +10} * d` (`d = 0.15104176 * rms`, `< 0.00011%` squared-centroid gap vs. continuous Lloyd-Max) that execute directly on INT8 Tensor Cores without floating-point lookup tables.
4. **Sparse Indexer (`Q8`, 132 B/block):** Per-row INT8 compression of 128-dim pooled indexer keys (`-0.93 GiB` at 1M tokens).

At `1,048,576` tokens on `Qwen4-35B-A3B` (RTX 3090, 24 GB VRAM), OPQuant achieves `3.31` actual packed KV bits/element (`4.73 GiB` total QSA state vs. `7.14 GiB` in `q4_0`), enabling 100% VRAM-resident 1M-token serving with all `10,240` experts and MTP active.

## Repository Layout

* `OPQ/AsymmetricVoronoiKV.lean` - 13 Lean 4 theorems (softmax bounds, Key bit-width lower bound, $N$-independent Value convexity contraction, FWHT invariance, Voronoi optimality, Q8 indexer ranking, 1M byte certificate).
* `OPQ/AsymmetricDistortionBounds.lean` - 9 Lean 4 theorems (optimal asymmetric bit allocation beating symmetric quantization by $2\sqrt{\gamma}/(\gamma+1)$, Pythagorean centroid-perturbation certificate for `{-10, -3, +3, +10} * d`, FWHT inner-product distortion, and direct `K4` vs. QJL-split dominance).
* `patches/` - Strata `0.1.74.2` CUDA/C++ diff (`strata_opquant.diff`) and `idx_q8.hpp`.
* `benchmarks/` - Evaluation scripts and RTX 3090 JSON results (64K, 640K, 1M NIAH/Math/Conv, AA-LCR v1.1, and RULER 128K).

## Verify Lean 4 Proofs

```bash
lake build OPQ
```

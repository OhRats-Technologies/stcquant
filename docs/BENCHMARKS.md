# Canonical RTX 3090 Benchmarks (`benchmarks/results/canonical_sstcq_3090.json`)

All results below were generated from scratch on a single NVIDIA GeForce RTX 3090 (24.0 GiB VRAM) via `benchmarks/bench_canonical_sstcq.py` using the unified `opq` library (`SS-TCQ`, zero lookup tables, zero calibration data, zero exact attention sinks). Prior competitor measurements on identical splits are preserved in `benchmarks/results/competitor_baselines_3090.json`.

## Track 1: Synthetic `N(0, I_D)` Shannon-Gap Scaling (`SS-TCQ`, Fixed Rate)

Measured `C = MSE * 4^R` and `gap_db = 10 log10(C)` against Shannon's Gaussian rate-distortion bound `4^(-R)`:

| `D` | `S` | `R=1b` | `R=2b` | `R=3b` | `R=4b` | `R=5b` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `64` | `1.1641` (`+0.66 dB`) | `1.1093` (`+0.45 dB`) | `1.0662` (`+0.28 dB`) | `1.0459` (`+0.20 dB`) | `1.0353` (`+0.15 dB`) |
| `128` | `16` | `1.1433` (`+0.58 dB`) | `1.1083` (`+0.45 dB`) | `1.0861` (`+0.36 dB`) | `1.0756` (`+0.32 dB`) | `1.0716` (`+0.30 dB`) |
| `128` | `64` | `1.1316` (`+0.54 dB`) | `1.0935` (`+0.39 dB`) | `1.0673` (`+0.28 dB`) | `1.0549` (`+0.23 dB`) | `1.0490` (`+0.21 dB`) |
| `128` | `256` | `1.1334` (`+0.54 dB`) | `1.0926` (`+0.38 dB`) | `1.0663` (`+0.28 dB`) | `1.0543` (`+0.23 dB`) | `1.0501` (`+0.21 dB`) |
| `256` | `64` | `1.1067` (`+0.44 dB`) | `1.0815` (`+0.34 dB`) | `1.0685` (`+0.29 dB`) | `1.0604` (`+0.26 dB`) | `1.0564` (`+0.24 dB`) |
| `1536` | `64` | `1.0746` (`+0.31 dB`) | `1.0710` (`+0.30 dB`) | `1.0689` (`+0.29 dB`) | `1.0676` (`+0.28 dB`) | N/A |

## Track 2: `OpenAI3-1536` Vector Search (100K Train / 1K Query, Unbiased `s_ip`)

10-seed dense Haar-1536 (`seeds 101..110`) and 3-seed zero-matrix 2-stage Kronecker `H_3 x H_512`:

| Method | Exact `R` | `K_max` | Haar `D_prod` | Haar R@1 | Haar R@10 | High-IP Bias | `H_3 x H_512` `D_prod` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SS-TCQ-16` | `0.9993b` | `530` | `2.4451e-4 +- 1.13e-7` | `79.62%` | `99.92%` | `+1.12e-5` | `2.4456e-4` |
| `SS-TCQ-64` | `0.9993b` | `530` | `2.3695e-4 +- 1.44e-7` | `80.30%` | `99.89%` | `-6.20e-6` | `2.3697e-4` |
| `SS-TCQ-16` | `2.0000b` | `2701` | `4.7408e-5 +- 1.74e-8` | `90.35%` | `100.00%` | `-9.23e-7` | `4.7398e-5` |
| `SS-TCQ-64` | `2.0000b` | `2701` | `4.6218e-5 +- 2.92e-8` | `91.10%` | `100.00%` | `+4.32e-7` | `4.6227e-5` |
| `SS-TCQ-16` | `3.0000b` | `11382` | `1.1210e-5 +- 6.71e-9` | `95.06%` | `100.00%` | `-4.82e-7` | `1.1214e-5` |
| `SS-TCQ-64` | `3.0000b` | `11382` | `1.0939e-5 +- 4.51e-9` | `95.64%` | `100.00%` | `-1.15e-6` | `1.0943e-5` |
| `SS-TCQ-16` | `4.0000b` | `46107` | `2.7641e-6 +- 8.04e-10` | `97.41%` | `100.00%` | `+3.32e-7` | `2.7627e-6` |
| `SS-TCQ-64` | `4.0000b` | `46107` | `2.6968e-6 +- 1.64e-9` | `97.66%` | `100.00%` | `-6.43e-7` | `2.6977e-6` |

## Track 3: Paired 0-Exact-Sink Dense LLMs (8K WikiText-103 & 4K GSM8K)

| Model | Tag | Method | Packed bpe | WT8K KL | WT8K PPL | GSM4K KL | GSM4K PPL |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `3.10b` | Rank-WF E8 | `3.098` | `0.05279` | `10.336` | `0.03020` | `2.693` |
| `Qwen3-4B` | `3.10b` | `SS-TCQ-16` (unif) | `3.094` | `0.03381` | `10.297` | `0.02159` | `2.679` |
| `Qwen3-4B` | `3.10b` | `SS-TCQ-64` (unif) | `3.094` | `0.02962` | `10.332` | `0.02260` | `2.649` |
| `Qwen3-4B` | `3.56b` | Rank-WF E8 | `3.556` | `0.01951` | `10.341` | `0.01343` | `2.674` |
| `Qwen3-4B` | `3.56b` | `SS-TCQ-16` (unif) | `3.555` | `0.01462` | `10.502` | `0.00953` | `2.702` |
| `Qwen3-4B` | `3.56b` | `SS-TCQ-64` (unif) | `3.555` | `0.01229` | `10.400` | `0.01064` | `2.701` |
| `Qwen3-4B` | `4.11b` | Rank-WF E8 | `4.107` | `0.01000` | `10.387` | `0.00736` | `2.722` |
| `Qwen3-4B` | `4.11b` | `SS-TCQ-16` (unif) | `4.102` | `0.00643` | `10.341` | `0.00517` | `2.705` |
| `Qwen3-4B` | `4.11b` | `SS-TCQ-64` (unif) | `4.102` | `0.00741` | `10.408` | `0.00471` | `2.731` |
| `Llama-3.1-8B` | `3.07b` | Rank-WF E8 | `3.070` | `0.03559` | `7.932` | `0.03473` | `2.901` |
| `Llama-3.1-8B` | `3.07b` | `SS-TCQ-16` (unif) | `3.066` | `0.02282` | `7.851` | `0.02299` | `2.885` |
| `Llama-3.1-8B` | `3.07b` | `SS-TCQ-64` (unif) | `3.066` | `0.02218` | `7.824` | `0.01819` | `2.877` |
| `Llama-3.1-8B` | `3.61b` | Rank-WF E8 | `3.607` | `0.01533` | `7.792` | `0.01346` | `2.856` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-16` (unif) | `3.602` | `0.00965` | `7.758` | `0.00845` | `2.864` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-64` (unif) | `3.602` | `0.00913` | `7.741` | `0.00876` | `2.855` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-64` (Fisher) | `3.604` | `0.00843` | `7.745` | `0.00889` | `2.859` |
| `Llama-3.1-8B` | `4.01b` | Rank-WF E8 | `4.010` | `0.00839` | `7.726` | `0.00865` | `2.861` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-16` (unif) | `4.008` | `0.00588` | `7.733` | `0.00536` | `2.861` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-64` (unif) | `4.008` | `0.00549` | `7.723` | `0.00516` | `2.849` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-64` (Fisher) | `4.006` | `0.00521` | `7.696` | `0.00477` | `2.864` |

## Track 4: 1M-Token (`1,048,576`) `SS-TCQ` Scale & Retrieval (`K ~3.50b`, `V ~2.00b`, `2.875` Packed bpe)

* **Actual 1M-row x `D=128` stream size:** `46.00 MiB` (`SS-TCQ-64` at `2.875` packed bpe) vs. `256.00 MiB` (BF16).
* **Full `36 x 8 x 128` K+V layout across `1,048,576` tokens:** `25.88 GiB` (`SS-TCQ-64`) vs. `144.00 GiB` (BF16) — **`118.12 GiB` (`82.03%`) smaller**, though **above 24.0 GiB VRAM** unless paged/streamed (a `20,480`-cell/layer resident VRAM window across `36 x 8 x 128` is **`0.505 GiB`**).
* **1M Quantization Latency (`fast_radius=True`, RTX 3090):** `0.35s` (`3.03 M vecs/s` across `1,048,576` vectors).
* **1M Needle Retrieval (`16` planted needles across `1,048,576` tokens):** `16/16` top-1 recall (`0.99585` mean cosine).

# Canonical RTX 3090 Benchmarks (`benchmarks/results/canonical_sstcq_3090.json`)

All results below were generated from scratch on a single NVIDIA GeForce RTX 3090 (24.0 GiB VRAM) via `benchmarks/bench_canonical_sstcq.py` using the unified boolean-free `opq` library (`C* = {+1, -1} * C_TB`, `tol_delta = 0.0` exact Dual-Split Viterbi, zero lookup tables, zero calibration data, zero heuristic fast modes, zero exact attention sinks). Prior competitor measurements on identical splits are preserved in `benchmarks/results/competitor_baselines_3090.json`.

## Track 1: Synthetic `N(0, I_D)` Shannon-Gap Scaling (Canonical `C*`, Fixed Rate)

Measured `C = MSE * 4^R` and `gap_db = 10 log10(C)` relative to asymptotic `4^(-R)` (negative values reflect finite-`D` antipodal spherical-cap tightening; all entries lie strictly above `SphLB_2`):

| `D` | `S` | `R=1b` | `R=2b` | `R=3b` | `R=4b` | `R=5b` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `16` | `1.0791` (`+0.331 dB`) | `1.0458` (`+0.194 dB`) | `1.0123` (`+0.053 dB`) | `0.9925` (`-0.033 dB`) | `0.9738` (`-0.115 dB`) |
| `64` | `64` | `1.0683` (`+0.287 dB`) | `1.0327` (`+0.140 dB`) | `0.9995` (`-0.002 dB`) | `0.9784` (`-0.095 dB`) | `0.9618` (`-0.169 dB`) |
| `128` | `16` | `1.0875` (`+0.364 dB`) | `1.0638` (`+0.269 dB`) | `1.0446` (`+0.189 dB`) | `1.0330` (`+0.141 dB`) | `1.0234` (`+0.101 dB`) |
| `128` | `64` | `1.0719` (`+0.301 dB`) | `1.0459` (`+0.195 dB`) | `1.0255` (`+0.109 dB`) | `1.0129` (`+0.056 dB`) | `1.0039` (`+0.017 dB`) |
| `128` | `256` | `1.0599` (`+0.253 dB`) | `1.0336` (`+0.143 dB`) | `1.0134` (`+0.058 dB`) | `1.0000` (`+0.000 dB`) | `0.9913` (`-0.038 dB`) |
| `256` | `64` | `1.0708` (`+0.297 dB`) | `1.0534` (`+0.226 dB`) | `1.0427` (`+0.181 dB`) | `1.0353` (`+0.151 dB`) | `1.0310` (`+0.133 dB`) |
| `1536` | `64` | `1.0649` (`+0.273 dB`) | `1.0623` (`+0.263 dB`) | `1.0611` (`+0.257 dB`) | `1.0599` (`+0.253 dB`) | N/A |

## Track 2: `OpenAI3-1536` Vector Search (100K Train / 1K Query, Unbiased `s_ip`)

10-seed dense Haar-1536 (`seeds 101..110`) and 3-seed zero-matrix 2-stage Kronecker `H_3 x H_512`:

| Method | Exact `R` | `K_max` | Haar `D_prod` | Haar R@1 | Haar R@10 | High-IP Bias | `H_3 x H_512` `D_prod` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SS-TCQ-16` | `0.9993b` | `530` | `2.4109e-4 +- 9.56e-8` | `80.21%` | `99.88%` | `-3.05e-6` | `2.4109e-4` |
| `SS-TCQ-64` | `0.9993b` | `530` | `2.3403e-4 +- 7.95e-8` | `80.63%` | `99.92%` | `-2.23e-6` | `2.3411e-4` |
| `SS-TCQ-16` | `2.0000b` | `2701` | `4.6925e-5 +- 2.34e-8` | `90.60%` | `100.00%` | `+2.84e-6` | `4.6933e-5` |
| `SS-TCQ-64` | `2.0000b` | `2701` | `4.5821e-5 +- 1.57e-8` | `91.06%` | `100.00%` | `+5.25e-6` | `4.5834e-5` |
| `SS-TCQ-16` | `3.0000b` | `11382` | `1.1112e-5 +- 5.53e-9` | `95.00%` | `100.00%` | `+1.80e-6` | `1.1107e-5` |
| `SS-TCQ-64` | `3.0000b` | `11382` | `1.0858e-5 +- 6.86e-9` | `95.56%` | `100.00%` | `-2.17e-6` | `1.0861e-5` |
| `SS-TCQ-16` | `4.0000b` | `46107` | `2.7392e-6 +- 1.47e-9` | `97.38%` | `100.00%` | `+1.49e-7` | `2.7386e-6` |
| `SS-TCQ-64` | `4.0000b` | `46107` | `2.6774e-6 +- 1.59e-9` | `97.36%` | `100.00%` | `-7.29e-7` | `2.6772e-6` |

## Track 3: Paired 0-Exact-Sink Dense LLMs (8K WikiText-103 & 4K GSM8K)

| Model | Tag | Method | Packed bpe | WT8K KL | WT8K PPL | GSM4K KL | GSM4K PPL |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `3.10b` | `SS-TCQ-16` (unif) | `3.090` | `0.03116` | `10.480` | `0.01991` | `2.655` |
| `Qwen3-4B` | `3.10b` | `SS-TCQ-64` (unif) | `3.090` | `0.03193` | `10.279` | `0.02196` | `2.642` |
| `Qwen3-4B` | `3.10b` | `SS-TCQ-64` (Fisher) | `3.091` | `0.03087` | `10.473` | `0.02197` | `2.666` |
| `Qwen3-4B` | `3.56b` | `SS-TCQ-16` (unif) | `3.551` | `0.01302` | `10.470` | `0.00865` | `2.677` |
| `Qwen3-4B` | `3.56b` | `SS-TCQ-64` (unif) | `3.551` | `0.01153` | `10.410` | `0.00897` | `2.698` |
| `Qwen3-4B` | `3.56b` | `SS-TCQ-64` (Fisher) | `3.551` | `0.01389` | `10.390` | `0.00993` | `2.678` |
| `Qwen3-4B` | `4.11b` | `SS-TCQ-16` (unif) | `4.102` | `0.00648` | `10.335` | `0.00447` | `2.707` |
| `Qwen3-4B` | `4.11b` | `SS-TCQ-64` (unif) | `4.102` | `0.00611` | `10.343` | `0.00487` | `2.685` |
| `Qwen3-4B` | `4.11b` | `SS-TCQ-64` (Fisher) | `4.101` | `0.00663` | `10.372` | `0.00519` | `2.704` |
| `Llama-3.1-8B` | `3.07b` | `SS-TCQ-16` (unif) | `3.066` | `0.02161` | `7.849` | `0.01724` | `2.867` |
| `Llama-3.1-8B` | `3.07b` | `SS-TCQ-64` (unif) | `3.066` | `0.02096` | `7.832` | `0.01703` | `2.866` |
| `Llama-3.1-8B` | `3.07b` | `SS-TCQ-64` (Fisher) | `3.066` | `0.02268` | `7.921` | `0.01718` | `2.868` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-16` (unif) | `3.590` | `0.00971` | `7.734` | `0.00843` | `2.861` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-64` (unif) | `3.590` | `0.00893` | `7.717` | `0.00864` | `2.861` |
| `Llama-3.1-8B` | `3.61b` | `SS-TCQ-64` (Fisher) | `3.591` | `0.00804` | `7.722` | `0.00836` | `2.858` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-16` (unif) | `4.004` | `0.00546` | `7.719` | `0.00496` | `2.859` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-64` (unif) | `4.004` | `0.00534` | `7.706` | `0.00495` | `2.849` |
| `Llama-3.1-8B` | `4.01b` | `SS-TCQ-64` (Fisher) | `4.006` | `0.00521` | `7.714` | `0.00509` | `2.857` |

## Track 4: 1M-Token (`1,048,576`) `SS-TCQ` Scale & Retrieval (`K = 3.50b`, `V = 2.00b`, `2.875` Packed bpe)

* **Actual 1M-row x `D=128` K+V stream size:** `92.0 MiB` (`SS-TCQ-64` at `2.875` packed bpe) vs. `512.0 MiB` (BF16).
* **Full `36 x 8 x 128` K+V layout across `1,048,576` tokens:** `25.88 GiB` (`SS-TCQ-64`) vs. `144.00 GiB` (BF16), saving `118.12 GiB` (`82.03%`). A `20,480`-cell/layer resident VRAM window across `36 x 8 x 128` is `0.505 GiB`.
* **1M Quantization Latency (exact Theorem-2 solver, `tol_delta = 0.0`, RTX 3090):** `2.212s` (`0.47 M vecs/s` across `1,048,576` vectors, zero fast-radius heuristics).
* **1M Needle Retrieval (`16` planted needles across `1,048,576` tokens):** `16/16` top-1 recall (`0.996004` mean cosine).

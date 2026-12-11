# OPQuant Benchmark Records (RTX 3090 24 GB)

Generated: 2026-12-11 10:39:51 

## 1. Qwen4-35B-A3B (MoE Sparse QSA, 100% VRAM Resident on RTX 3090)

### 1A. NIAH + Buried Math ($549) + Conversation Recall (64K to 1,040,000 Tokens)

| Run Tag | KV Format | Prompt Tokens | Free VRAM (MTP) | Prefill (tok/s) | Decode (tok/s) | Needles | Math ($549) | Conv |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `640k_q4_maxvram` | Baseline `q4_0` (`K4/V4` + FP32 idx) | 640,000 | 528 MiB | 1,320.7 | 151.0 | 3/3 | PASS | 5/5 |
| `640k_q3_vram` | Uniform `q3_0` (`K3/V3` + FP32 idx) | 640,000 | 1,390 MiB | 1,252.7 | 212.9 | 0/3 | FAIL | 0/5 |
| `1m_opt1_q2_vram` | Uniform `q2_0` (`K2/V2` + FP32 idx) | 1,040,000 | 210 MiB | 1,429.1 | 94.0 | 0/3 | FAIL | 0/5 |
| `640k_akvq_k4v2` | `OPQuant` KV only (`K4/V2-Voronoi`) | 640,000 | 1,556 MiB | 1,311.4 | 148.4 | 3/3 | PASS | 5/5 |
| `1m_akvq_1m_q8idx` | Full `OPQuant` (`K4/V2-Voronoi` + Q8 idx) | 1,040,000 | 215 MiB | 1,174.2 | 118.9 | 3/3 | PASS | 5/5 |

### 1B. Qwen4-35B-A3B RULER Scaling (`max_new=2048`, `MK-NIAH`, `VT-5hop`, `FWE-Top3`)

| Context | Engine | MK-NIAH | VT-5hop | FWE-Top3 | Prefill (s) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 128K (121K tok) | `q4_0` | 100.0% | 100.0% | 100.0% | 82.6s |
| 128K (121K tok) | `opquant` | 100.0% | 100.0% | 100.0% | 82.9s |
| 512K (487K tok) | `q4_0` | 100.0% | 100.0% | 100.0% | 356.2s |
| 512K (487K tok) | `opquant` | 100.0% | 100.0% | 100.0% | 364.2s |
| 1M (955,175 tok) | `q4_0` | OOM | OOM | OOM | OOM |
| 1M (955,175 tok) | `opquant` | 100.0% | 100.0% | 100.0% | 800.6s |

## 2. Dense GQA Head-to-Head vs. Competition (`Qwen/Qwen3-4B-Instruct-2507` on `NVIDIA GeForce RTX 3090`)

### 2A. WikiText-103 Streaming Perplexity & Exact Token KL Divergence (8,192 tokens)

| Method | Packed bpe | PPL | PPL Delta | Mean KL vs BF16 | Top-1 Token Agree |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 16.000 | 10.3989 | +0.0000 | 0.00000 | 100.00% |
| `opquant` | 3.313 | 10.5594 | +0.1605 | 0.07007 | 88.42% |
| `opquant_rev` | 3.313 | 58.9299 | +48.5310 | 2.05778 | 43.86% |
| `uniform_fwht_q3` | 3.500 | 13.5309 | +3.1320 | 0.33247 | 77.91% |
| `turboquant_prod_3.5` | 3.500 | 3734.6341 | +3724.2352 | 6.29475 | 7.91% |
| `turboquant_prod_3.0` | 3.000 | 6223.0822 | +6212.6833 | 6.79254 | 5.83% |
| `turboquant_prod_2.5` | 2.500 | 5567.5500 | +5557.1511 | 6.68243 | 7.62% |
| `kivi_2b` | 2.500 | 12.2979 | +1.8990 | 0.23658 | 79.63% |
| `polykv_k8v3` | 5.500 | 10.4320 | +0.0331 | 0.01129 | 95.29% |

### 2B. GSM8K Math Reasoning (100 Problems, Greedy `max_new=512`)

| Method | Packed bpe | Accuracy | Correct / Total | Avg Out Tokens |
| :--- | :---: | :---: | :---: | :---: |
| `bf16` | 16.000 | 93.0% | 93/100 | 277.7 |
| `opquant` | 3.313 | 82.0% | 82/100 | 317.4 |
| `opquant_rev` | 3.313 | 2.0% | 2/100 | 501.9 |
| `uniform_fwht_q3` | 3.500 | 58.0% | 58/100 | 371.4 |
| `turboquant_prod_3.5` | 3.500 | 0.0% | 0/100 | 512.0 |
| `turboquant_prod_3.0` | 3.000 | 0.0% | 0/100 | 512.0 |
| `turboquant_prod_2.5` | 2.500 | 0.0% | 0/100 | 512.0 |
| `kivi_2b` | 2.500 | 78.0% | 78/100 | 327.0 |
| `polykv_k8v3` | 5.500 | 89.0% | 89/100 | 283.4 |

### 2D. GPU Quantization Microbenchmark (4,096 heads x 256 dim, RTX 3090)

| Kernel / Primitive | Latency (ms) |
| :--- | :---: |
| `opquant_v2_voronoi_ms` | 0.126 ms |
| `opquant_k4_q4_0_ms` | 0.092 ms |
| `turboquant_mse_3b_ms` | 0.370 ms |
| `turboquant_prod_3b_ms` | 0.298 ms |

## 3. Synthetic Heavy-Tailed Value Reconstruction (4,096 heads x 256 dim)

| Method | MSE | SQNR (dB) | Mean Cos |
| :--- | :---: | :---: | :---: |
| `q2_0_amax (80B/h, 2.50b)` | 0.90387 | 7.31 | 0.91961 |
| `KIVI_V2_per_tok (72B/h, 2.25b)` | 3.36510 | 1.60 | 0.79293 |
| `OPQuant_V2_Voronoi (68B/h, 2.125b)` | 0.51831 | 9.72 | 0.94516 |
| `TurboQuant_V2_LloydMax (68B/h, 2.125b)` | 0.51832 | 9.72 | 0.94516 |
| `TurboQuant_V3_LloydMax (100B/h, 3.125b)` | 0.15206 | 15.05 | 0.98430 |

---

## 4. Objective Pareto Superiority & Empirical $(b_K, b_V)$ Scaling Law (`Qwen3-4B-Instruct-2507`)

### 4A. Empirical Scaling-Law Fit (`KL(bK, bV) = A_K * 4^(-bK) + A_V * 4^(-bV)`)

Fitting all `11` grid points ($b_K \ge 3, b_V \ge 2$) on 8,192-token WikiText-103 yields:
- **$A_K = 24.3747$**, **$A_V = 0.6888$**
- **Empirical Key-to-Value sensitivity ratio:** $\gamma = A_K / A_V = 35.38$
- **Empirical Pareto-optimal bit gap:** $b_K^* - b_V^* = \frac{1}{2}\log_2(\gamma) = 2.57$ bits (mean relative fit error: `18.3%`), directly confirming the Lean 4 theorem `OPQ.AsymmetricDistortionBounds.asymmetric_split_attains_minimum`.

### 4B. Head-to-Head Pareto Frontier: OPQuant Ridge vs. TurboQuant_mse, KIVI, Uniform Q3, and PolyKV

| Method | Packed bpe | WikiText PPL | PPL Delta | Mean KL vs BF16 | Top-1 Agree | GSM8K (100) | Clean RULER 32K Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 16.000 | 10.3989 | +0.0000 | 0.00000 | 100.00% | 93.0% | 100.0% (MK 100 / VT 100 / FWE 100) |
| `opquant_k6v4` | 5.125 | 10.4144 | +0.0155 | 0.00844 | 96.64% | 89.0% | 100.0% (MK 100 / VT 100 / FWE 100) |
| `polykv_k8v3` | 5.500 | 10.4320 | +0.0331 | 0.01129 | 95.29% | 89.0% | 100.0% (MK 100 / VT 100 / FWE 100) |
| `opquant_k5v3` | 4.125 | 10.4897 | +0.0908 | 0.03171 | 92.91% | 89.0% | 100.0% (MK 100 / VT 100 / FWE 100) |
| `turboquant_mse_3.5` | 3.625 | 12.6446 | +2.2457 | 0.26636 | 80.57% | 63.0% | 66.7% (MK 50 / VT 67 / FWE 83) |
| `uniform_fwht_q3` | 3.500 | 13.5309 | +3.1320 | 0.33247 | 77.91% | 58.0% | 58.3% (MK 75 / VT 100 / FWE 0) |
| `opquant` | 3.313 | 10.5594 | +0.1605 | 0.07007 | 88.42% | 82.0% | 100.0% (MK 100 / VT 100 / FWE 100) |
| `opquant_k4lm_v2` | 3.125 | 10.9103 | +0.5114 | 0.12765 | 86.21% | 83.0% | 95.8% (MK 88 / VT 100 / FWE 100) |
| `turboquant_mse_3.0` | 3.125 | 13.9000 | +3.5011 | 0.40005 | 75.45% | 54.0% | 0.0% (MK 0 / VT 0 / FWE 0) |
| `turboquant_mse_2.5` | 2.625 | 32.5015 | +22.1026 | 1.39542 | 54.03% | 18.0% | - |
| `kivi_2b` | 2.500 | 12.2979 | +1.8990 | 0.23658 | 79.63% | 78.0% | 81.9% (MK 88 / VT 75 / FWE 83) |
| `opquant_rev` | 3.313 | 58.9299 | +48.5310 | 2.05778 | 43.86% | 2.0% | - |

### 4C. Full $(b_K, b_V)$ WikiText-103 Contour Grid (8,192 Tokens)

| Grid Point | bK | bV | Packed bpe | PPL | Mean KL vs BF16 | Top-1 Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `grid_k2_v2` | 2 | 2 | 2.125 | 64.4293 | 2.16552 | 42.10% |
| `grid_k2_v4` | 2 | 4 | 3.125 | 58.5783 | 2.04726 | 43.41% |
| `grid_k3_v2` | 3 | 2 | 2.625 | 16.3523 | 0.61461 | 70.58% |
| `grid_k3_v3` | 3 | 3 | 3.125 | 15.8602 | 0.54215 | 73.07% |
| `grid_k3_v4` | 3 | 4 | 3.625 | 15.8453 | 0.53320 | 73.21% |
| `grid_k4_v3` | 4 | 3 | 3.625 | 10.7648 | 0.08549 | 88.99% |
| `grid_k4_v4` | 4 | 4 | 4.125 | 10.8162 | 0.07798 | 88.92% |
| `grid_k5_v2` | 5 | 2 | 3.625 | 10.5449 | 0.07269 | 88.77% |
| `grid_k6_v2` | 6 | 2 | 4.125 | 10.4948 | 0.05342 | 90.36% |
| `grid_k6_v3` | 6 | 3 | 4.625 | 10.4553 | 0.01461 | 94.85% |
| `grid_k8_v2` | 8 | 2 | 5.125 | 10.4749 | 0.04390 | 90.99% |
| `grid_k8_v3` | 8 | 3 | 5.625 | 10.4200 | 0.00982 | 95.56% |
| `grid_k8_v4` | 8 | 4 | 6.125 | 10.4066 | 0.00381 | 97.50% |

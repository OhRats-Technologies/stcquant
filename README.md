# STCQuant (`stcquant`)

**Exact Quantization with Spherical Tail-Biting Trellis Codes**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Preprint (work in progress):** [`paper/main.pdf`](paper/main.pdf)

Zero-LUT, zero-calibration, continuous-rate online vector quantization built on three parameter-free mathematical operators:

1. **Canonical Spherical Tail-Biting Trellis Codebook `C* = {+1, -1} * C_TB(D, K_max)` (`stcquant/trellis.py`, `stcquant/ball_codec.py`, `stcquant/quantizer.py`):**
   * Half-integer Ungerboeck cosets over full-rank `F_2`-invertible tail-biting trellises (`I + M` and `I + M + M^2` units over `F_2` for `nu in {4, 6, 8}` and every `D in {2^k, 3 * 2^k}`) induce an exact closed-loop bijection `Phi_T^TB : Z_{>=0}^D <-> T_TB` preserving Euclidean ball energy `||u||_2^2 = D/4 + 2 * sum_t m_t(m_t + 1)/2`, cyclic coordinate symmetry, and exact antipodal disjointness `C_TB cap (-C_TB) = empty`.
   * Absorbing the antipodal sign into the stored floating-point scale yields `C*(D, K_max)` at zero extra bitstream bits, with codebook cardinality independent of trellis state count `S = 2^nu`, continuous `1/D`-bit granularity, and an exact Schalkwijk enumerative bitstream codec (`EnumerativeBallCodec`, `0.000` bits overhead).
   * Dimension-generic Dual Midpoint Potential Split Triton kernels (`stcquant/triton_kernels.py`, `S = 16, 64`) certify exact global cyclic optimality across all `2S` antipodal loops and expose a single continuous `(1 + tol_delta)`-certified Pareto tolerance `tol_delta >= 0.0` (`0.0` = globally exact).
2. **Conformal Preconditioning & Rational Optimal Scaling (`stcquant/conformal.py`):**
   * Zero-storage `O(D log D)` orthonormal transforms: `FWHT` (`D = 2^k`), `O(3)`-minimax Kronecker reflector `H_3 x H_{2^k}` (`D = 3 * 2^k`), and minimal 2-stage RHT `H Sigma_2 H Sigma_1`.
   * Zero-bit softmax-invariant prefix key centering (`center_keys_prefix`).
   * Exact rational optimal scale `s*(mu) = <y, c>(1 + mu) / (||c||^2 + mu <y, c>^2 / ||y||^2)` (`mu in [0, inf]`), attaining the exact Joint Pareto Wall `W(R, mu) = 4^(-R)(1 + mu) / (1 + mu - mu 4^(-R))` (`mu = 0`: `s_mse`; `mu = inf`: exact zero-bias `s_ip`).
3. **Exact All-Rate KKT Reverse Water-Filling (`stcquant/conformal.py`):**
   * Exact `O(L log L)` all-rate KKT reverse water-filling (`solve_waterfilling_rates`) with natural zero-bit pruning and zero arbitrary rate-clipping bounds, plus exact two-probe global K/V sensitivity recovery (`estimate_gamma_two_probe`).

All analytical bounds, bijections, `F_2` invertibility certificates, coset-reversal duality, and Joint Antipodal Dual-Split `(1 + delta)`-pruning theorems are machine-checked in Lean 4 across **13 modules (266 theorems, zero `sorry`s, standard axioms only)**.

## Verified RTX 3090 Results

### 1. Synthetic `N(0, I_D)`: Canonical `C*` Fixed-Rate Distortion Relative to `4^(-R)` (`tol_delta = 0.0`)

| Dimension `D` | Trellis `S` | `R=1` | `R=2` | `R=3` | `R=4` | `R=5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D = 64` | `S = 64` | `+0.287 dB` | `+0.140 dB` | `-0.002 dB` | `-0.095 dB` | **`-0.169 dB`** (`+0.127 dB` vs `SphLB_2`) |
| `D = 128` | `S = 16` | `+0.364 dB` | `+0.269 dB` | `+0.189 dB` | `+0.141 dB` | `+0.101 dB` |
| `D = 128` | `S = 64` | `+0.301 dB` | `+0.195 dB` | `+0.109 dB` | `+0.056 dB` | **`+0.017 dB`** (`+0.141 dB` vs `SphLB_2`) |
| `D = 128` | `S = 256` | `+0.253 dB` | `+0.143 dB` | `+0.058 dB` | `+0.000 dB` | **`-0.038 dB`** (`+0.086 dB` vs `SphLB_2`) |
| `D = 256` | `S = 64` | `+0.297 dB` | `+0.226 dB` | `+0.181 dB` | `+0.151 dB` | `+0.133 dB` |
| `D = 1536` | `S = 64` | `+0.273 dB` | `+0.263 dB` | `+0.257 dB` | **`+0.253 dB`** | N/A |

### 2. Vector Search (`OpenAI3-1536`, 100K Database / 1K Queries, 10-Seed Haar, ~4.0 bits/coord)

| Method | Exact `R` | 10-Seed Haar `D_prod` | Ratio vs. `C*` | Haar R@1 | Haar R@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TurboQuant_prod` (ICLR 2026) | `4.0000` | `3.503e-5` | `13.08x` | `91.70%` | `99.90%` |
| PolarQuant (`L=4`, `+s_ip`) | `3.8750` | `2.117e-5 +- 2.3e-8` | `7.91x` | `93.81%` | `100.0%` |
| Extended RaBitQ (SIGMOD 2025) | `4.0000` | `7.502e-6 +- 2.7e-9` | `2.80x` | `96.14%` | `96.47%` |
| PolarQuant (`L=9`, `+s_ip`, AISTATS 2026) | `4.0254` | `6.183e-6 +- 3.9e-9` | `2.31x` | `96.34%` | `100.0%` |
| TurboQuant-MSE (`+s_ip`, ICLR 2026) | `4.0104` | `6.154e-6 +- 5.5e-9` | `2.30x` | `96.47%` | `100.0%` |
| Rotated Nested `E_8` (`+s_ip`) | `4.0000` | `4.807e-6 +- 2.5e-9` | `1.80x` | `96.99%` | `97.14%` |
| **`C*` (`S=64`, `+s_ip`, Ours)** | **`4.0000`** | **`2.677e-6 +- 1.6e-9`** | **`1.00x`** | **`97.36%`** | **`100.0%`** |

Zero-matrix `H_3 x H_512` matches dense Haar within `0.033%` at every rate (`0.009%` at `R=4`), landing within `1.049x` (`+0.21 dB`) of the finite-rate unbiased Shannon floor (`2.553e-6`).

### 3. LLM KV-Cache Compression (8K WikiText-103 & 4K GSM8K, All Tokens Quantized)

| Model | Rate Tier | TurboQuant-MSE / Outlier WT8K KL | PolarQuant (`L=7`) WT8K KL | Rotated Nested `E_8` WT8K KL | **`C*` (`S=64`) WT8K KL** | **`C*` (`S=64`) GSM4K KL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `~3.1b` | `0.9306` (`0.0971` +center) | `0.7590` | `0.05056` | **`0.03087`** | **`0.02197`** |
| `Qwen3-4B` | `~3.6b` | `0.1701` (`3.50b`) / `0.0399` (`3.75b`) | `0.1958` | `0.01802` | **`0.01153`** | **`0.00897`** |
| `Qwen3-4B` | `~4.1b` | `0.0702` (`0.0230` +center) | `0.0710` | `0.01087` | **`0.00611`** | **`0.00487`** |
| `Llama-3.1-8B` | `~3.1b` | `0.05925` | `0.06126` | `0.03559` | **`0.02096`** | **`0.01703`** |
| `Llama-3.1-8B` | `~3.6b` | `0.03320` (`3.50b`) / `0.01922` (`3.75b`) | `0.02988` | `0.01533` | **`0.00804`** | **`0.00836`** |
| `Llama-3.1-8B` | `~4.0b` | `0.01354` (`4.13b`) | `0.01394` (`4.10b`) | `0.00839` | **`0.00521`** | **`0.00509`** |

### 4. Exact Dual-Split Triton Throughput (RTX 3090, `tol_delta = 0.0`, all `2S` closed loops)

* **Raw Joint Antipodal Dual-Split Viterbi (`S=64`):** `4.67 M vecs/s` on `65,536 x 128` (`14.03 ms`) and `0.88 M vecs/s` on `4,096 x 1536` (`4.63 ms`).
* **End-to-end ball-constrained encoding (`S=64`, `D=128`):** `0.47 M vecs/s` (`2.21s` for `1,048,576 x 128`, `16/16` needle recall, `0.9960` mean cosine).

## Quick Start

```python
import torch
from opq import SphericalTrellisQuantizer, make_rht_signs

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 128, device=device)
signs = make_rht_signs(128, seed=2026, device=device)

quant = SphericalTrellisQuantizer(nu=6, device=device)  # S=64 Dual-Split Triton (tol_delta=0.0 exact)
x_mse = quant.quantize(x, rate_bpe=3.0, mu=0.0, signs=signs)           # MSE optimal
x_ip  = quant.quantize(x, rate_bpe=3.0, mu=float("inf"), signs=signs)  # Unbiased inner-product
```

## Repository Layout

* `stcquant/` - Clean modular library separating pure mathematics from GPU kernels:
  * `stcquant/conformal.py` - Orthonormal transforms (`FWHT`, `H_3 x H_{D/3}`, 2-stage RHT), key centering, rational `s*(mu)`, KKT reverse water-filling.
  * `stcquant/trellis.py` - Ungerboeck tables, `F_2` algebra & `(I + M^D)^(-1)`, closed-loop bijection `Phi_T^TB` & antipodal inverse.
  * `stcquant/ball_codec.py` - Tilted-FFT ball cardinality, `find_kmax_for_rate`, `EnumerativeBallCodec`.
  * `stcquant/triton_kernels.py` - Isolated dimension-generic Dual-Split Triton kernels (`S = 16, 64`).
  * `stcquant/quantizer.py` - `SphericalTrellisQuantizer` driver & ball-boundary encoder.
* `STCQuant/` - 266 verified Lean 4 theorems across 13 modules (`./scripts/verify_lean.sh`).
* `benchmarks/` - `bench_canonical_sstcq.py` (Tracks 1 to 4) and `bench_modern_baselines.py` (exact TurboQuant ICLR 2026 & PolarQuant AISTATS 2026 reference implementations).
* `paper/` - LaTeX preprint (`paper/main.tex`, `paper/main.pdf`, `paper/scripts/generate_figures.py`).
* `scripts/test_sstcq.py` & `scripts/verify_lean.sh` - End-to-end Python/Triton (9 suites, including brute-force `2S` exactness, SoA Gibbs-rANS, and absorbed-Hadamard attention) and Lean 4 verification suites.


### 4. Head-to-Head vs. KVarN (`arXiv:2606.03458v1`, Pseudo-Decode `chunk=128`, `Qwen3-4B` & `Llama-3.1-8B`)

| Layout Policy | Method | Eff. Bits/coord | 8K WikiText KL | 8K WikiText PPL | 4K GSM8K KL | 4K GSM8K PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| KVarN Appendix D (`S=128, R=128` FP16) | KIVI 2b | `2.30` | `0.082131` | `10.836` | `0.044378` | `2.863` |
| KVarN Appendix D (`S=128, R=128` FP16) | QuaRot 2b | `2.30` | `0.190517` | `11.741` | `0.062666` | `2.891` |
| KVarN Appendix D (`S=128, R=128` FP16) | KVarN 2b | `2.25` | `0.061113` | `10.891` | `0.047452` | `2.877` |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 2.00b)** | **`2.125`** | **`0.037462`** | **`10.636`** | **`0.029783`** | **`2.955`** |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 2.25b)** | **`2.375`** | **`0.019945`** | **`10.506`** | **`0.011307`** | **`2.902`** |
| KVarN Appendix D (`S=128, R=128` FP16) | KVarN 3b | `3.25` | `0.006785` | `10.438` | `0.005593` | `2.906` |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 3.00b)** | **`3.125`** | **`0.004699`** | **`10.396`** | **`0.003584`** | **`2.919`** |
| All Tokens Quantized (`S=0, R=0`) | KVarN 2b | `2.25` | `0.343099` | `13.034` | `0.267983` | `2.984` |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 2.00b)** | **`2.125`** | **`0.180151`** | **`11.287`** | **`0.132025`** | **`2.730`** |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 2.25b)** | **`2.375`** | **`0.100420`** | **`10.878`** | **`0.079153`** | **`2.784`** |
| All Tokens Quantized (`S=0, R=0`) | KVarN 3b | `3.25` | `0.041152` | `10.820` | `0.044831` | `2.928` |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 3.00b)** | **`3.125`** | **`0.031960`** | **`10.439`** | **`0.026558`** | **`2.844`** |

#### `Llama-3.1-8B` (`BF16 PPL`: `7.662` WikiText-103 / `2.813` GSM8K)

| Layout Policy | Method | Eff. Bits/coord | 8K WikiText KL | 8K WikiText PPL | 4K GSM8K KL | 4K GSM8K PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| KVarN Appendix D (`S=128, R=128` FP16) | KIVI 2b | `2.30` | `0.040313` | `8.015` | `0.030355` | `2.848` |
| KVarN Appendix D (`S=128, R=128` FP16) | QuaRot 2b | `2.30` | `0.036862` | `8.043` | `0.027545` | `2.848` |
| KVarN Appendix D (`S=128, R=128` FP16) | KVarN 2b | `2.25` | `0.033548` | `7.981` | `0.024735` | `2.857` |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 2.00b)** | **`2.125`** | **`0.020083`** | **`7.811`** | **`0.013180`** | **`2.836`** |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 2.25b)** | **`2.375`** | **`0.011775`** | **`7.745`** | **`0.009340`** | **`2.830`** |
| KVarN Appendix D (`S=128, R=128` FP16) | KVarN 3b | `3.25` | `0.004241` | `7.700` | `0.004067` | `2.819` |
| KVarN Appendix D (`S=128, R=128` FP16) | **STCQuant (`S=64`, 3.00b)** | **`3.125`** | **`0.003018`** | **`7.679`** | **`0.003097`** | **`2.813`** |
| All Tokens Quantized (`S=0, R=0`) | KVarN 2b | `2.25` | `0.331642` | `11.045` | `0.254082` | `3.422` |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 2.00b)** | **`2.125`** | **`0.131051`** | **`8.776`** | **`0.114483`** | **`3.048`** |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 2.25b)** | **`2.375`** | **`0.081271`** | **`8.412`** | **`0.073244`** | **`2.951`** |
| All Tokens Quantized (`S=0, R=0`) | KVarN 3b | `3.25` | `0.029090` | `7.938` | `0.030813` | `2.857` |
| All Tokens Quantized (`S=0, R=0`) | **STCQuant (`S=64`, 3.00b)** | **`3.125`** | **`0.028861`** | **`7.965`** | **`0.024864`** | **`2.851`** |

#### Zero-Materialization GQA-4 Fused `Q @ K^T` Latency (`8 KVh x 4 Qh = 32 Qh`, `D = 128`, RTX 3090)

| Context | BF16 `bmm` | KVarN 2b Fused | **STCQuant Pure-ALU Fused** | Speedup vs. BF16 | Speedup vs. KVarN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4K` | `66.6 us` | `27.6 us` | `29.7 us` | `2.24x` | `0.93x` |
| `8K` | `84.0 us` | `33.8 us` | `39.9 us` | `2.10x` | `0.85x` |
| `16K` | `124.9 us` | `57.3 us` | **`57.3 us`** | `2.18x` | `1.00x` |
| `32K` | `205.8 us` | `92.2 us` | **`90.1 us`** | **`2.28x`** | **`1.02x`** |

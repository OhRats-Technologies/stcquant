# OPQuant (`opq`)

**Spherically-Shaped Conformal Trellis Quantization (`SS-TCQ`) with Continuous Spectral Water-Filling**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Paper:** [`paper/main.pdf`](paper/main.pdf)

OPQuant replaces lookup tables, fixed-dimension lattice blocks, static bit budgets, heuristic fast modes, and offline data calibration with a single continuous-rate framework derived from first principles across three decoupled operators on `(V, M, mu)`:

1. **Conformal Symmetry `CO(D) = O(D) x R^x` (`OPQ/ConformalSymmetry.lean`):**
   * Zero-storage `O(D log D)` global orthonormal transforms: `FWHT` (`D = 2^k`), `O(3)`-minimax Kronecker reflector `H_3 x H_{2^k}` (`D = 3 * 2^k`), and provably minimal 2-stage RHT `H Sigma_2 H Sigma_1` (matches dense Haar fourth-moment block variance to `1 + 2/D` even on single-channel spike layers).
   * Zero-bit affine-conformal Key gauge centering (`center_keys_prefix`).
   * Exact rational optimal conformal scale `s*(mu) = <y, c>(1 + mu) / (||c||^2 + mu <y, c>^2 / ||y||^2)` (`mu in [0, inf]`), attaining the exact Joint Pareto Wall `W(R, mu) = 4^(-R)(1 + mu) / (1 + mu - mu 4^(-R))` and unifying global MSE optimality (`mu = 0`) with exact zero-bias inner-product estimation (`mu = inf`, finite-rate unbiased Shannon bound `NMSE_ip >= 1 / (4^R - 1)`).
2. **Canonical Antipodal Tail-Biting `SS-TCQ` (`OPQ/LatticePacking.lean`, `OPQ/TailBiting.lean`, `opq/sstcq.py`):**
   * Half-integer Ungerboeck cosets over full-rank `F_2`-invertible tail-biting trellises (`1 + M` and `1 + M + M^2` units over `F_2` for all deployed `nu in {4, 6, 8}` and all `D in {2^k, 3 * 2^k}`) induce an exact closed-loop bijection `Phi_T^TB : Z_{>=0}^D <-> T_TB` preserving Euclidean ball energy `||u||_2^2 = D/4 + 2 * sum_t m_t(m_t + 1)/2` and exact antipodal disjointness `C_TB cap (-C_TB) = empty`.
   * Absorbing the antipodal sign into the stored floating-point scale yields the canonical codebook `C*(D, K_max) = {+1, -1} * C_TB(D, K_max)` at zero extra bitstream bits, with codebook cardinality independent of trellis state count `S = 2^nu`, continuous `1/D`-bit granularity, and an exact Schalkwijk enumerative bitstream codec (`EnumerativeBallCodec`, `0.000` bits overhead).
   * Dimension-generic Dual Midpoint Potential Split Triton kernels (`S = 16, 64`) certify exact global cyclic optimality across all `2S` antipodal loops and expose a single continuous `(1 + tol_delta)`-certified Pareto tolerance `tol_delta >= 0.0` (`0.0` = provably globally exact; zero boolean mode switches or heuristic radius constants).
3. **Exact All-Rate Spectral Water-Filling (`OPQ/SpectralWaterFilling.lean`, `OPQ/MetricTransformCoding.lean`):**
   * Exact `O(L log L)` all-rate KKT reverse water-filling (`solve_waterfilling_rates`) with `d_i*(theta) = min(lambda_i, theta)` and `r_i*(theta) = max(0, 0.5 * log2(lambda_i / theta))`, zero arbitrary rate-clipping bounds, and exact two-probe global K/V sensitivity calibration (`estimate_gamma_two_probe`).

All analytical bounds, bijections, `F_2` invertibility certificates, coset-reversal duality, and Joint Antipodal Dual-Split `(1 + delta)`-pruning theorems are machine-checked in Lean 4 across **11 modules (223 theorems, zero `sorry`s, standard axioms only)**.

## Verified RTX 3090 Results (`benchmarks/results/canonical_sstcq_3090.json`)

### 1. Synthetic `N(0, I_D)`: Canonical `C*` Fixed-Rate Gap Relative to `4^(-R)` (`tol_delta = 0.0`)

| Dimension `D` | Trellis `S` | `R=1b` | `R=2b` | `R=3b` | `R=4b` | `R=5b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D = 64` | `S = 64` | `+0.287 dB` | `+0.140 dB` | **`-0.002 dB`** | **`-0.095 dB`** | **`-0.169 dB`** (`+0.127 dB` vs `SphLB_2`) |
| `D = 128` | `S = 16` | `+0.364 dB` | `+0.269 dB` | `+0.189 dB` | `+0.141 dB` | `+0.101 dB` |
| `D = 128` | `S = 64` | `+0.301 dB` | `+0.195 dB` | `+0.109 dB` | `+0.056 dB` | **`+0.017 dB`** (`+0.141 dB` vs `SphLB_2`) |
| `D = 128` | `S = 256` | `+0.253 dB` | `+0.143 dB` | `+0.058 dB` | `+0.000 dB` | **`-0.038 dB`** (`+0.086 dB` vs `SphLB_2`) |
| `D = 256` | `S = 64` | `+0.297 dB` | `+0.226 dB` | `+0.181 dB` | `+0.151 dB` | `+0.133 dB` |
| `D = 1536` | `S = 64` | `+0.273 dB` | `+0.263 dB` | `+0.257 dB` | **`+0.253 dB`** | N/A |

Negative entries relative to asymptotic `4^(-R)` reflect finite-`D` antipodal spherical-cap tightening; all points lie strictly above the exact non-tiling spherical-cap lower bound `SphLB_2`.

### 2. Vector Search (`OpenAI3-1536`, 100K Train / 1K Query, 10-Seed Haar-1536 & 3-Seed Zero-Matrix `H_3 x H_512`)

| Method | Exact Rate `R` | 10-Seed Haar `D_prod` | Haar R@1 | Haar R@10 | High-IP Bias | 3-Seed `H_3 x H_512` `D_prod` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SS-TCQ-64 + s_ip` | `0.9993b` | **`2.340e-4 +- 8.0e-8`** | **`80.63%`** | `99.92%` | `-2.23e-6` | **`2.341e-4`** |
| `SS-TCQ-64 + s_ip` | `2.0000b` | **`4.582e-5 +- 1.6e-8`** | **`91.06%`** | `100.00%` | `+5.25e-6` | **`4.583e-5`** |
| `SS-TCQ-64 + s_ip` | `3.0000b` | **`1.086e-5 +- 6.9e-9`** | **`95.56%`** | `100.00%` | `-2.17e-6` | **`1.086e-5`** |
| `SS-TCQ-64 + s_ip` | `4.0000b` | **`2.677e-6 +- 1.6e-9`** | **`97.36%`** | `100.00%` | `-7.29e-7` | **`2.677e-6`** |
| Extended RaBitQ | `4.0000b` | `7.502e-6` | `96.14%` | `96.47%` | `~0` | N/A |
| `TurboQuant_prod` | `4.0000b` | `3.503e-5` | N/A | N/A | `~0` | N/A |

At `4.000b`, canonical `C*` `SS-TCQ-64` sits within `1.049x` (`+0.21 dB`) of the finite-rate unbiased Shannon floor (`2.553e-6`), reducing `D_prod` `2.80x` below Extended RaBitQ and `13.1x` below `TurboQuant_prod`.

### 3. Paired 0-Exact-Sink Dense LLMs (8K WikiText-103 & 4K GSM8K, Zero Calibration)

| Model | Budget | `SS-TCQ-64` (unif) WT8K KL | `SS-TCQ-64` (Fisher, `p=0.5`) WT8K KL | Official KIVI (`3.219b`) WT8K KL | `SS-TCQ-64` (unif / Fisher) GSM4K KL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `3.09b` | `0.03193` | **`0.03087`** (`4.14x` vs KIVI) | `0.12774` | `0.02196 / 0.02197` |
| `Qwen3-4B` | `3.55b` | **`0.01153`** | `0.01389` | (PolyKV `5.5b`: `0.01129`) | **`0.00897`** `/ 0.00993` |
| `Qwen3-4B` | `4.10b` | **`0.00611`** | `0.00663` | N/A | **`0.00487`** `/ 0.00519` |
| `Llama-3.1-8B` | `3.07b` | **`0.02096`** | `0.02268` (`8.18x` vs KIVI) | `0.18558` | **`0.01703`** `/ 0.01718` |
| `Llama-3.1-8B` | `3.59b` | `0.00893` | **`0.00804`** (beats PolyKV `5.5b`) | (PolyKV `5.5b`: `0.00831`) | `0.00864 /` **`0.00836`** |
| `Llama-3.1-8B` | `4.01b` | `0.00534` | **`0.00521`** | N/A | **`0.00495`** `/ 0.00509` |

### 4. 1M-Token (`1,048,576`) Scale & Dual-Split Triton Throughput (RTX 3090)

* **1M-token (`1,048,576`) `SS-TCQ-64` (`K = 3.50b`, `V = 2.00b`, `2.875` packed bpe):** `92.0 MiB` for a `1M x 128` K+V stream (vs. `512.0 MiB` BF16), and `25.88 GiB` vs. `144.00 GiB` BF16 across a full `36 x 8 x 128` K+V cache (`118.12 GiB` / `82.03%` saved; a `20,480`-cell/layer resident window uses `0.505 GiB`). Exact Theorem-2 ball encoding (`tol_delta = 0.0`, zero fast-radius heuristics) quantizes `1,048,576` vectors in `2.212s` (`0.47 M vecs/s`) with `16/16` top-1 needle recall (`0.996004` mean cosine).
* **Exact Joint Antipodal Dual-Split Triton Viterbi (`tol_delta = 0.0`, all `2S` cyclic loops):** `10.57 ms` (`6.20 M vecs/s`, `S=16`) and `14.10 ms` (`4.65 M vecs/s`, `S=64`) on `65,536 x 128`; `237.5 ms` (`0.42 M vecs/s`, `S=16`) and `269.1 ms` (`0.37 M vecs/s`, `S=64`; up to `1.37 M vecs/s` at `tol_delta = inf` on `4096 x 1536`) on `100,000 x 1536`.

## Quick Start

```python
import torch
from opq import OPQuantizer, make_rht_signs

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 128, device=device)
signs = make_rht_signs(128, seed=2026, device=device)  # provably minimal 2-stage RHT

quant = OPQuantizer(nu=6, device=device)  # S=64 Dual-Split Triton on CUDA (tol_delta=0.0 exact)
x_mse = quant.quantize(x, rate_bpe=3.0, mu=0.0, signs=signs)           # MSE optimal
x_ip  = quant.quantize(x, rate_bpe=3.0, mu=float("inf"), signs=signs)  # Unbiased IP
```

## Verification & Repository Layout

* `opq/` - Core library: `opq/core.py` (Conformal Symmetry + rational `s*(mu)` + exact KKT reverse water-filling) and `opq/sstcq.py` (Canonical `C*` Zero-LUT SS-TCQ + dimension-generic Dual-Split Triton kernels + `EnumerativeBallCodec`).
* `OPQ/` - 223 verified Lean 4 theorems across 11 modules (`ConformalSymmetry.lean`, `LatticePacking.lean`, `TailBiting.lean`, `SpectralWaterFilling.lean`, `MetricTransformCoding.lean`, `BandSSTCQ.lean`, `Shrinkage.lean`, `TokenWavelet.lean`, `MarginLaw.lean`, `ParetoUnify.lean`, `DPAlloc.lean`).
* `patches/` - CUDA/C++ headers for the Strata K4/V2 + Q8-indexer patch (`idx_q8.hpp`, `strata_opquant.diff`).
* `benchmarks/bench_canonical_sstcq.py` - Self-contained 4-track RTX 3090 benchmark suite.
* `benchmarks/results/` - Canonical results (`canonical_sstcq_3090.json`, `bench_canonical_cstar_3090.json`) and consolidated competitor baselines (`competitor_baselines_3090.json`).
* `docs/DEAD_ENDS.md` - Verified negative results and their exact mathematical causes.
* `scripts/test_sstcq.py` & `scripts/verify_lean.sh` - End-to-end Python/Triton and Lean 4 verification suites.

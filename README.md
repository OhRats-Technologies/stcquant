# OPQuant (`opq`)

**OPQuant: Online Vector Quantization with Conformal Symmetry, Spherically-Shaped Trellis Packing, and Continuous Spectral Water-Filling**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Paper:** [`paper/main.pdf`](paper/main.pdf)

OPQuant replaces lookup tables, fixed-dimension lattice blocks, static bit budgets, and offline data calibration with a single continuous-rate framework derived from first principles across three decoupled operators on `(V, M, mu)`:

1. **Conformal Symmetry `CO(D) = O(D) x R_{>0}` (`OPQ/ConformalSymmetry.lean`):**
   * Zero-storage `O(D log D)` global orthonormal transforms: `FWHT` (`D = 2^k`), `O(3)`-minimax Kronecker reflector `H_3 x H_{2^k}` (`D = 3 * 2^k`), and 2-stage RHT `H Sigma_2 H Sigma_1` (matches dense Haar fourth-moment block variance to `1 + 2/D` even on single-channel spike layers).
   * Zero-bit affine-conformal Key gauge centering (`center_keys_prefix`).
   * Continuous conformal ray-scaling manifold `s(lam) = s_mse^(1 - lam) * s_ip^lam` (`lam in [0, 1]`), unifying global MSE optimality (`lam = 0`), exact norm preservation (`lam = 1/2`), and exact zero-bias inner-product estimation (`lam = 1`) with finite-rate unbiased Shannon bound `NMSE_ip >= 1 / (4^R - 1)`.
2. **Spherically-Shaped Conformal TCQ (`SS-TCQ`, `OPQ/LatticePacking.lean`, `opq/sstcq.py`):**
   * Combines zero-LUT half-integer Ungerboeck rate-1/2 trellis packing (`S = 2^nu` states) with D-dimensional Euclidean ball shaping via the global triangular-energy bijection `Phi_T : Z_{>=0}^D <-> T(s_0)`, `||u||_2^2 = D/4 + 2 * sum_t m_t(m_t + 1)/2`.
   * Codebook cardinality `|C(D, K_max)|` is strictly independent of trellis state count `S = 2^nu`, driving the packing gap toward `0 dB` as `nu` grows and the shaping gap `S(D) < exp(1/D)` toward `0 dB` as `D` grows, with zero LUTs, zero calibration data, continuous `1/D`-bit rate granularity, and an exact Schalkwijk enumerative bitstream codec (`EnumerativeBallCodec`, `0.000` bits overhead).
3. **Continuous Spectral Water-Filling (`OPQ/SpectralWaterFilling.lean`, `OPQ/MetricTransformCoding.lean`):**
   * Exact all-rate reverse water-filling Pareto surface `theta -> (R(theta), D(theta))` with `d_i*(theta) = min(lambda_i, theta)` and `r_i*(theta) = 0.5 * log2(lambda_i / d_i*(theta))`.
   * Decoupled global K/V sensitivity calibration (`estimate_gamma_two_probe`) and continuous-rate per-layer Fisher water-filling (`solve_waterfilling_rates`) with zero mixed-radix snapping loss.

All analytical bounds and bijections are machine-checked in Lean 4 across 4 modules (62 theorems, zero `sorry`s, standard axioms only).

## Verified RTX 3090 Results (`benchmarks/results/canonical_sstcq_3090.json`)

### 1. Synthetic `N(0, I_D)`: Gap Above Shannon's Bound `4^(-R)` (`SS-TCQ`, Strictly Fixed Rate)

| Dimension `D` | Trellis `S` | `R=1b` | `R=2b` | `R=3b` | `R=4b` | `R=5b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `D = 128` | `S = 64` | `+0.54 dB` | `+0.39 dB` | `+0.28 dB` | `+0.23 dB` | **`+0.21 dB` (`1.049x`)** |
| `D = 128` | `S = 256` | `+0.54 dB` | `+0.38 dB` | `+0.28 dB` | `+0.23 dB` | **`+0.21 dB` (`1.050x`)** |
| `D = 1536` | `S = 64` | `+0.31 dB` | `+0.30 dB` | `+0.29 dB` | **`+0.28 dB` (`1.068x`)** | N/A |

### 2. Vector Search (`OpenAI3-1536`, 100K Train / 1K Query, 10-Seed Haar-1536 & 3-Seed Zero-Matrix `H_3 x H_512`)

| Method | Exact Rate `R` | 10-Seed Haar `D_prod` | Haar R@1 | Haar R@10 | High-IP Bias | 3-Seed `H_3 x H_512` `D_prod` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SS-TCQ-64 + s_ip` | `0.9993b` | **`2.369e-4 +- 1.4e-7`** | **`80.30%`** | `99.89%` | `-6.20e-6` | **`2.370e-4`** |
| `SS-TCQ-64 + s_ip` | `2.0000b` | **`4.622e-5 +- 2.9e-8`** | **`91.10%`** | `100.00%` | `+4.32e-7` | **`4.623e-5`** |
| `SS-TCQ-64 + s_ip` | `3.0000b` | **`1.094e-5 +- 4.5e-9`** | **`95.64%`** | `100.00%` | `-1.15e-6` | **`1.094e-5`** |
| `SS-TCQ-64 + s_ip` | `4.0000b` | **`2.697e-6 +- 1.6e-9`** | **`97.66%`** | `100.00%` | `-6.43e-7` | **`2.698e-6`** |
| Rank-WF E8 (prior) | `4.0140b` | `3.666e-6` | `97.16%` | `97.51%` | `~0` | N/A |
| Extended RaBitQ | `4.0000b` | `7.510e-6` | `96.10%` | `96.50%` | `~0` | N/A |

### 3. Paired 0-Exact-Sink Dense LLMs (8K WikiText-103 & 4K GSM8K, Zero Calibration)

| Model | Budget | Rank-WF E8 WT8K KL | `SS-TCQ-64` WT8K KL | Gain vs. E8 | Rank-WF E8 GSM4K KL | `SS-TCQ-64` GSM4K KL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `~3.10b` | `0.05279` | **`0.02962`** | **`1.78x`** | `0.03020` | **`0.02260`** |
| `Qwen3-4B` | `~3.56b` | `0.01951` | **`0.01229`** | **`1.59x`** | `0.01343` | **`0.01064`** |
| `Qwen3-4B` | `~4.10b` | `0.01000` | **`0.00741`** (`0.00643` S=16) | **`1.35x`** (`1.56x`) | `0.00736` | **`0.00471`** |
| `Llama-3.1-8B` | `~3.07b` | `0.03559` | **`0.02218`** | **`1.60x`** | `0.03473` | **`0.01819`** |
| `Llama-3.1-8B` | `~3.60b` | `0.01533` | **`0.00913`** (`0.00843` Fisher) | **`1.68x`** (`1.82x`) | `0.01346` | **`0.00876`** |
| `Llama-3.1-8B` | `~4.01b` | `0.00839` | **`0.00549`** (`0.00521` Fisher) | **`1.53x`** (`1.61x`) | `0.00865` | **`0.00516`** (`0.00477` Fisher) |

### 4. 1M-Token (`1,048,576`) Scale & Fused Triton Throughput (RTX 3090)

* **1M-token (`1,048,576`) `SS-TCQ-64` (`K ~3.50b`, `V ~2.00b`, `2.875` packed bpe):** `46.00 MiB` for a `1M x 128` stream (vs. `256.00 MiB` BF16), and `25.88 GiB` vs. `144.00 GiB` BF16 across a full `36 x 8 x 128` K+V cache (`118.12 GiB` / `82.03%` saved; full unpaged `25.88 GiB` exceeds 24.0 GiB VRAM unless paged/streamed, where a `20,480`-cell/layer resident window uses `0.505 GiB`). Quantizes `1,048,576` vectors in `0.35s` (`3.03 M vecs/s` with `fast_radius=True`) with `16/16` top-1 needle recall (`0.99585` mean cosine).
* **Single-pass `S=64` Triton Viterbi:** `4.26 ms` for `65,536 x 128` (`15.39 M vecs/s`) and `154.2 ms` for `100,000 x 1536` (`648 K vecs/s`).

## Quick Start

```python
import torch
from opq import OPQuantizer, make_rht_signs

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 128, device=device)
signs = make_rht_signs(128, stages=2, seed=2026, device=device)

quant = OPQuantizer(nu=6, device=device)  # S=64 fused Triton Viterbi on CUDA
x_mse = quant.quantize(x, rate_bpe=3.0, scale_lam=0.0, signs=signs)  # MSE optimal
x_ip  = quant.quantize(x, rate_bpe=3.0, scale_lam=1.0, signs=signs)  # Unbiased IP
```

## Verification & Repository Layout

* `opq/` - Core library: `opq/core.py` (Conformal Symmetry + Continuous Water-Filling) and `opq/sstcq.py` (Zero-LUT SS-TCQ + Fused Triton Viterbi + Enumerative Bitstream Codec).
* `OPQ/` - 62 verified Lean 4 theorems across 4 modules (`ConformalSymmetry.lean`, `LatticePacking.lean`, `SpectralWaterFilling.lean`, `MetricTransformCoding.lean`).
* `patches/` - Reference CUDA/C++ headers (`idx_q8.hpp` and historical `strata_opquant.diff` patch).
* `benchmarks/bench_canonical_sstcq.py` - Self-contained 4-track RTX 3090 benchmark suite.
* `benchmarks/results/` - Canonical results (`canonical_sstcq_3090.json`) and consolidated competitor baselines (`competitor_baselines_3090.json`).
* `docs/DEAD_ENDS.md` - Seven verified negative results and their exact mathematical causes.
* `scripts/test_sstcq.py` & `scripts/verify_lean.sh` - End-to-end Python/Triton and Lean 4 verification suites.

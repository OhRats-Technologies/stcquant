# OPQuant (`opq`)

**OPQuant: Online Vector Quantization with Conformal Symmetry, Spherically-Shaped Trellis Packing, and Continuous Spectral Water-Filling**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Paper:** [`paper/main.pdf`](paper/main.pdf)

OPQuant replaces heuristic-heavy vector quantizers (lookup tables, fixed $m=8$ lattice blocks, static bit budgets, and offline data calibration) with a single continuous-rate framework derived from first principles across three decoupled operators on $(V, M, \mu)$:

1. **Conformal Symmetry $\mathrm{CO}(D) = O(D) \times \mathbb{R}_{>0}$ (`OPQ/ConformalSymmetry.lean`):**
   * Zero-storage $O(D \log D)$ global orthonormal transforms: `FWHT` ($D = 2^k$), exact $O(3)$-minimax Kronecker reflector $H_3 \otimes H_{2^k}$ ($D = 3 \cdot 2^k$), and 2-stage RHT $H\Sigma_2 H\Sigma_1$ (matches dense Haar fourth-moment block variance to $1 + 2/D$ even on single-channel spike layers).
   * Zero-bit affine-conformal Key gauge centering (`center_keys_prefix`).
   * Continuous conformal ray-scaling manifold $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$ ($\lambda \in [0, 1]$), unifying global MSE optimality ($\lambda = 0$), exact norm preservation ($\lambda = 1/2$), and exact zero-bias inner-product estimation ($\lambda = 1$) with finite-rate unbiased Shannon bound $\mathrm{NMSE}_{\text{ip}} \ge 1 / (4^R - 1)$.
2. **Spherically-Shaped Conformal TCQ (`SS-TCQ`, `OPQ/LatticePacking.lean`, `opq/sstcq.py`):**
   * Combines zero-LUT half-integer Ungerboeck rate-$1/2$ trellis packing ($S = 2^\nu$ states) with exact $D$-dimensional Euclidean ball shaping via the global triangular-energy bijection $\Phi_{\mathcal{T}} : \mathbb{Z}_{\ge 0}^D \xrightarrow{\sim} \mathcal{T}(s_0)$, $\|u\|_2^2 = \frac{D}{4} + 2\sum_t \frac{m_t(m_t+1)}{2}$.
   * Codebook cardinality $|\mathcal{C}(D, K_{\max})|$ is strictly independent of trellis state count $S = 2^\nu$, driving the packing gap toward `0 dB` as $\nu$ grows and the shaping gap $S(D) < e^{1/D}$ toward `0 dB` as $D$ grows, with **zero LUTs**, **zero calibration data**, **continuous $1/D$-bit rate granularity**, and an exact Schalkwijk enumerative bitstream codec (`EnumerativeBallCodec`, `0.000` bits overhead).
3. **Continuous Spectral Water-Filling (`OPQ/SpectralWaterFilling.lean`, `OPQ/MetricTransformCoding.lean`):**
   * Exact all-rate reverse water-filling Pareto surface $\theta \mapsto (R(\theta), D(\theta))$ with $d_i^*(\theta) = \min(\lambda_i, \theta)$ and $r_i^*(\theta) = \frac{1}{2}\log_2(\lambda_i / d_i^*(\theta))$.
   * Decoupled global K/V sensitivity calibration (`estimate_gamma_two_probe`) and continuous-rate per-layer Fisher water-filling (`solve_waterfilling_rates`) with zero mixed-radix snapping loss.

All analytical bounds and bijections are machine-checked in Lean 4 across **4 modules (62 theorems, zero `sorry`s, standard axioms only)**.

## Verified RTX 3090 Results (`benchmarks/results/canonical_sstcq_3090.json`)

### 1. Synthetic $\mathcal{N}(0, I_D)$: Gap Above Shannon's Bound $4^{-R}$ (`SS-TCQ`, Strictly Fixed Rate)

| Dimension $D$ | Trellis $S$ | $R=1$b | $R=2$b | $R=3$b | $R=4$b | $R=5$b |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $D = 128$ | $S = 64$ | `+0.54 dB` | `+0.39 dB` | `+0.28 dB` | `+0.23 dB` | **`+0.21 dB` (`1.049x`)** |
| $D = 128$ | $S = 256$ | `+0.54 dB` | `+0.38 dB` | `+0.28 dB` | `+0.23 dB` | **`+0.21 dB` (`1.050x`)** |
| $D = 1536$ | $S = 64$ | `+0.31 dB` | `+0.30 dB` | `+0.29 dB` | **`+0.28 dB` (`1.068x`)** | N/A |

*(For reference: asymptotic 24D Leech lattice $\Lambda_{24}$ limit is `+0.68 dB`, Barnes-Wall $\Lambda_{16}$ limit is `+0.93 dB`, and $E_8$ limit is `+1.38 dB`.)*

### 2. Vector Search (`OpenAI3-1536`, 100K Train / 1K Query, 10-Seed Haar-1536 & 3-Seed Zero-Matrix $H_3 \otimes H_{512}$)

| Method | Exact Rate $R$ | 10-Seed Haar $D_{\text{prod}}$ | Haar R@1 | Haar R@10 | High-IP Bias | 3-Seed $H_3 \otimes H_{512}$ $D_{\text{prod}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SS-TCQ-64 + $s_{\text{ip}}$** | `0.9993b` | **`2.369e-4 +- 1.4e-7`** | **`80.30%`** | `99.89%` | `-6.20e-6` | **`2.370e-4`** |
| **SS-TCQ-64 + $s_{\text{ip}}$** | `2.0000b` | **`4.622e-5 +- 2.9e-8`** | **`91.10%`** | `100.00%` | `+4.32e-7` | **`4.623e-5`** |
| **SS-TCQ-64 + $s_{\text{ip}}$** | `3.0000b` | **`1.094e-5 +- 4.5e-9`** | **`95.64%`** | `100.00%` | `-1.15e-6` | **`1.094e-5`** |
| **SS-TCQ-64 + $s_{\text{ip}}$** | `4.0000b` | **`2.697e-6 +- 1.6e-9`** | **`97.66%`** | `100.00%` | `-6.43e-7` | **`2.698e-6`** |
| Rank-WF $E_8$ (prior) | `4.0140b` | `3.666e-6` | `97.16%` | `97.51%` | `~0` | N/A |
| Extended RaBitQ | `4.0000b` | `7.510e-6` | `96.10%` | `96.50%` | `~0` | N/A |

### 3. Paired 0-Exact-Sink Dense LLMs (8K WikiText-103 & 4K GSM8K, Zero Calibration)

| Model | Budget | Rank-WF $E_8$ WT8K KL | **SS-TCQ-64 WT8K KL** | Gain vs. $E_8$ | Rank-WF $E_8$ GSM4K KL | **SS-TCQ-64 GSM4K KL** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | `~3.10b` | `0.05279` | **`0.02962`** | **`1.78x`** | `0.03020` | **`0.02260`** |
| `Qwen3-4B` | `~3.56b` | `0.01951` | **`0.01229`** | **`1.59x`** | `0.01343` | **`0.01064`** |
| `Qwen3-4B` | `~4.10b` | `0.01000` | **`0.00741`** (`0.00643` S=16) | **`1.35x`** (`1.56x`) | `0.00736` | **`0.00471`** |
| `Llama-3.1-8B` | `~3.07b` | `0.03559` | **`0.02218`** | **`1.60x`** | `0.03473` | **`0.01819`** |
| `Llama-3.1-8B` | `~3.60b` | `0.01533` | **`0.00913`** (`0.00843` Fisher) | **`1.68x`** (`1.82x`) | `0.01346` | **`0.00876`** |
| `Llama-3.1-8B` | `~4.01b` | `0.00839` | **`0.00549`** (`0.00521` Fisher) | **`1.53x`** (`1.61x`) | `0.00865` | **`0.00516`** (`0.00477` Fisher) |

### 4. Fused Triton GPU Throughput (RTX 3090)

* Single-pass `S=64` Viterbi: **`4.26 ms`** for `65,536 x 128` (`15.39 M vecs/s`) and **`154.2 ms`** for `100,000 x 1536` (`648 K vecs/s`).
* Analytical single-pass `fast_radius=True` (`~1%` overflow): **`166.4 ms`** (`600 K vecs/s`) on `100,000 x 1536` at `+0.29` to `+0.33 dB`.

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
* `benchmarks/bench_canonical_sstcq.py` - Self-contained 3-track RTX 3090 benchmark suite.
* `benchmarks/results/` - Canonical results (`canonical_sstcq_3090.json`) and consolidated competitor baselines (`competitor_baselines_3090.json`).
* `docs/DEAD_ENDS.md` - Complete record of all 7 verified dead-ends and their exact mathematical causes.
* `scripts/test_sstcq.py` & `scripts/verify_lean.sh` - End-to-end Python/Triton and Lean 4 verification suites.

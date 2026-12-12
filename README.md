# OPQuant (`opq`)

**OPQuant: Online Vector Quantization with Optimal Rate Allocation and Nested Voronoi Lattices**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Paper:** [`paper/main.pdf`](paper/main.pdf)

OPQuant decomposes online vector and attention quantization into six orthogonal axes:

1. **Basis (Axis 1):** Zero-storage $O(D \log D)$ global orthonormal transforms: `FWHT` for $D = 2^k$ ($\max|H_{ij}| = 1/\sqrt{D}$) and the $O(3)$-minimax Kronecker reflector $H_3 \otimes H_{2^k}$ for $D = 3 \cdot 2^k$ ($\max|H_{ij}| = 2/\sqrt{3D}$).
2. **Tensor Rate (Axis 2):** Continuous asymmetric K-vs-V allocation $b_K^* - b_V^* = \frac{1}{2}\log_2 \hat{\gamma}$ calibrated zero-shot from two validation probes ($< 5$ s), snapped onto mixed-radix levels $q \in \{2,3,4,5,6,8,12,16,32\}$ ($< 1.021\times$ worst-case rounding penalty).
3. **Rescaling (Axis 3):** Continuous per-vector scale family $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$ ($\lambda \in [0, 1]$) unifying MSE-optimal ($\lambda=0$), norm-preserving ($\lambda=1/2$), and zero-bias inner-product ($\lambda=1$) reconstruction at zero extra bits.
4. **Packing & Shaping (Axes 4 & 5):** Bijective 8D Conway-Sloane nested Voronoi lattices ($E_8 / q E_8$) with power-law radial companding (zero lookup tables, $O(1)$ random access), cutting both packing and spherical-shaping gaps simultaneously at fixed rate ($< 1.376\times$ asymptotic gap to Shannon's bound). Also supports 1D scalar integer-ratio 2-bit codes $\{-10, -3, +3, +10\} \cdot d$.
5. **Support & Heterogeneity (Axis 6):** Exact KKT decoupling separating global K/V rate allocation from zero-sum per-layer water-filling and sparse-attention support eviction (per-row `Q8` sparse-indexer compression, $3.88\times$).

All analytical bounds and memory-layout certificates are formally verified in Lean 4 (70 theorems across 6 modules, zero `sorry`s, standard axioms only).

## Key Results (Single RTX 3090, 24 GB)

* **Vector Search (`OpenAI3-1536`, 100K train / 1K query, 10 Haar seeds):** Bijective $E_8/qE_8 + s_{\text{ip}}$ beats 1D `EDEN`/`OPQuant` ($1.20\times$--$1.28\times$ lower $D_{\text{prod}}$), Extended `RaBitQ` ($1.20\times$--$1.56\times$), and `TurboQuant_prod` ($3.20\times$--$7.28\times$) across $b = 1..4$, with the highest Recall@1 and Recall@10 at every bit-width. Zero-matrix $H_3 \otimes H_{512}$ (2-stage RHT) matches dense $1536\times 1536$ Haar within $0.9\%$.
* **Zero-Shot Rate Prediction (6 LLM Architectures):** Two-probe validation calibration ($1.8$--$4.4$ s) hits or statistically ties the oracle K/V split on `11/12` budget checks (`7/8` on 4 strictly blind models), capping worst-case KL regret at `1.16x` vs. `1.96x` (fixed 2-bit gap) and `24.5x` (symmetric).
* **Non-Power-of-2 Heads (`Phi-3.5-mini`, $D = 96$):** Global $H_3 \otimes H_{32}$ cuts 4K WikiText-103 KL by `1.18x` on 1D and `1.57x` on $E_8$ vs. tiled `3x FWHT-32`.
* **Dense LLMs (`Qwen3-4B`, `Llama-3.1-8B`):** Combining $E_8/qE_8$, mixed-radix rates, and 1-pass decoupled Axis-2/6 Fisher water-filling cuts 8K WikiText KL `1.57x` (`Llama-3.1-8B`, `0.0142` vs. `0.0223`) and `2.75x` (`Qwen3-4B`, `0.0402` vs. `0.1105`) below `TurboQuant` (3.5b, `3.625` packed bpe) at matched memory. At `3.31` bpe with zero residual buffer, `OPQuant` $E_8$ reaches `90.0%` GSM8K on `Qwen3-4B` and `50.44` LongBench-E AVG on `Llama-3.1-8B` (matching `BF16` `51.54` within paired 95% CI `[-3.38, +1.18]`).
* **Million-Token Single-GPU Serving (`Qwen4-35B-A3B`):** Serves `1,048,576` tokens 100% in 24 GB VRAM (`4.46 GiB` KV + `Q8` indexer, `4.73 GiB` total with shared RoPE/pages, `215 MiB` free), achieving `15/15` exact passes across 5-seed 1M-token RULER (Wilson 95% CI `[79.6%, 100%]`).

## Quick Start

```python
import torch
from opq import OPQConfig, OPQuantizer, apply_transform, solve_decoupled_kkt

x = torch.randn(32, 1536)  # works for D = 2^k or D = 3 * 2^k
y = apply_transform(x)     # zero-storage FWHT or H_3 (x) FWHT_{D/3}

quant = OPQuantizer(device="cpu")
y_hat = quant.quantize_rotated(y, OPQConfig(radix=4, lattice_dim=8, lam=1.0))
x_hat = apply_transform(y_hat)
```

## Repository Layout

* `opq/` - Unified Python implementation (`OPQuantizer`, `apply_transform`, `decode_e8`, `solve_decoupled_kkt`).
* `OPQ/` - 70 Lean 4 theorems across 6 modules (`OptimalAxisTheory.lean`, `UnifiedQuantTheory.lean`, `PlatonicLimits.lean`, `DecoupledInvariantBounds.lean`, `AsymmetricDistortionBounds.lean`, `AsymmetricVoronoiKV.lean`).
* `paper/` - Paper source (`main.tex`, `references.bib`), compiled PDF (`main.pdf`), and figure generation script (`paper/scripts/generate_theory_figures.py`).
* `patches/` - Fused Ampere (`sm_86`) CUDA/C++ patches (`strata_opquant.diff`, `idx_q8.hpp`).
* `benchmarks/` - Reproducible benchmark scripts and RTX 3090 JSON results (`benchmarks/results/`).
* `scripts/verify_lean.sh` - End-to-end Lean 4 build, zero-`sorry` audit, and axiom check.

## Reproduction Commands

```bash
# 1. Verify all 70 Lean 4 theorems (zero sorrys, standard axioms only)
./scripts/verify_lean.sh

# 2. Regenerate all paper figures from benchmarks/results/*.json
python3 paper/scripts/generate_theory_figures.py

# 3. Compile paper/main.pdf
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
```

## Citation

```bibtex
@misc{nogueira2026opquant,
  title={OPQuant: Online Vector Quantization with Optimal Rate Allocation and Nested Voronoi Lattices},
  author={Nogueira, Fernando},
  year={2026},
  howpublished={\url{https://github.com/OhRats-Technologies/opq}}
}
```

# OPQuant (`opq`)

**OPQuant: Online Vector Quantization with Optimal Rate Allocation and Nested Voronoi Lattices**

**Author:** Fernando Nogueira (OhRats Technologies | University of Ottawa)  
**Paper:** [`paper/main.pdf`](paper/main.pdf)

OPQuant shows that the six operational axes of online vector and attention quantization (orthogonal basis, scalar rescaling, lattice packing, shaping, tensor rate split, and layer/support allocation) factor into three decoupled operators on the quantization triple $(V, M, \mu)$:

1. **Conformal Symmetry $\mathrm{CO}(D) = O(D) \times \mathbb{R}_{>0}$ (Axes 1 & 3):** Zero-storage $O(D \log D)$ global orthonormal transforms (`FWHT` for $D = 2^k$, exact $O(3)$-minimax Kronecker reflector $H_3 \otimes H_{2^k}$ for $D = 3 \cdot 2^k$, and 2-stage RHT $H\Sigma_2 H\Sigma_1$ proved to match dense Haar fourth-moment block-norm variance to $1 + 2/D$), paired with affine-conformal Key gauge centering and the continuous ray-scaling invariant $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$ ($\lambda \in [0, 1]$) for zero-bit unbiased inner products.
2. **Conformal Lattice Quotients $\Lambda/q\Lambda$ (Axis 4):** Pure conformal Conway-Sloane nested Voronoi lattices ($E_8 / q E_8$, zero lookup tables, exact mod-$q$ integer bijection, $O(1)$ random access), alongside a proof of the **Conformal Obstruction of Radial Companding** in $m \ge 2$ showing why nonlinear radial warps squash Voronoi cells ($+2.61$ dB floor in 8D). Also supports 1D scalar integer-ratio 2-bit codes $\{-10, -3, +3, +10\} \cdot d$.
3. **Spectral Metric Isotropy & Hierarchical Water-Filling (Axes 5, 2 & 6):** One unified Spectral Metric Isotropy law ($\mathcal{K}_{\text{iso}}(A) = \operatorname{tr}_w(A)/\det_w(A) \ge 1$, also yielding Conformal Obstruction) acting across three nested scales:
   * **Micro-scale (Axis 5):** Fixed-$\Delta$ variable-radix **Rank-Partitioned Water-Filled $E_8$** across the $M = D/8$ blocks of each vector/head (exact dual to NestQuant's fixed-$q$ multi-$\beta$ union codes, capturing the $1.139\times$ AM/GM gain at strictly fixed rate, $1\times$ $E_8$ decode, zero calibration data, and zero `zstd`).
   * **Meso-scale (Axis 2):** Two-probe validation calibration ($< 5$ s) predicting each model's optimal Key/Value bit split $b_K^* - b_V^* = \frac{1}{2}\log_2 \hat{\gamma}$ ($13/12 \approx 1.083\times$ worst-case mixed-radix snapping penalty at adjacent radix ratio $3/2$).
   * **Macro-scale (Axis 6):** Zero-sum per-layer Fisher offsets and KKT sparse-support eviction (per-row `Q8` sparse-indexer compression, $3.88\times$).

All analytical bounds and memory-layout certificates are machine-checked in Lean 4 across **3 Lean 4 modules (53 theorems, zero `sorry`s, standard axioms only)**.

## Key Results (Single RTX 3090, 24 GB)

* **Vector Search (`OpenAI3-1536`, 100K train / 1K query, 10 Haar seeds):** Rank-Partitioned Water-Filled $E_8 + s_{\text{ip}}$ (calibrated strictly on synthetic Gaussians) hits $D_{\text{prod}} = 1.535\mathrm{e}{-5}$ at `3.014b` (`94.59%` R@1, `95.21%` R@10) and $3.666\mathrm{e}{-6}$ at `4.014b` (`97.16%` R@1, `97.51%` R@10), beating Extended `RaBitQ` (`1.63x`--`2.05x`), 1D `EDEN`/`OPQuant` (`1.50x`--`1.68x`), and `TurboQuant_prod` (`7.75x`--`9.55x`). Both zero-matrix $H_3 \otimes H_{512}$ and Paley $H_{12} \otimes H_{128}$ match dense Haar within `0.1%`--`0.3%`.
* **Zero-Shot Rate Prediction (6 LLM Architectures):** Two-probe validation calibration hits or statistically ties the oracle K/V split on `11/12` checks (`7/8` on 4 strictly blind models, `1.021x` mean regret).
* **Non-Power-of-2 Heads (`Phi-3.5-mini`, $D = 96$):** Global $H_3 \otimes H_{32}$ and Paley $H_{12} \otimes H_8$ perform comparably and cut 4K WikiText-103 KL up to `1.65x`--`1.71x` below tiled `3x FWHT-32`.
* **Dense LLMs (`Qwen3-4B`, `Llama-3.1-8B`):** Rank-WF $E_8$ strictly dominates `NestQuant` ($k=4$, both symmetric and asymmetric), `TurboQuant` (3.5b), `KIVI-2b`, and `PolyKV` across all tested budgets:
  * `Llama-3.1-8B` (8K WikiText-103): Rank-WF $E_8$ reaches KL `0.0242` (`3.124b`), `0.0125` (`3.624b`), `0.0082` (`4.010b`, zero calib.), and `0.0063` (`4.122b`, `1.34x` below `NestQuant` `q=14` at `4.182b`), while zero-calibration Gauge-K reaches `0.0356` (`3.070b`), `0.0153` (`3.607b`), and `0.0084` (`4.010b`); un-regularized per-head Fisher (`2*L*H_kv`) is noisier (`0.0902` at `3.125b`, `0.0480` at `3.625b`) than layer-level Fisher, while Barnes-Wall $\Lambda_{16}$ verifies $G(\Lambda_{16}) = 0.06830$ (`+0.93 dB` asymptotic gap).
  * `Qwen3-4B` (8K WikiText-103): 2-stage RHT + zero-calibration Rank-WF $E_8$ reaches KL `0.0773` (`3.098b`), `0.0378` (`3.556b`), and `0.0133` (`4.107b`); adding zero-cost prefix Key gauge centering lowers KL to `0.0506` (`3.098b`), `0.0180` (`3.556b`, `8.22x` below `NestQuant`), and `0.0109` (`4.107b`, beating `PolyKV` at `5.500b` / `0.0113`). On matched `R=128` GSM8K ($n=100$), `OPQuant` $E_8$ reaches `93.0%` (matching `BF16` oracle vs. `KIVI-2b`'s `91.0%`; at `R=0`, $E_8$ vs. 1D is significant at exact McNemar $p=0.0215$).
* **Million-Token Single-GPU Serving (`Qwen4-35B-A3B`):** Serves `1,048,576` tokens 100% in 24 GB VRAM (`4.46 GiB` KV + `Q8` indexer, `4.73 GiB` total with shared RoPE/pages, `215 MiB` free), achieving `15/15` exact passes across 5-seed 1M-token RULER (Wilson 95% CI `[79.6%, 100%]`).

## Quick Start

```python
import torch
from opq import (
    DEFAULT_RANK_WF_128,
    OPQConfig,
    OPQuantizer,
    apply_inverse_transform,
    apply_transform,
    make_rht_signs,
)

x = torch.randn(32, 128)
signs = make_rht_signs(128, stages=2, seed=2026)
y = apply_transform(x, signs=signs)

quant = OPQuantizer(device="cpu")
cfg = OPQConfig(rank_partition=DEFAULT_RANK_WF_128["r32"], lam=0.0)
y_hat = quant.quantize_rotated(y, cfg)
x_hat = apply_inverse_transform(y_hat, signs=signs)
```

## Repository Layout

* `opq/` - Unified Python implementation (`OPQuantizer`, `RankPartitionSpec`, `apply_transform`, `make_rht_signs`, `decode_e8`, `solve_hierarchical_waterfilling`).
* `OPQ/` - 53 Lean 4 theorems across 3 modules (`ConformalSymmetry.lean`, `LatticePacking.lean`, `SpectralWaterFilling.lean`).
* `paper/` - Paper source (`main.tex`, `references.bib`), compiled PDF (`main.pdf`), and figure generation script (`paper/scripts/generate_theory_figures.py`).
* `patches/` - Fused Ampere (`sm_86`) CUDA/C++ patches (`strata_opquant.diff`, `idx_q8.hpp`).
* `benchmarks/` - Reproducible benchmark scripts and RTX 3090 JSON results (`benchmarks/results/`).
* `scripts/verify_lean.sh` - End-to-end Lean 4 build, zero-`sorry` audit, and axiom check.

## Reproduction Commands

```bash
# 1. Verify all 53 Lean 4 theorems across all 3 modules (zero sorrys, standard axioms only)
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

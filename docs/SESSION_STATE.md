# Session State

* **Status:** Canonical Platonic OPQuant (`SS-TCQ`) complete, verified in Lean 4, implemented with fused Triton GPU kernels, and validated from scratch on RTX 3090.
* **Lean 4 Verification (`./scripts/verify_lean.sh`):** 62 theorems across 4 modules (`ConformalSymmetry`, `LatticePacking`, `SpectralWaterFilling`, `MetricTransformCoding`), zero `sorry`s, standard axioms only.
* **Python / Triton Verification (`scripts/test_sstcq.py`):** All 5 suites pass (exact ball cardinality vs. integer DP `err=0.00e+00`, bit-exact Triton vs. PyTorch Viterbi for `S=16, 64`, exact `Phi_T` bijection, `EnumerativeBallCodec` roundtrip, conformal scale invariants, and `fast_radius=True` single-pass mode).
* **Canonical Benchmarks (`benchmarks/bench_canonical_sstcq.py` -> `benchmarks/results/canonical_sstcq_3090.json`):**
  * Synthetic $\mathcal{N}(0, I_D)$: `+0.21 dB` (`1.049x` at `D=128, R=5b`) and `+0.28 dB` (`1.068x` at `D=1536, R=4b`) above Shannon's bound.
  * `OpenAI3-1536` (10-seed Haar & 3-seed $H_3 \otimes H_{512}$): `D_prod = 2.697e-6` (`97.66%` R@1, `100%` R@10) at `4.0000b` (`2.78x` below Extended RaBitQ, `1.36x` below Rank-WF $E_8$).
  * Dense LLMs (0 exact sinks, 8K WikiText-103 + 4K GSM8K): `1.53x` to `1.91x` lower KL than Rank-WF $E_8$ at strictly matched or lower bpe across `Qwen3-4B` and `Llama-3.1-8B`.
* **Pending:** Rewriting `paper/main.tex` to center on `SS-TCQ` and consolidating git branches onto `main`.

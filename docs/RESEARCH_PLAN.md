# OPQuant Research Plan & Execution Status

**Working Paper Title (Double-Blind Safe):**
*Decoupled Asymmetric Voronoi Quantization: Formally Verified Compression for Gibbs-Simplex Attention and Vector Search*
*(Camera-ready system name: OPQuant - OhRats Pack Quantization)*

**Target Venues:** MLSys / NeurIPS / ICLR.

---

## 1. Completed Milestones (Verified & Pushed to `main`)

* [x] **43 Machine-Checked Lean 4 Theorems (zero `sorry`s, standard axioms only):**
  * `OPQ/AsymmetricVoronoiKV.lean` (14): softmax bounds, Key bit-width lower bound, $N$-independent Value contraction, FWHT invariance/pullback, branchless Voronoi optimality, Q8 indexer ranking, 1M byte certificate (`4.73 GiB`).
  * `OPQ/AsymmetricDistortionBounds.lean` (15): optimal ridge $b_K^* - b_V^* = \frac{1}{2}\log_2\gamma$, off-ridge penalty $(4^{-\eta}+4^\eta)/2$, strict smaller-budget dominance (`PolyKV`), Hadamard $1/\sqrt{D}$ outlier contraction (`KIVI`), softmax shift-invariance, Pythagorean `<0.00011%` centroid gap, two-constant direct-Key vs. QJL dominance.
  * `OPQ/DecoupledInvariantBounds.lean` (5): zero-bit scale-projection family $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$, geometric-mean identity $s_{\text{mse}} s_{\text{ip}} = s_{\text{norm}}^2$, and concrete `2.7x-5.0x` $D_{\text{prod}}$ dominance over QJL-based `TurboQuant_prod`.
  * `OPQ/PlatonicLimits.lean` (9):
  * `OPQ/UnifiedQuantTheory.lean` (11): Universal Bias-MSE Pareto Hyperbola, codebook optimality equivalence, exact 2x stochastic-dithering vs. 1/alpha projection dichotomy, 2-probe gamma recovery & flat-basin robustness law, and RHT sign-flip second-moment isotropy.
  * `OPQ/PlatonicLimits.lean` (9): unitary incoherence saturation (`0.00 dB`), integer rounding bound ($\le 5/4$), Panter-Dite space-filling/shaping factorization, Gibbs 4-symbol entropy ceiling, $M$-dim water-filling `GM/AM` gain, and full KKT non-negative eviction + split optimality.
* [x] **`Qwen4-35B-A3B` 1M-Token Consumer-GPU Serving (RTX 3090, 24 GB):** 64K/640K/1M NIAH + `$549` math + conv recall, AA-LCR v1.1 parity, and `100.0%` RULER at `128K`, `512K`, and **`1M` (`955,175`-token prefix, 100% VRAM + MTP)**.
* [x] **`Qwen3-4B-Instruct-2507` Dense GQA Suite:** 21-point `(bK, bV)` WikiText-103 scaling-law fit ($\gamma = 35.39$, $b_K^* - b_V^* = 2.57$ bits), GSM8K (100 Qs), Clean RULER 32K (all 10 methods), RTX 3090 GPU quantization microbenchmark, and Section 4.3 oracle outlier-channel-split `TurboQuant` fairness check.
* [x] **`Meta-Llama-3.1-8B-Instruct` Dense GQA Suite:** WikiText-103 + GSM8K across 10 methods (`OPQuant` `86%` GSM8K matching `BF16` `85%`, `OPQuant-K6/V4` beating `PolyKV` with `2.14x` lower KL).
* [x] **`OpenAI3-1536` DBpedia (100K train / 1K query):** Exact TurboQuant Section 4.1 reproduction + zero-bit decoupled $s_{\text{ip}}$ validation (`2.49x-4.76x` lower $D_{\text{prod}}$ vs `TurboQuant_prod`, `2.94x-7.18x` faster GPU quantization).
* [x] **Paper Draft & Automated Vector Figures (`paper/main.pdf`, 11 pages):** 5 reproducible PDF/PNG figures, compact headline tables, explicit Operational Design Guidelines box, Appendix A (43-theorem inventory), Appendix B (full grids), and Appendix C (6-axis Platonic limits).

---

## 2. Active & Queued Experiments (Single RTX 3090 `fernix`)

* [ ] **Active (`PID 1729348`):** `Meta-Llama-3.1-8B-Instruct` Official **LongBench-E** (6 methods x 13 tasks, 312 stratified examples). `bf16` (`51.54`), `opquant` (`50.44`), `opquant_k5v3` (`49.46`) completed; `turboquant_outlier_3.5`, `turboquant_outlier_2.5`, `kivi_2b` finishing.
* [ ] **Queued Track A (`benchmarks/bench_axis3_kv_scale.py`):** Test Axis 3 zero-bit decoupled scales ($s_{\text{mse}}$, $s_{\text{norm}}$, $s_{\text{ip}}$) directly on live `Qwen3-4B` and `Llama-3.1-8B` KV Keys at $b_K \in \{2, 3, 4\}$ (WikiText-103 8K PPL/KL + GSM8K).
* [ ] **Queued Track B (`benchmarks/bench_axis5_6_heterogeneity.py`):**
  1. **Axis 5 empirical entropy $H(p)$:** Measure actual symbol frequencies and Shannon entropy of `V2-Voronoi` codes across real `Qwen3-4B` and `Llama-3.1-8B` KV streams (verifying the `~1.91`-bit theoretical ceiling).
  2. **Axis 6 per-layer $\gamma_\ell$ spectrum:** Measure per-layer KL sensitivity across all 36 layers of `Qwen3-4B`, compute empirical $\mathrm{GM}(\gamma_\ell)/\mathrm{AM}(\gamma_\ell)$, and benchmark a two-tier Axis 6 split (top-6 layers at `K5/V3`, 30 layers at `K4/V2`, avg `3.45` bpe) vs. uniform `K4/V2` (`3.31` bpe).
  3. **Context-length scaling law $\gamma(N)$:** Fit $\gamma(N)$ across $N \in \{1\text{K}, 4\text{K}, 8\text{K}, 16\text{K}\}$ on both `Qwen3-4B` and `Llama-3.1-8B` to test whether $b_K^*(N) - b_V^*(N)$ grows with $\ln N$ as predicted by `key_bitwidth_lower_bound`.

---

## 3. Next-Phase Multi-Hardware & Extended Tracks

* [ ] **Cross-Architecture GPU Benchmarking:** Benchmark `OPQuant` kernels vs. FP32-LUT and QJL across Ada (`sm_89`), Hopper (`sm_90`, FP8 Tensor Cores + 3.35 TB/s HBM), Blackwell (`sm_100`/`sm_120`, native `NVFP4`/`MXFP4`), and AMD CDNA/RDNA (wave64 DPP butterflies + `int8` MFMA).
* [ ] **Paper Polish & Camera-Ready Freeze:** Integrate completed `LongBench-E` Table 1 row, Axis 3 KV-Key results, and Axis 5/6 + $\gamma(N)$ scaling data into `paper/main.tex` and Figure 5; eliminate remaining `\hbox` warnings; package double-blind reproducibility artifact.
* [ ] **Optional Separate Note (Outside Core LLM KV Paper):** IBM Quantum Heron QPU shot-complexity comparison of depth-1 $H^{\otimes 8}$ SWAP/Hadamard inner-product estimation vs. classical $b$-bit `OPQuant` $s_{\text{ip}}$.

# OPQuant Research Plan (Reviewer-Proof Roadmap)

**Working Paper Title (Double-Blind Safe):**
*Asymmetric Voronoi KV Quantization: Formally Verified Hardware-Exact Compression for Million-Token Inference*
*(Public / camera-ready system branding: OPQuant - OhRats Pack Quantization)*

**Target Venues:** MLSys / NeurIPS (Systems or Main Track) / ICLR.

---

## 1. Core Positioning Against 2025-2026 Prior Art

Reviewers will immediately ask: *"How is this different from TurboQuant (ICLR 2026), KIVI (ICML 2024), KVQuant (NeurIPS 2024), AsymKV (COLING 2025), and PolyKV (2026)?"*

We pre-empt this directly by NOT claiming to have invented asymmetric K > V precision or Hadamard + Lloyd-Max quantization in isolation. Instead, we claim four concrete, verifiable contributions:

1. **Machine-Checked Formal Theory (Lean 4, zero `sorry`s):**
   - Exact extreme-value Key bit-width lower bound ($\sqrt{2 \ln N}$ softmax logit noise amplification) vs. $N$-independent convex Value contraction.
   - Exact closed-form optimal asymmetric bit allocation ($b_K^* - b_V^* = \frac{1}{2}\log_2 \gamma(N)$), proving strict dominance over symmetric quantization (including equal-budget TurboQuant) by the exact factor $2\sqrt{\gamma}/(\gamma + 1) < 1$ for all $\gamma > 1$.
   - Exact Pythagorean centroid-perturbation certificate proving that snapping continuous 2-bit Gaussian Lloyd-Max centroids to exact `int8` integer ratios `{-10, -3, +3, +10} * d` adds `< 1.2e-7` squared error (`< 0.00011%` of 2-bit Gaussian MSE).
   - Direct Key inner-product distortion dominance over `(b - 1)`-bit MSE + 1-bit QJL splits (`TurboQuant_prod`) whenever $b_K \ge b_{\text{TQ}}$.

2. **Hardware-Exact Integer-Ratio Codebook (`{-10, -3, +3, +10} * d`):**
   - Eliminates floating-point centroid lookup tables (LUTs) used in TurboQuant / KVQuant / PolyKV.
   - Executes directly on `int8` Tensor Cores (`mma16816`) and `dp4a` with one FP16 head-RMS scale per 256 elements (`68 B/head`, `2.125` actual bits/elem).
   - Eliminates the second-stage QJL inner-product pass and performs inverse `FWHT-256` once per attention output vector rather than per cached token.

3. **Zero-Eviction 1M-Token Consumer-GPU Proof:**
   - `3.31` actual packed KV bits/elem (`4.50` K + `2.125` V, all scales included) plus per-row Q8 sparse-indexer compression (`132 B/block`, `-0.93 GiB` at 1M).
   - Fits `Qwen4-35B-A3B` + `1,048,576`-token context + all `10,240` experts + MTP 100% inside a single 24 GB RTX 3090 with zero token eviction.

4. **General Tensor / Weight Packing Extension (Ablation Track):**
   - Evaluates the standalone `FWHT-256 + {-10, -3, +3, +10}` primitive on dense embeddings (ANN search, directly comparable to TurboQuant's GloVe/OpenAI embedding benchmark) and Hessian-aware (LDLQ/GPTQ) MoE expert weight compression.

---

## 2. Pre-Empting the 7 Standard Reviewer Objections

| Reviewer Objection | Required Evidence to Pre-Empt It |
| :--- | :--- |
| **"Only tested on one exotic MoE model (Qwen4-35B-A3B) in a custom engine."** | Evaluate on at least **2 standard dense GQA open models** (`Qwen3-4B-Instruct-2507`, `Llama-3.1-8B-Instruct` or `Qwen3-8B`) in standard PyTorch/HuggingFace in addition to `Qwen4-35B-A3B` in Strata. |
| **"No apples-to-apples comparison at matched total bit budget."** | Compare strictly at matched actual packed bits/elem (including all scales, zero-points, and residual buffers): `OPQuant (3.31 bpe)` vs. `TurboQuant_prod (3.5 bpe, 2.5 bpe)`, `TurboQuant_mse (3.0 bpe, 3.5 bpe)`, `KIVI (K2V2 + residual, ~2.6-3.0 bpe)`, `KVQuant-style (3.0 bpe)`, `PolyKV (K8V3, 5.5 bpe)`, and `Uniform FWHT Q3 (3.0 bpe)`. |
| **"What if you reverse the asymmetry (K2 / V4)?"** | Include the **asymmetry direction ablation**: `K4/V2-Voronoi` vs. `K2-Voronoi/V4` vs. `K3/V3` vs. `K4/V4` at 64K, 128K, and 512K. Proves empirically that the gain comes from putting bits on Keys, not just averaging 3 bits. |
| **"2-bit Values hurt reasoning/math even if NIAH passes."** | Run **GSM8K** (specifically targeting the published vLLM TurboQuant 3-bit drop on Qwen3-4B: `0.900 -> 0.720`), **AA-LCR v1.1** (100K multi-document reasoning), **LongBench**, and **RULER** (`MK-NIAH`, `VT-5hop`, `FWE`, `QA`) with generous `max_new >= 2048` so formatting never truncates. |
| **"Your 1M result only works because Qwen4 has sparse QSA attention."** | Separate the **dense KV cache** results (`Qwen3-4B` / `Llama-3.1-8B` full dense attention without QSA indexer) from the **sparse-indexer Q8** result (`Qwen4-35B-A3B`), showing both standalone KV gains and orthogonal stacking with sparse routing. |
| **"Are your CUDA kernels actually faster than FP16 LUT dequant and QJL?"** | Run isolated **CUDA kernel microbenchmarks** on RTX 3090 (`sm_86`): measure decode attention latency (ms) and effective HBM bandwidth (GB/s) of `OPQuant` (`{-10,-3,+3,+10}` Tensor Core / register unpack) vs. `FP16`, `q4_0`, `TurboQuant_mse` (FP32 LUT), and `TurboQuant_prod` (MSE + QJL 2-pass) across `N = 8K..1M`. |
| **"Does the Lean 4 formalization hide `sorry`s or unrealistic axioms?"** | Publish a 1-command reproducibility check (`lake build OPQ` + `#print axioms` script verifying only `[propext, Classical.choice, Quot.sound]` across all 22 theorems) and explicitly map each theorem to its empirical figure/table in the paper. |

---

## 3. Experimental Matrix & Execution Phases

### Phase 1: Immediate Verification on `fernix` (Days 1-2)
1. **Finish RULER 128K + 512K (`max_new=2048`) on `Qwen4-35B-A3B`** (`q4_0` vs. `OPQuant`), plus RULER 1M (`OPQuant` 100% VRAM).
2. **Run Synthetic Distortion Verification (`benchmarks/bench_competition.py --mode synthetic`):**
   - Verify empirically across 10,000 random and heavy-tailed vectors:
     - 2-bit `{-10,-3,+3,+10}` vs. continuous Gaussian Lloyd-Max (`TurboQuant_mse`) vs. naive `q2_0` amax.
     - Inner-product distortion of `OPQuant K4` vs. `TurboQuant_prod (3.5b, 2.5b)` vs. `KIVI`.
     - End-to-end synthetic softmax attention error scaling from $N = 10^3$ to $N = 10^6$ (comparing `K4/V2`, `K2/V4`, `K3/V3`, `TurboQuant 3.5b`, `TurboQuant 2.5b`).
3. **Run Dense GQA Model Benchmarks on `Qwen3-4B-Instruct-2507` (`benchmarks/bench_competition.py`):**
   - WikiText-2 / long-context perplexity + token-level KL divergence (`4K`, `16K`, `32K`).
   - GSM8K (200-problem subset or full 1,319 test set): `BF16` vs. `OPQuant (K4/V2)` vs. `TurboQuant_prod (3.5b / 3.0b)` vs. `KIVI (2b)` vs. `Uniform Q3` vs. reversed `K2/V4`.
   - RULER (`MK-NIAH`, `VT`, `FWE`) at `32K` and `64K` on dense GQA attention.

### Phase 2: Cross-Model Generalization & Vector Search (Days 3-5)
4. **Second Dense Model Family (`Llama-3.1-8B-Instruct` or `Mistral-7B`):**
   - Replicate LongBench + RULER (32K / 64K / 128K) + GSM8K head-to-head against `TurboQuant` (`3.5b`, `2.5b`), `KIVI`, and `KVQuant`.
5. **ANN Vector Search Benchmark (Optional General-Primitive Section):**
   - Compare 2-bit `OPQuant` (`FWHT + {-10,-3,+3,+10}`) vs. 2-bit `TurboQuant_mse` vs. Binary Quantization on Recall@10 over 100K normalized embeddings, showing matched recall with exact `int8` dot-product hardware throughput.

### Phase 3: Systems & Kernel Microbenchmarks (Days 6-7)
6. **Isolated Attention Kernel Benchmark (RTX 3090 `sm_86`):**
   - Measure prefill and decode latency/bandwidth vs. context length (`8K` to `1M`) for `FP16`, `INT8`, `q4_0`, `OPQuant`, `TurboQuant-LUT`, and `TurboQuant-QJL`.
7. **Full AA-LCR v1.1 Evaluation (30 document bundles, 100 questions) with Thinking Enabled vs. Disabled:**
   - Measure `q4_0` vs. `OPQuant` parity using the official AA-LCR v1.1 equality judge prompt.

### Phase 4: Paper Writing & Artifact Freeze (Days 8-10)
8. **LaTeX Paper Draft (`paper/`):**
   - Clear theorem-to-experiment traceability table.
   - Honest failure-mode analysis (including peripheral metadata noise under `V2-Voronoi` and where `K4/V3` is preferable when MTP is off).
   - Double-blind anonymized artifact package + camera-ready `OhRats-Technologies/opq` release.

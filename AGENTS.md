# AGENTS.md - OPQuant (`OhRats-Technologies/opq`) Repository Memory & Playbook

This file is the authoritative operational memory for AI agents and engineers working on `OPQuant` (OhRats Pack Quantization). Read this before editing Lean proofs, CUDA patches, benchmarks, or `paper/main.tex`.

---

## 1. Core Architecture & Scientific Claim

`OPQuant` is a formally verified, hardware-exact quantization framework built on the **6-Axis Rate-Distortion-Complexity (R-D-C) Decomposition**:

1. **Axis 1 (Basis / Transform Incoherence):** Register-level orthonormal `FWHT-256` (or `FWHT-128` for `head_dim=128`), $O(d \log d)$ compute, zero stored matrices, saturating the unitary incoherence lower bound $\max_{i,j}|H_{ij}| = 1/\sqrt{D}$ (`0.00 dB` gap).
2. **Axis 2 (Tensor Rate / Reverse Water-Filling):** Asymmetric K-vs-V precision along the optimal Pareto ridge $b_K^* - b_V^* = \frac{1}{2}\log_2 \gamma(N)$. Hardware default: `K4` block-32 `q4_0` (`144 B/head`, `4.500` bpe) + `V2-Voronoi` integer-ratio `{-10, -3, +3, +10} * d` (`d = 0.15104176 * RMS`, `68 B/head`, `2.125` bpe) = **`3.3125` actual packed bpe** (`4.83x` vs. BF16/FP16). Upper ridge points: `K5/V3` (`4.125` bpe), `K6/V4` (`5.125` bpe).
3. **Axis 3 (Invariant / Gain-Shape Projection):** Decoupling the single per-vector scale slot $s(\lambda) = s_{\text{mse}}^{1-\lambda} s_{\text{ip}}^\lambda$ ($\lambda \in [0, 1]$) on any fixed code $c = Q(Hx)$ switches at zero extra bits between exact MSE optimality ($\lambda = 0$, $s_{\text{mse}} = \langle y, c\rangle / \|c\|_2^2$), exact norm preservation ($\lambda = 1/2$, $s_{\text{norm}} = \|y\|_2 / \|c\|_2$), and zero-bit unbiased inner-product estimation ($\lambda = 1$, $s_{\text{ip}} = \|y\|_2^2 / \langle y, c\rangle$), eliminating 1-bit QJL completely (`2.49x` to `4.76x` lower $D_{\text{prod}}$ than `TurboQuant_prod`).
4. **Axes 4 & 5 (Lattice Space-Filling & Variable-Rate Entropy):** Explicitly quantified Platonic gaps (`1.53 dB` space-filling $\frac{\pi e}{6}$ and `2.81 dB` shaping $\frac{3\sqrt{3}}{e}$ asymptotically; `< 1.88x` combined at 2 bits; `~0.09` bits entropy redundancy at 2 bits) traded deliberately for zero-LUT register-constant unpacking (zero softmax quantization error) and $O(1)$ random-access KV indexing.
5. **Axis 6 (Spatio-Temporal & Support Heterogeneity):** Unified by KKT non-negative reverse water-filling $b_u^* = \max(0, \frac{1}{2}\log_2(\gamma_u / \mu))$, covering both sparse support eviction ($b_u^* = 0$, implemented via per-row `Q8` sparse-indexer compression `132 B/block`, `-0.93 GiB` at 1M tokens) and layer/head sensitivity heterogeneity ($\mathrm{GM}(\gamma)/\mathrm{AM}(\gamma)$ gain).

---

## 2. Environment & Toolchains (Machine: `fernix`)

* **Hardware:** Single NVIDIA GeForce RTX 3090 (24 GiB VRAM, Ampere `sm_86`). Never launch two GPU benchmark scripts concurrently; always queue sequentially behind any active GPU PID.
* **PyTorch / HF Python venv:** `/home/fer/Projects/jepa-loop-world-model/.venv/bin/python` (has `torch`, `transformers`, `pyarrow`, `huggingface_hub`, `numpy`; does NOT have `matplotlib`).
* **Plotting Python:** `/usr/bin/python3` (has `matplotlib 3.11.2`, `numpy`). Always run `paper/scripts/generate_figures.py` with `/usr/bin/python3`.
* **Lean 4 Toolchain:** `export PATH="$HOME/.elan/bin:$PATH"` (`leanprover/lean4:v4.36.0` + Mathlib via shared workspace packages).
* **LaTeX Toolchain:** `latexmk -pdf -interaction=nonstopmode main.tex` inside `paper/` (`pdflatex`, `bibtex`, `pdfinfo`, `pdftoppm` all installed).
* **HuggingFace Auth:** Read-only token stored in `.env` (gitignored, `chmod 600`). **NEVER** commit `.env` or print the token in logs/commits.
* **Cached Local Models & Datasets:**
  * `Qwen/Qwen3-4B-Instruct-2507` (local HF cache)
  * `unsloth/Meta-Llama-3.1-8B-Instruct` (local HF cache, ungated exact-weight mirror of Llama-3.1-8B-Instruct)
  * `Qwen4-35B-A3B` (GGUF / Strata `0.1.74.2` runtime with `patches/strata_opquant.diff` + `patches/idx_q8.hpp`)
  * `THUDM/LongBench` (`data.zip` cached in `~/.cache/huggingface/hub/datasets--THUDM--LongBench/...`)
  * `Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M` (shards `0..2`, 115K vectors cached)
  * WikiText-103 and GSM8K parquets (paths defined in `benchmarks/bench_qwen3_competition.py`)

---

## 3. Formal Verification Protocol (61 Lean 4 Theorems, Zero `sorry`s)

Four Lean 4 modules exported from `OPQ.lean`:
* `OPQ/AsymmetricVoronoiKV.lean` (14 theorems)
* `OPQ/AsymmetricDistortionBounds.lean` (15 theorems)
* `OPQ/DecoupledInvariantBounds.lean` (12 theorems)
* `OPQ/PlatonicLimits.lean` (9 theorems)
* `OPQ/UnifiedQuantTheory.lean` (11 theorems)

**Verification command (must pass before any Lean or paper commit):**
```bash
export PATH="$HOME/.elan/bin:$PATH"
lake build OPQ
grep -rn "sorry" OPQ/  # must return only docstring comments, zero proof sorrys
```
Every theorem must depend strictly on standard axioms `[propext, Classical.choice, Quot.sound]`.

---

## 4. Known Pitfalls & Lessons Learned (Do Not Repeat)

1. **`Qwen3-4B-Instruct-2507` prompt formatting:** Do NOT inject `<think></think>` into RULER query suffixes for `Qwen3-4B-Instruct-2507` (non-thinking instruct model); it causes immediate EOS (`0%` on `bf16`). Use native `<|im_start|>assistant\n`.
2. **`KIVI` cache VRAM doubling:** In `QuantizedDynamicLayer._update_kivi`, never store duplicate `self.keys`/`self.values` alongside `kivi_quant_k`/`kivi_quant_v`. Already fixed in `benchmarks/bench_qwen3_competition.py`.
3. **LongBench-E JSONL parsing:** Never call `.splitlines()` on LongBench-E files; embedded Unicode line separators (`\u2028`) break JSON lines. Always use `.split("\n")`.
4. **Actual packed bpe accounting:** Always report *actual packed bits/element* including all FP16/FP32 scales and metadata (e.g., `OPQuant` = `3.313` bpe, `K4 q4_0` = `4.500`, `V2-Voronoi` = `2.125`, `TurboQuant 3.5b` = `3.625`, `PolyKV K8/V3` = `5.500`). Never compare nominal payload bits against packed bits.
5. **No fabricated numbers:** Every point in `paper/figures/` must be generated programmatically by `paper/scripts/generate_figures.py` directly from `benchmarks/results/*.json`.
6. **Writing style:** Keep prose concise, objective, and free of em dashes or emojis. Separate benchmark anchors from practitioner guidelines.
7. **Always commit and push `paper/main.pdf` with `paper/main.tex`:** Every time `paper/main.tex` is updated, recompile `paper/main.pdf` via `latexmk -pdf` and commit and push both `paper/main.tex` and `paper/main.pdf` together in the same commit.

---

## 5. Paper Build & Reproducibility Commands

```bash
# Regenerate all 5 vector PDF/PNG figures from JSON results
/usr/bin/python3 paper/scripts/generate_figures.py

# Compile paper/main.pdf
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
```

---

## 6. Active & Upcoming Roadmap

* **In-progress:** `benchmarks/run_llama31_longbench.py` (6 methods x 13 LongBench-E tasks on `Llama-3.1-8B-Instruct`).
* **Queued next on `fernix`:**
  1. `benchmarks/bench_axis3_kv_scale.py`: Axis 3 (`s_mse` / `s_norm` / `s_ip`) tested directly on live `Qwen3-4B` and `Llama-3.1-8B` KV Keys (`bK = 2, 3, 4`).
  2. `benchmarks/bench_axis5_6_heterogeneity.py`: Axis 5 empirical entropy $H(p)$ of real `V2-Voronoi` streams, Axis 6 per-layer $\gamma_\ell$ sensitivity spectrum + $\mathrm{GM}/\mathrm{AM}$ ratio + two-tier layer allocation test, and context-length $\gamma(N)$ scaling probe ($N = 1\text{K}, 4\text{K}, 8\text{K}, 16\text{K}$).
* **Upcoming multi-hardware & extended tracks:**
  * Cross-architecture GPU benchmarks (Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_100`/`sm_120`, AMD CDNA/RDNA).
  * Final integration of LongBench-E + Axis 3/5/6 numbers into `paper/main.tex`, tightening `\hbox` table margins, and freezing double-blind artifact.
  * Separate follow-up note (kept outside the main LLM KV paper): IBM Quantum Heron QPU shot-complexity comparison of depth-1 $H^{\otimes 8}$ SWAP/Hadamard inner-product estimation vs. classical $b$-bit `OPQuant` $s_{\text{ip}}$.

## Latest Session State (2026-12-11)
- **Status:** Complete theory-first preprint and canonical unified library (`opq/core.py`). All GPU tracks finished and integrated.
- **Lean 4:** **70 theorems/lemmas** verified across 6 modules (`./scripts/verify_lean.sh`, zero `sorry`s, standard axioms only), including `OPQ/OptimalAxisTheory.lean` ($O(3)$ minimax $H_3$, Kronecker $H_3 \otimes H_{2^k}$, mixed-radix `13/12` (ratio 3/2), 8D $E_8$ Zador-Gersho `< 1.376x`, Conway-Sloane $\Lambda/q\Lambda$ bijection, and Axis-2/6 KKT decoupling).
- **Manuscript:** *OPQuant: Online Vector Quantization with Optimal Rate Allocation and Nested $E_8$ Lattices* (Fernando Nogueira, OhRats Technologies | University of Ottawa) — `paper/main.tex` + `paper/main.pdf` (15 pages, single-column with clickable navigation header, 5 figures via `paper/scripts/generate_theory_figures.py`, zero overfull hboxes, zero undefined references).
- **Key Verified Benchmarks:**
  - `e8_openai3_10seed_3090.json`: 10-seed Haar-1536 `OpenAI3-1536` (`E8/qE8` beats 1D EDEN and Extended RaBitQ on every metric across $b=1..4$; zero-matrix $H_3 \otimes H_{512}$ matches dense Haar within `0.9%`).
  - `breakthrough_llm_complete_3090.json`: `Phi-3.5-mini` ($D=96$) $H_3 \otimes H_{32}$ cuts KL `1.18x--1.57x`; `Llama-3.1-8B` progressive stack `0.0507 -> 0.0395 -> 0.0310 -> 0.0278` at `3.12b` and `0.0142` at `3.63b` (`1.57x` below `TurboQuant-Outlier`); `Qwen3-4B` decoupled Axis-2/6 `0.0402` at `3.62b` (`2.75x` below `TurboQuant-Outlier`) and `90%` GSM8K (`R=0`) with $E_8$ Values.
  - `gamma_verified_test_results_3090.json` (`6882fc9`): 6-architecture zero-shot $\hat{\gamma}$ (`11/12` hit-or-tie, `1.021x` mean / `1.158x` max regret).
  - `qwen4_35b_ruler_1m_multiseed_opquant_3090.json`: `15/15` exact 1M RULER passes (Wilson 95% CI `[79.6%, 100%]`) on one 24 GB RTX 3090.

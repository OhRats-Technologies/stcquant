# OPQuant Session State & Handoff Ledger (2026-12-11, 19:45 EST)

## 1. Repository & Verification State (SUBMISSION-READY)
- **Repo:** `OhRats-Technologies/opq` (`/home/fer/Documents/OhRats-Technologies/opq` on `fernix`)
- **Lean 4 Proofs:** **61 machine-checked theorems and lemmas**, zero `sorry`s, standard axioms only (`[propext, Classical.choice, Quot.sound]`). Audited via `./scripts/verify_lean.sh`:
  - `OPQ/AsymmetricVoronoiKV.lean` (14)
  - `OPQ/AsymmetricDistortionBounds.lean` (15)
  - `OPQ/DecoupledInvariantBounds.lean` (12)
  - `OPQ/PlatonicLimits.lean` (9)
  - `OPQ/UnifiedQuantTheory.lean` (11)
- **Paper:** `paper/main.tex` & `paper/main.pdf` (14 pages, 6 figures, **zero overfull hboxes**, **zero undefined references**, **zero double-blind leaks**).

## 2. All Completed Tracks & Verified Results
1. **Track D: Preregistered 6-Model Zero-Shot $\hat{\gamma}_{42}$ Verification (`0d84fc4`, SHA `6882fc9`):**
   - **Automated Verdict:** `PASS_ADAPTIVE` (`gamma_verified_test_results_3090.json`, disjoint 4K WikiText-103 test split, 16-chunk paired bootstrap 95% CIs).
   - **Full 6-model (12 checks):** `11/12` hit-or-tie (`9/12` exact), `1.021x` mean / `1.158x` max regret, mean within-cell Spearman $\rho = 0.908$, median non-anchor KL ratio rel. err. `0.206` vs. Null 2 Fixed 2-bit gap (`10/12`, `1.099x` mean / `1.956x` max) and Null 1 Symmetric (`3/12`, `3.675x` mean / `24.46x` max).
   - **Strictly blind 4-model subtotal (8 checks, excl. `Qwen3-4B`, `Llama-3.1-8B`):** `7/8` hit-or-tie (`5/8` exact), `1.031x` mean / `1.158x` max regret, $\rho = 0.863$ vs. Null 2 (`6/8`, `1.148x` mean / `1.956x` max) and Null 1 (`3/8`, `4.194x` mean / `24.46x` max).
   - Both caveats documented in Section 5.3 (blind-set margin driven by catching `Qwen2.5-3B` extreme outlier; `2x` probe-vs-grid difference on `Qwen3-4B` illustrating Theorem 1(3)'s flat basin).
2. **Track E1: Official-Config `KIVI-2b` (`g=32, R=128`) on `Qwen3-4B` (`62de70b`):**
   - `qwen3_4b_kivi_official_3090.json`: `3.219` packed bpe at 8K, WikiText KL `0.12774` (PPL `11.4861`), GSM8K `91.0%` (128-token BF16 residual window covers large fraction of short prompts), Clean RULER 32K `84.7%` (`MK 88% / VT 100% / FWE 67%`).
3. **Track E2: Official-Config `KIVI-2b` (`g=32, R=128`) on `Llama-3.1-8B` (`08e8ce5`):**
   - `llama31_8b_kivi_official_3090.json`: `3.219` packed bpe at 8K, WikiText KL `0.18558` (PPL `9.4641`), GSM8K `85.0%` (`85/100`), LongBench-E (`n=312`) `48.22` category-AVG (`49.57` task-AVG; paired 13-task bootstrap `OPQuant - KIVI = +2.35`, 95% CI `[-3.78, +7.92]`).
4. **Track F: 5-Seed / 15-Query 1M-Token RULER on `Qwen4-35B-A3B` (`83e7d8e`):**
   - `qwen4_35b_ruler_1m_multiseed_opquant_3090.json`: **15/15 exact passes** (`5/5` MK-NIAH, `5/5` VT-5hop, `5/5` FWE-Top3) across 5 randomized seeds at `~951K`-token prefixes (`1,048,576`-token context, 100% VRAM + MTP on one 24 GB RTX 3090), **Wilson 95% CI `[79.6%, 100.0%]`**.
5. **Final Polish & Dead-End Pruning:**
   - Abstract restructured to lead with (1) preregistered 6-model $\hat{\gamma}$ law, (2) 1M-token serving + dense LLM headlines, and (3) 61-theorem Lean 4 library as supporting formal verification.
   - `Block-Haar-FWHT` pruned from main text (2 sentences in Appendix B); `12.4x` block-32 TQ-MSE dropped in favor of clean matched block-32 `4.74x` and matched per-head `4.25x` / `3.13x`.
   - Tight 2-panel Figure 6 (`Qwen3-4B` empirical Pareto front + 6-model preregistered $\hat{\gamma}_{42}$ regret); label overlaps fixed across Figs. 1(b), 5(c), 6(a), and 6(b).

## 3. GPU & Queue State
- All unattended GPU tracks (D, E1, E2, F) are **COMPLETE**. RTX 3090 is idle.

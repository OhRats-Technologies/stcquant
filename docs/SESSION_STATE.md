# OPQuant Session State & Handoff Ledger (2026-12-11, 17:34 EST)

## 1. Repository & Verification State
- **Repo:** `OhRats-Technologies/opq` (`/home/fer/Documents/OhRats-Technologies/opq` on `fernix`)
- **Lean 4 Proofs:** **61 machine-checked theorems and lemmas**, zero `sorry`s, standard axioms only (`[propext, Classical.choice, Quot.sound]`). Audited via `./scripts/verify_lean.sh`:
  - `OPQ/AsymmetricVoronoiKV.lean` (14)
  - `OPQ/AsymmetricDistortionBounds.lean` (15)
  - `OPQ/DecoupledInvariantBounds.lean` (12)
  - `OPQ/PlatonicLimits.lean` (9)
  - `OPQ/UnifiedQuantTheory.lean` (11)
- **Paper:** `paper/main.tex` & `paper/main.pdf` (14 pages, 6 figures, **zero overfull hboxes**, **zero undefined references**, **zero double-blind leaks**).

## 2. Completed Paper Cleanup & Verified Results
1. **Preregistered 6-Model Zero-Shot $\hat{\gamma}_{42}$ Verification (`0d84fc4`, SHA `6882fc9`):**
   - **Automated Verdict:** `PASS_ADAPTIVE` (`gamma_verified_test_results_3090.json`, disjoint 4K WikiText-103 test split, 16-chunk paired bootstrap 95% CIs).
   - **Full 6-model (12 checks):** `11/12` hit-or-tie (`9/12` exact), `1.021x` mean / `1.158x` max regret, mean within-cell Spearman $\rho = 0.908$, median non-anchor KL ratio rel. err. `0.206` vs. Null 2 Fixed 2-bit gap (`10/12`, `1.099x` mean / `1.956x` max, $\rho = 0.875$, err. `0.650`) and Null 1 Symmetric (`3/12`, `3.675x` mean / `24.46x` max).
   - **Strictly blind 4-model subtotal (8 checks, excl. `Qwen3-4B`, `Llama-3.1-8B`):** `7/8` hit-or-tie (`5/8` exact), `1.031x` mean / `1.158x` max regret, $\rho = 0.863$ vs. Null 2 (`6/8`, `1.148x` mean / `1.956x` max) and Null 1 (`3/8`, `4.194x` mean / `24.46x` max).
   - Integrated into Abstract, Section 5.2 (`tab:gamma_prereg`), and Figure 6(b).
2. **Official-Config `KIVI-2b` (`g=32, R=128`) on `Qwen3-4B` (`62de70b`):**
   - Saved to `benchmarks/results/qwen3_4b_kivi_official_3090.json`: `3.219` packed bpe at 8K, WikiText KL `0.12774` (PPL `11.4861`), GSM8K `91.0%`, Clean RULER 32K `84.7%` (`MK 88% / VT 100% / FWE 67%`).
   - Replaced all non-standard `KIVI-2b (g=64, R<=64)` entries across Table 2, Fig. 1(a), Fig. 5(a), and Fig. 6(a).
3. **Dead-End Pruning & Fair Granularity Claims:**
   - Pruned `Block-Haar-FWHT` from Abstract, main text, Table 1, Guidelines, Limitations, and Fig. 3(a); condensed to 2 sentences in Appendix B.
   - Added explicit note in Fig. 3(b) caption that the $O(d \log d)$ FWHT speedup over TurboQuant's dense rotation is shared by fast-Hadamard methods such as RaBitQ-FHT and DASHQuant.
   - Dropped `12.4x` block-32 TQ-MSE 3.0b claim; quoted clean matched block-32 `Uniform FWHT K3/V3` (`4.74x`), matched per-head `Sym K3/V3` (`4.25x`), and RHT `TQ-MSE 3.0b` (`3.13x`).
   - Replaced 3-panel Fig. 6 with tight 2-panel Fig. 6: Panel (a) `Qwen3-4B` empirical Pareto front (including official KIVI-2b `g=32, R=128` at `KL=0.128`) and Panel (b) 6-model preregistered $\hat{\gamma}_{42}$ regret comparison.

## 3. Currently Running Unattended GPU Queue (`/tmp/run_tracks_ef.sh`, PID `1968562`, log: `/tmp/opq_tracks_ef.log`)
1. **Track E2 (running now, PID `1972105`):** `benchmarks/run_llama31_kivi_official.py` (`g=32, R=128` on `Llama-3.1-8B`) -> `llama31_8b_kivi_official_3090.json`.
   - Already logged: WikiText-103 8K `KL=0.18558` (`PPL=9.4641`), GSM8K `85.0%` (`85/100`). LongBench-E (`n=312`) in progress (~15 min remaining).
2. **Track F (queued next):** `benchmarks/scripts/run_1m_ruler_multiseed.py` (5 seeds x 3 tasks = 15 queries @ ~955K prefix, Wilson 95% CI) -> `qwen4_35b_ruler_1m_multiseed_opquant_3090.json` (~70 min).

## 4. Final Drop-In Steps After Tracks E2 & F Finish
1. Read `llama31_8b_kivi_official_3090.json` and insert the official `KIVI-2b` LongBench-E score into Table 2 and Section 5.3.
2. Read `qwen4_35b_ruler_1m_multiseed_opquant_3090.json` and update 1M RULER to 15-query (5-seed) results + Wilson 95% CI in Abstract, Table 2, Section 5.3, and Fig. 5(c).
3. Re-run `/usr/bin/python3 paper/scripts/generate_figures.py` (Fig. 5(b) and 5(c) already auto-load both JSONs), recompile `paper/main.pdf`, verify zero overfull boxes / zero double-blind leaks, and push final commit.

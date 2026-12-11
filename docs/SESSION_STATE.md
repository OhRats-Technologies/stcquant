# OPQuant Session State & Handoff Ledger (2026-12-11, 17:08 EST)

## 1. Repository & Verification State
- **Repo:** `OhRats-Technologies/opq` (`/home/fer/Documents/OhRats-Technologies/opq` on `fernix`)
- **Lean 4 Proofs:** **61 machine-checked theorems and lemmas**, zero `sorry`s, standard axioms only (`[propext, Classical.choice, Quot.sound]`). Verify anytime with `./scripts/verify_lean.sh`:
  - `OPQ/AsymmetricVoronoiKV.lean` (14)
  - `OPQ/AsymmetricDistortionBounds.lean` (15)
  - `OPQ/DecoupledInvariantBounds.lean` (12)
  - `OPQ/PlatonicLimits.lean` (9)
  - `OPQ/UnifiedQuantTheory.lean` (11)
- **Paper:** `paper/main.tex` & `paper/main.pdf` (14 pages, 6 figures including new preliminary 3-panel Pareto Wall `fig6_pareto_walls.pdf`, zero overfull table warnings, zero double-blind leaks).

## 2. Completed Benchmarks (All Pushed to `benchmarks/results/`)
1. **1M-Token Consumer-GPU Serving (`Qwen4-35B-A3B`, RTX 3090 24 GB):**
   - `qwen4_35b_akvq_1m_3090.json`, `qwen4_35b_ruler_1m_opquant_3090.json`, `qwen4_35b_ruler_maxnew2048_3090.json`, `qwen4_35b_aalcr_ruler_3090.json`.
   - Exact Lean-certified 1M VRAM: `4.141 GiB` KV + `0.322 GiB` Q8 indexer (`3.88x`) = `4.463 GiB` (`4.729 GiB` with `0.266 GiB` shared RoPE/pages), `215 MiB` free VRAM; `100%` (3/3) RULER at 128K, 512K, and 1M (single seed; 5-seed rerun queued as Track F).
2. **`Qwen3-4B-Instruct-2507` Competition, Scaling Grid & Block-32 Fairness (`8758531`):**
   - `qwen3_4b_vs_competition_3090.json`, `qwen3_4b_followup_pareto_3090.json`, `qwen3_4b_outlier_turboquant_3090.json`, `qwen3_4b_block32_fairness_3090.json`.
   - **Matched per-head (3.125 bpe):** `OPQuant K4(LM)/V2` KL `0.1277` vs. `Sym K3/V3` `0.5422` (`4.25x`) and `TQ-MSE 3.0b` `0.7658` (`6.00x`).
   - **Matched block-32 (Track C):** `OPQuant K4(q4_0)/V2` (`3.313 bpe`, KL `0.0701`, GSM8K `82%`) beats `Sym K3/V3 blk32` (`3.500 bpe`, KL `0.3325`), `TQ-MSE 3.0b blk32` (`3.500 bpe`, KL `0.8702`, GSM8K `34%`), and `TQ-MSE 3.5b blk32` (`4.000 bpe`, KL `0.2761`, GSM8K `61%`) by `3.94x`--`12.4x` in KL in less memory.
3. **`Meta-Llama-3.1-8B-Instruct` 6-Method LongBench-E (`n=312`, 13 tasks, `8c1f11f`):**
   - `llama31_8b_competition_longbench_3090.json`: `BF16` `51.54`, `OPQuant` (`3.313b`) `50.44` (95% CI vs BF16 `[-3.38, +1.18]`, seed 2026), `OPQuant-K5/V3` `49.46`, `TQ-Outlier 3.5b` `49.21` (95% CI vs OPQuant `[-2.11, +4.90]`), `TQ-Outlier 2.5b` `46.65`, non-standard `KIVI-2b (g=64, R<=64)` `38.73` (flagged, official `g=32, R=128` reruns queued as Tracks E1/E2).
4. **Axes 3, 5, 6 & Context-Length $\gamma(N)$ (`a0be6ce`, `fb8a06d`):**
   - `axis3_kv_scale_invariants_3090.json`: At 4-bit Keys on both Qwen3-4B & Llama-3.1-8B, `s_mse`/`s_norm`/`s_ip` differ by `<0.004` KL (dead-end; do NOT claim a 4-bit `s_ip` gain).
   - `axis5_6_heterogeneity_scaling_3090.json`:
     - Axis 5 empirical entropy on Llama-3.1-8B: `H = 1.9142 bits` (`0.0858 bits` redundancy, confirms `sym4_shannon_entropy_le_two`).
     - Axis 6 naive top-6 layer upgrade on Qwen3-4B (`KL 0.0674`) did not beat bottom-6 control (`KL 0.0650`) (dead-end; omit from main text).
     - **Context scaling $\gamma(N)$ across `N = 1K..16K`:** `Qwen3-4B` $\gamma \in [24.0, 41.1]$ (`bK*-bV* = 2.29..2.68b`); `Llama-3.1-8B` $\gamma \in [5.29, 6.20]$ (`bK*-bV* = 1.20..1.32b`, `5.7%`--`8.5%` fit error). Directly explains why `Llama-3.1-8B` prefers a smaller K-V gap!
5. **`OpenAI3-1536` Matched Haar-1536 Vector Search (`ee6d5c1`):**
   - `openai3_1536_sec41_3090.json`, `decoupled_invariants_validation.json`.
   - Matched Haar-1536: `OPQuant s_ip` cuts $D_{\text{prod}}$ `2.66x`--`5.68x` vs. `TurboQuant_prod` (`b=1..4`) and `1.2% / 7.6% / 17.0%` (`b=2,3,4`) vs. exact global-optimal Algorithm-1 Extended RaBitQ (RaBitQ ties R@1 at 2b and edges slightly ahead at 3b/4b).
6. **PREREGISTERED Stage 1 of 6-Model Zero-Shot $\hat{\gamma}$ Law (`6882fc9`, VAL SPLIT ONLY, COMMITTED BEFORE TEST):**
   - `gamma_preregistered_predictions.json` (git SHA `6882fc9`):
     - `Qwen3-4B-Instruct` (`FWHT-128`): $\beta_K=2.56, \beta_V=2.21, \hat{\gamma}_{42}=17.80$ ($\Delta b=+2.08$) -> `B6=K4/V2, B8=K5/V3` (`4.4s`)
     - `Qwen2.5-3B` (`FWHT-128`): $\beta_K=1.89, \beta_V=2.08, \hat{\gamma}_{42}=339.05$ ($\Delta b=+4.20$) -> `B6=K4/V2, B8=K6/V2` (`4.0s`)
     - `Llama-3.1-8B-Instruct` (`FWHT-128`): $\beta_K=2.00, \beta_V=1.97, \hat{\gamma}_{42}=4.89$ ($\Delta b=+1.15$) -> `B6=K4/V2, B8=K5/V3` (`4.3s`)
     - `Mistral-7B-Instruct-v0.3` (`FWHT-128`): $\beta_K=2.10, \beta_V=2.11, \hat{\gamma}_{42}=3.46$ ($\Delta b=+0.90$) -> `B6=K3/V3, B8=K4/V4` (`2.6s`)
     - `SmolLM2-1.7B-Instruct` (`FWHT-64`): $\beta_K=1.96, \beta_V=2.12, \hat{\gamma}_{42}=5.79$ ($\Delta b=+1.27$) -> `B6=K4/V2, B8=K5/V3` (`1.8s`)
     - `Phi-3.5-mini-instruct` (`3x FWHT-32`, $D=96$): $\beta_K=1.74, \beta_V=2.34, \hat{\gamma}_{42}=3.66$ ($\Delta b=+0.94$) -> `B6=K3/V3, B8=K4/V4` (`2.6s`)
   - Spans **3 distinct allocation regimes** (symmetric, ~2-bit gap, extreme 4-bit gap) with sole primary predictor `gamma_42` and automated 3-outcome verdict (`PASS_ADAPTIVE` / `INCONCLUSIVE_VS_FIXED_GAP` / `FALSIFIED`).

## 3. Currently Running Unattended GPU Queue (`/tmp/run_tracks_def.sh`, log: `/tmp/opq_tracks_def.log`)
1. **Track D-Stage2 (running now):** `benchmarks/verify_gamma_predictions_test.py` -> `gamma_verified_test_results_3090.json` (~6 min).
2. **Track E1:** `benchmarks/run_qwen3_kivi_official.py` (`g=32, R=128` on `Qwen3-4B`) -> `qwen3_4b_kivi_official_3090.json` (~9 min).
3. **Track E2:** `benchmarks/run_llama31_kivi_official.py` (`g=32, R=128` on `Llama-3.1-8B`) -> `llama31_8b_kivi_official_3090.json` (~25 min).
4. **Track F:** `benchmarks/scripts/run_1m_ruler_multiseed.py` (5 randomized seeds x 3 tasks = 15 queries @ ~950K prefix, Wilson 95% CI) -> `qwen4_35b_ruler_1m_multiseed_opquant_3090.json` (~70 min).

## 4. Next-Session Checklist (After Queue Finishes)
1. Inspect `gamma_verified_test_results_3090.json`, `qwen3_4b_kivi_official_3090.json`, `llama31_8b_kivi_official_3090.json`, and `qwen4_35b_ruler_1m_multiseed_opquant_3090.json`.
2. **Prune dead-ends from `paper/main.tex`:**
   - Delete `Block-Haar-FWHT` as a main-text feature (or condense to 2 sentences in Appendix).
   - Replace every flagged `KIVI-2b (g=64, R<=64)` number in Table 2, Fig. 1(a), Fig. 5(a), Fig. 5(b), and Fig. 6(a) with the official `g=32, R=128` numbers.
   - Keep Axis 3 (`s_ip` on 4b Keys) and Axis 6 (naive top-6 layers) out of main text.
3. **Add headline positive results to `paper/main.tex` & figures:**
   - Add the **6-model preregistered $\hat{\gamma}$ prediction table + 4th Pareto Wall** (Regret vs. Calibration Cost / Zero-shot vs. Fixed-Gap vs. Symmetric across all 6 architectures, reporting the exact `6882fc9` commit SHA and automated verdict).
   - Upgrade 1M RULER numbers in Abstract, Table 2, Fig. 5(c), and Fig. 6(b) from `n=3` to the **15-query (5-seed) multi-seed result with Wilson 95% CI**.
   - Fold Track C matched block-32 fairness numbers into Table 2 cleanly.
4. Recompile `paper/main.pdf`, verify zero overfull boxes & zero double-blind leaks, run `./scripts/verify_lean.sh`, and push final manuscript + clean anonymized supplementary tarball (excluding `.git/`, `AGENTS.md`, `docs/SESSION_STATE.md`, hostnames).

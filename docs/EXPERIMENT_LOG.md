# OPQuant Experiment & Verification Log

Chronological ground-truth record of every Lean 4 verification milestone, GPU benchmark, bug fix, and paper build on `fernix` (NVIDIA RTX 3090 24 GB).

| Timestamp (2026-12-11) | Commit | Artifact / Suite | Verified Outcome & Key Notes |
| :--- | :---: | :--- | :--- |
| 01:00 | `ef6ee08` | Initial repo + 22 Lean 4 thms + Strata CUDA patch | `Qwen4-35B-A3B` 64K/640K/1M NIAH + `$549` math + conv recall (`100%` VRAM + MTP, `215 MiB` free at 1M, `1,174 tok/s` prefill, `118.9 tok/s` decode); AA-LCR v1.1 parity (`2/17` vs `2/17` strict EM). |
| 01:31 | `07f2e2c` | `qwen4_35b_ruler_maxnew2048_3090.json` | RULER 128K & 512K (`max_new=2048`) confirmed `100.0%` parity (`MK-NIAH`, `VT-5hop`, `FWE-Top3`) between `q4_0` and `OPQuant` (resolved earlier `83.3%` `max_new=220` truncation). |
| 10:15 | `7c4e20e` | `qwen3_4b_vs_competition_3090.json`, `qwen3_4b_followup_pareto_3090.json` | `Qwen3-4B-Instruct-2507` WikiText-103 21-point `(bK, bV)` scaling grid (`gamma = 35.39`, `bK* - bV* = 2.57` bits), GSM8K (100 Qs), `TurboQuant_mse` (no QJL), and `OPQuant-K5V3` / `K6V4` beating `PolyKV K8/V3` (`5.125` vs `5.500` bpe). Confirmed `TurboQuant_prod` QJL collapse on attention sinks. |
| 10:25 | `fa1c4d7` | `resume_final_benchmarks.py`, `docs/BENCHMARKS.md` | Fixed `kivi_2b` duplicate `self.keys`/`self.values` VRAM bug in `QuantizedDynamicLayer._update_kivi` and removed `<think></think>` from `Qwen3-4B` RULER 32K prompt. Completed all 10 Clean RULER 32K rows (`bf16` `100%`, `opquant` `100%`, `opquant_k5v3` `100%`, `opquant_k6v4` `100%`, `kivi_2b` `81.9%`, `tq_mse_3.5` `66.7%`, `unif_q3` `58.3%`) + GPU microbenchmark (`0.092-0.126 ms` vs `0.298-0.370 ms`). |
| 10:39 | `b6e41df` | `qwen4_35b_ruler_1m_opquant_3090.json` | **`Qwen4-35B-A3B` RULER 1M (`955,175`-tok prefix, `max_ctx=1,048,576`, 100% VRAM + MTP):** `100.0%` on all 3 tasks (`MK-NIAH`, `VT-5hop`, `FWE-Top3`), `800.6s` initial prefill, `1.5-4.2s` decode. |
| 10:52 | `afb94fd` | `openai3_1536_sec41_3090.json` | TurboQuant Section 4.1 exact dataset (`100K` train / `1K` query `OpenAI3-1536`). `OPQuant V2-Voronoi` matched 2b `TQ_mse` (`0.1167` vs `0.1173` MSE) at `2.94x` speedup; `OPQuant K4` beat 4b `TQ_mse` at `7.18x` speedup. |
| 11:18 | `8e53b88` | `qwen3_4b_outlier_turboquant_3090.json` | Fairness check implementing exact Section 4.3 oracle outlier-channel-split `TurboQuant` (`64/64` @ `3.5b`/`2.5b`, `32/96` @ `3.25b`/`2.25b`). `OPQuant` (`3.313` bpe) beat `tq_outlier_3.5` (`3.625` bpe) on KL (`0.070` vs `0.110`), GSM8K (`82%` vs `75%`), and RULER 32K (`100%` vs `91.7%`). |
| 11:46 | `537eeed` | `llama31_8b_competition_longbench_3090.json` | `Meta-Llama-3.1-8B-Instruct` WikiText-103 + GSM8K (10 methods). `OPQuant` (`3.313` bpe) hit `86.0%` GSM8K (matching `BF16` `85%`, beating `tq_outlier_3.5` `82%` and `kivi_2b` `75%`); `opquant_k6v4` beat `polykv_k8v3` with `2.14x` lower KL (`0.0039` vs `0.0083`). |
| 12:22 | `3093660` | `paper/main.pdf`, 5 vector figures, LongBench-E fix | Fixed `.splitlines()` -> `.split("\n")` Unicode `\u2028` JSONL parsing bug in `bench_llama31_suite.py`; launched `run_llama31_longbench.py` (`312` stratified LongBench-E items x 6 methods). Built initial 5 vector figures and LaTeX paper. |
| 13:10 | `c5acb32` | `OPQ/DecoupledInvariantBounds.lean` + `decoupled_invariants_validation.json` | Proved 3-axis decoupled invariant breakthrough (`s(lambda) = s_mse^(1-lambda) * s_ip^lambda`, 34 Lean 4 thms). Verified `s_ip` cuts `D_prod` by `2.49x-4.76x` vs `TurboQuant_prod` across `b=1..4` on full `100K x 1K` `OpenAI3-1536` (`+10.2%` R@1 at 2b, 0 QJL bits). |
| 13:45 | `d1da247` | `OPQ/PlatonicLimits.lean` (43 Lean 4 thms total) | Formalized all 6 R-D-C Platonic limits (unitary incoherence lower bound, integer ridge rounding `<= 5/4`, Panter-Dite factorization, Gibbs 4-symbol entropy ceiling, $M$-dim water-filling `GM/AM`, and KKT non-negative water-filling unifying eviction + bit split). Zero `sorry`s, standard axioms only. |

## Active / Queued Runs

1. **Active (`PID 1729348`, `/tmp/opq_longbench.log`):** `benchmarks/run_llama31_longbench.py`
   * Completed so far: `bf16` (`51.54` AVG), `opquant` (`50.44` AVG), `opquant_k5v3` (`49.46` AVG).
   * Remaining: `turboquant_outlier_3.5`, `turboquant_outlier_2.5`, `kivi_2b`.
2. **Queued immediately after `PID 1729348`:**
   * `benchmarks/bench_axis3_kv_scale.py` (Axis 3 `s_mse` / `s_norm` / `s_ip` on live `Qwen3-4B` and `Llama-3.1-8B` KV Keys).
   * `benchmarks/bench_axis5_6_heterogeneity.py` (Axis 5 empirical `V2-Voronoi` entropy $H(p)$, Axis 6 per-layer $\gamma_\ell$ spectrum + two-tier allocation test, and context-length $\gamma(N)$ scaling sweep for $N \in \{1\text{K}, 4\text{K}, 8\text{K}, 16\text{K}\}$).

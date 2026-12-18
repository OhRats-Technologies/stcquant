# F2BP and Matched-Protocol Runners

Run one GPU job at a time on `fernix`, check `nvidia-smi` first, and keep `PYTHONPATH=.`.
Use `.venv-qwen4/bin/python` (pinned torch 2.15.0+cu132, transformers 5.26.0, flash-linear-attention 0.6.2).
Score routing and codec comparisons against the in-run BF16 path: exact BF16 forwards on different kernels differ by KL `~0.024` (Dead End #70).
The active zero-dataset frontier uses balanced fresh-stage `F2BP-{1,2}` with joint Gram
least-squares scales, alternating row signs, uncompressed BF16 self-bootstrapped routing
(`p_self`), and exact lossless arithmetic-coded BF16 prefixes (`10.507 bpw`) at high rates.
Superseded uniform/promotion/spherical scripts, and the Far Lands matched, rb sweep, HF Jobs and batched ablation runners (recoverable at `e60f773`), were removed; their raw JSON outputs remain
in `benchmarks/results/` as evidence for Dead Ends #57 to #65.

## Active Qwen4-35B-A3B runners

| Runner | CLI flags | Inputs | Outputs |
|---|---|---|---|
| `benchmarks/bench_trunk4_codec_mse.py` | none | trunk tensors from `/models/Qwen4-35B-A3B` | per-class weight relMSE, bytes and gap to ideal for RTN int4 vs F2BP-4 trunks; `benchmarks/results/qwen4_trunk4_codec_mse.json` (19 s) |
| `benchmarks/analyze_trunk4_paired.py` | none (CPU) | `artifacts/trunk4_test/per_token.npz` from `run_qwen4_ideal_codec_ceiling.py --trunk-test` | paired RTN int4 vs F2BP-4 trunk at equal bytes; `benchmarks/results/qwen4_trunk4_paired.json` |
| `benchmarks/build_qwen4_pareto_wall.py` | none (CPU) | matched-run, ideal-ceiling and attribution JSON | **single source for the frontier**: `benchmarks/results/qwen4_pareto_wall.json` (KL and Top-1 walls with recipes, superseded runs with their dominator, ideal ceiling, attribution, Unsloth, BF16 floors) |
| `benchmarks/modal_qwen4_runner.py` | `::run --script <runner> --args ...` | Modal Volumes at the harness paths | runs a checkpointed runner on an A100-80GB with per-layer volume commits; ask before paid runs |
| `benchmarks/run_qwen4_ideal_codec_ceiling.py` | `--attribute`, `--wall`, `--trunk-test`, `--out-name`, `--max-layers` | same harness and `p_self` file; use `.venv-qwen4` | actual vs Gaussian test-channel codec at equal bytes (wall, attribution, and RTN int4 vs F2BP-4 trunk test), scored vs in-run BF16; `qwen4_ideal_codec_{ceiling,attribution,wall}.json`, `qwen4_trunk4_test.json` |
| `benchmarks/run_qwen4_calibrated_routing.py` | `--art-dir`, `--max-layers` | same harness, Solver-34G plan | paired `base / rb_0.03 / cal_oracle / cal_recursion / cal_shadow`; `benchmarks/results/qwen4_calibrated_routing_34g.json`; score with `benchmarks/analyze_calibrated_vs_inrun_bf16.py` |
| `benchmarks/analyze_rb_paired.py` | none | `artifacts/solver34g/ckpt/layer_39.pt` (CPU) | paired intervals for `rb_0.03/0.05/0.08`; `benchmarks/results/qwen4_solver34g_rb_paired.json` |
| `benchmarks/run_qwen4_breakthrough_matched.py` | none; 14 configs spanning `20.6 GB` to `62.0 GB` (`Uniform`, `Pself`, `Hybrid-Q6`, `Hybrid-K18`) | `/models/Qwen4-35B-A3B`, `/models/Qwen4-35B-A3B-f2bp-eval`, `benchmarks/results/qwen4_pself_ref_routing.npz` | writes `benchmarks/results/qwen4_breakthrough_matched_2046.json` with both exact matched 2,046-token and full 4,094-token metrics |
| `benchmarks/run_qwen4_lowend_matched.py` | none; extends matched frontier to `13.9 to 29.9 GB` (`Pself-R2.0..4.5`) plus `Hybrid-Q6-K4-PselfR4.5` (`51.37 GB`) | same harness and `p_self` routing file; reuses helpers from `run_qwen4_breakthrough_matched.py` | merges results into `benchmarks/results/qwen4_breakthrough_matched_2046.json` |
| `benchmarks/run_qwen4_pself_ref_sample.py` | none | stock BF16 Qwen4-35B-A3B | generates `benchmarks/results/qwen4_pself_ref_routing.npz` (`mean r = 0.768`, log `r = 0.901` vs WikiText routing) and `qwen4_pself_ref_routing_audit.json` |
| `benchmarks/make_llama_ref_logits.py` | none | cached `wt_ids.pt` and `wt_ref_logits_3090.pt` | writes `/home/fer/.cache/qwen4_wikitext_hfref_llama_logits.bin` (`1,016,158,212` bytes) for `llama-perplexity --kl-divergence` |
| `benchmarks/run_unsloth_gguf_matched.py` | `--model --name [--chunks --threads --ngl]` | Unsloth GGUF split file, reference logits file, `llama-perplexity` | writes `benchmarks/results/qwen4_unsloth_matched_<name>.json` on the exact same 2,046-token subset |
| `benchmarks/run_unsloth_matched_sweep.py` | none | HF `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XS`, `UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q8_K_XL`) | downloads shards to `/home/fer/.cache/unsloth_qwen4/`, runs CPU matched evals, updates `qwen4_breakthrough_matched_2046.json`, and regenerates plots |
| `benchmarks/plot_f2bp_ladder.py` | `--matched --ref --out-prefix` | `benchmarks/results/qwen4_breakthrough_matched_2046.json`, `benchmarks/results/unsloth_qwen4_gguf_reference.json` | writes `benchmarks/results/f2bp_vs_unsloth.{png,svg}` (matched solid curves + published reference dashed) |
| `benchmarks/verify_qwen4_hybrid_pack.py` | none | `/models/Qwen4-35B-A3B`, `benchmarks/lossless_bf16_pack.cpp` | packs 590 exact BF16 tensors (`37.77B` weights -> `49.61 GB`, 0 mismatches) and writes `benchmarks/results/qwen4_hybrid_packed_size.json` |
| `benchmarks/bench_lossless_bf16_codec.py` | none | `benchmarks/lossless_bf16_range.cpp` | verifies exact roundtrip arithmetic coding (`10.4678` Engram, `10.5106` routed bpw) and writes `benchmarks/results/qwen4_lossless_bf16_codec.json` |
| `benchmarks/bench_f2bp_dynamic_qwen4.py` | `--mode {parity,ablation,piso_test,frontier}` | `/models/Qwen4-35B-A3B` | hosts shared `Qwen4StreamingHarness`, `build_piso_routed_plan`, and `eval_metrics_rich` |
| `benchmarks/run_qwen4_frontier_batched.py` | none | same harness | hosts shared `CRITICAL_DENSE`, `classify_dense`, `_solve_gram_recon_f16`, and uniform frontier baseline (`benchmarks/results/f2bp_breakthrough_frontier.json`) |

## HF ladder wrapper and verification helpers

- `scripts/run_f2bp_ladder_job.sh` submits `scripts/hf_job_qwen4_f2bp_kl_ladder.py` (now defaulting to `F2BP_ROT_MODE=fresh`, `F2BP_BALANCED=1`, `F2BP_JOINT_LS=1`, `F2BP_ALT_ROW_SIGN=1`, with Top-p reporting).
- `benchmarks/bench_f2bp_search.py` (`--selftest`, `--uncoded-selftest`) and `benchmarks/bench_f2bp_vs_stc2.py` provide standalone trellis and encoder checks.

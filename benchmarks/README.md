# F2BP and Matched-Protocol Runners

Run one GPU job at a time on `fernix`, check `nvidia-smi` first, and keep `PYTHONPATH=.`.
The active zero-dataset frontier uses balanced fresh-stage `F2BP-{1,2}` with joint Gram
least-squares scales, alternating row signs, uncompressed BF16 self-bootstrapped routing
(`p_self`), and exact lossless arithmetic-coded BF16 prefixes (`10.507 bpw`) at high rates.
Superseded uniform/promotion/spherical scripts were removed; their raw JSON outputs remain
in `benchmarks/results/` as evidence for Dead Ends #57 to #65.

## Active Qwen4-35B-A3B runners

| Runner | CLI flags | Inputs | Outputs |
|---|---|---|---|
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

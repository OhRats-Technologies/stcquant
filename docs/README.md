# Water: research handoff

## Decision

1. **Weights.** Water (one-multiplier Fisher-weighted allocation, probit route-flip term,
   `nu = 8` ECTCQ with RHT or KLT, conditional rANS) is the only weight method in this
   repository. On Qwen4-35B-A3B, for each matched Unsloth UD GGUF tier from UD-IQ2_XS to
   UD-Q8_K_XL, a Water tier at 42% to 59% of its size has lower KL and higher top-1. The one
   exception is UD-Q5_K_XL (43.20 GB, KL 0.0343): Water-24.62G (24.85 GB) has KL 0.0346 and
   higher top-1 (`benchmarks/results/qwen4_water_wall.json`, ten tiers from 8.20 to 37.70 GB).
2. **KV cache.** The bit-plane codec with block-mean subtraction and cross-layer K/V
   water-filling is the KV path (`water/bitplane.py`, `benchmarks/kv_bitplane_qwen3.py`). A
   matched comparison against SealKV (same models, task accuracy, end-to-end throughput) is
   not done yet.
3. **History.** STCQuant, SSTCQ, STC2, F2BP, `p_self` routing, the Qwen4 and DeepSeek runtimes
   and both earlier papers are at tag `stcquant-archive` (commit `99a6e04`). Negative results
   stay in [DEAD_ENDS.md](DEAD_ENDS.md); paths named there refer to that tag.

## Host, artifacts, commit policy

- Local host `ferpc`: RTX 3090 (24 GB), 62 GiB RAM. Long Qwen4 walls and packs run as
  Hugging Face H200 jobs (`scripts/run_wall_hf_job.sh`, `scripts/run_pack_hf_job.sh`); ask
  before any paid run.
- Model: `/models/Qwen4-35B-A3B` (stock BF16). Evaluation cache:
  `/models/Qwen4-35B-A3B-f2bp-eval/` (`wt_ids.pt`, `wt_ref_logits_3090.pt`,
  `engram_active_rows.pt`). llama.cpp reference logits:
  `/home/fer/.cache/qwen4_wikitext_hfref_llama_logits.bin`.
- Python for Qwen4 work: `.venv-qwen4/bin/python` with `PYTHONPATH=.`.
- Changes are left uncommitted unless the user asks for a commit.

## Measured (matched 2,046-token protocol)

Metric: KL(ref || quant) and top-1 agreement on rows 1024 to 2046 of two 2,048-token
WikiText-103 windows against `wt_ref_logits_3090.pt`. Unsloth tiers use `llama-perplexity`
on CPU against the same logits (`benchmarks/unsloth_gguf_matched.py`). Size: arithmetic code
length under the transmitted tables plus every table, scalar, basis and uncompressed tensor
of the text model.

| Tier | GB | KL | Top-1 |
|---|---:|---:|---:|
| Water-8G | 8.20 | 0.2024 | 80.69% |
| Water-10G | 10.19 | 0.1449 | 84.51% |
| Water-13.94G | 14.32 | 0.0805 | 88.22% |
| Water-16.5G | 17.13 | 0.0581 | 89.69% |
| Water-18.55G | 19.40 | 0.0518 | 89.98% |
| Water-20.59G | 20.84 | 0.0421 | 91.40% |
| Water-24.62G | 24.85 | 0.0346 | 91.98% |
| Water-30.4G | 30.71 | 0.0315 | 92.47% |
| Water-34.4G | 34.65 | 0.0251 | 92.82% |
| Water-37.45G | 37.70 | 0.0244 | 92.96% |

The BF16 cross-kernel floor on this protocol is KL 0.0242, top-1 93.35%
(`qwen4_baselines.json`). Tier names give the planned size, predicted from the N(0,1) slope
calibration (`ectcq_predict_rd`); measured code lengths are 0.7% to 4.6% larger.

KV (Qwen3-4B, WikiText-2, SealKV causal frame, `benchmarks/results/qwen3_4b_kv_bitplane.json`):
`Bitplane-K4V2-BMS` 3.41 stored bits per value, KL 3.99e-3; `Bitplane-K4V4-BMS` 4.41, KL 1.42e-3.

## Open issues

1. **Sensitivity contexts depend on the evaluation text.** `qwen4_self_tokens.npz` holds
   one-step samples from the BF16 next-token distribution at each position of the two
   evaluation windows (`benchmarks/qwen4_self_sample.py`). No labels and no external corpus
   enter, but the Fisher probe and the route-flip model see contexts conditioned on the
   evaluation prefixes. Next: sample autoregressively from the model alone, rerun
   `qwen4_fisher_probe.py` (frozen and free routing, both controls) and `qwen4_route_flip.py`,
   then rerun the wall. Pass: every tier stays within the run-to-run spread of its current
   KL. Fail: report the new wall and record the gap in DEAD_ENDS.
2. **Packed sizes.** The wall reports code lengths. The rANS packer adds lane states, lane
   offsets and 16-bit tables per tensor. The n-gram table's wall size is measured on the
   49,054 rows the evaluation addresses and scaled to all 160,003,584 rows (6 to 13 GB of
   each tier). Measure packed totals per tier, full table included, from
   `water_manifest.json` and report both.
3. **Packer alphabet fix.** Before 2026-12-18 the `k | coset` rANS tables had 4,096 slots and
   gave every index of `[-kmax, kmax]` a nonzero frequency. Tensors with outliers at high rate
   (alphabet above 4,096) failed the round-trip check. Tables now have 2^16 slots and zero
   frequency for unobserved indices; `unpack_rht_ectcq` still reads 12-bit packs (no `k_bits`
   key). Packs started before the fix wrote keys with the old `__platonic__` prefix; repack a
   tier from scratch rather than resuming it, so one tier uses one prefix.
4. **SealKV comparison.** Run the KV codec under SealKV's protocol (Qwen3-8B and GPT-OSS
   models, their task suites, vLLM decode throughput at 64K) and build the fused XOR plus
   popcount decode-attention kernel.
5. **Async pinned-host DMA staging ring for >VRAM models.** Extend our `--cpu-embed`
   offload path with a 4-slot asynchronous pinned-host DMA ring (inspired by Pulsar/MT12)
   to stage spilled cold projections or routed experts on 12-16 GB GPUs without stalling
   the decode stream.

## Checks

- `PYTHONPATH=. .venv-qwen4/bin/python scripts/test_water.py` (GPU): RHT round trip, slope
  optimality, rate monotonicity, bit-exact rANS including a 9,383-symbol outlier alphabet.
- `./scripts/verify_lean.sh`: builds `Water`, zero `sorry`, 120 theorems on standard axioms.

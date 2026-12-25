# Metal backend notes

To set up a Mac and run a model, read [the guide](../METAL.md). These are the design, measurements and open work.

Updated 2026-12-25. On `main`. Skill: [metal-backend](../../.agents/skills/metal-backend/SKILL.md).
**Muse-Glimmer-1.5-30B `3.0b` runs on the M5 with DFlash-2 drafting, and MiniCPM5-2B with a chat command. The CUDA checks are
open: no NVIDIA GPU is available.**

## Current goal: Muse Glimmer for opencode

Set by the user on 2026-12-25: run the published `3.0b` pack, text only, as a local model for opencode, then make it fast.

| Item | State |
|---|---|
| 1 Native decoder on the published pack, within the parity limits | Done |
| 2 DFlash-2 drafting, greedy output equal to decoding without it | Done with an exact cache; see "Drafting" for the packed one |
| 3 OpenAI-compatible server; opencode completes a real multi-step coding task | Done; see "opencode" below |
| 4 256k context without heavy swapping, K4V2 logit error, time to first token at 4k, 32k, 256k | Done; K4V2 misses the parity limits, and a cold 256k prompt takes 75 minutes |
| 5 45 tok/s on a stated coding workload (median of 3), speeds at 4k, 32k, 256k, or the limit shown by profiling | Done for `edit` with a 1.3k prompt and an 8k context: 56.7. Everything longer, and new code, stays below 45 |
| 6 Mac tests pass, results in JSON, docs current | Done: every script below and the MiniCPM ones pass, 2026-12-25 |

Constraints: no CUDA work, no weaker model or lower bitrate without saying so, no commits or pushes without asking.

## Muse: run it

```bash
export PYTHONPATH=. D=~/.cache/ohrats-water/metal-dev PY=$D/venv/bin/python
$PY scripts/pack/pack_drafter_metal.py --model-dir $D/muse/draft_bf16 --rate 3 --out $D/muse/draft_3.0b   # once, about a minute
$PY scripts/serve_metal.py --pack-dir $D/muse/3.0b --drafter $D/muse/draft_3.0b --context 262144 --port 8017 \
    --copy-match 8 --keep-loaded 300 --cache-dir ~/.cache/ohrats-water/metal-states --cache-gib 8 --reasoning-effort low
```

- `--copy-match 8` was the setting of every speed below; other values were not compared. `--cache-dir` matters: opencode's first
  prompt has about 10,500 tokens, 87 s to read once. The prompt holds the date and the project folder. A repeat in the same project loads all of it.
- The pack is `OhRats/Muse-Glimmer-1.5-30B-Water`, folder `3.0b` (11.79 GiB). The drafter source is
  `meta-models/Muse-Glimmer-1.5-30B-assistant` (5.5 GB, 0.93 GiB once packed).
- `GET /v1/models`, `GET /health`, `POST /v1/chat/completions`. It listens on 127.0.0.1 only and runs one request at a time.
- For opencode, put this in the project's `opencode.json` and start it with `opencode -m water/muse-glimmer`. Titles are off
  because they would cost a second long prompt.

```json
{"$schema": "https://opencode.ai/config.json",
 "providers": {"water": {"name": "Water (this Mac)", "package": "@opencode/ai/providers/openai-compatible",
   "settings": {"baseURL": "http://127.0.0.1:8017/v1"},
   "models": {"muse-glimmer": {"name": "Muse Glimmer 1.5 30B, Water 3.0b",
     "capabilities": {"tools": true, "input": ["text"], "output": ["text"], "reasoning": {"supported": true}},
     "limit": {"context": 262144, "output": 8192}}}}},
 "agents": {"title": {"disabled": true}}}
```


## Muse: code map

- `water/metal/muse.py`: the model. Three batches share one set of buffers: `check` (16 tokens in a row), `tree` (16 tokens with
  parents) and `prompt` (128). `run`, `run_tree`, `keep_path` and `rewind` move the cache. The embedding stays on the SSD.
- `water/targets/metal_narrow_synth.py`: the register GEMM. `metal_muse_synth.py`: norms, RoPE, cache writes, attention for
  the chain, tree and drafter views, drafter convolutions. `metal_kv_synth.py`: the K4V2 encoder and its attention.
- `water/targets/metal_encode.py`: Viterbi encoder for the trellis rates except 2.0 and 4.0, so a Mac can make packs.
- `water/metal/dflash.py`: the drafter. `water/metal/muse_session.py`: prefix reuse, guesses, sampling.
  `water/metal/muse_state.py`: saved conversations. `water/models/muse_chat.py`: chat format and tool calls.
- `water/models/muse_reference.py`: float32 CPU reference, one layer in memory at a time (about 6 minutes for 2,400 tokens).
- `scripts/serve_metal.py`, `bench_metal_muse.py`, `pack_drafter_metal.py`, and the tests below.

## Muse: design

- **Register GEMM.** `matmul2d` takes its right operand as a tensor held in registers. Each SIMD lane decodes exactly the
  weights the matrix unit wants from it, so decoded weights never pass through threadgroup memory. The packed bytes stay as they
  are: lanes are renumbered and the RHT writes its output in a fixed column order. In scratch benchmarks (2026-12-25) the weights
  of the whole model took 114 ms for 16 tokens, against 280 ms through threadgroup memory and 125 ms for a one-token GEMV.
- **Layout probe.** Where the matrix units keep an operand is not documented. `check_layout` tests it at load and refuses
  to run if a new GPU or macOS changes it. A transposed operand and a plain one use different orders.
- **Precision.** Caches are half, sums float32. See dead end 85.
- **Cache.** All 52 layers keep exact rows in a ring (4096 rows in the server). The 13 full-attention layers also keep the
  first 128 tokens exact and pack everything older than the last 2,176 to 2,303 tokens with K4V2, 128 tokens at a time.
- **K4V2 on Metal.** Same codec as `water/kv/quant_kv.py`, except that the first stage codes the residual in the basis of
  the block mean, so a row needs one inverse transform per stage. It is a cache format only; nothing in a pack depends on it.
- **Packed attention.** `packed_attention` decodes 32,768 packed rows into plain ones, once for all queries, and adds them to
  running softmax sums while the next chunk is decoded. The last kernel merges the sums exactly and adds the exact rows. One layer
  with 63,000 packed rows takes about 7.5 ms for 16 tokens and 30 ms for 128 on random data. See dead end 88.
- **Drafting.** Each round runs the last token and 15 guesses, then keeps the path the model itself would have chosen. Guesses
  come from the drafter (the 15 most probable ones, `water/runtime/draft_tree.py`) or, when the last `--copy-match` tokens occurred before, from the text after that place.
- **Packed cache and equality.** The border between exact and packed rows depends on where a batch starts. On the 5-layer test
  pack this moved logits by up to 1.9%, so with a packed cache a near-tie can go the other way with and without a drafter.
- **Saved states.** The model leaves no memory for other conversations, so `StateStore` writes them to disk: the exact rows a
  new batch can see, the packed rows, and the drafter's context. It saves at the end of the system message, before switching
  conversations, and where a new prompt leaves a saved one. opencode puts the date and folder after 6,732 of about 10,500 tokens, so
  its first token took 109 s with nothing usable saved, 39 s in a new project and 0.6 s in the same project after a restart. States are tied to the pack, drafter and cache settings, and the oldest are dropped at the size limit.
- **Chat format.** Tool arguments follow the tool's schema, so a JSON file passed as a string stays a string. The server keeps the
  tokens and reasoning of its own answers, so the next prompt matches the cache even if the client drops the reasoning.

## Muse: results

From JSON:

| Check | KL (nats) | Relative L2 | Top-1 | File |
|---|---|---|---|---|
| Model, exact cache, 2,400 tokens, 64 positions | 3.4e-4 | 0.0023 | 64 of 64 | `muse_glimmer_3.0b_metal_parity_m5.json` |
| Same, last 1,024 exact, 1,280 tokens packed | 9.2e-4 | 0.0190 | 63 of 64 | same |
| Same, last 256 exact, 2,048 tokens packed | 0.075 | 0.0583 | 61 of 64 | same |
| Drafter 3.0 bpw, 15 positions | 2.9e-5 | 0.0020 | 15 of 15 | `muse_glimmer_dflash2_3.0b_metal_parity_m5.json` |

- Limits: KL 0.001, relative L2 0.02. **The exact cache is the test.** The packed rows measure a lossy format and pass or fail nothing;
  the last one misses the limits. Both keep less exact context than the server, which keeps at least 2,176 tokens. See dead end 89.

K4V2 with the server's setting against the exact Metal cache, 64 positions per length, `muse_glimmer_3.0b_metal_kv_error_m5.json`:

| Tokens | Mean KL | Largest KL | Relative L2 | Top-1 |
|---|---|---|---|---|
| 4,096 | 9.9e-5 | 0.002 | 0.067 | 64 of 64 |
| 8,192 | 0.0197 | 0.604 | 0.064 | 61 of 64 |
| 16,384 | 0.0015 | 0.036 | 0.126 | 64 of 64 |
| 32,768 | 0.0010 | 0.024 | 0.182 | 64 of 64 |

**The packed cache does not meet the parity limits.** It is a lossy format, and relative L2 grows with the context. The exact
cache is the one that meets them. Beyond 32k the error is not measured, because an exact cache does not fit. These rows were
measured before the attention kernel of dead end 88; both kernels agree with a NumPy decoder to 4e-4.

Measured in the session of 2026-12-25, on AC power, not saved as JSON:

- One round: check 128 to 145 ms, draft 19 to 22 ms. A 128-token prompt batch takes 675 ms cool, 5.3 ms per token.
- GPU memory: 9.5 GiB for the model with a 4k exact cache, 10.6 GiB with the drafter and an 8k packed one. The working-set limit
  is 11.84 GiB. By size, the packed rows add 2.9 KB per token, about 0.7 GiB at 256k.

Decode speed, tokens per second, and seconds to the first token. Greedy, `--copy-match 8`, 60 s of rest before each run, median
of 3. `edit` returns a file of the prompt with one change; `write` asks for new code. Reused means all but the last token cached.

| Prompt tokens | Context | `edit` | `write` | First token, cold | First token, reused | File |
|---|---|---|---|---|---|---|
| 1,287 (`edit`) | 8,192 | **56.7** | 27.4 | 7.5 | 0.19 | `muse_glimmer_3.0b_metal_speed_short_m5.json` |
| 4,096 | 262,144 | 38.8 | 20.6 | 24.9 | 0.23 | `muse_glimmer_3.0b_metal_speed_4k_32k_m5.json` |
| 32,768 | 262,144 | 36.9 | 18.7 | 314 | 0.28 | same |
| 261,000 | 262,144 | 15.5 | 6.2 | 4,507 (75 min) | 0.7 to 1.1 | `muse_glimmer_3.0b_metal_speed_256k_m5.json` |

The first-token times come from the `edit` runs. Over HTTP, the 261,001-token prompt gave its first text after 26.6 s from a saved state and
about 1 s when reused (`muse_glimmer_3.0b_metal_server_256k_m5.json`). The GPU holds 11.37 GiB with the 256k cache allocated.
1.4 GiB went to swap over the 75 minutes of the cold prompt and at most 71 MiB in any later run, counting all programs.

**What limits the speed.** A round costs its check plus about 20 ms for the drafter, and returns 7 to 8.4 tokens on `edit`, about 4 on `write`.

- In runs after a rest, a round takes about 180 ms at 4k, 213 to 226 ms at 32k and 540 to 655 ms at 261k (from the files above).
  Right after a long prompt it is about 1.5 times slower.
- A cool check needs at least 127 ms, of which the weights take about 114. 45 tok/s therefore needs about 7 tokens per round even
  at short context. `write` gets 4, so it cannot reach 45 without a drafter that guesses better.
- At 261k the rest is attention over the packed rows. 63,000 rows cost 7.5 ms per layer and check, half of it decoding; there are 13 such layers.
  For 128-token batches the products alone run at about 4 TFLOP/s (estimated from tensor shapes).

**opencode.** `muse_glimmer_3.0b_metal_opencode_m5.json`, opencode v2.6.6, one conversation of 12 requests in a small Python project:

- Three failing unit tests: it ran them, fixed three bugs and ran them again, 146 s with 87 s for the first prompt. All pass.
- A new method with unit tests: 45 s, 6 of 6 pass. Both results were checked outside opencode.
- 22 tok/s over all requests, below the benchmark: answers are short, sampled at temperature 1.0, and the Mac was hot. A round
  took about 320 ms, as in the benchmark right after a long prompt. Median first token after the first request: 2.4 s.

**Heat sets sustained speed.** The MacBook Air has no fan. Under constant load a check takes 127 to 141 ms for the first 30 s,
164 at 46 s and 232 at 71 s. After 20 s of rest it is back at 127. `bench_metal_muse.py` therefore needs `--rest`; report it with every speed.

## Muse: tests

| Script | Covers |
|---|---|
| `test_metal_kv.py` | K4V2 encoder against a NumPy decoder; packed attention, chain and tree; needs no pack |
| `test_metal_muse.py` | exact cache against the CPU reference, with wrong values in the cache first; also measures the packed cache, which is not a test |
| `test_metal_dflash.py` | drafter logits against `water/runtime/dflash2.py` on the CPU, same packed weights and context |
| `test_metal_muse_session.py` | greedy output unchanged by the drafter, copies, rewinds and saved states (13 of 13 on 2026-12-25) |

**Two bugs had the same cause.** Attention reads keys in groups, so it runs past the end of the batch. The drafter view had no
upper bound (7.8% logit error), and the tree view shifted a 32-bit mask by 32 or more, which wraps. Both let queries see rows left from
earlier, rejected guesses. The tree tests on the small pack passed because those rows were still empty. A cache test must put
extreme values in the rows after the batch, and leave many of them before the next group of keys.

## Run MiniCPM5-2B

```bash
$PY scripts/chat_metal.py --pack-dir $D/pack_head6 --no-think
```

`--prompt "..."` answers once, `--context` sets the context (8192 by default, 43 KB per token). The first run on a machine
measures launch shapes. `pack_head6` is `4.0b` with a 6 bpw head from `scripts/pack/quantize_head.py`.

## Earlier goal: backend split and fusion (MiniCPM5-2B)

| Step | State |
|---|---|
| 1 Codegen split | Done; `tests/test_targets.py` passes |
| 2 Backend interface | Written; Metal works, `CudaBackend` has never run |
| 3 Metal kernels | Done; 62 decode and 52 prefill checks pass; staged and unstaged GEMV are equal within noise |
| 4 End-to-end decode | Done: parity passes, baseline and MLX comparison saved |
| 5 Fusion | Done: two fusions proposed at load, timed and checked against the parity limits; neither is faster, none kept |
| 6 Results and CUDA checks | JSON saved for kernels, parity, baseline, profile and fusion; CUDA checks open |

## Host and artifacts

- Host: MacBook Air, Apple M5, 8 GPU cores, 16 GB unified memory, no CUDA. It is fanless, so watch for throttling.
- Target: `OhRats/MiniCPM5-2B-Water`, subfolder `4.0b`, one shard, 2,064,134,536 bytes.
- Baseline: `openbmb/MiniCPM5-2B-MLX`, 4-bit, group size 64. Excluded: MiniCPM5-1B and all other tiers.
- Weights read per token, projected from tensor shapes: 0.99 GB of projections plus 0.53 GB BF16 `lm_head`. This
  excludes KV, activations and the embedding table. At 128 GB/s the weights-only floor is about 12 ms per token.
- No background process is running. The `third_party/kernite` clone on the first Mac belongs to another session.

## Set up a machine

Needs macOS with Xcode command line tools (`xcrun metal`), `uv`, and about 5 GB of disk.

```bash
D=~/.cache/ohrats-water/metal-dev
uv venv --python 3.12 $D/venv
uv pip install --python $D/venv/bin/python torch numpy scipy safetensors transformers mlx mlx-lm
$D/venv/bin/python scripts/setup_metal_dev.py --dir $D
export PYTHONPATH=. PY=$D/venv/bin/python PACK=$D/dl_pack/4.0b
$PY tests/test_targets.py
$PY tests/test_metal_kernels.py --pack-dir $PACK
$PY scripts/bench/bench_metal.py --pack-dir $PACK --work-dir $D/work --tune --reference
```

Versions used: torch 2.16.0, MLX 0.33.0, mlx-lm 0.32.2. Launch shapes are cached per device in
`~/.cache/ohrats-water/metal_tuning_<device>.json`; tune again on a new machine.

## Code map

- `water/codecs/emit.py`: codec ladder, pack layout, bit-stream emission. Shared by all targets.
- `water/targets/base.py`: the backend interface. `cuda*.py`: the previous CUDA path; `water/codecs/codegen.py` re-exports it.
- `water/targets/metal.py`, `kernels/metal_host.mm`: native host. `metal_synth.py`: kernels. `metal_bench.py`: tuning.
- `scripts/bench/profile_metal_decode.py`: decode time by kernel. `test_metal_kernels.py --only` runs one test group.
- `water/metal/decoder.py`: launch list and decode loop. `water/codecs/cpu_reference.py`: independent float32 oracle.
- `water/metal/prefill.py`, `water/targets/metal_prefill_synth.py`: prompt chunks and their kernels.
- `water/metal/session.py`, `scripts/chat_metal.py`: prefix reuse, sampling, stop tokens, streamed text, the command.
- Tests: `test_targets.py`, `test_metal_kernels.py`, `test_metal_prefill.py`, `test_metal_session.py`.

## Parity: resolved

- 256 tokens: mean KL 0.000019 nats (limit 0.001), mean relative L2 0.0024 (limit 0.02), top-1 agreement 255 of 256.
  Saved in `benchmarks/results/minicpm5_2b_metal_parity_m5.json`; kernels in `metal_kernels_m5.json`.
- Cause: `rmsnorm` before `lm_head` read `eps` from an unbound slot. Putting the bug back gives mean KL 0.0146 on 128
  tokens, and the new `rmsnorm` kernel test fails it (0.229 against a 0.000015 tolerance).

## Speed baseline

Battery power, Low Power Mode **off**, 3-run medians, 128 steps. `benchmarks/results/minicpm5_2b_metal_m5.json`; a second
run agreed within 0.2% for Water and 2.6% for MLX.

| Start position | Water 4.0b ms per token | Water weights and KV GB/s | MLX 4-bit ms per token |
|---|---|---|---|
| 0 | 15.18 | 100.9 | 10.71 |
| 512 | 15.63 | 99.4 | 11.17 |
| 4096 | 20.23 | 84.4 | 12.52 |

- Copy bandwidth is 134 GB/s, so Water runs at 75%, 74% and 63% of it. GPU time equals wall time.
- **Turn Low Power Mode off before timing** (`pmset -g`). It gives 26.6 ms for Water and 20 for MLX, with copy bandwidth
  almost unchanged. The JSON records it.
- Quality is not matched: this compares speed only. Water reads 1.53 GB of weights per token, MLX 1.27 GB.
- By kernel at 512 tokens (`minicpm5_2b_metal_profile_m5.json`): packed GEMVs 8.5 ms, BF16 `lm_head` 3.9, RHTs 1.3,
  attention 0.55; about 1 ms appears only in the full list.
- Staged against unstaged GEMV: no difference established (measured in Low Power Mode). Keep the staged form.

## Fusion

Latest load-time decision, with the logit check: `minicpm5_2b_metal_load_fusion_m5.json`. `water/targets/metal_fusion.py`, on with `MetalDecoder(..., fuse=True)` or `bench_metal.py --fuse`. Outputs stay in the
parity tolerance, checked at load on 32 tokens. A fusion is kept only if its median gain exceeds the largest difference
between two identical graphs.

- Over 40 rounds (`minicpm5_2b_metal_fusion_m5.json`), RoPE and KV store in the GEMV output stage gained -0.03 ms, the
  final RMSNorm in the head +0.02, both together 0.001. The interquartile range is about 0.1. Dead end 83.
- RHT into GEMV was not built. Each 128-row group would repeat a transform of about 6 us: roughly 41 us more GPU time for
  a 6144-row matrix, to save about 9.

## Prefill

A chunk of up to 512 tokens runs each layer once. The packed GEMM decodes a 64 x 128 tile into threadgroup memory and
multiplies it with 256 tokens on the M5 matrix units; attention uses them too. The logits of a prefilled prompt match the CPU
reference as well as one-by-one decoding does (KL at most 2.7e-5, `minicpm5_2b_metal_prefill_checks_m5.json`).

| Prompt tokens | Water 4.0b, ms | MLX 4-bit, ms |
|---|---|---|
| 32 | 66 | 21 |
| 128 | 89 | 53 |
| 512 | 265 | 198 |
| 2048 | 1122 | 871 |
| 4096 | 2498 | 1926 |

- Time to the first token, medians of 3 runs, one model after the other, session log only (no JSON). One-by-one decoding would
  take about 60 s for 4096 tokens. A clean alternating comparison (`scripts/bench/compare_metal_mlx.py`) is still to be saved: two
  attempts were disturbed by macOS photo analysis and indexing.
- In the one undisturbed alternating run (also not saved), decode with the 6 bpw head ran at 0.93, 0.96 and 0.98 of the MLX
  4-bit speed at 0, 512 and 4096 tokens.
- The RHT was rewritten on the way (explicit registers, one pass through threadgroup memory instead of two). It takes about
  half the time in decode as well: 0.60 ms per step against 1.1.
- What did not help is dead end 84. The GEMM is the largest part: 215 of about 265 ms for 512 tokens.

## After the baseline: attention, quantized head, quality

- **Attention** (`synthesize_attention`, shape set by `--tune`). Two query heads share one KV read and keys are scored in
  blocks of 8. The step went from 15.63 to 15.50 ms at 512 tokens and from 20.23 to 16.79 at 4096. Parity passes.
  `benchmarks/results/minicpm5_2b_metal_attention_m5.json`. The baseline table above predates this.
- **Quantized `lm_head`** (`scripts/pack/quantize_head.py`, 5, 6 or 8 bpw, no CUDA, no data). The step at 512 tokens took
  13.47, 12.65 and 12.58 ms at 8, 6 and 5 bpw. Session-log numbers from an idle GPU; no JSON yet.
- **Quality** (`scripts/eval/eval_metal_quality.py`, `minicpm5_2b_metal_quality_m5.json`). 4088 held-out predictions against a
  float32 reference (perplexity 17.24):

| Model | GB read per token | GB stored | KL (nats) | Top-1 % | Perplexity |
|---|---|---|---|---|---|
| Water 4.0b | 1.53 | 2.06 | 0.115 | 83.3 | 18.29 |
| Water 4.0b, head 8 bpw | 1.26 | 1.80 | 0.115 | 83.4 | 18.31 |
| Water 4.0b, head 6 bpw | 1.20 | 1.73 | 0.118 | 82.6 | 18.38 |
| Water 4.0b, head 5 bpw | 1.16 | 1.70 | 0.127 | 81.6 | 18.50 |
| Water 8.0b | 2.52 | 3.05 | 0.002 | 98.2 | 17.30 |
| Water 8.0b, head 8 bpw | 2.25 | 2.79 | 0.002 | 98.0 | 17.32 |
| MLX 4-bit | 1.27 | 1.42 | 0.200 | 77.3 | 19.91 |
| MLX 5-bit | 1.55 | 1.73 | 0.048 | 88.2 | 17.90 |
| MLX 6-bit | 1.83 | 2.05 | 0.012 | 93.5 | 17.45 |
| MLX 8-bit | 2.39 | 2.67 | 0.002 | 97.6 | 17.24 |

- With a 6 bpw head Water reads less than MLX 4-bit at 41% lower KL. It stores as much as MLX 5-bit, which has 60% lower
  KL than Water, because Water keeps the embedding table in BF16 (0.53 GB).

## Next steps for MiniCPM5-2B

1. **Short prompts.** 32 new tokens take about 60 ms, because the GEMM shape is tuned for 256 tokens per threadgroup. The register
   GEMM of the Muse decoder is the likely fix.
2. **Water 5.0b and 6.0b** with a quantized head: MLX 5-bit has 60% lower KL than Water 4.0b.
3. **Embedding table.** Stored in BF16 and read one row per token, so a quantized one saves 0.4 GB, not time.

## Unverified on CUDA

Nobody has run these since the codegen split; they need an NVIDIA GPU (the RTX 3090 is no longer available). The generated
sources are byte-identical to `main` for all 10 rates and no `.cu` file changed, so the risk is in loading and launching.
Prefix each with `PYTHONPATH=. .venv-qwen4/bin/python`.

| Command | Covers |
|---|---|
| `tests/test_cuda_backend.py` | `CudaBackend` launch, graph, replay, buffers and memory against the direct path |
| `tests/test_water.py` | codec, planner and packer on the GPU |
| `-m water.planning.hw_bench --check` | the kernels loaded through `water/codecs/codegen.py` |
| `tests/test_k4v2_cuda.py` | the K4V2 decode path of `water/serving` |
| `tests/test_nemochonk_dsa.py` | NemoChonk attention kernels |
| `tests/test_nemochonk_session.py <model_dir> <max_seq_len>` | the NemoChonk runner, which uses the MoE loaders |

`tests/test_mistral_chat.py` is a CPU test but imports `cuda.bindings`, so it does not run on a Mac either.

Two suspected CUDA bugs, found by reading and not confirmed on a GPU:

- `water/codecs/trellis2d.py`: the CPU path of `fused_grouped_dynamic_conv_bf16` uses `F` without importing it. This one did fail on
  the Mac. The GPU path is not affected.
- `water/serving/engine.py`: `_embed_fn` seems to give the DFlash-2 drafter normalized embeddings unless `--cpu-embed` is set, while
  the drafter expects raw ones. `_embed_ids` in `water/serving/muse.py` seems to give the model raw ones with a CPU embedding.

## Side findings

- `rel_mse` in `pack_report.json` is an estimate (`scripts/pack/pack_trellis2d.py:348`), not a measurement.
- `water/targets/cuda_synth.py` is 983 lines, close to the 1000-line guard. Split it before adding to it.

# One engine for every architecture

How the CUDA engine is put together, how to add a model, and what is open.

## The parts

| Part | Where | Used by |
|---|---|---|
| Layer list: sizes, norms, position rule, checkpoint names | `water/decoder/layout.py`; `water/models/nemochonk.py` for its pack | every family |
| Forward body for a token, a chunk, a drafted block or a batch | `water/decoder/decoder.py`, `kernels/decoder.cu` | every family |
| Captured step and drafted block | `TokenGraph` in `water/decoder/block.py` | every family |
| Attention over the cache: full, sliding, ring, packed | `water/decoder/attention.py`, `water/kv/flash_decode.py` | every family |
| Sparse attention indexes | `sparse.py`, `weighted_index.py` in `water/decoder/` | Qwen4; NemoChonk |
| Recurrent mixers | `recurrent.py`; `householder.py` | Qwen3.5, Qwen4, LFM3; NemoChonk |
| Experts | `experts.py`; `latent_experts.py` | Qwen4; NemoChonk |
| Residuals other than one stream | `residual.py`, `stream_kernels.py`; `wide.py` | Qwen4; NemoChonk |
| Products with packed weights | `water/codecs/trellis2d/`, `water/targets/cuda_synth.py` | every family |
| Loading, caches, drafts, batches | `water/runtime/generic_runner.py` | every family |
| Prefix reuse, sampling, cancellation | `water/runtime/prefix_session.py` | every family |
| Image and video input | `water/serving/media.py` | Qwen3.5, Muse |

A new model is a row of the layer list. A new kind of layer is one mixer with one kernel, sized by `#define`s.
Vision towers are still transformers modules, run once per image. Attention kernels are written in Triton, and
products of 32 or more rows are decoded to int8 and multiplied by cuBLAS, which is faster than our own kernel
([dead end 92](../DEAD_ENDS.md)).

## Measured on the shared decoder, L4

One request at a time, prompts of 8,000 tokens (NemoChonk 6,000), speeds in tokens per second.

| Model | Prompt | Decode | Source |
|---|---|---|---|
| Qwen3.5 0.8B `4.0b` | 18,235 | 223 | `benchmarks/results/shared_decoder_l4.json` |
| Muse Glimmer 1.5 30B `3.0b`, with its drafter | not recorded | 36 to 40 | the same |
| Qwen4 35B A3B `m1.5d4.0` | 3,380 | 82 | session log, before the fixed-order sums |
| NemoChonk Nano 95B `m1.5d4.0`, first 45 layers only | 4,700 | 96 | session log |

Older results of the per-model runners: `benchmarks/results/engine_families_a10g_l40s.json`.

## State of branch `refactor/one-engine`, 2026-12-25

Local commits on top of `main` (`7843fd6`), not merged and not pushed. Development host: MacBook Air M5, 16 GB,
no NVIDIA GPU. GPU checks ran on a Colab L4 (24 GB); its files are gone, models have to be downloaded again.

Passed on the L4 with fixed-order sums: random weights of every family (`tiny`), Qwen3.5 `pack`, `speed` and `serve`
with an image, Muse `serve` with its drafter, the weighted index, NemoChonk against its old runner, and
`tests/test_nemochonk_session.py` on the whole pack (KL 0 in every case).

Passed on the M5: Metal kernels, prefill, session and drafter checks. `test_metal_muse_session` was stopped before its
end; the 5 checks it had reported were ok.

**Not run with the current code:** Muse with packed keys and values; Qwen4 `serve` with and without its drafter (passed
before the fixed-order sums); NemoChonk through the server; NemoChonk packs with experts at 2, 3 or 4 bits;
`tests/test_water.py`; `scripts/eval/muse_trellis2d.py` and `nemochonk_calibration.py`, both rewritten; the CPU families
Qwen3, Qwen2, Llama, Mistral, Gemma2 and LFM3 of `tests/test_decoder_cpu.py` since NemoChonk joined the decoder.

## Next

1. Run the missing checks above: `tests/check_decoder_gpu.py serve <pack> [drafter] [original checkpoint] [kv bits]`.
2. **Requests at the same time are slower than one after another where a drafter is loaded.** Batches use no drafts.
   Muse, three requests of 48 tokens, kernels warm: 5.14 s together, 2.22 s in turn. Serve them in turn, or
   draft in batches. In turn, a request waits for the ones before it, so weigh time to the first token.
   `WATER_SERIAL=1` serves in turn today. Code: `_run_loop` in `water/serving/scheduler.py`.
3. **Prompts of 32 to about 100 tokens** decode whole matrices (`PROMPT_ROWS` in `water/codecs/trellis2d/linear.py`).
   On Muse, 38 to 156 tokens took 350 to 415 ms and 16 rows about 57 ms. Measure the crossover for each model with
   `cross.sh` (below), which was queued and never ran, and derive the limit from the matrix and the device.
4. Merge into `main`, push, delete the branch.
5. Output heads other than text, with the first model that needs one.

### GPU checks through Colab

Scripts are in `~/.cache/ohrats-water/colab`, outside the repository. They were written for a folder in a job's
temporary directory, so check the paths in them first. `bridge.py` runs the Colab MCP server, `gpu.py run <name>
<script.sh>` sends the local changes and queues a job, `log.sh <name>` reads its log. `r1.sh` downloads the packs and
runs the serving checks. The bridge needs an open, awake Colab tab; end the session under Runtime > Manage sessions.

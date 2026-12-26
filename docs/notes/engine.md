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

## State, 2026-12-26

The shared decoder is on `main`. Development host: MacBook Air M5, 16 GB, no NVIDIA GPU. GPU checks run on a Colab L4 (24 GB).

Passed on the L4: `tests/test_water.py`; `tiny`, `layers`, `pack`, `speed`; `serve` of Qwen3.5 with an image, Muse with its
drafter in BF16 and with packed keys and values, Qwen4 with its drafter, and NemoChonk; the weighted index; NemoChonk
against its old runner at 1.5 bits; `tests/test_nemochonk_session.py`. Passed on the M5: every family of
`tests/test_decoder_cpu.py`, `tests/test_serving_cpu.py`, and the Metal checks except the end of `test_metal_muse_session`,
which was stopped early.

`serve` of Qwen4 without its drafter gave right answers but failed the limit on the first token: its n-gram table is
read from disk one row at a time, and the Colab disk gives about 2,800 random reads per second, so 1,001 new tokens took
4.7 s and 0.4 s with the rows in memory.

**Not run with the current code:** NemoChonk packs with experts at 2, 3 or 4 bits; `scripts/eval/muse_trellis2d.py` and
`nemochonk_calibration.py`, both rewritten; captured batches with packed keys and values.

## Requests at the same time

`BatchGraph` in `water/decoder/block.py` captures the step of a batch once the same requests step twice in a row, and
again when one ends or its buffers grow. Without it the GPU waits for the host, which launches the attention of each request
in each layer. The logits have the same bits. Tokens per second of all requests, L4, from
`benchmarks/results/batch_and_short_prompts_l4.json`:

| Requests | Muse, before | Muse | MiniCPM5 2B, before | MiniCPM5 2B |
|---|---|---|---|---|
| 3 | 35 | 62 | 44 | 311 |
| 8 | 49 | 150 | 62 | 675 |
| 16 | 57 | 255 | 71 | 1,015 |

Batches use no drafts. Three short answers of Muse still take longer together (2.97 s) than in turn (2.25 s), because
each prompt takes 0.32 s (next section). `WATER_SERIAL=1` serves in turn.

## Next

1. Run the missing checks above.
2. **Prompts of 32 to 160 tokens** decode whole matrices (`PROMPT_ROWS` in `water/codecs/trellis2d/linear.py`), which is
   too early. At 32 tokens Muse takes 322 ms that way and 99 ms in steps of 16 rows; steps win up to about 125 tokens on
   Muse and past 160 on Qwen3.5, MiniCPM5 and Qwen4. Derive the limit from the matrix and the device.
3. Read the rows of Qwen4's n-gram table in parallel, and measure it on a local NVMe disk.
4. A request that arrives while another one runs alone waits until that one ends.
5. Output heads other than text, with the first model that needs one.

### GPU checks through Colab

Scripts are in `~/.cache/ohrats-water/colab`, outside the repository. They were written for a folder in a job's
temporary directory, so check the paths in them first. `bridge.py` runs the Colab MCP server, `gpu.py run <name>
<script.sh>` sends the local changes and queues a job, `log.sh <name>` reads its log. `r1.sh` downloads the packs and
runs the serving checks. The bridge needs an open, awake Colab tab; end the session under Runtime > Manage sessions.

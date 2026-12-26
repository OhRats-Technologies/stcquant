# NemoChonk-95B kernel work: state and next steps

The model runs on the [shared decoder](engine.md). Its own parts are `water/decoder/{wide,householder,latent_experts,
weighted_index,head}.py` with the kernels of the same names in `kernels/`; `water/models/nemochonk.py` reads the pack.

Measured on 2026-12-23, RTX 3090, `m1.5d4.0`, page-cached weights. The scripts were ad hoc, so there is no
JSON artifact in `benchmarks/results/`. Decode is the median of 5 runs of 200 fixed-token steps, without sampling.

| Metric | Start of the second pass | Now |
|---|---|---|
| Decode step, position 500 | 7.63 ms | 6.05 to 6.08 ms (about 165 tok/s) |
| Decode step, position 16000 | 8.31 ms | 6.40 to 6.49 ms (about 155 tok/s) |
| Prefill, 2048 tokens | 5366 tok/s | about 6080 tok/s |
| Prefill, 16384 tokens | 4882 tok/s | 5050 to 5160 tok/s |
| Load | 3.5 to 4.0 s | about 3.5 s |
| Context that fits | about 280k tokens | about 240k tokens |

Context fell because a 2048-token prefill chunk ran out of memory at full context. `_PROMPT_BYTES` in
`water/models/nemochonk.py` now keeps another 512 MiB free.

## How decode runs

The CUDA graph uses three streams, through `Overlap` in `water/decoder/parts.py`. The main stream runs the mixer
and the shared experts, one more the routed experts, and one more the sparse index and the recurrence gates. In one
profiled step, kernel durations summed to 10.0 ms inside a 6.7 ms span.

Where several blocks compute parts of one sum, each writes its own row and the next kernel adds the rows in order.
Repeated steps give the same bits; with atomic additions they did not ([dead end 91](../DEAD_ENDS.md)).

## Next steps, by expected gain

Gains are estimates from profiles unless marked measured.

1. **LM head, 0.94 ms a token.** The int8 head already reads at the memory limit. Fewer bits is the only large
   lever left in it. It is lossy, so measure held-out KL first.
2. **Speculative decoding.** Each step reads all active weights for one token. The checkpoint family has an MTP
   path in the reference runtime. The recurrent state cannot be rolled back, so verify needs a state copy.
3. **Prefill, grouped int8 MoE.** This was the largest prefill kernel: 441 ms of about 1800 ms for 8192 tokens,
   before the 64-token tile. Profile again before changing it.
4. **Prefill, `gdp_scan_bf16` (230 ms) and `expert_relu2_rht_i8` (111 ms)** in the same profile. The scan is
   sequential in time. The expert transform is probably shuffle-bound.
5. **4096-token chunks.** Measured: 5320 against 5085 tok/s at 16384 tokens, for about 1 GiB more memory. Worth it
   only when the caller asks for a context that leaves the room.
6. **Top-k selection at long context.** One block scans every score. In isolation it took about 270 us a layer at
   224k tokens before the two-level bin search. Split the scan over blocks.
7. **Sparse scoring in prefill.** `sgemm`, `relu_` and `bmm` cost about 30 ms for 8192 tokens. One kernel can do all three.
8. **Load.** Uploads fill the PCIe link at about 10.4 GB/s. Setup work remains: JSON parsing, CUDA start-up and
   `Trellis2DLinear.__init__`. A load from a cold disk is not measured.

## Hardcoded constants to remove

Most of these are correct for this checkpoint, but they are literals where the config or the device should decide.

**Sizes.** The kernels are written for the sizes of this checkpoint: width 3072, recurrence projections of 3072,
9216 and 4608, 4 index heads of 128, 8 of 512 experts. The Python side compares every one with the model and stops
with `UnsupportedArchitecture` where they differ. A sibling model with other sizes needs them as `#define`s.

**Tuning choices made on one RTX 3090.** Derive them from the SM count and memory of the device, or show that the
result does not depend on them.

| Constant | Where | Status |
|---|---|---|
| `_STEP_BLOCKS_PER_UNIT`, `_STEP_PARTS` | `decoder/weighted_index.py` | not swept |
| `GROUPED_I8_TOKENS = 64` | `targets/cuda_synth.py` | 32 and 64 compared; depends on tokens per expert |
| `_COLUMNS = 512` | `decoder/head.py` | quality choice, not swept; the kernel assumes it |
| 2048-token chunk | `decoder/decoder.py` | 1024, 2048 and 4096 compared; trades memory for speed |
| `_PROMPT_BYTES`, `_SCORE_BYTES` | `models/nemochonk.py`, `decoder/weighted_index.py` | replace with a measured or computed scratch size |
| 1/4 and 1/8 of host RAM | `prefix_session.py` | arbitrary shares for parked chats and state copies |

## Not checked yet

- A real opencode session on the full model.
- Quality past 2048 tokens against the MXFP4 reference (`docs/README.md`, open item 4, NemoChonk at long context).
- Packs with experts at 2, 3 or 4 bits. The kernels follow the rate of the pack, but only `m1.5d4.0` was run.

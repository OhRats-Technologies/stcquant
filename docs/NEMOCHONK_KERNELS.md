# NemoChonk-95B kernel work: state and next steps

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

Context fell because a 2048-token prefill chunk ran out of memory at full context. `PREFILL_RESERVE` now
keeps another 512 MiB free.

## How decode runs

The CUDA graph uses three streams. The main stream runs the mixer and the shared experts. The auxiliary stream
runs the router, the routed experts and the up-projection. The side stream runs the sparse indexer and the
recurrence gates. In one profiled step, kernel durations summed to 10.0 ms inside a 6.7 ms span. Each stream
owns its Trellis2D scratch (`_get_scratch`), and the split accumulator must be zero between launches:
`row_scale_to_bf16` and `row_scale_add_bf16` clear what they read.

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

**Architecture facts repeated as literals.** Derive them from `NemoChonkConfig` and pass them to the kernels as
compile-time defines, so that a sibling model works or fails with a clear error.

| Literal | Meaning | Source |
|---|---|---|
| 640 | attention cache row: key 256, value 256, index key 128 | `2 * n_kv_heads * head_dim + dsa_index_dim` (the runner derives it; kernels assume the 256/512 offsets) |
| 256, 16, 4096 | head size, query heads, their product | `head_dim`, `n_heads` |
| 4 x 128, 512 | index heads, their size, their product | `dsa_index_heads`, `dsa_index_dim` |
| 3072 | model width, also the name of `wide_step_h3072_bf16` | `dim` |
| 3072, 9216, 4608, 16896 | recurrence Q, K, V widths and their sum | heads, `gdp_qk_dim`, `gdp_v_dim`, sub-steps |
| 72, 96 | recurrence beta count, beta plus decay | heads and sub-steps |
| 0.0625 | attention scale `1 / sqrt(256)` | `head_dim` |

**Tuning choices made on one RTX 3090.** Derive them from the SM count and memory of the device, or show that the
result does not depend on them.

| Constant | Where | Status |
|---|---|---|
| 164 score blocks | `decode_selected` | twice the 82 SMs of this GPU; use `multi_processor_count` |
| `ATTEND_PARTS = 4`, `SELECT_THREADS = 1024` | `nemochonk_dsa.py` | not swept |
| `GROUPED_I8_TOKENS = 64` | `codegen.py` | 32 and 64 compared; depends on tokens per expert |
| `HEAD_GROUP = 512` | `nemochonk_fast.py` | quality choice, not swept; the kernel assumes it |
| 2048-token chunk | `prefill` | 1024, 2048 and 4096 compared; trades memory for speed |
| `PREFILL_RESERVE = 512 MiB`, `WORK_BYTES = 128 MiB` | runner, `nemochonk_dsa.py` | replace with a measured or computed scratch size |
| 1/4 and 1/8 of host RAM | `prefix_session.py` | arbitrary shares for parked chats and state copies |

Start with the architecture table. It is mechanical, and `water/codecs/codegen.py` already has the pattern.

## Not checked yet

- A real opencode session on the full model.
- Quality past 2048 tokens against the MXFP4 reference (`docs/README.md`, open item 3).
- Speed of the other Water models after the shared RHT, epilogue and grouped MoE changes. The codec tests pass.
- File size: `nemochonk_runner.py` is over 1000 lines. Split prefill from decode before adding more.

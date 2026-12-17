# STCQuant: research handoff

**Decision:**
1. **Qwen4-35B-A3B official F2BP local decode (RTX 3090):** `/models/Qwen4-35B-A3B-F2BP` (20.41 GB stored, 16.40 GB loaded with MTP, 17.93 GB peak) runs with BF16 dense patched to int8 `dense_int8_bf16mma`, native F2BP routed experts and Engram, and native F2BP MTP draft tensors. Live full-head MTP speculative decoding (`--mtp`, `stcquant/qwen4_runtime/mtp.py`, `docs/INFERENCE_HANDOFF.md`) reaches **707.1 tok/s** (`1.414 ms/tok`, 7.94 tok/cycle) on `bench_512` and **489.8 / 449.3 / 315.8 tok/s** on `chat_math / chat_code / chat_science`; `T=1` baseline is **168 to 170 tok/s** (`benchmarks/results/mtp_e2e_qwen4_f2bp_official.json`). Parity against the patched T=1 baseline is 128/128 on math and `bench_512`, and diverges on code (token 115) and science (token 12); MTP verify T=1..8 is self-consistent, and the split is isolated to cross-kernel reduction-order differences (GDN and dense TC vs T=1 GEMV).
2. **KV cache:** keep direct coding as the speed control; predictive KV remains a research path for cache-traffic reduction.
3. **Negative results:** archived in a modular index at [docs/DEAD_ENDS.md](DEAD_ENDS.md) pointing to categorized files in `docs/dead_ends/` (entries #1 to #50).
4. **DeepSeek-V4.1 on one RTX 3090 + SATA SSD:** full-quality `stc2-2.19` decodes at 1.3 tok/s, bounded by routed-expert reads from disk (0.7 to 0.9 GB/token). FP8 dense trunk, DSpark block-5 verify (3.5 to 4.0 tokens/cycle on math/code) and `stc-1.0` do not move that bound or fail quality (Dead Ends #49, #50; `docs/INFERENCE_HANDOFF.md` Phase Outcomes).

## The three questions

1. **What must survive?** A future prediction law determines an information budget. A deterministic online machine additionally needs a cover closed under every allowed update. See [predictive states and memory](PHILOSOPHY.md#1-information-and-online-memory).
2. **Which code?** Minimize the specified loss within legal packed formats. A variance proxy and a worst-case logit certificate have different optimal bit allocations. See [quantization](PHILOSOPHY.md#2-quantization) and the [conditional weight model](riemannian_auto_compression.md).
3. **Which execution?** Move or eliminate operations only under a proved identity. Include the cost of metadata, reconstruction, fitting and updates. See [efficiency morphisms](PHILOSOPHY.md#3-efficiency-morphisms).

## Decision evidence (KV cache control, Qwen3-4B)

Qwen3-4B-Instruct-2507, RTX 3090, four disjoint WikiText-103 windows of 2,048 tokens. Weights remain BF16. Each compressed method protects 16 tokens. [Raw results](../benchmarks/results/predictive_kv_3090.json) and [protocol](../benchmarks/bench_predictive_kv.py).

| Cache | Actual bits/KV element | KV MiB | PPL | Append ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| BF16 | 16 | 288.00 | 8.732 | 24.7 | 8024 |
| Direct | 3.388 | 60.99 | 9.117 | 83.1 | 7807 |
| Full-rank prediction | 3.377 | 60.79 | 9.113 | 100.5 | 7809 |
| Adaptive prediction | 3.377 | 60.79 | 9.213 | 105.7 | 7809 |
| Direct | 3.931 | 70.76 | 9.077 | 83.8 | 7811 |
| Full-rank prediction | 3.920 | 70.55 | 8.979 | 100.4 | 7814 |
| Adaptive prediction | 3.920 | 70.55 | 8.947 | 105.2 | 7814 |

## Active Qwen4-35B-A3B Frontier & Next Falsifiable Questions

- **Exact MTP verify runner (landed; next lever is dense byte reduction or split-slot expert batching):** Live `--mtp` (`stcquant/qwen4_runtime/mtp.py`, `benchmarks/results/mtp_e2e_qwen4.json`) reaches **445 tok/s** (math), **429 tok/s** (code), **268 tok/s** (science), and **622 to 678 tok/s** (`bench_512`) with exact full int8 `lm_head` verification and `7/8` chat QA. Unique-expert CTA grouping (`patches/stc2_bitplane_grouped.cu`) was tested bit-exact and rejected as Dead End #46 (hot-expert stragglers beat L2-cached uniform `stc2_bitplane_u`).
- **Dense weight byte reduction (lossy lever):** Uniform dense int4 and hyper-connection RHT-int4 both fail the 1.5x int8 KL gate against the corrected layer-0 reference (`docs/dead_ends/rate_allocation_and_dense.md` #35, #45). Calibrated 5.125-bit GPTQ+RHT int5 passes combined KL (1.27x) but loses to data-free `int6rot_rtn` (6.125 bpw, 1.17x) out of domain, and 3-level `mixalloc_4_6_8` fails the gate (#48). Dropped calibrated dense int5 and `mixalloc`; keep `int8` for `--mtp` speed, or revisit data-free `int6rot_rtn` (`4+2` bit split).
- **Decision-subspace allocation (theory track):** `STCQuant/DecisionSubspace.lean`, `STCQuant/KroneckerWaterFilling.lean`, and `STCQuant/WaterFill.lean` unify the two-sided allocation wall (`benchmarks/results/decision_ranks_qwen4_heretic.json`: 6.9 and 5.9 dB predicted quadratic gain over input-only at layers 30 and 39; end-to-end validation open).

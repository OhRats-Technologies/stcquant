# Dead Ends: Decode Kernels, Speculative Branching, and lm_head Acceleration

Negative results on GPU decode kernel fusions, scheduling, lm_head cascades/trees/cells, and 2-branch MTP tree verification.

Back to [master index](../DEAD_ENDS.md).

---

## 17. Gate-Only Pre-Multiply Sparse Skip (`|SiLU(W_gate x)|` Before `up_proj`)
* **Idea:** Threshold on `|SiLU(W_gate x)|` alone across all 36 layers of `Qwen3-4B-Instruct-2507` to skip reading both `up_proj` rows and `down_proj` columns simultaneously (saving 50% of all linear weight traffic).
* **Measured result (Qwen3-4B, held-out WikiText-103 and GSM8K, 2048 tokens):** `50%` gate-only skip yields `WT KL = 0.25262` (`10.43` PPL, `79.14%` Top-1) and `GSM KL = 0.19329`; `65%` skip yields `WT KL = 0.69303` (`15.19` PPL, `67.02%` Top-1): `15x–19x` worse KL than post-multiply `down_proj`-only skip (`0.01301` at `50%`, `0.04421` at `65%`).
* **Exact cause:** Unlike `ReLU`, `SiLU` has a smooth non-zero negative lobe and `up_proj` carries high dynamic range, so moderate `|SiLU(gate_j)|` multiplied by large `|up_j|` carries substantial output energy. Sparse HBM skipping belongs strictly after `SiLU(gate) * up` on `down_proj` only.

## 32. Certified two-stage lm_head (STC2 screen, int8 rescore) with norm bounds

Assumption: a 2.25-bit STC2 copy of lm_head (143 MB) screens the vocabulary and the
Cauchy-Schwarz error bound (STCQuant.DecisionMargin `row_error_le`) leaves few rows to
rescore in int8, giving the exact int8 argmax and top-k for a fraction of the 510 MB.
Measured on 325 real lm_head inputs (chat prefill and greedy decode,
`benchmarks/results/lmhead_cascade_qwen4.json`): both the row bound ||E_i|| ||x|| and the
tighter 128-block bound sum_b ||E_ib|| ||x_b|| leave all 248,320 rows as candidates at every
position, for argmax and for top-5/20/50. The actual errors would leave a median of 1 and
at most 11 argmax candidates (top-50: at most 179), so the screen is informative but the
norm certificate is not. Expected mechanism: the bound ignores the near-orthogonality of
the error and x, which shrinks |E_i . x| by roughly sqrt(K) = 45 relative to the bound.
A certified cascade needs a certificate that sees the direction of x, not just its norm.

## 33. Reading lm_head outlier channels first to start plane elimination earlier

Assumption: a few large hidden-state channels carry most of sum |x|, so reading their
lm_head columns at full precision first would shrink the exact interval bound enough to
eliminate rows before plane 5. Measured (`benchmarks/results/lmhead_planes_qwen4.json`;
channels chosen on 162 even positions, evaluated on 163 odd ones): the largest channel has
mean |x| 21.9 against a median of 1.63, but the top 8 / 64 / 256 channels hold only 2.4% /
8.8% / 23.3% of sum |x|. Greedy bytes stay at 319 to 333 MB median for every C in
{0, 8, ..., 256}; top-20 improves only from 370 to 354 MB. Moving elimination one plane
earlier needs half of sum |x| removed, several hundred channels, whose up-front bytes
exceed the saving. The exact progressive lm_head stays near 5 of 8 planes.

## 34. Rescheduling the dense int8 decode GEMV for bandwidth

Assumption: the dense int8 GEMV's 728 GB/s average (2.64 ms/token) leaves 0.4 ms to a
better load schedule. A bit-identical variant that issues all of a lane's loads first
(unroll 2, 4, 8; 4 or 8 warps per block) is no faster on any decode shape: the existing
kernel already reaches 859 GB/s on lm_head, 802 on the stacked attention q/k/v and 745 on
out_proj. The low average comes from 1 MB GEMVs (shared expert) at about 2.6 us, which are
launch-latency bound. The lever for those is fusing launches, not scheduling.

Related measurement correction: earlier tensor-core figures (int8 33 TOPS, binary 158)
came from a cold-clock, few-chain microbenchmark. Warm, with 8 chains per warp:
int8 135, int4 271, binary about 950 to 1080 TOPS (`benchmarks/results/tensor_peak_3090.json`).

## 40. Gated RMSNorm folded into the GDN out_proj int8 GEMV prologue

Assumption: recomputing the gated RMSNorm inside each out_proj GEMV block is cheaper
than a separate norm launch plus the GEMV. Measured bit-exact prototype
(`patches/fuse2_gated_norm_gemv.cu`, 420 captured real calls, `scripts/test_fuse2.py`,
`benchmarks/bench_fuse2.py`, `benchmarks/results/fuse2_qwen4.json`) over 30 GDN layers:
current norm plus GEMV is 0.4385 ms/token against 0.6172 ms/token fused, 0.1787
ms/token slower. The 256 GEMV blocks each recompute all 32 head norms (256x the
4-block norm work). Keep the two-launch sequence; folding the norm into the recurrent
kernel epilogue would be the next exact variant, not a norm-in-GEMV prologue.

## 41. Hierarchical (tree) lm_head with certified bounds, and cheaper draft heads

Assumption: the flat 248,320-row lm_head can become a decision tree whose certified
branch bounds skip most rows for an exact argmax, and a draft needs only a cheap
(Zipf-subset or low-rank) head. Measured on 1,139 trunk decisions and 1,092 MTP draft
bases, 8 chat and 4 held-out WikiText prompts (`benchmarks/results/decision_head_qwen4.json`):
- **Exact bounds are vacuous at 2,048 dimensions.** One-level k-means ball bounds
  (c.h + r ||h||) read 99.9% of rows at C = 1024 and 99.1% at C = 8192. PCA-prefix bounds
  (prefix scores plus ||e_v|| ||h_perp||) read 99.6 to 99.8% for q = 64 to 512. The
  residual bound term (63 to 85) dwarfs the median top-2 logit gap (4.07): lm_head holds
  only 46% of its energy in 512 directions, and h places 7 to 23% of its energy there.
  Exact bit-plane elimination (63% of bytes) remains the best exact head.
- **Cheaper draft heads do not pay.** The full int8 head is 0.59 ms of the 0.93 ms draft
  step, but the verify pass (7.6 to 9.6 ms) dominates the cycle. A 32K frequent-token head
  (67 MB) drops depth-1 target agreement from 0.785 to 0.699. Under adaptive depth it
  predicts 3.81 ms/token against 3.76 with the full head. Low-rank screens with rescoring
  are worse per byte (rank 256 plus 256 rescored rows: 0.661).

## 42. lm_head cells: cutting oversized k-means cells without re-clustering

Assumption: oversized spherical k-means cells over the lm_head rows (7,614 and 4,678 of
248,320 rows at K = 4096) only need splitting for kernel load balance, for example by
cutting along the principal direction. Measured: routing uses each cell's mean, and an
oversized cell's mean is dominated by unrelated rows. The subword `berra` (p = 0.9996
after "Can") sat in such a cell, its cell ranked 1,769th, and chat QA answered
"Canterbury" (6 of 8 against 7 of 8). Spill assignment (rows stored in 2 or 3 cells)
still left a confident miss at 14% of rows read. Fix: re-cluster oversized cells into
sub-cells of V/K rows with their own centroids (`build_lmhead_cells`). This removed the
miss, and chat QA returned to 7 of 8. Results in
`benchmarks/results/lmhead_cells_qwen4.json`.

## 43. Two-branch mid-confidence tree verification over linear adaptive MTP depth

Assumption: adding a free rank-2 depth-1 candidate from the cell-probed MTP draft
(when local `pmax` lies in `[0.3, 0.9]`, ~37% of steps) raises expected accepted tokens
enough to beat linear adaptive depth under flat tensor-core dense verify. Exact theory:
`STCQuant.TensorVerify.tree_verify_two_branch_exact` proves greedy exactness and
`branch_worthwhile_iff` proves branching improves ms/token iff `dE / dC > E / C`.
Measured closed-loop on 1,092 positions (`benchmarks/bench_mtp_cell_tree.py`,
`benchmarks/results/mtp_cell_tree_qwen4.json`, `LMHEAD_CELLS=4096:384:128`): depth-1
top-2 match rises from 78.02% to 84.43% (+6.41 pts overall; 14.89% hit rate when
branched), lifting tokens per cycle from 2.994 to 3.107 (+0.113 tokens). However,
verifying the extra token adds ~0.55 ms (routed expert union + GDN/attention token
scaling), so marginal yield `dE / dC = 0.27 tok/ms` stays below the unbranched rate
`0.353 tok/ms`. Net result on the BF16-TC verify model: 2.842 ms/token branched vs
2.832 ms/token linear adaptive chain (`P=256`: 2.836 vs 2.827 ms/token). Branching
breaks even only if per-token verify growth falls below ~0.35 ms/token.

## 44. Pillar 3 rejected exact intra-layer kernels (4-block MoE epilogue+norm, 82-block prep, transposed WU, 32/64-block router)

Assumption: (a) fusing `Scout_hc_norm` into `fuse2_moe_epilogue` with 4 blocks (one per
stream) saves 38 norm launches; (b) 82-block `hc_prep_rows` removes 130-block wave
quantization; (c) transposing `WU` from `(G, Hd, R)` to `(Hd, G, R)` improves `hc_up_mixed`
coalescing; (d) 32- or 64-block fused router removes 256-block `atomicAdd` contention.
Measured bit-exact prototypes (`patches/fuse3_kernels.cu`,
`benchmarks/bench_pillar3_fusions.py`, `benchmarks/results/pillar3_fusions_qwen4.json`,
40 layers / 80 modules, distinct HBM buffers, CUDA-graph captured on RTX 3090):
- **4-block MoE epilogue + norm:** 0.520 ms vs 0.227 ms separate (-0.293 ms slower).
  Each of the 4 stream blocks independently recomputes the 8-expert combine and re-reads
  64 KB of fp32 `Y`, quadrupling work on only 4 CTAs. Keep `fuse2_moe_epilogue` separate;
  producer-side `hc_norm` wins only inside `hc_inject` (0.092 vs 0.199 ms, +0.107 ms saved).
- **82-block `hc_prep_rows`:** 0.405 vs 0.401 ms (within noise; rejected).
- **Transposed `WU` `hc_up_mixed`:** 0.381 vs 0.388 ms (+0.007 ms, negligible; L2 already
  coalesces the 4 streams; rejected to avoid extra layout code).
- **64-block and 32-block router:** 0.295 ms and 0.307 ms vs 0.293 ms for 256-block
  (40/40 exact indices; atomic arrival is not the bottleneck; rejected).

## 46. Unique-expert CTA grouping for multi-token routed bit-plane GEMV (`patches/stc2_bitplane_grouped.cu`)

Assumption: across a multi-token verify batch of `T = 2..8` tokens (`W = 8*T` routing slots
per layer), 22.7% (`T=2`) to 44.2% (`T=5`) to 52.9% (`T=8`) of routed slots hit duplicate
experts within the same layer (measured over 192 decode steps across 40 layers). Bucketing
slots by unique expert (`group_experts_kernel`, parallel 8-warp ballot prefix sum, zero host
sync) and assigning one CTA wave per unique expert to read `(A, U, H)` once and decode the
7 bit planes once across all `mult` routed slots (`STCQuant.ParetoWall.unique_expert_eval_eq`)
should cut the routed-expert verify slope by ~40%.
Measured bit-identical prototype (`patches/stc2_bitplane_grouped.cu`, zero-spill templated
`eval_grouped_mult<1|2|4|8>`, CUDA-graph captured on RTX 3090, 40-layer equivalent, matched
empirical unique-expert ratios):
- `T=1` (8 uniq / 8 slots): 0.614 ms uniform `stc2_bitplane_u` -> 0.708 ms grouped (-0.094 ms)
- `T=3` (15 uniq / 24 slots): 1.008 ms -> 1.337 ms (-0.329 ms)
- `T=5` (22 uniq / 40 slots): 1.847 ms -> 2.006 ms (-0.159 ms)
- `T=7` (26 uniq / 56 slots): 2.128 ms -> 2.526 ms (-0.398 ms)
- `T=8` (30 uniq / 64 slots): 2.582 ms -> 2.535 ms (+0.046 ms)

Why it lost: uniform `stc2_bitplane_u_kernel` already captures duplicate expert weight hits
in the 6 MB L2 cache while keeping every CTA's work strictly uniform (1 token/CTA). Grouping
all tokens of a hot expert onto a single CTA creates high-multiplicity tail stragglers
(`mult = 4..6` CTAs taking 4 to 6x longer than `mult = 1` CTAs) plus 40 bucketing launches.
Rejected from `stcquant/qwen4_runtime/mtp.py`.

## 47. `hyper_tc_multi` (`SK=16`) and maskless `attn_verify_multi` in single-token `T=1` decode

Assumption: the multi-token verify kernels `hyper_tc_multi` (`SK=16`) and maskless
`attn_verify_multi` also reduce single-token `T=1` decode latency when enabled in the
`T=1` path.

Measured (`benchmarks/bench_t1_upgrades.py`,
`benchmarks/results/t1_upgrades_qwen4.json`; RTX 3090, 512-token prefill + 128-token
CUDA-graph decode, 3-trial median):

| config | ms/tok | tok/s | delta ms | exactness |
|---|---:|---:|---:|---|
| `base` (`Scout_hyper_proto` + `qwen_attn_decode`) | 6.0935 | 164.11 | 0 | 128/128 ref |
| `attn_maskless` only | 6.1316 | 163.09 | +0.038 | 128/128 bit-identical |
| `hyper_tc` (`SK=16`) only | 6.2404 | 160.25 | +0.147 | 128/128 bit-identical |
| `both` | 6.2253 | 160.63 | +0.132 | 128/128 bit-identical |

Cause: at `T=1`, `hyper_tc_prep_splitk` pads 7 of 8 `mma.m16n8k16` columns with zeros and
pays global scratch + `__threadfence()` + atomic counter overhead on only 40 un-fused
`hc_norm` calls (the other 40 are already fused by `FUSE_INJECT_NORM=1`). `_step_mask` is
already memoized once per step across all 10 attention layers (`_MASK_MEMO`), so maskless
`*CUM_PTR` clamping adds overhead at `T=1`.

Disposition: kept opt-in (`FUSE_HYPER_TC=0`, `FUSE_ATTN_MASKLESS=0` in
`stcquant/qwen4_runtime/state.py`); both kernels remain active in
`stcquant/qwen4_runtime/mtp.py` where `T=2..8` amortizes weight traffic.

## 49. DSpark block-5 speculative decode on disk-streamed DeepSeek-V4.1 `stc2-2.19` (SATA SSD host)

Assumption: verifying `T = 6` tokens (1 verified + 5 DSpark drafts) per trunk pass amortizes
routed-expert disk and PCIe misses across the block, so `stc2-2.19` reaches 15 to 40 tok/s on one
RTX 3090 with exact greedy parity against `T = 1`.

Measured (RTX 3090, 62 GiB RAM, `dsv41_local/stc2-2.19` on a SATA SSD at ~469 MB/s, native FP8
dense + int8 head, 11 GB VRAM expert arena + 40 GB RAM tier, official chat template, greedy):

- Acceptance oracle (`scripts/dsv41_phase_eval.py --mode oracle`,
  `benchmarks/results/dsv41_dspark_oracle.json`, 96 tokens per prompt): simulated tokens per
  block-5 cycle 3.96 (math), 3.50 (code), 2.12 (prose); draft pass 25 to 58 ms median.
- Expert sharing in the same traces: 240 unique (layer, expert) per token; a 6-token window
  routes 779 / 921 / 835 unique (sharing 1.85 / 1.56 / 1.72 out of a possible 6). Unique experts
  per emitted token at `T = 6` = window / tokens-per-cycle = 197 / 263 / 394 vs 240 at `T = 1`.
- Live runner (`--mode spec`, `stcquant/dsv41_verify.py` deferred-commit verify,
  `benchmarks/results/dsv41_dspark_spec_e2e.json`, 64 tokens):

| prompt | tok/cycle | spec tok/s | warm `T=1` tok/s | verify ms/cycle | disk MB/tok spec vs `T=1` |
|---|---:|---:|---:|---:|---:|
| math | 3.88 | 1.10 | 1.19 | 3,395 | 770 vs 733 |
| code | 4.06 | 0.70 | 0.82 | 5,608 | 877 vs 825 |
| prose | 1.80 | 0.65 | 1.05 | 2,703 | 883 vs 701 |

- Parity (`--mode parity`, `benchmarks/results/dsv41_dspark_verify_parity.json` and
  `benchmarks/results/dsv41_phase2_quality_bf16head.json`): teacher-forced `T = 6` verify vs `T = 1`
  agrees on 119/120 positions per head setting; each disagreement sits at a `T = 1` top-2 margin
  of 0.0 (BF16 int8-head logits, exact tie) or 0.045 and 0.18 (FP32 head). Live spec decode
  matches `T = 1` greedy for the first 44 / 54 / 53 tokens, then diverges at such a position.

Cause: the step is storage-bound (verify cycles move 0.7 to 0.9 GB of expert codes per emitted
token at ~0.47 GB/s), and DeepSeek-V4.1 routing shares few experts across consecutive tokens, so
a 6-token block reads 1.6 to 1.9 times a single token's experts, not ~1 times. The block
amortizes only dense weights, which are not the bottleneck. Exactness fails because the batched
FP8 / BF16-MMA verify kernels are not bit-identical to the `T = 1` GEMV path.

Disposition: keep `stcquant/dsv41_verify.py` as the correct deferred-commit multi-token verify
(window ring, ratio-2 compressor snapshot, per-query indexer visibility, DSpark window commit).
It needs bit-identical `T = 1..6` kernels to claim exact parity, and a resident or NVMe-class
expert tier to gain speed. On this host the decode ceiling is set by expert bytes read, which
DSpark does not reduce.

## 67. Unique-expert CTA grouping on F2BP routed experts at `T = 8`
* **Measured on Layer 10 F2BP experts (`(256, 1024, 2048)` and `(256, 2048, 512)`, `max_diff = 0.000000`):** At realistic `T = 8` routing diversity (`U = 36/64` to `43/64` unique experts), grouped F2BP routed GEMV (`3.022-3.200 ms` across 40L) is slower than ungrouped L2-cached `f2bp_bitplane_routed_kernel` (`2.942-2.978 ms`, `0.93x-0.97x`).
* **Disposition:** Rejected. Confirms Dead End #46 extends from STC2 to F2BP.

## 68. Scalar `__popc` and register XOR-sign-flip decoding for F2BP-KV attention
* **Measured (`T = 8`, `N = 2048`, 10 layers, RTX 3090):** Scalar `__popc` bit-plane `Q @ K^T` (`1.941 ms`, `cos = 0.999597`) and register-only XOR-sign-flip decode (`1.938 ms`, `cos = 0.999993`) are `2.5x` slower than shared-memory `s_lut[64]` (`0.779 ms`) because Ampere scalar `POPC` throughput is 4x below FP32 FMA.
* **Disposition:** Rejected in scalar form; bit-plane attention must target `mma.sync.aligned.m16n8k128.b1.xor.popc` (`0.259-0.318 ms`, `6.1x-7.5x` faster).

## 73. Sequential warp-rANS decode for speculative verification on RTX 3090

Assumption: fusing warp-rANS decompression with GEMV (`water/fast_runtime.py`, `kernels/water_fast.cu`)
lets `water-12g` (`8.5 GB` linear weights) approach the RTX 3090 HBM2e ceiling (`~10.6 ms/pass`)
so that DFlash-2 speculative verification reaches 400 to 500 tok/s.

Measured on RTX 3090 (`sm_86`, 8.9 TOPS non-dual-issue INT32) across all 26.51B linear weights of
`Muse-Glimmer-1.5-30B`:
- Serial 1-weight rANS state dependency (`state = fk * (state >> 10) + slot - ck` plus table lookup
  and `__ballot_sync`) executes ~45 INT32/SMEM ops per weight (`1.19T` ops per pass).
- Full-model linear pass time is `208.9 ms/pass` (`0.840 ms` on `19968 x 6656` `gate_proj`,
  `9.260 ms` on `lm_head`), capping DFlash-2 at ~24 to 38 tok/s regardless of HBM size.

Disposition: keep ECTCQ + rANS for archival/storage checkpoints (best disk compression ratio),
but reject variable-length serial rANS for real-time Tensor Core speculative inference.

### 76. Scalar 128-thread GQA attention kernel (`gqa_attn_b16_bf16`) vs bucketed PyTorch SDPA (`M_SEQ = 512, 2048`)

**Hypothesis:** Replacing masked PyTorch SDPA (`6.79 ms` across 52 layers at `M_SEQ = 2048`) with a custom 128-thread-per-(head, query) CUDA kernel reading only `0..seq_len` would cut verify attention time.

**Result:** Measured `0.348 ms/layer` (`18.08 ms` across 52 layers at `pos0 = 256`) because each query token reloads the KV cache without Tensor Core QK tiling. Bucketed PyTorch SDPA CUDA Graphs (`M_SEQ = 512, 2048`) ran in `0.051 ms/layer` (`2.67 ms` across 52 layers at `M_SEQ = 512`), `6.8x` faster. Deleted `gqa_attn_b16_bf16`.

### 78. DFlash-2 `CandidateSelector` over softcapped logits and 1D chain tail slots (`pos 10..15`)

**Hypothesis:** Enabling `CandidateSelector` Viterbi reranking over DFlash-2 unary logits and verifying 15-token 1D chains would maximize acceptance length $	au$.

**Result:** On Muse-Glimmer-1.5-30B, `project_logits` softcaps logits to `[-20, 20]` (top-16 spread `1.12`), which is swamped by `CandidateSelector` transition scores (spread `3.62`, std `0.90`), dropping $	au$ from `3.75` (unary argmax) to `2.68` (or `3.49` with raw `lm_head` logits). Separately, per-position survival profiling showed 1D chain slots `10..15` survive less than `5%` of steps (`0.0%` at slot 15). Replacing the dead tail with the `TREE16` topology inside the same `B = 16` verification batch (proved dominant in `lean/Water/Speculative/ThroughputWall.lean`) lifted $	au$ from `3.79` to `4.12` (`4.74` on coding tasks) at identical `ms/step`, and freeing unused `candidate_selector` codebooks saved `207 MB` VRAM.

### 79. Quantizing the DFlash-2 drafter to 2.0 bpw (`0.88 GB`) vs 3.0 bpw (`1.21 GB`)

**Hypothesis:** Packing the 5-layer DFlash-2 drafter at `2.0 bpw` (`0.88 GB`) instead of `3.0 bpw` (`1.21 GB`) would cut draft graph latency while preserving acceptance length.

**Result:** On `muse-trellis-12g-m4` (`TREE16`, `LRUCache` coding task), `2.0 bpw` dropped mean acceptance $\tau$ from `4.64` to `4.08` (`-12%`) and live decode speed from `122.1 tok/s` to `100.9 tok/s`, while draft graph latency was unchanged (`4.99 ms` vs `4.89 ms`) because the 5-layer drafter is bound by shared `lm_head` (`1.10 ms`) and attention overhead rather than linear weight bytes. `3.0 bpw` (`dflash2-trellis3-m4`) strictly dominates.

### 80. Fusing `silu*mul` and `sigmoid*mul` into `perm_k`-scattered `rht_pre_gemm_bf16` and raising `nt_k` to 1024

**Hypothesis:** Fusing `silu(gate)*up` (`down_proj`) and `attn*sigmoid(gate)` (`o_proj`) directly into `rht_pre_gemm_bf16` and raising `nt_k` from `256` to `1024` would eliminate intermediate buffers and improve `b_k = 4096` FWHT parallelism.

**Result:** Both regressed end-to-end speed (`Target 52L`: `29.69 ms` -> `31.48 ms`; `2048`-token prefill: `1344 ms` -> `1454 ms`). Raising `nt_k` to `1024` lowered SM occupancy and increased `__syncthreads()` barrier cost across 32 warps, and fusing `silu*mul`/`sigmoid*mul` inside the `perm_k`-permuted gather doubled uncoalesced scalar loads (`A[src]` and `G[src]`) across `39936` columns, thrashing L1/L2 cache. Keeping coalesced `bfloat162` `silu_mul_bf16`/`sigmoid_mul_bf16` writing into L2 (`624 KB`) followed by single-load `rht_pre_gemm_bf16` (`nt_k <= 256`) was strictly faster in both prefill and decode.

## 81. GDP scan look-ahead double buffering, and multi-threaded or pinned weight upload, on RTX 3090

- **Look-ahead in `gdp_scan_bf16`.** Loading token t + 1 while token t computes should hide memory latency.
  It raised the kernel from 56 to 80 registers and ran slower: about 2.02 ms against 1.65 ms for 2048 tokens.
- **Upload threads.** Copying page-cached safetensors shards to the GPU ran at 10.1 to 10.4 GB/s with 1, 2 and 4
  threads. One thread already fills the link.
- **Pinned host embedding.** `pin_memory()` took 1.0 to 1.2 s for 1.5 GiB and stalled the main thread when run in a
  worker. Decode copies 6 KB rows, and step time without pinning stayed within noise.
- **32-bit index division in `i32_dequant_to_bf16` and `row_scale_to_bf16`.** No measurable change.

## 82. Fusing the 1024-point RHT prologue into the NemoChonk wide residual step

- **Attempt.** `wide_step_h3072_bf16` also computed the RHT input of the projection that each output feeds. That
  removed about 100 launches of `rht_pre_fast_1024` a token. Outputs matched (maximum KL 1.5e-6).
- **Result.** Slower in both old/new pairs: 6.80 and 6.96 ms against 6.05 and 6.08 ms at position 500, and 7.72 and
  7.25 ms against 6.42 and 6.49 ms at position 16000.
- **Likely cause, not profiled.** The transform ran on 3 to 6 of the block's 24 warps, and the router had to wait for
  the mixer's transform. With separate launches the two transforms overlap on different streams.

## 83. Fusing RoPE and KV store into the QKV GEMVs, and the final RMSNorm into `lm_head`, on Apple M5

- **Assumption:** removing 43 of 549 launches and their barriers shortens the MiniCPM5-2B 4.0b decode step on Metal.
- **Measurement:** 40 interleaved rounds against two identical unfused graphs (14.88 ms per step). Median gains: RoPE and KV
  store -0.034 ms (quartiles -0.094, 0.004), RMSNorm 0.024 ms (-0.023, 0.073), both 0.001 ms (-0.032, 0.042). The null
  difference had quartiles -0.044 and 0.021. Outputs were unchanged.
- **Raw result:** `benchmarks/results/minicpm5_2b_metal_fusion_m5.json`.
- **Verdict:** no measurable gain on this device. The rules stay in `water/targets/metal_fusion.py` and are timed at load on
  other devices.

## 84. Four ways to speed up the packed prefill kernels on Apple M5

- **Assumption:** the batched RHT is limited by table reads, and the prefill GEMM by its tile decode.
- **Measurement:** interleaved medians on 512 tokens of MiniCPM5-2B 4.0b, session log only (no JSON).
  - Keeping the permutation and sign tables in registers for 1, 2, 4, 8, 16 or 32 tokens per threadgroup: 48.8, 50.0, 50.7,
    52.7, 53.8 and 59.3 ms for all RHTs of a chunk. More sharing was slower.
  - Splitting one tile's symbol chain over 8, 16 or 32 SIMD groups (a trellis state is the previous symbol, so a chain can
    start anywhere): 1.34, 1.39 and 1.51 ms for a 6144 x 2048 GEMM against 1.32 ms unsplit.
  - Skipping the softmax rescale when the running maximum did not move: 122 ms against 112 ms for all attention.
  - Decode GEMV launch shapes per matrix size, codebook in constant memory: 1 to 16 SIMD groups differ by at most 4% on
    matrices of 2048 and 6144 rows, except one 6.0 bpw point (86 against 115 GB/s, not repeated). The 256-row key and
    value matrices prefer 4 or fewer, but take about 9 us each and overlap the query matrix. One shape per rate is enough.
- **What worked instead:** explicit registers in the RHT butterflies. Written as loops over an array, the compiler kept the
  array in memory and the kernel ran half as fast. Half-precision queries and weights made prefill attention 2.5x faster.
- **Verdict:** the matrix units alone reach 6.35T multiply-adds per second on this layout and the packed GEMM 4.9T.

## 85. Four ways to run a 16-token batch of Muse Glimmer on Apple M5

- **Assumption:** the prefill GEMM scaled down to 16 tokens, or a GEMV widened to a few tokens, checks a draft at close to the
  cost of one token, and half or BF16 storage is precise enough for a 52-layer model.
- **Measurement:** M5, session log of 2026-12-25 (no JSON). Speeds are for the packed weights of the whole model; one token takes
  125 ms. Errors are relative L2 of the logits on a 5-layer test pack, 2,400 tokens, limit 0.02 for a whole model.
  - Decoding tiles into threadgroup memory before the matrix units: 280 ms for 16 tokens.
  - Multiplying in each lane's own registers without the matrix units: 562 ms for 8 tokens.
  - BF16 caches: error 0.0177 after only 5 layers. Half caches gave 0.0128.
  - Half sums in the GEMM: 0.0128. Float32 sums gave 0.0039 for about 3% more time.
- **What worked instead:** decoding straight into the registers that hold the matrix unit's right operand: 114 ms for 16 tokens.
  With half caches and float32 sums the full model passes parity (relative L2 0.0023,
  `benchmarks/results/muse_glimmer_3.0b_metal_parity_m5.json`).
- **Verdict:** use `water/targets/metal_narrow_synth.py` for batches of 16 or more tokens. It depends on an undocumented
  register order, which `check_layout` tests at load.

## 86. Converting a trained model to another execution format, and the fixed `TREE16` draft tree

- **Assumption:** a trained transformer can be turned, without retraining, into a format that is cheaper to run on the M5; and
  one tree shape suits every round of DFlash-2.
- **Method:** a reading round of a few minutes on 2026-12-25, most papers only in part, plus arithmetic. No conversion was tried.
  These paths are closed for that reason only, not by an experiment here:
  - Plato's Key (Hazy Research) and arXiv 2610.39302: they align hidden states between models. Every layer still runs.
  - Looping over shared layers (arXiv 2612.37755, neural cellular automata): the multiplications stay the same. With 13 shared
    layers the corrections must stay under 2.25 bits per weight to save any storage. Published conversions use finetuning.
  - Hyena, WaveNet, minGRU or minLSTM instead of attention: trained architectures, not conversions. At 4k context attention is
    about 5% of a pass (calculated from an assumed 2 TFLOP/s), so removing it gains little there.
  - Layer skipping as a drafter: a draft step would have to cost under a quarter of a full pass, even with every guess right.
- **Measurement:** recorded guesses on four coding tasks, 1,914 greedy tokens, replayed
  (`benchmarks/results/muse_glimmer_draft_tree_replay_m5.json`). Tokens per round for edit, explain, tool calls, new code:
  - fixed `TREE16`: 6.74, 3.11, 7.60, 3.95.
  - the 15 most probable guesses, from the uncapped logits: 8.70, 3.45, 8.77, 4.35.
  - the same with soft-capped logits: 4.76, 2.21, 4.39, 2.54. The cap flattens the scores, so the tree grows wide and short.
- **What worked instead:** `water/runtime/draft_tree.py`. `lean/Water/Speculative/DraftTree.lean` proves that this choice is optimal when the
  drafter's probabilities are right.
- **Verdict:** shape the tree every round. A 24-token pass keeps 5 to 18% more tokens than 16 and costs about 16% more time
  (interpolated), so it is not clearly worth it.

## 87. Cheaper decoding in the 16-token weight product on Apple M5

- **Assumption:** the 16-token product of Muse Glimmer (19968 x 6656, 3.0 bpw) loses most of its time to decoding, so a leaner
  decoder makes a pass clearly faster.
- **Measurement:** session log of 2026-12-25, interleaved medians against the shipped kernel at 3.0 / 2.5 bpw. The product alone
  takes 0.345 ms and the whole kernel 0.60 ms, so a free decoder could save about 40%.
  - 16-bit indices with bit-field operations: -1.4% / +3.3%.
  - Two weight operands, so that one decodes while the other multiplies: +1.2% / +3.0%.
  - One bit field per index and a larger, sparse table: +5.0% / +11.9%.
  - Two symbols per lookup, at 2.0 / 1.5 bpw: -0.6% / +8.2%.
  - Eight tokens per product: 0.68 ms against 0.35 ms for 16.
  - 128 tokens as two or four smaller products: within 1.4% at 3.0 bpw in the best shapes, 5% slower or worse at 4.0. Only 2.0 bpw gained, up to 9%.
- **Verdict:** keep the kernel. Speed has to come from more accepted tokens per pass and from the attention.

## 88. Decoding packed K4V2 rows inside the attention kernel on Apple M5

- **Assumption:** decoding packed keys and values straight into the operands of the matrix units, as the weights do, is fastest.
- **Measurement:** one layer, 63,000 packed rows, random data, session log of 2026-12-25. Milliseconds for 16 / 128 query tokens:
  - Decode in the attention loop, 16 or 32 SIMD groups in all: 75 / 362. Every block of queries decodes the same rows again, and
    each group mostly waits for its own products.
  - The same, with the rows split over 16 groups: 27 / 267. Sharing a decode between two query blocks: 24 / 205.
  - Decode once into plain rows, then attend: 15 / 57. With the transforms written out instead of loops over an array: 7.7 / 46.
  - 64 keys per product instead of 128, one query block per group: 7.5 / 30. With 128 keys the same kernel took 24 or 45 ms
    depending on the addresses of its buffers.
- **Verdict:** decode each row once per pass, in chunks, and attend to the next chunk meanwhile (`packed_attention` in
  `water/metal/muse.py`).

## 90. One attention block of 128 query rows for every head size

- **Assumption:** the block of 128 query rows that was fastest for heads of 128 values suits every model.
- **Measurement:** with heads of 256 values (Qwen3.5 0.8B, Qwen4, NemoChonk) the kernel asks for 106,496 bytes of shared
  memory, and the A10G allows 101,376. It fails to load.
- **Verdict:** bound rows times head size, not rows (`_TILE_VALUES` in `water/kv/flash_decode.py`). A kernel shared by
  families is only done when `tests/check_decoder_gpu.py attention` passes for the shapes of all of them.

## 91. Atomic FP32 additions for the parts of a split product

- **Assumption:** when several blocks each compute part of a sum, `atomicAdd` into one FP32 row is as good as any other way.
- **Measurement:** NemoChonk `m1.5d4.0`, first 45 layers, L4. The same 60 steps run twice differed by a mean KL of 1.1e-2 to
  1.6e-2, because the order of the additions changes the rounding and a rounding changes which experts are chosen. Prompts,
  which use no atomics, repeated bit for bit. With one row per part, added in order by the next kernel, repeated steps give
  the same bits and decode stays at 96 tok/s.
- **Verdict:** no FP32 atomics in a serving kernel. They also hid whether prefix reuse was exact: its test could not pass.

## 92. A kernel of our own in place of the cuBLAS int8 product for prompts

- **Assumption:** decoding and multiplying in one kernel beats decoding to int8 and calling cuBLAS.
- **Measurement:** L4, milliseconds, cuBLAS against our grouped int8 kernel, for 512 and 2,048 tokens. 4096 x 1536: 0.35 / 0.49
  and 0.53 / 1.25. 8192 x 2048: 0.46 / 0.64 and 1.17 / 1.96. 12288 x 4096: 1.02 / 1.05 and 2.53 / 4.17. 4096 x 12288:
  1.13 / 2.32 and 3.10 / 9.75.
- **Verdict:** keep cuBLAS for whole matrices. Our kernel is for experts, where each token group reads another matrix.

# Inference goal handoff

## Goal

Run STC2 Qwen4-35B-A3B and DeepSeek-V4.1 locally on one RTX 3090 (24 GB VRAM,
64 GB RAM) with vision, fused runtimes and verified outputs, at the highest
sustained decode rate the packed geometry allows. Report prefill and decode
after every change. Target: 50+ tok/s decode (met on Qwen4 at 165 tok/s `T=1`
and 268 to 678 tok/s exact full-head `--mtp` speculative decode; DeepSeek-V4.1
is bounded by 218 GB NVMe streaming, see boundary section).

## Current Measured State (2026-12-16, RTX 3090)

Qwen4-35B-A3B STC2 (`scripts/run_qwen4_stc2_local.py`, CUDA-graph decode, 128 tokens
after 512-token prefill, layer-0 expert loader fixed, `fuse2` + Pillar 3 exact fusions on):

| mode | decode ms/tok | decode tok/s | launches/tok | exactness vs full int8 head | source |
|---|---:|---:|---:|---|---|
| **`--mtp` exact full-head (`dinkelbach`, `bench_512`)** | **1.47 to 1.61** | **622 to 678** | multi-tok verify | **exact full int8 `lm_head` (128/128 match, chat QA 7/8)** | `--bench --no-vision --mtp`, `mtp_e2e_qwen4.json` |
| **`--mtp` exact full-head (`dinkelbach`, chat math / code / science)** | **2.25 / 2.33 / 3.74** | **445 / 429 / 268** | multi-tok verify | **exact full int8 `lm_head` (chat QA 7/8, 0 loops)** | `benchmarks/results/mtp_e2e_qwen4.json`, `bench_chat_qa.py mtp` |
| `T=1` full int8 `lm_head` (`--bench --no-vision`) | **6.07** | **164.7** | **923** | bit-identical (48/48 eager, 49/49 graph, chat QA 7/8) | `--bench --no-vision`, `pillar3_e2e_ab_qwen4.json` |
| `T=1` `LMHEAD_CELLS=4096:384:128` (P3 on) | **5.57** | **179.6** | **923** | lossy greedy (99.44% top-1, chat QA 7/8) | `pillar3_e2e_ab_qwen4.json`, `decode_profile_pillar3_cells_qwen4.json` |
| `T=1` Tiered Engram (`ENGRAM_HOT`, 0.2 hot) | +0.21 ms | ~155 (full) | - | bit-identical (40/40 eager, 5/5 graph); RSS 10.4 -> 3.1 GB | `engram_tiered_qwen4.json` |

CLI measurements (`--no-vision`):
- `T=1` full head (`--bench --no-vision`): **164.68 tok/s** (6.07 ms/tok), prefill **2,148.9 tok/s** (512 tokens), load 16.4 s, peak VRAM **17.48 GB** allocated (17.68 GB reserved).
- Exact MTP (`--bench --no-vision --mtp`): **678.28 tok/s** (1.47 ms/tok, 7.47 tok/cycle, `t_draft = 0.335 ms`, `t_verify[1..8] = 5.64..8.07 ms`), trunk load 16.5 s + MTP load 0.3 s, peak VRAM **18.79 GB** allocated (19.06 GB reserved).
- Exact MTP default prompt (`--no-vision --mtp --max-new-tokens 64`): **333.64 tok/s** (3.00 ms/tok, 3.15 tok/cycle, mean depth 4.0, peak VRAM 18.53 GB).
- DeepSeek-V4.1 streamed runner (`stc2-2.19`, measured 2026-12-16): 1.32 to 1.34 tok/s decode; storage-bound on a SATA SSD (see Phase Outcomes).

## Official Qwen4-35B-A3B F2BP Checkpoint (2026-12-16)

- **Host / artifact:** local host `ferpc`, RTX 3090 24 GB, 62 GiB RAM, workspace local. Target artifact `/models/Qwen4-35B-A3B-F2BP`, `f2bp-2.01` with 13 safetensors shards (9 model + 4 engram), 20,409,777,936 bytes: routed 8.32 GB, engram 5.44 GB, other 6.65 GB, dense 0.00 GB in F2BP (dense mode `bf16`, patched to int8 at load). Excluded sibling artifacts: `/models/Qwen4-35B-A3B-STCQuant` (`stc2-2.19`) and prior F2BP variants. Changes are left uncommitted per `AGENTS.md`.
- **Runtime VRAM:** 16.40 GB allocated after trunk + MTP load (6.5 s), 17.93 GB peak during benchmark (int8 dense copies add 1.92 GB + 0.34 GB hyper).
- **Measured decoder** (`MTP_MODEL_DIR=/models/Qwen4-35B-A3B-F2BP MTP_OUT=benchmarks/results/mtp_e2e_qwen4_f2bp_official.json PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_mtp_e2e_qwen4.py`):
  - `T=1` baseline `GraphDecodeSession`: 169.9 / 169.5 / 168.1 / 168.2 tok/s on math / code / science / `bench_512`.
  - MTP `dinkelbach` (cell-probed draft): **489.8 / 449.3 / 315.8 / 707.1 tok/s**; `bench_512` `fixed_k7` **721.9 tok/s**. Draft graph `t_draft = 0.309 to 0.312 ms`; verify `T=1..8` = `5.84..8.17 ms` chat, `5.88..8.37 ms` `bench_512`.
- **Root-cause fix for the earlier illegal memory access:** `load_mtp_drafter` loaded the F2BP `mtp.*.f2bp_{a,c,scale}` expert tensors into `gate_up_stack`/`down_stack` but wired `make_experts_forward` (STC2 bitplane layout). It now uses `make_f2bp_experts_forward`; MTP draft and verify graphs load and run cleanly.
- **Draft reductions:** self-feeding draft graph with history/stat buffers, single packed draft stat read, pinned verify-input copy, allocation-free PLE state commit, deterministic radix top-P cell selection, and compact probe plus per-cell parallel max/sum reduction (draft CUDA time 373.5 -> 333.2 us).
- **Parity status (measured, not hidden):** against `GraphDecodeSession` T=1 baseline, `chat_math` and `bench_512` match 128/128; `chat_code` diverges at token 115 and `chat_science` at token 12. The same split appears at `fixed_k=0` (MTP verify T=1) vs baseline, so it is not speculative acceptance or F2BP grouping. Diagnostics: grouped F2BP routed GEMV is bit-identical to ungrouped (`max_diff=0.0`); `fixed_k=0/2/3` agree for 24 tokens on the failing prompts; dense T=1 TC vs GEMV differs sparsely (1 bf16 ULP on a few rows) and GDN verify output differs 5/2048 elements from the baseline GDN path even with dense GEMV substituted. Open issue: cross-kernel reduction-order parity, not an MTP draft bug. The earlier `mtp_e2e_qwen4.json` STC2 result also showed chat-prompt mismatches vs the same baseline.

## Corrected Batch-1 Traffic Accounting (RTX 3090)

With `LMHEAD_CELLS=4096:384:128` (`benchmarks/results/decode_profile_cells_qwen4.json`,
5.58 ms busy before Pillar 3):

| stage | bytes/tok (MB) | pre-P3 ms | launches | limited by |
|---|---:|---:|---:|---|
| dense int8 projections (GDN/attn in/out) | 1,285 | 1.75 | 81 | HBM bandwidth (~735 GB/s) |
| hyper-connections (int8 `WD`, `WU`, `WI`, 80 modules) | 345 | 1.23 | 280 -> 240 | mixed: 0.37 ms HBM + 0.40 ms 4-CTA `hc_norm` |
| routed STC2 experts (bit-plane `mma.b1`) | 276 | 0.85 | 200 | mixed bandwidth + quant/epilogue launches |
| full attention (10 layers, 640 ctx) | ~13 | 0.39 | 34 | short-context KV + launch latency |
| router (BF16, 40 layers) | 42 | 0.35 | 40 | latency |
| shared expert (int8, 40 layers) | 126 | 0.32 | 80 | latency (overlapped by P3 2-stream MoE) |
| GDN linear-attention layers (30) | ~124 (state R/W) | 0.32 | 91 -> 61 | latency |
| PyTorch glue (copies, counters, PLE) | ~0 | 0.24 | 175 | pure overhead |
| `lm_head` (`LMHEAD_CELLS=4096:384:128`) | 39 | 0.08 | 3 | already small (full int8 head is 510 MB / 0.60 ms) |
| **Total batch-1 traffic** | **~2,250 MB** | **5.58** | **989 -> 923** | **2.40 ms @ 936 GB/s peak (2.65 ms @ 850 GB/s roof)** |

Single-token (`T=1`) exact optimization cannot break below the **~2.65 ms** batch-1 HBM
floor (3.25 ms with the full int8 `lm_head`). Exact MTP speculative decoding (`--mtp`)
amortizes the 2.72 GB full-head weight read across `T = 1..8` verified tokens at flat
dense tensor-core cost.

## Landed Optimization History (Qwen4-35B-A3B, RTX 3090)

| move | measured gain | exactness | status |
|---|---:|---|---|
| Norms + router + hyper + MoE accum + split-K | 59.1 -> 71.9 tok/s (13.92 ms) | bit-identical / fp32 assoc | landed |
| QSA prefix-mask fast path (<2048 ctx) | -1.34 ms (13.51 -> 12.17 ms) | exact below 2048 | landed (`patch_qsa`) |
| Residual `hc_inject` broadcast | -0.14 ms | bit-identical | landed (`patch_inject`) |
| Dense int8 decode GEMV (+1.92 GB) | -2.60 ms (12.23 -> 9.63 ms) | lossy: KL 0.0087, top-1 97.0% (post layer-0 fix) | landed (`--dense-int8` default) |
| Bit-plane routed experts `(a, u)` `mma.b1` | -0.96 ms (9.67 -> 8.71 ms) | matches int oracle (9e-8); prefill 2451 tok/s | landed (`stcquant/bitplane.py`) |
| Fused GDN decode (stacked int8 + conv/gate + in-place fla) | -0.65 ms (8.69 -> 8.04 ms) | bit-identical (`DecodeFusion.delta_column`) | landed (`patch_gdn`) |
| Split-KV decode attention + output gate | -0.47 ms (8.04 -> 7.57 ms) | fp64 err 2.9e-3 (at bf16 floor) | landed (`patch_attn_decode`) |
| Int8 hyper-connections + fused router + `hc_norm` + shared expert | -0.85 ms (7.57 -> 6.72 ms) | lossy (hyper int8) / exact (router, norm, shared) | landed |
| Layer-0 expert loader regex fix (2026-12-15) | 6.72 -> 6.51 ms; NLL 1.104 -> 0.950 | fixes trunk layer 0 overwrite by `mtp.layers.0` | landed |
| Graph decode cache snapshot/restore fix (2026-12-15) | fixes graph vs eager drift | 41/41 graph == eager tokens | landed |
| `fuse2` exact fusions (`attn_pre`, `expert_quant`, `moe_epilogue`, `hyper_split`) | -0.62 ms GPU busy (1340 -> 989 launches) | bit-identical (48/48 steps) | landed (`FUSE_*=1` default) |
| Cell-probed `lm_head` (`LMHEAD_CELLS=4096:384:128`) | -0.52 ms (6.06 -> 5.54 ms) | lossy greedy-only (99.44% top-1, chat QA 7/8) | landed (opt-in env var) |
| Pillar 3 exact fusions (`inject_norm`, `moe_2stream`, `gdn_count`) | -0.16 ms full / -0.33 ms cells (989 -> 923 launches) | bit-identical (48/48 eager, 49/49 graph) | landed (`FUSE_*=1` default) |
| **Exact MTP speculative runner (`stcquant/qwen4_runtime/mtp.py`, `--mtp`)** | **165 -> 268..445 tok/s chat, 622..678 tok/s `bench_512`** | **exact full int8 `lm_head` verify (chat QA 7/8, 128/128 parity vs `k=0`)** | **landed (`--mtp` CLI)** |

## Landed Exact MTP Speculative Architecture (`stcquant/qwen4_runtime/mtp.py`)

Formalized in `STCQuant/TensorVerify.lean` and `STCQuant/ParetoWall.lean` (**931 verified
theorems**, zero `sorry`s, `./scripts/verify_lean.sh` passing):

1. **Cell-probed MTP draft (`0.335 to 0.364 ms/draft`, zero extra `lm_head` VRAM):**
   - Permutes `model.lm_head._q8` into 4,096 Voronoi cells (`cap=128`) in place; MTP draft
     probes 384 cells (5.5% of rows), while target verify runs exact full-head BF16-TC GEMM
     on the same 0.51 GB weight buffer and maps `perm[argmax_perm]` back to the original token ID.
   - `STCQuant.MTPSpec.greedy_exact_any_draft` guarantees exact target greedy outputs for any
     draft head. Live speedup over full-head MTP drafting: +21% to +56% (`445 vs 341 tok/s`
     math, `429 vs 355 tok/s` code, `622 vs 399 tok/s` `bench_512`).

2. **Flat-cost multi-token verify kernels (`T = 1..8`, CUDA-graph captured, distinct HBM buffers):**
   - `patches/dense_int8_tc_gemm.cu` (`benchmarks/results/dense_tc_verify_qwen4.json`): exact
     `int8 -> bf16` `mma.m16n8k16` (`TensorVerify.sym_int8_exact_bf16`). All 80 dense projections
     (1.283 GB): `T=1: 1.963 ms -> T=5: 1.927 ms -> T=8: 1.921 ms`. Full `lm_head` (509 MB):
     `T=1: 0.696 ms -> T=5: 0.712 ms -> T=8: 0.775 ms`.
   - `patches/hyper_tc_multi.cu` (`benchmarks/results/verify_kernels_multi_qwen4.json`): grid
     split-K (`SK=16`) `hc_prep` + fused `hc_up_mixed` across all 80 modules (345 MB). Bit-identical
     to `Scout` `T=1`: `T=1: 1.163 ms -> T=5: 1.260 ms -> T=8: 1.268 ms` (faster at `T=8` than
     deployed scalar `Scout` at `T=1`, `1.294 ms`).
   - `patches/gdn_verify_multi.cu` (`benchmarks/results/verify_kernels_multi_qwen4.json`):
     deferred-commit register-resident GDN (`BV=32`) + causal conv (`ParetoWall.delta_deferred_commit_exact`,
     `conv_deferred_commit_exact`). Holds committed 63 MB state one cycle behind, replays `r_prev`
     accepted tokens in registers to commit, and rolls forward `T` speculative steps with zero
     63 MB snapshot VRAM and zero rollback copies (`rel_l2 = 0.0`, state err `2.98e-8`; 30 layers
     full conv+bv32+norm: `T=1: 0.470 ms -> T=5: 0.617 ms`).
   - `patches/attn_verify_multi.cu` (`benchmarks/results/verify_attn_shared_qwen4.json`):
     maskless causal multi-query split-KV verify (`ParetoWall.causal_split_attention_exact`).
     Bit-identical `Q, K, V, O` to sequential `T=1`; 10 layers at ctx 512: `T=1: 0.343 ms -> T=4: 0.341 ms -> T=8: 0.519 ms`.
   - `patches/shared_tc_multi.cu` + fixed `patches/fuse2_moe_epilogue.cu` (`benchmarks/results/verify_attn_shared_qwen4.json`):
     fused `gate+up+silu` TC + pure TC `down` across 40 shared experts (`T=1: 0.437 ms -> T=8: 0.456 ms`,
     `rel_l2 = 1.5e-5`), multi-token `hc_inject_norm`, and bit-identical `T >= 1` MoE epilogue.

3. **Continuous-dual Dinkelbach stopping (`ParetoWall.lean`, zero tuned depth heuristics):**
   - Replaces fixed integer $k$ or heuristic $\tau$ with one continuous shadow price
     $\lambda^* \in \mathbb{R}_{>0}$ (`popPhi_convex`, `pareto_rate_unique`, `budget_dual_optimal`,
     `pareto_depth_exact`, `depth_unprofitable_of_cost`), bounded cleanly by the `mma.m16n8k16`
     hardware width $N = 8$ ($K_{\max} = 7$).
   - Online conditional calibration $\hat{\alpha} = \min(1, (\text{acc} + 1)/(\sum p_{\text{local}} + 1))$
     corrects the proved local-softmax upward bias (`ParetoWall.local_pmax_ge_global_pmax`),
     matching or beating the per-prompt oracle fixed $k$ across math (`445.0 tok/s`), code
     (`429.0 tok/s`), science (`267.7 tok/s`), and `bench_512` (`622.0 to 678.3 tok/s`).

4. **Tested & rejected follow-ups (recorded in `docs/DEAD_ENDS.md`):**
   - Dead End #43: 2-branch mid-confidence tree verification (`dE/dC = 0.27 < 0.353 tok/ms`).
   - Dead End #44: 4-block MoE epilogue+norm, 82-block `hc_prep`, transposed `WU`, 32/64-block router.
   - Dead End #45: uniform rotated int4 (RHT-128, RTN) on hyper-connection weights (KL 3.95x int8).
   - Dead End #46: unique-expert CTA grouping (`patches/stc2_bitplane_grouped.cu`): bit-identical
     but slower at `T = 1..7` due to hot-expert CTA stragglers vs L2-cached uniform `stc2_bitplane_u`.
   - Dead End #47: `hyper_tc_multi` (`SK=16`) and maskless `attn_verify_multi`: slower at `T=1`
     (`+0.147` and `+0.038` ms/tok); kept opt-in and active only for `T=2..8` in `mtp.py`.
   - Dead End #48: calibrated 5.125-bit dense `GPTQ+RHT int5` and 3-level `mixalloc_4_6_8`:
     data-free `int6rot_rtn` (6.125 bpw) beats calibrated `gptq5rot` under domain shift; keep
     `int8` dense weights for `--mtp` speed.

## Vision (`--vision --mtp`) Status (fixed 2026-12-16)

- **Root cause (measured):** `Qwen4MoeVisionRotaryEmbedding.inv_freq` and `original_inv_freq`
  were materialized from meta as uninitialized buffers (observed all zeros), so the vision tower
  had no 2D RoPE. RGBA handling and the chat template were not the cause.
- **Fix:** `stcquant/qwen4_runtime/loader.py` recomputes both vision RoPE buffers from config during
  meta buffer recovery. `stcquant/qwen4_runtime/session.py` also composites RGBA over white and uses
  `processor.apply_chat_template(..., tokenize=True, add_generation_prompt=True, return_dict=True,
  return_tensors='pt', enable_thinking=False)`.
- **Measured** (`benchmarks/results/qwen4_vision_mtp.json`): both `paper/social/01_pareto.png` and
  `site/assets/pareto-light.png` are read correctly at `T=1` and `--mtp`; `--mtp` 324.5 tok/s
  (paper, 1437 prompt tokens) and 479.5 tok/s (light, 1603 prompt tokens); `T=1` eager fallback
  4.4 to 4.7 s generation (graph capture still fails in `compute_3d_position_ids` at `cache_length > 0`).

## DeepSeek-V4.1-Flash-1214 Inspection, Boundary, and Staged Breakthrough Plan

### Host, Artifacts, and Commit Policy
- **Host:** `fernix` (local workspace `/home/fer/Documents/OhRats-Technologies/stcquant`).
  Hardware measured via `nvidia-smi` and `free -h`: NVIDIA GeForce RTX 3090 (24,576 MiB VRAM,
  ~850 GB/s sustained / 936 GB/s peak HBM), **PCIe Gen 3 x16** (~12 GB/s practical H2D),
  **62 GiB host RAM** (~47 GiB available). Shards live on `/home`, a SATA SSD (WD Blue SA510,
  measured ~469 MB/s effective expert reads), not NVMe.
- **Target artifact (full quality):** `dsv41_local/stc2-2.19` (48 shards, **217.66 GB** payload;
  2.1875 bpw STC2 routed experts + engram tables; dense weights stored as native FP8 E4M3 with
  E8M0 scales and BF16 `head.weight`).
- **Secondary full-expert tier (if PCIe/NVMe miss wall blocks 50+ tok/s on `stc2-2.19`):**
  `dsv41_local/stc-1.0` (46 core shards, 85.16 GB, plus 54.08 GB shared engram shards 47/48 =
  139.24 GB total; routed expert table ~70 GB vs 152.88 GB repacked for `stc2-2.19`).
- **Excluded artifact (quality dead end for general use):**
  `~/models/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp/stc-6gb` (44 shards, 5.79 GB payload,
  pruned student keeping only `K = 11 / 384` experts/layer, MTP and vision dropped, uses
  `gibbs-rANS` instead of bit-plane `mma.b1`). Measured in
  `~/models/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp/ref/calibration/calib_summary.json`
  (65,536 calibration tokens across prose/code/math) and `stc-6gb/manifest.json`:
  - Full model routing concentration across 40 layers: **50% of routing mass** requires
    2,064 experts (**20.06 GB** repacked, median 50/layer, min 28, max 88); **90% of routing
    mass** requires 8,209 experts (**79.79 GB** repacked, median 204/layer, min 183, max 253).
  - `6gb-exp` (`K = 11`) captures only **21.30% mean routing mass** (min 6.83%, max 34.00%),
    discarding 78.7% of routing activations. Do not use `6gb-exp` as the full-quality target.
- **Commit policy:** Leave all changes uncommitted unless the user explicitly asks to commit.

### Architecture Facts (Verified from `dsv41_local/_deepseek_inf/model.py` and Shard Headers)
- **Backbone:** 40 layers, `dim = 5120`, 384 routed experts (6 active), `moe_inter_dim = 2304`,
  64 attention heads, `num_key_value_heads = 1`, `head_dim = 512`, `q_lora_rank = 1280`,
  `o_groups = 8`, `o_lora_rank = 1024`, `vocab_size = 129280`, engram at layers 1 and 14.
- **Attention projections (no DeepSeek-V3 `kv_b_proj` / `W_UK` / `W_UV`):**
  `attn.wq_a`, `attn.wq_b`, `attn.wkv` (already outputs a single 512-dim latent consumed
  directly by `sparse_attn`), `attn.wo_a` (`[8192, 4096]` block-diagonal over 8 groups),
  `attn.wo_b` (`[5120, 8192]`), plus `compressor.wkv`/`wgate` (4 layers) and
  `indexer.wq_b`/`wk`/`weights_proj` (8 layers). MLA absorption is already structural.
- **Native DSpark MTP (`dsv41_local/_deepseek_inf/model.py` lines 1034 to 1285):**
  `num_nextn_predict_layers = 3` (`mtp.0`, `mtp.1`, `mtp.2`), `dspark_block_size = 5`,
  `dspark_target_layer_ids = (37, 38, 39)`, 128 routed experts per MTP layer (3 active),
  `dspark_markov_rank = 256` (`DSparkMarkovHead`: 66.2 MB BF16 `embed` + 66.2 MB BF16 `head`),
  plus `DSparkConfidenceHead` (FP32 linear).
  - **Parallel block-5 draft semantics (differs from Qwen4 sequential MTP):**
    `DSparkBlock.forward_embed` takes 1 verified token `input_ids` + concatenated mean-mixed
    hidden states from target layers `[37, 38, 39]` and builds a **5-token block**
    `[input_ids, noise, noise, noise, noise]`. All 3 `mtp` layers execute **once in parallel**
    over those 5 tokens (4.429 GB stored total, **0.8005 GB active per 3-stage pass** = 0.94 ms
    weights-only HBM floor at 850 GB/s, or ~0.19 ms/draft token). `forward_head` then runs the
    shared `head` (`lm_head`) on the 5 positions, adds `markov_head` bias sequentially for
    `i = 0..4` to emit 5 draft tokens `output_ids[:, 1..5]`, and computes per-position
    `confidence` scores. Verification feeds `T = 6` tokens (1 current + 5 drafted) into the
    40-layer trunk in one pass.

### Storage vs Runtime Active-Byte Accounting (`dsv41_local/stc2-2.19`)
**Included:** dense MLA core, routed STC2 experts (6/384 x 40), shared experts, full `lm_head`,
engram active (`wkv` projections + 24 packed rows/layer), router, hyper-connections, compressor,
indexer, norms, and embed row.
**Excluded:** KV cache reads/writes, activation traffic, kernel launch overhead, vision tower,
and MTP draft pass (`0.8005 GB/pass` reported separately above). Floor is weights-only, not
an end-to-end runtime prediction.

| component | stored bytes/tok | stored GB/tok | ms @850 GB/s | current BF16 runner GB/tok |
|---|---:|---:|---:|---:|
| MLA core (`wq_a`, `wq_b`, `wkv`+norm, `wo_a`, `wo_b`) | 5,069,721,600 | 5.070 | 5.964 | ~10.25 |
| Routed STC2 experts (6/384 x 40; repacked +2.9% = 2.389 GB) | 2,322,437,760 | 2.322 | 2.732 | 2.389 (LRU) |
| Shared experts (40 layers) | 1,416,960,000 | 1.417 | 1.667 | ~2.83 |
| `lm_head` (BF16, full 129,280 vocab) | 1,323,827,200 | 1.324 | 1.557 | 1.324 |
| Engram active (`wkv` + 24 rows/layer) | 315,047,200 | 0.315 | 0.371 | ~0.63 |
| Router (BF16, 40 layers) | 157,409,280 | 0.157 | 0.185 | 0.157 |
| Hyper-connections (FP32, 40 layers) | 157,295,040 | 0.157 | 0.185 | 0.157 |
| Compressor + indexer (4 + 8 layers) | 81,835,008 | 0.082 | 0.096 | ~0.08 |
| Norms + embed row | 839,680 | 0.001 | 0.001 | 0.001 |
| **Total (weights-only)** | **10,845,372,768** | **10.845** | **12.759** | **~17.68 (20.8 ms floor)** |

- **Current baseline status:** `scripts/run_dsv41_stc2_swar.py` already runs bit-plane `mma.b1`
  routed experts with `--expert-cache-gb` / `--ram-cache-gb`, but dequantizes dense FP8 to BF16
  (16.68 GB VRAM trunk, leaving only ~5 GB for VRAM experts) and disables DSpark
  (`dspark_block_size = 0`). The previously cited `1.51 tok/s` (662 ms/tok) has no raw JSON in
  `benchmarks/results/` and must be re-measured in Phase 1 below.
- **Physical speed ceiling on `fernix`:** Even 100% HBM-resident, batch-1 stored floor is
  78.4 tok/s (12.76 ms); with DSpark block-5 (`T=6`), HBM-resident ceiling is ~250 to 300 tok/s.
  With 24 GB VRAM + 62 GiB RAM + PCIe 3.0 x16 (~12 GB/s), `stc2-2.19` is bounded by PCIe/NVMe
  miss traffic to ~15 to 40 tok/s unless routed expert bytes drop (Phase 4 `stc-1.0`).

### Staged Experimental Plan (Ordered Execution + Pass/Fail Branches)

#### Phase 0: Close Out Qwen4 Vision (`--vision --mtp` Accuracy Bug)
- **Goal:** Fix the chart-misreading bug affecting both `T=1` and `--mtp` on RGBA PNGs so Qwen4
  is 100% complete (text + vision + `--mtp`), and save a raw JSON to `benchmarks/results/qwen4_vision_mtp.json`.
- **Repro command:**
  `PYTHONPATH=. .venv-exl3/bin/python scripts/run_qwen4_stc2_local.py --vision --image paper/social/01_pareto.png --mtp --prompt "Read the title, axes, and curves of this plot." --max-new-tokens 128`
- **Tests in order:**
  1. Composite RGBA images onto white RGB (`Image.alpha_composite`) before passing to processor.
  2. Replace legacy `proc(text=[...], images=[...])` in `stcquant/qwen4_runtime/session.py` with
     `proc.apply_chat_template(..., tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt', enable_thinking=False)`.
  3. **If still misreading:** compare `model.model.get_image_features` against unpatched HF BF16
     and check `loader.py` `visual LayerNorm params cast to bf16: 110` and `patch_norms`/`patch_dense_int8`
     exclusion of `visual` submodules.
- **Pass:** Accurate chart reading on `paper/social/01_pareto.png` and `site/assets/pareto-light.png`
  with `--mtp` at 250+ tok/s -> proceed to Phase 1.

#### Phase 1: Establish Canonical DSV41 Baseline + Miss/Latency Profile
- **Goal:** Measure exact baseline tok/s, VRAM/RAM/NVMe expert hit rates, and per-stage ms/tok
  (dense vs routed vs PCIe H2D vs NVMe `pread` vs engram) on `dsv41_local/stc2-2.19`.
- **Command:** Run `scripts/run_dsv41_stc2_swar.py --local-dir dsv41_local --bench` (and save a
  structured breakdown to `benchmarks/results/dsv41_baseline_profile.json` with `DSV_TRACE=1`).
- **Expected finding:** Dense BF16 occupies 16.68 GB VRAM -> VRAM arena ~5 GB (~500 experts) ->
  ~75% VRAM miss rate -> PCIe + NVMe stalls dominate (>80% of step time).

#### Phase 2: 1-Byte Dense Trunk + VRAM Arena Reclamation (Large Gain: +8.2 GB VRAM, -50% Dense HBM)
- **Hypothesis:** Keeping dense projections (`attn.wq_a/wq_b/wkv/wo_a/wo_b`, `shared_experts`,
  `engram.wkv`, `head`) at 1 byte/weight shrinks resident trunk from 16.68 GB to ~8.5 GB,
  expanding the VRAM expert arena to ~13 GB (~1,300 hot experts, ~40% hit rate) + ~45 GB pinned
  RAM (~4,500 warm experts, ~75% combined hit rate) while halving dense HBM traffic.
- **Step 2a (Cheapest gate first):** Decide between (i) **native FP8 E4M3 -> BF16 in registers**
  (zero quality loss vs checkpoint, directly uses stored E8M0 block scales) vs (ii) **FP8 ->
  per-row int8** (reuses `patches/dense_int8_gemv.cu` and `patches/dense_int8_tc_gemm.cu`
  verbatim, requires KL/top-1 oracle gate against BF16 reference). Prefer native FP8 register
  conversion if E8M0 block-128 scaling fits cleanly in `dense_int8_tc_gemm.cu`'s `k`-loop;
  otherwise run the FP8->int8 oracle first.
- **Step 2b:** Wire 1-byte dense GEMV/TC (`T=1..8`) + `fuse2_expert_quant` + 6-expert
  `fuse2_moe_epilogue` (with `swiglu_limit=10`) + 2-stream shared-expert overlap.
- **Pass:** Resident trunk <= 9.5 GB, VRAM arena >= 12 GB, exact/gated quality, decode >= 8 to
  15 tok/s on `stc2-2.19` -> proceed to Phase 3.
- **Fail (if FP8->int8 fails KL gate):** Use native FP8 E4M3 -> BF16 kernel (exact to stored
  checkpoint) and log FP8->int8 as a dead end.

#### Phase 3: Native DSpark Block-5 Speculative Decode + Overlapped PCIe Prefetch (Large Gain: 3x to 4x)
- **Hypothesis:** Enabling `dspark_block_size = 5` (`mtp.0/1/2`) drafts 5 tokens in 1 parallel
  pass (~1 ms HBM floor; optionally apply `LMHEAD_CELLS` on `head.weight` inside `forward_head`
  while keeping exact full `head.weight` for trunk verify). Verifying `T = 6` tokens in one
  trunk pass amortizes BOTH the 8.5 GB dense HBM read (flat via `mma.m16n8k16`, $N = 8 \ge 6$)
  AND every PCIe/NVMe expert miss across all tokens in the 6-token block that share an expert.
- **Step 3a (Offline DSpark acceptance oracle first):** Before writing verify kernels, measure
  DSpark block-5 acceptance rate (expected accepted tokens per cycle out of 5) and 6-token
  unique-expert sharing ratio on `dsv41_local/stc2-2.19` (save to
  `benchmarks/results/dsv41_dspark_oracle.json`).
- **Step 3b:** Wire `T = 1..6` trunk verify (flat 1-byte TC dense + multi-token `sparse_attn` +
  exact rollback on KV/engram) + dedicated `cudaMemcpyAsync` stream prefetching layer `l+1`
  expert misses during layer `l` compute + continuous-dual Dinkelbach confidence gate
  (`STCQuant/ParetoWall.lean`, zero heuristic threshold).
- **Pass:** `stc2-2.19` reaches **15 to 40 tok/s** with exact greedy parity vs `T=1` verify.
- **Fail (if DSpark acceptance < 1.5 tok/cycle):** Check `DSparkMarkovHead` bias ordering and
  `target_layer_ids = (37, 38, 39)` pre-attention tap (`model.py` line 1267); if still low,
  log in `docs/DEAD_ENDS.md`.

#### Phase 4: Crossing 50+ tok/s on `fernix` (Branch Triggered Only If Phase 3 Hits PCIe/NVMe Wall)
- **Condition:** If Phase 3 profile shows >50% of verify cycle time is still PCIe 3.0 x16 / NVMe
  expert miss traffic on `stc2-2.19` (152.88 GB routed table).
- **Experiment:** Test `dsv41_local/stc-1.0` (~70 GB routed table -> ~100% of the 90%-mass
  8,209-expert working set fits in 13 GB VRAM + 45 GB pinned RAM with near-zero NVMe reads)
  on a held-out quality + chat QA gate against `stc2-2.19`.
- **Pass:** Quality meets threshold and eliminates NVMe stalls -> wire `stc-1.0` bit-plane
  decoder into Phase 3 runtime to push toward 50 to 100+ tok/s on `fernix`.
- **Fail:** `stc-1.0` fails quality gate -> log as dead end; conclude that full-quality
  `stc2-2.19` on `fernix` is physically bounded by PCIe 3.0 x16 + 24 GB VRAM (requires 96+ GB
  VRAM / unified memory for 100+ tok/s).

### Phase Outcomes (measured 2026-12-16, `fernix`, RTX 3090, uncommitted)

| phase | result | verdict | evidence |
|---|---|---|---|
| 0 Qwen4 vision | charts read correctly at `T=1` and `--mtp` (324.5 / 479.5 tok/s) | pass | `qwen4_vision_mtp.json` |
| 1 baseline | 1.34 tok/s (744 ms/tok), 512 prefill + 128 decode, 4 GB arena, `--no-vision`; short decode profile 37% VRAM hits, 36 disk-miss experts/tok | done | `dsv41_baseline_profile.json`, `dsv41_baseline_decode_profile.json` |
| 2 FP8 dense + int8 head | trunk ~9.3 GB, arena 12.2 GB (1225 slots), 42 GB RAM tier: pass. Decode 1.32 tok/s (755 ms/tok; prefetch 376 ms + repack 143 ms per token): fail vs 8 to 15 | storage pass, speed fail | `dsv41_phase2_warm_profile.json` |
| 2 quality | KL(BF16 ref \|\| FP8) 0.029 token-weighted, top-1 97.4% over 491 tokens; unchanged with an FP32-logit BF16 head (0.059 / 0.037 / 0.002 per text), so the int8 head is not the source; weights are identical (E4M3 x E8M0 is exact in BF16), deviation is FP8-kernel vs BF16-GEMM numerics, likely amplified by top-k routing flips (unverified) | gated, not exact | `dsv41_phase2_quality.json`, `dsv41_phase2_quality_bf16head.json` |
| 3 DSpark oracle | 3.96 / 3.50 / 2.12 tokens per block-5 cycle (math / code / prose); 6-token windows route 1.56 to 1.85x one token's experts | acceptance pass | `dsv41_dspark_oracle.json` |
| 3 live spec decode | 1.10 / 0.70 / 0.65 tok/s vs warm `T=1` 1.19 / 0.82 / 1.05; parity 44 / 54 / 53 tokens then divergence at low-margin positions (teacher-forced 119/120 agreement, margins 0.0 to 0.18) | speed fail, exact parity fail | `dsv41_dspark_spec_e2e.json`, `dsv41_dspark_verify_parity.json`, Dead End #49 |
| 4 `stc-1.0` | NLL 5.63 / 2.77 / 3.08 vs 2.06 / 0.41 / 0.77; top-1 23 to 47%; decode correct (dense NMSE 0.033 vs FP8, experts NMSE 0.42 vs STC2); existing runner 0.33 tok/s | quality fail | `dsv41_stc1_quality.json`, `dsv41_stc1_decode_check.json`, `dsv41_stc1_format_audit.json`, Dead End #50 |

Conclusion: on this host, full-quality DeepSeek-V4.1 `stc2-2.19` decode is bounded by routed
expert bytes read from the SATA SSD (0.7 to 0.9 GB per token on chat prompts at ~0.47 GB/s),
not by dense HBM, trunk size or verify width. `stc-1.0` does not offer a quality-preserving
smaller table. Next levers, each a new experiment: an NVMe or RAM-resident expert tier (would
change the bound), or a routed-expert code between 1.125 and 2.19 bpw gated on the KL texts above.

New code (all uncommitted): `scripts/dsv41_phase_eval.py` (quality, oracle, spec, parity modes),
`stcquant/dsv41_verify.py` (deferred-commit `T`-token verify), `scripts/run_dsv41_stc2_swar.py`
(`dspark=True` loads `mtp.*` stages and serves their experts from the same arena),
`scripts/dsv41_stc1_quality.py`, `scripts/dsv41_stc1_decode_check.py`. `STCQuant/DSparkBlockVerify.lean`
is imported in `STCQuant.lean`; `lake build STCQuant` and `./scripts/verify_lean.sh` pass (960 theorems).

## Guardrails and Runtime Structure

- Modular Qwen4 runtime lives in `stcquant/qwen4_runtime/` (`state.py`, `experts.py`, `engram.py`,
  `patches_core.py`, `patches_dense.py`, `loader.py`, `session.py`, `mtp.py`).
  `scripts/run_qwen4_stc2_local.py` is a thin CLI and backward-compatible proxy preserving all
  benchmark imports.
- Check `docs/DEAD_ENDS.md` (master index for `docs/dead_ends/*.md`, entries #1 to #65) before any new sweep.
- Use `.agents/skills/handoff/SKILL.md` whenever updating handoffs or switching agents.
- Answer checks for Qwen4 must use `Qwen4ChatEncoder` (`Qwen/Qwen4-35B-A3B`, trust_remote_code):
  system turn "Reasoning effort is set to off.", `<|im_start|>assistant\n<think></think>`,
  stop ids 248044, 248046, `<|im_end|>`. Target: 7/8 (moons question is a knowledge-date miss on bf16).
  Verified 7/8 on `bf16`, `int8`, and `mtp` (`benchmarks/bench_chat_qa.py`).
- One GPU job at a time. Run `lake build STCQuant` and `./scripts/verify_lean.sh` after any Lean edit.

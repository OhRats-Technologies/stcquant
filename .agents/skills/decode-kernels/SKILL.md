---
name: decode-kernels
description: Fuse, replace or speed up GPU decode kernels in the Qwen4 or DeepSeek STC2 runners. Use before writing a CUDA or Triton kernel, changing a decode patch in scripts/run_qwen4_stc2_local.py, or claiming a decode speedup.
---

# Decode kernels

## Choose the target

1. Profile first: `DECODE_PROFILE=out.json ... run_qwen4_stc2_local.py --bench --no-vision`
   dumps GPU time and launch counts per kernel. Rank by ms per token, not by count.
2. Classify each item before acting:
   - Bandwidth bound: large weight reads near the roof. lm_head reaches
     859 GB/s against 936 peak. Rescheduling such a kernel does not help;
     only fewer bytes do.
   - Launch or latency bound: 1 to 2 MB GEMVs, norms and elementwise glue
     at 1 to 6 us each. Fuse launches.
   - Arithmetic bound: rare at batch 1. Tensor-core peaks matter only when
     a weight read serves several tokens (prefill, multi-token decode).
3. State the expected gain and its class before writing code:
   - large: at least 0.5 ms/token;
   - medium: 0.2 to 0.5 ms;
   - small: below 0.2 ms.
   Keep small exact wins. Revert any change that measures slower, even if exact.

4. Write new kernels for a token count T from 1 to 5, not only T = 1. MTP
   verify needs the same kernels with several rows; a T = 1 kernel gets
   written twice.
5. Norm prologues recompute per block. Folding a norm into a GEMV prologue
   lost time twice (hc_norm, first version; the GDN gated norm, DEAD_ENDS 40)
   because every block redid all group reductions. Compute the reductions once
   (in one pass, or in a tiny launch) or prove each block needs only its own
   group.

## Prove, then mirror

- Write the algebraic invariant a fusion relies on in Lean
  (`STCQuant/DecodeFusion.lean`):
  - stacked rows are independent;
  - the split-softmax merge holds for any shifts;
  - the delta-rule columns separate, so state may be updated in place.
  Floating-point bit equality is not a Lean claim; test it.
- Mirror the reference's rounding points: where it rounds to bf16, its fp32
  accumulation order, and its intrinsics. Check how the reference library was
  built. causal-conv1d uses `--use_fast_math` (`__expf`, `__fdividef`). fla's
  in-kernel softplus uses approximate `ex2`/`lg2`, so compute gates outside it.
- In-place state updates need each program to own a disjoint tile.
- Triton paths can be replaced by CUDA bit for bit if you mirror the PTX they
  emit (`ex2.approx`, `div.full`, `div.approx`). Read the generated PTX
  instead of guessing.

## Verify

- Compare each stage bitwise in isolation, then sweep random inputs. A
  1-in-200k bf16 boundary difference never shows on one input.
- If end-to-end mismatches are sporadic, first run each path N times on fixed
  inputs. This separates nondeterminism from a formula difference before you
  hunt for races.
- When bit equality is impossible (a changed reduction order), compare both
  paths against an fp64 oracle. Report the distance from the reference's own
  error floor, not just fused-versus-reference.
- CUDA graphs: no host data in the step. Persistent buffers per module. Device
  counters must reset themselves (the last-block pattern).
- Lossy changes go through `benchmarks/bench_dense_int8_oracle.py`:
  - set `INT8_SELECT`, `DENSE_CODE` and `ORACLE_TAG`;
  - compare only against a reference from the same code state;
  - then run chat QA (`benchmarks/bench_chat_qa.py int8`, 8 of 8).
- Benchmark one job at a time with `--bench --no-vision`. Report ms/token
  before and after, and add a row to `docs/INFERENCE_HANDOFF.md`.

## Traps

- Loader regexes must be anchored to the trunk prefix. An unanchored
  `layers\.(\d+)\.mlp\.experts` matched `mtp.layers.0.*` and silently replaced
  trunk layer 0's experts. Every quality number then compared one broken model
  against itself, and chat QA still looked fine. After a loader change, check
  that each module got exactly one source tensor, and delete derived caches
  (`~/.cache/qwen4_abh`) built from the old mapping.

- `pgrep -f name` inside a watcher loop matches the watcher's own command
  line and never exits. Wait on a PID instead.
- Tensor-core microbenchmarks need warm clocks and at least 8 independent MMA
  chains per warp. Cold, few-chain runs under-read int8 by 4x.
- CUDA-graph warmup and capture execute the step and mutate stateful caches. Snapshot
  and restore cache tensors around capture, and check graph decode against eager
  decode token for token, not just its speed.
- A failed multi-step edit script may write nothing. Check the file before
  timing, or you benchmark the old code.

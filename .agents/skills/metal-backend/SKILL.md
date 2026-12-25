---
name: metal-backend
description: Work on Water's Metal target or its backend interface (water/targets/, kernels/metal_host.mm, water/metal/decoder.py, water/metal_muse*.py). Use for Apple GPU kernels, Metal parity or speed debugging, load-time kernel fusion, adding another target such as ROCm, or running or serving Water models on a Mac, Muse Glimmer included.
---

# Metal backend and multi-target work

Read [the Metal notes](../../../docs/notes/metal.md) first: it has the current status and next steps.

## Running and committing on a Mac

- `water/` (Python) and `lean/Water/` (Lean) are one folder on a case-insensitive disk. Set `PYTHONPATH=.`.
- `git status` then shows new Python files as `Water/...`. Linux needs `water/...`, so stage a new file with
  `git update-index --add --cacheinfo 100644,$(git hash-object -w water/x.py),water/x.py` and confirm that
  `git diff --cached --name-only | grep '^Water/'` lists only Lean files.
- `water/codecs/trellis2d.py` imports `cuda.bindings` at the top and does not load on a Mac. Use `water/codecs/cpu_reference.py`.

## Rules

1. Share only what is true of the packed bytes (`water/codecs/emit.py`). Loops, tile shapes, matrix instructions and
   launch shapes belong to a target. Do not hide them behind a common primitive.
2. After any codegen change run `tests/test_targets.py`. A changed hash means the CUDA kernels changed.
3. Packs are never re-encoded for a target. The trellis chain runs in `LANE_LAYOUT` order; Apple's 32-wide SIMD
   groups read it as is, and `quad_sum` joins the four lanes that share a row.
4. Set a tolerance before the first run. If a check fails, find the cause; do not move the tolerance.
5. Launch shapes come from `bench_metal.py --tune`, never from constants.
6. Keep GEMV and RHT split into input stage, core and output stage. A fusion is kept only if the whole decode step
   gets faster by more than the noise. Dead end 82 is a fusion with equal outputs that was slower on CUDA.

## Host ABI traps

- `MetalGraph` binds buffers at slots 0..n-1 and packs **all** scalars into one struct at slot n. Metal ignores a missing
  or shifted argument and the kernel reads zeros, which caused two bugs. `MetalBackend.check_bindings` now rejects a
  launch whose slot count or scalar bytes differ from the kernel's. Use `packed_uint3`: a `uint3` is 16 bytes.
- The matrix units (`matmul2d`) need Metal language 4.0, which the host sets, and half or BF16 operands: float32 ones run
  at less than half the speed.
- Write butterflies and other fixed register work with named vectors. A loop over a small array can stay in memory; this
  made the RHT twice as slow.
- Launches in a graph run concurrently unless `wait=True`. A missing `wait` is a race, not an error.
- Pipelines must be 32 wide; `MetalBackend.kernel` rejects others.

## Register operands

For batches of 16 tokens or more, decode weights straight into the registers of the matrix unit's right operand
(`metal_narrow_synth.py`). It was more than twice as fast as going through threadgroup memory. Rules:

- The register order is undocumented and differs between a transposed and a plain operand. Take indices from `operand_element` and keep
  `check_layout` at load. The probe must also fail on a deliberately wrong order.
- Match the order by renumbering lanes and permuting the RHT output (`OPERAND_COLUMN`), never by changing a pack.
- `matmul2d` rejected products of 4 tokens. Keep sums in float32, operands and caches in half.

## Attention bounds

Keys are read in groups, so every visibility rule needs an upper bound: rows after the batch hold rejected guesses. A shift
by 32 or more wraps on this GPU. Test with extreme values in those rows and a batch that ends just after a group starts.

## Testing prefill

Fill the cache with a wrong value before comparing prefill with one-by-one decoding. Otherwise the entries left by the
reference run make a prefill that writes nothing pass with an error of exactly zero.

## Debugging parity

Go in this order, cheapest first: `test_metal_kernels.py`, then `scan_metal_layers.py` to find the layer, then
`bench_metal.py --parity`. To test a precision suspect, make it float32 and see whether the error moves. Read a greedy
completion too: it can expose a mistake that the reference shares.

For Muse, run `test_metal_kv.py` first, then `test_metal_muse.py`, `test_metal_dflash.py` and `test_metal_muse_session.py`. A greedy
mismatch is not proof of a tie: compare the gap between the two best logits with the measured noise.

## Memory

- Muse with its drafter takes 10.6 of the 11.84 GiB the GPU may use. Never load two models at once: `del` the first, then
  `gc.collect()`. Check `sysctl vm.swapusage` before trusting a time.
- Do not raise `iogpu.wired_limit_mb`; it needs sudo, so suggest it to the user.

## Timing

- A fanless Mac slows down after about 30 s of constant load, to 1.8 times the time per step at 70 s. Rest 20 s or more before
  each run, state the rest, and report sustained speed apart.

- Compare variants with `interleaved_seconds`. Sequential runs drift, and downloads or other sessions share the memory
  bus. Report medians with their spread, on an idle machine.
- Compare with MLX through `scripts/bench/compare_metal_mlx.py`, which alternates the two. At night macOS runs photo analysis and
  indexing on an idle, charging Mac: check `ps -Ao pcpu,comm -r` for `mediaanalysisd` and `mds` first.
- Decode is bandwidth-bound: compare against measured copy bandwidth, not the data sheet.

## Adding a target

Implement `Backend` in `water/targets/<name>.py`, write its kernels around the shared emitters, and test each against
`water/codecs/cpu_reference.py`. ROCm can start from the CUDA sources; its `mma.sync` and `cp.async` assembly needs rewriting.

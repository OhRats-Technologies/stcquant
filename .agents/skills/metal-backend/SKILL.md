---
name: metal-backend
description: Work on Water's Metal target or its backend interface (water/targets/, kernels/metal_host.mm, water/metal_decoder.py). Use for Apple GPU kernels, Metal parity or speed debugging, load-time kernel fusion, adding another target such as ROCm, or running Water on a Mac.
---

# Metal backend and multi-target work

Read [the Metal handoff](../../../docs/METAL.md) first: it has the current status, open bug and next steps.

## Running and committing on a Mac

- `water/` (Python) and `Water/` (Lean) are one folder on a case-insensitive disk. Set `PYTHONCASEOK=1 PYTHONPATH=.`.
- `git status` then shows new Python files as `Water/...`. Linux needs `water/...`, so stage a new file with
  `git update-index --add --cacheinfo 100644,$(git hash-object -w water/x.py),water/x.py` and confirm that
  `git diff --cached --name-only | grep '^Water/'` lists only Lean files.
- `water/trellis2d.py` imports `cuda.bindings` at the top and does not load on a Mac. Use `water/cpu_reference.py`.

## Rules

1. Share only what is true of the packed bytes (`water/codec_emit.py`). Loops, tile shapes, matrix instructions and
   launch shapes belong to a target. Do not hide them behind a common primitive.
2. After any codegen change run `scripts/test_targets.py`. A changed hash means the CUDA kernels changed.
3. Packs are never re-encoded for a target. The trellis chain runs in `LANE_LAYOUT` order; Apple's 32-wide SIMD
   groups read it as is, and `quad_sum` joins the four lanes that share a row.
4. Set a tolerance before the first run. If a check fails, find the cause; do not move the tolerance.
5. Launch shapes come from `bench_metal.py --tune`, never from constants.
6. Keep GEMV and RHT split into input stage, core and output stage. A fusion is kept only if the whole decode step
   gets faster by more than the noise. Dead end 82 is a fusion with equal outputs that was slower on CUDA.

## Host ABI traps

- `MetalGraph` binds buffers at slots 0..n-1 and packs **all** scalars into one struct at slot n. A kernel that reads
  two scalars from two slots gets an unbound second one, silently. This caused the `rmsnorm` `eps` bug.
- Launches in a graph run concurrently unless `wait=True`. A missing `wait` is a race, not an error.
- Pipelines must be 32 wide; `MetalBackend.kernel` rejects others.

## Debugging parity

Go in this order, cheapest first: `test_metal_kernels.py`, then `scan_metal_layers.py` to find the layer, then
`bench_metal.py --parity`. To test a precision suspect, make it float32 and see whether the error moves. Read a greedy
completion too: it can expose a mistake that the reference shares.

## Timing

- Compare variants with `interleaved_seconds`. Sequential runs drift, and downloads or other sessions share the memory
  bus. Report medians with their spread, on an idle machine.
- Decode is bandwidth-bound: compare against measured copy bandwidth, not the data sheet.

## Adding a target

Implement `Backend` in `water/targets/<name>.py`, write its kernels around the shared emitters, and test each against
`water/cpu_reference.py`. ROCm can start from the CUDA sources; its `mma.sync` and `cp.async` assembly needs rewriting.

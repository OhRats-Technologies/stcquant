---
name: parallel-swarm
description: Coordinate parallel subagents for independent Lean 4 proof modules, CUDA/Python edits, oracle analysis, and documentation across non-overlapping files while serializing RTX 3090 GPU benchmarks and coordinating shared build/audit artifacts.
---

# Parallel swarm discipline

Use this workflow when splitting independent tasks across subagents while an active session or lead agent coordinates shared build, GPU, and documentation state.

## 1. Partition by Disjoint Ownership (Zero Write Collisions)
- Assign every subagent an **exclusive set of files or directories** before launch. Never let two subagents edit the same `.lean`, `.cu`, `.py`, or `.md` file in parallel.
- Separate **CPU/proof/analysis work** from **GPU-active work**:
  - **Lean proof subagents:** each owns one or more distinct `STCQuant/<Module>.lean` files. **Never edit `STCQuant.lean` in parallel across subagents**; have one coordinator or final integration step add `import STCQuant.<Module>` and run `lake build STCQuant` plus `./scripts/verify_lean.sh`.
  - **Code/kernel subagents:** each owns a distinct `.cu` kernel or `.py` submodule (e.g., separate files or disjoint `def` blocks/modules) with unit/syntax checks (`nvcc -O3 --dry-run` / `python3 -m py_compile` / `lake env lean STCQuant/<File>.lean`).
  - **Read-only / analysis subagents:** inspect shards, manifests, `benchmarks/results/*.json`, or logs and write only to their designated result/note file.

## 2. Serialize GPU Execution (One RTX 3090 Job at a Time)
- Never run two CUDA/PyTorch GPU workloads concurrently on the RTX 3090 (`fernix` / 24 GB VRAM), because concurrent memory spikes (`17 to 21 GB` VRAM) and SM contention corrupt latency measurements and trigger OOM or stream-capture errors.
- Before starting any GPU job:
  1. Check `nvidia-smi` for active compute processes.
  2. Have subagents **prepare/compile/verify CPU syntax first**, then take an explicit **GPU slot** (one job at a time, waiting on PIDs rather than `pgrep -f` loops).
  3. After a GPU run finishes, write results to a distinct path under `benchmarks/results/<tag>.json` so parallel or subsequent steps never clobber prior measurements.

## 3. Keep the Running Agent Unblocked (Handoff Delta Protocol)
- When a main agent is already executing sequentially, do **not** overwrite its active working files (`mtp.py`, `session.py`, `patches_dense.py`, `docs/INFERENCE_HANDOFF.md`) mid-flight.
- Have subagents write **sidecar artifacts** (e.g., new `STCQuant/<Proof>.lean` files, new `.cu` / `.py` helper modules, or `benchmarks/results/<tag>.json` files) or produce a **ready-to-apply patch / delta summary** for the coordinator to merge at a clean checkpoint.
- Before merging or ending a wave, verify:
  - No `sorry` or non-standard axioms in Lean (`./scripts/verify_lean.sh`).
  - No em dashes (`--` or U+2014), emoji, or U+00B7 in prose, UI, graphics, videos, or code strings.
  - `docs/DEAD_ENDS.md` row counts and range match `docs/dead_ends/*.md` whenever dead ends change.

## 4. When to Use Subagents vs Stay Sequential
- **Spawn subagents** when there are 2 or more independent tasks over disjoint files (e.g., writing DSpark/rollback Lean lemmas in parallel with auditing `dsv41_local` shard/FP8 layout and drafting a standalone CUDA kernel).
- **Stay sequential** when steps depend on an immediate runtime output, touch the same file, or require exclusive GPU timing on the RTX 3090.

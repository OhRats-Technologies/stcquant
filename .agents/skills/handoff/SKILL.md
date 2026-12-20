---
name: handoff
description: Write, update, or audit an engineering or research handoff (such as docs/INFERENCE_HANDOFF.md or docs/README.md) before switching agents, ending a session, or proposing a multi-stage experimental plan. Prevents missing paths, ambiguous targets, unverified numbers, and model-name carryovers.
---

# Handoff discipline

Use this checklist whenever writing or updating a handoff document or closing a session for another agent. Every section below is mandatory; write "N/A" only when genuinely inapplicable, never silently omit.

## 1. Host, Artifact, and Scope
- State the exact **host** (e.g., `ferpc`), GPU, VRAM, host RAM, and PCIe link (from `nvidia-smi` / `free -h`), and whether the workspace is local or remote.
- Name the exact **target artifact** by absolute path, tier name, shard count, and payload size (e.g., a Hub subdir `water-16.5g`, shard count, packed GB).
- Explicitly list **excluded sibling artifacts** (e.g., pruned students vs full checkpoints) so the next agent does not confuse them.
- State **commit policy** explicitly: whether changes are left uncommitted (default per `AGENTS.md`) or expected to be committed.
- For any active or handed-off background run, record the exact PID, log path,
  command, and artifact status (finished JSON, partial JSON, or still running)
  with its last update time. Never cite a partial JSON as a completed result.

## 2. Target Metric and Quality Gate
- Separate **speed target** (decode tok/s or ms/tok, prompt length, decode length, warm vs cold cache, resident vs streamed) from **quality gate** (exact KL/top-1/NLL oracle threshold or chat QA score against a named BF16/int8 reference).
- Never blend targets across different models or tiers (e.g., 24 GB resident Qwen4 vs 218 GB streamed DeepSeek).

## 3. Storage vs Runtime Byte Accounting
- Report **both** stored checkpoint bytes and live runtime VRAM bytes when they differ (e.g., FP8 stored vs BF16 dequantized, or entropy-coded size vs packed rANS bytes).
- For any active-bytes/token roofline table:
  - Explicitly list **included** components (e.g., dense projections, routed experts, shared experts, engram active lookups, router, hyper-connections, norms, `lm_head`).
  - Explicitly list **excluded** components (e.g., KV cache traffic, activations, launch overhead, vision tower, MTP draft pass).
  - State the assumed bandwidth roof (e.g., 850 GB/s sustained vs 936 GB/s peak) and mark the floor as weights-only, not an end-to-end prediction.

## 4. Architecture-Specific Citations (Zero Carryover)
- Never carry over tensor names or morphisms from another model family without checking the actual checkpoint headers and `model.py`.
- Cite exact checkpoint tensor names (e.g., `attn.wq_a`, `attn.wkv`, `attn.wo_a`, `attn.wo_b`) and `model.py` class/method names and line numbers.
- For speculative decoding / MTP, state exact semantics: sequential vs parallel block draft, `block_size`, number of MTP layers, active experts per MTP layer, head/Markov/confidence structure, and how draft outputs map to verify batch `T`.

## 5. Measured vs Projected vs Unverified
- Tag every number with its provenance:
  - **Measured:** include the exact script, CLI flags, host, and `benchmarks/results/*.json` (or log) path.
  - **Projected / roofline:** show the formula and inputs.
  - **Unverified / carried over:** mark explicitly if no JSON/log exists in the repo.
- When referencing dead ends, check that `docs/DEAD_ENDS.md` row counts and range match the headings in `docs/dead_ends/*.md`.

## 6. Staged Experiment Plan with Branching (If Pass / If Fail)
- Order experiments from cheapest falsifiable gate / highest leverage to heaviest implementation.
- For every stage, specify:
  1. **Hypothesis & expected gain** (large >= 0.5 ms, medium 0.2-0.5 ms, small < 0.2 ms, or speedup factor).
  2. **Exact command or test** to run first (oracle / microbenchmark before full runner).
  3. **Pass criterion** -> next stage.
  4. **Fail criterion** -> fallback or dead-end entry to log.

## 7. Open Bugs
- Include: exact symptom, which modes are affected (e.g., both `T=1` and `--mtp`), what has already been ruled out with evidence, the narrowest reproduction command, and ordered root-cause hypotheses to test next.

# Water working agreement

Goal: a small, fast model that preserves specified predictions. Track packed weights,
KV storage, peak memory, held-out quality and end-to-end latency separately. Prefer
the simplest design that meets the caller's constraints. Research aspirations and
physical analogies are hypotheses, never premises or evidence.

## Start here, including after a model switch

1. Read [the short research handoff](docs/README.md) and `git status --short`.
   Preserve existing work, including untracked results and external forks. No
   implied permission to commit, push, install or replace a model.
2. State the decision and what evidence could change it. Check the relevant
   section of [negative results](docs/DEAD_ENDS.md), existing theorems and raw
   results first. Do not repeat a sweep to recover context.
3. For theory, use [predictive-bounds](.agents/skills/predictive-bounds/SKILL.md).
   For implementations and comparisons, use
   [compression-evidence](.agents/skills/compression-evidence/SKILL.md); for GPU decode
   kernels and fusions, also [decode-kernels](.agents/skills/decode-kernels/SKILL.md); for
   parallel subagent execution, use
   [parallel-swarm](.agents/skills/parallel-swarm/SKILL.md);
   before writing or updating any handoff document or switching agents, use
   [handoff](.agents/skills/handoff/SKILL.md).
   Read those files directly if the harness does not discover repository skills.
4. Derive the invariant, obstruction or testable prediction first. Use a small
   counterexample or exact oracle before expensive runs. Reuse proofs by
   substitution. No hidden algorithm constants: prove optimality, quantify over
   them, use an architectural fact or require an explicit caller choice without
   a default. State the tradeoff. Stop when the question is answered.
5. Report what was proved, measured and left open, with paths and actual checks.
   Record a decisive failed assumption in `docs/DEAD_ENDS.md`. Update the short
   handoff only when the decision changes. Do not append session logs here.

## Required checks and safeguards

- Lean 4.36 + Mathlib: `export PATH="$HOME/.elan/bin:$PATH"`. Run
  `lake env lean Water/Name.lean` during development; domain modules live in
  `Water/Allocation/`, `Water/Codec/`, `Water/Routing/` and `Water/KV/`. Export new
  modules from `Water.lean`. Before any Lean or paper commit run `lake build Water`
  and `./scripts/verify_lean.sh` (includes the build, proof-gap scan and
  recursive axiom audit of `Water/**/*.lean`, currently 120 theorems). Zero
  proof placeholders; only `propext`, `Classical.choice`,
  `Quot.sound`. Keep public theorem names visible to the audit script.
  Use the main tree's cache, or share `.lake/packages` in a worktree. Never
  launch a cold worktree Mathlib rebuild.
- GPU: one benchmark at a time. Check `nvidia-smi` for active compute jobs.
  Python for Torch/HF and Qwen4: `.venv-qwen4/bin/python`.
  Use `PYTHONPATH=.`. Run relevant tests, including `scripts/test_water.py` for
  codec, planner or packer changes. Verify exact snapshot and parquet paths with `ls -lL` before
  long runs. Never print or commit `.env` or tokens. Keep `.env` mode 600.
- Account for every byte including scales, alignment, metadata, coefficients
  and protected tokens. Include maintenance, routing, transfers and replay in
  end-to-end timings. Report entropy-coded code lengths and packed byte totals
  separately. Packed rANS `k | coset` tables use 2^16 slots (`k_bits` key);
  packs without `k_bits` are 12-bit and must still decode.
- Write concise, objective English. No em dashes, emoji or U+00B7 in prose,
  UI, graphics, videos or code strings. Separate measurements from guidance.

## Manuscripts

Use [academic-paper](.agents/skills/academic-paper/SKILL.md) for paper work.
`paper/main.tex` is the Water paper. Keep it mathematical:
no proof-assistant, repository or file references. Cite numbered results and
support every displayed claim. Balance additions with cuts. Abstract: problem,
gap, method and at most three contextualized numbers. Describe setup before
results. Use published matched baselines, not internal variants. Keep failed
experiments in `docs/DEAD_ENDS.md`. Conclude with proved, measured and open.

Regenerate empirical claims from `benchmarks/results/*.json`, state relevant
noise, and generate all paper figures from JSON with
`/usr/bin/python3 paper/scripts/generate_figures.py`. After editing `main.tex`,
run `latexmk -pdf -interaction=nonstopmode main.tex` in `paper/`; check page
count, unresolved references and new overfull boxes. Always commit and push
`paper/main.tex` and `paper/main.pdf` together in the same commit when landing
that change.

The previous project, its runtimes, papers and Lean library are at tag
`stcquant-archive`. Use current files and measured artifacts for today's claims.

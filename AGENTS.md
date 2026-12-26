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
3. Load the relevant repository skills before acting (read directly if the harness does not auto-discover them):
   - Informal or ambiguous user requests (intent, scope, confidence): [request-translation](.agents/skills/request-translation/SKILL.md). Load at the start of every session.
   - Theory and bounds: [predictive-bounds](.agents/skills/predictive-bounds/SKILL.md)
   - Benchmarks, codecs, and rate accounting: [compression-evidence](.agents/skills/compression-evidence/SKILL.md)
   - GPU prefill/decode kernels (CUDA/NVRTC, Triton, Trellis2D, wave/roofline): [decode-kernels](.agents/skills/decode-kernels/SKILL.md)
   - Metal backend, multi-target interface, running on a Mac: [metal-backend](.agents/skills/metal-backend/SKILL.md)
   - Generated kernels, their parity and bandwidth checks: [kernel-codegen-and-diagnostics](.agents/skills/kernel-codegen-and-diagnostics/SKILL.md)
   - Fast runners, static buffers, CUDA Graphs, and JIT serving daemon: [cuda-graphs-and-serving](.agents/skills/cuda-graphs-and-serving/SKILL.md)
   - Speculative decoding (DFlash-2, MTP, TREE16, tap/mask/rollback contracts): [speculative-decoding](.agents/skills/speculative-decoding/SKILL.md)
   - Hybrid SSM/GDN, 3D MoE, Hyper-Connections, PLE, and QSA fusion: [ssm-moe-fusion](.agents/skills/ssm-moe-fusion/SKILL.md)
   - Profiling gate and layer-by-layer parity debugging: [parity-and-profiling](.agents/skills/parity-and-profiling/SKILL.md)
   - Parallel subagents: [parallel-swarm](.agents/skills/parallel-swarm/SKILL.md)
   - Serving speed hill-climbing, ceilings, harness, and A/B methodology: [inference-optimisation](.agents/skills/inference-optimisation/SKILL.md)
   - Webserver, MPA UI, schema codegen, and OhRats design: [web-and-ui-craft](.agents/skills/web-and-ui-craft/SKILL.md)
   - Launch videos and any film edit or render (CUDA liquid, path tracer, score): [cuda-film](.agents/skills/cuda-film/SKILL.md)
   - Onboarding any new model family (scout, Fisher, pack, fuse, eval, HF publish): [onboard-new-model](.agents/skills/onboard-new-model/SKILL.md)
   - Handoffs and agent switches: [handoff](.agents/skills/handoff/SKILL.md)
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
  `lake env lean lean/Water/Name.lean` during development; domain modules live in
  `lean/Water/Allocation/`, `lean/Water/Codec/`, `lean/Water/Routing/`, `lean/Water/KV/` and
  `lean/Water/Speculative/`. Export new modules from `lean/Water.lean`. Before any Lean or
  paper commit run `lake build Water` and `./scripts/verify_lean.sh` (includes
  the build, proof-gap scan and recursive axiom audit of `lean/Water/**/*.lean`,
  currently 153 theorems). Zero
  proof placeholders; only `propext`, `Classical.choice`,
  `Quot.sound`. Keep public theorem names visible to the audit script.
  Use the main tree's cache, or share `.lake/packages` in a worktree. Never
  launch a cold worktree Mathlib rebuild.
- GPU: one benchmark at a time. Check `nvidia-smi` for active compute jobs.
  Python for Torch/HF and Qwen4: `.venv-qwen4/bin/python`.
  Use `PYTHONPATH=.`. Run relevant tests, including `tests/test_water.py` for
  codec, planner or packer changes. Verify exact snapshot and parquet paths with `ls -lL` before
  long runs. Never print or commit `.env` or tokens. Keep `.env` mode 600.
- Account for every byte including scales, alignment, metadata, coefficients
  and protected tokens. Include maintenance, routing, transfers and replay in
  end-to-end timings. Report entropy-coded code lengths and packed byte totals
  separately. Packed rANS `k | coset` tables use 2^16 slots (`k_bits` key);
  packs without `k_bits` are 12-bit and must still decode.
- Use Bun for all JavaScript/TypeScript work: build the MPA web UI with `bun build --target=browser --production --splitting --public-path=/assets/ --outdir=web/dist/assets --entry-naming='[name].[ext]' --chunk-naming='chunk-[hash].[ext]' web/src/entries/*.ts` and copy `web/styles/water.css` to `web/dist/assets/water.css`. Never invoke `node`, `npm`, `npx`, or `deno`.
- Write concise, objective English. No em dashes, emoji or U+00B7 in prose,
  UI, graphics, videos or code strings. Separate measurements from guidance.

## Agent conduct

Distilled from session reviews; these prevent repeated failure modes.

- Answer direct questions before starting implementation. During long
  autonomous work, post a visible progress note at each subtask boundary.
- State your reading of an informal request (what is wanted, what you
  assumed, confidence) before acting, per request-translation. Decide
  once; do not re-litigate the same ambiguity without new evidence.
- File-size guard: when a file passes ~1000 lines or grows by more than
  ~300 lines in one sitting, stop and propose a split before adding more.
- Never restart, kill, or replace processes the user started (webserver,
  serving daemon). If you start a process, disclose its PID, log path,
  and how to stop it.
- When moving or renaming files or directories, grep for hardcoded
  references to the old paths and update them in the same change.
- Report every error encountered, including transient ones (failed edits,
  HTTP 500s), in the final summary.
- Never tune from a single measurement. When two measurements of the same
  quantity contradict, re-measure and check `nvidia-smi` for contention
  before editing code.
- If a command fails, do not retry with a forbidden tool (`node`, `npm`,
  `npx`, `deno`). Stop and ask. The repo-level `opencode.json` denies
  these at the permission layer.
- No arbitrary hardcoded limits or fake UI fallbacks: derive model bounds
  (context length, layer types, VRAM budgets) from `config.json` and live
  host probes through one shared module (`water/planning/kv_math.py`). Never mask
  a failed API call with a fabricated fallback number; surface the error.
- Keep the web UI a true MPA (real `<a href>` links and per-route entry
  bundles) so browser reloads and server restarts preserve the current page.
- No silent fallbacks. A serving path runs on Water's kernels at full speed, or it stops
  with an error that names the missing part (`UnsupportedArchitecture`). Do not catch a
  kernel or loader error to continue on transformers, `torch.compile`, a PyTorch
  attention or token-at-a-time prefill. "It produces text" is not a finished port.
- Extend what is shared before writing something new. A model whose layers are attention,
  gated delta, short convolution and gated MLP is a row in `water/decoder/layout.py`;
  a new kind of layer is one mixer in `water/decoder/` with a kernel in
  `kernels/decoder.cu` sized by `#define`s. Search the kernels of the other families
  first: NemoChonk's batched recurrence became the Qwen3.5 one. Write a family runner
  only when the model is not a list of such layers.
- A kernel is done when it matches transformers in FP32 as closely as BF16 transformers
  does, a chunk of tokens matches the same tokens one at a time, and a profile of both
  shows where the time goes (`tests/check_decoder_gpu.py`). Say what was not run.
- Kernels give the same bits on every run. Never add FP32 parts with `atomicAdd`: each block
  writes its own row and the next kernel adds them in order. A test that repeats a step and
  compares bits comes before any test that compares two paths.
- Triton compiles again for a pointer that is not aligned to 16 bytes and for an integer
  argument that is 1 or divisible by 16. Warm up those cases, or the first user waits for them.
- Never force a slower path (such as quantized KV disabling CUDA Graphs)
  as a global default when the fast path (BF16 + CUDA Graphs) fits VRAM.
- Canonical Water quant naming: use `<Model>-Water/<bpw>b` for dense models
  (e.g. `Qwen3-4B-Water/4.0b`) and `<Model>-Water/m<moe>d<dense>` for MoE
  models (e.g. `NemoChonk-Nano-95B-Water/m1.5d4.0`). Never use `everett-low`,
  `everett-mid`, `everett-high`, `u3.0`, or GiB suffixes. On Hugging Face,
  publish **one repo per model family** (`OhRats/<Model>-Water`) with clean
  subfolders (`3.0b/`, `4.0b/`, `5.0b/`, `6.0b/`, `8.0b/`), and only display
  the published high-quality quants (never older/internal ablations) on public
  model cards and Pareto charts. Every Hugging Face model card must link back
  to `https://github.com/OhRats-Technologies/water` in `## Download and Run`.
- Never stage or commit `third_party/` (untracked reference repos only).
- Reuse shared codegen and roofline math: use `water/codecs/codegen.py` (`get_synthesized_fn`,
  `get_moe_grouped_prefill_fn`) instead of hardcoded per-rate kernels, and derive
  decode/prefill speed estimates from one shared source (`water/planning/hw_bench.py`,
  re-exported in `water/planning/size_math.py`) with zero formula duplication.
- Dataset-free quantization policy: do not introduce an external calibration corpus
  (for now); keep Water packing dataset-free.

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

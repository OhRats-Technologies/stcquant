# Water Web UI & Server Implementation Plan

Ordered milestones. Each milestone has explicit acceptance gates; do not start the next milestone until the current one is verified cleanly.

## Milestone 1: Design System Overhaul & De-Slop Pass (Frontend + Schema Cleanup)
- [ ] Replace `web/styles/water.css` with flat OhRats styling aligned to `ui/css/tokens.css` and `ui/css/base.css`:
  - Remove all gratuitous `.card` wrappers and rounded pill clusters.
  - Square `.or-button` controls, flat hairline top bar with inline tabular hardware readout, clean `Water` / `by OhRats` sidebar header.
  - Move `Theme` (`Light` / `Dark` / `System`) into `Settings -> Appearance`; remove sidebar footer theme button.
  - Remove `default_threads` and `default_max_ram_gb` from `Settings` (keep them strictly in `Quantize`).
  - Remove noisy disclaimer banner from `Models`, rename page titles to literal nouns (`Models`, `Quantize`, `Analyze`, `Evaluate`, `Logs`, `Settings`), remove disabled placeholder buttons from `Evaluate`.
- [ ] Split `web/src/main.ts` into clean modules (`web/src/icons/`, `web/src/state/store.ts`, `web/src/components/`, `web/src/pages/*.ts`).
- [ ] Add normalized monochrome SVG vendor/family marks (`qwen`, `meta`, `deepseek`, `google`, `dflash`, `ohrats`, `generic`) and fix right-aligned non-wrapping size column (`white-space: nowrap`).
- [ ] Fix SVG Pareto chart with hover crosshair readout, axis ticks, log/linear toggle, and zero colliding labels.
- [ ] **Gate:** Build with `bun build`, visually inspect every page in both Light and Dark mode against the `DESIGN_SYSTEM.md` Anti-Slop Checklist.

## Milestone 2: Checkpointable Quantization (`pack_trellis2d.py` + `pack_report.json`)
- [ ] Add `trellis2d_manifest.partial.json` atomic flush after each shard and on `SIGTERM` in `scripts/pack/pack_trellis2d.py`.
- [ ] Add `--resume` flag to `scripts/pack/pack_trellis2d.py` to skip already-packed keys and continue shard numbering.
- [ ] Emit `pack_report.json` (per-tensor MSE, ideal Gaussian MSE, dB above ideal, allocated bpw, byte size, outlier ratio) alongside `trellis2d_manifest.json`.
- [ ] Wire live debounced preflight calculation in `Quantize` page (auto-updates without manual button click) and real shard progress parsing in `water_server/jobs.py`.
- [ ] **Gate:** Start a real pack job, Pause mid-pack, verify `trellis2d_manifest.partial.json` exists and GPU returns to `IDLE`, Resume to completion, verify `pack_report.json` is written and bit-exact with a non-paused pack.

## Milestone 3: Integrated Serving Daemon & OpenAI `/v1/*` Proxy
- [ ] Add `Serve` / `Stop` lifecycle in `water_server/jobs.py` managing `scripts/serve_water.py` under the GPU lease.
- [ ] Proxy `/v1/models` and `/v1/chat/completions` (including SSE streaming) directly through `water_server/api.py` so OpenCode and local clients share one port.
- [ ] Wire `Serve` button and compatible drafter picker on `Models` page, plus GPU-unload confirmation modal when switching between `Serve`, `Quantize`, and `Evaluate`.
- [ ] **Gate:** Load `qwen4-trellis-14g-m4` + `dflash2-qwen4-trellis3-m4` from the UI, verify `Models` shows live serving status and `/v1/chat/completions` streams tokens.

## Milestone 4: Live `Analyze` & `Evaluate` Scientific Workflows
- [ ] Add `/api/v1/analyze/reports` and `/api/v1/analyze/report?path=...` endpoints reading real `pack_report.json` and `benchmarks/results/*.json` files.
- [ ] Implement interactive Layer Anatomy heatmap + tensor detail drawer and Bit Allocation breakdown in `web/src/pages/analyze.ts`.
- [ ] Wire live Throughput & Speculative Probe, WikiText-103 KL runner, and Side-by-Side Diff in `Evaluate`, persisting all run results to SQLite (`eval_runs` table).
- [ ] **Gate:** Run a live deterministic probe from `Evaluate`, confirm real-time `tok/s` and survival curve updates, and inspect a real `pack_report.json` heatmap in `Analyze`.

## Milestone 5: Hugging Face Model Downloader
- [ ] Add `POST /api/v1/models/download` (uses `HF_TOKEN` from `.env`, streams byte progress + pause/cancel over SSE, rejects GGUF-only repos unless explicitly overridden, supports downloading OhRats Water quants or raw BF16 base weights).
- [ ] Wire `Download` modal in `Models` page.
- [ ] **Gate:** Download a small BF16 checkpoint or OhRats drafter via UI, confirm live progress and automatic appearance in `Models` upon completion.

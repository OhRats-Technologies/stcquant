---
name: web-and-ui-craft
description: Build and maintain the OhRats Water MPA web UI and zero-dependency Python webserver. Enforces true MPA routing, schema-first zero-drift types, honest error states with zero fabricated fallbacks, dynamic model/hardware bounds, and flat OhRats anti-slop design.
---

# Web and UI Craft

## 1. True MPA Architecture (Preserve Route on Reload/Restart)

- Water is a Multi-Page Application, not a hash/state-only SPA.
- Each top-level page (`/models`, `/server`, `/quantize`, `/analyze`, `/evaluate`, `/logs`, `/settings`) is served by `water_server/api.py` as its own HTML document loading `/assets/water.css` and `/assets/<page>.js`.
- Sidebar navigation uses real `<a href="/...">` links with `aria-current="page"`. Cross-page handoffs use query parameters (`/quantize?source=...`, `/analyze?path=...`).
- Reloading the browser or restarting `water_server` must always keep the user on the current URL.
- Build with Bun multi-entry splitting (never `node`, `npm`, `npx`, or `deno`):
  ```bash
  ~/.bun/bin/bun build --target=browser --production --splitting \
    --public-path=/assets/ --outdir=web/dist/assets \
    --entry-naming='[name].[ext]' --chunk-naming='chunk-[hash].[ext]' \
    web/src/entries/models.ts web/src/entries/server.ts \
    web/src/entries/quantize.ts web/src/entries/analyze.ts \
    web/src/entries/evaluate.ts web/src/entries/logs.ts \
    web/src/entries/settings.ts
  cp web/styles/water.css web/dist/assets/water.css
  ```

## 2. Zero Hardcoded Caps and Zero Fake Fallbacks

- Never invent arbitrary caps (such as `262144` or `131072`) on model context length, slider bounds, or auto-sizing when the model config supports more. Read `max_position_embeddings`, `layer_types`, `num_key_value_heads`, and `head_dim` directly from `config.json` via `water/planning/kv_math.py`.
- Never duplicate magic numbers (such as `32768`) across store, modal, and page files. Initialize controls from the live API estimate (`chosen_context`, `max_fittable_context`, `native_max_context`).
- Never mask a failed or pending API call (for example a `404` on `/api/v1/serve/estimate`) with a plausible-looking fallback number. Every picker and estimator must render three explicit states: loading, populated, and named error.
- Keep one single source of truth for shared calculations (`water/planning/kv_math.py` for KV/VRAM planning; `schemas/water.schema.json` -> `scripts/gen_types.py` for API types). Never hand-edit `water_server/types.py` or `web/src/generated/types.ts`.

## 3. Minimal Optimal Controls (No Config Bloat)

- Do not expose low-level inference plumbing knobs (RoPE overrides, manual KV bit-width selectors, batch sizes, mmap toggles) when the runtime can compute the optimal plan automatically from hardware and `config.json`.
- For model loading, expose only: Model, Speculative Drafter (`Auto` default), Context Length (`Auto` default + `Custom` slider up to `native_max_context`), and a read-only VRAM/runtime plan readout.
- Keep settings scoped to their surface: Theme (`Light` / `Dark` / `System`), storage directories, `.env` credentials, and network bind live in `Settings`. Quantization CPU threads and RAM cap live in `Quantize`.

## 4. Flat OhRats Visual Discipline (Anti-Slop Checklist)

- Establish hierarchy with whitespace, alignment, and 1px hairlines (`--or-border-soft`) directly on `--or-bg`. Do not wrap every section in gratuitous rounded SaaS cards.
- Use literal page titles (`Models`, `Server`, `Quantize`, `Analyze`, `Evaluate`, `Logs`, `Settings`) and plain typographic identity (`Water` / `by OhRats`). No fabricated logo squares, no `Studio`, no `Observatory`, no `Lab`, no boilerplate disclaimer banners, and no disabled placeholder buttons.
- Use normalized monochrome `24x24` SVG family marks (`web/src/icons/marks.ts`) instead of two-letter text boxes (`BF`, `W`).
- Keep value+unit pairs non-wrapping (`white-space: nowrap`, `font-variant-numeric: tabular-nums`) and ensure SVG chart labels never overlap.
- Prefer native web platform primitives: `color-scheme: light dark` with `light-dark()`, native Popover API (`popover="auto"`), native `<dialog>` with `@starting-style`, and `AbortController` signals for event cleanup.
- Serve built static assets with `Cache-Control: no-cache` so rebuilds appear immediately.

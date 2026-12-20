# Water UI Design System & Anti-Slop Rules

This specification aligns Water strictly with the OhRats design handbook (`handbook/design/ui.md`, `ui/css/tokens.css`, `ui/css/base.css`, `ui/css/shell.css`). Any visual divergence from these rules is a bug.

## 1. Visual Identity & Naming

- **Product identity:** Plain typographic wordmark in the sidebar header: `Water` (primary text) with `by OhRats` (small muted monospace). No fabricated square `W` badge, no `Studio` suffix.
- **Page titles (literal nouns only):**
  - `Models`
  - `Quantize`
  - `Analyze`
  - `Evaluate`
  - `Logs`
  - `Settings`
- **Banned naming:** No `Studio`, `Research Observatory`, `Evaluation Lab`, `Command Center`, `Control Plane`, or marketing taglines.
- **Theme control:** Light / Dark / System selector lives inside `Settings` only. Never place a `Theme` button in the sidebar footer or top bar.

## 2. Color & Typography Tokens

Exact parity with `ui/css/tokens.css`:

| Token | Light | Dark | Usage |
|---|---|---|---|
| `--or-bg` | `#efede5` | `#1a1a1b` | Primary canvas (warm archival bone / matte charcoal) |
| `--or-surface` | `#ffffff` | `#202021` | Subtle elevated surface for popovers, dialogs, active split panes |
| `--or-surface-hover` | `#f5f3ec` | `#2a2a2b` | Hover/selected row background |
| `--or-text` | `#1a1a1b` | `#efede5` | Primary ink |
| `--or-text-muted` | `#595550` | `#a3a393` | Secondary metadata, labels, timestamps |
| `--or-border` | `#634936` | `#634936` | Structural hairlines (used sparingly, 1px solid) |
| `--or-border-soft` | `rgba(99,73,54,0.22)` | `rgba(239,237,229,0.12)` | Subtle table/row dividers |
| `--or-accent` | `#c95b2b` | `#e27a3b` | Meaning-bearing active indicator, primary chart series, active nav bar |
| `--or-positive` | `#2d7a53` | `#4db37f` | Ready / fits VRAM / completed |
| `--or-warn` | `#b86f18` | `#e09a3c` | Tight fit / paused / caution |
| `--or-negative` | `#a63228` | `#e06154` | Error / exceeds VRAM / destructive |

- **Typography:**
  - Sans (`Inter`, system UI) for headings, body text, model names.
  - Monospace (`MesloLGS Nerd Font Mono`, `SF Mono`, `ui-monospace`) with `font-variant-numeric: tabular-nums` for all numbers, sizes, rates, latency, VRAM, timestamps, and paths.

## 3. Flat Structural Hierarchy (No Gratuitous Cards)

1. **No box-inside-box SaaS cards:** Pages sit directly on `--or-bg`. Separate major sections with generous vertical spacing (`2rem` to `3rem`) and a single 1px horizontal hairline (`--or-border-soft`) when a boundary is needed. Do not wrap every form, chart, or log viewer in a rounded `border-radius: 10px` container.
2. **Buttons (`.or-button`):** Square (`border-radius: 0`), uppercase monospace, `0.75rem`, `font-weight: 700`.
   - Primary action: `--or-text` background with `--or-bg` ink (exact match to `ui/css/base.css`). Reserve `--or-accent` for small active indicators and chart focus, not giant orange pills.
   - Secondary action: transparent background with `1px solid var(--or-border)`.
   - Danger action: `1px solid var(--or-negative)` or solid `--or-negative` inside confirmation dialogs only.
3. **Inputs & Forms:** Clean bottom-bordered or hairline-bordered flat inputs (`border-radius: 0`), constrained to readable widths (`max-width: 560px` for single-column forms, never stretched across a 1920px monitor).
4. **No noisy instructional banners:** Never render boilerplate callout boxes explaining what the app does (e.g., "Water serves only native Trellis2D quants..."). Communicate constraints through clean structure and concise empty states.
5. **No dead controls:** Never render disabled placeholder buttons for unbuilt features. If a workflow is not wired yet, either omit the control or show a crisp plain-text status line.

## 4. Text Placement, Whitespace & Wrapping Discipline

- **Tabular alignment:** Every numeric column and metadata row uses `tabular-nums` and `white-space: nowrap` on value+unit pairs (`105.8 GiB` must never break into `105.8` on line 1 and `GiB` on line 2).
- **Model list rows:** Single-line title with `text-overflow: ellipsis` and a single-line metadata subtitle separated by subtle middle dots (`·`). Size sits right-aligned in its own fixed-width monospace column so every row aligns vertically.
- **Readable measure:** Settings, forms, and detail prose cap at `720px` to `960px` max width (left-aligned to the content rail), avoiding stretched 2-column walls with huge dead voids underneath.
- **Top bar:** Single clean horizontal hairline (`48px` height). Left: literal page title. Right: compact inline monospace hardware telemetry separated by thin vertical dividers (`|`), not 6 separate rounded pills.
- **Contextual `(i)` popovers:** Allowed only on technical metrics or non-obvious parameters (`KL Divergence`, `Dense Rate`, `Mode`, `Survival Curve`). Popover sits on `--or-surface` with a crisp 1px `--or-border`, sharp corners, and 1 to 2 factual sentences.

## 5. Model & Family Marks (Normalized Monochrome SVGs)

Per `handbook/design/ui.md`, brand marks used together in a list must share one canvas (`24x24` viewBox, `18px` optical size) and render monochromatically via `currentColor` (no lazy `BF` or `W` letter squares):

| Model / Org Pattern | SVG Mark |
|---|---|
| `qwen*` | Qwen geometric star/polyhedron glyph |
| `muse*`, `llama*`, `meta*` | Meta infinity loop glyph |
| `deepseek*` | DeepSeek whale silhouette |
| `gemma*`, `google*` | Google geometric G glyph |
| `dflash*`, `radixark*` | Flame / lightning draft glyph |
| `ohrats*` / generic Water quant | Official OhRats mark (`ui/images/logo.svg`) |
| Unrecognized base model | Minimal cube/layers geometric glyph |

## 6. Scientific Chart Rules (SVG / Canvas)

1. **Zero label collisions:** Never statically place text at `(x + 8, y - 6)` for every point. Use either:
   - Interactive hover crosshair + fixed readout bar above the plot (showing exact values for the hovered point), plus clean offset labels only for non-overlapping points (e.g., greedy collision avoidance or leader lines).
2. **Real axes & gridlines:** Explicit X and Y axis ticks in `10px` monospace, light dashed reference lines (`--or-border-soft`), units on both axes, and optional log-scale toggle when values span an order of magnitude (such as KL from `0.009` to `0.382`).
3. **Honest data only:** Never hardcode mock numbers as if they were live measurements for the selected model. Any static reference curve (like historical Qwen4 Pareto benchmarks) must be explicitly labeled with its source file and timestamp, and live checkpoints must load their own `pack_report.json` / eval JSON.

## 7. Anti-Slop Pre-Merge Checklist

Before any UI change is committed, inspect the live rendered page and verify:
- [ ] Zero gratuitous rounded cards wrapping flat sections.
- [ ] Zero wrapped units (`105.8\nGiB`).
- [ ] Zero overlapping SVG text labels.
- [ ] Zero disabled placeholder buttons.
- [ ] Zero cringe marketing titles or boilerplate disclaimer banners.
- [ ] Theme toggle is in `Settings` only.
- [ ] Quantization resource knobs (`CPU threads`, `RAM cap`) are in `Quantize` only.
- [ ] Every error renders inline next to the control that caused it.

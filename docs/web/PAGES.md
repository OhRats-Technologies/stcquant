# Water Page-by-Page Functional Specification

Seven sidebar routes. Each page owns its own layout rhythm and stays flat, direct, and scientifically useful.

---

## 1. Models (`/models`)

**Purpose:** Inspect local Water quants, DFlash-2 drafters, and packable BF16 base weights; start/stop serving; launch quantization; download from Hugging Face.

### Layout
- **Top control bar (flat, bottom hairline):**
  - Segment filter: `All`, `Water Quants`, `Drafters`, `Base BF16`
  - Search input (filters by name, architecture, path)
  - Right actions: `Download` (opens clean modal dialog for HF repo ID -> local folder) and `Rescan` (text/icon button with inline spinner).
- **Split-pane body (`360px` list | `1fr` detail inspector, separated by 1px vertical hairline):**
  - **Left list:** Compact flat rows separated by subtle bottom hairlines. Each row contains:
    - Normalized `20x20` monochrome family SVG mark
    - Model name (bold, single line, ellipsis)
    - Subtitle: `arch · rate_summary` (muted monospace, single line)
    - Right-aligned size (`13.9 GiB`, `white-space: nowrap`, `tabular-nums`) and small status dot (`fits` green, `tight` amber, `exceeds` red, `base` neutral).
  - **Right inspector (flat document layout, no outer card):**
    - Header: family mark + model name + primary action button (`Serve` / `Stop` for Water quants; `Quantize` for Base BF16; `Resume Pack` for partial checkpoints).
    - Inline metadata strip: `Fits VRAM (13.9 / 24.0 GiB)`, `dense 4.0b · moe 3.0b`, `5 shards`, `35B params`.
    - Compatible Drafter selector (for Water quants): dropdown populated dynamically from scanned `water_drafter` entries matching `model_type`, plus `None (target only)`.
    - Key-value specification table (flat hairline rows): Architecture, Model Type, Disk Size, Location (with copy button), Manifest status, Pack Report status (with direct link `Inspect in Analyze ->` when `pack_report.json` exists).
- **Explicitly excluded:** No noisy disclaimer banner about GGUF/Trellis2D.

---

## 2. Quantize (`/quantize`)

**Purpose:** Configure and run dataset-free Water / Trellis2D quantization jobs from raw BF16 base weights, with preflight hardware sizing and checkpointable Pause/Resume.

### Layout
Two-column flat workspace (`minmax(380px, 520px)` configuration column | `1fr` active & recent jobs column, separated by 1px vertical hairline).

### Left Column: Pack Configuration
1. **Source Base Model:** Dropdown populated strictly from scanned `base_bf16` models (human name + size; explicit empty state if none found).
2. **Output Name:** Auto-suggested from source + recipe (e.g., `qwen4-35b-a3b-trellis-4-3-m4`), editable. Writes under the configured Output Directory.
3. **Quantization Recipe:**
   - `Dense Rate (bpw)` (`2.0` to `4.0`, step `0.5`) with `(i)` explainer
   - `MoE Rate (bpw)` (`2.0` to `4.0`, step `0.5`) with `(i)` explainer
   - `Packing Mode` (`mode=4` one-sided fast decode, `mode=3` two-sided) with `(i)` explainer
4. **Resource Allocation (belongs here, NOT in Settings):**
   - `CPU Threads`: slider/number (`1..cpu_cores`), initialized to `cpu_cores // 2`
   - `RAM Cap (GiB)`: slider/number (`4..ram_total_gb`), initialized to `70%` of system RAM
   - `GPU Acceleration`: checkbox (auto-enabled when CUDA GPU detected; hidden or noted if no GPU)
5. **Live Preflight Readout (auto-updates on any input change, debounced 150 ms — no manual "Estimate" button needed):**
   - Flat 4-column tabular readout: `Est. Output`, `Est. Peak RAM`, `Est. VRAM`, `Est. Duration`.
   - Inline warning list only when `severity != "ok"` (e.g., peak RAM > 80% free RAM, low disk space, all CPU cores selected).
6. **Primary action:** `Start Pack` (if GPU is currently serving a model, opens confirmation modal: *"Unload `<model>` from GPU to start packing?"*).

### Right Column: Jobs & Checkpoints
- Flat list of running, paused, completed, and failed jobs separated by hairlines.
- Each job shows: title, status badge, shard progress bar (`3 / 5 shards`), elapsed time & ETA, latest packer log line, and state-appropriate actions:
  - Running: `Pause` (flushes shard + writes partial manifest, frees GPU), `Cancel`, `Logs ->`
  - Paused: `Resume`, `Cancel`
  - Completed: `Open in Models ->`, `Analyze ->`

---

## 3. Analyze (`/analyze`)

**Purpose:** Scientific quantization inspection for researchers.

### Layout
- **Top bar:** Model / Report selector (lists real checkpoints with `pack_report.json` plus verified benchmark artifacts in `benchmarks/results/`) + flat underline tabs:
  1. `Pareto Wall`
  2. `Layer Anatomy`
  3. `Bit Allocation`
  4. `Runtime & Speculative`

### Sub-Views
1. **Pareto Wall:**
   - Interactive SVG scatter plot: `Size (GiB)` or `Effective BPW` on X; `Matched KL Divergence` (with `Linear` / `Log` Y-axis toggle) on Y.
   - Convex Pareto frontier line + optional overlay toggle for the **Ideal Gaussian Codec Ceiling** ($D = 4^{-R_{\text{eff}}}$).
   - Fixed hover readout strip above the chart + collision-free labels so dense points (`30G` vs `34G`) never overlap.
   - Below the chart: flat sortable data table of runs with exact size, KL, Top-1 agreement, and recipe.
2. **Layer Anatomy:**
   - Interactive matrix heatmap (`Layer 0..N-1` x `Projection Family`: `attn_qkv`, `attn_o`, `gdn_qkvz`, `hc`, `moe_gate_up`, `moe_down`, `lm_head`).
   - Metric selector: `Rel MSE (dB above ideal)`, `Allocated Rate (bpw)`, `Outlier Ratio`.
   - Clicking any cell populates a flat right-hand tensor inspector: exact tensor name, shape, `b_k`, `mode`, `rel_mse`, `ideal_mse`, `dB gap`, `size_mb`.
   - Empty state when selected model lacks `pack_report.json`: explains clearly that `pack_report.json` is generated during packing and offers to run a lightweight stats audit.
3. **Bit Allocation:**
   - Horizontal proportional bar breaking down total checkpoint bytes by component (`Dense Trunk`, `Routed Experts`, `Embeddings / PLE`, `Scales & Metadata`) with exact GiB and `%` columns.
4. **Runtime & Speculative:**
   - Horizontal latency decomposition bar (`ms` and `%` per kernel family) + DFlash-2 per-position survival curve `p[1..B]` with expected acceptance $\tau = 1 + \sum p_k$ and throughput formula $\text{tok/s} = \tau / T_{\text{step}}$.

---

## 4. Evaluate (`/evaluate`)

**Purpose:** Deterministic quality and throughput verification (not a casual chat app).

### Layout
Flat underline mode tabs (only render modes that have live working backend endpoints):
1. **Throughput & Speculative Probe:**
   - Select runnable Water quant + optional DFlash-2 drafter, select fixed prompt preset (`Math`, `Dijkstra`, `LRUCache`, `Custom`), set `max_new_tokens` (`128..1024`), `temperature` (`0.0` default).
   - Streams generated text live alongside a real-time tabular readout: `Prefill (ms)`, `Live tok/s`, `Mean tau`, `Step (ms)`, `Peak VRAM (GiB)`, and live per-position survival counts.
2. **Perplexity & KL Benchmark:**
   - Runs `scripts/eval/eval_water_matched_2x2048.py` against the local WikiText-103 reference logits; streams progress and stores results in SQLite so they appear immediately in `Analyze -> Pareto Wall`.
3. **Side-by-Side Diff:**
   - Runs two checkpoints (e.g., Water quant vs BF16 or 12G vs 14G) on the same greedy prompt, highlighting the exact first token of divergence and per-token agreement rate.
4. **History table (below active runner):** Flat table of past evaluation runs with timestamp, model, mode, key metrics, and click-to-inspect.

---

## 5. Logs (`/logs`)

**Purpose:** Real-time structured log stream for debugging server, packer, inference engine, and eval runs.

### Layout
- **Flat toolbar:** Source filter (`All`, `server`, `engine`, `packer`, `eval`, `jobs`), level filter (`All`, `info`, `warn`, `error`), search input, `Auto-scroll` toggle, `Copy JSONL`, `Refresh`, `Delete` (persistent clear, with confirmation).
- **Full-bleed monospace stream:** Sits directly on `--or-bg` (no rounded outer box), bordered only by a top hairline. Each line has fixed-width tabular timestamp, color-coded level tag, source tag, and message.

---

## 6. Settings (`/settings`)

**Purpose:** Machine-level paths, appearance, credentials, and network binding. Zero training/quantization hyperparameters here.

### Layout
Single-column flat settings document (`max-width: 680px`), organized into 4 hairline-separated sections:

1. **Appearance**
   - `Theme`: segmented control (`Light` | `Dark` | `System`), persisted in `localStorage` and applied immediately without reload.
2. **Model Storage**
   - `Scanned Directories`: editable list with individual remove buttons + inline `+ Add directory` input (not a raw textarea).
   - `Include Hugging Face Cache`: toggle showing the resolved `$HF_HOME/hub` path cleanly below the label.
   - `Output Directory`: path where newly packed Water checkpoints are written.
   - Inline `Save` button with per-section confirmation/error message.
3. **Credentials (`.env`)**
   - Compact status line showing which keys are set (`HF_TOKEN`, `WATER_PASSWORD`, `WATER_API_KEY`) and the resolved `.env` file path.
   - Write-only password inputs for updating `HF_TOKEN`, `WATER_PASSWORD`, and `WATER_API_KEY` + inline `Update Credentials` button.
4. **Server Network**
   - `Host` and `Port` inputs side by side + `Apply & Rebind` button.
   - Inline error if the target socket cannot bind; seamless redirect after rebind succeeds.

---

## 7. Server (`/server`)

**Purpose:** Manage the OpenAI-compatible HTTP serving endpoint from one flat panel, modeled on a local model server dashboard.

### Layout
- **Top bar (flat, bottom hairline):**
  - Left: `Server Settings` button opening the Host/Port/API-key dialog, and inline action messages.
  - Right: `Reachable at:` base URL with `Copy`, and primary `+ Load Model` button opening the target + DFlash-2 drafter picker dialog.
- **Split body (`1fr` main | `300px` model sidebar):**
  - **Main:** `Loaded Models` section showing the active Water quant, rate summary, size and drafter with an `Unload` button, or an empty state with the loopback warning when bound to `127.0.0.1`. Below it, `Supported Endpoints` lists live `GET /v1/models`, `POST /v1/chat/completions`, and `GET /api/v1/health` rows with auth requirements and a copyable curl example.
  - **Sidebar:** `Water Models` list of scanned runnable quants with loaded state and quick `Load` / `Unload` actions. Only one model is loaded at a time under the single-GPU lease; switching prompts to unload the active model.
- **Docked Server Logs (bottom, 220 px):** live `engine` and `server` log stream with auto-scroll toggle, `Copy`, and a link to the full `Logs` page. Switching the model to a busy quantize/evaluate lease disables loading until the active job finishes.

# Water Webserver & UI Architecture

This document defines the technical architecture, state model, and module boundaries for the Water web interface and backend daemon. All implementation changes must conform to these contracts so the UI and server cannot drift.

## 1. Core Constraints

1. **Zero external runtime dependencies in `water_server/`:** Pure Python 3.12+ standard library only (`http.server`, `sqlite3`, `json`, `queue`, `subprocess`, `signal`, `urllib.request`, `dataclasses`, `pathlib`, `os`, `sys`). No FastAPI, Flask, Starlette, Pydantic, or third-party HTTP/ORM packages.
2. **Zero external runtime frameworks in `web/`:** Vanilla TypeScript (`strict: true`) compiled to static ES modules with `bun build --target=browser`. No React, Vue, Tailwind, D3, or Chart.js.
3. **Process isolation:** `water_server` never imports PyTorch or allocates CUDA memory directly. Inference (`scripts/serve_water.py`), packing (`scripts/pack/trellis2d.py`), and evaluation (`scripts/eval_water_*.py`) run as managed child processes so a CUDA OOM or kernel fault never takes down the webserver.
4. **Water-only execution policy:** The engine serves only native Water / Trellis2D checkpoints (`trellis2d_manifest.json`). Quantization accepts only full-precision `BF16` / `FP16` safetensors base weights. GGUF, AWQ, GPTQ, FP4, and Ollama blobs are excluded by the scanner.

## 2. Schema-First Zero-Drift Contract

Every data structure crossing the HTTP or SSE boundary is defined once in `schemas/water.schema.json`.

- **Generator:** `scripts/gen_types.py` reads `schemas/water.schema.json` and emits:
  1. `water_server/types.py` (Python `@dataclass` models + `to_dict()`)
  2. `web/src/generated/types.ts` (strict TypeScript interfaces)
- **Rule:** Never hand-edit `water_server/types.py` or `web/src/generated/types.ts`. Any new field or endpoint payload starts in `schemas/water.schema.json`, followed by regenerating both targets.
- **Verification:** `python3 scripts/gen_types.py && git diff --exit-code water_server/types.py web/src/generated/types.ts` must pass before commit.

## 3. Cross-Platform Paths & Configuration (`water_server/paths.py`)

Paths follow OS conventions with an optional `WATER_HOME` single-root override for isolated runs or containers:

| Category | Linux (XDG) | macOS | Windows | Purpose |
|---|---|---|---|---|
| Config | `~/.config/water` | `~/Library/Application Support/water` | `%APPDATA%\water` | `.env` credentials (fallback when repo-local `./.env` is absent) |
| Data | `~/.local/share/water` | `~/Library/Application Support/water` | `%LOCALAPPDATA%\water\data` | Default output directory (`models/`) |
| State | `~/.local/state/water` | `~/Library/Logs/water` | `%LOCALAPPDATA%\water\state` | `state.db` (SQLite settings, job history, logs) |
| Cache | `~/.cache/water` | `~/Library/Caches/water` | `%LOCALAPPDATA%\water\cache` | Compiled CUDA/NVRTC binaries, scan caches |

### Secrets (`.env`)
- Keys: `WATER_HOST`, `WATER_PORT`, `WATER_PASSWORD`, `WATER_API_KEY`, `HF_TOKEN`, `WATER_HOME`, `WATER_MODEL_DIRS`, `WATER_OUTPUT_DIR`.
- Secrets are write-only from the UI: `GET /api/v1/state` returns only boolean flags (`hf_token_configured`, `password_configured`, `api_key_configured`).
- Updating `WATER_HOST` / `WATER_PORT` test-binds the new socket before shutting down the old listener, writes `.env`, and returns `{ rebound: true, host, port }` so the client navigates cleanly.

## 4. GPU Lease State Machine

A single GPU cannot safely serve a 15 GiB model and pack a 35B checkpoint simultaneously. `water_server/jobs.py` enforces a serialized lease:

```text
IDLE <---> SERVING(model_id, drafter_id)
IDLE <---> QUANTIZING(job_id)
IDLE <---> EVALUATING(run_id)
```

- Starting a quantize or eval job while `SERVING` returns `409 Conflict` with `{ busy: true, lease }` so the UI can present an explicit confirmation dialog to unload the active model first.
- All state transitions are persisted to SQLite (`jobs` table) and broadcast immediately over SSE (`engine.state`).

## 5. Real-Time Sync Protocol (Snapshot + Monotonic SSE)

1. **Bootstrap:** Client fetches `GET /api/v1/state`, receiving `AppSnapshot` with a monotonic `seq: int`.
2. **Stream:** Client opens `GET /api/v1/events` (SSE). Each event carries `{ seq, event, data }`.
   - `hw.tick` (2 s cadence): GPU VRAM/temp/util, RAM, Swap, CPU, free disk.
   - `engine.state`: Lease transitions.
   - `job.progress`: Shard count, progress fraction, ETA, status transitions.
   - `job.log`: Structured log entries persisted in SQLite.
   - `models.changed`: Triggered after pack completion, download completion, or folder settings update.
   - `eval.progress` / `eval.result`: Live benchmark and divergence run updates.
3. **Gap recovery:** If `event.seq > last_seq + 1` or the SSE stream reconnects after a drop, the client re-fetches `/api/v1/state` to resynchronize cleanly.

## 6. Checkpointable Quantization Protocol

`scripts/pack/trellis2d.py` writes checkpoints shard by shard (`trellis2d-000.safetensors`, `trellis2d-001.safetensors`, ...). To make Pause/Resume durable across server restarts:

1. After every flushed shard, `scripts/pack/trellis2d.py` atomically writes `trellis2d_manifest.partial.json` (write to `.tmp` + `os.replace`) containing all packed keys, shard index, and accumulated per-layer MSE stats.
2. On `SIGTERM` (sent by `POST /api/v1/jobs/<id>/pause`), the packer flushes the current in-memory shard buffer, writes `trellis2d_manifest.partial.json`, and exits with code `0` (or a dedicated pause exit code) so the GPU lease returns to `IDLE`.
3. On Resume (`--resume`), `scripts/pack/trellis2d.py` loads `trellis2d_manifest.partial.json`, skips already-packed tensor keys, continues shard numbering from `shard_idx`, and removes `trellis2d_manifest.partial.json` once final `trellis2d_manifest.json` and `pack_report.json` are written.
4. `pack_report.json` records per-tensor `name`, `layer`, `family`, `shape`, `rate_bpw`, `rel_mse`, `ideal_mse`, `db_above_ideal`, `bytes`, and `outlier_ratio`. The Analyze page reads this file directly.

## 7. Directory Layout

```text
stcquant/
  docs/web/                 # Authoritative specs (this directory)
  schemas/                  # water.schema.json
  scripts/gen_types.py      # Schema -> Python + TS codegen
  water_server/
    __main__.py             # CLI entrypoint
    paths.py                # Cross-platform XDG/macOS/Windows paths
    auth.py                 # .env loader/writer + session/bearer auth
    hardware.py             # /proc + nvidia-smi + preflight calculator
    scanner.py              # Strict Water quant + BF16 source scanner
    store.py                # SQLite persistence
    jobs.py                 # Lease manager, SSE bus, subprocess runner
    api.py                  # HTTP/SSE router + OpenAI /v1/* proxy
    types.py                # Auto-generated
  web/
    index.html
    styles/
      tokens.css            # Mirrors OhRats ui/css/tokens.css
      water.css             # Flat structural layout, zero SaaS cards
    src/
      generated/types.ts    # Auto-generated
      icons/                # Normalized monochrome SVGs (vendor marks + UI icons)
      state/store.ts        # Snapshot + SSE state store
      components/           # Shell, Topbar, InfoPopover, Charts, Dialog
      pages/                # models.ts, server.ts, quantize.ts, analyze.ts, evaluate.ts, logs.ts, settings.ts
      main.ts               # Router + bootstrap
    dist/                   # Bun production bundle
```

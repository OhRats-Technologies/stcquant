# Serving speed hill-climb workspace

Uses the repo skill `.agents/skills/inference-optimisation/` (upstream:
`sybil-solutions/inference-optimisation-skill`, MIT). Working directory for the
skill's ceilings, experiment log and engine-agnostic OpenAI benchmark harness.

## Fit in this repository

- `scripts/bench.py` works against `water_server` on `http://127.0.0.1:8080`
  because the OpenAI proxy now supports `stream_options.include_usage` (token
  counts come from usage stats, not SSE chunk counts).
- Configs target the Water server directly; no launch command is needed while
  the webserver is running.
- Water serves one model at a time under the GPU lease. Set `"concurrency": 1`
  and pass `--skip-cN`; concurrent throughput would measure request serialization,
  not serving concurrency.
- Long prefill cells are opt-in because the 24 GB RTX 3090 budget and current
  prefill activation peak limit single-prompt length independent of the 128K KV
  capacity. Set `prefill_lengths` deliberately and keep a VRAM cap probe when
  running long gates.
- Use `queue.sh` only with configs that own a dedicated serve process; the web
  server already manages the normal auto-discovered server.

## Run

```bash
cd benchmarks/serving
python3 ../../.agents/skills/inference-optimisation/scripts/bench.py \
  run configs/muse-kv-quant.json --skip-cN --reps 6
python3 ../../.agents/skills/inference-optimisation/scripts/bench.py show
```

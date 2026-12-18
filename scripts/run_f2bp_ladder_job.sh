#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="${F2BP_STAGE_DIR:-/tmp/f2bp_job_repo}"
BUCKET="${F2BP_BUCKET:-hf://buckets/abert036/qwen4-f2bp-eval}"
MANIFEST="${F2BP_MANIFEST_SRC:-/models/Qwen4-35B-A3B-F2BP/f2bp_manifest.json}"
STAGES="${F2BP_STAGES:-1,2,3,4}"
TIMEOUT="${F2BP_TIMEOUT:-90m}"
MODEL_REPO="${F2BP_MODEL_REPO:-Qwen/Qwen4-35B-A3B}"
ROT_MODE="${F2BP_ROT_MODE:-same}"
RESULTS_NAME="${F2BP_RESULTS_NAME:-f2bp_ladder_results.json}"

rm -rf "$STAGE"
mkdir -p "$STAGE/benchmarks/results"
cp -r "$ROOT/stcquant" "$STAGE/stcquant"
find "$STAGE/stcquant" -name '__pycache__' -type d -prune -exec rm -rf {} +
cp "$ROOT/benchmarks/bench_f2bp_search.py" "$ROOT/benchmarks/bench_f2bp_vs_stc2.py" "$STAGE/benchmarks/"
cp "$ROOT/benchmarks/results/f2bp_vs_stc2_structured.json" "$STAGE/benchmarks/results/"
if [ -f "$MANIFEST" ]; then cp "$MANIFEST" "$STAGE/f2bp_manifest.json"; fi

IMAGE_ARGS=()
if [ -n "${F2BP_IMAGE:-}" ]; then IMAGE_ARGS=(--image "$F2BP_IMAGE"); fi
exec hf jobs uv run \
  "${IMAGE_ARGS[@]}" \
  --flavor h200 \
  --name qwen4-f2bp-kl-ladder \
  --timeout "$TIMEOUT" \
  -e "F2BP_STAGES=$STAGES" \
  -e "F2BP_ROT_MODE=$ROT_MODE" \
  -e "F2BP_RESULTS_NAME=$RESULTS_NAME" \
  -v "hf://models/$MODEL_REPO:/model:ro" \
  -v "$STAGE:/repo:ro" \
  -v "$BUCKET:/out:rw" \
  "$ROOT/scripts/hf_job_qwen4_f2bp_kl_ladder.py" "$@"

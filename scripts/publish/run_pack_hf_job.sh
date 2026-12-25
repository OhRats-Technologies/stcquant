#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_GB="${1:?Usage: $0 <target_gb> <repo_id> [subdir]}"
REPO_ID="${2:?Usage: $0 <target_gb> <repo_id> [subdir]}"
SUBDIR="${3:-water-${TARGET_GB}g}"
STAGE="${WATER_STAGE_DIR:-/tmp/water_job_repo}"
MODEL_REPO="${WATER_MODEL_REPO:-Qwen/Qwen4-35B-A3B}"
TIMEOUT="${WATER_TIMEOUT:-120m}"
FLAVOR="${WATER_FLAVOR:-h200}"

rm -rf "$STAGE"
mkdir -p "$STAGE/benchmarks/results" "$STAGE/kernels" "$STAGE/artifacts/water"
cp -r "$ROOT/water" "$STAGE/water"
find "$STAGE/water" -name '__pycache__' -type d -prune -exec rm -rf {} +
cp "$ROOT/kernels/ectcq.cu" "$ROOT/kernels/rans.cu" "$STAGE/kernels/"
cp \
  "$ROOT/benchmarks/qwen4_wall.py" \
  "$STAGE/benchmarks/"
cp \
  "$ROOT/benchmarks/results/ectcq_slope_calibration.json" \
  "$ROOT/benchmarks/results/qwen4_lossless_bf16.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity_frozen.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity_frozen_experts.npz" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_frozen.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_free.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_free_s7.json" \
  "$ROOT/benchmarks/results/qwen4_route_flip_model.npz" \
  "$STAGE/benchmarks/results/"
cp "$ROOT/artifacts/water/unit_stats.npz" "$STAGE/artifacts/water/"

exec hf jobs uv run \
  --detach \
  --flavor "$FLAVOR" \
  --name "qwen4-pack-${SUBDIR//./p}" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -v "hf://models/$MODEL_REPO:/model:ro" \
  -v "$STAGE:/repo:ro" \
  "$ROOT/scripts/publish/hf_job_qwen4_pack.py" \
  --target-gb "$TARGET_GB" \
  --repo-id "$REPO_ID" \
  --subdir "$SUBDIR"

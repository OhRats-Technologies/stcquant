#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_GB="${1:?Usage: $0 <target_gb> <repo_id> [subdir]}"
REPO_ID="${2:?Usage: $0 <target_gb> <repo_id> [subdir]}"
SUBDIR="${3:-platonic-${TARGET_GB}g}"
STAGE="${PLATONIC_STAGE_DIR:-/tmp/platonic_job_repo}"
MODEL_REPO="${PLATONIC_MODEL_REPO:-Qwen/Qwen4-35B-A3B}"
TIMEOUT="${PLATONIC_TIMEOUT:-120m}"
FLAVOR="${PLATONIC_FLAVOR:-h200}"

rm -rf "$STAGE"
mkdir -p "$STAGE/benchmarks/results" "$STAGE/patches" "$STAGE/artifacts/lagrangian_wall"
cp -r "$ROOT/stcquant" "$STAGE/stcquant"
find "$STAGE/stcquant" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$STAGE" -name '*.so' -delete
cp "$ROOT/patches/platonic_ectcq.cu" "$ROOT/patches/platonic_rans.cu" "$STAGE/patches/"
cp \
  "$ROOT/benchmarks/bench_f2bp_dynamic_qwen4.py" \
  "$ROOT/benchmarks/run_qwen4_frontier_batched.py" \
  "$ROOT/benchmarks/run_qwen4_breakthrough_matched.py" \
  "$ROOT/benchmarks/run_qwen4_platonic_wall.py" \
  "$STAGE/benchmarks/"
cp \
  "$ROOT/benchmarks/results/ectcq_slope_calibration.json" \
  "$ROOT/benchmarks/results/qwen4_hybrid_packed_size.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity_frozen.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity_frozen_experts.npz" \
  "$ROOT/benchmarks/results/qwen4_fisher_sensitivity.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_frozen.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_free.json" \
  "$ROOT/benchmarks/results/qwen4_fisher_control_free_s7.json" \
  "$ROOT/benchmarks/results/qwen4_route_flip_model.npz" \
  "$STAGE/benchmarks/results/"
cp "$ROOT/artifacts/lagrangian_wall/unit_stats.npz" "$STAGE/artifacts/lagrangian_wall/"

exec hf jobs uv run \
  --detach \
  --flavor "$FLAVOR" \
  --name "qwen4-pack-${SUBDIR//./p}" \
  --timeout "$TIMEOUT" \
  --secrets HF_TOKEN \
  -v "hf://models/$MODEL_REPO:/model:ro" \
  -v "$STAGE:/repo:ro" \
  "$ROOT/scripts/hf_job_qwen4_pack_platonic.py" \
  --target-gb "$TARGET_GB" \
  --repo-id "$REPO_ID" \
  --subdir "$SUBDIR"

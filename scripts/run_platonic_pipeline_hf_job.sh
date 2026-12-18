#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUCKET="${PLATONIC_BUCKET:-hf://buckets/abert036/qwen4-f2bp-eval}"
REPO_ID="${PLATONIC_REPO_ID:-}"
BUDGETS_GB="${PLATONIC_BUDGETS_GB:-8,14,20,30,34}"
FLAVOR="${PLATONIC_FLAVOR:-h200}"
TIMEOUT="${PLATONIC_TIMEOUT:-90m}"

ARGS=(--stages fisher,eval,pack --state-dir /out/platonic_pipeline --budgets-gb "$BUDGETS_GB")
if [ -n "$REPO_ID" ]; then
  ARGS+=(--stages fisher,eval,pack,publish --repo-id "$REPO_ID")
fi

exec hf jobs uv run \
  --detach \
  --flavor "$FLAVOR" \
  --name qwen4-platonic-pipeline \
  --timeout "$TIMEOUT" \
  -v "$BUCKET:/out:rw" \
  "$ROOT/scripts/platonic_pipeline.py" "${ARGS[@]}"

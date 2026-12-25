#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/fer/Documents/OhRats-Technologies/stcquant"
PY="$ROOT/.venv-qwen4/bin/python"
MODEL_DIR="/models/Muse-Glimmer-1.5-30B"
OUT_ROOT="/home/fer/water_muse_out"
SENS_JSON="$OUT_ROOT/sensitivities.json"
EXCL="vision_tower|visual|vision_adapter|vision_projection"

cd "$ROOT"
mkdir -p "$OUT_ROOT"
ts() { date "+%Y-%m-%d %H:%M:%S"; }

# Preserve old layer-level finite-difference probe as reference for BF16 1-ULP floor
if [ -f "$SENS_JSON" ] && ! grep -q "rademacher_score_fisher" "$SENS_JSON"; then
  cp -n "$SENS_JSON" "$OUT_ROOT/sensitivities_layer_fd.json" || true
fi

echo "[$(ts)] [muse-full] Step 1/6: O(1)-pass per-tensor Rademacher-Score Fisher probe ..."
if [ -f "$SENS_JSON" ] && grep -q "rademacher_score_fisher" "$SENS_JSON"; then
  echo "[$(ts)] [muse-full] Reusing completed per-tensor $SENS_JSON"
else
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PY" -u scripts/pack/water_probe_lm.py \
    --model-dir "$MODEL_DIR" \
    --out "$SENS_JSON" \
    --act-rms-out "$OUT_ROOT/act_rms.npz" \
    --tokens-cache "$OUT_ROOT/self_tokens.pt" \
    --exclude "$EXCL" \
    --n-seqs 4 \
    --seq-len 256 \
    --n-draws 6 \
    --gpu-gib 12 \
    --cpu-gib 54
fi

echo "[$(ts)] [muse-full] Step 2/6: Cleaning previous packed tiers (once, guarded by .v2_clean) ..."
if [ ! -f "$OUT_ROOT/.v2_clean" ]; then
  rm -rf "$OUT_ROOT"/water-10g "$OUT_ROOT"/water-12g "$OUT_ROOT"/water-14g \
         "$OUT_ROOT"/water-16g "$OUT_ROOT"/water-18g "$OUT_ROOT"/water-20g "$OUT_ROOT"/water-24g
  rm -f benchmarks/results/muse_glimmer_water_matched_2x2048.json.partial.json
  touch "$OUT_ROOT/.v2_clean"
  echo "[$(ts)] [muse-full] Cleaned old tiers; free space: $(df -h /home | tail -n1 | awk '{print $4}')"
else
  echo "[$(ts)] [muse-full] .v2_clean present; resuming existing v2 shards"
fi

echo "[$(ts)] [muse-full] Step 3/6: Packing all 6 tiers (12,14,16,18,20,24 GB) with CS + 2-sided RHT + Debiased Fisher ..."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PY" -u scripts/pack/water_quantize.py \
  --model-dir "$MODEL_DIR" \
  --out-root "$OUT_ROOT" \
  --source "meta-models/Muse-Glimmer-1.5-30B" \
  --sensitivities "$SENS_JSON" \
  --act-rms "$OUT_ROOT/act_rms.npz" \
  --exclude "$EXCL" \
  --targets 12,14,16,18,20,24 --gpu-workers 2

echo "[$(ts)] [muse-full] Step 4/6: Checkpointed matched 2x2048 (2,046-token) WikiText-2 eval across all 6 tiers ..."
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PY" -u scripts/eval/eval_water_matched_2x2048.py \
  --model-dir "$MODEL_DIR" \
  --ids /home/fer/.cache/muse_wikitext_2x2048_ids.pt \
  --water-dirs "water-24g=$OUT_ROOT/water-24g,water-20g=$OUT_ROOT/water-20g,water-18g=$OUT_ROOT/water-18g,water-16g=$OUT_ROOT/water-16g,water-14g=$OUT_ROOT/water-14g,water-12g=$OUT_ROOT/water-12g" \
  --out benchmarks/results/muse_glimmer_water_matched_2x2048.json

echo "[$(ts)] [muse-full] Step 5/6: Regenerating Pareto wall + floor-subtracted excess KL plots ..."
"$PY" benchmarks/plot_muse_glimmer_wall.py

echo "[$(ts)] [muse-full] Step 5.5/6: Quality gate before upload ..."
"$PY" - <<'PYEOF'
import json, sys
d = json.load(open("benchmarks/results/muse_glimmer_water_matched_2x2048.json"))
bad = [r for r in d["rows"] if r["kl_mean"] > 2.0 or r["top1_percent"] < 50.0]
if bad:
    print("ABORT UPLOAD: failed quality gate:", [(r["name"], r["kl_mean"], r["top1_percent"]) for r in bad], file=sys.stderr)
    sys.exit(1)
print(f"Quality gate PASSED for all {len(d['rows'])} tiers.")
PYEOF

echo "[$(ts)] [muse-full] Step 6/6: Uploading all 6 new tiers + refreshed HF model card ..."
"$PY" -u scripts/publish/upload_muse_tiers.py --out-root "$OUT_ROOT" --tiers water-24g,water-20g,water-18g,water-16g,water-14g,water-12g
"$PY" -u scripts/publish/upload_muse_card.py

echo "[$(ts)] [muse-full] ALL DONE."

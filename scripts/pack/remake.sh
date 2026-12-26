#!/usr/bin/env bash
# Make published packs again with error feedback and packed token embeddings, from the network, and score old and new.
#   scripts/pack/remake.sh ORIGINAL_REPO PACK_REPO "FOLDER ..." EMBEDDING_RATE HEAD_RATE TEXT.json WIKITEXT.parquet WORKDIR
# A matrix that is both embedding and output head gets HEAD_RATE; a rate of 16 leaves it as it is.
# All folders are made in one pass. A new pack stays in WORKDIR/FOLDER.new. Scores go to WORKDIR/kl.json.
set -euo pipefail
original=$1 repo=$2 folders=$3 embedding=$4 head=$5 text=$6 wikitext=$7 work=$8
python=${PYTHON:-python}
mkdir -p "$work"
packs=() rates=() new=() scored=()
for folder in $folders; do
  "$python" - "$repo" "$folder" "$work" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + "/*"], local_dir=sys.argv[3])
PY
  "$python" - "$work/$folder" "$embedding" "$head" "$work/$folder.rates.json" <<'PY'
import json, sys
with open(sys.argv[1] + "/trellis2d_manifest.json", encoding="utf-8") as f:
    pack = json.load(f)
plain = pack["passthrough"]
names = [k for k in plain if k.endswith(("embed_tokens.weight", "lm_head.weight")) and "audio" not in k and "depth_decoder" not in k]
shared = not any(k.endswith("lm_head.weight") for kind in ("quantized", "passthrough") for k in pack[kind])
embedding, head = map(float, sys.argv[2:4])
rates = {k: head if k.endswith("lm_head.weight") or shared else embedding for k in names}
with open(sys.argv[4], "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in rates.items() if v < 16}, f)
PY
  rm -rf "$work/$folder.new"
  packs+=("$work/$folder") rates+=("$work/$folder.rates.json") new+=("$work/$folder.new")
  scored+=("$folder=$work/$folder" "$folder.new=$work/$folder.new")
done
"$python" scripts/pack/with_feedback.py --pack-dir "${packs[@]}" --source "$original" --text "$text" --length 512 --batch 8 --ridge 0.01 \
  --rates "${rates[@]}" --out "${new[@]}"
"$python" scripts/eval/pack_kl.py "$original" --packs "${scored[@]}" --text "$wikitext" \
  --reference "$work/reference.pt" --out "$work/kl.json"

#!/usr/bin/env bash
# Make published packs again with error feedback and packed token embeddings, from the network, and score old and new.
#   scripts/pack/remake.sh ORIGINAL_REPO PACK_REPO "FOLDER ..." EMBEDDING_RATE TEXT.json WIKITEXT.parquet WORKDIR
# All folders are made in one pass. A new pack stays in WORKDIR/FOLDER.new. Scores go to WORKDIR/kl.json.
set -euo pipefail
original=$1 repo=$2 folders=$3 embedding=$4 text=$5 wikitext=$6 work=$7
python=${PYTHON:-python}
mkdir -p "$work"
packs=() rates=() new=() scored=()
for folder in $folders; do
  "$python" - "$repo" "$folder" "$work" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=[sys.argv[2] + "/*"], local_dir=sys.argv[3])
PY
  "$python" - "$work/$folder" "$embedding" "$work/$folder.rates.json" <<'PY'
import json, sys
with open(sys.argv[1] + "/trellis2d_manifest.json", encoding="utf-8") as f:
    plain = json.load(f)["passthrough"]
names = [k for k in plain if k.endswith("embed_tokens.weight") and "audio" not in k and "depth_decoder" not in k]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    json.dump({k: float(sys.argv[2]) for k in names} if float(sys.argv[2]) < 16 else {}, f)
PY
  rm -rf "$work/$folder.new"
  packs+=("$work/$folder") rates+=("$work/$folder.rates.json") new+=("$work/$folder.new")
  scored+=("$folder=$work/$folder" "$folder.new=$work/$folder.new")
done
"$python" scripts/pack/with_feedback.py --pack-dir "${packs[@]}" --source "$original" --text "$text" --length 512 --batch 8 --ridge 0.01 \
  --rates "${rates[@]}" --out "${new[@]}"
"$python" scripts/eval/pack_kl.py "$original" --packs "${scored[@]}" --text "$wikitext" \
  --reference "$work/reference.pt" --out "$work/kl.json"

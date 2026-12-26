"""What a published pack needs beside its own files: tensors left in the original checkpoint, and a drafter."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Companions:
    original: str  # repository the pack was made from
    tensors: str  # part of the names of the tensors that a pack may leave there
    what: str
    drafter: str  # made for exactly this model; another version's drafter never guesses right


COMPANIONS = {
    "muse-glimmer-1.5-30b": Companions(
        "meta-models/Muse-Glimmer-1.5-30B", ".vision_tower.", "for images and video", "meta-models/Muse-Glimmer-1.5-30B-assistant"
    ),
    "qwen4-35b-a3b": Companions("Qwen/Qwen4-35B-A3B", ".ngram_embedding.", "n-gram table, read from disk", "incoai/Qwen4-35B-A3B-DFlash2"),
}


def companions_of(name: str) -> Optional[Companions]:
    """`name` as in `Qwen4-35B-A3B-Water/m1.5d4.0`."""
    return COMPANIONS.get(name.split("/")[0].lower().removesuffix("-water"))


def weight_bytes(folder: str) -> int:
    return sum(e.stat().st_size for e in os.scandir(folder) if e.name.endswith(".safetensors"))


def _download(repo: str, wanted: Callable[[str], bool], what: str) -> str:
    from huggingface_hub import HfApi, snapshot_download

    files = {f.rfilename: f.size or 0 for f in HfApi().model_info(repo, files_metadata=True).siblings if wanted(f.rfilename)}
    print(f"{repo}: {sum(files.values()) / 1e9:.1f} GB, {what}, downloaded once", flush=True)
    return snapshot_download(repo, allow_patterns=list(files))


def fetch_original(needs: Companions, pack: str) -> Optional[str]:
    """Folder with the tensors that `pack` leaves out, or None when it has them all."""
    from huggingface_hub import hf_hub_download
    from water.runtime.base_checkpoint import base_weight_maps

    if any(needs.tensors in key for _, weight_map in base_weight_maps(pack) for key in weight_map):
        return None
    with open(hf_hub_download(needs.original, "model.safetensors.index.json"), encoding="utf-8") as f:
        shards = {file for key, file in json.load(f)["weight_map"].items() if needs.tensors in key}
    return _download(needs.original, lambda f: f in shards or ("/" not in f and f.endswith(".json")), needs.what)


def fetch_drafter(needs: Companions) -> str:
    return _download(needs.drafter, lambda f: "/" not in f and f.endswith((".json", ".safetensors")), "a drafter, for speed")

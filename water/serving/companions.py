"""What a published pack needs beside its own files: tensors left in the original checkpoint, and a drafter."""

from __future__ import annotations

import json
import os
import shutil
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from huggingface_hub.errors import EntryNotFoundError


@dataclass(frozen=True)
class Companions:
    original: str  # repository the pack was made from
    vision: str  # start of the names of the image tower's tensors, which a pack may leave there
    drafter: str  # made for exactly this model; another version's drafter never guesses right
    on_disk: Optional[str] = None  # part of the names of tensors that stay on disk while serving


COMPANIONS = {
    "muse-glimmer-1.5-30b": Companions("meta-models/Muse-Glimmer-1.5-30B", "model.vision_", "meta-models/Muse-Glimmer-1.5-30B-assistant"),
    "qwen4-35b-a3b": Companions("Qwen/Qwen4-35B-A3B", "model.visual.", "incoai/Qwen4-35B-A3B-DFlash2", ".ngram_embedding."),
}
STORE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ohrats-water" / "companions"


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


def _read(url: str, first: int, last: int) -> bytes:
    from huggingface_hub.utils import build_hf_headers

    with urllib.request.urlopen(urllib.request.Request(url, headers={**build_hf_headers(), "Range": f"bytes={first}-{last}"}), timeout=60) as r:
        data = r.read()
    if len(data) != last - first + 1:
        raise OSError(f"{url} sent {len(data)} bytes of {last - first + 1}")
    return data


def _download_tensors(repo: str, files: Dict[str, List[str]], what: str) -> str:
    """A folder with the tensors `files` names, read out of the repository's files. Their other tensors are not downloaded."""
    from huggingface_hub import hf_hub_download, hf_hub_url

    out = STORE / f"{repo.replace('/', '--')}-{what}"
    if (out / "model.safetensors").is_file():
        return str(out)
    parts, header, offset = [], {}, 0
    for file, names in files.items():
        url = hf_hub_url(repo, file)
        size = struct.unpack("<Q", _read(url, 0, 7))[0]
        entries = json.loads(_read(url, 8, 7 + size))
        for name in names:
            start, end = entries[name]["data_offsets"]
            header[name] = {**entries[name], "data_offsets": [offset, offset + end - start]}
            parts.append((url, 8 + size + start, 7 + size + end))
            offset += end - start
    print(f"{repo}: {offset / 1e9:.1f} GB, {what}, downloaded once", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    partial = out / f"model.{os.getpid()}.partial"
    with open(partial, "wb") as f, ThreadPoolExecutor(8) as pool:
        f.write(struct.pack("<Q", len(head)) + head)
        for data in pool.map(lambda p: _read(*p), parts):
            f.write(data)
    for file in ("preprocessor_config.json", "processor_config.json"):
        try:
            shutil.copy(hf_hub_download(repo, file), out / file)
        except EntryNotFoundError:
            pass  # a model has one of them or both
    os.replace(partial, out / "model.safetensors")
    return str(out)


def fetch_original(needs: Companions, pack: str) -> Optional[str]:
    """What `pack` leaves in the original checkpoint, as a `--source-dir`, or None when it has everything."""
    from huggingface_hub import hf_hub_download
    from water.runtime.base_checkpoint import base_weight_maps

    here = [key for _, weight_map in base_weight_maps(pack) for key in weight_map]
    with open(hf_hub_download(needs.original, "model.safetensors.index.json"), encoding="utf-8") as f:
        where = json.load(f)["weight_map"]
    folders = []
    if needs.on_disk and not any(needs.on_disk in key for key in here):
        shards = {file for key, file in where.items() if needs.on_disk in key}
        folders.append(_download(needs.original, lambda f: f in shards or f == "model.safetensors.index.json", "a table that stays on disk"))
    if not any(key.startswith(needs.vision) for key in here):
        files: Dict[str, List[str]] = {}
        for key, file in where.items():
            if key.startswith(needs.vision):
                files.setdefault(file, []).append(key)
        folders.insert(0, _download_tensors(needs.original, files, "vision"))
    return os.pathsep.join(folders) or None


def fetch_drafter(needs: Companions) -> str:
    return _download(needs.drafter, lambda f: "/" not in f and f.endswith((".json", ".safetensors")), "a drafter, for speed")

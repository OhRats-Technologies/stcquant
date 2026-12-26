"""What a pack leaves in the checkpoint it was made from: image towers and the n-gram tables of Qwen4."""

from __future__ import annotations

import json
import os
import struct
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open

from water.codecs.row_table import RowDecoder, record_bytes


def base_weight_maps(model_dir: str, source_dir: Optional[str] = None) -> Iterator[Tuple[str, Dict[str, str]]]:
    """Folders that may hold tensors a pack leaves out, each with its tensor name to file map.

    In order: the folders in `source_dir`, separated as in PATH, the pack itself, and the folder it was made from.
    """
    given = source_dir.split(os.pathsep) if source_dir else []
    dirs = [*given, model_dir]
    manifest = os.path.join(model_dir, "trellis2d_manifest.json")
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as f:
            dirs.append(json.load(f).get("source_model"))
    for path in dict.fromkeys(d for d in dirs if d):
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding="utf-8") as f:
                yield path, json.load(f)["weight_map"]
        elif os.path.isfile(single := os.path.join(path, "model.safetensors")):
            with safe_open(single, framework="pt") as f:
                yield path, dict.fromkeys(f.keys(), "model.safetensors")
        elif path in given:
            raise FileNotFoundError(f"--source-dir {path} has neither model.safetensors.index.json nor model.safetensors")


class OnDemandNgramEmbedding(nn.Module):
    """Row-wise BF16 n-gram table read on demand from the original sharded checkpoint."""

    def __init__(
        self,
        source_dir: str,
        weight_map: Dict[str, str],
        key_template: str,
        num_embeddings: int,
        embedding_dim: int,
        rows_per_shard: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.source_dir = source_dir
        self.weight_map = weight_map
        self.key_template = key_template
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.rows_per_shard = rows_per_shard
        self.device = device
        self.dtype = dtype
        # Plain meta attribute keeps Qwen4's execution-device check from moving token ids to CPU.
        self.weight = torch.empty((0, embedding_dim), device="meta", dtype=dtype)
        self._fds: Dict[str, int] = {}
        self._shard_meta: Dict[int, Tuple[int, int]] = {}  # shard_idx -> (fd, data_base_offset)
        self._row_bytes = int(embedding_dim) * 2  # BF16 = 2 bytes/elem
        self._decode: Optional[RowDecoder] = None  # for a table of packed rows

    def _get_fd_base(self, shard_idx: int) -> Tuple[int, int]:
        meta = self._shard_meta.get(shard_idx)
        if meta is None:
            key = self.key_template.format(shard=shard_idx)
            path = os.path.join(self.source_dir, self.weight_map[key])
            fd = self._fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                self._fds[path] = fd
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hdr_len, 8))
            data_off = 8 + hdr_len + int(hdr[key]["data_offsets"][0])
            width = int(hdr[key]["shape"][1])
            if hdr[key]["dtype"] == "U8" and width == record_bytes(self.embedding_dim):
                self._decode, self._row_bytes = RowDecoder(self.embedding_dim), width
            elif hdr[key]["dtype"] != "BF16" or width != self.embedding_dim:
                raise ValueError(f"{path}: {key} is {hdr[key]['dtype']} with {width} columns, neither BF16 nor packed rows")
            meta = (fd, data_off)
            self._shard_meta[shard_idx] = meta
        return meta

    def lookup_ids_cpu(self, ids_flat) -> torch.Tensor:
        """Gather rows for flat global ngram ids on CPU via direct os.pread (bf16 tensor [N, dim])."""
        import numpy as np

        ids = np.asarray(ids_flat, dtype=np.int64).reshape(-1)
        n = int(ids.shape[0])
        if n:
            self._get_fd_base(int(ids[0]) // self.rows_per_shard)  # says how the rows are stored
        rb = self._row_bytes
        buf = bytearray(n * rb)
        mv = memoryview(buf)
        rps = self.rows_per_shard
        for i in range(n):
            gid = int(ids[i])
            sidx = gid // rps
            lrow = gid - sidx * rps
            fd, base = self._get_fd_base(sidx)
            mv[i * rb : (i + 1) * rb] = os.pread(fd, rb, base + lrow * rb)
        if self._decode is not None:
            return torch.from_numpy(self._decode(np.frombuffer(buf, dtype=np.uint8).reshape(n, rb))).to(torch.bfloat16)
        return torch.frombuffer(buf, dtype=torch.bfloat16).view(n, self.embedding_dim).clone()

    @torch.no_grad()
    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        shape = ngram_ids.shape
        flat = ngram_ids.reshape(-1)
        ids_cpu = flat.detach().to("cpu")
        out = self.lookup_ids_cpu(ids_cpu.numpy())
        return out.reshape(*shape, self.embedding_dim).to(device=self.device, dtype=self.dtype)


def attach_ngram_tables(model: nn.Module, layer_ids, model_dir: str, source_dir: Optional[str], device: torch.device) -> None:
    """Read the n-gram rows of Qwen4 on demand from the original checkpoint. `layer_ids` count from 1, as in its config."""
    if not layer_ids:
        return
    found = next(((d, m) for d, m in base_weight_maps(model_dir, source_dir) if any(".ngram_embedding." in k for k in m)), None)
    if found is None:
        raise FileNotFoundError(
            "Qwen4 reads its n-gram table from the original checkpoint, which this pack does not contain. "
            "Download model.safetensors.index.json and the files it names for `ngram_embedding`, "
            "and pass their folder with --source-dir. `water run` does this by itself."
        )
    folder, weight_map = found
    for i in (int(n) - 1 for n in layer_ids):
        holder = model.model.layers[i].ple.ple_embedding
        rows, width = int(holder.ngram_embedding.num_embeddings), int(holder.ngram_embedding.embedding_dim)
        prefix = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding.shard_"
        shards = sum(k.startswith(prefix) and k.endswith(".weight") for k in weight_map)
        if shards == 0 or rows % shards:
            raise RuntimeError(f"The n-gram table of layer {i} has {rows} rows, which do not divide over its {shards} shards")
        holder.ngram_embedding = OnDemandNgramEmbedding(folder, weight_map, prefix + "{shard}.weight", rows, width, rows // shards, device)
        print(f"[loader] layer {i} reads its n-gram table, {rows} x {width}, on demand from {folder}", flush=True)

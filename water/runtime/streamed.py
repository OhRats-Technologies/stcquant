"""Runs an original checkpoint one layer at a time, for models that do not fit in GPU memory.

It is for measuring: a layer is read, applied to all the text, and dropped. Only the text of one step has to fit.
"""

from __future__ import annotations

import json
import os
import re
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, PretrainedConfig
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import WeightRenaming

from water.runtime.hub_tensors import HubTensors

OTHER = "vis|audio|depth_decoder|^mtp\\."  # towers and prediction heads, which have layers of their own
LAYER = re.compile(rf"^(?!.*(?:{OTHER})).*?\blayers\.(\d+)\.(.+)$")


class Checkpoint:
    """Tensors of a folder by name."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.files = json.load(f)["weight_map"]

    def entry(self, name: str) -> Tuple[str, int, dict]:
        """As `HubTensors.entry`, for a file."""
        path = os.path.join(self.folder, self.files[name])
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            return path, 8 + size, json.loads(f.read(size))[name]

    def read(self, name: str) -> torch.Tensor:
        with safe_open(os.path.join(self.folder, self.files[name]), "pt") as f:
            return f.get_tensor(name)


def open_checkpoint(name: str, device: torch.device = torch.device("cpu")):
    """A folder, a pack whose weights are decoded on `device`, or a Hugging Face repository read over the network when needed."""
    if os.path.isfile(os.path.join(name, "trellis2d_manifest.json")):
        from water.runtime.decoded import DecodedPack

        return DecodedPack(name, device)
    return Checkpoint(name) if os.path.isdir(name) else HubTensors(name)


def text_config(folder: str) -> PretrainedConfig:
    """The config of the text layers. A repository with code of its own is read without running that code."""
    raw, _ = PretrainedConfig.get_config_dict(folder)
    if "auto_map" not in raw:
        return AutoConfig.from_pretrained(folder).get_text_config()
    text = AutoConfig.for_model(**raw.get("text_config", raw))
    if text.model_type not in OWN_CODE:
        raise NotImplementedError(f"{folder} has its own code for {text.model_type!r}; compare it with transformers and add it to OWN_CODE")
    text.own_code = True
    return text


def _lfm3_rotation(text: PretrainedConfig, rotary: nn.Module) -> None:
    """Liquid's code leaves the last part of each head unrotated; the class in transformers rotates all of it."""
    for kind, rope in text.rope_parameters.items():
        if kind in rotary.layer_types:
            frequencies = getattr(rotary, f"{kind}_inv_freq")
            frequencies[int(rope.get("partial_rotary_factor", 1.0) * 2 * frequencies.numel()) // 2 :] = 0


# Models whose own code was compared with transformers, and what to change in the latter's rotary embedding.
OWN_CODE = {"lfm3": _lfm3_rotation}


def outside_layers(files: Iterable[str], suffix: str) -> str:
    """The one name outside the layers that ends in `suffix`."""
    found = [k for k in files if k.endswith(suffix) and not re.search(OTHER, k) and not LAYER.match(k)]
    if len(found) != 1:
        raise ValueError(f"{len(found)} tensors end in {suffix}, not one")
    return found[0]


def _joined(tensors: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Experts that are stored one by one, in the two arrays that the layer has."""
    single = re.compile(r"^(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    parts: Dict[str, Dict[Tuple[int, str], torch.Tensor]] = defaultdict(dict)
    out = {}
    for name, t in tensors.items():
        found = single.match(name)
        if found:
            parts[found[1]][int(found[2]), found[3]] = t
        else:
            out[name] = t
    for path, own in parts.items():
        experts = range(1 + max(e for e, _ in own))
        out[f"{path}.gate_up_proj"] = torch.stack([torch.cat([own[e, "gate_proj"], own[e, "up_proj"]]) for e in experts])
        out[f"{path}.down_proj"] = torch.stack([own[e, "down_proj"] for e in experts])
    return out


class _Seen(Exception):
    """Ends the forward pass once every layer's arguments are known."""


class _Recorder(nn.Module):
    """Stands in for a layer, to learn what the model passes to it."""

    def __init__(self, last: bool) -> None:
        super().__init__()
        self.last = last

    def forward(self, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        self.hidden, self.kwargs = hidden, kwargs
        if self.last:
            raise _Seen
        return hidden


class StreamedModel:
    """`batches` holds the hidden states, on the host, of the text up to the last layer that ran."""

    def __init__(self, folder: str, rows: torch.Tensor, batch: int, device: torch.device, tables: Optional[str] = None,
                 dtype: torch.dtype = torch.bfloat16) -> None:
        """`tables` is a folder with the n-gram table of a model that has one."""
        self.source, self.device = open_checkpoint(folder, device), device
        text = text_config(folder)
        self.dtype = dtype
        with torch.device("meta"):
            self.inner = AutoModel.from_config(text, dtype=self.dtype, attn_implementation="sdpa")
        # What a module computes from the config has no value on the meta device.
        self.inner.rotary_emb = type(self.inner.rotary_emb)(text).to(device)
        if getattr(text, "own_code", False):
            OWN_CODE[text.model_type](text, self.inner.rotary_emb)
        self.embedding_name = outside_layers(self.source.files, "embed_tokens.weight")
        self.embedding = self.source.read(self.embedding_name).to(self.dtype)
        finish = getattr(self.inner.embed_tokens, "embed_norm", None)
        if finish is not None:
            self._fill(finish, "embed_norm.")
        self.layers = list(self.inner.layers)
        for i in (int(n) - 1 for n in getattr(text, "ple_layer_ids", None) or []):
            if tables is None:
                raise ValueError("this model reads an n-gram table: give the folder that holds it")
            self._attach_table(i, tables)
        stands = nn.ModuleList(_Recorder(i == len(self.layers) - 1) for i in range(len(self.layers)))
        self.inner.layers = stands
        self.batches: List[torch.Tensor] = []
        self.passed: List[List[dict]] = []  # batch -> layer -> arguments
        for ids in rows.split(batch):
            h = self.embedding[ids].to(device)
            more = {"ple_input_ids": ids.to(device)} if getattr(text, "ple_layer_ids", None) else {}
            try:
                self.inner(inputs_embeds=h if finish is None else finish(h), use_cache=False, **more)
            except _Seen:
                pass
            self.batches.append(stands[0].hidden.cpu())
            # Texts of one length get equal masks and angles: keep the first batch's, and of the others only their ids.
            same = self.passed and self.batches[0].shape == self.batches[-1].shape
            self.passed.append([{**self.passed[0][i], **{k: v for k, v in s.kwargs.items() if k in more}} if same else s.kwargs for i, s in enumerate(stands)])
        rules = get_checkpoint_conversion_mapping(text.model_type) or []  # names that transformers changes when it loads
        renamed = [pair for r in rules if type(r) is WeightRenaming for pair in zip(r.source_patterns, r.target_patterns)]
        self.names: Dict[int, Dict[str, str]] = defaultdict(dict)  # layer -> its own parameter name -> name in the file
        for name in self.source.files:
            found = LAYER.match(name)
            if found and ".ngram_embedding." not in name:
                own = found[2]
                for pattern, target in renamed:
                    own = re.sub(pattern, target, f".{own}")[1:]
                self.names[int(found[1])][own] = name

    def _attach_table(self, i: int, tables: str) -> None:
        from water.runtime.base_checkpoint import OnDemandNgramEmbedding

        holder, files = self.layers[i].ple.ple_embedding, Checkpoint(tables).files
        prefix = next(k for k in files if f"layers.{i}." in k and ".ngram_embedding." in k).rsplit("shard_", 1)[0] + "shard_"
        rows, width = holder.ngram_embedding.weight.shape
        shards = sum(k.startswith(prefix) for k in files)
        holder.ngram_embedding = OnDemandNgramEmbedding(tables, files, prefix + "{shard}.weight", rows, width, rows // shards, self.device, self.dtype)

    def _fill(self, module: nn.Module, prefix: str) -> None:
        module.to_empty(device=self.device)
        module.load_state_dict({n: self.source.read(outside_layers(self.source.files, prefix + n)) for n, _ in module.named_parameters()})

    @torch.no_grad()
    def steps(self) -> Iterator[Tuple[nn.Module, Dict[str, str], Callable[[], Iterator[int]]]]:
        """Each layer with its weights, the names of its tensors, and a generator that applies it and yields token counts."""
        def tensors(i: int) -> Dict[str, torch.Tensor]:
            own = self.names[i]
            return _joined(dict(zip(own, readers.map(self.source.read, own.values()))))

        readers = ThreadPoolExecutor(8)
        reader = ThreadPoolExecutor(1)  # reads the next layer while this one runs
        coming = reader.submit(tensors, 0)
        for i, layer in enumerate(self.layers):
            here = coming.result()
            if i + 1 < len(self.layers):
                coming = reader.submit(tensors, i + 1)
            layer.to_empty(device=self.device)
            layer.load_state_dict(here)
            del here

            def run() -> Iterator[int]:
                for b, hidden in enumerate(self.batches):
                    out = layer(hidden.to(self.device), **self.passed[b][i])
                    self.batches[b] = (out[0] if isinstance(out, tuple) else out).cpu()
                    yield hidden.shape[0] * hidden.shape[1]

            yield layer, self.names[i], run
            layer.to("meta")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def outputs(self) -> Iterator[torch.Tensor]:
        """After the last layer: what the output head reads, batch by batch."""
        end = next(n for n in ("norm", "embedding_norm", "hyper_connection_mixer") if getattr(self.inner, n, None) is not None)
        module = getattr(self.inner, end)
        self._fill(module, f".{end}.")
        for hidden in self.batches:
            yield module(hidden.to(self.device))

    def head(self) -> Tuple[Optional[str], torch.Tensor]:
        """The output head, by its name in the file or without one when it is the embedding."""
        name = next((k for k in self.source.files if k.endswith("lm_head.weight")), None)
        return name, self.embedding if name is None else self.source.read(name)

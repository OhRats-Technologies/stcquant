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
from transformers import AutoConfig, AutoModel

from water.runtime.hub_tensors import HubTensors

OTHER = "vis|audio|^mtp\\."  # towers and prediction heads, which have layers of their own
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


def open_checkpoint(name: str):
    """A folder, or a Hugging Face repository whose tensors are read over the network when they are needed."""
    return Checkpoint(name) if os.path.isdir(name) else HubTensors(name)


def outside_layers(files: Iterable[str], suffix: str) -> str:
    """The one name outside the layers that ends in `suffix`."""
    found = [k for k in files if k.endswith(suffix) and not re.search(OTHER, k) and not LAYER.match(k)]
    if len(found) != 1:
        raise ValueError(f"{len(found)} tensors end in {suffix}, not one")
    return found[0]


class _Seen(Exception):
    """Ends the forward pass once every layer's arguments are known."""


class _Recorder(nn.Module):
    """Stands in for a layer, to learn what the model passes to it."""

    def __init__(self, layer: nn.Module, last: bool) -> None:
        super().__init__()
        self.layer, self.last, self.kwargs = layer, last, None

    def forward(self, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        self.kwargs = kwargs
        if self.last:
            raise _Seen
        return hidden


class StreamedModel:
    """`batches` holds the hidden states, on the host, of the text up to the last layer that ran."""

    def __init__(self, folder: str, rows: torch.Tensor, batch: int, device: torch.device, tables: Optional[str] = None) -> None:
        """`tables` is a folder with the n-gram table of a model that has one."""
        self.source, self.device = open_checkpoint(folder), device
        text = AutoConfig.from_pretrained(folder).get_text_config()
        text._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.inner = AutoModel.from_config(text, dtype=torch.bfloat16)
        # What a module computes from the config has no value on the meta device.
        self.inner.rotary_emb = type(self.inner.rotary_emb)(text).to(device)
        self.embedding_name = outside_layers(self.source.files, "embed_tokens.weight")
        self.embedding = self.source.read(self.embedding_name).to(torch.bfloat16)
        finish = getattr(self.inner.embed_tokens, "embed_norm", None)
        if finish is not None:
            self._fill(finish, "embed_norm.")
        self.batches: List[torch.Tensor] = []
        for ids in rows.split(batch):
            h = self.embedding[ids].to(device)
            self.batches.append((h if finish is None else finish(h)).cpu())
        self.layers, self.rows, self.batch = list(self.inner.layers), rows, batch
        self.table_layers = [int(i) - 1 for i in getattr(text, "ple_layer_ids", None) or []]
        self.tables = tables
        stands = nn.ModuleList(_Recorder(layer, i == len(self.layers) - 1) for i, layer in enumerate(self.layers))
        self.inner.layers = stands
        try:
            self.inner(inputs_embeds=self.batches[0].to(device), use_cache=False)
        except _Seen:
            pass
        self.passed = [s.kwargs for s in stands]
        self.names: Dict[int, Dict[str, str]] = defaultdict(dict)  # layer -> its own parameter name -> name in the file
        for name in self.source.files:
            found = LAYER.match(name)
            if found and ".ngram_embedding." not in name:
                self.names[int(found[1])][found[2]] = name

    def _fill(self, module: nn.Module, prefix: str) -> None:
        module.to_empty(device=self.device)
        module.load_state_dict({n: self.source.read(outside_layers(self.source.files, prefix + n)) for n, _ in module.named_parameters()})

    @torch.no_grad()
    def steps(self) -> Iterator[Tuple[nn.Module, Dict[str, str], Callable[[], Iterator[int]]]]:
        """Each layer with its weights, the names of its tensors, and a generator that applies it and yields token counts."""
        def tensors(i: int) -> Dict[str, torch.Tensor]:
            return {k: self.source.read(n) for k, n in self.names[i].items()}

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
                    out = layer(hidden.to(self.device), **self.passed[i])
                    self.batches[b] = (out[0] if isinstance(out, tuple) else out).cpu()
                    yield hidden.shape[0] * hidden.shape[1]

            yield layer, self.names[i], run
            layer.to("meta")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def outputs(self) -> Iterator[torch.Tensor]:
        """After the last layer: what the output head reads, batch by batch."""
        self._fill(self.inner.norm, ".norm.")
        for hidden in self.batches:
            yield self.inner.norm(hidden.to(self.device))

    def head(self) -> Tuple[Optional[str], torch.Tensor]:
        """The output head, by its name in the file or without one when it is the embedding."""
        name = next((k for k in self.source.files if k.endswith("lm_head.weight")), None)
        return name, self.embedding if name is None else self.source.read(name)

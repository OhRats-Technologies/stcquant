"""Single tensors of a Hugging Face repository, without downloading the files they are in."""

from __future__ import annotations

import json
import struct
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Tuple

import torch

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool, "U8": torch.uint8}
PIECE = 16 << 20  # bytes of one request
CONNECTIONS = 32
WAITS = (1, 4, 16)  # seconds before each new try of a request that failed


def read_range(url: str, first: int, last: int) -> bytes:
    from huggingface_hub.utils import build_hf_headers

    request = urllib.request.Request(url, headers={**build_hf_headers(), "Range": f"bytes={first}-{last}"})
    for wait in (*WAITS, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            if len(data) == last - first + 1:
                return data
            problem: Exception = OSError(f"{url} sent {len(data)} bytes of {last - first + 1}")
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            problem = e
        except OSError as e:
            problem = e
        if wait is None:
            raise problem
        print(f"[hub] {problem}, trying again in {wait} s", flush=True)
        time.sleep(wait)
    raise AssertionError


class HubTensors:
    def __init__(self, repo: str) -> None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        self.repo = repo
        self._headers: Dict[str, Tuple[int, dict]] = {}
        self._pool = ThreadPoolExecutor(CONNECTIONS)
        self.files: Dict[str, str]
        try:
            with open(hf_hub_download(repo, "model.safetensors.index.json"), encoding="utf-8") as f:
                self.files = json.load(f)["weight_map"]
        except EntryNotFoundError:  # one file needs no index
            single = "model.safetensors"
            self.files = {name: single for name in self._header(single)[1] if name != "__metadata__"}

    def _header(self, file: str) -> Tuple[int, dict]:
        """Where the data of a file starts, and what is in it."""
        from huggingface_hub import hf_hub_url

        if file not in self._headers:
            url = hf_hub_url(self.repo, file)
            size = struct.unpack("<Q", read_range(url, 0, 7))[0]
            self._headers[file] = (8 + size, json.loads(read_range(url, 8, 7 + size)))
        return self._headers[file]

    def entry(self, name: str) -> Tuple[str, int, dict]:
        """The address of a tensor's file, where its bytes start and end there, and its header."""
        from huggingface_hub import hf_hub_url

        file = self.files[name]
        base, header = self._header(file)
        return hf_hub_url(self.repo, file), base, header[name]

    def read_bytes(self, name: str) -> bytearray:
        url, base, entry = self.entry(name)
        start, end = (base + v for v in entry["data_offsets"])
        out = bytearray(end - start)

        def piece(at: int) -> None:
            stop = min(at + PIECE, end)
            out[at - start : stop - start] = read_range(url, at, stop - 1)

        list(self._pool.map(piece, range(start, end, PIECE)))
        return out

    def read(self, name: str) -> torch.Tensor:
        entry = self.entry(name)[2]
        return torch.frombuffer(self.read_bytes(name), dtype=DTYPES[entry["dtype"]]).view(entry["shape"])

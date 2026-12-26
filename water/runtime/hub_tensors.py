"""Single tensors of a Hugging Face repository, without downloading the files they are in."""

from __future__ import annotations

import json
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Tuple, TypeVar

import torch

T = TypeVar("T")
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool, "U8": torch.uint8}
PIECE = 32 << 20  # bytes of one request
CONNECTIONS = 16
WAITS = (2, 10, 60, 300)  # seconds before each new try of a request that failed, unless the server says how long


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


def storage_address(url: str) -> str:
    """Where the Hub keeps the file of `url`. The address is signed, and works for about an hour without the Hub."""
    from huggingface_hub.utils import build_hf_headers

    def ask() -> str:
        try:
            with urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, headers=build_hf_headers(), method="HEAD"), timeout=60):
                return url  # small files are not in the storage
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                return urllib.parse.urljoin(url, e.headers["Location"])
            raise

    return _again(ask, url)


def _again(attempt: Callable[[], T], what: str) -> T:
    """`attempt()`, repeated when the network or the server fails or asks to wait."""
    for wait in (*WAITS, None):
        try:
            return attempt()
        except urllib.error.HTTPError as e:
            if wait is None or (e.code < 500 and e.code != 429):
                raise
            problem: Exception = e
            told = e.headers.get("Retry-After", "")
            wait = max(wait, int(told)) if told.isdigit() else wait
        except OSError as e:
            if wait is None:
                raise
            problem = e
        print(f"[hub] {what.split('?')[0][-60:]}: {problem}, trying again in {wait} s", flush=True)
        time.sleep(wait)
    raise AssertionError


class HubTensors:
    def __init__(self, repo: str) -> None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        self.repo = repo
        self._headers: Dict[str, Tuple[int, dict]] = {}
        self._addresses: Dict[str, str] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(CONNECTIONS)
        self.files: Dict[str, str]
        try:
            with open(hf_hub_download(repo, "model.safetensors.index.json"), encoding="utf-8") as f:
                self.files = json.load(f)["weight_map"]
        except EntryNotFoundError:  # one file needs no index
            single = "model.safetensors"
            self.files = {name: single for name in self._header(single)[1] if name != "__metadata__"}

    def _read(self, file: str, first: int, last: int) -> bytes:
        """Bytes of a file. The Hub is asked once for each file, and again when its address no longer works."""
        from huggingface_hub import hf_hub_url

        def ask() -> bytes:
            with self._lock:
                if file not in self._addresses:
                    self._addresses[file] = storage_address(hf_hub_url(self.repo, file))
                address = self._addresses[file]
            try:
                with urllib.request.urlopen(urllib.request.Request(address, headers={"Range": f"bytes={first}-{last}"}), timeout=60) as r:
                    data = r.read()
            except urllib.error.HTTPError as e:
                if e.code != 403:
                    raise
                with self._lock:
                    if self._addresses.get(file) == address:
                        del self._addresses[file]
                raise ConnectionError("the address is out of date") from e
            if len(data) != last - first + 1:
                raise ConnectionError(f"{len(data)} bytes of {last - first + 1}")
            return data

        return _again(ask, file)

    def _header(self, file: str) -> Tuple[int, dict]:
        """Where the data of a file starts, and what is in it."""
        if file not in self._headers:
            size = struct.unpack("<Q", self._read(file, 0, 7))[0]
            self._headers[file] = (8 + size, json.loads(self._read(file, 8, 7 + size)))
        return self._headers[file]

    def entry(self, name: str) -> Tuple[str, int, dict]:
        """The file of a tensor, where the data starts in it, and the tensor's header."""
        file = self.files[name]
        base, header = self._header(file)
        return file, base, header[name]

    def read_bytes(self, name: str) -> bytearray:
        file, base, entry = self.entry(name)
        start, end = (base + v for v in entry["data_offsets"])
        out = bytearray(end - start)

        def piece(at: int) -> None:
            stop = min(at + PIECE, end)
            out[at - start : stop - start] = self._read(file, at, stop - 1)

        list(self._pool.map(piece, range(start, end, PIECE)))
        return out

    def read(self, name: str) -> torch.Tensor:
        entry = self.entry(name)[2]
        return torch.frombuffer(self.read_bytes(name), dtype=DTYPES[entry["dtype"]]).view(entry["shape"])

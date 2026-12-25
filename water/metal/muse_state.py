"""Saved caches of `MetalMuse` conversations, so a prompt that starts like an earlier one skips its prefill.

A state of n tokens holds the exact rows a new batch at n can see, the packed rows before them, and the drafter's
context. States live on disk because the model leaves no memory for them; writing one takes a fraction of a second.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from water.metal.dflash import MetalDFlash
from water.metal.muse import MetalMuse
from water.targets.metal_kv_synth import SEAL, pack_layout


class State(NamedTuple):
    path: str
    tokens: np.ndarray
    sealed: int
    oldest: int  # first position whose exact rows it holds


class StateStore:
    def __init__(self, folder: str, limit_bytes: int, model: MetalMuse, drafter: Optional[MetalDFlash], identity: str) -> None:
        """`identity` names everything a cache depends on; states of another identity are never read."""
        self.model, self.drafter, self.limit = model, drafter, limit_bytes
        key = f"format 2 {identity} rows={model.rows} ring={model.ring_rows} packed={model.packed_cache} drafter={drafter is not None}"
        self.folder = os.path.join(folder, hashlib.sha256(key.encode()).hexdigest()[:16])
        os.makedirs(self.folder, mode=0o700, exist_ok=True)
        self.states: List[State] = []  # least recently used first
        for name in os.listdir(self.folder):  # left by a save that was interrupted
            if name.endswith(".tmp") or name.endswith(".bin") and not os.path.exists(os.path.join(self.folder, name[:-4] + ".json")):
                os.remove(os.path.join(self.folder, name))
        for name in sorted((f for f in os.listdir(self.folder) if f.endswith(".json")), key=lambda f: os.path.getmtime(os.path.join(self.folder, f))):
            path = os.path.join(self.folder, name[:-5])
            with open(path + ".json") as f:
                meta = json.load(f)
            self.states.append(State(path, np.array(meta["tokens"], np.int64), meta["sealed"], meta["oldest"]))

    def _views(self, n: int, sealed: int) -> Iterator[np.ndarray]:
        """Host views of everything a state of n tokens holds, in file order."""
        m = self.model

        def ring(buf: Any, heads: int, rows: int, tail: int) -> Iterator[np.ndarray]:
            full = np.frombuffer(m.be.host_view(buf), np.uint16).reshape(heads, rows, -1)
            first, last = max(0, n - tail), n
            while first < last:  # at most two runs, split where the ring wraps
                stop = min(last, (first // rows + 1) * rows)
                for head in range(heads):
                    yield full[head, first % rows:first % rows + stop - first]
                first = stop

        heads = m.cfg["num_key_value_heads"]
        for layer in m.layers:
            for cache in (layer.k_cache, layer.v_cache):
                whole = layer.window == layer.rows and not layer.packed  # an exact full-attention layer needs every row
                yield from ring(cache, heads, layer.rows, n if whole else m.exact_tail + SEAL)
            for side, buf, sink in zip("kv", layer.packed, layer.sinks):
                if sealed:
                    yield np.frombuffer(m.be.host_view(sink), np.uint8)
                at, raw = pack_layout(m.rows, heads, side), np.frombuffer(m.be.host_view(buf), np.uint8)
                for i in range(3):
                    part = raw[at[i]:at[i + 1]].reshape(heads, -1)
                    for head in range(heads):
                        yield part[head, : part.shape[1] * sealed // m.rows]
        if self.drafter is not None:
            for layer in self.drafter.layers:
                for cache in (layer.k_cache, layer.v_cache):
                    yield from ring(cache, self.drafter.cfg["num_key_value_heads"], self.drafter.rows, self.drafter.cfg["sliding_window"])

    def _shared(self, prompt: Sequence[int], at_most: int) -> List[int]:
        """Tokens each state has in common with the start of `prompt`."""
        ids, out = np.asarray(prompt[:at_most]), []
        for state in self.states:
            n = min(len(ids), len(state.tokens))
            differ = np.flatnonzero(ids[:n] != state.tokens[:n])
            out.append(int(differ[0]) if len(differ) else n)
        return out

    def fork(self, prompt: Sequence[int], at_most: int) -> int:
        """Where `prompt` leaves the state it has most in common with, whether or not that state can continue there."""
        return max(self._shared(prompt, at_most), default=0)

    def longest(self, prompt: Sequence[int], at_most: int) -> Tuple[Optional[int], int]:
        """The state that saves most of `prompt`, and the tokens it saves. A state may run on past the shared part."""
        best, most, m = None, 0, self.model
        for i, (state, shared) in enumerate(zip(self.states, self._shared(prompt, at_most))):
            if shared > most and (state.oldest == 0 or shared - m.window >= state.oldest):
                best, most = i, shared
        return best, most

    def save(self, tokens: Sequence[int]) -> int:
        """Save the live cache, which holds `tokens`. Returns the bytes written, 0 if this state exists."""
        ids = np.asarray(tokens, np.int64)
        path = os.path.join(self.folder, hashlib.sha256(ids.tobytes()).hexdigest()[:24])
        if any(s.path == path for s in self.states):
            return 0
        m = self.model
        m.be.synchronize()  # the drafter may still be writing
        if m.packed_cache:
            m._seal_before(len(ids))  # a restored state cannot seal rows before its tail
        sealed = min(m.sealed, len(ids) // SEAL * SEAL)
        oldest = max(m.oldest, len(ids) - m.exact_tail - SEAL, 0)
        with open(path + ".tmp", "wb") as f:
            for view in self._views(len(ids), sealed):
                f.write(view.tobytes())
            size = f.tell()
        os.replace(path + ".tmp", path + ".bin")
        with open(path + ".json", "w") as f:
            json.dump({"tokens": ids.tolist(), "sealed": sealed, "oldest": oldest}, f)
        self.states.append(State(path, ids, sealed, oldest))
        while len(self.states) > 1 and sum(os.path.getsize(s.path + ".bin") for s in self.states) > self.limit:
            old = self.states.pop(0).path
            os.remove(old + ".json")
            os.remove(old + ".bin")
        return size

    def load(self, index: int) -> List[int]:
        """Replace the live cache with a state; returns its tokens."""
        state = self.states.pop(index)
        self.states.append(state)
        path, tokens, sealed, oldest = state
        self.model.be.synchronize()
        os.utime(path + ".json")
        with open(path + ".bin", "rb") as f:
            for view in self._views(len(tokens), sealed):
                if f.readinto(memoryview(view).cast("B") if view.flags.c_contiguous else view) != view.nbytes:
                    raise IOError(f"{path}.bin is shorter than its state")
            if f.read(1):
                raise IOError(f"{path}.bin is longer than its state")
        m = self.model
        m.high, m.sealed, m.oldest = len(tokens), sealed, oldest
        return tokens.tolist()

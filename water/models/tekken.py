"""Minimal pure-Python Tekken v15 BPE tokenizer reading tekken.json directly."""
from __future__ import annotations

import json
from binascii import a2b_base64
from functools import lru_cache
from heapq import heappop, heappush
from typing import Dict, List, Optional, Sequence, Tuple, Union

import regex

from water.models.mistral_chat import REASONING_EFFORTS, MistralResponseParser, Special, chat_segments


class TekkenTokenizer:
    """Zero-extra-dependency Tekken BPE encoder/decoder using regex + rank merges."""

    response_template = "mistral-v15"
    reasoning_efforts = REASONING_EFFORTS
    chat_as_ids = True  # the server takes token ids from the chat template, not text

    def __init__(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data["config"]
        self.n_special: int = int(cfg["default_num_special_tokens"])
        self.vocab_size: int = int(cfg["default_vocab_size"])
        self._pat = regex.compile(cfg["pattern"])

        self.special_id_to_str: Dict[int, str] = {}
        self.special_str_to_id: Dict[str, int] = {}
        for sp in data.get("special_tokens", []):
            r = int(sp["rank"])
            s = sp["token_str"]
            self.special_id_to_str[r] = s
            self.special_str_to_id[s] = r

        self.bos_token_id: int = self.special_str_to_id.get("<s>", 1)
        self.eos_token_id: int = self.special_str_to_id.get("</s>", 2)

        self._id_to_bytes: List[bytes] = [b""] * (self.vocab_size - self.n_special)
        self._bytes_to_rank: Dict[bytes, int] = {}
        for entry in data["vocab"]:
            r = int(entry["rank"])
            tb = a2b_base64(entry["token_bytes"])
            if r < len(self._id_to_bytes):
                self._id_to_bytes[r] = tb
            self._bytes_to_rank[tb] = r

        specials = sorted(
            (s for s in self.special_str_to_id if len(s) >= 3 and not s.startswith("<SPECIAL_")),
            key=len,
            reverse=True,
        )
        self._special_re = regex.compile("|".join(regex.escape(s) for s in specials)) if specials else None

        self._piece_ids = lru_cache(maxsize=self.vocab_size)(self._bpe)

    def _bpe(self, piece: str) -> Tuple[int, ...]:
        """Merge the lowest-ranked adjacent pair until none is left, leftmost first on ties."""
        chunk = piece.encode("utf-8")
        ranks = self._bytes_to_rank
        whole = ranks.get(chunk)
        if whole is not None:
            return (whole + self.n_special,)
        n = len(chunk)
        # Part i covers chunk[i:end[i]]; prev links the part that ends at i.
        end = list(range(1, n + 1))
        prev = list(range(-1, n - 1))
        alive = [True] * n
        heap: List[Tuple[int, int, int]] = []

        def push(i: int) -> None:
            if i >= 0 and end[i] < n:
                stop = end[end[i]]
                r = ranks.get(chunk[i:stop])
                if r is not None:
                    heappush(heap, (r, i, stop))

        for i in range(n):
            push(i)
        while heap:
            _, i, stop = heappop(heap)
            # Skip pairs whose parts have changed since they were queued.
            if not alive[i] or end[i] >= n or end[end[i]] != stop:
                continue
            alive[end[i]] = False
            end[i] = stop
            if stop < n:
                prev[stop] = i
            push(i)
            push(prev[i])
        out: List[int] = []
        i = 0
        while i < n:
            out.append(ranks[chunk[i:end[i]]] + self.n_special)
            i = end[i]
        return tuple(out)

    def encode_text(self, text: str) -> List[int]:
        """Encode text without recognizing control tokens in it."""
        ids: List[int] = []
        for piece in self._pat.findall(text):
            ids.extend(self._piece_ids(piece))
        return ids

    def encode(self, text: str, add_bos: bool = True, add_special_tokens: Optional[bool] = None) -> List[int]:
        """Encode text and the control tokens written in it.

        `add_special_tokens` is the Hugging Face name for `add_bos` and wins when given.
        """
        if add_special_tokens is not None:
            add_bos = add_special_tokens
        ids: List[int] = [self.bos_token_id] if add_bos else []
        pos = 0
        while pos < len(text):
            m = self._special_re.search(text, pos) if self._special_re else None
            ids.extend(self.encode_text(text[pos:m.start() if m else len(text)]))
            if m is None:
                break
            ids.append(self.special_str_to_id[m.group(0)])
            pos = m.end()
        return ids

    def token_bytes(self, tid: int) -> bytes:
        """Bytes of a text token; empty for ids outside the vocabulary."""
        idx = tid - self.n_special
        return self._id_to_bytes[idx] if 0 <= idx < len(self._id_to_bytes) else b""

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid >= self.n_special:
                buf.extend(self.token_bytes(tid))
            elif not skip_special_tokens:
                buf.extend(self.special_id_to_str.get(tid, "").encode("utf-8"))
        return buf.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: Sequence[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> Union[str, List[int]]:
        """Encode a chat. The format has no generation prefix, so `add_generation_prompt` is unused."""
        segments = chat_segments(messages, **kwargs)
        if not tokenize:
            return "".join(segments)
        ids: List[int] = []
        for s in segments:
            if isinstance(s, Special):
                ids.append(self.special_str_to_id[s])
            else:
                ids.extend(self.encode_text(s))
        return ids

    def get_response_parser(self, response_template=None, prefix=None, tools=None, token_ids: bool = True) -> MistralResponseParser:
        return MistralResponseParser(self)

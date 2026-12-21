"""Minimal pure-Python Tekken v15 BPE tokenizer reading tekken.json directly."""
from __future__ import annotations

import base64
import json
from typing import Dict, List

import regex


class TekkenTokenizer:
    """Zero-extra-dependency Tekken BPE encoder/decoder using regex + rank merges."""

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
            tb = base64.b64decode(entry["token_bytes"])
            if r < len(self._id_to_bytes):
                self._id_to_bytes[r] = tb
            self._bytes_to_rank[tb] = r

        specials = sorted(
            (s for s in self.special_str_to_id if len(s) >= 3 and not s.startswith("<SPECIAL_")),
            key=len,
            reverse=True,
        )
        self._special_re = regex.compile("|".join(regex.escape(s) for s in specials)) if specials else None

    def _bpe(self, chunk: bytes) -> List[int]:
        if len(chunk) == 1:
            return [chunk[0] + self.n_special]
        parts = [bytes([b]) for b in chunk]
        while len(parts) > 1:
            best_rank = 1 << 30
            best_i = -1
            for i in range(len(parts) - 1):
                r = self._bytes_to_rank.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            parts[best_i] = parts[best_i] + parts[best_i + 1]
            del parts[best_i + 1]
        return [self._bytes_to_rank[p] + self.n_special for p in parts]

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_bos else []
        pos = 0
        while pos < len(text):
            m = self._special_re.search(text, pos) if self._special_re else None
            end = m.start() if m else len(text)
            if end > pos:
                for piece in self._pat.findall(text[pos:end]):
                    ids.extend(self._bpe(piece.encode("utf-8")))
            if m:
                ids.append(self.special_str_to_id[m.group(0)])
                pos = m.end()
            else:
                break
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid < self.n_special:
                if not skip_special_tokens:
                    s = self.special_id_to_str.get(tid, "")
                    buf.extend(s.encode("utf-8"))
            else:
                idx = tid - self.n_special
                if 0 <= idx < len(self._id_to_bytes):
                    buf.extend(self._id_to_bytes[idx])
        return buf.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: List[Dict[str, object]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: object,
    ) -> str | List[int]:
        parts: List[str] = []
        sys_parts: List[str] = []
        for m in messages:
            role = str(m.get("role", ""))
            content = str(m.get("content", "") or "")
            if role == "system":
                sys_parts.append(content)
            elif role == "user":
                if sys_parts:
                    content = "\n\n".join(sys_parts) + "\n\n" + content
                    sys_parts.clear()
                parts.append(f"[INST]{content}[/INST]")
            elif role == "assistant":
                parts.append(f"{content}</s>")
        if sys_parts and not parts:
            parts.append(f"[INST]{'\n\n'.join(sys_parts)}[/INST]")
        text = "".join(parts)
        return self.encode(text, add_bos=True) if tokenize else text

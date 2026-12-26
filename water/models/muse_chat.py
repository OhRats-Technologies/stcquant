"""Muse Glimmer's chat format for an OpenAI-style API: prompts from messages, and messages from generated tokens.

A model turn is a run of messages `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`, the last closed by `<|eot|>`.
RECIPIENT is `self` for reasoning, `commentary` or `user` for text, or the name of a tool.
"""

from __future__ import annotations

import html
import json
import re
import uuid
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# A closing tag counts only where the format goes on, so a file that contains these tags can be written.
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:invoke>(?=\s*(?:<atem:invoke\b|</atem:function_calls>\s*$|$))', re.S)
_PARAMETER = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*>(.*?)</atem:parameter>(?=\s*(?:<atem:parameter\b|$))', re.S)
_SPECIAL = re.compile(r"(<\|[a-z_0-9]+\|>)")
REMEMBERED = 4096  # turns whose generated tokens are kept
WINDOW = 64  # tokens decoded together at most, unless a character is still open


def _types(schema: Any) -> set:
    if not isinstance(schema, dict):
        return set()
    kind = schema.get("type")
    found = set(kind) if isinstance(kind, list) else {kind} if kind else set()
    for option in (schema.get("anyOf") or []) + (schema.get("oneOf") or []) + (schema.get("allOf") or []):
        found |= _types(option)
    if not found and any(isinstance(value, str) for value in schema.get("enum") or []):
        found.add("string")
    return found


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def argument(text: str, schema: Any) -> Any:
    """A parameter's value. Text stays text where the tool takes a string, even if it looks like JSON."""
    kinds = _types(schema)
    if "string" in kinds and not (text == "null" and "null" in kinds):
        return text
    try:
        return json.loads(text, parse_constant=_no_constant)
    except ValueError:
        return text


def parse_calls(body: str, tools: List[dict]) -> List[Tuple[str, Dict[str, Any]]]:
    schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools}
    return [(html.unescape(name), {html.unescape(k): argument(v, schemas.get(html.unescape(name), {}).get(html.unescape(k)))
                                   for k, v in _PARAMETER.findall(inner)}) for name, inner in _INVOKE.findall(body)]


class TurnParser:
    """Turns generated tokens into OpenAI message deltas."""

    def __init__(self, decode: Callable[[List[int]], str], special: Dict[str, int], tools: List[dict]) -> None:
        self._decode, self._special, self._tools = decode, special, tools
        self._header: Optional[List[int]] = []  # tokens of the open header, None inside a body
        self._recipient = ""
        self._body: List[int] = []
        self._window: List[int] = []  # tokens decoded together, so a split character is held back
        self._shown = ""
        self.tokens: List[int] = []  # everything the model wrote
        self.text, self.reasoning, self.calls = "", "", []

    def _piece(self, final: bool) -> str:
        text = self._decode(self._window)
        if text.endswith("\ufffd") and not final:
            return ""
        new = text[len(self._shown):]
        self._shown = text
        if text.endswith("\n") or len(self._window) >= WINDOW and not text.endswith("\ufffd"):  # keep the window short
            self._window, self._shown = [], ""
        return new

    def _delta(self, final: bool) -> Iterator[dict]:
        if self._recipient not in ("self", "user", "commentary"):
            return
        new = self._piece(final)
        if new and self._recipient == "self":
            self.reasoning += new
            yield {"reasoning_content": new}
        elif new:
            self.text += new
            yield {"content": new}

    def feed(self, token: int) -> Iterator[dict]:
        self.tokens.append(token)
        if token == self._special["<|start|>"]:
            self._header = []
        elif token == self._special["<|message|>"] and self._header is not None:
            to = re.search(r"to=(\S+)", self._decode(self._header))
            self._recipient, self._header = to.group(1) if to else "user", None
            self._body, self._window, self._shown = [], [], ""
        elif token == self._special["<|eom|>"]:
            yield from self.finish()
        elif self._header is not None:
            self._header.append(token)
        else:
            self._body.append(token)
            self._window.append(token)
            yield from self._delta(final=False)

    def finish(self) -> Iterator[dict]:
        """Close the open message: at its end token, or when generation stopped."""
        if self._header is not None:
            return
        yield from self._delta(final=True)
        if self._recipient not in ("self", "user", "commentary"):
            body = self._decode(self._body)
            calls = parse_calls(body, self._tools)
            if not calls and body:  # cut off or malformed: shown, so that the turn does not end in silence
                self.text += body
                yield {"content": body}
            for name, arguments in calls:
                call = {"id": f"call_{uuid.uuid4().hex[:16]}", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                yield {"tool_calls": [{"index": len(self.calls), **call}]}
                self.calls.append(call)
        self._header = []


class MuseChat:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.special = {name: tokenizer.convert_tokens_to_ids(name) for name in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")}
        # The model may spell a text in other tokens than the tokenizer would, and clients may drop its reasoning. Both
        # would make the next prompt differ from the cache, so what the model wrote is put back word for word.
        self._turns: "OrderedDict[str, List[int]]" = OrderedDict()  # a turn as the template prints it -> its tokens
        self._messages: "OrderedDict[str, dict]" = OrderedDict()

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def parser(self, tools: List[dict]) -> TurnParser:
        return TurnParser(self.decode, self.special, tools)

    def _render(self, messages: List[dict], tools: List[dict], effort: Optional[str], prompt: bool) -> List[str]:
        chosen = {} if effort is None else {"reasoning_effort": effort}
        text = self.tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=prompt, **chosen)
        return [part for part in _SPECIAL.split(text) if part]

    @staticmethod
    def _key(message: dict, position: int) -> str:
        """Calls have unique ids. Short texts repeat, so a text also needs its place in the conversation."""
        calls = message.get("tool_calls") or []
        return calls[0]["id"] if calls else f"{position}:" + str(message.get("content") or "").strip()

    def _clean(self, message: Any, position: int) -> dict:
        """The message as the template wants it: arguments parsed, text parts joined, what the client dropped restored."""
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise ValueError(f"message {position} is not an object with a role")
        out = {k: v for k, v in message.items() if v is not None}
        if isinstance(out.get("content"), list):
            if any(not isinstance(p, dict) or p.get("type") not in ("text", "input_text", "output_text") for p in out["content"]):
                raise ValueError(f"message {position}: this server takes text only")
            out["content"] = "".join(part.get("text") or "" for part in out["content"])
        if out["role"] == "assistant":
            calls = []
            for call in out.get("tool_calls") or []:
                arguments = call["function"].get("arguments") or "{}"
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                calls.append({**call, "function": {**call["function"], "arguments": arguments}})
            if calls:
                out["tool_calls"] = calls
            kept = self._messages.get(self._key(out, position)) if calls or out.get("content") else None
            for key in ("content", "reasoning_content") if kept else ():
                returned = out.get(key) or (out.get("reasoning") if key == "reasoning_content" else None) or ""
                if kept[key] and returned.strip() in ("", kept[key].strip()):
                    out[key] = kept[key]
        return out

    def encode(self, messages: List[dict], tools: List[dict], effort: Optional[str]) -> Tuple[List[int], int]:
        """The prompt, and its length up to the end of the system message."""
        parts = self._render([self._clean(m, i) for i, m in enumerate(messages)], tools, effort, prompt=True)
        ids: List[int] = []
        system_end = at = 0
        while at < len(parts):
            if parts[at] == "<|start|>" and parts[at + 1].startswith("assistant") and "<|eot|>" in parts[at:]:
                end = parts.index("<|eot|>", at)
                known = self._turns.get("".join(parts[at:end]))
                if known is not None:
                    ids += known
                    at = end
            ids += self.tokenizer.encode(parts[at], add_special_tokens=False)
            if parts[at] == "<|eot|>" and not system_end:
                system_end = len(ids)
            at += 1
        return ids, system_end

    def remember(self, parser: TurnParser, tools: List[dict], effort: Optional[str], position: int) -> None:
        """Keep a finished turn, so that `encode` reproduces its tokens when it comes back as message `position`."""
        if not (parser.text.strip() or parser.calls):
            return
        message = {"role": "assistant", "content": parser.text, "reasoning_content": parser.reasoning}
        if parser.calls:
            message["tool_calls"] = parser.calls
        self._messages[self._key(message, position)] = {"content": parser.text, "reasoning_content": parser.reasoning}
        parts = self._render([{"role": "user", "content": "-"}, self._clean(message, position)], tools, effort, prompt=False)
        turn = parts[parts.index("-") + 2:]  # after the user's text and its end token
        if turn[-1] == "<|eot|>":
            self._turns["".join(turn[:-1])] = self.tokenizer.encode("<|start|>assistant", add_special_tokens=False) + parser.tokens
        for kept in (self._turns, self._messages):
            while len(kept) > REMEMBERED:
                kept.popitem(last=False)

"""Mistral Tekken v15 chat encoding and token-level parsing of reasoning and tool calls.

Control tokens are emitted by id. Message text is encoded as plain text, so a user or a tool result
that contains "[INST]" cannot open a turn.
"""
from __future__ import annotations

import codecs
import json
from typing import Dict, List, Optional, Sequence, Tuple, Union

REASONING_EFFORTS = {"low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


class Special(str):
    """A control token, as opposed to message text."""


Segment = Union[Special, str]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _text(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Message content must be text or a list of parts.")
    out: List[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in ("text", "input_text", "output_text"):
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            raise ValueError(f"This model accepts text only, but a message has a {kind!r} part.")
        out.append(str(part.get("text") or ""))
    return "".join(out)


def _arguments(call: dict) -> str:
    args = (call.get("function") or {}).get("arguments")
    if isinstance(args, str):
        return args if args.strip() else "{}"
    return _json(args if args is not None else {})


def _order_results(results: List[dict], calls: List[dict]) -> List[dict]:
    """Follow the order of the calls when every result id names exactly one call and one result."""
    call_ids = [c.get("id") for c in calls]
    ids = [r.get("tool_call_id") for r in results]
    if any(not i or call_ids.count(i) != 1 or ids.count(i) != 1 for i in ids):
        return results
    return sorted(results, key=lambda r: call_ids.index(r["tool_call_id"]))


def _json_schema(response_format: Optional[dict]) -> Optional[dict]:
    kind = (response_format or {}).get("type", "text")
    if kind == "text":
        return None
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind == "json_schema":
        return response_format["json_schema"]["schema"]
    raise ValueError(f"Unsupported response_format type {kind!r}.")


def chat_segments(
    messages: Sequence[dict],
    tools: Optional[Sequence[dict]] = None,
    reasoning_effort: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
    preserve_thinking: bool = False,
    response_format: Optional[dict] = None,
) -> List[Segment]:
    """Render OpenAI chat messages in the v15 order: tools and settings precede the first user turn."""
    effort = "low" if enable_thinking is False else REASONING_EFFORTS.get(reasoning_effort or "high")
    if effort is None:
        raise ValueError(f"Unsupported reasoning effort {reasoning_effort!r}; use low, high or max.")
    schema = _json_schema(response_format)
    out: List[Segment] = [Special("<s>")]

    def block(name: str, text: str) -> None:
        out.extend((Special(f"[{name}]"), text, Special(f"[/{name}]")))

    roles = ["system" if m.get("role") == "developer" else m.get("role") for m in messages]
    last_user = max((i for i, r in enumerate(roles) if r == "user"), default=-1)
    seen_user = False
    calls: List[dict] = []
    i = 0
    while i < len(messages):
        role = roles[i]
        j = i + 1
        while j < len(messages) and roles[j] == role and role != "system":
            j += 1
        group = messages[i:j]
        if role == "system":
            block("SYSTEM_PROMPT", _text(group[0].get("content")))
        elif role == "user":
            if not seen_user:
                seen_user = True
                if tools:
                    declared = []
                    for tool in tools:
                        fn = tool["function"]
                        declared.append({
                            "type": tool.get("type") or "function",
                            "function": {
                                "name": fn["name"],
                                "description": fn.get("description") or "",
                                "parameters": fn.get("parameters") or {},
                            },
                        })
                    block("AVAILABLE_TOOLS", _json(declared))
                settings = {} if schema is None else {"json_schema": schema}
                block("MODEL_SETTINGS", _json({**settings, "reasoning_effort": effort}))
            block("INST", "\n\n".join(t for t in (_text(m.get("content")) for m in group) if t))
        elif role == "assistant":
            texts: List[str] = []
            calls = []
            for k, m in enumerate(group, start=i):
                thought = m.get("reasoning_content")
                if thought and (preserve_thinking or k > last_user):
                    if texts:
                        out.append("\n\n".join(texts))
                        texts = []
                    block("THINK", str(thought))
                text = _text(m.get("content"))
                if text:
                    texts.append(text)
                calls = calls + list(m.get("tool_calls") or [])
            out.append("\n\n".join(texts))
            for call in calls:
                out.extend((Special("[TOOL_CALLS]"), str(call["function"]["name"]), Special("[ARGS]"), _arguments(call)))
            out.append(Special("</s>"))
        elif role == "tool":
            for m in _order_results(list(group), calls):
                block("TOOL_RESULTS", _text(m.get("content")))
        else:
            raise ValueError(f"Unsupported message role {role!r}.")
        i = j
    return [s for s in out if s]


class MistralResponseParser:
    """Split generated ids into reasoning, content and tool calls while they stream.

    A call is reported when it is complete. A call without a JSON object as arguments stays in the
    content. Text after the calls is dropped: there the model predicts a tool result.
    """

    initial_events: List[dict] = []

    def __init__(self, tokenizer) -> None:
        self.tok = tokenizer
        ids = tokenizer.special_str_to_id
        self._think, self._end_think = ids["[THINK]"], ids["[/THINK]"]
        self._call, self._args, self._eos = ids["[TOOL_CALLS]"], ids["[ARGS]"], ids["</s>"]
        self._mode = "content"  # content, reasoning_content, name, args, done
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._name: List[int] = []
        self._arg_ids: List[int] = []
        self._calls: List[dict] = []

    def _flush(self, events: List[dict]) -> None:
        self._chunk(self._utf8.decode(b"", final=True), events)
        self._utf8.reset()

    def _chunk(self, text: str, events: List[dict]) -> None:
        if text and self._mode in ("content", "reasoning_content"):
            if events and events[-1]["type"] == "region_chunk" and events[-1]["field"] == self._mode:
                events[-1]["text"] += text
            else:
                events.append({"type": "region_chunk", "field": self._mode, "text": text})

    def _close_call(self, events: List[dict]) -> None:
        if self._mode not in ("name", "args"):
            return
        name, args = self.tok.decode(self._name), self.tok.decode(self._arg_ids)
        try:
            valid = self._mode == "args" and bool(name.strip()) and isinstance(json.loads(args), dict)
        except ValueError:
            valid = False
        if valid:
            call = {"function": {"name": name.strip(), "arguments": args.strip()}}
            self._calls.append(call)
            events.append({"type": "region_close", "field": "tool_calls", "value": call})
        else:
            text = "[TOOL_CALLS]" + name + ("[ARGS]" + args if self._mode == "args" else "")
            self._mode = "content"
            self._chunk(text, events)
        self._mode = "done"

    def feed(self, ids: Sequence[int]) -> List[dict]:
        events: List[dict] = []
        for t in ids:
            if t >= self.tok.n_special:
                if self._mode == "name":
                    self._name.append(t)
                elif self._mode == "args":
                    self._arg_ids.append(t)
                elif self._mode != "done":
                    self._chunk(self._utf8.decode(self.tok.token_bytes(t)), events)
                continue
            if t == self._args and self._mode == "name":
                self._mode = "args"
            elif t in (self._call, self._eos):
                self._flush(events)
                self._close_call(events)
                self._name, self._arg_ids = [], []
                self._mode = "name" if t == self._call else "done"
            elif t in (self._think, self._end_think) and self._mode in ("content", "reasoning_content"):
                self._flush(events)
                self._mode = "reasoning_content" if t == self._think else "content"
        return events

    def finalize(self) -> Tuple[Dict[str, object], List[dict]]:
        events: List[dict] = []
        self._flush(events)
        self._close_call(events)
        return {"tool_calls": self._calls}, events

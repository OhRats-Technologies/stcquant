"""OpenAI-compatible chat message normalization, tool-calling prompts, and response parsing."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import uuid
from typing import Dict, List, Optional, Tuple, Union
from urllib.parse import unquote


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def _split_reasoning(text: str, open_think: bool = False) -> Tuple[str, str]:
    """Split <think>...</think> or Muse to=self reasoning traces into (reasoning_content, content).

    `open_think`: the prompt already ended with <think>, so the text starts inside the trace.
    """
    if open_think or text.lstrip().startswith(THINK_OPEN):
        trace = text.lstrip()
        trace = trace[len(THINK_OPEN):] if trace.startswith(THINK_OPEN) else trace
        reasoning, _, rest = trace.partition(THINK_CLOSE)
        return reasoning.strip(), rest.lstrip()
    if text.startswith("thought\n") and "\n\n" in text:
        r, rest = text[len("thought\n"):].split("\n\n", 1)
        return r.strip(), rest.lstrip()
    return "", text


def _complete_prefix(text: str) -> str:
    """`text` without a tail that later tokens may still change: part of a think tag or of a character."""
    text = text.rstrip("\ufffd")
    for tag in (THINK_OPEN, THINK_CLOSE):
        for n in range(len(tag) - 1, 0, -1):
            if text.endswith(tag[:n]):
                return text[:-n]
    return text


def _prompt_opens_thinking(tokenizer, prompt_ids: List[int]) -> bool:
    return bool(prompt_ids) and tokenizer.decode(prompt_ids[-8:]).rstrip().endswith(THINK_OPEN)


def _normalize_tool_arguments(args: object) -> dict:
    if isinstance(args, dict):
        return args
    if args is None:
        return {}
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
        except Exception:
            return {"_raw": args}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {"value": args}


def _prepare_messages_and_tools(body: dict) -> Tuple[List[dict], List[dict]]:
    raw_tools = body.get("tools")
    tool_choice = body.get("tool_choice")
    tools: List[dict] = []
    if isinstance(raw_tools, list) and tool_choice != "none":
        for tool in raw_tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function", tool)
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn.get("name"):
                continue
            if "function" in tool:
                tools.append(tool)
            else:
                tools.append({"type": "function", "function": dict(fn)})

    messages: List[dict] = []
    call_names: Dict[str, str] = {}
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        raw_messages = []
    for raw in raw_messages:
        if not isinstance(raw, dict):
            continue
        msg = dict(raw)
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                norm_tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    tc2 = dict(tc)
                    fn = dict(tc2.get("function") or {})
                    fn["arguments"] = _normalize_tool_arguments(fn.get("arguments"))
                    tc2["function"] = fn
                    if not tc2.get("type"):
                        tc2["type"] = "function"
                    if isinstance(tc2.get("id"), str) and isinstance(fn.get("name"), str):
                        call_names[tc2["id"]] = fn["name"]
                    norm_tcs.append(tc2)
                msg["tool_calls"] = norm_tcs
        elif role == "tool":
            if not msg.get("name") and isinstance(msg.get("tool_call_id"), str):
                msg["name"] = call_names.get(msg["tool_call_id"]) or "tool"
            if not msg.get("name"):
                msg["name"] = "tool"
        messages.append(msg)
    return messages, tools


def extract_images_from_messages(messages: List[dict]) -> List[str]:
    """Collect image URLs / data URIs in exact message order from OpenAI chat messages."""
    urls: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "image_url":
                iu = part.get("image_url")
                if isinstance(iu, dict) and isinstance(iu.get("url"), str) and iu["url"]:
                    urls.append(iu["url"])
                elif isinstance(iu, str) and iu:
                    urls.append(iu)
            elif ptype in ("image", "input_image"):
                val = part.get("image") or part.get("image_url") or part.get("url")
                if isinstance(val, dict) and isinstance(val.get("url"), str) and val["url"]:
                    urls.append(val["url"])
                elif isinstance(val, str) and val:
                    urls.append(val)
    return urls


def expand_image_placeholders(
    prompt_text: str,
    image_token_counts: List[int],
    start_tok: str = "<|image_start|>",
    patch_tok: str = "<|patch|>",
    end_tok: str = "<|image_end|>",
) -> str:
    """Replace each image slot emitted by the chat template with the full token run.

    Some templates already emit the start and end tokens around the slot; they are not repeated.
    """
    if not image_token_counts:
        return prompt_text
    parts = prompt_text.split(patch_tok)
    if len(parts) - 1 != len(image_token_counts):
        raise ValueError(
            f"Image placeholder mismatch: template emitted {len(parts) - 1} {patch_tok!r} "
            f"tokens, but request has {len(image_token_counts)} images."
        )
    out = [parts[0]]
    for count, tail in zip(image_token_counts, parts[1:]):
        if not out[-1].endswith(start_tok):
            out.append(start_tok)
        out.append(patch_tok * int(count))
        if not tail.startswith(end_tok):
            out.append(end_tok)
        out.append(tail)
    return "".join(out)


_LOCAL_VIDEO_RE = re.compile(
    r"""(?:'((?:file://)?/[^']+\.(?:mp4|webm|mov|mkv|m4v))'|"((?:file://)?/[^"]+\.(?:mp4|webm|mov|mkv|m4v))"|(?:file://)?(/(?:[^\s"'<>()\[\]]+\.(?:mp4|webm|mov|mkv|m4v))))""",
    re.IGNORECASE,
)


def promote_linked_videos(messages: List[dict]) -> List[dict]:
    """Promote existing local video file links in user messages into video_url parts.

    Handles clients like OpenCode that pass attached videos as plain paths, quoted paths
    with spaces, or file:// URLs. Only checks user-role messages and existing files.
    """
    out: List[dict] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            out.append(msg)
            continue
        content = msg.get("content")
        found: List[str] = []
        seen = set()

        def _scan_text(txt: str) -> None:
            for m in _LOCAL_VIDEO_RE.finditer(txt):
                raw_cand = m.group(1) or m.group(2) or m.group(3)
                if raw_cand.startswith("file://"):
                    raw_cand = raw_cand[len("file://"):]
                cand = unquote(raw_cand)
                if cand not in seen and os.path.isfile(cand):
                    seen.add(cand)
                    found.append(cand)

        if isinstance(content, str):
            _scan_text(content)
            if found:
                new_parts: List[dict] = [{"type": "text", "text": content}]
                for p in found:
                    new_parts.append({"type": "video_url", "video_url": {"url": p}})
                msg2 = dict(msg)
                msg2["content"] = new_parts
                out.append(msg2)
                continue
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                    _scan_text(str(part.get("text", "")))
            already = {
                str((part.get("video_url") or {}).get("url") if isinstance(part.get("video_url"), dict) else part.get("video_url") or part.get("video") or "")
                for part in content
                if isinstance(part, dict) and part.get("type") in ("video", "input_video", "video_url")
            }
            extra = [p for p in found if p not in already and f"file://{p}" not in already]
            if extra:
                new_parts = list(content)
                for p in extra:
                    new_parts.append({"type": "video_url", "video_url": {"url": p}})
                msg2 = dict(msg)
                msg2["content"] = new_parts
                out.append(msg2)
                continue
        out.append(msg)
    return out


def extract_videos_from_messages(messages: List[dict]) -> List[str]:
    """Collect video URLs / data URIs / paths in exact message order from OpenAI chat messages."""
    urls: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "video_url":
                vu = part.get("video_url")
                if isinstance(vu, dict) and isinstance(vu.get("url"), str) and vu["url"]:
                    urls.append(vu["url"])
                elif isinstance(vu, str) and vu:
                    urls.append(vu)
            elif ptype in ("video", "input_video"):
                val = part.get("video") or part.get("video_url") or part.get("url")
                if isinstance(val, dict) and isinstance(val.get("url"), str) and val["url"]:
                    urls.append(val["url"])
                elif isinstance(val, str) and val:
                    urls.append(val)
    return urls


def expand_video_placeholders(
    prompt_text: str,
    video_metas: List[dict],
    start_tok: str = "<|vid_start|>",
    video_tok: str = "<|video|>",
    sep_tok: str = "<|vid_frame_separator|>",
    end_tok: str = "<|vid_end|>",
) -> str:
    """Replace each `<|video|>` emitted by the chat template with timestamped frame token runs."""
    if not video_metas:
        return prompt_text
    parts = prompt_text.split(video_tok)
    if len(parts) - 1 != len(video_metas):
        raise ValueError(
            f"Video placeholder mismatch: template emitted {len(parts) - 1} {video_tok!r} "
            f"tokens, but request has {len(video_metas)} videos."
        )
    out = [parts[0]]
    for meta, tail in zip(video_metas, parts[1:]):
        n_groups = int(meta["n_groups"])
        tokens_per_group = int(meta["tokens_per_group"])
        timestamps = list(meta["timestamps"])
        ts_fmt = str(meta.get("timestamp_format", "Time: {timestamp:.1f}s"))
        out.append(start_tok)
        for g in range(n_groups):
            ts = timestamps[g] if g < len(timestamps) else (timestamps[-1] if timestamps else 0.0)
            out.append(ts_fmt.format(timestamp=ts))
            out.append(video_tok * tokens_per_group)
            out.append(sep_tok if g < n_groups - 1 else end_tok)
        out.append(tail)
    return "".join(out)


def _requested_effort(body: dict) -> Optional[str]:
    raw = body.get("reasoning_effort")
    if raw is None and isinstance(body.get("reasoning"), dict):
        raw = body["reasoning"].get("effort")
    return raw.strip().lower() if isinstance(raw, str) else None


def extract_reasoning_effort(body: dict) -> Optional[str]:
    """Extract reasoning effort from OpenAI `reasoning_effort` or `reasoning: {effort}`."""
    eff = _requested_effort(body)
    if eff in ("low", "medium", "high", "xhigh", "max"):
        return eff
    # The least that a template without a thinking switch can do.
    return "low" if eff in ("none", "minimal", "off") else None


def _template_options(tokenizer, body: dict) -> dict:
    """Chat template variables of a request. An effort also sets the thinking switch some templates have
    instead of levels; `chat_template_kwargs` and then top-level fields override it."""
    options: dict = {}
    effort = extract_reasoning_effort(body)
    if effort is not None:
        options["enable_thinking"] = _requested_effort(body) not in ("none", "off")
        if not options["enable_thinking"] and "enable_thinking" in str(getattr(tokenizer, "chat_template", "")):
            effort = None  # the switch says it all, and Qwen4 rejects an effort beside it
        elif effort == "max" and "max" not in getattr(tokenizer, "reasoning_efforts", ()):
            effort = "xhigh"
        options["reasoning_effort"] = effort
    extra = body.get("chat_template_kwargs")
    extra = extra if isinstance(extra, dict) else {}
    if getattr(tokenizer, "chat_as_ids", False):  # takes only these
        extra = {k: extra.get(k) for k in ("enable_thinking", "preserve_thinking", "response_format")}
        options["response_format"] = body.get("response_format")
    options.update({k: v for k, v in extra.items() if v is not None})
    options.update({k: body[k] for k in ("enable_thinking", "preserve_thinking") if body.get(k) is not None})
    return {k: v for k, v in options.items() if v is not None}


def _plain_transcript(messages: List[dict]) -> str:
    """Message texts joined by newlines, for a base model without a chat template."""
    parts = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
        if c:
            parts.append(str(c))
    return "\n".join(parts)


def _render_chat_prompt(tokenizer, messages: List[dict], tools: List[dict], body: dict) -> Union[str, List[int]]:
    """Render the chat as text, or as token ids for a tokenizer that sets `chat_as_ids`."""
    options = _template_options(tokenizer, body)
    if tools:
        options["tools"] = tools
    if getattr(tokenizer, "chat_as_ids", False):
        return tokenizer.apply_chat_template(messages, tokenize=True, **options)
    if not getattr(tokenizer, "chat_template", None):
        return _plain_transcript(messages)
    try:
        return tokenizer.apply_chat_template(messages, **{**options, "tokenize": False, "add_generation_prompt": True})
    except Exception as exc:
        raise ValueError(f"The chat template rejected the request: {exc}") from exc


def reply_opening_token(tokenizer) -> Optional[int]:
    """First token the chat template writes to open a reply, or None if it opens none."""
    if getattr(tokenizer, "chat_as_ids", False) or not getattr(tokenizer, "chat_template", None):
        return None
    turn = [{"role": "user", "content": "x"}]
    asked, opened = (tokenizer.apply_chat_template(turn, tokenize=False, add_generation_prompt=g) for g in (False, True))
    if not opened.startswith(asked) or opened == asked:
        return None
    return int(tokenizer.encode(opened[len(asked):], add_special_tokens=False)[0])


def _has_response_parser(tokenizer) -> bool:
    return bool(getattr(tokenizer, "response_template", None)) and hasattr(tokenizer, "get_response_parser")


def _make_tool_call(raw: dict, call_id: str) -> dict:
    fn = raw.get("function", {}) if isinstance(raw, dict) else {}
    name = fn.get("name", "") if isinstance(fn, dict) else ""
    args = fn.get("arguments", {}) if isinstance(fn, dict) else {}
    if isinstance(args, str):
        arg_str = args if args.strip() else "{}"
    else:
        arg_str = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": str(name), "arguments": arg_str},
    }


def _parse_generated_message(
    engine, prompt_ids: List[int], tools: List[dict], out_ids: List[int], max_tokens: int = 0
) -> Tuple[dict, str]:
    tokenizer = engine.tokenizer
    if _has_response_parser(tokenizer):
        adapter = _OpenAIStreamAdapter(tokenizer, prompt_ids, tools)
        deltas: List[dict] = []
        deltas.extend(adapter.initial_deltas())
        deltas.extend(adapter.feed(out_ids))
        final_deltas, finish_reason = adapter.finalize()
        deltas.extend(final_deltas)
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls: List[dict] = []
        for delta in deltas:
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                tc2 = dict(tc)
                tc2.pop("index", None)
                tool_calls.append(tc2)
        if content_parts or reasoning_parts or tool_calls:
            msg: dict = {"role": "assistant"}
            content = "".join(content_parts)
            if tool_calls:
                msg["tool_calls"] = tool_calls
                msg["content"] = content if content else None
            else:
                msg["content"] = content
            reasoning = "".join(reasoning_parts)
            if reasoning:
                msg["reasoning_content"] = reasoning
            finish = "tool_calls" if tool_calls else finish_reason
            if finish == "stop" and max_tokens and len(out_ids) >= max_tokens:
                finish = "length"
            return msg, finish

    raw_text = tokenizer.decode(out_ids, skip_special_tokens=True)
    reasoning, content = _split_reasoning(raw_text, _prompt_opens_thinking(tokenizer, prompt_ids))
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    finish = "length" if max_tokens and len(out_ids) >= max_tokens else "stop"
    return msg, finish


def _schema_typed_template(template: dict) -> dict:
    """Response template that leaves tool arguments as raw text and keeps commentary messages.

    The published Muse template JSON-decodes every argument, so a string argument holding JSON (a
    package.json passed to a write tool) became an object. With raw text, the parser casts each
    argument from the tool's JSON schema. Its content field also matches only `to=user`, which
    dropped the `to=commentary` text sent before tool calls.
    """
    out = copy.deepcopy(template)
    fields = out.get("fields", {})
    args = (fields.get("tool_calls") or {}).get("content_args") or {}
    if (args.get("value_parser") or {}).get("name") == "json":
        del args["value_parser"]
    content = fields.get("content") or {}
    if content.get("open_pattern") == r"to=user<\|message\|>":
        content["open_pattern"] = r"to=(?:user|commentary)<\|message\|>"
    return out


class _OpenAIStreamAdapter:
    """Turn generated token batches into OpenAI delta chunks using the tokenizer response template."""

    def __init__(self, tokenizer, prompt_ids: List[int], tools: List[dict]):
        self.tokenizer = tokenizer
        self.raw_ids: List[int] = []
        self.sent = {"reasoning_content": 0, "content": 0}  # characters streamed without a parser
        self.open_think = _prompt_opens_thinking(tokenizer, prompt_ids)
        self.parser = None
        self.tool_index = 0
        self.has_tool_calls = False
        if _has_response_parser(tokenizer) and prompt_ids:
            template = tokenizer.response_template
            self.parser = tokenizer.get_response_parser(
                _schema_typed_template(template) if tools and isinstance(template, dict) else None,
                prefix=prompt_ids, tools=tools or None, token_ids=True,
            )

    def _events_to_deltas(self, events: List[dict]) -> List[dict]:
        deltas: List[dict] = []
        for ev in events:
            kind = ev.get("type")
            field = ev.get("field")
            if kind == "region_chunk":
                if ev.get("dirty"):
                    continue
                text = ev.get("text") or ""
                if not text:
                    continue
                if field == "reasoning_content":
                    deltas.append({"reasoning_content": text})
                elif field == "content":
                    deltas.append({"content": text})
            elif kind == "region_close" and field == "tool_calls":
                raw = ev.get("value")
                if raw:
                    call = _make_tool_call(raw, f"call_{uuid.uuid4().hex[:12]}")
                    call["index"] = self.tool_index
                    self.tool_index += 1
                    self.has_tool_calls = True
                    deltas.append({"tool_calls": [call]})
        return deltas

    def initial_deltas(self) -> List[dict]:
        if self.parser is None:
            return []
        return self._events_to_deltas(self.parser.initial_events)

    def feed(self, tok_ids: List[int]) -> List[dict]:
        if self.parser is not None:
            try:
                return self._events_to_deltas(self.parser.feed(list(tok_ids)))
            except Exception as exc:
                sys.stderr.write(f"[server] response parser feed failed: {type(exc).__name__}: {exc}\n")
                self.parser = None
        self.raw_ids.extend(tok_ids)
        return self._raw_deltas(final=False)

    def _raw_deltas(self, final: bool) -> List[dict]:
        """Text not streamed yet, split into reasoning and content by think tags."""
        text = self.tokenizer.decode(self.raw_ids, skip_special_tokens=True)
        reasoning, content = _split_reasoning(text if final else _complete_prefix(text), self.open_think)
        deltas = []
        for key, value in (("reasoning_content", reasoning), ("content", content)):
            if len(value) > self.sent[key]:
                deltas.append({key: value[self.sent[key]:]})
                self.sent[key] = len(value)
        return deltas

    def finalize(self) -> Tuple[List[dict], str]:
        if self.parser is not None:
            try:
                parsed, final_events = self.parser.finalize()
                if parsed.get("tool_calls"):
                    self.has_tool_calls = True
                return self._events_to_deltas(final_events), ("tool_calls" if self.has_tool_calls else "stop")
            except Exception as exc:
                sys.stderr.write(f"[server] response parser finalize failed: {type(exc).__name__}: {exc}\n")
                self.parser = None
        return self._raw_deltas(final=True), ("tool_calls" if self.has_tool_calls else "stop")

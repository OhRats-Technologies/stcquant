#!/usr/bin/env python3
"""Checks of the CUDA server's conversation bookkeeping that need no GPU.

  PYTHONPATH=. python tests/test_serving_cpu.py [--tokenizer PACK] [--qwen35-tokenizer PACK]

`--tokenizer` adds checks of tool-call parsing with the tokenizer of a Muse Glimmer pack, and
`--qwen35-tokenizer` checks of thinking and image prompts with the tokenizer of a Qwen3.5 pack.
"""
import argparse
import json
import os
import sys
import tempfile
import threading
import types
from unittest import mock
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
stub = types.ModuleType("cuda.bindings")  # the modules import CUDA, but nothing here calls it
stub.driver = stub.nvrtc = types.SimpleNamespace()
package = types.ModuleType("water.serving")  # without its __init__, which loads the engine and Triton
package.__path__ = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "water", "serving")]
sys.modules.update({"cuda": types.ModuleType("cuda"), "cuda.bindings": stub, "triton": mock.MagicMock(), "triton.language": mock.MagicMock(),
                    "water.serving": package})
engine = types.ModuleType("water.serving.engine")
engine.WaterEngine = engine.run_benchmark = None
sys.modules["water.serving.engine"] = engine
from water.serving import chat, http_api  # noqa: E402
from water.serving.http_api import _extract_session_id  # noqa: E402
from water.kv.kv_cache import SlotKVCache  # noqa: E402
from water.serving.scheduler import WaterContinuousScheduler  # noqa: E402


def test_idle_slot_choice() -> None:
    def pick(idle: list, prompt: list) -> tuple:
        scheduler = WaterContinuousScheduler.__new__(WaterContinuousScheduler)
        scheduler._idle = [(ids, types.SimpleNamespace(seq_len=len(ids), sw_cap=2048 + 32768, sliding_window=2048)) for ids in idle]
        slot = scheduler._take_idle_slot(prompt)
        return (slot.seq_len if slot else None), len(scheduler._idle)

    system = list(range(3000))
    a, b = system + [7] * 9000, system + [8] * 20000
    assert pick([a, b], system + [9] * 50) == (None, 2), "a new conversation must leave the others alone"
    assert pick([a, b], a + [5] * 10) == (12000, 1), "the next turn continues its own slot"
    assert pick([a, b], a[:-100] + [6] * 300) == (11900, 1), "a slightly changed tail is cut back"


def test_sliding_reads_cover_every_query() -> None:
    window, cap = 8, 24
    slot = SlotKVCache.__new__(SlotKVCache)
    slot.sliding_window, slot.sw_cap = window, cap
    ring = torch.full((1, 1, cap, 1), -1.0)
    slot.sw_k = slot.sw_v = [ring]
    pos = 0
    for length in (8, 16, 3, 1, 16, 7):
        for p in range(pos, pos + length):
            ring[0, 0, p % cap, 0] = p
        end = pos + length
        k, _ = slot.read_sliding_kv(0, end, pos)
        assert k.flatten().tolist() == list(range(max(0, pos + 1 - window), end)), (pos, length)
        pos = end


def test_conversations_have_their_own_id() -> None:
    def session(*messages: tuple) -> str:
        return _extract_session_id({}, {"messages": [{"role": r, "content": c} for r, c in messages]})

    first = session(("system", "s"), ("user", "one"))
    assert first == session(("system", "s"), ("user", "one"), ("assistant", "a"), ("user", "more"))
    assert first != session(("system", "s"), ("user", "two"))


def test_tool_arguments_follow_the_schema(pack: str) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pack)
    schema = {"type": "object", "properties": {"content": {"type": "string"}, "limit": {"type": "number"}}, "required": ["content"]}
    messages, tools = chat._prepare_messages_and_tools({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "write", "description": "w", "parameters": schema}}]})
    prompt = tok.encode(chat._render_chat_prompt(tok, messages, tools, {}), add_special_tokens=False)
    adapter = chat._OpenAIStreamAdapter(tok, prompt, tools)
    reply = (' to=commentary<|message|>I will look.<|eom|><|start|>assistant to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n'
             '<atem:parameter name="content">{"name": "pkg"}</atem:parameter>\n<atem:parameter name="limit">5</atem:parameter>\n'
             '</atem:invoke>\n</atem:function_calls><|eot|>')
    deltas = adapter.initial_deltas()
    for token in tok.encode(reply, add_special_tokens=False):
        deltas += adapter.feed([token])
    deltas += adapter.finalize()[0]
    arguments = "".join(c["function"].get("arguments") or "" for d in deltas for c in d.get("tool_calls", []))
    assert json.loads(arguments) == {"content": '{"name": "pkg"}', "limit": 5}, arguments
    assert "I will look." in "".join(d.get("content") or "" for d in deltas)


class Letters:
    """A tokenizer with one token per character."""

    chat_template = None

    def encode(self, text: str) -> list:
        return [ord(c) for c in text]

    def decode(self, ids: list, skip_special_tokens: bool = True) -> str:
        return "".join(map(chr, ids))


def stream(prompt: str, reply: str) -> tuple:
    tok = Letters()
    adapter = chat._OpenAIStreamAdapter(tok, tok.encode(prompt), [])
    deltas = [d for c in reply for d in adapter.feed(tok.encode(c))] + adapter.finalize()[0]
    return tuple("".join(d.get(k) or "" for d in deltas) for k in ("reasoning_content", "content"))


def test_think_tags_become_reasoning() -> None:
    cases = [
        ("ask<think>\n", "why\nso\n</think>\n\nAnswer <b>", ("why\nso", "Answer <b>")),
        ("ask", "<think>why</think>Answer", ("why", "Answer")),
        ("ask<think>\n\n</think>\n\n", "Answer 1 < 2 <", ("", "Answer 1 < 2 <")),
        ("ask<think>\n", "cut off", ("cut off", "")),
        ("ask", "The tag <think> is text", ("", "The tag <think> is text")),
    ]
    for prompt, reply, want in cases:
        assert stream(prompt, reply) == want, (reply, stream(prompt, reply))
        fake = types.SimpleNamespace(tokenizer=Letters())
        message, _ = chat._parse_generated_message(fake, Letters().encode(prompt), [], Letters().encode(reply))
        assert (message.get("reasoning_content", ""), message["content"]) == want, message


def test_template_options() -> None:
    def options(**body: object) -> dict:
        return chat._template_options(Letters(), body)

    assert options() == {}, "without a request the template decides"
    for off in ("none", "off"):
        assert options(reasoning_effort=off) == {"enable_thinking": False, "reasoning_effort": "low"}
    assert options(reasoning={"effort": "none"})["enable_thinking"] is False
    switched = types.SimpleNamespace(chat_template="{% if enable_thinking %}")  # Qwen4 rejects an effort beside the switch
    assert chat._template_options(switched, {"reasoning_effort": "none"}) == {"enable_thinking": False}
    assert options(reasoning_effort="high") == {"enable_thinking": True, "reasoning_effort": "high"}
    assert options(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False})["enable_thinking"] is False
    assert options(chat_template_kwargs={"add_vision_id": True}) == {"add_vision_id": True}


def test_placeholders_are_not_wrapped_twice() -> None:
    qwen = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
    text = chat.expand_image_placeholders("a<|vision_start|><|image_pad|><|vision_end|>b", [3], *qwen)
    assert text == "a<|vision_start|>" + "<|image_pad|>" * 3 + "<|vision_end|>b"
    assert chat.expand_image_placeholders("<|patch|>b", [2]) == "<|image_start|><|patch|><|patch|><|image_end|>b"


def test_base_weights() -> None:
    """Tensors a pack leaves out come from --source-dir first, then the pack, then where it was made."""
    from water.runtime.base_checkpoint import base_weight_maps

    with tempfile.TemporaryDirectory() as root:
        pack, made_from, given = (os.path.join(root, d) for d in ("pack", "made_from", "given"))
        for d in (pack, made_from, given):
            os.mkdir(d)
        with open(os.path.join(pack, "trellis2d_manifest.json"), "w") as f:
            json.dump({"source_model": made_from}, f)
        assert list(base_weight_maps(pack)) == []
        for d in (made_from, given):
            with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {"w": "a.safetensors"}}, f)
        assert [d for d, _ in base_weight_maps(pack)] == [made_from]
        assert [d for d, _ in base_weight_maps(pack, given)] == [given, made_from]
        try:
            list(base_weight_maps(made_from, pack))
        except FileNotFoundError as exc:
            assert "--source-dir" in str(exc)
        else:
            raise AssertionError("a --source-dir without weights must stop the start")


def test_endpoints() -> None:
    engine = types.SimpleNamespace(model_type="qwen3_5", max_seq_len=4096, supports_vision=True, supports_video=False,
                                   decode_backend="cuda_graph")
    scheduler = types.SimpleNamespace(is_alive=True, depth=2)
    handler = http_api._make_handler(None, engine, "m", None, 0, "", single_scheduler=scheduler)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path: str) -> tuple:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}") as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()

    assert get("/health") == get("/v1/health") == (200, '{"status": "ok"}')
    assert "water_requests_in_progress 2\n" in get("/metrics")[1]
    model = json.loads(get("/v1/models")[1])["data"][0]
    assert model["context_length"] == 4096 and model["capabilities"] == {"vision": True, "video": False}, model
    scheduler.is_alive = False
    status, body = get("/health")
    assert status == 503 and json.loads(body)["error"]["type"] == "unavailable_error"
    server.shutdown()


def test_qwen35_prompts(pack: str) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pack)

    def render(content: object, **body: object) -> str:
        return chat._render_chat_prompt(tok, [{"role": "user", "content": content}], [], body)

    thinking, answering = "<|im_start|>assistant\n<think>\n", "<think>\n\n</think>\n\n"
    assert render("hi", reasoning_effort="none").endswith(answering)
    assert render("hi", reasoning_effort="high").endswith(thinking)
    assert render("hi", chat_template_kwargs={"enable_thinking": True}).endswith(thinking)
    for effort, is_open in (("none", False), ("high", True)):
        ids = tok.encode(render("hi", reasoning_effort=effort), add_special_tokens=False)
        assert chat._prompt_opens_thinking(tok, ids) is is_open
    text = render([{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "what?"}])
    ids = tok.encode(chat.expand_image_placeholders(text, [6], "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
    assert ids.count(tok.convert_tokens_to_ids("<|image_pad|>")) == 6
    try:
        chat._render_chat_prompt(tok, [{"role": "system", "content": "only this"}], [], {})
    except ValueError as exc:
        assert "No user query" in str(exc), exc
    else:
        raise AssertionError("a rejected chat must not be rendered some other way")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer")
    ap.add_argument("--qwen35-tokenizer")
    args = ap.parse_args()
    test_idle_slot_choice()
    test_sliding_reads_cover_every_query()
    test_conversations_have_their_own_id()
    test_think_tags_become_reasoning()
    test_template_options()
    test_placeholders_are_not_wrapped_twice()
    test_base_weights()
    test_endpoints()
    if args.qwen35_tokenizer:
        test_qwen35_prompts(args.qwen35_tokenizer)
    if args.tokenizer:
        test_tool_arguments_follow_the_schema(args.tokenizer)
    print("all serving checks passed" + ("" if args.tokenizer else " (tool calls not checked: no --tokenizer)"))

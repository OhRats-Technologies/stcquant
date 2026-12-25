#!/usr/bin/env python3
"""Checks of the CUDA server's conversation bookkeeping that need no GPU.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_serving_cpu.py [--tokenizer PACK]

`--tokenizer` adds checks of tool-call parsing with the tokenizer of a Muse Glimmer pack.
"""
import argparse
import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
stub = types.ModuleType("cuda.bindings")  # the modules import CUDA, but nothing here calls it
stub.driver = stub.nvrtc = types.SimpleNamespace()
package = types.ModuleType("water.serving")  # without its __init__, which loads the engine and Triton
package.__path__ = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "water", "serving")]
sys.modules.update({"cuda": types.ModuleType("cuda"), "cuda.bindings": stub, "triton": types.ModuleType("triton"), "water.serving": package})
engine = types.ModuleType("water.serving.engine")
engine.WaterEngine = engine.run_benchmark = None
sys.modules["water.serving.engine"] = engine
from water.serving import chat  # noqa: E402
from water.serving.http_api import _extract_session_id  # noqa: E402
from water.serving.kv_cache import SlotKVCache  # noqa: E402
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer")
    args = ap.parse_args()
    test_idle_slot_choice()
    test_sliding_reads_cover_every_query()
    test_conversations_have_their_own_id()
    if args.tokenizer:
        test_tool_arguments_follow_the_schema(args.tokenizer)
    print("all serving checks passed" + ("" if args.tokenizer else " (tool calls not checked: no --tokenizer)"))

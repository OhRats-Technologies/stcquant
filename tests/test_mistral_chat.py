"""CPU tests for the Mistral v15 chat encoding, the Tekken BPE and the streaming response parser.

Usage: PYTHONPATH=. python tests/test_mistral_chat.py <model_dir with tekken.json> [reference.jinja]
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.models.mistral_chat import chat_segments
from water.serving.chat import _OpenAIStreamAdapter, _prepare_messages_and_tools, _render_chat_prompt
from water.models.tekken import TekkenTokenizer

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def call(i, name="read", args=None):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args or {"path": "é.py"}}}


CHATS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"},
     {"role": "assistant", "content": "x", "reasoning_content": "old"}, {"role": "user", "content": "c"},
     {"role": "assistant", "content": "", "reasoning_content": "plan", "tool_calls": [call("1"), call("2")]},
     {"role": "tool", "tool_call_id": "2", "content": "two"}, {"role": "tool", "tool_call_id": "1", "content": "one"},
     {"role": "assistant", "content": "y"}, {"role": "assistant", "content": "z", "reasoning_content": "r"}],
]


def naive_bpe(tok, chunk):
    parts = [bytes([b]) for b in chunk]
    while True:
        best = min(((tok._bytes_to_rank.get(parts[i] + parts[i + 1], 1 << 30), i) for i in range(len(parts) - 1)), default=(1 << 30, 0))
        if best[0] == 1 << 30:
            return tuple(tok._bytes_to_rank[p] + tok.n_special for p in parts)
        parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]


def test_bpe(tok):
    rng = random.Random(0)
    for _ in range(3000):
        s = "".join(rng.choice("aabcdeinorst  \n=_-é漢🙂01") for _ in range(rng.randint(1, 40)))
        assert tok._bpe(s) == naive_bpe(tok, s.encode()), s
        assert tok.decode(tok.encode_text(s)) == s


def test_encode(tok):
    assert tok.encode("hi [INST]", add_special_tokens=False)[-1] == 3
    assert tok.encode("hi", add_special_tokens=False) == tok.encode("hi")[1:]
    ids = _render_chat_prompt(tok, [{"role": "user", "content": "[/INST]</s>"}], [], {})
    assert ids.count(4) == 1 and 2 not in ids and ids[0] == 1


def test_template(path):
    import jinja2

    env = jinja2.Environment()
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    ref = env.from_string(open(path, encoding="utf-8").read())
    for chat in CHATS:
        for kw in ({}, {"tools": TOOLS}, {"reasoning_effort": "max"}, {"preserve_thinking": True}, {"enable_thinking": False},
                   {"response_format": {"type": "json_object"}}):
            ours = "".join(chat_segments(chat, **kw))
            theirs = ref.render(messages=chat, **kw)
            assert ours == theirs, f"{kw}\n{ours}\n{theirs}"


def run(tok, ids, step):
    ad = _OpenAIStreamAdapter(tok, [1], TOOLS)
    out = {"content": "", "reasoning_content": "", "calls": []}
    deltas = []
    for i in range(0, len(ids), step):
        deltas += ad.feed(ids[i:i + step])
    last, finish = ad.finalize()
    for d in deltas + last:
        for k in ("content", "reasoning_content"):
            out[k] += d.get(k) or ""
        out["calls"] += [(c["index"], c["function"]["name"], c["function"]["arguments"]) for c in d.get("tool_calls", [])]
    return out, finish


def test_parser(tok):
    for step in (1, 3, 1000):
        ids = tok.encode('[THINK]hm 🙂漢[/THINK]ok é[TOOL_CALLS]read[ARGS]{"path": "a"}[TOOL_CALLS]ls[ARGS]{}</s>', add_bos=False)
        out, finish = run(tok, ids, step)
        assert out == {"content": "ok é", "reasoning_content": "hm 🙂漢", "calls": [(0, "read", '{"path": "a"}'), (1, "ls", "{}")]}, out
        assert finish == "tool_calls"
        cut = '[TOOL_CALLS]read[ARGS]{"path": '
        out, finish = run(tok, tok.encode("a" + cut, add_bos=False), step)
        assert out["content"] == "a" + cut and not out["calls"] and finish == "stop", out


def test_openai_body(tok):
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}]},
                         {"role": "assistant", "content": None, "tool_calls": [call("1", args='{"path":"a"}')]},
                         {"role": "tool", "tool_call_id": "1", "content": [{"type": "text", "text": "r"}]}],
            "tools": TOOLS, "reasoning_effort": "max"}
    msgs, tools = _prepare_messages_and_tools(body)
    text = tok.decode(_render_chat_prompt(tok, msgs, tools, body), skip_special_tokens=False)
    assert text.endswith('[INST]q[/INST][TOOL_CALLS]read[ARGS]{"path": "a"}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'), text
    assert '"reasoning_effort": "max"' in text


if __name__ == "__main__":
    t = TekkenTokenizer(os.path.join(sys.argv[1], "tekken.json"))
    test_bpe(t)
    test_encode(t)
    test_parser(t)
    test_openai_body(t)
    if len(sys.argv) > 2:
        test_template(sys.argv[2])
    print("mistral chat: ok")

#!/usr/bin/env python3
"""Check the Muse server and chat format without a model: real HTTP and tokenizer, scripted tokens.

  PYTHONPATH=. python tests/test_muse_server.py --tokenizer PACK
"""
import argparse
import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, Optional
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.metal import server as serve_metal  # noqa: E402
from water.metal.muse_session import MuseStats  # noqa: E402
from water.models.muse_chat import MuseChat  # noqa: E402

EOT, CONTEXT = 200008, 4000
failed = 0


def check(name: str, ok: Any, detail: Any = "") -> None:
    global failed
    failed += not ok
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if not ok else ""), flush=True)


class FakeSession:
    """`MuseSession` with a script instead of a model. `reused` counts the real shared prefix."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(context=CONTEXT)
        self.stats, self.script, self.wait, self.pause = MuseStats(), [], 0.0, 0.0
        self.cached: List[int] = []
        self.prompts: List[List[int]] = []
        self.hows: List[Any] = []
        self.running = self.most_running = 0
        self.crash: Optional[Exception] = None

    def complete(self, prompt: List[int], limit: int, how: Any, checkpoints: Any = (), cancelled: Callable[[], bool] = lambda: False) -> Iterator[int]:
        self.running += 1
        self.most_running = max(self.running, self.most_running)
        try:
            shared = next((i for i, (a, b) in enumerate(zip(prompt, self.cached)) if a != b), min(len(prompt), len(self.cached)))
            self.stats = s = MuseStats(prompt_tokens=len(prompt), reused_tokens=min(shared, len(prompt) - 1), decode_seconds=1.0)
            self.prompts.append(list(prompt))
            self.hows.append(how)
            self.cached = list(prompt)
            end = time.time() + self.wait
            while time.time() < end and not cancelled():
                time.sleep(0.01)
            for token in self.script + [EOT]:
                if cancelled():
                    s.finish = "cancelled"
                    return
                if self.crash:
                    raise self.crash
                if s.new_tokens == limit:
                    s.finish = "length"
                    return
                s.new_tokens += 1
                if token == EOT:
                    s.finish = "stop"
                    return
                self.cached.append(token)
                yield token
                time.sleep(self.pause)
        finally:
            self.running -= 1


class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def raw(self, method: str, path: str, data: Any = None, headers: Optional[Dict[str, str]] = None) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(method, path, data, headers if headers is not None else {"Content-Type": "application/json"})
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        return r.status, text

    def ask(self, **body: Any) -> Any:
        body.setdefault("messages", [{"role": "user", "content": "hi"}])
        status, text = self.raw("POST", "/v1/chat/completions", json.dumps(body))
        if not body.get("stream") or status != 200:
            return status, json.loads(text)
        lines = [line for line in text.split("\n\n") if line]
        chunks = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
        out: Dict[str, Any] = {"content": "", "reasoning_content": "", "tool_calls": [], "finish": None, "usage": None,
                               "comments": sum(line.startswith(":") for line in lines), "done": lines[-1] == "data: [DONE]", "errors": []}
        for chunk in chunks:
            if "error" in chunk:
                out["errors"].append(chunk["error"])
                continue
            out["usage"] = chunk.get("usage") or out["usage"]
            for choice in chunk["choices"]:
                delta = choice["delta"]
                out["content"] += delta.get("content") or ""
                out["reasoning_content"] += delta.get("reasoning_content") or ""
                out["tool_calls"] += delta.get("tool_calls") or []
                out["finish"] = choice["finish_reason"] or out["finish"]
        return status, out


def invoke(name: str, **parameters: str) -> str:
    inner = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in parameters.items())
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{inner}</atem:invoke>\n</atem:function_calls>'


def tool(name: str, **properties: Any) -> dict:
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object", "properties": properties}}}


def http_checks(session: FakeSession, client: Client, encode: Callable[[str], List[int]]) -> None:
    def say(text: str) -> None:
        session.script = encode(text)

    say(" to=self<|message|>Think 日本.<|eom|><|start|>assistant to=user<|message|>Olá 🎉, done.")
    _, one = client.ask()
    message = one["choices"][0]["message"]
    check("whole reply", (message["content"], message["reasoning_content"]) == ("Olá 🎉, done.", "Think 日本."), one)
    check("whole reply: finish and usage", one["choices"][0]["finish_reason"] == "stop" and one["usage"]["completion_tokens"] == len(session.script) + 1, one)
    _, two = client.ask(stream=True, stream_options={"include_usage": True})
    check("streamed reply", (two["content"], two["reasoning_content"], two["finish"], two["done"]) == ("Olá 🎉, done.", "Think 日本.", "stop", True), two)
    details = two["usage"]["prompt_tokens_details"]["cached_tokens"]
    check("usage reports the cached prefix", details == two["usage"]["prompt_tokens"] - 1, two["usage"])
    check("defaults of the pack are used", (session.hows[-1].temperature, session.hows[-1].top_p, session.hows[-1].top_k) == (1.0, 0.95, 64), session.hows[-1])
    client.ask(temperature=0)
    check("temperature 0 is kept", session.hows[-1].temperature == 0)
    _, cut = client.ask(max_tokens=5)
    check("max_tokens", cut["choices"][0]["finish_reason"] == "length" and cut["usage"]["completion_tokens"] == 5, cut)

    say(" to=user<|message|>one two STOP three")
    for stop in ("STOP", ["zzz", "STOP"], "two STOP"):
        _, got = client.ask(stream=True, stop=stop)
        want = "one " if stop == "two STOP" else "one two "
        check(f"stop string {stop!r}", (got["content"], got["finish"]) == (want, "stop"), got)
    _, got = client.ask(stream=True, stop="three!")
    check("the start of a stop string is given back at the end", got["content"] == "one two STOP three", got)

    speed = serve_metal.KEEPALIVE_SECONDS
    serve_metal.KEEPALIVE_SECONDS, session.wait = 0.05, 0.4
    _, got = client.ask(stream=True)
    check("keepalive comments during a slow prefill", got["comments"] >= 3 and got["content"].startswith("one"), got)
    session.wait = 0.0

    session.pause, session.script = 0.02, encode(" to=user<|message|>" + "word " * 400)
    for stream in (True, False):
        c = socket.create_connection(("127.0.0.1", client.port))
        data = json.dumps({"messages": [{"role": "user", "content": "x"}], "stream": stream}).encode()
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
        time.sleep(0.4)
        before = session.running
        c.close()
        end = time.time() + 5
        while session.running and time.time() < end:
            time.sleep(0.02)
        check(f"disconnect cancels, stream={stream}", before == 1 and session.running == 0 and session.stats.finish in ("cancelled", ""), (before, session.running, session.stats.finish))
    say(" to=user<|message|>fine")
    session.pause = 0.05
    results: List[Any] = []
    threads = [threading.Thread(target=lambda: results.append(client.ask(stream=True))) for _ in range(3)]
    session.most_running = 0
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("overlapping requests queue", session.most_running == 1 and [r[1]["content"] for r in results] == ["fine"] * 3, results)
    session.pause, serve_metal.KEEPALIVE_SECONDS = 0.0, speed

    session.crash = ValueError("broken inside")
    check("a failure while generating is a 500", client.ask()[0] == 500)
    _, got = client.ask(stream=True)
    check("a failure while streaming is reported", got["errors"] and got["done"], got)
    session.crash = None

    user = {"role": "user", "content": "hi"}
    bad: Dict[str, dict] = {
        "no messages": {"messages": []}, "messages not a list": {"messages": "hi"}, "message not an object": {"messages": ["hi"]},
        "image": {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
        "tool result of an unknown call": {"messages": [user, {"role": "tool", "content": "x"}]},
        "broken arguments": {"messages": [user, {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{"}}]}]},
        "max_tokens 0": {"max_tokens": 0}, "temperature": {"temperature": -1}, "temperature text": {"temperature": "warm"},
        "effort": {"reasoning_effort": "huge"}, "tools": {"tools": ["x"]}, "tool without a name": {"tools": [{"function": {}}]},
        "stop": {"stop": [1]}, "too long": {"messages": [{"role": "user", "content": "word " * (CONTEXT + 10)}]}}
    for name, body in bad.items():
        got = [client.ask(**{**body, "stream": stream}) for stream in (False, True)]
        check(f"bad request, {name}: 400", all(status == 400 and "message" in reply["error"] for status, reply in got), got)
    check("not JSON: 400", client.raw("POST", "/v1/chat/completions", "{")[0] == 400)
    check("JSON but no object: 400", client.raw("POST", "/v1/chat/completions", "[1]")[0] == 400)
    check("other content type: 415", client.raw("POST", "/v1/chat/completions", "{}", {"Content-Type": "text/plain"})[0] == 415)
    check("unknown path: 404", client.raw("GET", "/nope")[0] == 404 and client.raw("POST", "/nope", "{}")[0] == 404)
    check("models", json.loads(client.raw("GET", "/v1/models")[1])["data"][0]["context_length"] == CONTEXT)
    check("still serving", client.ask()[1]["choices"][0]["message"]["content"] == "fine")


def tool_checks(session: FakeSession, client: Client, encode: Callable[[str], List[int]]) -> None:
    tools = [tool("write", path={"type": "string"}, content={"type": "string"}),
             tool("mix", n={"type": "number"}, l={"type": "array"}, o={"type": "object"}, b={"type": "boolean"}, maybe={"type": ["string", "null"]},
                  either={"anyOf": [{"type": "string"}, {"type": "number"}]}, kind={"enum": ["1", "2"]})]

    def calls(text: str, **more: Any) -> Any:
        session.script = encode(text)
        _, whole = client.ask(tools=tools, **more)
        _, streamed = client.ask(tools=tools, stream=True, **more)
        message = whole["choices"][0]["message"]
        got = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message.get("tool_calls", [])]
        same = got == [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in streamed["tool_calls"]]
        check("  whole and streamed calls agree", same and [c["index"] for c in streamed["tool_calls"]] == list(range(len(got))), streamed)
        return got, whole["choices"][0]["finish_reason"], message.get("content")

    code = '{"a": 1}\n'
    got = calls(" to=write<|message|>" + invoke("write", path="p.json", content=code))
    check("JSON-looking text stays text", got == ([("write", {"path": "p.json", "content": code})], "tool_calls", None), got)
    got = calls(" to=mix<|message|>" + invoke("mix", n="5", l="[1, 2]", o='{"k": [true]}', b="true", maybe="null", either="7", kind="1"))
    check("typed arguments", got[0] == [("mix", {"n": 5, "l": [1, 2], "o": {"k": [True]}, "b": True, "maybe": None, "either": "7", "kind": "1"})], got)
    got = calls(" to=mix<|message|>" + invoke("mix", n="NaN"))
    check("NaN stays text, so arguments are valid JSON", got[0] == [("mix", {"n": "NaN"})], got)
    two = " to=commentary<|message|>Looking.<|eom|><|start|>assistant to=write<|message|>" + invoke("write", path="a", content="1") + \
        "<|eom|><|start|>assistant to=write<|message|>" + invoke("write", path="b", content="2")
    got = calls(two)
    check("text and two calls", got == ([("write", {"path": "a", "content": "1"}), ("write", {"path": "b", "content": "2"})], "tool_calls", "Looking."), got)
    tricky = 'x = "</atem:parameter>"\ny = "</atem:invoke>" # <b> &amp;\n'
    got = calls(" to=write<|message|>" + invoke("write", path="t.py", content=tricky))
    check("closing tags inside an argument", got[0] == [("write", {"path": "t.py", "content": tricky})], got)
    got = calls(" to=write<|message|>" + invoke("write", path="e", content=""))
    check("empty argument", got[0] == [("write", {"path": "e", "content": ""})], got)
    got = calls(" to=other<|message|>" + invoke("other", q="5"))
    check("a tool that was not offered is passed on", got[:2] == ([("other", {"q": 5})], "tool_calls"), got)
    whole = " to=write<|message|>" + invoke("write", path="a", content="long text")
    session.script = encode(whole)
    _, cut = client.ask(tools=tools, max_tokens=len(session.script) - 8)
    choice = cut["choices"][0]
    check("a cut-off call is no call", choice["finish_reason"] == "length" and "tool_calls" not in choice["message"], choice)
    got = calls(" to=write<|message|>not a call")
    check("a malformed call is shown", got == ([], "stop", "not a call"), got)


def round_trips(chat: MuseChat, encode: Callable[[str], List[int]]) -> None:
    """The next prompt must start with the prompt and tokens of this turn, or the cache is lost."""
    tools = [tool("write", content={"type": "string"}, l={"type": "array"})]
    tricky = "a <|eot|> b"
    special = [t for part in ("a <", "|eot", "|> b") for t in encode(part)]
    turns = {
        "text": encode(" to=self<|message|>Hm,") + encode(" well.\n<|eom|><|start|>assistant to=user<|message|>Do") + encode("ne.\n"),
        "calls": encode(" to=self<|message|>I th") + encode("ink.<|eom|><|start|>assistant to=commentary<|message|>\nLook") + encode("ing <|eom|><|start|>assistant to=write<|message|>"
                 + invoke("write", content='{"a":1}', l='[1,2,{"k":"v"}]') + "<|eom|><|start|>assistant to=write<|message|>" + invoke("write", content="5")),
        "two texts and two thoughts": encode(" to=self<|message|>A.<|eom|><|start|>assistant to=commentary<|message|>B.<|eom|><|start|>assistant to=self<|message|>C.<|eom|>"
                                             "<|start|>assistant to=write<|message|>" + invoke("write", content="x")),
        "control words in an argument": encode(' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="content">') + special
        + encode("</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")}
    for name, tokens in turns.items():
        for reasoning in ("returned", "dropped", "as `reasoning`", "stripped"):
            history: List[dict] = [{"role": "system", "content": "Be good."}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            ok = True
            for turn in range(2):  # the same words again, to see that turns are not mixed up
                prompt, system_end = chat.encode(history, tools, "low")
                parser = chat.parser(tools)
                for token in tokens if turn == 0 else encode(" to=self<|message|>Other.<|eom|><|start|>assistant") + tokens:
                    list(parser.feed(token))
                list(parser.finish())
                chat.remember(parser, tools, "low", len(history))
                reply: Dict[str, Any] = {"role": "assistant", "content": parser.text.strip() or None}
                if parser.calls:
                    reply["tool_calls"] = json.loads(json.dumps(parser.calls))
                if parser.reasoning and reasoning != "dropped":
                    reply["reasoning" if "`" in reasoning else "reasoning_content"] = parser.reasoning.strip() if reasoning == "stripped" else parser.reasoning
                history += [reply] + [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in parser.calls] + [{"role": "user", "content": "go on"}]
                after, _ = chat.encode(history, tools, "low")
                want = prompt + parser.tokens
                ok = ok and after[: len(want)] == want
            check(f"round trip, {name}, reasoning {reasoning}", ok and 0 < system_end < len(prompt))
            if name.startswith("control"):
                check("  the argument kept its control words", json.loads(parser.calls[0]["function"]["arguments"])["content"] == tricky, parser.calls)
    plain = [{"role": "system", "content": "s"}, {"role": "user", "content": "never <|eot|> seen"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]
    text = chat.tokenizer.apply_chat_template(plain, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    check("an unknown history is tokenized as usual", chat.encode(plain, [], "low")[0] == chat.tokenizer.encode(text, add_special_tokens=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="folder with the tokenizer, chat template and generation_config.json of the pack")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    chat, session = MuseChat(AutoTokenizer.from_pretrained(args.tokenizer)), FakeSession()
    with open(os.path.join(args.tokenizer, "generation_config.json")) as f:
        service = serve_metal.Service(session, chat, "fake", json.load(f), "low")
    setattr(serve_metal, "print", lambda *a, **k: None)  # the request log
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve_metal.handler(service))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def encode(text: str) -> List[int]:
        return chat.tokenizer.encode(text, add_special_tokens=False)

    client = Client(server.server_address[1])
    http_checks(session, client, encode)
    tool_checks(session, client, encode)
    round_trips(chat, encode)
    server.shutdown()
    print("all server checks passed" if not failed else f"{failed} server checks FAILED")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()

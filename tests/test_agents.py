"""Agents connect to a Water server: python tests/test_agents.py [--run]

Writes only to a temporary home. With `--run`, the agents that are installed also ask a stand-in server for an answer.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# By path: `water` itself imports torch, which a computer that only runs the agent does not need.
sys.path.insert(0, str(Path(__file__).parents[1] / "water" / "serving"))
import agents  # noqa: E402

ANSWER = "The water is ready."
MODEL = {"id": "Muse-Glimmer-1.5-30B-Water/3.0b", "context_length": 65536, "capabilities": {"vision": True}}


class StandIn(BaseHTTPRequestHandler):
    asked: list = []

    def log_message(self, *_):
        pass

    def _send(self, kind: str, raw: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send("application/json", json.dumps({"object": "list", "data": [MODEL]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.asked.append((self.path, body.get("model")))
        head = {"id": "1", "created": 1, "model": body.get("model")}
        usage = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}
        if not body.get("stream"):
            choice = {"index": 0, "message": {"role": "assistant", "content": ANSWER}, "finish_reason": "stop"}
            self._send("application/json", json.dumps({**head, "object": "chat.completion", "choices": [choice], "usage": usage}).encode())
            return
        parts = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ANSWER}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        ]
        lines = [json.dumps({**head, "object": "chat.completion.chunk", **p}) for p in parts] + ["[DONE]"]
        self._send("text/event-stream", "".join(f"data: {x}\n\n" for x in lines).encode())


def isolate(home: Path) -> None:
    places = {
        "XDG_CONFIG_HOME": ".config", "XDG_DATA_HOME": ".data", "XDG_STATE_HOME": ".state", "XDG_CACHE_HOME": ".cache",
        "PI_CODING_AGENT_DIR": "pi",
    }
    for name, folder in places.items():
        (home / folder).mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(home / folder)
    os.environ["HOME"] = str(home)
    for name in ("OPENCODE_CONFIG", "OPENCODE_CONFIG_DIR", agents.KEY_VARIABLE):
        os.environ.pop(name, None)


def check_files(url: str) -> None:
    for name in ("opencode", "pi"):
        agent = agents.AGENTS[name]
        path = agent.file()
        path.parent.mkdir(parents=True, exist_ok=True)
        before = {"theme": "mine", agent.providers: {"other": {"kept": 1}}}
        path.write_text(json.dumps(before))
        assert not agent.connected
        for _ in range(2):  # connecting again replaces the entry
            assert agents.main([name, "--url", url]) == 0
        assert agent.connected and json.loads(path.read_text())["theme"] == "mine"
        assert json.loads(path.with_name(path.name + ".before-water").read_text()) == before
        assert agents.main([name, "--remove"]) == 0
        assert json.loads(path.read_text()) == before, path.read_text()

        path.write_text('{"a": 1 // a comment\n}')
        assert agents.main([name, "--url", url]) == 1
        assert path.read_text() == '{"a": 1 // a comment\n}'
        path.unlink()
        print(f"{agent.name}: configuration written, repeated, undone; a file with comments is left alone")


def check_runs(url: str) -> None:
    model = MODEL["id"]
    commands = {
        "opencode": ["opencode", "run", "--standalone", "--model", f"water/{model}", "Say hello"],
        "pi": ["pi", "--no-session", "--model", f"water/{model}", "-p", "Say hello"],
    }
    for name, command in commands.items():
        agent = agents.AGENTS[name]
        if not agent.installed:
            print(f"{agent.name}: not installed, not run")
            continue
        assert agents.main([name, "--url", url]) == 0
        assert agent.connected
        StandIn.asked.clear()
        done = subprocess.run(command, capture_output=True, text=True, timeout=100, cwd=os.environ["HOME"], stdin=subprocess.DEVNULL)
        ok = ANSWER in done.stdout and ("/v1/chat/completions", model) in StandIn.asked
        print(f"{agent.name}: {'answered' if ok else 'FAILED'} {StandIn.asked[:3]}")
        if not ok:
            print(done.stdout[-1500:], done.stderr[-1500:])
        assert agents.main([name, "--remove"]) == 0
        assert not agent.connected
        assert ok, agent.name


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        isolate(Path(folder))
        address = f"http://127.0.0.1:{server.server_port}/v1"
        check_files(address)
        if "--run" in sys.argv:
            check_runs(address)
    print("ok")

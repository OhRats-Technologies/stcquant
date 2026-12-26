"""OpenAI-compatible server for Muse Glimmer on a Mac. Listens on this machine only.

  water run muse-glimmer-1.5-30b:3.0b --context 32768

or, with every option,

  python -m water.metal.server --pack-dir PACK --drafter DRAFT --context 262144 --port 8017 \\
      --cache-dir ~/.cache/ohrats-water/metal-states --cache-gib 8 --copy-match 8 --keep-loaded 600 --reasoning-effort low
"""
import argparse
import json
import os
import queue
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List, Optional, Sequence

from water.metal.dflash import MetalDFlash
from water.metal.muse import MetalMuse
from water.metal.muse_session import MuseSession
from water.metal.muse_state import StateStore
from water.metal.session import Sampling
from water.models.muse_chat import MuseChat

CHECK_TOKENS, PROMPT_TOKENS, RING_ROWS = 16, 128, 4096
POLL_SECONDS = 1.0  # how often a request without streaming looks whether its client is still there
KEEPALIVE_SECONDS = 5.0  # a comment line while a long prompt is read, so clients do not give up
EFFORTS = ("low", "medium", "high", "xhigh")


def add_model_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--drafter", help="DFlash-2 pack; without it every round adds one token")
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--exact-cache", action="store_true", help="keep the full-attention cache in half precision instead of K4V2")
    ap.add_argument("--tuning-cache", default=os.path.expanduser("~/.cache/ohrats-water/metal-dev/muse_tuning.json"))
    ap.add_argument("--copy-match", type=int, default=0, help="repeated tokens after which the text so far is copied as a guess; 0: never")
    ap.add_argument("--cache-dir", help="folder for saved conversations")
    ap.add_argument("--cache-gib", type=float, help="its size limit")
    ap.add_argument("--keep-loaded", type=float, default=0.0, metavar="SECONDS",
                    help="keep the model in memory this long after the last request; 0: leave it to macOS")
    ap.add_argument("--seed", type=int, default=0)


def load_session(args: argparse.Namespace, stop_tokens: List[int], log) -> MuseSession:
    taps: List[int] = []
    if args.drafter:
        with open(os.path.join(args.drafter, "config.json")) as f:
            taps = json.load(f)["dflash_config"]["target_layer_ids"]
    model = MetalMuse(args.pack_dir, args.context, check_tokens=CHECK_TOKENS, prompt_tokens=PROMPT_TOKENS, ring_rows=RING_ROWS,
                      packed_cache=not args.exact_cache, taps=taps, tuning_cache=args.tuning_cache, log=log)
    drafter = MetalDFlash(args.drafter, model, args.tuning_cache) if args.drafter else None
    store = None
    if args.cache_dir:
        if args.cache_gib is None:
            raise SystemExit("--cache-dir needs --cache-gib")
        identity = " ".join(f"{p}:{os.path.getmtime(os.path.join(p, 'trellis2d_manifest.json'))}" for p in (args.pack_dir, args.drafter) if p)
        store = StateStore(args.cache_dir, int(args.cache_gib * 2**30), model, drafter, identity)
    return MuseSession(model, drafter, store, stop_tokens, copy_match=args.copy_match, seed=args.seed, idle_seconds=args.keep_loaded)


class Service:
    """Runs one request at a time; others wait their turn."""

    def __init__(self, session: MuseSession, chat: MuseChat, name: str, defaults: Dict[str, Any], effort: Optional[str]) -> None:
        self.session, self.chat, self.name, self.defaults, self.effort = session, chat, name, defaults, effort
        self.lock = threading.Lock()

    def run(self, body: dict, cancelled: threading.Event) -> Iterator[dict]:
        """{"accepted": tokens}, message deltas, then {"finish": ..., "usage": ...}. A ValueError before the first is the
        client's mistake."""
        tools = [t if "function" in t else {"type": "function", "function": t} for t in body.get("tools") or []]
        if any(not isinstance(t["function"].get("name"), str) for t in tools):
            raise ValueError("every tool needs a function name")
        if body.get("tool_choice") == "none":
            tools = []
        effort = body.get("reasoning_effort") or self.effort
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"reasoning_effort {effort!r}: expected one of {', '.join(EFFORTS)}")

        def setting(key: str) -> float:
            return self.defaults[key] if body.get(key) is None else body[key]

        how = Sampling(float(setting("temperature")), float(setting("top_p")), int(setting("top_k")))
        stops = [body["stop"]] if isinstance(body.get("stop"), str) else list(body.get("stop") or [])
        if any(not isinstance(s, str) for s in stops):
            raise ValueError("stop must be a string or a list of strings")
        stops, context = [s for s in stops if s], self.session.model.context
        limits = [body[k] for k in ("max_completion_tokens", "max_tokens") if body.get(k) is not None]
        limit = int(limits[0]) if limits else context
        if limit < 1:
            raise ValueError("max_tokens must be at least 1")
        with self.lock:
            if cancelled.is_set():  # the client left while waiting: keep the live cache as it is
                return
            try:
                prompt, system_end = self.chat.encode(body["messages"], tools, effort)
            except Exception as e:  # the template refuses malformed messages in many ways
                raise ValueError(f"cannot format these messages: {type(e).__name__}: {e}") from e
            if len(prompt) > context:
                raise ValueError(f"the prompt has {len(prompt)} tokens, more than the context length of {context}")
            yield {"accepted": len(prompt)}
            parser, ended = self.chat.parser(tools), False

            def deltas() -> Iterator[dict]:
                for token in self.session.complete(prompt, limit, how, (system_end,), cancelled.is_set):
                    yield from parser.feed(token)
                yield from parser.finish()

            held = ""  # text that may be the start of a stop string
            for delta in deltas():
                if stops and "content" in delta:
                    held += delta["content"]
                    cut = min((held.index(s) for s in stops if s in held), default=None)
                    if cut is not None:
                        held, ended = held[:cut], True
                        break
                    keep = max((n for s in stops for n in range(1, len(s)) if held.endswith(s[:n])), default=0)
                    delta, held = {"content": held[: len(held) - keep]}, held[len(held) - keep:]
                    if not delta["content"]:
                        continue
                yield delta
            if held:
                yield {"content": held}
            stats = self.session.stats
            if not ended and not cancelled.is_set():
                self.chat.remember(parser, tools, effort, len(body["messages"]))
            finish = "stop" if ended else "tool_calls" if parser.calls else "stop" if stats.finish == "stop" else "length"
            rate = stats.new_tokens / stats.decode_seconds if stats.decode_seconds else 0.0
            print(f"[water] {stats.prompt_tokens} prompt tokens ({stats.reused_tokens} reused, {stats.restored_tokens} from disk), first token "
                  f"{stats.first_token_seconds:.2f} s, {stats.new_tokens} new at {rate:.1f} tok/s, rounds {dict(stats.rounds)}, "
                  f"accepted {dict(stats.accepted)}, {stats.finish}", flush=True)
            yield {"finish": finish, "usage": {
                "prompt_tokens": stats.prompt_tokens, "completion_tokens": stats.new_tokens, "total_tokens": stats.prompt_tokens + stats.new_tokens,
                "prompt_tokens_details": {"cached_tokens": stats.reused_tokens}}}


def handler(service: Service) -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _json(self, status: int, value: Any) -> None:
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}})

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": service.name, "object": "model", "owned_by": "local",
                                                            "context_length": service.session.model.context}]})
            else:
                self._error(404, f"no such path: {self.path}")

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length") or ""
            if not length.isdigit():
                self.close_connection = True  # the body, if any, cannot be skipped
                return self._error(411, "Content-Length is required")
            raw = self.rfile.read(int(length))
            if self.path != "/v1/chat/completions":
                return self._error(404, f"no such path: {self.path}")
            # A web page can post plain text to localhost without permission, but not JSON.
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._error(415, "Content-Type must be application/json")
            try:
                body = json.loads(raw)
                if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
                    raise ValueError("messages must be a non-empty list")
            except ValueError as e:
                return self._error(400, str(e))
            events: "queue.Queue[Any]" = queue.Queue()
            cancelled = threading.Event()

            def work() -> None:
                accepted = False
                try:
                    for event in service.run(body, cancelled):
                        accepted = True
                        events.put(event)
                except Exception as e:  # reported to the client, whatever it is
                    print(f"[water] request {'failed' if accepted else 'refused'}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                    events.put(RuntimeError(f"{type(e).__name__}: {e}") if accepted else ValueError(str(e) or type(e).__name__))
                events.put(None)

            threading.Thread(target=work, daemon=True).start()
            head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": service.name}
            try:
                (self._stream if body.get("stream") else self._whole)(events, head, body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            finally:
                cancelled.set()

        def _gone(self) -> bool:
            """Whether the client hung up. It has nothing more to send, so readable means closed."""
            if not select.select([self.connection], [], [], 0)[0]:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""

        def _whole(self, events: "queue.Queue[Any]", head: dict, body: dict) -> None:
            message: Dict[str, Any] = {"role": "assistant", "content": None}
            while True:
                if self._gone():
                    raise BrokenPipeError
                try:
                    event = events.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    continue
                if event is None:
                    return
                if isinstance(event, Exception):
                    return self._error(400 if isinstance(event, ValueError) else 500, str(event))
                if "finish" in event:
                    self._json(200, {**head, "object": "chat.completion", "usage": event["usage"],
                                     "choices": [{"index": 0, "message": message, "finish_reason": event["finish"]}]})
                for key in ("content", "reasoning_content"):
                    if key in event:
                        message[key] = (message.get(key) or "") + event[key]
                for call in event.get("tool_calls", ()):
                    message.setdefault("tool_calls", []).append({k: v for k, v in call.items() if k != "index"})

        def _stream(self, events: "queue.Queue[Any]", head: dict, body: dict) -> None:
            try:  # a mistake in the request can still get its own status
                first = events.get(timeout=KEEPALIVE_SECONDS)
                if isinstance(first, Exception):
                    return self._error(400 if isinstance(first, ValueError) else 500, str(first))
            except queue.Empty:  # waiting for another request
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()

            def send(choices: List[dict], usage: Optional[dict] = None) -> None:
                chunk = {**head, "object": "chat.completion.chunk", "choices": choices, **({"usage": usage} if usage else {})}
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())

            send([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
            while True:
                try:
                    event = events.get(timeout=KEEPALIVE_SECONDS)
                except queue.Empty:
                    self.wfile.write(b": working\n\n")
                    continue
                if event is None:
                    break
                if isinstance(event, Exception):
                    self.wfile.write(f"data: {json.dumps({'error': {'message': str(event)}})}\n\n".encode())
                elif "accepted" in event:
                    continue
                elif "finish" in event:
                    send([{"index": 0, "delta": {}, "finish_reason": event["finish"]}])
                    if (body.get("stream_options") or {}).get("include_usage"):
                        send([], event["usage"])
                else:
                    send([{"index": 0, "delta": event, "finish_reason": None}])
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(ap)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--name", default="muse-glimmer")
    ap.add_argument("--reasoning-effort", choices=EFFORTS, help="used when a request does not say; without it the model's own")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    with open(os.path.join(args.pack_dir, "generation_config.json")) as f:
        generation = json.load(f)
    session = load_session(args, generation["eos_token_id"], lambda line: print(f"[water] {line}", flush=True))
    service = Service(session, MuseChat(AutoTokenizer.from_pretrained(args.pack_dir)), args.name, generation, args.reasoning_effort)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(service))
    print(f"[water] ready at http://127.0.0.1:{args.port}/v1, model {args.name}, context {args.context}, pid {os.getpid()}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

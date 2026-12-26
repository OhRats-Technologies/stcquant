"""Pure stdlib HTTP + SSE webserver + OpenAI /v1/* proxy for OhRats Water."""

from __future__ import annotations

import http.client
import json
import mimetypes
import os
import queue
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List
from urllib.parse import parse_qs, urlparse

from water.planning.kv_math import estimate_model_load
from water.serving.agents import AGENTS, KEY_VARIABLE, AgentError, agent_states, served_models
from water_server.analyze import list_analyze_reports, load_analyze_report
from water_server.hub import get_hf_avatar, get_hub_repo_detail, search_hub_models
from water_server.auth import AuthManager, load_dotenv, update_dotenv
from water_server.hardware import estimate_quant_preflight, get_hardware_snapshot
from water_server.jobs import EventBus, JobManager, SERVE_INTERNAL_PORT
from water_server.paths import default_model_dirs, default_output_dir, env_path
from water_server.scanner import scan_models
from water_server.store import WaterStore
from water_server.telemetry import record_telemetry
from water_server.types import AppSnapshot, QuantJobConfig, SettingsView

ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "web" / "dist"

MPA_ROUTES: dict[str, tuple[str, str]] = {
    "/models": ("models", "Models"),
    "/server": ("server", "Server"),
    "/quantize": ("quantize", "Quantize"),
    "/analyze": ("analyze", "Analyze"),
    "/evaluate": ("evaluate", "Evaluate"),
    "/logs": ("logs", "Logs"),
    "/settings": ("settings", "Settings"),
}


class WaterHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False  # never wait on open SSE / keep-alive connections at shutdown
    allow_reuse_address = True
    request_queue_size = 64


def _render_mpa_html(entry: str, title: str) -> bytes:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <meta name="view-transition" content="same-origin" />
  <title>{title} | Water</title>
  <link rel="icon" type="image/svg+xml" href="/assets/logo.svg" />
  <script>
    (function(){{
      var m = document.cookie.match(/(?:^|; )water_sidebar=(open|closed)/);
      var s = m ? m[1] : localStorage.getItem("water_sidebar");
      if (s === "closed" || (!s && window.matchMedia("(max-width:760px)").matches)) {{
        document.documentElement.dataset.sidebar = "closed";
      }} else {{
        document.documentElement.dataset.sidebar = "open";
      }}
    }})();
  </script>
  <script src="/assets/theme.js"></script>
  <link rel="stylesheet" href="/assets/water.css" />
</head>
<body>
  <div id="app"></div>
  <script type="module" src="/assets/{entry}.js"></script>
</body>
</html>
"""
    return html.encode("utf-8")



def _resolved_hf_cache_path() -> str:
    hf_hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_hub:
        return hf_hub
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    return os.path.join(hf_home, "hub")


class WaterAppState:
    def __init__(self) -> None:
        load_dotenv()
        self.auth = AuthManager()
        self.store = WaterStore()
        self.bus = EventBus()
        self.jobs = JobManager(self.store, self.bus)
        self._hw_lock = threading.Lock()
        self._last_hw = get_hardware_snapshot(self.get_output_dir())
        self.server_lock = threading.Lock()
        self.current_server: ThreadingHTTPServer | None = None
        self.bind_host: str = os.environ.get("WATER_HOST", "127.0.0.1")
        self.bind_port: int = int(os.environ.get("WATER_PORT", "8080"))
        self._start_hw_ticker()

    def change_agent(self, agent_id: str, connect: bool) -> tuple[int, dict]:
        """Add the model being served to a coding agent on this computer, or take Water out of it."""
        agent = AGENTS.get(agent_id)
        if agent is None:
            return 404, {"error": f"Unknown agent {agent_id!r}."}
        try:
            if not connect:
                return 200, {"ok": True, "file": str(agent.disconnect()), "agents": agent_states()}
            lease = self.jobs.lease
            if lease.state != "serving":
                return 409, {"error": "Load a model first."}
            models = served_models(f"http://127.0.0.1:{lease.serve_port or SERVE_INTERNAL_PORT}/v1")
            host = "127.0.0.1" if self.bind_host in ("0.0.0.0", "::") else self.bind_host
            path = agent.connect(f"http://{host}:{self.bind_port}/v1", bool(os.environ.get(KEY_VARIABLE)), models)
        except (AgentError, OSError) as exc:
            return 409, {"error": str(exc)}
        self.store.add_log("info", "server", f"Connected {agent.name}: {path}")
        return 200, {"ok": True, "file": str(path), "start": agent.start.format(model=models[0]["id"]), "agents": agent_states()}

    def rebind(self, new_host: str, new_port: int) -> tuple[bool, str]:
        """Test-bind a new ThreadingHTTPServer before switching; returns (ok, err_or_msg)."""
        if new_port < 1 or new_port > 65535:
            return False, "Port must be between 1 and 65535."
        new_host = new_host.strip()
        if not new_host:
            return False, "Host cannot be empty."
        try:
            new_server = WaterHTTPServer((new_host, new_port), make_handler(self))
        except OSError as exc:
            return False, f"Cannot bind {new_host}:{new_port} ({exc})."

        update_dotenv({"WATER_HOST": new_host, "WATER_PORT": str(new_port)})
        with self.server_lock:
            old_server = self.current_server
            self.current_server = new_server
            self.bind_host = new_host
            self.bind_port = new_port

        self.store.add_log("info", "server", f"Rebinding webserver to http://{new_host}:{new_port}")

        def _swap() -> None:
            time.sleep(0.35)
            threading.Thread(target=new_server.serve_forever, daemon=True).start()
            if old_server is not None:
                try:
                    old_server.shutdown()
                    old_server.server_close()
                except Exception:
                    pass

        threading.Thread(target=_swap, daemon=True).start()
        return True, f"Rebound to http://{new_host}:{new_port}"

    def get_model_dirs(self) -> List[str]:
        default = default_model_dirs()
        val = self.store.get_setting("model_dirs", default)
        return [str(x) for x in val] if isinstance(val, list) else default

    def get_output_dir(self) -> str:
        default = str(default_output_dir())
        val = self.store.get_setting("output_dir", default)
        return str(val)

    def get_include_hf_cache(self) -> bool:
        return bool(self.store.get_setting("include_hf_cache", False))

    def get_settings_view(self) -> SettingsView:
        return SettingsView(
            model_dirs=self.get_model_dirs(),
            output_dir=self.get_output_dir(),
            include_hf_cache=self.get_include_hf_cache(),
            hf_cache_path=_resolved_hf_cache_path(),
            env_path=str(env_path()),
            host=self.bind_host,
            port=self.bind_port,
            hf_token_configured=bool(self.auth.hf_token),
            password_configured=bool(self.auth.password),
            api_key_configured=bool(self.auth.api_key),
        )

    def get_hw(self):
        with self._hw_lock:
            return self._last_hw

    def _start_hw_ticker(self) -> None:
        def _loop() -> None:
            while True:
                time.sleep(2.0)
                hw = get_hardware_snapshot(self.get_output_dir())
                with self._hw_lock:
                    self._last_hw = hw
                self.bus.emit("hw.tick", hw.to_dict())

        def _auto_calibrate() -> None:
            time.sleep(1.5)
            try:
                from water.planning.hw_bench import load_hw_bench
                from water_server.jobs import _find_python
                import subprocess

                hw = self.get_hw()
                if hw.vram_total_gb <= 0.0 or self.jobs.lease.state != "idle":
                    return
                if load_hw_bench(hw.gpu_name) is not None:
                    return
                env = os.environ.copy()
                env["PYTHONPATH"] = str(ROOT)
                subprocess.run(
                    [_find_python(), "-m", "water.planning.hw_bench"],
                    cwd=str(ROOT),
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60.0,
                    check=False,
                )
            except Exception:
                pass

        threading.Thread(target=_loop, daemon=True).start()
        threading.Thread(target=_auto_calibrate, daemon=True).start()

    def scan(self, force: bool = False):
        hw = self.get_hw()
        return scan_models(
            self.get_model_dirs(),
            include_hf_cache=self.get_include_hf_cache(),
            vram_total_gb=hw.vram_total_gb,
            force=force,
        )

    def build_snapshot(self, force_scan: bool = False) -> AppSnapshot:
        hw = self.get_hw()
        models = self.scan(force=force_scan)
        return AppSnapshot(
            seq=self.bus.seq,
            lease=self.jobs.lease,
            hardware=hw,
            models=models,
            jobs=self.jobs.list_jobs(),
            eval_runs=self.jobs.list_eval_runs(),
            settings=self.get_settings_view(),
        )


def make_handler(app: WaterAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def log_error(self, format: str, *args) -> None:  # noqa: A002
            msg = format % args if args else str(format)
            entry = app.store.add_log("error", "server", msg)
            app.bus.emit("job.log", entry.to_dict())

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                tb = traceback.format_exc().strip().splitlines()
                tail = " | ".join(tb[-4:]) if tb else str(exc)
                entry = app.store.add_log("error", "server", f"Unhandled HTTP error: {tail}")
                app.bus.emit("job.log", entry.to_dict())
                try:
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                except Exception:
                    pass

        def _send_json(self, code: int, payload: object, extra_headers: dict | None = None) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def _read_json(self) -> dict:
            raw = self._read_body()
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _authorized(self) -> bool:
            return app.auth.is_authorized(
                self.headers.get("Cookie"),
                self.headers.get("Authorization"),
            )

        def _proxy_openai(self, method: str, path: str, body: bytes | None = None) -> None:
            lease = app.jobs.lease
            if lease.state != "serving":
                if path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": []})
                else:
                    self._send_json(503, {"error": {"message": "No Water model is currently serving."}})
                return
            port = lease.serve_port or SERVE_INTERNAL_PORT
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
                hdrs = {"Content-Type": self.headers.get("Content-Type", "application/json")}
                conn.request(method, path, body=body, headers=hdrs)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type", "application/json")
                self.send_response(resp.status)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Content-Type", ctype)
                if "text/event-stream" in ctype:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                conn.close()
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Serving backend unreachable: {exc}"}})

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/v1/serve/stats":
                self._send_json(200, {"stats": app.jobs.last_serve_stats})
                return

            if path == "/api/v1/health":
                self._send_json(200, {"ok": True, "seq": app.bus.seq})
                return

            if path == "/v1/models":
                if not self._authorized():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                self._proxy_openai("GET", path)
                return

            if path.startswith("/api/v1/") and not self._authorized():
                self._send_json(401, {"error": "Authentication required"})
                return

            if path == "/api/v1/state":
                qs = parse_qs(parsed.query)
                force = qs.get("rescan", ["0"])[0] == "1"
                self._send_json(200, app.build_snapshot(force_scan=force).to_dict())
                return

            if path == "/api/v1/logs":
                qs = parse_qs(parsed.query)
                source = qs.get("source", [None])[0]
                job_id = qs.get("job_id", [None])[0]
                limit = int(qs.get("limit", ["200"])[0])
                logs = app.store.list_logs(limit=limit, source=source, job_id=job_id)
                self._send_json(200, {"logs": [l.to_dict() for l in logs]})
                return

            if path == "/api/v1/agents":
                self._send_json(200, {"agents": agent_states()})
                return

            if path == "/api/v1/analyze/reports":
                models = app.scan()
                self._send_json(200, {"reports": list_analyze_reports(models)})
                return

            if path == "/api/v1/analyze/report":
                qs = parse_qs(parsed.query)
                mpath = qs.get("path", [""])[0]
                if not mpath:
                    models = app.scan()
                    first = next((m for m in models if m.kind == "water_quant" and m.has_manifest), None)
                    mpath = first.path if first else ""
                data = load_analyze_report(mpath, app.jobs.list_eval_runs())
                self._send_json(200, data)
                return

            if path == "/api/v1/eval/runs":
                self._send_json(200, {"runs": [r.to_dict() for r in app.jobs.list_eval_runs()]})
                return

            if path == "/api/v1/hub/models":
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                author = qs.get("author", ["OhRats"])[0]
                force = qs.get("force", ["0"])[0] == "1"
                try:
                    models = search_hub_models(
                        query=q,
                        author=author,
                        hf_token=app.auth.hf_token,
                        force=force,
                    )
                    self._send_json(200, {"models": models})
                except Exception as exc:
                    record_telemetry(
                        app.store, app.bus,
                        source="hub", level="error", category="hub.error",
                        code="502", route=path, message=f"Hugging Face lookup failed: {exc}",
                        stack=traceback.format_exc(),
                    )
                    self._send_json(502, {"error": f"Hugging Face lookup failed: {exc}"})
                return

            if path == "/api/v1/hub/repo":
                qs = parse_qs(parsed.query)
                repo_id = qs.get("repo_id", [""])[0].strip()
                force = qs.get("force", ["0"])[0] == "1"
                if not repo_id or "/" not in repo_id:
                    self._send_json(400, {"error": "repo_id must be in org/name format."})
                    return
                try:
                    detail = get_hub_repo_detail(
                        repo_id=repo_id,
                        hf_token=app.auth.hf_token,
                        force=force,
                    )
                    self._send_json(200, detail)
                except Exception as exc:
                    record_telemetry(
                        app.store, app.bus,
                        source="hub", level="error", category="hub.error",
                        code="502", route=path, message=f"Failed to fetch repo tree: {exc}",
                        stack=traceback.format_exc(),
                    )
                    self._send_json(502, {"error": f"Failed to fetch repo tree: {exc}"})
                return

            if path == "/api/v1/hub/avatar":
                qs = parse_qs(parsed.query)
                org = qs.get("org", [""])[0].strip()
                res = get_hf_avatar(org, hf_token=app.auth.hf_token)
                if res is None:
                    self.send_response(404)
                    self.send_header("Cache-Control", "public, max-age=600")
                    self.end_headers()
                    return
                raw, mime = res
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/v1/telemetry":
                qs = parse_qs(parsed.query)
                limit = int(qs.get("limit", ["200"])[0])
                level = qs.get("level", [None])[0]
                category = qs.get("category", [None])[0]
                source = qs.get("source", [None])[0]
                self._send_json(200, app.store.list_telemetry(limit=limit, level=level, category=category, source=source))
                return

            if path == "/api/v1/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = app.bus.subscribe()
                try:
                    init = json.dumps({"seq": app.bus.seq})
                    self.wfile.write(f"event: hello\ndata: {init}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=5.0)
                            if msg is None:
                                break
                            data = json.dumps(msg)
                            self.wfile.write(f"event: {msg['event']}\ndata: {data}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    app.bus.unsubscribe(q)
                    self.close_connection = True
                return

            # True MPA routing
            if path == "/":
                self.send_response(302)
                self.send_header("Location", "/models")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if path in MPA_ROUTES:
                entry, title = MPA_ROUTES[path]
                raw = _render_mpa_html(entry, title)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            # Built static assets under /assets/*
            if path.startswith("/assets/"):
                rel = path.lstrip("/")
                target = (WEB_DIST / rel).resolve()
                assets_root = (WEB_DIST / "assets").resolve()
                if not str(target).startswith(str(assets_root)) or not target.is_file():
                    self._send_json(404, {"error": f"Asset not found: {path}"})
                    return
                mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                raw = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/v1/login":
                body = self._read_json()
                if app.auth.verify_password(str(body.get("password", ""))):
                    tok = app.auth.create_session()
                    self._send_json(
                        200,
                        {"ok": True},
                        extra_headers={"Set-Cookie": f"water_session={tok}; HttpOnly; SameSite=Lax; Path=/"},
                    )
                else:
                    self._send_json(401, {"error": "Invalid password"})
                return

            if not self._authorized():
                self._send_json(401, {"error": "Authentication required"})
                return

            if path == "/api/v1/telemetry":
                try:
                    raw_body = self._read_body()
                    payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                    ev_list = payload.get("events") if isinstance(payload, dict) else None
                    if not isinstance(ev_list, list):
                        ev_list = [payload] if isinstance(payload, dict) and payload.get("message") else []
                    for item in ev_list[:50]:
                        if not isinstance(item, dict):
                            continue
                        record_telemetry(
                            app.store,
                            app.bus,
                            source=str(item.get("source") or "frontend"),
                            level=str(item.get("level") or "error"),
                            category=str(item.get("category") or "runtime.exception"),
                            message=str(item.get("message") or "Unknown event"),
                            code=str(item.get("code") or ""),
                            page=str(item.get("page") or ""),
                            route=str(item.get("route") or ""),
                            duration_ms=float(item.get("duration_ms") or 0.0),
                            stack=str(item.get("stack") or ""),
                            context=item.get("context") if isinstance(item.get("context"), dict) else {},
                            ts=float(item["ts"]) if item.get("ts") else None,
                        )
                    self._send_json(200, {"ok": True, "ingested": len(ev_list[:50])})
                except Exception:
                    self._send_json(200, {"ok": False})
                return

            if path == "/api/v1/telemetry/clear":
                self._read_body()  # drain the request body so keep-alive parsing stays in sync
                app.store.clear_telemetry()
                self._send_json(200, {"ok": True})
                return

            if path == "/api/v1/logs/clear":
                self._read_body()  # drain the request body so keep-alive parsing stays in sync
                app.store.clear_logs()
                self._send_json(200, {"ok": True})
                return

            if path == "/v1/chat/completions":
                self._proxy_openai("POST", path, body=self._read_body())
                return

            body = self._read_json()

            if path == "/api/v1/serve/estimate":
                mid = str(body.get("model_id", ""))
                did = str(body.get("drafter_id", "")).strip() or None
                req_ctx = int(body.get("max_seq_len", 0) or 0)
                cpu_embed = bool(body.get("cpu_embed", False))
                models = app.scan()
                m = next((x for x in models if x.id == mid and x.kind == "water_quant"), None)
                if m is None:
                    self._send_json(404, {"error": "Water quant model not found."})
                    return
                d = next((x for x in models if x.id == did and x.kind == "water_drafter"), None) if did else None
                hw = app.get_hw()
                # If another model is currently serving, estimate assuming it will be unloaded first
                ignore_used = (app.jobs.lease.state == "serving")
                est = estimate_model_load(
                    model_dir=m.path,
                    drafter_dir=d.path if d else None,
                    vram_total_gb=hw.vram_total_gb,
                    vram_used_gb=hw.vram_used_gb,
                    requested_ctx=req_ctx,
                    ignore_current_used=ignore_used,
                    cpu_embed=cpu_embed,
                )
                self._send_json(200, est)
                return

            if path == "/api/v1/serve/start":
                mid = str(body.get("model_id", ""))
                did = str(body.get("drafter_id", "")).strip() or None
                req_ctx = int(body.get("max_seq_len", 0) or 0)
                cpu_embed = bool(body.get("cpu_embed", False))
                force = bool(body.get("force_unload", False))
                models = app.scan()
                m = next((x for x in models if x.id == mid and x.kind == "water_quant"), None)
                if m is None:
                    self._send_json(404, {"error": "Water quant model not found."})
                    return
                d = next((x for x in models if x.id == did and x.kind == "water_drafter"), None) if did else None
                hw = app.get_hw()
                est = estimate_model_load(
                    model_dir=m.path,
                    drafter_dir=d.path if d else None,
                    vram_total_gb=hw.vram_total_gb,
                    vram_used_gb=hw.vram_used_gb,
                    requested_ctx=req_ctx,
                    ignore_current_used=(force or app.jobs.lease.state == "serving"),
                    cpu_embed=cpu_embed,
                )
                ok, msg = app.jobs.start_serve(
                    model_id=m.id,
                    model_name=m.name,
                    model_path=m.path,
                    drafter_id=d.id if d else None,
                    drafter_path=d.path if d else None,
                    max_seq_len=req_ctx if req_ctx > 0 else int(est["chosen_context"]),
                    kv_mode=str(est["kv_mode"]),
                    kv_label=str(est["kv_label"]),
                    cpu_embed=bool(est.get("cpu_embed", cpu_embed)),
                    force_unload=force,
                )
                if not ok:
                    self._send_json(409, {"error": msg, "busy": True, "lease": app.jobs.lease.to_dict()})
                    return
                self._send_json(200, {"ok": True, "message": msg, "lease": app.jobs.lease.to_dict()})
                return

            if path in ("/api/v1/agents/connect", "/api/v1/agents/disconnect"):
                self._send_json(*app.change_agent(str(body.get("agent", "")), connect=path.endswith("/connect")))
                return

            if path == "/api/v1/serve/stop":
                ok, msg = app.jobs.stop_serve()
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if path == "/api/v1/models/download":
                repo_id = str(body.get("repo_id", "")).strip()
                subdir = str(body.get("subdir", "")).strip()
                target_root = str(body.get("target_dir", "")).strip() or app.get_output_dir()
                allow_non = bool(body.get("allow_non_bf16", False))
                job, err = app.jobs.start_download(
                    repo_id=repo_id,
                    target_root=target_root,
                    subdir=subdir,
                    hf_token=app.auth.hf_token,
                    allow_non_bf16=allow_non,
                )
                if err:
                    self._send_json(400, {"error": err})
                    return
                self._send_json(200, job.to_dict())  # type: ignore[union-attr]
                return

            if path == "/api/v1/hardware/calibrate":
                if app.jobs.lease.state != "idle":
                    self._send_json(
                        409,
                        {
                            "error": f"GPU is busy ({app.jobs.lease.state}: {app.jobs.lease.label}). Stop or wait before calibrating.",
                            "busy": True,
                            "lease": app.jobs.lease.to_dict(),
                        },
                    )
                    return
                import subprocess
                from water_server.jobs import _find_python

                env = os.environ.copy()
                env["PYTHONPATH"] = str(ROOT)
                try:
                    out = subprocess.check_output(
                        [_find_python(), "-m", "water.planning.hw_bench"],
                        cwd=str(ROOT),
                        env=env,
                        stderr=subprocess.STDOUT,
                        timeout=60.0,
                        text=True,
                    )
                    data = json.loads(out[out.find("{") :])
                    self._send_json(200, data)
                except subprocess.CalledProcessError as exc:
                    self._send_json(500, {"error": f"GPU calibration failed: {(exc.output or str(exc))[-400:]}"})
                except Exception as exc:
                    self._send_json(500, {"error": f"GPU calibration failed: {exc}"})
                return

            if path == "/api/v1/quantize/preflight":
                cfg = QuantJobConfig(
                    source_path=str(body.get("source_path", "")),
                    output_name=str(body.get("output_name", "water-quant")),
                    dense_rate=float(body.get("dense_rate", 4.0)),
                    moe_rate=float(body.get("moe_rate", 3.0)),
                    max_threads=int(body.get("max_threads", 4)),
                    max_ram_gb=float(body.get("max_ram_gb", 32.0)),
                    gpu_offload=bool(body.get("gpu_offload", True)),
                    resume=bool(body.get("resume", False)),
                    target_gib=float(body["target_gib"]) if body.get("target_gib") is not None else None,
                    desired_context=int(body["desired_context"]) if body.get("desired_context") is not None else None,
                )
                hw = app.get_hw()
                models = app.scan()
                src = next((m for m in models if m.path == cfg.source_path), None)
                src_gb = src.size_gb if src else 32.0
                pf = estimate_quant_preflight(cfg, src_gb, hw)
                self._send_json(200, pf.to_dict())
                return

            if path == "/api/v1/quantize/start":
                cfg = QuantJobConfig(
                    source_path=str(body.get("source_path", "")),
                    output_name=str(body.get("output_name", "")).strip(),
                    dense_rate=float(body.get("dense_rate", 4.0)),
                    moe_rate=float(body.get("moe_rate", 3.0)),
                    max_threads=int(body.get("max_threads", 4)),
                    max_ram_gb=float(body.get("max_ram_gb", 32.0)),
                    gpu_offload=bool(body.get("gpu_offload", True)),
                    resume=bool(body.get("resume", False)),
                    target_gib=float(body["target_gib"]) if body.get("target_gib") is not None else None,
                    desired_context=int(body["desired_context"]) if body.get("desired_context") is not None else None,
                )
                if not cfg.source_path or not cfg.output_name:
                    self._send_json(400, {"error": "source_path and output_name are required."})
                    return
                job, err = app.jobs.start_quant_job(
                    cfg, app.get_output_dir(), force_unload=bool(body.get("force_unload", False))
                )
                if err:
                    self._send_json(409, {"error": err, "busy": True, "lease": app.jobs.lease.to_dict()})
                    return
                self._send_json(200, job.to_dict())  # type: ignore[union-attr]
                return

            if path == "/api/v1/eval/start":
                mode = str(body.get("mode", "probe"))
                mid = str(body.get("model_id", ""))
                did = str(body.get("drafter_id", "")).strip() or None
                cid = str(body.get("compare_model_id", "")).strip() or None
                prompt = str(body.get("prompt", "")).strip()
                max_toks = int(body.get("max_new_tokens", 256))
                force = bool(body.get("force_unload", False))
                models = app.scan()
                m = next((x for x in models if x.id == mid), None)
                if m is None:
                    self._send_json(404, {"error": "Model not found."})
                    return
                d = next((x for x in models if x.id == did), None) if did else None
                c = next((x for x in models if x.id == cid), None) if cid else None
                if mode == "diff" and c is None:
                    self._send_json(400, {"error": "Select a second model to compare."})
                    return
                run, err = app.jobs.start_eval(
                    mode=mode,
                    model_id=m.id,
                    model_name=m.name,
                    model_path=m.path,
                    drafter_name=d.name if d else None,
                    drafter_path=d.path if d else None,
                    compare_model_name=c.name if c else None,
                    compare_model_path=c.path if c else None,
                    prompt=prompt,
                    max_new_tokens=max_toks,
                    force_unload=force,
                )
                if err:
                    self._send_json(409, {"error": err, "busy": True, "lease": app.jobs.lease.to_dict()})
                    return
                self._send_json(200, run.to_dict())  # type: ignore[union-attr]
                return

            if path.startswith("/api/v1/jobs/") and path.endswith("/pause"):
                jid = path.split("/")[4]
                ok, msg = app.jobs.pause_job(jid)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if path.startswith("/api/v1/jobs/") and path.endswith("/resume"):
                jid = path.split("/")[4]
                ok, msg = app.jobs.resume_job(jid, app.get_output_dir(), force_unload=bool(body.get("force_unload", False)))
                self._send_json(200 if ok else 409, {"ok": ok, "message": msg, "busy": not ok, "lease": app.jobs.lease.to_dict()})
                return

            if path.startswith("/api/v1/jobs/") and path.endswith("/cancel"):
                jid = path.split("/")[4]
                ok, msg = app.jobs.cancel_job(jid)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if path == "/api/v1/settings":
                if "model_dirs" in body and isinstance(body["model_dirs"], list):
                    dirs = [str(x).strip() for x in body["model_dirs"] if str(x).strip()]
                    app.store.set_setting("model_dirs", dirs)
                if "output_dir" in body and str(body["output_dir"]).strip():
                    app.store.set_setting("output_dir", str(body["output_dir"]).strip())
                if "include_hf_cache" in body:
                    app.store.set_setting("include_hf_cache", bool(body["include_hf_cache"]))
                env_updates: dict[str, str] = {}
                if body.get("hf_token"):
                    env_updates["HF_TOKEN"] = str(body["hf_token"]).strip()
                if body.get("password"):
                    env_updates["WATER_PASSWORD"] = str(body["password"]).strip()
                if body.get("api_key"):
                    env_updates["WATER_API_KEY"] = str(body["api_key"]).strip()
                if env_updates:
                    update_dotenv(env_updates)

                rebind_info: dict[str, object] = {}
                if "host" in body or "port" in body:
                    new_host = str(body.get("host", app.bind_host)).strip() or app.bind_host
                    try:
                        new_port = int(body.get("port", app.bind_port))
                    except (TypeError, ValueError):
                        self._send_json(400, {"error": "Invalid port number."})
                        return
                    if new_host != app.bind_host or new_port != app.bind_port:
                        ok, msg = app.rebind(new_host, new_port)
                        if not ok:
                            self._send_json(409, {"error": msg})
                            return
                        rebind_info = {
                            "rebound": True,
                            "host": new_host,
                            "port": new_port,
                            "message": msg,
                        }

                snap = app.build_snapshot(force_scan=True)
                app.bus.emit("models.changed", {"reason": "settings_updated"})
                out = snap.settings.to_dict()
                out.update(rebind_info)
                self._send_json(200, out)
                return

            self._send_json(404, {"error": "Not found"})

    return Handler


def run_server(host: str | None = None, port: int | None = None, open_browser: bool = False) -> None:
    app = WaterAppState()
    bind_host = host or os.environ.get("WATER_HOST", "127.0.0.1")
    bind_port = port or int(os.environ.get("WATER_PORT", "8080"))
    server = WaterHTTPServer((bind_host, bind_port), make_handler(app))
    with app.server_lock:
        app.current_server = server
        app.bind_host = bind_host
        app.bind_port = bind_port
    app.store.add_log("info", "server", f"Water webserver listening on http://{bind_host}:{bind_port}")
    print(f"[water-server] Listening on http://{bind_host}:{bind_port}", flush=True)
    if open_browser:
        webbrowser.open(f"http://{'127.0.0.1' if bind_host in ('0.0.0.0', '::') else bind_host}:{bind_port}")
    try:
        while True:
            with app.server_lock:
                srv = app.current_server
            if srv is None:
                break
            srv.serve_forever()
            with app.server_lock:
                if app.current_server is srv:
                    break
    except KeyboardInterrupt:
        print("\n[water-server] Shutting down.", flush=True)
    finally:
        app.bus.close()
        with app.server_lock:
            srv = app.current_server
        if srv is not None:
            srv.server_close()

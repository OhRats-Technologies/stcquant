"""Pure stdlib HTTP + SSE webserver for OhRats Water."""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List
from urllib.parse import parse_qs, urlparse

from water_server.auth import AuthManager, load_dotenv, update_dotenv
from water_server.hardware import estimate_quant_preflight, get_hardware_snapshot
from water_server.jobs import EventBus, JobManager
from water_server.paths import default_model_dirs, default_output_dir
from water_server.scanner import scan_models
from water_server.store import WaterStore
from water_server.types import AppSnapshot, QuantJobConfig, SettingsView

ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "web" / "dist"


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

    def rebind(self, new_host: str, new_port: int) -> tuple[bool, str]:
        """Test-bind a new ThreadingHTTPServer before switching; returns (ok, err_or_msg)."""
        if new_port < 1 or new_port > 65535:
            return False, "Port must be between 1 and 65535."
        new_host = new_host.strip()
        if not new_host:
            return False, "Host cannot be empty."
        try:
            new_server = ThreadingHTTPServer((new_host, new_port), make_handler(self))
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
        hw = self.get_hw()
        return SettingsView(
            model_dirs=self.get_model_dirs(),
            output_dir=self.get_output_dir(),
            include_hf_cache=self.get_include_hf_cache(),
            default_threads=int(self.store.get_setting("default_threads", max(1, hw.cpu_cores // 2))),  # type: ignore[arg-type]
            default_max_ram_gb=float(self.store.get_setting("default_max_ram_gb", round(hw.ram_total_gb * 0.7, 1))),  # type: ignore[arg-type]
            host=os.environ.get("WATER_HOST", "127.0.0.1"),
            port=int(os.environ.get("WATER_PORT", "8080")),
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

        threading.Thread(target=_loop, daemon=True).start()

    def build_snapshot(self, force_scan: bool = False) -> AppSnapshot:
        hw = self.get_hw()
        models = scan_models(
            self.get_model_dirs(),
            include_hf_cache=self.get_include_hf_cache(),
            vram_total_gb=hw.vram_total_gb,
            force=force_scan,
        )
        return AppSnapshot(
            seq=self.bus.seq,
            lease=self.jobs.lease,
            hardware=hw,
            models=models,
            jobs=self.jobs.list_jobs(),
            settings=self.get_settings_view(),
        )


def make_handler(app: WaterAppState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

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

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _authorized(self) -> bool:
            return app.auth.is_authorized(
                self.headers.get("Cookie"),
                self.headers.get("Authorization"),
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/v1/health":
                self._send_json(200, {"ok": True, "seq": app.bus.seq})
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

            if path == "/api/v1/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = app.bus.subscribe()
                try:
                    # Send initial ping with current seq
                    init = json.dumps({"seq": app.bus.seq})
                    self.wfile.write(f"event: hello\ndata: {init}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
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
                return

            # Static frontend assets
            rel = "index.html" if path in ("/", "/models", "/quantize", "/analyze", "/evaluate", "/logs", "/settings") else path.lstrip("/")
            target = (WEB_DIST / rel).resolve()
            if not str(target).startswith(str(WEB_DIST.resolve())) or not target.is_file():
                target = WEB_DIST / "index.html"
            if not target.is_file():
                self._send_json(404, {"error": "Frontend not built yet. Run bun build in web/."})
                return
            mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            raw = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache" if target.name == "index.html" else "public, max-age=3600")
            self.end_headers()
            self.wfile.write(raw)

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

            body = self._read_json()

            if path == "/api/v1/quantize/preflight":
                cfg = QuantJobConfig(
                    source_path=str(body.get("source_path", "")),
                    output_name=str(body.get("output_name", "water-quant")),
                    dense_rate=float(body.get("dense_rate", 4.0)),
                    moe_rate=float(body.get("moe_rate", 3.0)),
                    mode=int(body.get("mode", 4)),
                    max_threads=int(body.get("max_threads", 4)),
                    max_ram_gb=float(body.get("max_ram_gb", 32.0)),
                    gpu_offload=bool(body.get("gpu_offload", True)),
                    resume=bool(body.get("resume", False)),
                )
                hw = app.get_hw()
                models = scan_models(app.get_model_dirs(), app.get_include_hf_cache(), hw.vram_total_gb)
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
                    mode=int(body.get("mode", 4)),
                    max_threads=int(body.get("max_threads", 4)),
                    max_ram_gb=float(body.get("max_ram_gb", 32.0)),
                    gpu_offload=bool(body.get("gpu_offload", True)),
                    resume=bool(body.get("resume", False)),
                )
                if not cfg.source_path or not cfg.output_name:
                    self._send_json(400, {"error": "source_path and output_name are required."})
                    return
                job, err = app.jobs.start_quant_job(cfg, app.get_output_dir())
                if err:
                    self._send_json(409, {"error": err})
                    return
                self._send_json(200, job.to_dict())  # type: ignore[union-attr]
                return

            if path.startswith("/api/v1/jobs/") and path.endswith("/pause"):
                jid = path.split("/")[4]
                ok, msg = app.jobs.pause_job(jid)
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
                return

            if path.startswith("/api/v1/jobs/") and path.endswith("/resume"):
                jid = path.split("/")[4]
                ok, msg = app.jobs.resume_job(jid, app.get_output_dir())
                self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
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
                if "default_threads" in body:
                    app.store.set_setting("default_threads", int(body["default_threads"]))
                if "default_max_ram_gb" in body:
                    app.store.set_setting("default_max_ram_gb", float(body["default_max_ram_gb"]))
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


def run_server(host: str | None = None, port: int | None = None) -> None:
    app = WaterAppState()
    bind_host = host or os.environ.get("WATER_HOST", "127.0.0.1")
    bind_port = port or int(os.environ.get("WATER_PORT", "8080"))
    server = ThreadingHTTPServer((bind_host, bind_port), make_handler(app))
    with app.server_lock:
        app.current_server = server
        app.bind_host = bind_host
        app.bind_port = bind_port
    app.store.add_log("info", "server", f"Water webserver listening on http://{bind_host}:{bind_port}")
    print(f"[water-server] Listening on http://{bind_host}:{bind_port}", flush=True)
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
        with app.server_lock:
            srv = app.current_server
        if srv is not None:
            srv.server_close()

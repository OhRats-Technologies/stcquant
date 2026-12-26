"""Model servers that keep running after the terminal closes: `water start`, `water stop`, `water status`."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "water"


class ServerError(RuntimeError):
    """Something the user can fix."""


def _started_at(pid: int) -> str:
    """When a process began, empty if there is none. With the pid it names one process, also after the pid is used again."""
    env = {**os.environ, "LC_ALL": "C"}
    return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, env=env).stdout.strip()


def running() -> List[Dict]:
    """Servers begun by `start` that still run. Forgets the others."""
    alive = []
    for path in sorted(STATE.glob("*.json")):
        server = json.loads(path.read_text(encoding="utf-8"))
        if _started_at(server["pid"]) == server["started_at"]:
            alive.append(server)
        else:
            path.unlink()
    return alive


def answers(port: int) -> Optional[str]:
    """Name of the model served on a port, or None if nothing answers."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            return json.load(r)["data"][0]["id"]
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError):
        return None


def start(arguments: List[str], port: int) -> None:
    """Run `water run` with `arguments` apart from this terminal, and show its output until it answers."""
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise ServerError(f"Port {port} is in use. See `water status`, or choose another with --port.")
    if any(s["port"] == port for s in running()):
        raise ServerError(f"A server for port {port} is already starting. See `water status`.")
    STATE.mkdir(parents=True, exist_ok=True)
    log = STATE / f"{port}.log"
    with open(log, "wb") as out:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "water.cli", "run", *arguments], stdin=subprocess.DEVNULL, stdout=out,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
    server = {"port": port, "pid": process.pid, "started_at": _started_at(process.pid), "log": str(log), "arguments": arguments}
    (STATE / f"{port}.json").write_text(json.dumps(server), encoding="utf-8")
    try:
        with open(log, encoding="utf-8", errors="replace") as text:
            while (name := answers(port)) is None:
                sys.stdout.write(text.read())
                sys.stdout.flush()
                if process.poll() is not None:
                    sys.stdout.write(text.read())
                    raise ServerError("The server stopped before it was ready. Its output is above.")
                time.sleep(0.5)
    except KeyboardInterrupt:
        print(f"\nIt keeps starting in the background. `water status` shows it, `water stop --port {port}` ends it.")
        return
    print(f"\n{name} runs on http://127.0.0.1:{port}/v1. `water stop` ends it.")


def stop(port: Optional[int]) -> None:
    servers = [s for s in running() if port in (None, s["port"])]
    if not servers:
        raise ServerError("No server started with `water start` is running" + (f" on port {port}." if port else "."))
    if len(servers) > 1:
        ports = ", ".join(f"--port {s['port']}" for s in servers)
        raise ServerError(f"Several are running. Choose one: {ports}")
    server = servers[0]
    os.kill(server["pid"], signal.SIGTERM)
    for _ in range(100):
        if _started_at(server["pid"]) != server["started_at"]:
            (STATE / f"{server['port']}.json").unlink(missing_ok=True)
            print(f"Stopped the server on port {server['port']}.")
            return
        time.sleep(0.1)
    raise ServerError(f"The server (pid {server['pid']}) was told to stop and has not ended yet. Its log: {server['log']}")


def status() -> None:
    servers = running()
    if not servers:
        print("Nothing is running. `water start MODEL` starts a model in the background.")
    for s in servers:
        name = answers(s["port"])
        state = f"{name} on http://127.0.0.1:{s['port']}/v1" if name else f"{' '.join(s['arguments'])}: starting, or busy"
        print(f"{state}\n  pid {s['pid']}, log {s['log']}")

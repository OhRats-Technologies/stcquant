"""Connect coding agents on this machine to a running Water server.

    python -m water.serving.agents                 # what is installed and connected
    python -m water.serving.agents opencode        # add Water's models to OpenCode
    python -m water.serving.agents opencode --remove

Each agent gets a provider named `water` in its own configuration, next to the ones it has. Which model the agent
starts with stays as it is. The file as it was before the first change is kept beside it, ending in `.before-water`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

PROVIDER = "water"
KEY_VARIABLE = "WATER_API_KEY"
NO_KEY = "none"  # agents refuse a provider without a key; a server without one ignores it


class AgentError(RuntimeError):
    """The agent could not be connected. Nothing was written."""


def _root(variable: str, *default: str) -> Path:
    chosen = os.environ.get(variable)
    if chosen:
        return Path(chosen).expanduser()
    return Path.home().joinpath(*default)


def _inputs(model: dict) -> List[str]:
    return ["text", "image"] if model.get("capabilities", {}).get("vision") else ["text"]


def _chat_models(models: Sequence[dict]) -> List[dict]:
    return [
        {
            "id": m["id"],
            "name": f"{m['id']} (Water)",
            "input": _inputs(m),
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": m["context_length"],
            "maxTokens": m["context_length"],
        }
        for m in models
    ]


def _opencode(url: str, key: bool, models: Sequence[dict]) -> dict:
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Water",
        "options": {"baseURL": url, "apiKey": f"{{env:{KEY_VARIABLE}}}" if key else NO_KEY},
        "models": {
            m["id"]: {
                "name": m["id"],
                "attachment": "image" in _inputs(m),
                "modalities": {"input": _inputs(m), "output": ["text"]},
                "limit": {"context": m["context_length"], "output": m["context_length"]},
            }
            for m in models
        },
    }


def _pi(url: str, key: bool, models: Sequence[dict]) -> dict:
    return {"baseUrl": url, "api": "openai-completions", "apiKey": f"${KEY_VARIABLE}" if key else NO_KEY, "models": _chat_models(models)}


def _opencode_file() -> Path:
    if os.environ.get("OPENCODE_CONFIG"):
        return Path(os.environ["OPENCODE_CONFIG"]).expanduser()
    folder = _root("XDG_CONFIG_HOME", ".config") / "opencode"
    commented = folder / "opencode.jsonc"
    return commented if commented.is_file() else folder / "opencode.json"


@dataclass(frozen=True)
class Agent:
    """A coding agent whose providers are entries of one JSON file."""

    id: str
    name: str
    program: str
    file: Callable[[], Path]
    providers: str  # key of the object that holds them
    provider: Callable[[str, bool, Sequence[dict]], dict]
    start: str  # how to use a model once connected

    @property
    def installed(self) -> bool:
        return shutil.which(self.program) is not None

    def _read(self) -> dict:
        path = self.file()
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        try:
            value = json.loads(text) if text.strip() else {}
        except json.JSONDecodeError as exc:
            raise AgentError(f"{path} has comments or is not JSON (line {exc.lineno}). Rewriting it would lose them, so it was left alone.") from exc
        if not isinstance(value, dict):
            raise AgentError(f"{path} does not hold a JSON object.")
        return value

    def _entries(self, value: dict) -> dict:
        entries = value.setdefault(self.providers, {})
        if not isinstance(entries, dict):
            raise AgentError(f"{self.file()}: `{self.providers}` is not an object.")
        return entries

    @property
    def connected(self) -> bool:
        return PROVIDER in self._entries(self._read())

    def connect(self, url: str, key: bool, models: Sequence[dict]) -> Path:
        value = self._read()
        self._entries(value)[PROVIDER] = self.provider(url, key, models)
        return self._write(value)

    def disconnect(self) -> Path:
        value = self._read()
        if self._entries(value).pop(PROVIDER, None) is None:
            raise AgentError(f"{self.name} is not connected to Water.")
        return self._write(value)

    def _write(self, value: dict) -> Path:
        path = self.file().resolve()  # a linked file stays a link
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = path.with_name(path.name + ".before-water")
        if path.is_file() and not saved.exists():
            shutil.copy2(path, saved)
        handle, part = tempfile.mkstemp(dir=path.parent, prefix=path.name)
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
        if path.is_file():
            shutil.copymode(path, part)
        os.replace(part, path)
        return path


AGENTS: Dict[str, Agent] = {
    a.id: a
    for a in (
        Agent("opencode", "OpenCode", "opencode", _opencode_file, "provider", _opencode, "opencode --model water/{model}"),
        Agent("pi", "Pi", "pi", lambda: _root("PI_CODING_AGENT_DIR", ".pi", "agent") / "models.json", "providers", _pi, "pi --model water/{model}"),
    )
}


def agent_states() -> List[dict]:
    """Every agent Water can connect: whether it is installed here, whether it is connected, and why that is unknown."""
    states = []
    for agent in AGENTS.values():
        state = {"id": agent.id, "name": agent.name, "installed": agent.installed, "connected": False, "error": ""}
        try:
            state["connected"] = agent.connected
        except (AgentError, OSError) as exc:
            state["error"] = str(exc)
        states.append(state)
    return states


def served_models(url: str, key: Optional[str] = None) -> List[dict]:
    """Models of the server at `url` that are loaded, so that their context length is known."""
    request = urllib.request.Request(f"{url}/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(request, timeout=10) as answer:
        models = [m for m in json.load(answer)["data"] if "context_length" in m]
    if not models:
        raise AgentError(f"No model is loaded at {url}. Load one, then connect.")
    return models


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Connect a coding agent on this machine to a running Water server.")
    ap.add_argument("agent", nargs="?", choices=sorted(AGENTS))
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="Address of the server, ending in /v1")
    ap.add_argument("--remove", action="store_true", help="Take Water out of the agent's configuration")
    args = ap.parse_args(argv)
    try:
        if args.agent is None:
            for a in agent_states():
                print(f"{a['id']:10} {a['error'] or ('connected' if a['connected'] else 'installed' if a['installed'] else 'not found')}")
            return 0
        agent = AGENTS[args.agent]
        if args.remove:
            print(f"Removed Water from {agent.disconnect()}")
            return 0
        key = os.environ.get(KEY_VARIABLE)
        models = served_models(args.url.rstrip("/"), key)
        path = agent.connect(args.url.rstrip("/"), bool(key), models)
        print(f"Added {', '.join(m['id'] for m in models)} to {path}\nStart it with: {agent.start.format(model=models[0]['id'])}")
        return 0
    except (AgentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

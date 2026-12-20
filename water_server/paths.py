"""Cross-platform XDG / macOS / Windows path resolution for OhRats Water.

Supports an optional WATER_HOME override to root config, data, state, and cache
under a single directory (useful for isolated dev runs or containers).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

APP_NAME = "water"
ROOT = Path(__file__).resolve().parent.parent


def _home_override() -> Path | None:
    raw = os.environ.get("WATER_HOME", "").strip()
    if not raw:
        return None
    return Path(os.path.expanduser(raw)).resolve()


def config_dir() -> Path:
    override = _home_override()
    if override is not None:
        return override / "config"
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_NAME


def data_dir() -> Path:
    override = _home_override()
    if override is not None:
        return override / "data"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME / "data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


def state_dir() -> Path:
    override = _home_override()
    if override is not None:
        return override / "state"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME / "state"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / APP_NAME
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / APP_NAME


def cache_dir() -> Path:
    override = _home_override()
    if override is not None:
        return override / "cache"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME / "cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP_NAME
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / APP_NAME


def env_path() -> Path:
    """Prefer repo-local .env when present; otherwise use platform config dir."""
    repo_env = ROOT / ".env"
    if repo_env.is_file():
        return repo_env
    return config_dir() / ".env"


def env_write_path() -> Path:
    """Write target for .env updates from the UI."""
    repo_env = ROOT / ".env"
    if repo_env.is_file():
        return repo_env
    cfg = config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    return cfg / ".env"


def db_path() -> Path:
    return state_dir() / "state.db"


def default_output_dir() -> Path:
    raw = os.environ.get("WATER_OUTPUT_DIR", "").strip()
    if raw:
        return Path(os.path.expanduser(raw))
    return data_dir() / "models"


def default_model_dirs() -> List[str]:
    env_dirs = [d.strip() for d in os.environ.get("WATER_MODEL_DIRS", "").split(",") if d.strip()]
    if env_dirs:
        return env_dirs
    candidates = [
        "/models",
        str(default_output_dir()),
        str(Path.home() / "models"),
        str(Path.home() / "water_qwen4_out"),
        str(Path.home() / "water_muse_out"),
    ]
    seen: set[str] = set()
    out: List[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out

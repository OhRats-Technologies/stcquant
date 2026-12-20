"""Zero-dependency .env loader/writer and optional session/bearer authentication."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path
from typing import Dict, Optional, Set

from water_server.paths import env_path, env_write_path


def load_dotenv(path: Path | None = None) -> Dict[str, str]:
    path = path or env_path()
    loaded: Dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        loaded[k] = v
        os.environ.setdefault(k, v)
    return loaded


def update_dotenv(updates: Dict[str, str], path: Path | None = None) -> None:
    path = path or env_write_path()
    lines: list[str] = []
    seen: Set[str] = set()
    if path.is_file():
        for raw in path.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k in updates:
                    lines.append(f"{k}={updates[k]}")
                    os.environ[k] = updates[k]
                    seen.add(k)
                    continue
            lines.append(raw)
    for k, v in updates.items():
        if k not in seen:
            lines.append(f"{k}={v}")
            os.environ[k] = v
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class AuthManager:
    def __init__(self) -> None:
        self._sessions: Set[str] = set()

    @property
    def password(self) -> str:
        return os.environ.get("WATER_PASSWORD", "").strip()

    @property
    def api_key(self) -> str:
        return os.environ.get("WATER_API_KEY", "").strip()

    @property
    def hf_token(self) -> str:
        return os.environ.get("HF_TOKEN", "").strip()

    @property
    def auth_enabled(self) -> bool:
        return bool(self.password)

    def create_session(self) -> str:
        tok = secrets.token_urlsafe(32)
        self._sessions.add(tok)
        return tok

    def revoke_session(self, tok: str) -> None:
        self._sessions.discard(tok)

    def verify_password(self, candidate: str) -> bool:
        if not self.password:
            return True
        return hmac.compare_digest(candidate.encode("utf-8"), self.password.encode("utf-8"))

    def is_authorized(self, cookie_header: Optional[str], auth_header: Optional[str]) -> bool:
        if not self.auth_enabled and not self.api_key:
            return True
        if auth_header and auth_header.startswith("Bearer "):
            tok = auth_header[7:].strip()
            if self.api_key and hmac.compare_digest(tok, self.api_key):
                return True
            if tok in self._sessions:
                return True
        if cookie_header:
            for part in cookie_header.split(";"):
                kv = part.strip()
                if kv.startswith("water_session="):
                    val = kv.split("=", 1)[1].strip()
                    if val in self._sessions:
                        return True
        return not self.auth_enabled

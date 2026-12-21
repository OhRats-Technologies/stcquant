"""Local Sentry-style telemetry & error ontology for OhRats Water."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Optional

VALID_SOURCES = frozenset({"frontend", "backend", "http", "sse", "hub", "engine"})
VALID_LEVELS = frozenset({"info", "warn", "error", "fatal"})
VALID_CATEGORIES = frozenset({
    "runtime.exception",
    "runtime.rejection",
    "http.error",
    "http.slow",
    "http.timeout",
    "sse.disconnect",
    "sse.reconnect",
    "nav.slow",
    "nav.stall",
    "ui.longtask",
    "hub.error",
    "backend.exception",
    "backend.slow",
    "engine.error",
})

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")


def make_fingerprint(source: str, category: str, code: str, route: str, message: str) -> str:
    """Stable Sentry-style issue fingerprint grouping identical root causes."""
    norm_msg = _HEX_RE.sub("<id>", message.strip().splitlines()[0] if message else "")
    norm_msg = _NUM_RE.sub("<n>", norm_msg)[:140]
    raw = f"{source}|{category}|{code}|{route.split('?')[0]}|{norm_msg}"
    return hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def record_telemetry(
    store,
    bus,
    *,
    source: str,
    level: str,
    category: str,
    message: str,
    code: str = "",
    page: str = "",
    route: str = "",
    duration_ms: float = 0.0,
    stack: str = "",
    context: Optional[Dict[str, Any]] = None,
    ts: Optional[float] = None,
) -> dict:
    src = source if source in VALID_SOURCES else "frontend"
    lvl = level if level in VALID_LEVELS else "error"
    cat = category if category in VALID_CATEGORIES else "runtime.exception"
    fp = make_fingerprint(src, cat, code, route, message)
    ev = store.add_telemetry(
        source=src,
        level=lvl,
        category=cat,
        message=message,
        fingerprint=fp,
        code=code,
        page=page,
        route=route,
        duration_ms=duration_ms,
        stack=stack,
        context=context,
        ts=ts,
    )
    if bus is not None:
        bus.emit("telemetry.event", ev)
    if lvl in ("error", "fatal"):
        store.add_log("error", src, f"[{cat}] {route or page}: {message[:220]}")
    return ev

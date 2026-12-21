"""Pure-stdlib Hugging Face Hub search and OhRats Water Quants catalog inspector."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

_CACHE_LOCK = threading.Lock()
_CACHE_TTL_S = 300.0
_LIST_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
_DETAIL_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}

_USER_AGENT = "OhRats-Water/1.0"


def _hf_get_json(url: str, hf_token: str = "", timeout: float = 15.0) -> Any:
    headers = {"User-Agent": _USER_AGENT}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _hf_get_text(url: str, hf_token: str = "", timeout: float = 10.0) -> str:
    headers = {"User-Agent": _USER_AGENT}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _normalize_repo(item: Dict[str, Any]) -> Dict[str, Any]:
    rid = str(item.get("id") or item.get("modelId") or "")
    author = rid.split("/")[0] if "/" in rid else str(item.get("author") or "")
    name = rid.split("/", 1)[1] if "/" in rid else rid
    tags = [str(t) for t in (item.get("tags") or []) if isinstance(t, str)]
    # Filter noisy internal tags
    clean_tags = [
        t for t in tags
        if not t.startswith(("region:", "endpoints_", "arxiv:", "base_model:", "license:"))
    ][:6]
    return {
        "id": rid,
        "name": name,
        "author": author,
        "likes": int(item.get("likes") or 0),
        "downloads": int(item.get("downloads") or 0),
        "last_modified": str(item.get("lastModified") or item.get("createdAt") or ""),
        "pipeline_tag": str(item.get("pipeline_tag") or ""),
        "tags": clean_tags,
        "is_ohrats": author.lower() == "ohrats",
    }


def search_hub_models(
    query: str = "",
    author: str = "OhRats",
    hf_token: str = "",
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Search Hugging Face for OhRats Water Quants (default) or any HF model repo."""
    q = query.strip()
    auth = author.strip()
    cache_key = f"{auth.lower()}|{q.lower()}"
    now = time.time()
    if not force:
        with _CACHE_LOCK:
            hit = _LIST_CACHE.get(cache_key)
            if hit and (now - hit[0]) < _CACHE_TTL_S:
                return hit[1]

    results: List[Dict[str, Any]] = []
    # Direct org/repo lookup when query contains '/'
    if "/" in q and " " not in q:
        try:
            url = f"https://huggingface.co/api/models/{urllib.parse.quote(q, safe='/')}"
            raw = _hf_get_json(url, hf_token=hf_token)
            if isinstance(raw, dict) and raw.get("id"):
                results = [_normalize_repo(raw)]
        except Exception:
            results = []

    if not results:
        params: Dict[str, str] = {"limit": "40", "sort": "downloads", "direction": "-1"}
        if auth and auth.lower() != "all":
            params["author"] = auth
        if q:
            params["search"] = q
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(params)
        raw_list = _hf_get_json(url, hf_token=hf_token)
        if isinstance(raw_list, list):
            for it in raw_list:
                if not isinstance(it, dict):
                    continue
                norm = _normalize_repo(it)
                # Exclude GGUF-only repos when searching all HF unless user explicitly typed gguf
                if auth.lower() == "all" and "gguf" not in q.lower() and "gguf" in norm["name"].lower():
                    continue
                results.append(norm)

    # Sort OhRats official repos first, then by likes/downloads
    results.sort(key=lambda r: (0 if r["is_ohrats"] else 1, -r["likes"], -r["downloads"], r["name"].lower()))
    with _CACHE_LOCK:
        _LIST_CACHE[cache_key] = (now, results)
    return results


def get_hub_repo_detail(
    repo_id: str,
    hf_token: str = "",
    force: bool = False,
) -> Dict[str, Any]:
    """Fetch a repo's downloadable Water quant / drafter / BF16 variants and README excerpt."""
    rid = repo_id.strip().strip("/")
    now = time.time()
    if not force:
        with _CACHE_LOCK:
            hit = _DETAIL_CACHE.get(rid)
            if hit and (now - hit[0]) < _CACHE_TTL_S:
                return hit[1]

    meta_url = f"https://huggingface.co/api/models/{urllib.parse.quote(rid, safe='/')}"
    tree_url = f"https://huggingface.co/api/models/{urllib.parse.quote(rid, safe='/')}/tree/main?recursive=true"
    meta = _hf_get_json(meta_url, hf_token=hf_token)
    items = _hf_get_json(tree_url, hf_token=hf_token)
    if not isinstance(items, list):
        items = []

    # Group files by top-level directory (for multi-quant Water repos) or root
    groups: Dict[str, List[Dict[str, Any]]] = {}
    root_files: List[Dict[str, Any]] = []
    has_readme = False
    for it in items:
        if not isinstance(it, dict) or it.get("type") != "file":
            continue
        p = str(it.get("path") or "")
        if p.lower() == "readme.md":
            has_readme = True
        if "/" in p:
            top = p.split("/", 1)[0]
            if top.startswith(".") or top in ("assets", "images", "img"):
                continue
            groups.setdefault(top, []).append(it)
        else:
            root_files.append(it)

    variants: List[Dict[str, Any]] = []

    def _build_variant(subdir: str, flist: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        names = [str(f.get("path") or "") for f in flist]
        st_files = [n for n in names if n.endswith(".safetensors")]
        if not st_files:
            return None
        total_bytes = sum(int(f.get("size") or 0) for f in flist)
        has_manifest = any(n.endswith("trellis2d_manifest.json") for n in names)
        low = (subdir or rid).lower()
        if "dflash" in low:
            kind = "water_drafter"
            fmt = "DFlash-2 Drafter"
        elif has_manifest or "trellis" in low or "water" in low:
            kind = "water_quant"
            fmt = "Trellis2D" if (has_manifest or "trellis" in low) else "Water Quant"
        else:
            kind = "base_bf16"
            fmt = "BF16 Safetensors"
        repo_short = rid.split("/")[-1]
        if subdir:
            local_name = subdir if repo_short.lower() in subdir.lower() else f"{repo_short}-{subdir}"
        else:
            local_name = repo_short
        return {
            "subdir": subdir,
            "label": subdir or repo_short,
            "local_name": local_name,
            "kind": kind,
            "format": fmt,
            "has_manifest": has_manifest,
            "n_files": len(flist),
            "n_shards": len(st_files),
            "size_gb": round(total_bytes / (1024.0 ** 3), 2),
            "size_bytes": total_bytes,
        }

    for sub, flist in sorted(groups.items()):
        v = _build_variant(sub, flist)
        if v is not None:
            variants.append(v)

    if not variants and root_files:
        v = _build_variant("", root_files)
        if v is not None:
            variants.append(v)

    # Sort: Trellis2D runnable quants first, then drafters, then other quants by size
    variants.sort(
        key=lambda v: (
            0 if (v["kind"] == "water_quant" and v["has_manifest"]) else 1 if v["kind"] == "water_drafter" else 2,
            v["size_bytes"],
        )
    )

    readme_excerpt = ""
    if has_readme:
        try:
            raw_md = _hf_get_text(
                f"https://huggingface.co/{urllib.parse.quote(rid, safe='/')}/raw/main/README.md",
                hf_token=hf_token,
            )
            # Strip YAML frontmatter
            if raw_md.startswith("---"):
                end_fm = raw_md.find("\n---", 3)
                if end_fm != -1:
                    raw_md = raw_md[end_fm + 4 :].lstrip()
            readme_excerpt = raw_md[:48000].strip()
        except Exception:
            readme_excerpt = ""

    detail = {
        "repo": _normalize_repo(meta if isinstance(meta, dict) else {"id": rid}),
        "variants": variants,
        "readme_excerpt": readme_excerpt,
        "url": f"https://huggingface.co/{rid}",
    }
    with _CACHE_LOCK:
        _DETAIL_CACHE[rid] = (now, detail)
    return detail


_AVATAR_CACHE_DIR = Path(
    os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
) / "ohrats-water" / "avatars"
_AVATAR_TTL_S = 7 * 86400.0
_AVATAR_NEG_TTL_S = 600.0
_AVATAR_MEM: Dict[str, Tuple[float, bytes, str]] = {}
_AVATAR_NEG: Dict[str, float] = {}
_ORG_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".gif": "image/gif",
}
_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/svg+xml": ".svg",
    "image/gif": ".gif",
}


def get_hf_avatar(org: str, hf_token: str = "") -> Optional[Tuple[bytes, str]]:
    """Fetch and disk-cache an organization or user avatar from Hugging Face."""
    clean = org.strip()
    if not _ORG_RE.match(clean):
        return None
    key = clean.lower()
    now = time.time()

    with _CACHE_LOCK:
        hit = _AVATAR_MEM.get(key)
        if hit and (now - hit[0]) < _AVATAR_TTL_S:
            return hit[1], hit[2]
        neg_ts = _AVATAR_NEG.get(key)
        if neg_ts and (now - neg_ts) < _AVATAR_NEG_TTL_S:
            return None

    # Check disk cache
    try:
        if _AVATAR_CACHE_DIR.is_dir():
            for ext, mime in _EXT_TO_MIME.items():
                fp = _AVATAR_CACHE_DIR / f"{key}{ext}"
                if fp.is_file() and (now - fp.stat().st_mtime) < _AVATAR_TTL_S:
                    raw = fp.read_bytes()
                    if raw:
                        with _CACHE_LOCK:
                            _AVATAR_MEM[key] = (now, raw, mime)
                        return raw, mime
    except OSError:
        pass

    # Query Hugging Face organizations -> users avatar endpoint
    avatar_url = ""
    for kind in ("organizations", "users"):
        try:
            url = f"https://huggingface.co/api/{kind}/{urllib.parse.quote(clean)}/avatar"
            data = _hf_get_json(url, hf_token=hf_token, timeout=8.0)
            if isinstance(data, dict) and isinstance(data.get("avatarUrl"), str) and data["avatarUrl"]:
                avatar_url = data["avatarUrl"]
                break
        except Exception:
            continue

    if not avatar_url:
        with _CACHE_LOCK:
            _AVATAR_NEG[key] = now
        return None

    if avatar_url.startswith("/"):
        avatar_url = "https://huggingface.co" + avatar_url

    try:
        headers = {"User-Agent": _USER_AGENT}
        if hf_token and "huggingface.co" in avatar_url:
            headers["Authorization"] = f"Bearer {hf_token}"
        req = urllib.request.Request(avatar_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            raw = resp.read(2 * 1024 * 1024)
            ctype = (resp.headers.get("Content-Type") or "image/png").split(";")[0].strip().lower()
    except Exception:
        with _CACHE_LOCK:
            _AVATAR_NEG[key] = now
        return None

    if not raw:
        with _CACHE_LOCK:
            _AVATAR_NEG[key] = now
        return None

    ext = _MIME_TO_EXT.get(ctype, ".png")
    mime = _EXT_TO_MIME.get(ext, "image/png")
    try:
        _AVATAR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (_AVATAR_CACHE_DIR / f"{key}{ext}").write_bytes(raw)
    except OSError:
        pass

    with _CACHE_LOCK:
        _AVATAR_MEM[key] = (now, raw, mime)
    return raw, mime

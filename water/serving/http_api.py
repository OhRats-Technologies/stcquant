"""OpenAI-compatible HTTP server and single-resident JIT model daemon for Water."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import tomllib
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import torch

from water.serving.chat import (
    _OpenAIStreamAdapter,
    _parse_generated_message,
    _prepare_messages_and_tools,
    _render_chat_prompt,
    expand_image_placeholders,
    expand_video_placeholders,
    extract_images_from_messages,
    extract_reasoning_effort,
    extract_videos_from_messages,
    promote_linked_videos,
)
from water.serving.engine import WaterEngine, run_benchmark
from water.serving.sampling import SamplingParams, StopSequenceFilter
from water.serving.scheduler import WaterContinuousScheduler


class _FIFORequestQueue:
    """Fair single-GPU FIFO turnstile so concurrent requests run strictly in arrival order."""

    def __init__(self, timeout_s: float = 600.0):
        self._cond = threading.Condition()
        self._queue: "deque[int]" = deque()
        self._next_ticket = 0
        self._busy = False
        self._timeout_s = float(timeout_s)

    def acquire(self, cancel_event: Optional[threading.Event] = None) -> bool:
        deadline = time.monotonic() + self._timeout_s if self._timeout_s > 0 else None
        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._queue.append(ticket)
            while self._busy or self._queue[0] != ticket:
                if cancel_event is not None and cancel_event.is_set():
                    try:
                        self._queue.remove(ticket)
                    except ValueError:
                        pass
                    self._cond.notify_all()
                    return False
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        try:
                            self._queue.remove(ticket)
                        except ValueError:
                            pass
                        self._cond.notify_all()
                        return False
                    self._cond.wait(timeout=min(rem, 0.25))
                else:
                    self._cond.wait(timeout=0.25)
            self._queue.popleft()
            self._busy = True
            return True

    def release(self) -> None:
        with self._cond:
            self._busy = False
            self._cond.notify_all()

    @property
    def depth(self) -> int:
        with self._cond:
            return len(self._queue) + (1 if self._busy else 0)


def _prepare_chat_inputs(
    engine: WaterEngine, body: dict
) -> Tuple[str, List[dict], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Render chat prompt and, if present, encode attached images/videos into LLM embeddings."""
    messages, tools = _prepare_messages_and_tools(body)
    messages = promote_linked_videos(messages)
    prompt_text = _render_chat_prompt(engine.tokenizer, messages, tools, body)
    image_urls = extract_images_from_messages(messages)
    video_urls = extract_videos_from_messages(messages)
    image_embeds: Optional[torch.Tensor] = None
    video_embeds: Optional[torch.Tensor] = None
    if image_urls:
        if not getattr(engine, "supports_vision", False):
            raise ValueError(
                f"Model {getattr(engine, 'model_type', 'unknown')!r} does not have vision weights loaded."
            )
        image_embeds, token_counts = engine.prepare_images(image_urls)
        start_tok, patch_tok, end_tok = getattr(
            engine,
            "image_placeholder_tokens",
            ("<|image_start|>", "<|patch|>", "<|image_end|>"),
        )
        prompt_text = expand_image_placeholders(
            prompt_text,
            token_counts,
            start_tok=start_tok,
            patch_tok=patch_tok,
            end_tok=end_tok,
        )
    if video_urls:
        if not getattr(engine, "supports_vision", False):
            raise ValueError(
                f"Model {getattr(engine, 'model_type', 'unknown')!r} does not have vision weights loaded."
            )
        video_embeds, video_metas = engine.prepare_videos(video_urls)
        prompt_text = expand_video_placeholders(prompt_text, video_metas)
    return prompt_text, tools, image_embeds, video_embeds


def _extract_session_id(headers, body: dict) -> Optional[str]:
    for key in ("X-Session-Id", "Session-Id", "X-OpenCode-Session-Id"):
        val = headers.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:128]
    raw = body.get("session_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()[:128]
    return None


def _log_request_stats(prompt_tokens: int, seen_tokens: int, st: dict, cancelled: bool = False) -> dict:
    ttft_ms = float(st.get("prefill_ms", 0.0) or 0.0)
    cached = int(st.get("prefix_cached_tokens", 0) or 0)
    dec_s = float(st.get("decode_s", 0.0) or 0.0)
    steps = int(st.get("steps", 0) or 0)
    gen_dec = max(0, seen_tokens - 1)
    tok_s = round(gen_dec / dec_s, 1) if dec_s > 1e-6 and gen_dec > 0 else 0.0
    tau = round(gen_dec / steps, 2) if steps > 0 and gen_dec > 0 else 1.0
    tag = "cancelled" if cancelled else "done"
    print(
        f"[server] {tag} prompt={prompt_tokens} cached={cached} gen={seen_tokens} "
        f"ttft_ms={ttft_ms:.1f} decode_tok_s={tok_s:.1f} tau={tau:.2f}",
        flush=True,
    )
    return {
        "ttft_ms": round(ttft_ms, 1),
        "decode_tok_s": tok_s,
        "tau": tau,
        "prefix_cached_tokens": cached,
    }


def _resolve_max_tokens(body: dict, remaining: int, default_max_tokens: int) -> int:
    requested_max = body.get("max_tokens")
    if requested_max is None:
        requested_max = body.get("max_completion_tokens")
    if requested_max is not None:
        return max(1, min(int(requested_max), remaining))
    if default_max_tokens > 0:
        return max(1, min(int(default_max_tokens), remaining))
    return remaining


class WaterModelManager:
    """Single-GPU JIT model manager (keeps only the active model in VRAM)."""

    def __init__(
        self,
        registry: Dict[str, dict],
        device: torch.device,
        max_seq_len: int = 0,
        kv_bits_k: int = -1,
        kv_bits_v: int = -1,
        enable_prefix_cache: bool = True,
        cpu_embed: bool = False,
    ):
        self.registry = registry
        self.device = device
        self.default_max_seq_len = max_seq_len
        self.kv_bits_k = kv_bits_k
        self.kv_bits_v = kv_bits_v
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self.cpu_embed = bool(cpu_embed)
        self.active_id: Optional[str] = None
        self.active_engine: Optional[WaterEngine] = None
        self.active_scheduler: Optional[WaterContinuousScheduler] = None
        self._lock = threading.Lock()

    def unload(self):
        if self.active_scheduler is not None:
            self.active_scheduler.stop()
            self.active_scheduler = None
        if self.active_engine is not None:
            print(f"[water-daemon] Unloading {self.active_id}...", flush=True)
            del self.active_engine
            self.active_engine = None
            self.active_id = None
            gc.collect()
            torch.cuda.empty_cache()

    def get_engine(self, model_id: Optional[str] = None) -> Tuple[str, WaterEngine]:
        with self._lock:
            if not model_id or model_id not in self.registry:
                model_id = self.active_id or next(iter(self.registry.keys()))
            if self.active_id == model_id and self.active_engine is not None:
                return model_id, self.active_engine
            self.unload()
            spec = self.registry[model_id]
            print(f"[water-daemon] JIT loading {model_id} from {spec['model_dir']}...", flush=True)
            eng = WaterEngine(
                spec["model_dir"],
                spec.get("draft_dir"),
                device=self.device,
                max_seq_len=int(spec.get("max_seq_len", self.default_max_seq_len)),
                use_selector=bool(spec.get("use_selector", False)),
                use_tree=bool(spec.get("use_tree", True)),
                kv_quant_bits_k=int(spec.get("kv_bits_k", self.kv_bits_k)),
                kv_quant_bits_v=int(spec.get("kv_bits_v", self.kv_bits_v)),
                enable_prefix_cache=bool(spec.get("enable_prefix_cache", self.enable_prefix_cache)),
                cpu_embed=bool(spec.get("cpu_embed", self.cpu_embed)),
            )
            self.active_id = model_id
            self.active_engine = eng
            self.active_scheduler = WaterContinuousScheduler(eng)
            return model_id, eng


def _handle_completion(
    handler: BaseHTTPRequestHandler,
    engine: WaterEngine,
    model_id: str,
    body: dict,
    queue: _FIFORequestQueue,
    default_max_tokens: int = 0,
    log_prefix: str = "[server]",
    scheduler: Optional[WaterContinuousScheduler] = None,
) -> None:
    """Shared SSE/JSON completion handler for both single-model and daemon modes."""
    sampling = SamplingParams.from_openai_body(body)
    stream = bool(body.get("stream", False))
    session_id = _extract_session_id(handler.headers, body)
    cancel_event = threading.Event()

    use_sched = scheduler is not None
    if not use_sched:
        if not queue.acquire(cancel_event=cancel_event):
            handler._send_json(503, {"error": {"message": "Server busy: request queue timed out."}})
            return

    gen = None
    try:
        tools: List[dict] = []
        image_embeds: Optional[torch.Tensor] = None
        video_embeds: Optional[torch.Tensor] = None
        if handler.path == "/v1/chat/completions":
            try:
                prompt_text, tools, image_embeds, video_embeds = _prepare_chat_inputs(engine, body)
            except ValueError as exc:
                handler._send_json(400, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                print(f"{log_prefix} ERROR media processing failed: {type(exc).__name__}: {exc}", flush=True)
                handler._send_json(400, {"error": {"message": f"Media processing failed: {type(exc).__name__}: {exc}"}})
                return
        else:
            prompt_text = body.get("prompt", "")

        prompt_ids = engine.tokenizer.encode(prompt_text, add_special_tokens=False)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        max_ctx = int(getattr(engine, "max_seq_len", 2048))
        if not prompt_ids:
            handler._send_json(400, {"error": {"message": "Prompt is empty."}})
            return
        if len(prompt_ids) > max_ctx:
            handler._send_json(
                400,
                {"error": {"message": f"Prompt has {len(prompt_ids)} tokens; server context limit is {max_ctx}."}},
            )
            return
        remaining = max(1, max_ctx - len(prompt_ids))
        max_tokens = _resolve_max_tokens(body, remaining, default_max_tokens)
        print(
            f"{log_prefix} request prompt={len(prompt_ids)} tools={len(tools)} "
            f"images={0 if image_embeds is None else image_embeds.shape[0]} "
            f"videos={0 if video_embeds is None else video_embeds.shape[0]} "
            f"max_tokens={max_tokens} effort={extract_reasoning_effort(body) or 'default'} "
            f"session={session_id or '-'} stream={stream}",
            flush=True,
        )

        if use_sched:
            gen = scheduler.submit_stream(
                prompt_ids,
                max_new_tokens=max_tokens,
                sampling=sampling,
                image_embeds=image_embeds,
                video_embeds=video_embeds,
                session_id=session_id,
                cancel_event=cancel_event,
            )
        else:
            gen = engine.generate_stream(
                prompt_ids,
                max_new_tokens=max_tokens,
                sampling=sampling,
                image_embeds=image_embeds,
                video_embeds=video_embeds,
                session_id=session_id,
                cancel_event=cancel_event,
            )
        try:
            first_item = next(gen)
        except StopIteration:
            first_item = None
        except Exception as exc:
            print(f"{log_prefix} ERROR generation failed: {type(exc).__name__}: {exc}", flush=True)
            handler._send_json(500, {"error": {"message": f"Generation failed: {type(exc).__name__}: {exc}"}})
            return

        def _all_items():
            if first_item is not None:
                yield first_item
            yield from gen

        if stream:
            handler.send_response(200)
            handler._cors()
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-Accel-Buffering", "no")
            handler.end_headers()
            adapter = _OpenAIStreamAdapter(engine.tokenizer, prompt_ids, tools)
            seen_tokens = 0
            last_st: dict = {}
            cancelled = False

            def _write_bytes(data: bytes) -> None:
                handler.wfile.write(data)
                handler.wfile.flush()

            def _write_delta(delta: dict) -> None:
                chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                _write_bytes(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))

            stop_filter = StopSequenceFilter(sampling.stop)
            try:
                for delta in adapter.initial_deltas():
                    _write_delta(delta)
                for new_toks, st in _all_items():
                    last_st = st
                    seen_tokens += len(new_toks)
                    hit_stop = False
                    for delta in adapter.feed(new_toks):
                        if "content" in delta and stop_filter.stops:
                            safe_txt, hit_stop = stop_filter.feed(delta["content"])
                            if safe_txt:
                                _write_delta({**delta, "content": safe_txt})
                            if hit_stop:
                                break
                        else:
                            _write_delta(delta)
                    if hit_stop:
                        break
                final_deltas, finish_reason = adapter.finalize()
                if stop_filter.stopped:
                    finish_reason = "stop"
                elif finish_reason == "stop" and max_tokens and seen_tokens >= max_tokens:
                    finish_reason = "length"
                for delta in final_deltas:
                    if "content" in delta and stop_filter.stops:
                        safe_txt, _ = stop_filter.feed(delta["content"])
                        if safe_txt:
                            _write_delta({**delta, "content": safe_txt})
                    elif not stop_filter.stopped:
                        _write_delta(delta)
                if stop_filter.stops and not stop_filter.stopped:
                    rem_txt = stop_filter.flush()
                    if rem_txt:
                        _write_delta({"content": rem_txt})
                done_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                payload = f"data: {json.dumps(done_chunk)}\n\n"
                so = body.get("stream_options")
                if isinstance(so, dict) and so.get("include_usage"):
                    usage_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": seen_tokens,
                            "total_tokens": len(prompt_ids) + seen_tokens,
                        },
                    }
                    payload += f"data: {json.dumps(usage_chunk)}\n\n"
                payload += "data: [DONE]\n\n"
                _write_bytes(payload.encode("utf-8"))
                _log_request_stats(len(prompt_ids), seen_tokens, last_st)
            except (BrokenPipeError, ConnectionResetError):
                cancelled = True
                cancel_event.set()
                _log_request_stats(len(prompt_ids), seen_tokens, last_st, cancelled=True)
            except Exception as exc:
                sys.stderr.write(f"{log_prefix} stream error: {type(exc).__name__}: {exc}\n")
                try:
                    err = {"error": {"message": f"Generation failed: {type(exc).__name__}: {exc}"}}
                    _write_bytes(f"data: {json.dumps(err)}\n\n".encode("utf-8"))
                except Exception:
                    cancel_event.set()
        else:
            out_ids: List[int] = []
            last_st = {}
            try:
                for new_toks, st in _all_items():
                    out_ids.extend(new_toks)
                    last_st = st
            except Exception as exc:
                print(f"{log_prefix} ERROR generation failed: {type(exc).__name__}: {exc}", flush=True)
                handler._send_json(500, {"error": {"message": f"Generation failed: {type(exc).__name__}: {exc}"}})
                return
            msg, finish_reason = _parse_generated_message(engine, prompt_ids, tools, out_ids, max_tokens)
            if sampling.stop and isinstance(msg.get("content"), str):
                sf_ns = StopSequenceFilter(sampling.stop)
                em_ns, hit_ns = sf_ns.feed(msg["content"])
                msg["content"] = em_ns if hit_ns else (em_ns + sf_ns.flush())
                if hit_ns:
                    finish_reason = "stop"
            handler._send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(out_ids),
                    "total_tokens": len(prompt_ids) + len(out_ids),
                },
                "water_stats": last_st,
                "timings": _log_request_stats(len(prompt_ids), len(out_ids), last_st),
            })
    finally:
        cancel_event.set()
        if gen is not None:
            try:
                gen.close()
            except Exception:
                pass
        if not use_sched:
            engine.release_request_memory()
            queue.release()


def _make_handler(
    manager: Optional[WaterModelManager],
    single_engine: Optional[WaterEngine],
    single_model_name: str,
    queue: _FIFORequestQueue,
    default_max_tokens: int,
    log_prefix: str,
    single_scheduler: Optional[WaterContinuousScheduler] = None,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"{log_prefix} {self.address_string()} - {fmt % args}\n")

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Id, Session-Id")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                loaded = manager.active_id if manager is not None else single_model_name
                active_eng = manager.active_engine if manager is not None else single_engine
                gen_runner = getattr(active_eng, "generic_runner", None) if active_eng is not None else None
                self._send_json(200, {
                    "status": "ok",
                    "server": "water",
                    "loaded_model": loaded,
                    "model_type": getattr(active_eng, "model_type", None) if active_eng is not None else None,
                    "decode_backend": getattr(gen_runner, "decode_backend", None) if gen_runner is not None else None,
                    "max_seq_len": getattr(active_eng, "max_seq_len", None) if active_eng is not None else None,
                    "vision": bool(getattr(active_eng, "supports_vision", False)) if active_eng is not None else False,
                    "queue_depth": (
                        manager.active_scheduler.depth
                        if (manager is not None and manager.active_scheduler is not None)
                        else (single_scheduler.depth if single_scheduler is not None else queue.depth)
                    ),
                    "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                })
            elif self.path in ("/v1/models", "/api/v1/models"):
                if manager is not None:
                    active_eng = manager.active_engine
                    active_gen = getattr(active_eng, "generic_runner", None) if active_eng is not None else None
                    data = [
                        {
                            "id": mid,
                            "object": "model",
                            "owned_by": "water",
                            "loaded": (mid == manager.active_id),
                            "model_type": getattr(active_eng, "model_type", None) if mid == manager.active_id and active_eng is not None else None,
                            "decode_backend": getattr(active_gen, "decode_backend", None) if mid == manager.active_id and active_gen is not None else None,
                            "max_seq_len": getattr(active_eng, "max_seq_len", None) if mid == manager.active_id and active_eng is not None else None,
                            "capabilities": {
                                "vision": bool(getattr(active_eng, "supports_vision", False))
                                if mid == manager.active_id and active_eng is not None
                                else None,
                                "video": bool(getattr(active_eng, "supports_video", getattr(active_eng, "supports_vision", False)))
                                if mid == manager.active_id and active_eng is not None
                                else None,
                            },
                        }
                        for mid in manager.registry.keys()
                    ]
                else:
                    single_gen = getattr(single_engine, "generic_runner", None)
                    data = [
                        {
                            "id": single_model_name,
                            "object": "model",
                            "owned_by": "water",
                            "loaded": True,
                            "model_type": getattr(single_engine, "model_type", None),
                            "decode_backend": getattr(single_gen, "decode_backend", None) if single_gen is not None else None,
                            "max_seq_len": getattr(single_engine, "max_seq_len", None),
                            "capabilities": {
                                "vision": bool(getattr(single_engine, "supports_vision", False)),
                                "video": bool(getattr(single_engine, "supports_video", getattr(single_engine, "supports_vision", False))),
                            },
                        }
                    ]
                self._send_json(200, {"object": "list", "data": data})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if manager is not None:
                if self.path == "/api/v1/unload":
                    with manager._lock:
                        manager.unload()
                    self._send_json(200, {"status": "unloaded"})
                    return
                if self.path == "/api/v1/load":
                    mid, _ = manager.get_engine(body.get("model"))
                    self._send_json(200, {"status": "loaded", "model": mid})
                    return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found"})
                return

            if manager is not None:
                model_id, engine = manager.get_engine(body.get("model"))
                active_sched = manager.active_scheduler
            else:
                model_id, engine = single_model_name, single_engine
                active_sched = single_scheduler

            _handle_completion(
                self,
                engine,
                model_id,
                body,
                queue=queue,
                default_max_tokens=default_max_tokens,
                log_prefix=log_prefix,
                scheduler=active_sched,
            )

    return Handler


def start_daemon(
    manager: WaterModelManager,
    host: str,
    port: int,
    default_max_tokens: int = 0,
    queue_timeout_s: float = 600.0,
):
    queue = _FIFORequestQueue(timeout_s=queue_timeout_s)
    handler = _make_handler(manager, None, "", queue, default_max_tokens, "[water-daemon]")
    srv = ThreadingHTTPServer((host, port), handler)
    print(f"[water-daemon] Listening on http://{host}:{port}/v1 (models={list(manager.registry.keys())})", flush=True)
    srv.serve_forever()


def start_server(
    engine: WaterEngine,
    host: str,
    port: int,
    model_name: str,
    default_max_tokens: int = 0,
    queue_timeout_s: float = 600.0,
):
    queue = _FIFORequestQueue(timeout_s=queue_timeout_s)
    scheduler = WaterContinuousScheduler(engine, queue_timeout_s=queue_timeout_s)
    handler = _make_handler(
        None, engine, model_name, queue, default_max_tokens, "[server]", single_scheduler=scheduler
    )
    srv = ThreadingHTTPServer((host, port), handler)
    print(
        f"[server] Listening on http://{host}:{port}/v1/chat/completions "
        f"(model={model_name}, continuous_batching=auto)",
        flush=True,
    )
    srv.serve_forever()


def _load_toml_config(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return data if isinstance(data, dict) else {}


def _resolve_arg(cli_val, cfg: dict, key: str, default):
    if cli_val is not None:
        return cli_val
    return cfg.get(key, default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Optional TOML config file (precedence: CLI > config > defaults)")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--draft-dir", default=None)
    ap.add_argument("--daemon", action="store_true", help="Run LM Studio-style JIT multi-model Water daemon")
    ap.add_argument("--registry", default=None, help="JSON file mapping model_id -> {model_dir, draft_dir, max_seq_len}")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Context window in tokens; 0 selects the largest power-of-two that fits VRAM",
    )
    ap.add_argument(
        "--default-max-tokens",
        type=int,
        default=None,
        help="Default completion limit when omitted by request (0 = remaining context)",
    )
    ap.add_argument(
        "--queue-timeout",
        type=float,
        default=None,
        help="Seconds a queued request waits for the GPU before returning HTTP 503",
    )
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable prefix KV reuse for reproducible runs")
    ap.add_argument("--cpu-embed", action="store_true", help="Pin embed_tokens weights in CPU RAM to save GPU VRAM")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--use-selector", action="store_true")
    ap.add_argument("--no-tree", action="store_true")
    ap.add_argument("--kv-bits-k", type=int, default=None, help="Water bit-plane K bits (-1=auto-optimal, 0=BF16, >0=force bits)")
    ap.add_argument("--kv-bits-v", type=int, default=None, help="Water bit-plane V bits (-1=auto-optimal, 0=BF16, >0=force bits)")
    args = ap.parse_args()

    cfg = _load_toml_config(args.config)
    model_dir = _resolve_arg(args.model_dir, cfg, "model_dir", None)
    draft_dir = _resolve_arg(args.draft_dir, cfg, "draft_dir", None)
    registry_path = _resolve_arg(args.registry, cfg, "registry", None)
    host = str(_resolve_arg(args.host, cfg, "host", "127.0.0.1"))
    port = int(_resolve_arg(args.port, cfg, "port", 8000))
    model_name = str(_resolve_arg(args.model_name, cfg, "model_name", "muse-glimmer-1.5-30b"))
    max_seq_len = int(_resolve_arg(args.max_seq_len, cfg, "max_seq_len", 0))
    default_max_tokens = int(_resolve_arg(args.default_max_tokens, cfg, "default_max_tokens", 0))
    queue_timeout_s = float(_resolve_arg(args.queue_timeout, cfg, "queue_timeout", 600.0))
    kv_bits_k = int(_resolve_arg(args.kv_bits_k, cfg, "kv_bits_k", -1))
    kv_bits_v = int(_resolve_arg(args.kv_bits_v, cfg, "kv_bits_v", -1))
    enable_prefix_cache = False if args.no_prefix_cache else bool(cfg.get("prefix_cache", True))
    cpu_embed = True if args.cpu_embed else bool(cfg.get("cpu_embed", False))

    dev = torch.device("cuda")
    if args.daemon or registry_path:
        if registry_path:
            registry = json.load(open(registry_path))
        else:
            registry = {}
            muse_dir = "/models/muse-trellis-12g-m4"
            muse_df = "/models/dflash2-trellis3-m4"
            if os.path.isdir(muse_dir):
                registry["muse-glimmer-1.5-30b"] = {
                    "model_dir": muse_dir,
                    "draft_dir": muse_df if os.path.isdir(muse_df) else None,
                    "max_seq_len": max_seq_len,
                }
            q4_dir = "/models/Qwen4-35B-A3B-Water-m3.0d4.0"
            q4_df = os.path.expanduser(os.environ.get("WATER_QWEN4_DRAFT_DIR", "~/water_qwen4_out/dflash2-qwen4-trellis3-m4"))
            if os.path.isdir(q4_dir):
                registry["qwen4-35b-a3b"] = {
                    "model_dir": q4_dir,
                    "draft_dir": q4_df if os.path.isdir(q4_df) else None,
                    "max_seq_len": max_seq_len,
                }
            if not registry and model_dir:
                registry[model_name] = {
                    "model_dir": model_dir,
                    "draft_dir": draft_dir,
                    "max_seq_len": max_seq_len,
                }
        mgr = WaterModelManager(
            registry,
            device=dev,
            max_seq_len=max_seq_len,
            kv_bits_k=kv_bits_k,
            kv_bits_v=kv_bits_v,
            enable_prefix_cache=enable_prefix_cache,
            cpu_embed=cpu_embed,
        )
        start_daemon(mgr, host, port, default_max_tokens=default_max_tokens, queue_timeout_s=queue_timeout_s)
        return

    if not model_dir:
        ap.error("--model-dir is required unless --daemon or --registry is specified")
    engine = WaterEngine(
        model_dir,
        draft_dir,
        device=dev,
        max_seq_len=max_seq_len,
        use_selector=args.use_selector,
        use_tree=not args.no_tree,
        kv_quant_bits_k=kv_bits_k,
        kv_quant_bits_v=kv_bits_v,
        enable_prefix_cache=enable_prefix_cache,
        cpu_embed=cpu_embed,
    )
    if args.bench:
        run_benchmark(engine, max_new_tokens=args.max_new_tokens)
    else:
        start_server(engine, host, port, model_name, default_max_tokens=default_max_tokens, queue_timeout_s=queue_timeout_s)


if __name__ == "__main__":
    main()

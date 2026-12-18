#!/usr/bin/env python3
"""OpenAI-compatible local inference server for Qwen4-35B-A3B F2BP (+ live MTP speculative decoding).

Designed for OpenCode (`@opencode/ai/providers/openai-compatible`):
  - Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming SSE & non-streaming)
  - Supports Qwen4 thinking (`reasoning_content` + `reasoning_effort: "none"`)
  - Supports OpenAI tool calling (Qwen4 XML `<tool_call>` -> OpenAI `tool_calls`)
  - Zero external web framework dependencies (uses stdlib ThreadingHTTPServer)
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_qwen4_stc2_local as rq  # noqa: E402
from stcquant.qwen4_runtime.mtp import MTPSpeculativeSession, load_mtp_drafter  # noqa: E402
from stcquant.triton_causal_conv1d import install_triton_causal_conv1d  # noqa: E402

_CALL_RE = re.compile(
    r"<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _coerce_param(val: str) -> Any:
    s = val.strip()
    if s in ("true", "false", "null"):
        return json.loads(s)
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except Exception:
            return val
    try:
        if "." in s or "e" in s.lower():
            return float(s)
        return int(s)
    except Exception:
        return val


def parse_qwen4_output(text: str) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Split raw assistant text into (reasoning_content, content, tool_calls)."""
    reasoning = ""
    rest = text
    if "</think>" in rest:
        pre, post = rest.split("</think>", 1)
        reasoning = pre.replace("<think>", "").strip()
        rest = post.lstrip("\n")
    elif rest.startswith("<think>"):
        reasoning = rest[len("<think>"):].strip()
        rest = ""

    tool_calls = []
    if "<tool_call>" in rest:
        for idx, m in enumerate(_CALL_RE.finditer(rest)):
            fn_name = m.group("name").strip()
            body = m.group("body")
            args: Dict[str, Any] = {}
            for am in _ARG_RE.finditer(body):
                args[am.group("key").strip()] = _coerce_param(am.group("value"))
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "index": idx,
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })
        rest = _CALL_RE.sub("", rest).strip()

    return reasoning, rest.strip(), tool_calls


def normalize_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten OpenAI multimodal content arrays into plain text for Qwen4ChatEncoder."""
    out = []
    for m in messages:
        nm = dict(m)
        c = nm.get("content")
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            nm["content"] = "\n".join(parts)
        elif c is None:
            nm["content"] = ""
        out.append(nm)
    return out


class Qwen4F2BPBackend:
    def __init__(self, model_dir: str, model_id: str, max_len: int = 32768):
        self.model_dir = model_dir
        self.model_id = model_id
        self.max_len = max_len
        self.lock = threading.Lock()
        self.device = torch.device("cuda")

        t0 = time.perf_counter()
        install_triton_causal_conv1d()
        rq.load_swar_lib()
        rq.SIGNS = rq.make_rht_signs(128, seed=42, device=self.device)

        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        sys.path.insert(0, model_dir)
        from encoding_qwen4 import Qwen4ChatEncoder
        self.encoder = Qwen4ChatEncoder(self.tok)

        self.eos_ids = {248044, 248046}
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)

        self.model = rq.load_model(model_dir, self.device, vision=False).eval()
        rq.patch_dense_int8(self.model)
        self.mtp, self.cfg_mtp = load_mtp_drafter(self.model, model_dir, self.device)
        self.session = MTPSpeculativeSession(
            self.model, self.mtp, self.cfg_mtp, self.device,
            max_len=max_len, max_k=7, draft_cells_P=384, draft_use_cells=True,
            free_dup_lm_head=True,
            use_f2bp_kv=True,
        )
        # Warm up and capture all CUDA graphs once at boot (skip_restore avoids 5.5 GiB KV clone!)
        self.session.prefill_and_capture(
            prompt_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            skip_restore=True,
        )
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        vram = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        print(
            f"[server] Ready: {model_id} from {model_dir} | "
            f"load={time.perf_counter()-t0:.1f}s | VRAM={vram:.2f} GiB | max_len={max_len}",
            flush=True,
        )

    def encode_prompt(self, req: Dict[str, Any]) -> Tuple[torch.Tensor, bool, Optional[int]]:
        messages = normalize_openai_messages(req.get("messages", []))
        tools = req.get("tools") or None
        effort = req.get("reasoning_effort")
        if effort is None and isinstance(req.get("chat_template_kwargs"), dict):
            if req["chat_template_kwargs"].get("enable_thinking") is False:
                effort = "none"
        enable_thinking = (effort != "none")
        segs = self.encoder.encode(
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        ids = self.encoder.to_tokens(segs)
        prefix_hint = None
        if len(messages) >= 2 and messages[0].get("role") == "system":
            try:
                sys_segs = self.encoder.encode(
                    [messages[0]], tools=tools, add_generation_prompt=False, enable_thinking=enable_thinking
                )
                sys_len = len(self.encoder.to_tokens(sys_segs))
                if 64 <= sys_len < len(ids):
                    prefix_hint = sys_len
            except Exception:
                prefix_hint = None
        if len(ids) > self.max_len - 64:
            ids = ids[-(self.max_len - 64):]
            prefix_hint = None
        return torch.tensor(ids, dtype=torch.long), enable_thinking, prefix_hint


def make_handler(backend: Qwen4F2BPBackend):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: Dict[str, Any]):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": backend.model_id})
                return
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": backend.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "f2bp-local",
                    }],
                })
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return

            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            stream = bool(req.get("stream", False))
            prompt_ids, enable_thinking, prefix_hint = backend.encode_prompt(req)
            prompt_len = int(prompt_ids.numel())
            req_max = req.get("max_completion_tokens") or req.get("max_tokens") or 4096
            max_new = max(1, min(int(req_max), backend.max_len - prompt_len - 16))
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                with backend.lock:
                    gen, stats = backend.session.generate(
                        prompt_ids=prompt_ids,
                        max_new=max_new,
                        eos_ids=backend.eos_ids,
                        policy="dinkelbach",
                        prefix_hint=prefix_hint,
                    )
                clean_ids = [t for t in gen if t not in backend.eos_ids]
                raw_text = backend.tok.decode(clean_ids, skip_special_tokens=False)
                reasoning, content, tool_calls = parse_qwen4_output(raw_text)
                msg: Dict[str, Any] = {"role": "assistant", "content": content or None}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_new else "stop")
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": backend.model_id,
                    "choices": [{
                        "index": 0,
                        "message": msg,
                        "finish_reason": finish,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": len(clean_ids),
                        "total_tokens": prompt_len + len(clean_ids),
                    },
                })
                print(
                    f"[gen] non-stream prompt={prompt_len} (hit={stats.get('prefix_hit_tokens', 0)}) "
                    f"out={len(clean_ids)} tok/s={stats.get('tok_s', 0)} finish={finish}",
                    flush=True,
                )
                return

            # Streaming SSE response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def send_chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None, usage: Optional[Dict[str, int]] = None):
                obj: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": backend.model_id,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": finish_reason,
                    }],
                }
                if usage is not None:
                    obj["usage"] = usage
                if client_closed[0]:
                    return
                line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    client_closed[0] = True

            client_closed = [False]
            send_chunk({"role": "assistant"})

            # Stream reasoning & content live; buffer once `<tool_call>` starts so OpenAI tool_calls emit cleanly
            acc_ids: List[int] = []
            prev_text = ""
            in_think = enable_thinking
            in_tool_buf = False
            sent_content_len = 0
            sent_reason_len = 0

            def on_tokens(new_toks: List[int]):
                nonlocal prev_text, in_think, in_tool_buf, sent_content_len, sent_reason_len
                for t in new_toks:
                    if t not in backend.eos_ids:
                        acc_ids.append(t)
                full = backend.tok.decode(acc_ids, skip_special_tokens=False)
                if full == prev_text:
                    return
                prev_text = full
                if in_tool_buf:
                    return
                if "<tool_call>" in full:
                    # Flush any text before <tool_call>, then buffer the XML call until completion
                    before = full.split("<tool_call>", 1)[0]
                    if "</think>" in before:
                        pre, post = before.split("</think>", 1)
                        r_txt = pre.replace("<think>", "")
                        c_txt = post.lstrip("\n")
                        if len(r_txt) > sent_reason_len:
                            send_chunk({"reasoning_content": r_txt[sent_reason_len:]})
                            sent_reason_len = len(r_txt)
                        if len(c_txt) > sent_content_len:
                            send_chunk({"content": c_txt[sent_content_len:]})
                            sent_content_len = len(c_txt)
                    elif len(before) > sent_content_len and not in_think:
                        send_chunk({"content": before[sent_content_len:]})
                        sent_content_len = len(before)
                    in_tool_buf = True
                    return

                if in_think:
                    if "</think>" in full:
                        pre, post = full.split("</think>", 1)
                        r_txt = pre.replace("<think>", "")
                        if len(r_txt) > sent_reason_len:
                            send_chunk({"reasoning_content": r_txt[sent_reason_len:]})
                            sent_reason_len = len(r_txt)
                        in_think = False
                        c_txt = post.lstrip("\n")
                        if len(c_txt) > sent_content_len:
                            send_chunk({"content": c_txt[sent_content_len:]})
                            sent_content_len = len(c_txt)
                    else:
                        r_txt = full.replace("<think>", "")
                        # Hold back partial closing tag prefix
                        safe_end = len(r_txt)
                        for k in range(1, min(len("</think>"), len(r_txt) + 1)):
                            if r_txt.endswith("</think>"[:k]):
                                safe_end = len(r_txt) - k
                                break
                        if safe_end > sent_reason_len:
                            send_chunk({"reasoning_content": r_txt[sent_reason_len:safe_end]})
                            sent_reason_len = safe_end
                else:
                    c_txt = full.split("</think>", 1)[1].lstrip("\n") if "</think>" in full else full
                    # Hold back partial `<tool_call>` prefix
                    safe_end = len(c_txt)
                    for k in range(1, min(len("<tool_call>"), len(c_txt) + 1)):
                        if c_txt.endswith("<tool_call>"[:k]):
                            safe_end = len(c_txt) - k
                            break
                    if safe_end > sent_content_len:
                        send_chunk({"content": c_txt[sent_content_len:safe_end]})
                        sent_content_len = safe_end

            with backend.lock:
                gen, stats = backend.session.generate(
                    prompt_ids=prompt_ids,
                    max_new=max_new,
                    eos_ids=backend.eos_ids,
                    policy="dinkelbach",
                    on_tokens=on_tokens,
                    prefix_hint=prefix_hint,
                )

            raw_text = backend.tok.decode(acc_ids, skip_special_tokens=False)
            _, _, tool_calls = parse_qwen4_output(raw_text)
            if tool_calls:
                send_chunk({"tool_calls": tool_calls})
            finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_new else "stop")
            usage = {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(acc_ids),
                "total_tokens": prompt_len + len(acc_ids),
            }
            send_chunk({}, finish_reason=finish, usage=usage)
            if not client_closed[0]:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            print(
                f"[gen] stream prompt={prompt_len} (hit={stats.get('prefix_hit_tokens', 0)}) "
                f"out={len(acc_ids)} tok/s={stats.get('tok_s', 0)} finish={finish}",
                flush=True,
            )

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/models/Qwen4-35B-A3B-F2BP")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-f2bp")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--max-len", type=int, default=262144)
    args = ap.parse_args()

    backend = Qwen4F2BPBackend(args.model_dir, args.model_id, max_len=args.max_len)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"[server] Listening on http://{args.host}:{args.port}/v1", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Qwen3.5 on an NVIDIA GPU: parity of the kernels, prefill speed and the server with images.

  PYTHONPATH=. python scripts/check_qwen35_gpu.py parity <bf16 checkpoint>   # against transformers
  PYTHONPATH=. python scripts/check_qwen35_gpu.py speed  <pack or checkpoint>
  PYTHONPATH=. python scripts/check_qwen35_gpu.py serve  <pack or checkpoint>

Each prints one JSON line per result and exits with 1 if a check failed.
"""
import base64
import gc
import io
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from water.generic_runner import GenericWaterRunner  # noqa: E402
from water.qwen3_5_runner import image_positions  # noqa: E402
from water.serving.vision_qwen35 import Qwen35VisionEncoder, preprocess_qwen35_images  # noqa: E402

FAILED = []
# Two BF16 evaluations of one model with different matrix kernels differ by about this much.
MAX_KL = 5e-3


def report(name: str, ok: bool = True, **values: object) -> None:
    if not ok:
        FAILED.append(name)
    print(json.dumps({"check": name, "ok": ok, **values}), flush=True)


def kl(want: torch.Tensor, got: torch.Tensor) -> float:
    """Largest KL(want || got) over the rows, in nats."""
    p, q = (torch.log_softmax(x.float().reshape(-1, x.shape[-1]), -1) for x in (want, got))
    return float((p.exp() * (p - q)).sum(-1).max())


def picture() -> Image.Image:
    image = Image.new("RGB", (448, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 60, 190, 220), fill="red")
    draw.ellipse((250, 90, 410, 250), fill="blue")
    return image


def text_ids(tokenizer, n: int) -> list:
    with open(os.path.join(ROOT, "docs", "DEAD_ENDS.md"), encoding="utf-8") as f:
        return tokenizer.encode(f.read(), add_special_tokens=False)[:n]


def parity(model_dir: str) -> None:
    from transformers import AutoImageProcessor, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    ids = text_ids(tok, 1200)
    image = picture()
    ref = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    slot = ref.config.image_token_id
    processed = AutoImageProcessor.from_pretrained(model_dir)(images=[image], return_tensors="pt")
    pixels, thw, counts = preprocess_qwen35_images([image], json.load(open(os.path.join(model_dir, "preprocessor_config.json"))))
    worst = float((pixels - processed["pixel_values"]).abs().max())
    report("image preprocessing", torch.equal(thw, processed["image_grid_thw"]) and worst < 0.05, grid=thw.tolist(), max_abs_diff=worst)
    prompt = tok.encode("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * counts[0]
                        + "<|vision_end|>Which shape is left?<|im_end|>\n<|im_start|>assistant\n")
    with torch.no_grad():
        want_text = ref(input_ids=torch.tensor([ids], device="cuda")).logits[0].cpu()
        kinds = (torch.tensor([prompt], device="cuda") == slot).int()
        want_image = ref(input_ids=torch.tensor([prompt], device="cuda"), pixel_values=pixels.cuda().bfloat16(),
                         image_grid_thw=thw.cuda(), mm_token_type_ids=kinds).logits[0, -1].cpu()
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    r = GenericWaterRunner(model_dir, max_seq_len=4096)
    r.capture_decode_graph()
    tail = 64
    steps = [r.decode_step(t, i)[0, -1].cpu().clone() for i, t in enumerate(ids)]
    report("decode against transformers", (x := kl(want_text[-tail:], torch.stack(steps[-tail:]))) < MAX_KL, max_kl=x)
    for chunk in (16, 128, 2048):
        r.reset_state()
        got = r.prefill(ids[:-tail], chunk_size=chunk)
        rows = [got[-1].cpu()] + [r.decode_step(t, len(ids) - tail + i)[0, -1].cpu().clone() for i, t in enumerate(ids[-tail:-1])]
        want = want_text[-tail - 1 : -1]
        x = kl(want, torch.stack(rows))
        report("prefill then decode against transformers", x < MAX_KL, chunk=chunk, max_kl=x)
    encoder = Qwen35VisionEncoder(model_dir, r.model.model.visual, torch.bfloat16)
    embeds = r.embed_tokens(prompt).clone()
    embeds[0, kinds[0].bool()] = encoder.encode(pixels, thw, r.device, torch.bfloat16)
    grid = (int(thw[0, 1]) // 2, int(thw[0, 2]) // 2)
    decoder = r.recurrent_decoder
    kls = {}
    for name, positions in (("grid", image_positions(prompt, slot, [grid])), ("plain", None)):
        r.reset_state()
        decoder.set_positions(positions)
        kls[name] = kl(want_image, decoder.prefill(embeds, 0, 2048)[0].cpu())
    report("image against transformers", kls["grid"] < MAX_KL, max_kl=kls["grid"], max_kl_with_plain_positions=kls["plain"])


def speed(model_dir: str) -> None:
    from transformers import AutoTokenizer

    r = GenericWaterRunner(model_dir, max_seq_len=16384)
    r.capture_decode_graph()
    corpus = text_ids(AutoTokenizer.from_pretrained(model_dir), 8192)
    corpus = (corpus * (8192 // len(corpus) + 1))[:8192]

    def seconds(run) -> float:
        r.reset_state()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    one = corpus[:1024]
    report("one token at a time", tok_s=round(1024 / min(seconds(lambda: [r.decode_step(t, i) for i, t in enumerate(one)]) for _ in range(2))))
    decoder = r.recurrent_decoder
    for n in (1024, 8192):
        for chunk in (128, 512, 2048):
            for block in (1, 4, 16):
                decoder.queries_per_block = block
                run = lambda: r.prefill(corpus[:n], chunk_size=chunk)  # noqa: E731
                first = seconds(run)  # compiles the attention kernel of each shape
                times = [seconds(run) for _ in range(3)]
                report("prefill", tokens=n, chunk=chunk, queries_per_block=block, tok_s=round(n / min(times)),
                       slowest_tok_s=round(n / max(times)), first_run_s=round(first, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    report("decode", tok_s=[round(r.benchmark_decode(256)[0], 1) for _ in range(3)])


def serve(model_dir: str) -> None:
    from water.serving.engine import WaterEngine
    from water.serving.http_api import _FIFORequestQueue, _make_handler
    from water.serving.scheduler import WaterContinuousScheduler

    engine = WaterEngine(model_dir, None, device=torch.device("cuda"))
    handler = _make_handler(None, engine, "m", _FIFORequestQueue(), 0, "[check]", single_scheduler=WaterContinuousScheduler(engine))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def get(path: str) -> str:
        return urllib.request.urlopen(url + path).read().decode()

    def chat(messages: list, **body: object) -> tuple:
        data = json.dumps({"messages": messages, "temperature": 0, "max_tokens": 400, **body}).encode()
        t0 = time.perf_counter()
        reply = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", data, {"Content-Type": "application/json"})))
        return reply["choices"][0]["message"], reply, round(time.perf_counter() - t0, 2)

    report("health", get("/health") == '{"status": "ok"}', body=get("/health"))
    model = json.loads(get("/v1/models"))["data"][0]
    report("models", model["capabilities"]["vision"] and model["context_length"] > 8192, **model)

    ask = [{"role": "user", "content": "What is 17 + 25? Reply with the number."}]
    for effort in ("none", "high"):
        message, _, s = chat(ask, reasoning_effort=effort)
        thought = message.get("reasoning_content", "")
        ok = bool(thought) is (effort == "high") and "think>" not in (message["content"] or "")
        report(f"reasoning_effort {effort}", ok, seconds=s, reasoning_characters=len(thought), content=message["content"][:200])

    out = io.BytesIO()
    picture().save(out, "PNG")
    uri = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
    talk = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                         {"type": "text", "text": "Name the two shapes and their colors, from left to right."}]}]
    message, _, s = chat(talk, reasoning_effort="none")
    words = message["content"].lower()
    report("image chat", -1 < words.find("red") < words.find("blue"), seconds=s, content=message["content"][:300])
    talk += [{"role": "assistant", "content": message["content"]}, {"role": "user", "content": "Which color is the round one? One word."}]
    message, reply, s = chat(talk, reasoning_effort="none")
    report("second turn", "blue" in message["content"].lower(), seconds=s, content=message["content"][:100],
           stats={k: v for k, v in reply.items() if k not in ("choices", "id", "object", "created", "model")})
    report("memory", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), vision_on_cpu=next(engine.target.model.visual.parameters()).device.type == "cpu")


if __name__ == "__main__":
    {"parity": parity, "speed": speed, "serve": serve}[sys.argv[1]](sys.argv[2])
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all checks passed")
    sys.exit(bool(FAILED))

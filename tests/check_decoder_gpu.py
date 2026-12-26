#!/usr/bin/env python3
"""The shared decoder on an NVIDIA GPU: parity of the kernels, speed, and the server.

  PYTHONPATH=. python tests/check_decoder_gpu.py tiny                       # each family, random weights, against transformers
  PYTHONPATH=. python tests/check_decoder_gpu.py layers                     # packed matrices of every rate, against a decoded product
  PYTHONPATH=. python tests/check_decoder_gpu.py attention                  # every family's shape, against PyTorch's attention
  PYTHONPATH=. python tests/check_decoder_gpu.py experts <pack>             # shared decodes of a mixture of experts
  PYTHONPATH=. python tests/check_decoder_gpu.py parity <bf16 checkpoint>   # Qwen3.5 with an image, against transformers
  PYTHONPATH=. python tests/check_decoder_gpu.py pack   <pack>              # one token at a time against chunks
  PYTHONPATH=. python tests/check_decoder_gpu.py speed  <pack or checkpoint>
  PYTHONPATH=. python tests/check_decoder_gpu.py serve  <pack or checkpoint> [drafter] [source] [key bits,value bits]

Each prints one JSON line per result and exits with 1 if a check failed.
"""
import base64
import functools
import gc
import io
import itertools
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
from water.runtime.generic_runner import GenericWaterRunner  # noqa: E402
from water.decoder.block import TokenGraph  # noqa: E402
from water.decoder.decoder import Decoder  # noqa: E402
from water.decoder.layout import read_layout  # noqa: E402
from water.serving.vision_qwen35 import Qwen35VisionEncoder, image_positions, preprocess_qwen35_images  # noqa: E402

FAILED = []
# Two BF16 evaluations of one model with different matrix kernels differ by about this much.
MAX_KL = 5e-3


def report(name: str, ok: bool = True, **values: object) -> None:
    if not ok:
        FAILED.append(name)
    print(json.dumps({"check": name, "ok": ok, **values}), flush=True)


def kl_rows(want: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    """KL(want || got) of each row, in nats."""
    p, q = (torch.log_softmax(x.float().reshape(-1, x.shape[-1]), -1) for x in (want, got))
    return (p.exp() * (p - q)).sum(-1)


def kl(want: torch.Tensor, got: torch.Tensor) -> float:
    return float(kl_rows(want, got).max())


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
        want_image_bf16 = ref(input_ids=torch.tensor([prompt], device="cuda"), pixel_values=pixels.cuda().bfloat16(),
                         image_grid_thw=thw.cuda(), mm_token_type_ids=kinds).logits[0, -1].cpu()
        bf16_text = want_text
        ref = ref.float()  # the same weights with FP32 arithmetic: the reference; BF16 is the yardstick
        want_text = ref(input_ids=torch.tensor([ids], device="cuda")).logits[0].cpu()
        want_image = ref(input_ids=torch.tensor([prompt], device="cuda"), pixel_values=pixels.cuda().float(),
                         image_grid_thw=thw.cuda(), mm_token_type_ids=kinds).logits[0, -1].cpu()
    del ref
    gc.collect()
    torch.cuda.empty_cache()

    r = GenericWaterRunner(model_dir, max_seq_len=4096)
    r.capture_decode_graph()
    tail = 256

    def compare(name: str, rows: torch.Tensor, start: int, **extra) -> None:
        """Our error to FP32 must stay within what rounding to BF16 does to transformers itself."""
        want = want_text[start : start + len(rows)]
        ours, theirs = kl_rows(want, rows), kl_rows(want, bf16_text[start : start + len(rows)])
        report(name, float(ours.mean()) <= 1.5 * float(theirs.mean()), **extra, mean_kl=float(ours.mean()),
               transformers_bf16_mean_kl=float(theirs.mean()), max_kl=float(ours.max()), transformers_bf16_max_kl=float(theirs.max()))

    steps = [r.decode_step(t, i)[0].cpu().clone() for i, t in enumerate(ids)]
    compare("decode against transformers", torch.stack(steps[-tail:]), len(ids) - tail)
    for chunk in (16, 128, 2048):
        r.reset_state()
        got = r.prefill(ids[:-tail], chunk_size=chunk)
        rows = [got[-1].cpu()] + [r.decode_step(t, len(ids) - tail + i)[0].cpu().clone() for i, t in enumerate(ids[-tail:-1])]
        compare("prefill then decode against transformers", torch.stack(rows), len(ids) - tail - 1, chunk=chunk)
    encoder = Qwen35VisionEncoder(model_dir, r.model.model.visual, torch.bfloat16)
    slots, image_rows = kinds[0].bool(), encoder.encode(pixels, thw, r.device, torch.bfloat16)

    def fill(embeds: torch.Tensor, position: int) -> None:
        embeds[0, slots] = image_rows  # the prompt is a single chunk

    grid = (int(thw[0, 1]) // 2, int(thw[0, 2]) // 2)
    decoder = r.decoder
    kls = {}
    for name, positions in (("grid", image_positions(prompt, slot, [grid])), ("plain", None)):
        r.reset_state()
        decoder.set_positions(positions)
        kls[name] = kl(want_image, r.prefill(prompt, fill=fill)[0].cpu())
    report("image against transformers", kls["grid"] < MAX_KL, max_kl=kls["grid"], max_kl_with_plain_positions=kls["plain"],
           transformers_bf16_kl=kl(want_image, want_image_bf16))


class PlainExperts(torch.nn.Module):
    """The interface of packed experts, over the matrices of a transformers model."""

    def __init__(self, module) -> None:
        super().__init__()
        self.source = [module]

    def forward_raw(self, x, chosen):
        module, = self.source
        module.to(x.device, x.dtype)
        out = torch.empty((*chosen.shape, x.shape[1]), device=x.device, dtype=x.dtype)
        for part in torch.arange(len(x), device=x.device).split(64):
            gate, up = torch.einsum("td,tkhd->tkh", x[part], module.gate_up_proj[chosen[part].long()]).chunk(2, dim=-1)
            out[part] = torch.einsum("tkh,tkdh->tkd", module.act_fn(gate) * up, module.down_proj[chosen[part].long()])
        return out.view(-1, x.shape[1])


def drafted(dec: Decoder, ids: list, start: int, width: int = 8) -> torch.Tensor:
    """Logits of `ids` from `start` on, from blocks in which only some of the tokens are the right ones."""
    lay, all_ids = dec.layout, torch.tensor([ids], device="cuda")
    dec.reset()
    dec.allow_drafts(width)
    block = TokenGraph(dec, width, drafted=True)
    block.capture()
    dec.reset()
    for _ in dec.chunks(lambda a, b: lay.embed(all_ids[:, a:b]), ids[:start], 0, 512):
        pass
    rows, pending, at, turn = [], [], start, 0
    while at < len(ids):
        right = min(1 + turn % width, len(ids) - at)
        tokens = ids[at : at + right]
        rows.append(block.run(tokens + [7] * (width - right), at, pending=pending)[:right].clone())
        pending, at, turn = tokens, at + right, turn + 1
    return torch.cat(rows)


def tiny() -> None:
    """Random weights reach every kernel path of a family without a download. FP32 transformers is the reference."""
    import transformers

    def model(family: str, **config):
        torch.manual_seed(0)
        base = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
                    head_dim=128, max_position_embeddings=8192, pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager")
        if family == "MuseGlimmer":  # its text model exists only inside the multimodal one
            tower = dict(hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)
            return transformers.MuseGlimmerForConditionalGeneration(
                transformers.MuseGlimmerConfig(text_config={**base, **config}, vision_config=tower)).eval()
        model_class = getattr(transformers, f"{family}ForCausalLM")
        config_class = getattr(transformers, f"{family}TextConfig", None) or getattr(transformers, f"{family}Config")
        return model_class(config_class(**{**base, **config})).eval()

    window = dict(sliding_window=100, layer_types=["conv", "sliding_attention", "conv", "full_attention"])
    cases = {
        "Qwen3": ("Qwen3", {}),
        "Llama with GELU and head size 64": ("Llama", dict(hidden_act="gelu", head_dim=64)),
        "LFM3": ("Lfm3", {**window, "rope_parameters": {k: dict(rope_type="default", rope_theta=1e4) for k in window["layer_types"] if k != "conv"}}),
        "Qwen3 with a window": ("Qwen3", {**window, "use_sliding_window": True, "layer_types": ["full_attention", "sliding_attention"] * 2}),
    }
    muse = dict(sliding_window=100, layer_types=["sliding_attention", "full_attention"] * 2, layer_rope_theta=[1e4, 0.0] * 2)
    cases["Muse"] = ("MuseGlimmer", muse)
    cases["Qwen3.5"] = ("Qwen3_5", dict(
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"], linear_key_head_dim=128,
        linear_value_head_dim=128, linear_num_key_heads=4, linear_num_value_heads=8, linear_conv_kernel_dim=4))
    cases["Qwen4"] = ("Qwen4Moe", dict(
        hidden_size=2048, head_dim=256, num_attention_heads=4, layer_types=["linear_attention", "full_attention"] * 2, output_gate_type="sigmoid",
        linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=4, linear_num_value_heads=8, linear_conv_kernel_dim=4,
        moe_intermediate_size=16, shared_expert_intermediate_size=64, num_experts=256, num_experts_per_tok=8, hc_lowrank=256, ple_layer_ids=[3],
        ple_embed_dim=64, heads_per_ngram=2, ngram_vocab_size_base=500, make_ngram_vocab_size_divisible_by=4, split_ngram_parts=4,
        indexer_head_dim=128, indexer_budget=512, indexer_compress_ratio=4,
        rope_parameters=dict(rope_type="default", rope_theta=1e4, partial_rotary_factor=0.25, mrope_section=[11, 11, 10])))
    source = transformers.models.qwen4_moe.modeling_qwen4_moe  # of equal scores, take the earliest as the kernel does
    source.select_topk_indices = functools.partial(source.select_topk_indices, deterministic=True)
    n = 2500  # past the end of the ring of 100 + 2048 rows
    ids = torch.randint(3, 512, (n,)).tolist()
    for name, (family, config) in cases.items():
        m = model(family, **config)
        with torch.no_grad():
            want = m.cuda()(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
            theirs = m.to(torch.bfloat16)(input_ids=torch.tensor([ids], device="cuda")).logits[0].float()
            m = model(family, **config).cuda()  # the parameters before they were rounded
            if family == "Qwen4Moe":
                for layer in m.model.layers:
                    layer.mlp.experts = PlainExperts(layer.mlp.experts)
            limit = max(0.03, float((theirs - want).norm() / want.norm()))  # what BF16 does to transformers itself
        cfg = m.config.get_text_config()
        types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
        dec = Decoder(read_layout(to_bf16(m), cfg, types, getattr(cfg, "sliding_window", 0) or 0, torch.device("cuda"), torch.bfloat16), torch.device("cuda"))
        dec.allocate(4096)
        got = {"chunks": dec.forward_logits(torch.tensor([ids]))[0]}
        dec.reset()
        lay, all_ids = dec.layout, torch.tensor([ids], device="cuda")
        step = TokenGraph(dec, 1)
        step.capture()
        dec.reset()
        with torch.no_grad():
            *_, (_, h, _) = dec.chunks(lambda a, b: lay.embed(all_ids[:, a:b]), ids[: n - 20], 0, 512)
            got["steps"] = torch.cat([lay.lm_head(h[0, -1:])] + [step.run([t], n - 20 + i).clone() for i, t in enumerate(ids[-20:])])
            if dec.kv is None and all(k != "conv" for k in types):
                got["drafts"] = drafted(dec, ids, n - 60)
        for how, x in got.items():
            y = want[-x.shape[0]:]
            err = float((x.float() - y).norm() / y.norm())
            report(f"{name}, {how}", err < limit, relative_error=round(err, 5), limit=round(limit, 5))
        del m, dec, want, got


def attention() -> None:
    """Our attention against PyTorch's, for the shapes of every family: one token, a rest, a whole chunk."""
    import torch.nn.functional as F

    from water.kv.flash_decode import causal_attention, flash_decode_bf16

    dev = torch.device("cuda")

    def best_ms(run) -> float:
        run()
        times = []
        for _ in range(8):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return round(min(times) * 1000, 2)

    # heads, key heads, head size, past tokens, window
    shapes = {"MiniCPM5": (16, 2, 128, 6144, 0), "Qwen3.5": (16, 8, 128, 6144, 0), "Muse": (32, 2, 128, 6144, 0),
              "Muse sliding": (32, 2, 128, 6144, 2048), "Qwen4": (16, 2, 256, 6144, 0), "NemoChonk": (16, 1, 256, 0, 0)}
    for name, (heads, kv_heads, d, past, window) in shapes.items():
        gen = torch.Generator(dev).manual_seed(0)
        k, v = (torch.randn((1, kv_heads, past + 2048, d), device=dev, generator=gen).bfloat16() for _ in range(2))
        errors, ms = {}, {}
        for n in (1, 13, 1005, 2048):
            q = torch.randn((1, heads, n, d), device=dev, generator=gen).bfloat16()
            pos = torch.arange(past, past + n, device=dev, dtype=torch.int32)
            keys = torch.arange(past + n, device=dev)
            seen = keys[None] <= pos[:, None]
            if window:
                seen &= keys[None] > pos[:, None] - window
            kn, vn = k[:, :, : past + n], v[:, :, : past + n]
            torch_run = lambda: F.scaled_dot_product_attention(q, kn, vn, attn_mask=seen, scale=d**-0.5, enable_gqa=True)  # noqa: E731
            run = lambda: causal_attention(q, k, v, pos, d**-0.5, sliding_window=window)  # noqa: E731
            want = torch_run().float()
            errors[n] = float((run().float() - want).norm() / want.norm())
            ms[n] = {"ours": best_ms(run), "pytorch": best_ms(torch_run)}
        group = heads // kv_heads
        for rows in (32, 64, 128):  # q and pos are those of the whole chunk now
            if rows >= group and rows * d <= 128 * 128:
                ms[f"{rows} rows"] = best_ms(lambda: flash_decode_bf16(
                    q, k, v, pos[:1], pos, None, d**-0.5, sliding_window=window, num_splits=1, q_per_cta=rows // group, block_n=32))
        report("attention", max(errors.values()) < 0.02, shape=name, relative_error=errors, ms=ms)


def layers() -> None:
    """Every rate, input width and way into a packed matrix, for steps and prompts, against the matrix decoded on the CPU."""
    from water.codecs.cpu_reference import ReferenceLinear, load_codebooks
    from water.codecs.trellis2d.encode import pack_tensor_trellis2d
    from water.codecs.trellis2d.linear import Trellis2DLinear

    dev, codebooks = torch.device("cuda"), load_codebooks()
    gen = torch.Generator(dev).manual_seed(0)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=dev, generator=gen).bfloat16()

    def silu_mul(x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    cases = [(rate, 1024, 1024) for rate in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)]
    cases += [(rate, n, k) for rate in (3.0, 5.0) for n, k in ((512, 512), (1536, 2048), (1024, 4096), (2048, 3584), (256, 960), (1024, 8192), (12800, 1024))]
    for rate, n, k in cases:
        packed = pack_tensor_trellis2d(random(n, k).float(), rate, dev)
        dense = ReferenceLinear({name: t.cpu() for name, t in packed.items()}, codebooks).dense().to(dev)
        bias, norm = random(n), 1 + random(k) / 4
        plain, biased = (Trellis2DLinear(packed, b, torch.bfloat16, dev) for b in (None, bias))
        errors, whole = {}, next(rows for rows in itertools.count(1) if plain.decodes_whole(rows))
        for rows in (1, 9, 31, whole - 1, whole, 300):
            x, gate_up, residual, gate = random(1, rows, k), random(1, rows, 2 * k), random(1, rows, n), random(1, rows, k)
            heads, wide = x.view(1, rows, -1, 128 if k % 128 == 0 else 64).transpose(1, 2).contiguous(), x.float()
            normed = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
            of = lambda y: y @ dense.T  # noqa: E731
            pairs = {
                "forward": (plain(x), of(wide)),
                "residual": (plain(x, residual=residual), of(wide) + residual),
                "bias": (biased(x, residual=residual), of(wide) + bias + residual),
                "silu_mul": (biased(x, silu_mul=True), silu_mul(of(wide) + bias)),
                "rmsnorm": (plain.forward_from_rmsnorm(x, norm), of(normed * norm)),
                "centered": (biased.forward_from_rmsnorm(x, norm, zero_centered=True), of(normed * (1 + norm.float())) + bias),
                "from_silu_mul": (plain.forward_from_silu_mul(gate_up, residual), of(silu_mul(gate_up.float())) + residual),
                "gated_heads": (plain.forward_from_gated_heads(heads, gate, k), of(wide * gate.float().sigmoid())),
            }
            for name, (got, want) in pairs.items():
                errors[f"{name} {rows}"] = float((got.float() - want).norm() / want.norm())
        worst = max(errors, key=errors.get)
        report("layers", errors[worst] < 0.03, rate=rate, shape=[n, k], worst={worst: round(errors[worst], 4)}, bad={a: round(e, 4) for a, e in errors.items() if e >= 0.03})


def experts(model_dir: str) -> None:
    """The kernels that share decoded experts between tokens, against one product per token and expert."""
    from safetensors import safe_open

    from water.codecs.trellis2d.experts import Trellis2DMoEExperts

    dev = torch.device("cuda")
    packed = json.load(open(os.path.join(model_dir, "trellis2d_manifest.json")))["moe_quantized"]
    prefix = next(k for k in packed if k.endswith(".gate_up_proj"))[: -len("gate_up_proj")]
    halves = []
    for name in ("gate_up_proj", "down_proj"):
        entry = packed[prefix + name]
        with safe_open(os.path.join(model_dir, entry["shard"]), "pt") as f:
            halves.append({k: f.get_tensor(v) for k, v in entry["keys"].items()})
    moe = Trellis2DMoEExperts(*halves, device=dev)
    gen = torch.Generator(dev).manual_seed(0)
    errors, ms = {}, {}
    for n in (33, 256, 2048):
        x = torch.randn((n, moe.gate_up.K), device=dev, generator=gen).bfloat16()
        chosen = torch.rand((n, moe.num_experts), device=dev, generator=gen).topk(8).indices.to(torch.int32)
        want = moe.forward_raw(x, chosen, grouped=False).float().clone()
        errors[n] = float((moe.forward_raw(x, chosen, grouped=True).float() - want).norm() / want.norm())
        for name, grouped in (("pairs", False), ("grouped", True)):
            times = []
            for _ in range(6):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                moe.forward_raw(x, chosen, grouped=grouped)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            ms.setdefault(n, {})[name] = round(min(times) * 1000, 2)
    report("experts", max(errors.values()) < 0.03, relative_error=errors, ms=ms, rates=[moe.gate_up.rate, moe.down.rate])


def to_bf16(model):
    """BF16 weights; the rotary frequencies stay FP32, as a checkpoint load leaves them."""
    for p in model.parameters():
        p.data = p.data.bfloat16()
    return model


def pack(model_dir: str) -> None:
    """The captured one-token graph against chunks of the prompt, on Water-coded weights."""
    from transformers import AutoTokenizer

    r = GenericWaterRunner(model_dir, max_seq_len=4096)
    ids = text_ids(AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True), 1200)
    whole = r.forward_logits(torch.tensor([ids]))[0]
    steps = torch.stack([r.decode_step(t, i)[0].clone() for i, t in enumerate(ids)])
    x = kl(whole[-256:], steps[-256:])
    ppl = [float(torch.nn.functional.cross_entropy(y[:-1].float(), torch.tensor(ids[1:], device=y.device)).exp()) for y in (whole, steps)]
    report("one token at a time against chunks", x < 2e-2 and max(ppl) < 200, max_kl=x, perplexity=[round(p, 2) for p in ppl])


def speed(model_dir: str) -> None:
    from transformers import AutoTokenizer

    r = GenericWaterRunner(model_dir, max_seq_len=16384)
    r.capture_decode_graph()
    corpus = text_ids(AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True), 8192)
    corpus = (corpus * (8192 // len(corpus) + 1))[:8192]
    report("decode", tok_s=[round(r.benchmark_decode(256)[0], 1) for _ in range(3)])

    def seconds(run) -> float:
        r.reset_state()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    for n in (27, 1000, 8192):
        for chunk in (512, 2048):
            run = lambda: r.prefill(corpus[:n], chunk_size=chunk)  # noqa: E731
            first = seconds(run)  # compiles the attention kernel of each shape
            times = [seconds(run) for _ in range(3)]
            report("prefill", tokens=n, chunk=chunk, tok_s=round(n / min(times)), slowest_tok_s=round(n / max(times)),
                   first_run_s=round(first, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        r.prefill(corpus[:2048])
        torch.cuda.synchronize()
    rows = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:12]
    report("where a 2048-token chunk goes", ms={e.key[:60]: [round(e.device_time_total / 1000, 2), e.count] for e in rows})


def long_prompt(engine) -> None:
    """Time to the first token and decode speed after a long prompt, and which kernels the prompt spends its time in."""
    from torch.profiler import ProfilerActivity, profile

    words = engine.tokenizer.encode(open(os.path.join(ROOT, "docs", "PHILOSOPHY.md")).read(), add_special_tokens=False)

    def run(first: int, n: int, new: int) -> tuple:
        ids = [first] + (words * (n // len(words) + 1))[: n - 1]  # a new first token, so no prefix is reused
        t0, first_at, count = time.perf_counter(), None, 0
        for tokens, _ in engine.generate_stream(ids, max_new_tokens=new, temperature=0.0):
            first_at = first_at or time.perf_counter()
            count += len(tokens)
        end = time.perf_counter()
        return round(n / (first_at - t0)), round((count - 1) / max(end - first_at, 1e-9), 1)

    for n in (1000, 8000):
        run(words[1], n, 2)
        runs = [run(words[2 + i], n, 100) for i in range(2)]
        report("long prompt", tokens=n, prompt_tok_s=[r[0] for r in runs], decode_tok_s=[r[1] for r in runs])
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        run(words[9], 8000, 1)
        torch.cuda.synchronize()
    rows = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:14]
    report("where an 8000-token prompt goes", ms={e.key[:60]: [round(e.device_time_total / 1000, 2), e.count] for e in rows})


def first_tokens(engine) -> None:
    """Short prompts of many lengths, each the first of its kind: none may wait for a kernel to compile."""
    def answer_ms(ids: list) -> float:
        t0 = time.perf_counter()
        for _ in engine.generate_stream(ids, max_new_tokens=1, temperature=0.0):
            return round((time.perf_counter() - t0) * 1000, 1)

    first, again = {}, {}
    for n in (3, 5, 15, 19, 23, 38, 41, 60, 85, 156, 333, 1001):
        for turn, ms in enumerate((first, again)):  # the same length again, with other tokens
            ids = [1000 + 2000 * turn + n] + list(range(2000, 2000 + n - 1))
            ms[n] = answer_ms(ids)
            ms[n + 7] = answer_ms(ids + list(range(3000, 3007)))  # starts after the first
    report("first tokens", all(first[n] < 2 * again[n] + 100 for n in first), first_ms=first, again_ms=again)


def steps_against_prompts(engine) -> None:
    """Greedy tokens from the decode step must be those that the same text gives as a prompt."""
    ids = engine.tokenizer.encode("The history of the printing press begins in the fifteenth century, when")
    reuse, engine.enable_prefix_cache = engine.enable_prefix_cache, False
    made = [t for tokens, _ in engine.generate_stream(list(ids), max_new_tokens=40) for t in tokens]
    same = []
    for cut in range(3, len(made), 6):
        tokens, _ = next(iter(engine.generate_stream(list(ids) + made[:cut], max_new_tokens=1)))
        same.append(tokens[0] == made[cut])
    engine.enable_prefix_cache = reuse
    # Two evaluations in BF16 may pick another token where two are equally likely.
    report("steps against prompts", len(same) > 2 and same.count(False) <= 1, same=same, text=engine.tokenizer.decode(made))


def together(engine, chat) -> None:
    """Requests at the same time, which share a batch, must get the answers that each gets alone."""
    asks = [[{"role": "user", "content": f"Count from {n} to {n + 12}, separated by commas."}] for n in (1, 20, 40)]
    texts = [None] * len(asks)

    def ask(i: int) -> None:
        texts[i] = chat(asks[i], max_tokens=48)

    def ask_all() -> float:
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(asks))]
        t0 = time.perf_counter()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return round(time.perf_counter() - t0, 2)

    ask_all()  # compiles what batches use
    seconds = ask_all()
    t0 = time.perf_counter()
    alone = [chat(a, max_tokens=48) for a in asks]
    seconds_alone = round(time.perf_counter() - t0, 2)
    said = lambda reply: (reply[0].get("reasoning_content") or "") + (reply[0]["content"] or "")  # noqa: E731
    same = [len(os.path.commonprefix([said(a), said(b)])) / max(1, len(said(b))) for a, b in zip(texts, alone)]
    report("requests together", sum(s > 0.3 for s in same) >= 2, same_start=[round(s, 2) for s in same], seconds=seconds,
           batched=[bool(t[1]["water_stats"].get("batched")) for t in texts], seconds_alone=seconds_alone, text=said(texts[0])[:80])


def serve(model_dir: str, drafter: str = "", source_dir: str = "", kv_bits: str = "-1") -> None:
    from water.serving.chat import _render_chat_prompt
    from water.serving.engine import WaterEngine
    from water.serving.http_api import _FIFORequestQueue, _make_handler
    from water.serving.scheduler import WaterContinuousScheduler

    engine = WaterEngine(model_dir, drafter or None, device=torch.device("cuda"), source_dir=source_dir or None,
                         kv_quant_bits_k=int(kv_bits.split(",")[0]), kv_quant_bits_v=int(kv_bits.split(",")[-1]))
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

    vision = engine.supports_vision
    template = str(getattr(engine.tokenizer, "chat_template", ""))
    can_stop = "enable_thinking" in template  # the others always think, less or more
    first_tokens(engine)
    steps_against_prompts(engine)
    long_prompt(engine)
    report("health", get("/health") == '{"status": "ok"}', body=get("/health"))
    model = json.loads(get("/v1/models"))["data"][0]
    report("models", model["context_length"] > 8192, **model)

    ask = [{"role": "user", "content": "What is 17 + 25? Reply with the number."}]
    # A model may answer without a thought when asked to think, so this checks what the engine decides: the
    # prompt follows the effort, thinking stops where it can, and no thought ends up in the answer.
    prompts = [_render_chat_prompt(engine.tokenizer, ask, [], {"reasoning_effort": effort}) for effort in ("none", "high")]
    report("effort reaches the prompt", prompts[0] != prompts[1])
    for effort in ("none", "high"):
        message, reply, s = chat(ask, reasoning_effort=effort)
        thought, content = message.get("reasoning_content") or "", message["content"] or ""
        ok = len(content) < 60 and "think" not in content.lower() and not (thought and effort == "none" and can_stop)
        report(f"reasoning_effort {effort}", ok, seconds=s, reasoning_characters=len(thought), content=content[:200])
    together(engine, chat)
    if drafter:
        long_answer = [{"role": "user", "content": "Write a Python class for a least recently used cache, with comments."}]
        _, reply, s = chat(long_answer)
        stats = reply["water_stats"]
        # A drafter made for another model runs without an error and never guesses right.
        report("drafts accepted", stats["accepted_drafts"] > stats["steps"] // 2, seconds=s, stats=stats,
               tok_s=round(stats["n_generated"] / stats["decode_s"], 1))

    if not vision:
        talk = [{"role": "user", "content": "Name three fruits."}]
        first, _, _ = chat(talk, max_tokens=60)
        talk += [{"role": "assistant", "content": first["content"] or ""}, {"role": "user", "content": "And one more."}]
        message, reply, s = chat(talk, max_tokens=60)
        report("second turn", reply["water_stats"]["prefix_cached_tokens"] > 0, seconds=s, content=message["content"], stats=reply["water_stats"])
        return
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
    cached = reply["water_stats"]["prefix_cached_tokens"]
    report("second turn", "blue" in message["content"].lower() and cached > 140, seconds=s, content=message["content"][:100],
           stats={k: v for k, v in reply.items() if k not in ("choices", "id", "object", "created", "model")})
    report("memory", peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), vision_on_cpu=next(engine.runner.model.model.visual.parameters()).device.type == "cpu")


if __name__ == "__main__":
    {"tiny": tiny, "layers": layers, "attention": attention, "experts": experts, "parity": parity, "pack": pack, "speed": speed, "serve": serve}[sys.argv[1]](*sys.argv[2:])
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all checks passed")
    sys.exit(bool(FAILED))

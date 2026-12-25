#!/usr/bin/env python3
"""Checks of the shared decoder that need no GPU, against tiny random transformers models of each family.

  PYTHONPATH=. python tests/test_decoder_cpu.py

The CUDA kernels are replaced by PyTorch stand-ins that read the same addresses, so this covers the layout
table, token addressing, chunking, image positions and prefix reuse around them, and not the kernels.
`tests/check_decoder_gpu.py` covers those.
"""
import ctypes
import os
import sys
import types
from unittest import mock

import torch
import torch.nn.functional as F
import transformers
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
package = types.ModuleType("water.serving")  # without its __init__, which loads the engine
package.__path__ = [os.path.join(ROOT, "water", "serving")]
sys.modules["water.serving"] = package
for name in ("triton", "triton.language", "cuda", "cuda.bindings"):
    sys.modules.setdefault(name, mock.MagicMock())

import water.runtime.prefix_session as prefix_session  # noqa: E402
import water.runtime.decoder as decoder_module  # noqa: E402
from water.planning.kv_math import RING_EXTRA  # noqa: E402
from water.runtime.sampling import SamplingParams  # noqa: E402
from water.serving.vision_qwen35 import image_positions  # noqa: E402

DTYPE = torch.float32
IMAGE, START, END = 90, 91, 92


def at(address: int, *shape: int, dtype: torch.dtype = DTYPE) -> torch.Tensor:
    count = int(torch.Size(shape).numel())
    size = count * torch.empty(0, dtype=dtype).element_size()
    return torch.frombuffer((ctypes.c_char * size).from_address(address), dtype=dtype).view(shape)


def rows(address: int, tokens: int, stride: int, width: int) -> torch.Tensor:
    """`tokens` rows of `width`, `stride` elements apart."""
    return at(address, (tokens - 1) * stride + width).as_strided((tokens, width), (stride, 1))


class StandInKernels:
    def __init__(self, device, head_dim, rope_dim, short_conv_width, act) -> None:
        self.head_dim, self.rope_dim, self.conv_width, self.act = head_dim, rope_dim, short_conv_width, act

    def gdn_ab_proj(self, x, w, out, k, out_cols, tokens):
        at(out, tokens, out_cols).copy_(at(x, tokens, k) @ at(w, out_cols, k).T)

    def gdn_conv_gate(self, qkv, ab, conv_state, weight, q, k, v, a_log, dt_bias, beta, g, hk, hv, tokens, qkv_stride):
        kd, vd = hk * 128, hv * 128
        c = 2 * kd + vd
        state = at(conv_state, c, 4)
        x = torch.cat([state.clone(), rows(qkv, tokens, qkv_stride, c).T], dim=1)  # (c, 4 + tokens)
        y = F.silu((x.unfold(1, 4, 1)[:, 1:] * at(weight, c, 1, 4)).sum(-1)).T
        state.copy_(x[:, -4:])
        for address, part in zip((q, k, v), y.split([kd, kd, vd], dim=1)):
            at(address, *part.shape).copy_(part)
        a, b = at(ab, tokens, 2, hv).unbind(1)
        at(beta, tokens, hv).copy_(b.sigmoid())
        at(g, tokens, hv).copy_(-at(a_log, hv).exp() * F.softplus(a + at(dt_bias, hv)))

    def gdn_recurrent(self, q, k, v, z, g, beta, state, norm_w, eps, out, q_scale, hk, hv, tokens, z_stride, prep):
        def unit(address):
            x = at(address, tokens, hk, 128)
            return (x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(hv // hk, dim=1)

        s, query, key = at(state, hv, 128, 128), unit(q) * q_scale, unit(k)
        for t in range(tokens):
            s.mul_(at(g, tokens, hv)[t].exp()[:, None, None])
            delta = at(beta, tokens, hv)[t, :, None] * (at(v, tokens, hv, 128)[t] - torch.einsum("hkv,hk->hv", s, key[t]))
            s.add_(key[t][:, :, None] * delta[:, None, :])
            o = torch.einsum("hkv,hk->hv", s, query[t])
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps) * at(norm_w, 128)
            at(out, tokens, hv, 128)[t] = o * F.silu(rows(z, tokens, z_stride, hv * 128)[t].view(hv, 128))

    def attn_qkv(self, q, k, v, q_norm, k_norm, cos, sin, pos, q_out, gate_out, k_cache, v_cache, eps, cap, is_ring, heads, kv_heads,
                 tokens, q_stride, kv_stride, round_norm):
        d, r = self.head_dim, self.rope_dim
        p = int(at(pos, 1, dtype=torch.int32))
        c, s = at(cos + p * r * 4, tokens, 1, r), at(sin + p * r * 4, tokens, 1, r)

        def rotated(x, w):
            if w:
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * at(w, d)
            y = x[..., :r]
            return torch.cat([y * c + torch.cat([-y[..., r // 2:], y[..., : r // 2]], dim=-1) * s, x[..., r:]], dim=-1)

        width = 2 * d if gate_out else d
        query = rows(q, tokens, q_stride, heads * width).reshape(tokens, heads, width)
        at(q_out, tokens, heads, d).copy_(rotated(query[..., :d], q_norm))
        if gate_out:
            at(gate_out, tokens, heads, d).copy_(query[..., d:])
        new_k, new_v = (rows(x, tokens, kv_stride, kv_heads * d).reshape(tokens, kv_heads, d) for x in (k, v))
        slots = torch.arange(p, p + tokens)
        slots = slots % cap if is_ring else slots
        at(k_cache, kv_heads, cap, d)[:, slots] = rotated(new_k, k_norm).transpose(0, 1)
        at(v_cache, kv_heads, cap, d)[:, slots] = new_v.transpose(0, 1)

    def attn_head_gate(self, attn, x, w, out, heads, hidden, tokens):
        gate = (at(x, tokens, hidden) @ at(w, heads, hidden).T).sigmoid()
        at(out, tokens, heads, self.head_dim).copy_(at(attn, tokens, heads, self.head_dim) * gate[..., None])

    def short_conv(self, bcx, state, weight, bias, out, hidden, tokens):
        w = self.conv_width
        b, c, x = at(bcx, tokens, 3, hidden).unbind(1)
        st = at(state, hidden, w - 1)
        window = torch.cat([st.clone(), (b * x).T], dim=1)
        y = (window.unfold(1, w, 1) * at(weight, hidden, 1, w)).sum(-1).T + (at(bias, hidden) if bias else 0)
        st.copy_(window[:, -(w - 1):])
        at(out, tokens, hidden).copy_(c * y)

    def residual_norms(self, h, x, post_w, next_w, next_out, hidden, eps, tokens):
        h = at(h, tokens, hidden)
        h += rms_norm(at(x, tokens, hidden), at(post_w, hidden), eps)
        at(next_out, tokens, hidden).copy_(rms_norm(h, at(next_w, hidden), eps))

    def gated_act(self, gu, out, width, tokens):
        gate, up = at(gu, tokens, 2, width).unbind(1)
        at(out, tokens, width).copy_(transformers.activations.ACT2FN[self.act](gate) * up)


def stand_in_attention(q, k_cache, v_cache, pos0, q_pos, mask, scale, sliding_window, is_ring, num_splits, q_per_cta, out):
    start, n, cap = int(pos0), q.shape[2], k_cache.shape[2]
    assert n % q_per_cta == 0 and num_splits & (num_splits - 1) == 0
    first = max(0, start - sliding_window) if sliding_window else 0
    slots = torch.arange(first, start + n)
    past = slots[: start - first][None] > q_pos[:, None] - sliding_window if sliding_window else torch.ones(n, start, dtype=torch.bool)
    seen = torch.cat([past, mask.bool()], dim=1)
    slots = slots % cap if is_ring else slots
    rep = q.shape[1] // k_cache.shape[1]
    k, v = (c[:, :, slots].repeat_interleave(rep, dim=1) for c in (k_cache, v_cache))
    out.copy_(F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=scale))


def silu_mul(gu):
    gate, up = gu.chunk(2, dim=-1)
    return F.silu(gate) * up


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


decoder_module.DecoderKernels = StandInKernels
decoder_module.flash_decode_bf16 = stand_in_attention
decoder_module.fused_rmsnorm_bf16 = rms_norm
decoder_module.fused_sigmoid_mul_bf16 = lambda a, g: a * g.sigmoid()
decoder_module.fused_silu_mul_bf16 = silu_mul
prefix_session._host_available_bytes = lambda: 8 << 30


def filled(model):
    """`model` with weights large enough that a mistake shows."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.add_(torch.rand_like(p) * 0.2)
            elif "embed" in name:
                p.normal_()
            else:
                p.mul_(8)
    return model


def tiny_qwen35() -> Qwen3_5ForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3_5Config(
        image_token_id=IMAGE, vision_start_token_id=START, vision_end_token_id=END,
        text_config=dict(
            vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=256, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128, linear_value_head_dim=128,
            layer_types=["linear_attention", "full_attention"] * 2, max_position_embeddings=512,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25, mrope_section=[11, 11, 10])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=2, out_hidden_size=64, num_position_embeddings=64),
    )
    return filled(Qwen3_5ForConditionalGeneration(config).to(DTYPE).eval())


def tiny(family: str, **config):
    """A small random text model of `family`."""
    torch.manual_seed(0)
    base = dict(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, max_position_embeddings=4096, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg = getattr(transformers, f"{family}Config")(**{**base, **config})
    return filled(getattr(transformers, f"{family}ForCausalLM")(cfg).to(DTYPE).eval())


class Runner:
    """The part of GenericWaterRunner that a PrefixSession uses, without graph capture."""

    decode_backend = "cpu"

    def __init__(self, model, max_seq_len: int = 512) -> None:
        cfg = model.config.get_text_config()
        types_ = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
        window = getattr(cfg, "sliding_window", None) or 0
        self.decoder = decoder_module.Decoder(model, cfg, types_, window, max_seq_len, torch.device("cpu"), DTYPE)
        self.max_seq_len = max_seq_len
        self.attention_kv = self.decoder.attention_kv
        self.recurrent_state = self.decoder.recurrent_state
        self.reset_state = self.decoder.reset
        self.computed = 0

    def embed(self, ids):
        return self.decoder.layout.embed(torch.tensor([ids]))

    def prefill(self, ids, pos0=0, on_chunk=None, chunk=16):
        self.computed += len(ids)
        return self.decoder.prefill(self.embed(ids), pos0, chunk, on_chunk)

    def decode_step(self, token, pos):
        return self.decoder.step(torch.tensor([[token]]), torch.tensor([pos], dtype=torch.int32))


def close(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    worst = float((a - b).abs().max() / b.abs().max())
    assert worst < 1e-4, f"{what}: relative error {worst:.1e}"


def test_chunks() -> None:
    assert list(decoder_module.prefill_chunks(2048 + 77, 2048)) == [2048, 64, 8, 4, 1]
    assert list(decoder_module.prefill_chunks(5000, 3000)) == [2048, 2048, 512, 256, 128, 8]


@torch.no_grad()
def test_text(model, runner) -> None:
    runner.reset_state()
    ids = torch.randint(3, 90, (77,)).tolist()
    want = model(input_ids=torch.tensor([ids])).logits[0]
    assert want.std() > 0.1, "the reference is too flat to compare with"
    close(torch.cat([runner.decode_step(t, i)[0] for i, t in enumerate(ids)]), want, "one token at a time")
    for chunk in (1, 16, 64):
        runner.reset_state()
        close(runner.prefill(ids[:50], chunk=chunk)[0], want[49], f"chunks of {chunk}")
        close(runner.prefill(ids[50:76], 50, chunk=chunk)[0], want[75], "continued")
        close(runner.decode_step(ids[76], 76)[0, 0], want[76], "decode after prefill")
    close(runner.decoder.forward_logits(torch.tensor([ids, ids[::-1]]))[0], want, "whole sequences")


@torch.no_grad()
def test_ring(model, runner) -> None:
    """A sliding window whose ring has wrapped around."""
    n = runner.decoder.mixers[1].cap + 200
    ids = torch.randint(3, 90, (n + 1,)).tolist()
    want = model(input_ids=torch.tensor([ids])).logits[0]
    runner.reset_state()
    close(runner.prefill(ids[:n], chunk=RING_EXTRA)[0], want[n - 1], "chunks across the end of the ring")
    close(runner.decode_step(ids[n], n)[0, 0], want[n], "decode after the ring wrapped")


def test_refusals() -> None:
    """What the decoder does not compute is an error that names the part."""
    cases = [
        ("Gemma2", dict(query_pre_attn_scalar=32, attn_logit_softcapping=None, final_logit_softcapping=None), "feedforward_layernorm"),
        ("Granite", dict(residual_multiplier=0.5), "residual_multiplier"),
        ("Qwen3Moe", dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, decoder_sparse_step=1), "mlp"),
        ("Olmo2", {}, "match no row"),
        ("Phi3", {}, "gate_proj"),
    ]
    for family, config, message in cases:
        try:
            Runner(tiny(family, **config))
        except decoder_module.UnsupportedArchitecture as exc:
            assert message in str(exc), (family, str(exc))
        else:
            raise AssertionError(f"{family} was accepted")


@torch.no_grad()
def test_images(model, runner) -> None:
    grids = [(2, 3), (4, 2)]
    ids = [5, 6, START] + [IMAGE] * 6 + [END, 7, START] + [IMAGE] * 8 + [END, 8, 9, 10]
    thw = torch.tensor([[1, 2 * h, 2 * w] for h, w in grids])
    v = model.config.vision_config
    pixels = torch.randn(int(thw.prod(-1).sum()), 3 * v.temporal_patch_size * v.patch_size ** 2)
    kinds = (torch.tensor([ids]) == IMAGE).int()
    positions = image_positions(ids, IMAGE, grids)
    want, _ = model.model.get_rope_index(torch.tensor([ids]), mm_token_type_ids=kinds, image_grid_thw=thw)
    assert torch.equal(positions, want[:, 0])
    more = [11, 12]
    all_kinds = F.pad(kinds, (0, len(more)))
    want = model(input_ids=torch.tensor([ids + more]), pixel_values=pixels, image_grid_thw=thw, mm_token_type_ids=all_kinds).logits[0]
    embeds = runner.embed(ids).clone()
    embeds[0, kinds[0].bool()] = model.model.visual(pixels, grid_thw=thw).pooler_output
    runner.reset_state()
    runner.decoder.set_positions(positions)
    close(runner.decoder.prefill(embeds, 0, 16)[0], want[len(ids) - 1], "image prompt")
    for i, t in enumerate(more, len(ids)):
        close(runner.decode_step(t, i)[0, 0], want[i], "decode after an image")
    runner.decoder.set_positions(None)
    for bad, message in ((ids[:-10], "fewer"), (ids + [IMAGE], "more image slots"), ([5], "no slots")):
        try:
            image_positions(bad, IMAGE, grids)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)


def test_prefix_reuse(runner) -> None:
    greedy = SamplingParams(temperature=0.0)

    def run(session, prompt, **kw):
        runner.computed = 0
        return [t for toks, _ in session.generate(prompt, 6, greedy, **kw) for t in toks], runner.computed

    first = torch.randint(3, 90, (60,)).tolist()
    session = prefix_session.PrefixSession(runner, ())
    reply, _ = run(session, first, reply_start=56)
    second = first + reply + [1, 2, 3]
    warm, computed = run(session, second)
    assert computed == 3, computed
    session.clear()
    cold, computed = run(session, second)
    assert computed == len(second) and warm == cold, (warm, cold)
    # The next turn writes the reply differently from position 56 on.
    session.clear()
    run(session, first, reply_start=56)
    other = first[:56] + [7, 8, 9, 10, 11]
    warm, computed = run(session, other)
    assert computed == 5, computed
    session.clear()
    assert warm == run(session, other)[0]


FAMILIES = {
    "Qwen3": ("Qwen3", {}),
    "Qwen3 with a window": ("Qwen3", dict(use_sliding_window=True, sliding_window=24, layer_types=["full_attention", "sliding_attention"] * 2)),
    "Llama with GELU": ("Llama", dict(hidden_act="gelu")),
    "Mistral": ("Mistral", dict(sliding_window=None)),
    "Qwen2 with biases": ("Qwen2", {}),
    "LFM3": ("Lfm3", dict(layer_types=["conv", "sliding_attention", "conv", "full_attention"], sliding_window=24,
                          rope_parameters={k: dict(rope_type="default", rope_theta=10000.0) for k in ("full_attention", "sliding_attention")})),
}

if __name__ == "__main__":
    test_chunks()
    reference, runner = tiny_qwen35(), Runner(tiny_qwen35())
    test_text(reference, runner)
    test_images(reference, runner)
    test_prefix_reuse(runner)
    for title, (family, config) in FAMILIES.items():
        reference, runner = tiny(family, **config), Runner(tiny(family, **config), 4096 if "sliding_attention" in config.get("layer_types", ()) else 512)
        test_text(reference, runner)
        test_prefix_reuse(runner)
        if runner.max_seq_len == 4096:
            test_ring(reference, runner)
        print(f"{title}: ok")
    test_refusals()
    print("all decoder checks passed")

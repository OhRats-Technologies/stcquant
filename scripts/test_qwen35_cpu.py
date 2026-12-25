#!/usr/bin/env python3
"""Checks of the Qwen3.5 runner that need no GPU, against a tiny random transformers model.

  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_qwen35_cpu.py

The CUDA kernels are replaced by PyTorch stand-ins that read the same addresses, so this covers the
token addressing, chunking, image positions and prefix reuse around them, and not the kernels.
`scripts/check_qwen35_gpu.py` covers those.
"""
import ctypes
import os
import sys
import types
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
package = types.ModuleType("water.serving")  # without its __init__, which loads the engine
package.__path__ = [os.path.join(ROOT, "water", "serving")]
sys.modules["water.serving"] = package
for name in ("triton", "triton.language", "cuda", "cuda.bindings"):
    sys.modules.setdefault(name, mock.MagicMock())

import water.prefix_session as prefix_session  # noqa: E402
import water.qwen3_5_runner as runner_module  # noqa: E402
from water.serving.sampling import SamplingParams  # noqa: E402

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
    def __init__(self, device: torch.device) -> None:
        pass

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

    def gdn_recurrent(self, q, k, v, z, g, beta, state, norm_w, eps, out, q_scale, hk, hv, tokens, z_stride):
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

    def attn_qkv_prep(self, qg, k, v, q_norm, k_norm, cos, sin, pos, q_out, gate_out, k_cache, v_cache, eps, max_seq, heads, kv_heads,
                      tokens, qg_stride, kv_stride):
        p = int(at(pos, 1, dtype=torch.int32))
        c, s = at(cos + p * 256, tokens, 1, 64), at(sin + p * 256, tokens, 1, 64)

        def rotated(x, w):
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * at(w, 256)
            r = x[..., :64]
            return torch.cat([r * c + torch.cat([-r[..., 32:], r[..., :32]], dim=-1) * s, x[..., 64:]], dim=-1)

        query, gate = rows(qg, tokens, qg_stride, heads * 512).reshape(tokens, heads, 2, 256).unbind(2)
        at(q_out, tokens, heads, 256).copy_(rotated(query, q_norm))
        at(gate_out, tokens, heads, 256).copy_(gate)
        new_k, new_v = (rows(x, tokens, kv_stride, kv_heads * 256).reshape(tokens, kv_heads, 256) for x in (k, v))
        at(k_cache, kv_heads, max_seq, 256)[:, p : p + tokens] = rotated(new_k, k_norm).transpose(0, 1)
        at(v_cache, kv_heads, max_seq, 256)[:, p : p + tokens] = new_v.transpose(0, 1)


def stand_in_attention(q, k_cache, v_cache, pos0, q_pos, mask, scale, **_):
    start, n = int(pos0), q.shape[2]
    seen = torch.cat([torch.ones(n, start, dtype=torch.bool), mask.bool()], dim=1)
    rep = q.shape[1] // k_cache.shape[1]
    k, v = (c[:, :, : start + n].repeat_interleave(rep, dim=1) for c in (k_cache, v_cache))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=scale)


def silu_mul(gu):
    gate, up = gu.chunk(2, dim=-1)
    return F.silu(gate) * up


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


runner_module.Qwen35Kernels = StandInKernels
runner_module.flash_decode_bf16 = stand_in_attention
runner_module.fused_rmsnorm_bf16 = rms_norm
runner_module.fused_sigmoid_mul_bf16 = lambda a, g: a * g.sigmoid()
runner_module.fused_silu_mul_bf16 = silu_mul
prefix_session._host_available_bytes = lambda: 8 << 30


def tiny_model() -> Qwen3_5ForConditionalGeneration:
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
    model = Qwen3_5ForConditionalGeneration(config).to(DTYPE).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():  # zeros and tiny weights would hide mistakes
            if p.ndim == 1:
                p.add_(torch.rand_like(p) * 0.2)
            elif "embed" in name:
                p.normal_()
            else:
                p.mul_(8)
    return model


class Runner:
    """The part of GenericWaterRunner that a PrefixSession uses, without graph capture."""

    decode_backend = "cpu"

    def __init__(self, model, max_seq_len: int = 512) -> None:
        self.decoder = runner_module.Qwen35FastDecoder(model, model.config.text_config, max_seq_len, torch.device("cpu"), DTYPE)
        self.max_seq_len = max_seq_len
        self.attention_kv = self.decoder.attention_kv
        self.recurrent_state = self.decoder.recurrent_state
        self.reset_state = self.decoder.reset_cache
        self.computed = 0

    def embed(self, ids):
        return self.decoder.lm.embed_tokens(torch.tensor([ids]))

    def prefill(self, ids, pos0=0, on_chunk=None, chunk=16):
        self.computed += len(ids)
        return self.decoder.prefill(self.embed(ids), pos0, chunk, on_chunk)

    def decode_step(self, token, pos):
        return self.decoder.step(torch.tensor([[token]]), torch.tensor([pos], dtype=torch.int32))


def close(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    worst = float((a - b).abs().max() / b.abs().max())
    assert worst < 1e-4, f"{what}: relative error {worst:.1e}"


def test_chunks() -> None:
    assert list(runner_module.prefill_chunks(2048 + 77, 2048)) == [2048, 64, 8, 4, 1]
    assert list(runner_module.prefill_chunks(5000, 3000)) == [2048, 2048, 512, 256, 128, 8]


@torch.no_grad()
def test_text(model, runner) -> None:
    ids = torch.randint(0, 90, (77,)).tolist()
    want = model(input_ids=torch.tensor([ids])).logits[0]
    assert want.std() > 0.1, "the reference is too flat to compare with"
    close(torch.cat([runner.decode_step(t, i)[0] for i, t in enumerate(ids)]), want, "one token at a time")
    for chunk in (1, 16, 64):
        runner.reset_state()
        close(runner.prefill(ids[:50], chunk=chunk)[0], want[49], f"chunks of {chunk}")
        close(runner.prefill(ids[50:76], 50, chunk=chunk)[0], want[75], "continued")
        close(runner.decode_step(ids[76], 76)[0, 0], want[76], "decode after prefill")


@torch.no_grad()
def test_images(model, runner) -> None:
    grids = [(2, 3), (4, 2)]
    ids = [5, 6, START] + [IMAGE] * 6 + [END, 7, START] + [IMAGE] * 8 + [END, 8, 9, 10]
    thw = torch.tensor([[1, 2 * h, 2 * w] for h, w in grids])
    v = model.config.vision_config
    pixels = torch.randn(int(thw.prod(-1).sum()), 3 * v.temporal_patch_size * v.patch_size ** 2)
    kinds = (torch.tensor([ids]) == IMAGE).int()
    positions = runner_module.image_positions(ids, IMAGE, grids)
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
            runner_module.image_positions(bad, IMAGE, grids)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)


def test_prefix_reuse(runner) -> None:
    greedy = SamplingParams(temperature=0.0)

    def run(session, prompt):
        runner.computed = 0
        return [t for toks, _ in session.generate(prompt, 6, greedy) for t in toks], runner.computed

    first = torch.randint(0, 90, (60,)).tolist()
    session = prefix_session.PrefixSession(runner, ())
    reply, _ = run(session, first)
    second = first + reply + [1, 2, 3]
    warm, computed = run(session, second)
    assert computed == 3, computed
    session.clear()
    cold, computed = run(session, second)
    assert computed == len(second) and warm == cold, (warm, cold)


if __name__ == "__main__":
    test_chunks()
    reference, fast = tiny_model(), tiny_model()
    runner = Runner(fast)
    test_text(reference, runner)
    test_images(reference, runner)
    test_prefix_reuse(runner)
    print("all Qwen3.5 runner checks passed")

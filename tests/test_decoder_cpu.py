#!/usr/bin/env python3
"""Checks of the shared decoder that need no GPU, against tiny random transformers models of each family.

  PYTHONPATH=. python tests/test_decoder_cpu.py             # all of them
  PYTHONPATH=. python tests/test_decoder_cpu.py Muse Qwen4  # some of CHECKS

The CUDA kernels are replaced by PyTorch stand-ins that read the same addresses, and a captured graph by the
function it captures. So this covers the layout table, token addressing, chunking, image positions, prefix
reuse, drafts and batches of requests of the runner that serves, and not the kernels.
`tests/check_decoder_gpu.py` covers those.
"""
import ctypes
import functools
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
from water.decoder import attention, block, caches, decoder as decoder_module, experts, layout, memory, parts, recurrent, residual, sparse  # noqa: E402
from water.kv.kv_cache import SlotKVCache  # noqa: E402
from water.planning.kv_math import RING_EXTRA  # noqa: E402
from water.runtime.drafting import Draft  # noqa: E402
from water.runtime.generic_runner import GenericWaterRunner  # noqa: E402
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
    def __init__(self, device, head_dim, rope_dim, short_conv_width, act, index=None) -> None:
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

    def gdn_recurrent(self, q, k, v, z, g, beta, state, norm_w, eps, out, q_scale, hk, hv, tokens, z_stride, prep, sigmoid_gate):
        activation = torch.sigmoid if sigmoid_gate else F.silu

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
            at(out, tokens, hv, 128)[t] = o * activation(rows(z, tokens, z_stride, hv * 128)[t].view(hv, 128))

    def gdn_draft(self, qkv, ab, z, conv_state, inputs, accepted, weight, a_log, dt_bias, q, now, last, state, norm_w, eps, out,
                  q_scale, hk, hv, tokens, qkv_stride, z_stride, sigmoid_gate):
        """The accepted tokens go into the state, the block runs on a copy of it."""
        k, v, g, beta = now
        r = int(accepted)
        if r:
            conv_state.copy_(torch.cat([conv_state, inputs[:r].T], dim=1)[:, -4:])
            unused, unread = torch.zeros(r, hv * 128), torch.empty(r, hv * 128)  # named, so that they outlive the call
            some_q = torch.ones(r, hk * 128)
            lk, lv, lg, lb = (t[:r].clone() for t in last)
            self.gdn_recurrent(some_q.data_ptr(), lk.data_ptr(), lv.data_ptr(), unused.data_ptr(), lg.data_ptr(), lb.data_ptr(), state.data_ptr(),
                               norm_w.data_ptr(), eps, unread.data_ptr(), q_scale, hk, hv, r, hv * 128, 0, sigmoid_gate)
        inputs[:tokens].copy_(rows(qkv.data_ptr(), tokens, qkv_stride, inputs.shape[1]))
        conv_copy, state_copy = conv_state.clone(), state.clone()
        self.gdn_conv_gate(qkv.data_ptr(), ab, conv_copy.data_ptr(), *(t.data_ptr() for t in (weight, q, k, v, a_log, dt_bias, beta, g)),
                           hk, hv, tokens, qkv_stride)
        self.gdn_recurrent(*(t.data_ptr() for t in (q, k, v, z, g, beta, state_copy, norm_w)), eps, out.data_ptr(), q_scale, hk, hv, tokens,
                           z_stride, 0, sigmoid_gate)

    def _index_turned(self, x, weight, cos, sin, position):
        r = self.rope_dim
        x = rms_norm(x, weight)
        c, s = cos[position].repeat(2), sin[position].repeat(2)
        return torch.cat([x[..., :r] * c + torch.cat([-x[..., r // 2 : r], x[..., : r // 2]], dim=-1) * s, x[..., r:]], dim=-1)

    def index_tokens(self, qk, q_norm, k_norm, cos, sin, first, queries, keys, eps, heads, tokens):
        for t in range(tokens):
            p = int(first) + t
            queries[t] = self._index_turned(qk[0, t, : heads * 128].view(heads, 128), q_norm, cos, sin, p)
            keys[0, p] = qk[0, t, heads * 128 :]
        for p in range(int(first), int(first) + tokens):
            if (p + 1) % 4 == 0:
                keys[0, p] = self._index_turned(keys[0, p - 3 : p + 1].mean(0), k_norm, cos, sin, p - 3)

    def index_scores(self, queries, keys, first, scores, tokens, scale, blocks):
        groups = (int(first) + tokens) // 4
        scores[:, :groups] = torch.einsum("thd,gd->thg", queries, keys[0, 3 : 4 * groups : 4]).relu().sum(1) * scale

    def index_rows(self, chosen, first, out):
        for t, row in enumerate(out):
            p = int(first) + t
            complete = (p + 1) // 4
            groups = chosen[t, : min(complete, chosen.shape[1])].long()
            row.fill_(-1)
            found = torch.cat([(groups[:, None] * 4 + torch.arange(4)).view(-1), torch.arange(complete * 4, p + 1)])
            row[: len(found)] = found

    def attn_qkv(self, q, k, v, q_norm, k_norm, cos, sin, first_row, angle_rows, q_out, gate_out, k_cache, v_cache, eps, cap, is_ring,
                 heads, kv_heads, tokens, q_stride, kv_stride, round_norm):
        d, r = self.head_dim, self.rope_dim
        p = int(at(first_row, 1, dtype=torch.int32))
        turns = at(angle_rows, tokens, dtype=torch.int32).long()
        if cos:
            half = r // 2
            table = lambda address: at(address, int(turns.max()) + 1, half, dtype=torch.float32)[turns].repeat(1, 2)[:, None]  # noqa: E731
            c, s = table(cos), table(sin)

        def rotated(x, w):
            if w:
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * at(w, d)
            if not cos:
                return x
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

    def residual_norms(self, h, x, post_w, next_w, next_out, hidden, post_eps, next_eps, tokens):
        h = at(h, tokens, hidden)
        h += rms_norm(at(x, tokens, hidden), at(post_w, hidden), post_eps)
        at(next_out, tokens, hidden).copy_(rms_norm(h, at(next_w, hidden), next_eps))

    def gated_act(self, gu, out, width, tokens):
        gate, up = at(gu, tokens, 2, width).unbind(1)
        at(out, tokens, width).copy_(transformers.activations.ACT2FN[self.act](gate) * up)


def stand_in_attention(q, k_cache, v_cache, q_pos, scale, sliding_window=0, is_ring=False, out=None):
    start, n, cap = int(q_pos[0]), q.shape[2], k_cache.shape[2]
    first = max(0, start + 1 - sliding_window) if sliding_window else 0
    slots = torch.arange(first, start + n)
    seen = slots[None] <= q_pos[:, None]
    if sliding_window:
        seen &= slots[None] > q_pos[:, None] - sliding_window
    slots = slots % cap if is_ring else slots
    rep = q.shape[1] // k_cache.shape[1]
    k, v = (c[:, :, slots].repeat_interleave(rep, dim=1) for c in (k_cache, v_cache))
    out.copy_(F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=scale))


def stand_in_block_attention(q, k_cache, v_cache, first, positions, mask, scale, sliding_window, is_ring, num_splits, out):
    """Every token sees the rows before the block that are in its window, and the tokens of the block its mask names."""
    start, n, cap = int(first), q.shape[2], k_cache.shape[2]
    slots = torch.arange(max(0, start - sliding_window) if sliding_window else 0, start + n)
    seen = torch.cat([(slots[:-n][None] > positions[:, None] - sliding_window) if sliding_window else torch.ones(n, len(slots) - n, dtype=torch.bool),
                      mask.bool()], dim=1)
    slots = slots % cap if is_ring else slots
    rep = q.shape[1] // k_cache.shape[1]
    k, v = (c[:, :, slots].repeat_interleave(rep, dim=1) for c in (k_cache, v_cache))
    out.copy_(F.scaled_dot_product_attention(q, k, v, attn_mask=seen, scale=scale))


def stand_in_select(scores, first, out, group=1):
    for t, row in enumerate(scores):
        n = (int(first) + t + 1) // group
        best = torch.sort(row[:n], descending=True, stable=True).indices[: out.shape[1]].sort().values
        out[t, : len(best)] = best.int()
    return out


def stand_in_chosen(q, k_cache, v_cache, chosen, scale, out):
    rep = q.shape[1] // k_cache.shape[1]
    for t, row in enumerate(chosen):
        at_ = row[row >= 0].long()
        k, v = (c[:, :, at_].repeat_interleave(rep, dim=1) for c in (k_cache, v_cache))
        out[:, :, t : t + 1] = F.scaled_dot_product_attention(q[:, :, t : t + 1], k, v, scale=scale)


def stand_in_stream_kernel(name, tokens, *args):
    n = tokens
    if name == "hc_norm":
        x, weight, out, eps, _ = args
        out.copy_(rms_norm(x.view(n, 4, -1), weight.view(4, -1), eps).view(n, -1))
    elif name == "hc_prep":
        normed, down, down_scale, inject, low, weights, *_ = args
        low.copy_(F.silu(normed @ (down.float() * down_scale[:, None]).T))
        if inject is not None:
            weights.copy_(2 * (normed @ inject.T / 4).sigmoid())
    elif name in ("hc_up_mixed", "hc_mix"):
        if name == "hc_mix":
            up, normed, mixed, _ = args
        else:
            low, weight, scale, normed, mixed, _ = args
            up = low @ (weight.float() * scale[:, None]).T
        mixed.copy_((normed * up.sigmoid()).view(n, 4, -1).mean(1)[None])
    elif name == "hc_inj_proj":
        normed, inject, weights, _ = args
        weights.copy_(normed @ inject.T)
    elif name.startswith("hc_inject"):
        streams, out, weights, _ = args
        w = weights if name.endswith("preact") else 2 * (weights / 4).sigmoid()
        streams += (w[:, :, None] * out.view(n, 1, -1)).view(n, -1)
    elif name == "ple_conv_deferred":
        x, value, streams, state, drafted, accepted, weight, _, commit = args
        if not commit:
            r = int(accepted)
            state.copy_(torch.cat([state, drafted[:r].T], dim=1)[:, -9:])
            drafted[:n] = x
        window = torch.cat([state, x.T], dim=1)
        y = sum(window[:, 3 * i : 3 * i + n] * weight[:, i : i + 1] for i in range(4)).T
        streams += value + F.silu(y)
        if commit:
            state.copy_(window[:, -9:])
    elif name == "router_top8":
        logits, chosen, weights, normalize, _ = args
        w, i = logits.softmax(-1).topk(8)
        chosen.copy_(i.int())
        weights.copy_(w / w.sum(-1, keepdim=True) if normalize else w)
    elif name == "moe_accum_shared":
        routed, weights, gate, shared, out, _ = args
        out.copy_((routed.view(n, 8, -1) * weights[..., None]).sum(1) + gate.sigmoid().view(n, 1) * shared.view(n, -1))
    else:
        raise AssertionError(name)


def stand_in_capture(body, device, runs=1):
    out = body()

    def replay():
        for old, new in zip(out, body()):
            if old is not None:
                old.copy_(new)

    return types.SimpleNamespace(replay=replay), out


def silu_mul(gu):
    gate, up = gu.chunk(2, dim=-1)
    return F.silu(gate) * up


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


stand_ins = dict(
    DecoderKernels=StandInKernels, causal_attention=stand_in_attention, flash_decode_bf16=stand_in_block_attention, capture=stand_in_capture,
    fused_rmsnorm_bf16=rms_norm, fused_silu_mul_bf16=silu_mul, fused_sigmoid_mul_bf16=lambda a, g: a * g.reshape(a.shape).sigmoid(),
    block_splits=lambda *_: 1, attention_lengths=lambda *_: [1, 16], chosen_rows_lengths=lambda *_: [1, 17],
    select_topk=stand_in_select, attend_chosen_rows=stand_in_chosen, run_stream_kernel=stand_in_stream_kernel,
)
for module in (attention, block, caches, decoder_module, experts, memory, parts, recurrent, residual, sparse):
    for name, stand_in in stand_ins.items():
        if hasattr(module, name):
            setattr(module, name, stand_in)
prefix_session.host_available_bytes = lambda: 8 << 30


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


def tiny_muse() -> transformers.MuseGlimmerForConditionalGeneration:
    config = transformers.MuseGlimmerConfig(
        text_config=dict(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=32, max_position_embeddings=8192, sliding_window=24, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                         output_multiplier=0.5),
        vision_config=dict(hidden_size=32, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2))
    return filled(transformers.MuseGlimmerForConditionalGeneration(config).to(DTYPE).eval())


def tiny(family: str, **config):
    """A small random text model of `family`."""
    torch.manual_seed(0)
    if family == "Muse":
        return tiny_muse()
    base = dict(vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                head_dim=32, max_position_embeddings=8192, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg = getattr(transformers, f"{family}Config")(**{**base, **config})
    return filled(getattr(transformers, f"{family}ForCausalLM")(cfg).to(DTYPE).eval())


# Groups of equal score, such as 0, are common in small models. `topk` takes any of them; the kernel takes the earliest.
qwen4_source = transformers.models.qwen4_moe.modeling_qwen4_moe
qwen4_source.select_topk_indices = functools.partial(qwen4_source.select_topk_indices, deterministic=True)


class StandInExperts(torch.nn.Module):
    """The experts of a pack, from the matrices of a transformers model."""

    def __init__(self, module) -> None:
        super().__init__()
        self.source = [module]

    def forward_raw(self, x, chosen):
        m, = self.source
        gate, up = torch.einsum("td,tkhd->tkh", x, m.gate_up_proj[chosen.long()]).chunk(2, dim=-1)
        return torch.einsum("tkh,tkdh->tkd", m.act_fn(gate) * up, m.down_proj[chosen.long()]).reshape(-1, x.shape[1])


def tiny_qwen4(packed: bool, budget: int = 32):
    """Four residual streams, n-gram memory, routed experts, gated delta, and attention over the best `budget` tokens."""
    torch.manual_seed(0)
    config = transformers.Qwen4MoeTextConfig(
        vocab_size=96, hidden_size=2048, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=256,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128, linear_value_head_dim=128, moe_intermediate_size=8,
        shared_expert_intermediate_size=16, num_experts=256, num_experts_per_tok=8, layer_types=["linear_attention", "full_attention"] * 2,
        max_position_embeddings=512, hc_lowrank=256, output_gate_type="sigmoid", ple_layer_ids=[3], ple_embed_dim=64, heads_per_ngram=2,
        ngram_vocab_size_base=500, make_ngram_vocab_size_divisible_by=4, split_ngram_parts=4, indexer_head_dim=128, indexer_budget=budget, indexer_compress_ratio=4,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25, mrope_section=[11, 11, 10]),
        pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = transformers.Qwen4MoeForCausalLM(config).to(DTYPE).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.add_(torch.rand_like(p) * 0.2)
            elif "embed" in name:
                p.normal_()
            else:
                p.mul_(2)
            if "input_mix_weight" in name:  # the decoder keeps these as int8 rows, so give both the same values
                scale = p.abs().amax(-1, keepdim=True) / 127
                p.copy_((p / scale).round() * scale)
    if packed:
        for layer in model.model.layers:
            layer.mlp.experts = StandInExperts(layer.mlp.experts)
    return model


class Runner(GenericWaterRunner):
    """The runner that serves, around a model made here instead of a checkpoint."""

    def __init__(self, model, max_seq_len: int = 512) -> None:
        cfg = model.config.get_text_config()
        kinds = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
        self.device, self.dtype = torch.device("cpu"), DTYPE
        self.decoder = decoder_module.Decoder(
            layout.read_layout(model, cfg, kinds, getattr(cfg, "sliding_window", None) or 0, self.device, DTYPE), self.device, DTYPE
        )
        self.pending, self._step, self._block, self._drafter, self.decode_backend = [], None, None, None, "uninitialized"
        self._batch, self._last_slots = None, []
        self._make_caches(max_seq_len, (0, 0), all(k in ("full_attention", "sliding_attention") for k in kinds))
        self.computed = 0

    def prefill(self, ids, pos0=0, chunk_size=16, **more):
        self.computed += len(ids)
        return super().prefill(ids, pos0, chunk_size, **more)


def close(a: torch.Tensor, b: torch.Tensor, what: str) -> None:
    worst = float((a - b).abs().max() / b.abs().max())
    assert worst < 1e-4, f"{what}: relative error {worst:.1e}"


@torch.no_grad()
def test_text(model, runner) -> None:
    runner.reset_state()
    ids = torch.randint(3, 90, (77,)).tolist()
    want = model(input_ids=torch.tensor([ids])).logits[0]
    assert want.std() > 0.1, "the reference is too flat to compare with"
    close(torch.cat([runner.decode_step(t, i).clone() for i, t in enumerate(ids)]), want, "one token at a time")
    for chunk in (1, 16, 64):
        runner.reset_state()
        close(runner.prefill(ids[:50], chunk_size=chunk)[0], want[49], f"chunks of {chunk}")
        close(runner.prefill(ids[50:76], 50, chunk_size=chunk)[0], want[75], "continued")
        close(runner.decode_step(ids[76], 76)[0], want[76], "decode after prefill")
    close(runner.decoder.forward_logits(torch.tensor([ids, ids[::-1]]))[0], want, "whole sequences")


@torch.no_grad()
def test_ring(model, runner) -> None:
    """A sliding window whose ring has wrapped around."""
    n = 2 * RING_EXTRA + 200
    ids = torch.randint(3, 90, (n + 1,)).tolist()
    want = model(input_ids=torch.tensor([ids])).logits[0]
    runner.reset_state()
    close(runner.prefill(ids[:n], chunk_size=RING_EXTRA)[0], want[n - 1], "chunks across the end of the ring")
    close(runner.decode_step(ids[n], n)[0], want[n], "decode after the ring wrapped")


def test_refusals() -> None:
    """What the decoder does not compute is an error that names the part."""
    cases = [
        ("Gemma2", {}, "attn_logit_softcapping"),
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
    slots, rows_ = kinds[0].nonzero()[:, 0], model.model.visual(pixels, grid_thw=thw).pooler_output

    def fill(embeds, position):
        here = (slots >= position) & (slots < position + embeds.shape[1])
        embeds[0, slots[here] - position] = rows_[here]

    runner.reset_state()
    runner.decoder.set_positions(positions)
    close(runner.prefill(ids, fill=fill)[0], want[len(ids) - 1], "image prompt")
    for i, t in enumerate(more, len(ids)):
        close(runner.decode_step(t, i)[0], want[i], "decode after an image")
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


class Guesses:
    """A drafter that knows the answer and spoils part of it: a chain, with the right token on a side branch now and then."""

    layers, width, window, nbytes = [1, 2], 6, 64, 0
    parents = [-1, 0, 1, 2, 1, 4]  # nodes 4 and 5 leave the chain after node 1

    def __init__(self, answer, tree: bool) -> None:
        self.answer, self.tree, self.read, self.calls = answer, tree, {}, 0

    def propose(self, token):
        self.calls += 1
        at_ = self.made
        right = (self.answer[at_ : at_ + 6] + [0] * 6)[:6]
        assert right[0] == token, (right[0], token)
        if not self.tree:
            wrong = 1 + self.calls % 5
            tokens = [t if i != wrong else (t + 1) % 96 for i, t in enumerate(right)]
            return Draft(tokens, {i: [i + 1] for i in range(5)})
        tokens = [right[0], right[1], (right[2] + 1) % 96, 5, right[2], right[3]]
        depths = torch.tensor([0, 1, 2, 3, 2, 3], dtype=torch.int32)
        mask = torch.eye(6, dtype=torch.uint8)
        children = {}
        for node, parent in enumerate(self.parents):
            if parent >= 0:
                mask[node] |= mask[parent]
                children.setdefault(parent, []).append(node)
        return Draft(tokens, children, depths, mask)

    def ingest(self, start, features):
        for i in range(features.shape[1]):
            self.read[start + i] = features[0, i].clone()

    def cut(self, n):
        self.read = {p: f for p, f in self.read.items() if p < n}

    def forget(self):
        self.read = {}

    def save(self):
        return dict(self.read)

    def load(self, saved):
        self.read = dict(saved)

    @property
    def made(self):
        return max(self.read) + 1 - self.prompt_length


@torch.no_grad()
def test_drafts(make_model, max_seq_len, trees=(False, True)) -> None:
    """Drafted blocks and trees must give the tokens of single steps, and leave the caches and features as they would be."""
    greedy, prompt = SamplingParams(temperature=0.0), torch.randint(3, 90, (40,)).tolist()
    single = prefix_session.PrefixSession(Runner(make_model(), max_seq_len), ())
    answer = [t for tokens, _ in single.generate(prompt, 40, greedy) for t in tokens]
    for tree in trees:
        drafter = Guesses(answer, tree)
        drafter.prompt_length = len(prompt)
        runner = Runner(make_model(), max_seq_len)
        session = prefix_session.PrefixSession(runner, (), drafter)
        made, stats = [], {}
        for tokens, stats in session.generate(prompt, 30, greedy):
            made += tokens
        assert made == answer[:30], (tree, made, answer)
        assert stats["accepted_drafts"] > stats["steps"] // 2 and stats["n_generated"] == 30, stats
        text = prompt + answer[: len(session.path.ids) - len(prompt)]
        assert session.path.ids == text and sorted(drafter.read) == list(range(len(text))), "the drafter reads every token once"
        features = dict(drafter.read)
        runner.reset_state()
        runner.prefill(text, chunk_size=64)
        for p, f in features.items():
            close(f, drafter.read[p], f"features of token {p}")


@torch.no_grad()
def test_slots(runner) -> None:
    """Requests that share a prefix and run in one batch give the logits that each gives alone."""
    prefix = torch.randint(3, 90, (30,)).tolist()
    texts = [prefix + torch.randint(3, 90, (n,)).tolist() for n in (9, 21, 4)]
    session = prefix_session.PrefixSession(runner, ())
    assert session.hold(prefix) == 30
    slots = [SlotKVCache.fork_from_static(runner.kv, 30) for _ in texts]
    for slot, text in zip(slots, texts):
        runner.forward_slots(text[30:-1], [slot], [len(text) - 31])
    together = runner.forward_slots([t[-1] for t in texts], slots, [1] * 3).clone()
    for row, text in zip(together, texts):
        close(row, runner.forward_logits(torch.tensor([text]))[0, -1], "a request in a batch")
    test_batch_graph(runner, texts, slots)


@torch.no_grad()
def test_batch_graph(runner, texts, slots) -> None:
    """Captured steps of a batch, which start once the slots repeat, across the growth of a slot and the loss of a request."""
    more = torch.randint(3, 90, (3, 24)).tolist()
    for slot in slots:  # the first growth comes after a few steps
        slot.own_prefix()
        slot._priv_cap = slot.seq_len + 8 + slots.index(slot)
        slot.priv_k, slot.priv_v = ([None if t is None else t[:, :, : slot._priv_cap].clone() for t in side] for side in (slot.priv_k, slot.priv_v))
    captured = 0
    for t in range(24):
        if t == 16:
            texts, slots, more = texts[1:], slots[1:], more[1:]
        got = runner.step_slots([m[t] for m in more], slots).clone()
        captured += runner._batch is not None
        for i, row in enumerate(got):
            texts[i] = texts[i] + [more[i][t]]
            if t % 5 == 0 or t in (15, 16, 17, 23):
                close(row, runner.forward_logits(torch.tensor([texts[i]]))[0, -1], f"step {t} of a captured batch")
    assert captured > 12, captured
    runner.forget_slots()


FAMILIES = {
    "Qwen3": ("Qwen3", {}),
    "Qwen3 with a window": ("Qwen3", dict(use_sliding_window=True, sliding_window=24, layer_types=["full_attention", "sliding_attention"] * 2)),
    "Llama with GELU": ("Llama", dict(hidden_act="gelu")),
    "Mistral": ("Mistral", dict(sliding_window=None)),
    "Qwen2 with biases": ("Qwen2", {}),
    "Gemma2 without soft caps": ("Gemma2", dict(query_pre_attn_scalar=32, attn_logit_softcapping=None, final_logit_softcapping=None, sliding_window=24,
                                                layer_types=["sliding_attention", "full_attention"] * 2)),
    "Muse": ("Muse", dict(layer_types=["sliding_attention", "full_attention"])),
    "LFM3": ("Lfm3", dict(layer_types=["conv", "sliding_attention", "conv", "full_attention"], sliding_window=24,
                          rope_parameters={k: dict(rope_type="default", rope_theta=10000.0) for k in ("full_attention", "sliding_attention")})),
}

def qwen35() -> None:
    reference, runner = tiny_qwen35(), Runner(tiny_qwen35())
    test_text(reference, runner)
    test_images(reference, runner)
    test_prefix_reuse(runner)
    test_drafts(tiny_qwen35, 512, trees=(False,))


def qwen4() -> None:
    reference, runner = tiny_qwen4(packed=False), Runner(tiny_qwen4(packed=True))
    test_text(reference, runner)
    test_prefix_reuse(runner)
    test_drafts(lambda: tiny_qwen4(packed=True), 512, trees=(False,))


def by_config(family: str, config: dict) -> None:
    reference, runner = tiny(family, **config), Runner(tiny(family, **config), 8192 if "sliding_attention" in config.get("layer_types", ()) else 512)
    test_text(reference, runner)
    test_prefix_reuse(runner)
    if runner.max_seq_len > 512:
        test_ring(reference, runner)
    if runner.kv is not None:
        test_slots(runner)
        test_drafts(lambda: tiny(family, **config), runner.max_seq_len)


CHECKS = {
    "Qwen3.5": qwen35, "Qwen4": qwen4, "refusals": test_refusals,
    **{title: functools.partial(by_config, *case) for title, case in FAMILIES.items()},
}

if __name__ == "__main__":
    for title in sys.argv[1:] or CHECKS:
        CHECKS[title]()
        print(f"{title}: ok", flush=True)

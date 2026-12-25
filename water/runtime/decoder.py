"""One decoder for every architecture made of attention, gated delta, short convolution and gated MLP layers.

`step` and `prefill` run the same forward body and the same kernels on one token or on a chunk of the
prompt. A layer is a mixer and an MLP. Where the pack allows it, the norm before a projection and the
residual after it are fused into the projection's kernels (`water/codecs/trellis2d.py`), for every family.

A mixer declares its state. Rows of full attention are indexed by position and can be cut back; every
other state is recurrent and is copied by `PrefixSession`.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from water.runtime.decoder_kernels import DecoderKernels
from water.runtime.decoder_layout import DecoderLayout, LayerParts, UnsupportedArchitecture, norm_weight, read_layout
from water.planning.kv_math import RING_EXTRA
from water.kv.flash_decode import flash_decode_bf16
from water.codecs.trellis2d import Trellis2DLinear, fused_rmsnorm_bf16, fused_sigmoid_mul_bf16, fused_silu_mul_bf16

PREFILL_CHUNK = RING_EXTRA  # the largest chunk whose rows fit a sliding-window ring beside the window
_TILE_ROWS = 16  # query rows of one tensor core tile
_MAX_SPLITS = 16  # parts of the key range the attention reduction can join


def prefill_chunks(n: int, largest: int) -> Iterator[int]:
    """Split `n` tokens into powers of two, so that few block shapes are ever compiled."""
    size = 1 << (largest.bit_length() - 1)
    while n:
        while size > n:
            size >>= 1
        yield size
        n -= size


def _apply(linear: nn.Module, x: torch.Tensor, residual: Optional[torch.Tensor]) -> torch.Tensor:
    if isinstance(linear, Trellis2DLinear):
        return linear(x, residual=residual)
    y = linear(x)
    return y if residual is None else y + residual


def _row_stride(t: torch.Tensor) -> int:
    """Elements between two tokens of `t` `(1, n, C)`, which may be a slice of a wider projection."""
    return t.stride(1)


def _width(linear: nn.Module) -> int:
    return linear.N if isinstance(linear, Trellis2DLinear) else linear.out_features


class Projections:
    """Sibling projections of one input, taken out of their module and fused where the pack allows it."""

    def __init__(self, parent: nn.Module, names: Sequence[str]) -> None:
        mods = [getattr(parent, n) for n in names]
        if Trellis2DLinear.can_fuse_vertical(mods):
            groups = [mods]
        elif len(mods) == 3 and Trellis2DLinear.can_fuse_vertical(mods[1:]):
            groups = [mods[:1], mods[1:]]
        else:
            groups = [[m] for m in mods]
        self.parts = [(Trellis2DLinear.fuse_vertical(g) if len(g) > 1 else g[0], [_width(m) for m in g]) for g in groups]
        for n in names:
            delattr(parent, n)

    @property
    def fused(self) -> bool:
        return len(self.parts) == 1

    def _outputs(self, h: torch.Tensor, normed: Optional[torch.Tensor], norm: torch.Tensor, eps: float) -> List[torch.Tensor]:
        """Outputs for the layer input `h`, whose norm is computed inside the projection unless `normed` has it."""
        first = self.parts[0][0]
        if normed is None and self.fused and isinstance(first, Trellis2DLinear):
            return [first.forward_from_rmsnorm(h, norm, eps)]
        x = fused_rmsnorm_bf16(h, norm, eps) if normed is None else normed
        return [linear(x) for linear, _ in self.parts]

    def split(self, *inputs) -> List[torch.Tensor]:
        """One output per projection."""
        return [piece for y, (_, widths) in zip(self._outputs(*inputs), self.parts) for piece in y.split(widths, dim=-1)]

    def joined(self, *inputs) -> torch.Tensor:
        """All outputs side by side in one tensor."""
        ys = self._outputs(*inputs)
        return ys[0] if len(ys) == 1 else torch.cat(ys, dim=-1)


class Workspace:
    """Scratch of one chunk size, shared by the layers. A tensor is made on first use and keeps its address."""

    def __init__(self, device: torch.device, n: int) -> None:
        self.device = device
        self.n = n
        self._tensors: Dict[Tuple[Any, ...], torch.Tensor] = {}

    def __call__(self, name: str, *shape: int, dtype: torch.dtype) -> torch.Tensor:
        key = (name, shape, dtype)
        if key not in self._tensors:
            self._tensors[key] = torch.empty(shape, device=self.device, dtype=dtype)
        return self._tensors[key]


class Rope:
    """Rotary angles, one row per cache position. The decode graph holds the address, so rows change in place."""

    def __init__(self, inv_freq: torch.Tensor, scale: float, mrope_section: Sequence[int], rows: int, device: torch.device) -> None:
        self.inv_freq = inv_freq.to(device)
        self.scale = scale
        self.section = mrope_section
        self.cos = torch.empty((rows, 2 * inv_freq.numel()), device=device, dtype=torch.float32)
        self.sin = torch.empty_like(self.cos)
        self._text = False
        self.set_positions(None)

    def set_positions(self, positions: Optional[torch.Tensor]) -> None:
        """Positions `(3, n)` of the first `n` rows; later rows continue as text. None is text only."""
        if positions is None and self._text:
            return
        rows = torch.arange(self.cos.shape[0], device=self.cos.device)
        if positions is not None:
            if not self.section:
                raise ValueError("This model has no multimodal rotary positions.")
            n = positions.shape[1]
            rows = rows.expand(3, -1).clone()
            rows[:, n:] += int(positions.max()) + 1 - n
            rows[:, :n] = positions.to(rows.device)
        time = rows if positions is None else rows[0]
        freqs = time.float().unsqueeze(1) * self.inv_freq
        if positions is not None:
            for axis in (1, 2):  # interleaved as time, height, width, time, ...
                idx = slice(axis, 3 * self.section[axis], 3)
                freqs[:, idx] = rows[axis].float().unsqueeze(1) * self.inv_freq[idx]
        angles = torch.cat([freqs, freqs], dim=-1)
        torch.cos(angles, out=self.cos).mul_(self.scale)
        torch.sin(angles, out=self.sin).mul_(self.scale)
        self._text = positions is None


class Attention:
    """Grouped-query attention, full or over a sliding window kept in a ring."""

    def __init__(self, dec: "Decoder", parts: LayerParts) -> None:
        m, lay = parts.mixer, dec.layout
        self.dec = dec
        self.window = lay.sliding_window if parts.kind == "sliding_attention" else 0
        self.ring = 0 < self.window < dec.max_seq_len
        self.cap = min(dec.max_seq_len, self.window + RING_EXTRA) if self.ring else dec.max_seq_len
        self.rope = dec.ropes[parts.kind]
        self.scale = float(getattr(m, "scaling", 1.0 / math.sqrt(lay.head_dim)))
        self.q_norm = self.k_norm = None
        self.round_norm = True
        if getattr(m, "q_norm", None) is not None:
            self.q_norm, centered = norm_weight(m.q_norm, lay.eps, "q_norm")
            self.k_norm, _ = norm_weight(m.k_norm, lay.eps, "k_norm")
            self.round_norm = not centered
        head_gate = getattr(m, "gate_proj", None) or getattr(m, "g_proj", None)
        self.head_gate = None
        if head_gate is not None:
            if type(head_gate) is not nn.Linear or head_gate.bias is not None:
                raise UnsupportedArchitecture("the attention gate must be a plain matrix")
            self.head_gate = head_gate.weight.data.to(dec.device, dtype=dec.dtype).contiguous()
        q_width = _width(m.q_proj)
        self.gated = q_width == 2 * lay.heads * lay.head_dim  # each query head is followed by its output gate
        if not self.gated and q_width != lay.heads * lay.head_dim:
            raise UnsupportedArchitecture(f"q_proj has {q_width} outputs for {lay.heads} heads of {lay.head_dim}")
        self.qkv = Projections(m, ("q_proj", "k_proj", "v_proj"))
        self.out = m.o_proj

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        lay = self.dec.layout
        return {"ring" if self.ring else "rows": ((2 * lay.kv_heads, self.cap, lay.head_dim), self.dec.dtype)}

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        rows = next(iter(state.values()))
        self.k_cache, self.v_cache = (half.unsqueeze(0) for half in rows.split(rows.shape[0] // 2))

    def __call__(self, h, normed, norm, positions, ws: Workspace, residual) -> torch.Tensor:
        dec, lay, n = self.dec, self.dec.layout, ws.n
        if self.head_gate is not None and normed is None:
            normed = fused_rmsnorm_bf16(h, norm, lay.eps)
        q, k, v = self.qkv.split(h, normed, norm, lay.eps)
        width = lay.heads * lay.head_dim
        queries = ws("q", n, lay.heads, lay.head_dim, dtype=dec.dtype)
        gate = ws("gate", 1, n, width, dtype=dec.dtype) if self.gated else None
        dec.kernels.attn_qkv(
            q.data_ptr(), k.data_ptr(), v.data_ptr(),
            self.q_norm.data_ptr() if self.q_norm is not None else 0, self.k_norm.data_ptr() if self.k_norm is not None else 0,
            self.rope.cos.data_ptr(), self.rope.sin.data_ptr(), positions.data_ptr(),
            queries.data_ptr(), gate.data_ptr() if gate is not None else 0, self.k_cache.data_ptr(), self.v_cache.data_ptr(),
            lay.eps, self.cap, self.ring, lay.heads, lay.kv_heads, n, _row_stride(q), _row_stride(k), self.round_norm,
        )
        heads = ws("attention", n, lay.heads, lay.head_dim, dtype=dec.dtype)
        per_block = min(n, max(1, _TILE_ROWS * lay.kv_heads // lay.heads))
        flash_decode_bf16(
            queries.transpose(0, 1).unsqueeze(0), self.k_cache, self.v_cache, positions[:1], positions, dec.mask(n, self.window),
            self.scale, sliding_window=self.window, is_ring=self.ring, num_splits=dec.splits(lay.kv_heads * n // per_block),
            q_per_cta=per_block, out=heads.transpose(0, 1).unsqueeze(0),
        )
        flat = heads.view(1, n, width)
        if self.head_gate is not None:
            gated = ws("gated", 1, n, width, dtype=dec.dtype)
            dec.kernels.attn_head_gate(
                heads.data_ptr(), normed.data_ptr(), self.head_gate.data_ptr(), gated.data_ptr(), lay.heads, lay.hidden, n
            )
            flat = gated
        elif gate is not None:
            flat = fused_sigmoid_mul_bf16(flat, gate)
        return _apply(self.out, flat, residual)


class GatedDelta:
    """Gated delta recurrence: causal convolution, then one 128 x 128 state per value head."""

    SIZE, WIDTH = 128, 4  # fixed in kernels/decoder.cu

    def __init__(self, dec: "Decoder", parts: LayerParts) -> None:
        m, size = parts.mixer, self.SIZE
        self.dec = dec
        self.hv = m.in_proj_a.weight.shape[0]
        self.hk = (_width(m.in_proj_qkv) // size - self.hv) // 2
        conv = m.conv1d.weight.data
        self.channels = (2 * self.hk + self.hv) * size
        if conv.shape != (self.channels, 1, self.WIDTH) or m.conv1d.bias is not None or _width(m.in_proj_z) != self.hv * size:
            raise UnsupportedArchitecture(f"gated delta layer with convolution {tuple(conv.shape)}")
        self.ab = torch.cat([m.in_proj_a.weight.data, m.in_proj_b.weight.data]).to(dec.device, dtype=dec.dtype).contiguous()
        self.conv = conv.squeeze(1).to(dec.device, dtype=dec.dtype).contiguous()
        self.a_log, self.dt_bias, self.norm = (
            t.data.to(dec.device, dtype=torch.float32).contiguous() for t in (m.A_log, m.dt_bias, m.norm.weight)
        )
        self.qkvz = Projections(m, ("in_proj_qkv", "in_proj_z"))
        self.out = m.out_proj

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {
            "gdn_conv": ((self.channels, self.WIDTH), self.dec.dtype),
            "gdn": ((self.hv, self.SIZE, self.SIZE), torch.float32),
        }

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        self.conv_state, self.state = state["gdn_conv"], state["gdn"]

    def __call__(self, h, normed, norm, positions, ws: Workspace, residual) -> torch.Tensor:
        dec, lay, n = self.dec, self.dec.layout, ws.n
        x = fused_rmsnorm_bf16(h, norm, lay.eps) if normed is None else normed
        qkv, z = self.qkvz.split(h, x, norm, lay.eps)
        hk, hv, size = self.hk, self.hv, self.SIZE
        ab = ws("ab", n, 2 * hv, dtype=dec.dtype).data_ptr()
        q, k, v = (ws(name, n, w * size, dtype=dec.dtype).data_ptr() for name, w in (("gdn_q", hk), ("gdn_k", hk), ("gdn_v", hv)))
        beta = ws("beta", n, hv, dtype=dec.dtype).data_ptr()
        g = ws("g", n, hv, dtype=torch.float32).data_ptr()
        out = ws("gdn_out", 1, n, hv * size, dtype=dec.dtype)
        dec.kernels.gdn_ab_proj(x.data_ptr(), self.ab.data_ptr(), ab, lay.hidden, 2 * hv, n)
        dec.kernels.gdn_conv_gate(
            qkv.data_ptr(), ab, self.conv_state.data_ptr(), self.conv.data_ptr(), q, k, v,
            self.a_log.data_ptr(), self.dt_bias.data_ptr(), beta, g, hk, hv, n, _row_stride(qkv),
        )
        dec.kernels.gdn_recurrent(
            q, k, v, z.data_ptr(), g, beta, self.state.data_ptr(), self.norm.data_ptr(), lay.eps, out.data_ptr(),
            1.0 / math.sqrt(size), hk, hv, n, _row_stride(z), ws("prep", n, hk, 4, dtype=torch.float32).data_ptr(),
        )
        return _apply(self.out, out, residual)


class ShortConv:
    """Gated depthwise causal convolution."""

    def __init__(self, dec: "Decoder", parts: LayerParts) -> None:
        m = parts.mixer
        self.dec = dec
        self.into, self.out = m.in_proj, m.out_proj
        self.weight = m.conv.weight.data.squeeze(1).to(dec.device, dtype=dec.dtype).contiguous()
        bias = m.conv.bias
        self.bias = None if bias is None else bias.data.to(dec.device, dtype=dec.dtype).contiguous()

    def state_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        return {"conv": ((self.dec.layout.hidden, self.weight.shape[1] - 1), self.dec.dtype)}

    def bind(self, state: Dict[str, torch.Tensor]) -> None:
        self.state = state["conv"]

    def __call__(self, h, normed, norm, positions, ws: Workspace, residual) -> torch.Tensor:
        dec, lay = self.dec, self.dec.layout
        if normed is None and isinstance(self.into, Trellis2DLinear):
            bcx = self.into.forward_from_rmsnorm(h, norm, lay.eps)
        else:
            bcx = self.into(fused_rmsnorm_bf16(h, norm, lay.eps) if normed is None else normed)
        y = ws("conv_out", 1, ws.n, lay.hidden, dtype=dec.dtype)
        dec.kernels.short_conv(
            bcx.data_ptr(), self.state.data_ptr(), self.weight.data_ptr(), self.bias.data_ptr() if self.bias is not None else 0,
            y.data_ptr(), lay.hidden, ws.n,
        )
        return _apply(self.out, y, residual)


MIXERS = {"full_attention": Attention, "sliding_attention": Attention, "linear_attention": GatedDelta, "conv": ShortConv}


class Decoder:
    """Static-cache decoder on Water's kernels. Takes the projections out of `model`, which cannot run afterwards."""

    def __init__(
        self,
        model: nn.Module,
        text_cfg: Any,
        layer_types: Sequence[str],
        sliding_window: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.layout: DecoderLayout = read_layout(model, text_cfg, layer_types, sliding_window)
        lay = self.layout
        self.device, self.dtype, self.max_seq_len = device, dtype, int(max_seq_len)
        self.ropes = {
            kind: Rope(freq, scale, lay.mrope_section, self.max_seq_len, device) for kind, (freq, scale) in lay.inv_freq.items()
        }
        rope_dims = {r.cos.shape[1] for r in self.ropes.values()} or {lay.head_dim}
        conv_widths = {p.mixer.conv.weight.shape[-1] for p in lay.layers if p.kind == "conv"} or {2}
        if len(rope_dims) > 1 or len(conv_widths) > 1 or max(rope_dims) > lay.head_dim:
            raise UnsupportedArchitecture(f"mixed sizes: rotary {sorted(rope_dims)}, convolution {sorted(conv_widths)}")
        self.kernels = DecoderKernels(device, lay.head_dim, rope_dims.pop(), conv_widths.pop(), lay.act)
        self._processors = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 1

        self.mixers = [MIXERS[p.kind](self, p) for p in lay.layers]
        self.gate_up = [Projections(p.mlp, (lay.names.gate, lay.names.up)) for p in lay.layers]
        self.down = [getattr(p.mlp, lay.names.down) for p in lay.layers]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self._allocate_state()

        self._step_ws = Workspace(device, 1)  # fixed addresses for the decode graph
        self._positions = torch.arange(self.max_seq_len, device=device, dtype=torch.int32)
        self._masks: Dict[Tuple[int, int], torch.Tensor] = {}
        fused = sum(p.fused for p in self.gate_up), len(self.gate_up)
        print(f"[decoder] {len(self.mixers)} layers, gate and up fused in {fused[0]} of {fused[1]}", flush=True)

    # -- state ----------------------------------------------------------------------------------
    def _allocate_state(self) -> None:
        """One tensor per kind of state, holding the layers of that kind one after another."""
        users: Dict[str, List[Tuple[int, Tuple[int, ...], torch.dtype]]] = {}
        for i, mixer in enumerate(self.mixers):
            for name, (shape, dtype) in mixer.state_shapes().items():
                users.setdefault(name, []).append((i, shape, dtype))
        self._state: Dict[str, torch.Tensor] = {}
        views: List[Dict[str, torch.Tensor]] = [{} for _ in self.mixers]
        for name, rows in users.items():
            _, shape, dtype = rows[0]
            whole = torch.zeros((len(rows) * shape[0], *shape[1:]), device=self.device, dtype=dtype)
            self._state[name] = whole
            for j, (i, _, _) in enumerate(rows):
                views[i][name] = whole[j * shape[0] : (j + 1) * shape[0]]
        for mixer, state in zip(self.mixers, views):
            mixer.bind(state)

    @property
    def attention_kv(self) -> Optional[torch.Tensor]:
        """Keys and values of the full attention layers, with positions in dimension 1."""
        return self._state.get("rows")

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        """State that cannot be cut back to an earlier position."""
        return tuple(t for name, t in self._state.items() if name != "rows")

    def reset(self) -> None:
        for t in self._state.values():
            t.zero_()

    def set_positions(self, positions: Optional[torch.Tensor]) -> None:
        for rope in self.ropes.values():
            rope.set_positions(positions)

    # -- attention shapes -----------------------------------------------------------------------
    def mask(self, n: int, window: int) -> torch.Tensor:
        """Which tokens of a chunk see which: `(n, n)`, causal and at most `window` back."""
        window = window if 0 < window < n else 0
        if (n, window) not in self._masks:
            m = torch.ones((n, n), device=self.device, dtype=torch.uint8).tril_()
            self._masks[n, window] = (m.triu_(1 - window) if window else m).contiguous()
        return self._masks[n, window]

    def splits(self, blocks: int) -> int:
        """Parts of the key range per query block: the power of two that comes closest to one block per processor."""
        want = min(_MAX_SPLITS, max(1, self._processors // max(1, blocks)))
        return 1 << (want.bit_length() - 1)

    # -- forward --------------------------------------------------------------------------------
    def _mlp(self, i: int, h, normed, norm, residual) -> torch.Tensor:
        gu, down = self.gate_up[i].joined(h, normed, norm, self.layout.eps), self.down[i]
        if self.layout.act in ("silu", "swish"):
            if isinstance(down, Trellis2DLinear):
                return down.forward_silu_mul_fused(gu, residual=residual)
            return _apply(down, fused_silu_mul_bf16(gu), residual)
        _, n, width = gu.shape
        x = torch.empty((1, n, width // 2), device=self.device, dtype=self.dtype)
        self.kernels.gated_act(gu.data_ptr(), x.data_ptr(), width // 2, n)
        return _apply(down, x, residual)

    def _add_normed(self, h, x, out_norm, next_norm) -> torch.Tensor:
        """`h += norm(x)` in place; returns the norm of the new `h` for the next part."""
        out = torch.empty_like(h)
        self.kernels.residual_norms(
            h.data_ptr(), x.data_ptr(), out_norm.data_ptr(), next_norm.data_ptr(), out.data_ptr(), self.layout.hidden,
            self.layout.eps, h.shape[1],
        )
        return out

    def _forward(self, h: torch.Tensor, positions: torch.Tensor, ws: Workspace) -> torch.Tensor:
        """Normalized hidden states of `h` `(1, n, H)` at consecutive `positions` `(n,)` int32 on the GPU."""
        layers, final = self.layout.layers, self.layout.final_norm
        normed = None
        if layers[0].mixer_out_norm is not None:
            h = h.clone()  # updated in place below
        for i, layer in enumerate(layers):
            next_norm = layers[i + 1].norm if i + 1 < len(layers) else final
            if layer.mixer_out_norm is None:
                h = self.mixers[i](h, normed, layer.norm, positions, ws, h)
                h = self._mlp(i, h, None, layer.mlp_norm, h)
                normed = None
            else:
                x = self.mixers[i](h, normed, layer.norm, positions, ws, None)
                normed = self._add_normed(h, x, layer.mixer_out_norm, layer.mlp_norm)
                x = self._mlp(i, h, normed, layer.mlp_norm, None)
                normed = self._add_normed(h, x, layer.mlp_out_norm, next_norm)
        return fused_rmsnorm_bf16(h, final, self.layout.eps) if normed is None else normed

    @torch.no_grad()
    def step(self, tok_buf: torch.Tensor, pos0_i32: torch.Tensor) -> torch.Tensor:
        """Logits `(1, 1, V)` of `tok_buf` `(1, 1)` at `pos0_i32` `(1,)`. Can be captured in a CUDA graph."""
        return self.layout.lm_head(self._forward(self.layout.embed(tok_buf), pos0_i32, self._step_ws))

    def _chunks(self, embeds: torch.Tensor, pos0: int, chunk: int) -> Iterator[Tuple[int, int, torch.Tensor]]:
        """`(size, tokens done, hidden states)` after each chunk of `embeds` `(1, T, H)` appended at `pos0`."""
        total = embeds.shape[1]
        if total == 0:
            raise ValueError("prefill requires at least 1 token")
        if pos0 + total > self.max_seq_len:
            raise ValueError(f"{pos0 + total} tokens exceed the {self.max_seq_len}-token KV capacity")
        done = 0
        for n in prefill_chunks(total, min(chunk, PREFILL_CHUNK)):
            positions = self._positions[pos0 + done : pos0 + done + n]
            h = self._forward(embeds[:, done : done + n], positions, Workspace(self.device, n))
            done += n
            yield n, done, h

    @torch.no_grad()
    def prefill(
        self,
        embeds: torch.Tensor,
        pos0: int = 0,
        chunk: int = PREFILL_CHUNK,
        on_chunk: Optional[Callable[[int], bool]] = None,
    ) -> Optional[torch.Tensor]:
        """Append `embeds` `(1, T, H)` at `pos0` and return the logits `(1, V)` of the last token.

        `on_chunk(end)` runs after each whole chunk and at the end, with the caches at `end`; False stops
        and returns None. The smaller pieces of the last chunk are skipped, because callers copy the state there.
        """
        total = embeds.shape[1]
        h = embeds
        for n, done, h in self._chunks(embeds, pos0, chunk):
            if on_chunk is not None and (2 * n > chunk or done == total) and not on_chunk(pos0 + done):
                return None
        return self.layout.lm_head(h[:, -1:])[0]

    def warm_up(self) -> None:
        """Compile the kernels of every chunk size now, and not during someone's first prompts. Clears the caches."""
        n = min(2 * PREFILL_CHUNK - 1, self.max_seq_len)
        self.prefill(self.layout.embed(torch.zeros((1, n), device=self.device, dtype=torch.long)))
        self.reset()

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Logits `(B, T, V)` of whole sequences, on the kernels that serve. Overwrites the caches."""
        rows = []
        for ids in input_ids.to(self.device):
            self.reset()
            rows.append(torch.cat([self.layout.lm_head(h) for _, _, h in self._chunks(self.layout.embed(ids[None]), 0, PREFILL_CHUNK)], dim=1))
        self.reset()
        return torch.cat(rows)


__all__ = ["Decoder", "PREFILL_CHUNK", "UnsupportedArchitecture", "prefill_chunks"]

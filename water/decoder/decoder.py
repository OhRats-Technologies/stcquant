"""One decoder for every architecture made of the layers in this package.

Single steps, chunks of a prompt, drafted blocks and batches of requests run the same forward body on the same
kernels; a `Span` says which tokens they are. `block.py` captures it for steps and blocks. `residual.py` runs the
layers one after another. Where the pack allows it, the norm before a projection and the residual after it are fused
into the projection's kernels (`water/codecs/trellis2d`), for every family.

A mixer declares its state. Rows of full attention are indexed by position and can be cut back; every
other state is recurrent and is copied by `PrefixSession`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from water.decoder.attention import Attention, Rope
from water.decoder.caches import caches_of
from water.decoder.experts import ExpertMLP
from water.decoder.kernels import DecoderKernels
from water.decoder.householder import HouseholderRecurrence
from water.decoder.latent_experts import LatentExperts
from water.decoder.layout import DecoderLayout, UnsupportedArchitecture
from water.decoder.parts import GatedMLP, Overlap, Span, Workspace
from water.decoder.memory import NgramMemory
from water.decoder.recurrent import GatedDelta, ShortConv
from water.decoder.residual import PreNorm, SandwichNorm, Streams
from water.decoder.sparse import GroupIndex, index_type
from water.decoder.wide import Connection, SquaredReluMLP, WideResidual
from water.kv.flash_decode import attention_lengths
from water.kv.kv_cache import StaticKVCache
from water.planning.kv_math import BLOCK_B, RING_EXTRA, SINK, WINDOW

PREFILL_CHUNK = RING_EXTRA  # the largest chunk whose rows fit a sliding-window ring beside the window

MIXERS = {
    "full_attention": Attention, "indexed_attention": Attention, "sliding_attention": Attention, "linear_attention": GatedDelta, "conv": ShortConv,
    "householder": HouseholderRecurrence,
}
_BY_POSITION = ("rows", "index")  # state with positions in dimension 1, which can be cut back


class Decoder:
    """Static-cache decoder on Water's kernels. Takes the projections out of the modules of `layout`, which cannot run afterwards.

    `allocate` makes the caches, whose size a caller may choose once the weights are loaded.
    """

    def __init__(self, layout: DecoderLayout, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.device, self.dtype = device, dtype
        self.layout = lay = layout
        rope_dims = {2 * freq.numel() for freq, _ in lay.inv_freq.values()} or {lay.head_dim}
        conv_widths = {p.mixer.conv.weight.shape[-1] for p in lay.layers if p.kind == "conv"} or {2}
        if len(rope_dims) > 1 or len(conv_widths) > 1 or max(rope_dims) > lay.head_dim:
            raise UnsupportedArchitecture(f"mixed sizes: rotary {sorted(rope_dims)}, convolution {sorted(conv_widths)}")
        indexers = [p.mixer.indexer for p in lay.layers if getattr(p.mixer, "indexer", None) is not None]
        index = (GroupIndex.SIZE, GroupIndex.GROUP) if any(index_type(m) is GroupIndex for m in indexers) else None
        self.kernels = DecoderKernels(device, lay.head_dim, rope_dims.pop(), conv_widths.pop(), lay.act, index)
        self.side = Overlap(device)
        self.mixers = [MIXERS[p.kind](self, i, p) for i, p in enumerate(lay.layers)]
        self.mlps = [self._mlp(p.mlp) for p in lay.layers]
        self.experts = [None if p.experts is None else LatentExperts(self, p.experts) for p in lay.layers]
        self.memories = {i: NgramMemory(self, i, p.memory) for i, p in enumerate(lay.layers) if p.memory is not None}
        self._through_layers = self._order()(self)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gated = [m for m in self.mlps if hasattr(m, "gate_up")]
        print(f"[decoder] {len(self.mixers)} layers" + (f", gate and up fused in {sum(m.gate_up.fused for m in gated)} of {len(gated)}" if gated else ""), flush=True)

    def _order(self) -> Any:
        """How the residual passes through the layers."""
        final, first = self.layout.final_streams, self.layout.layers[0]
        if isinstance(final, Connection):
            return WideResidual
        return Streams if final is not None else SandwichNorm if first.mixer_out_norm is not None else PreNorm

    def _mlp(self, module: Optional[nn.Module]) -> Any:
        names, act = self.layout.names, self.layout.act
        if module is None:
            return None
        if names.gate is None:
            return SquaredReluMLP(getattr(module, names.up), getattr(module, names.down))
        if hasattr(module, "experts"):
            return ExpertMLP(module, GatedMLP(module.shared_expert, names.gate, names.up, names.down, act, self.kernels))
        return GatedMLP(module, names.gate, names.up, names.down, act, self.kernels)

    # -- state ----------------------------------------------------------------------------------
    def allocate(self, max_seq_len: int, kv: Optional[StaticKVCache] = None) -> None:
        """Make room for `max_seq_len` positions. With `kv`, attention keeps its keys and values there."""
        self.max_seq_len, self.kv = int(max_seq_len), kv
        lay = self.layout
        ropes = {kind: Rope(freq, scale, lay.mrope_section, self.max_seq_len, self.device) for kind, (freq, scale) in lay.inv_freq.items()}
        self.ropes = ropes
        self._rows = torch.arange(self.max_seq_len, device=self.device, dtype=torch.int32)
        given = caches_of(kv) if kv is not None else [None] * len(self.mixers)
        own = list(self.memories.values())
        for mixer, cache in zip(self.mixers, given):
            if isinstance(mixer, Attention):
                if cache is not None and mixer.sparse is not None:
                    raise UnsupportedArchitecture("sparse attention keeps its keys in the decoder")
                mixer.rope, mixer.cache = ropes.get(mixer.kind), cache
            if cache is None:
                own.append(mixer)
        self._allocate_state(own)

    def _allocate_state(self, mixers: Sequence[Any]) -> None:
        """One tensor per kind of state, holding the layers of that kind one after another."""
        users: Dict[str, List[Tuple[int, Tuple[int, ...], torch.dtype]]] = {}
        for i, mixer in enumerate(mixers):
            for name, (shape, dtype) in mixer.state_shapes().items():
                users.setdefault(name, []).append((i, shape, dtype))
        self._state: Dict[str, torch.Tensor] = {}
        views: List[Dict[str, torch.Tensor]] = [{} for _ in mixers]
        for name, parts in users.items():
            _, shape, dtype = parts[0]
            whole = torch.zeros((len(parts) * shape[0], *shape[1:]), device=self.device, dtype=dtype)
            self._state[name] = whole
            for j, (i, _, _) in enumerate(parts):
                views[i][name] = whole[j * shape[0] : (j + 1) * shape[0]]
        for mixer, state in zip(mixers, views):
            mixer.bind(state)

    @property
    def attention_rows(self) -> Tuple[torch.Tensor, ...]:
        """What the full attention layers keep, with positions in dimension 1."""
        return tuple(self._state[name] for name in _BY_POSITION if name in self._state)

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        """State that cannot be cut back to an earlier position."""
        return (*(t for name, t in self._state.items() if name not in _BY_POSITION), *(m.context for m in self.memories.values()))

    def allow_drafts(self, tokens: int) -> None:
        """Let recurrent layers check blocks of `tokens` tokens of which some may be rejected."""
        if self.kv is None:
            for part in (*(m for m in self.mixers if not isinstance(m, Attention)), *self.memories.values()):
                if not hasattr(part, "allow_drafts"):
                    raise UnsupportedArchitecture(f"{type(part).__name__} has no kernel that leaves rejected tokens out of its state")
                part.allow_drafts(tokens)

    def reset(self) -> None:
        for t in self._state.values():
            t.zero_()
        for m in self.memories.values():
            m.forget()
        if self.kv is not None:
            self.kv.reset()

    def set_positions(self, positions: Optional[torch.Tensor]) -> None:
        for rope in self.ropes.values():
            rope.set_positions(positions)

    # -- forward --------------------------------------------------------------------------------
    def forward(self, h: torch.Tensor, span: Span) -> torch.Tensor:
        """Normalized hidden states of the embeddings `h` `(1, n, H)`. Can be captured in a CUDA graph."""
        return self._through_layers(h, span)

    def recall(self, ids: Sequence[int]) -> Dict[int, torch.Tensor]:
        """What the n-gram memories hold for `ids`, which follow the tokens read so far."""
        return {i: m.recall(ids) for i, m in self.memories.items()}

    def advance(self, ids: Sequence[int]) -> None:
        """Count `ids` as read by the state."""
        for m in self.memories.values():
            m.advance(ids)

    def chunks(
        self, embed: Callable[[int, int], torch.Tensor], ids: Sequence[int], pos0: int, chunk: int = PREFILL_CHUNK, taps: Sequence[int] = ()
    ) -> Iterator[Tuple[int, torch.Tensor, Dict[int, torch.Tensor]]]:
        """Append the tokens `ids` at `pos0`. `embed(start, end)` gives the embeddings of a part of them.

        Yields `(tokens done, hidden states, outputs of the layers in taps)` of each chunk.
        """
        total = len(ids)
        if total == 0:
            raise ValueError("prefill requires at least 1 token")
        if pos0 + total > self.max_seq_len:
            raise ValueError(f"{pos0 + total} tokens exceed the {self.max_seq_len}-token KV capacity")
        chunk = min(chunk, PREFILL_CHUNK)
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            if self.kv is not None:
                self.kv.seq_len = pos0 + start
            # A copy, because Triton compiles again for an address that is no multiple of 16 bytes, as a slice may have.
            rows = self._rows[pos0 + start : pos0 + end].clone()
            span = Span(rows, Workspace(self.device, end - start), taps=dict.fromkeys(taps), end=pos0 + end, memory=self.recall(ids[start:end]))
            h = self.forward(embed(start, end), span)
            self.advance(ids[start:end])
            if self.kv is not None:
                self.kv.seq_len = pos0 + end
            yield end, h, span.taps

    @torch.no_grad()
    def warm_up(self) -> None:
        """Compile every attention kernel a prompt can need. Clears the caches."""
        lay = self.layout
        largest = min(PREFILL_CHUNK, self.max_seq_len)
        runs = [(n, 0) for n in attention_lengths(lay.heads, lay.kv_heads, lay.head_dim, largest)]
        index = next((m.sparse for m in self.mixers if getattr(m, "sparse", None) is not None), None)
        if index is not None:  # sparse only far from the start
            runs += [(n, self.max_seq_len - n) for n in index.warm_up_lengths(largest)]

        def read(n: int, start: int) -> None:
            for _ in self.chunks(lambda a, b: lay.embed(torch.zeros((1, b - a), device=self.device, dtype=torch.long)), [0] * n, start):
                pass

        for n, start in runs:
            self.reset()
            read(n, start)
        if self.kv is not None and self.kv.has_quantized_full:
            # A prompt that continues past packed blocks unpacks them first. The attention over them compiles
            # apart for a number of rows that is a multiple of 16.
            self.reset()
            start = SINK + WINDOW + BLOCK_B  # the first length at which a block is packed
            for n in (start, 16, 7) if start + 23 <= self.max_seq_len else ():
                read(n, self.kv.seq_len)
        self.reset()

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Logits `(B, T, V)` of whole sequences, on the kernels that serve. Overwrites the caches."""
        out, lay = [], self.layout
        for ids in input_ids.to(self.device):
            self.reset()
            out.append(torch.cat([lay.lm_head(h) for _, h, _ in self.chunks(lambda a, b: lay.embed(ids[None, a:b]), ids.tolist(), 0)], dim=1))
        self.reset()
        return torch.cat(out)


__all__ = ["Decoder", "PREFILL_CHUNK", "UnsupportedArchitecture"]

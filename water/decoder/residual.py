"""How the parts of a layer read and write what flows through the decoder: one residual, or several mixed streams."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.codecs.trellis2d.ops import fused_rmsnorm_bf16
from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import Span
from water.decoder.stream_kernels import BLOCK_TOKENS, RANK, SPLITS, STREAMS, WIDTH, run_stream_kernel

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder


class PreNorm:
    """`h += part(norm(h))`. The norm and the sum are fused into the projections of the part where the pack allows it."""

    def __init__(self, dec: "Decoder") -> None:
        self.dec = dec

    def __call__(self, h: torch.Tensor, span: Span) -> torch.Tensor:
        dec, lay = self.dec, self.dec.layout
        for i, layer in enumerate(lay.layers):
            h = dec.mixers[i](h, None, layer.norm, span, h)
            h = dec.mlps[i](h, None, layer.mlp_norm, lay.eps, h)
            if i in span.taps:
                span.taps[i] = h
        return fused_rmsnorm_bf16(h, lay.final_norm, lay.eps)


class SandwichNorm:
    """`h += out_norm(part(norm(h)))`. One kernel adds a part and computes the norm for the next one."""

    def __init__(self, dec: "Decoder") -> None:
        self.dec = dec

    def _add(self, h, x, out_norm, next_norm) -> torch.Tensor:
        lay, out = self.dec.layout, torch.empty_like(h)
        self.dec.kernels.residual_norms(
            h.data_ptr(), x.data_ptr(), out_norm.data_ptr(), next_norm.data_ptr(), out.data_ptr(), lay.hidden, lay.out_eps, lay.eps, h.shape[1],
        )
        return out

    def __call__(self, h: torch.Tensor, span: Span) -> torch.Tensor:
        dec, lay = self.dec, self.dec.layout
        h, normed = h.clone(), None  # h is updated in place
        next_norms = [layer.norm for layer in lay.layers[1:]] + [lay.final_norm]
        for i, layer in enumerate(lay.layers):
            normed = self._add(h, dec.mixers[i](h, normed, layer.norm, span, None), layer.mixer_out_norm, layer.mlp_norm)
            normed = self._add(h, dec.mlps[i](h, normed, layer.mlp_norm, lay.eps, None), layer.mlp_out_norm, next_norms[i])
            if i in span.taps:
                span.taps[i] = h.clone()
        return normed


def _int8_rows(weight: torch.Tensor, factor: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """`weight * factor` as int8 rows and one FP32 scale each."""
    w = weight.to(device).float() * factor
    scale = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
    return torch.clamp(torch.round(w / scale[:, None]), -127, 127).to(torch.int8).contiguous(), scale.contiguous()


class StreamMix:
    """Reads one input for a part out of all streams, and the weights with which its output goes back into each."""

    def __init__(self, dec: "Decoder", module: nn.Module) -> None:
        device, self.dtype, self.eps = dec.device, dec.dtype, dec.layout.eps
        down, up, inject = module.input_mix_weight_down, module.input_mix_weight_up, module.block_inject_weight
        if down.weight.shape != (RANK, STREAMS * WIDTH):
            raise UnsupportedArchitecture(f"streams mixed by a matrix of {tuple(down.weight.shape)}; the kernels take {STREAMS} of {WIDTH} and rank {RANK}")
        self.norm = (1.0 + module.hc_norm.weight.data.float()).to(device).contiguous()
        self.down, self.down_scale = _int8_rows(down.weight.data, 1.0 / STREAMS, device)
        self.up, self.up_scale = _int8_rows(up.weight.data, 1.0, device)
        self.inject = None if inject is None else inject.weight.data.to(device, self.dtype).contiguous()
        for m in (down, up):
            m.weight = nn.Parameter(torch.empty(0, device=device), requires_grad=False)
        self._sums = torch.empty((SPLITS, RANK + 16, BLOCK_TOKENS), device=device, dtype=torch.float32)
        self._counters = torch.zeros(RANK // 16 + 1, device=device, dtype=torch.int32)  # the kernel leaves zeros behind

    def read(self, streams: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """The input `(1, n, WIDTH)` of the part, and what `write` needs."""
        n = streams.shape[0]
        new = lambda *shape: torch.empty(shape, device=streams.device, dtype=self.dtype)  # noqa: E731
        normed, mixed, weights = new(n, STREAMS * WIDTH), new(1, n, WIDTH), None if self.inject is None else new(n, STREAMS)
        run_stream_kernel("hc_norm", n, streams, self.norm, normed, self.eps, n)
        if n <= BLOCK_TOKENS:
            low = new(n, RANK)
            run_stream_kernel("hc_prep", n, normed, self.down, self.down_scale, self.inject, low, weights, self._sums, self._counters, n)
            run_stream_kernel("hc_up_mixed", n, low, self.up, self.up_scale, normed, mixed, n)
            return mixed, weights
        down, up = ((q.float() * s[:, None]).to(self.dtype) for q, s in ((self.down, self.down_scale), (self.up, self.up_scale)))
        run_stream_kernel("hc_mix", n, F.linear(F.silu(F.linear(normed, down)), up), normed, mixed, n)
        if weights is not None:
            run_stream_kernel("hc_inj_proj", n, normed, self.inject, weights, n)
        return mixed, weights

    @staticmethod
    def write(streams: torch.Tensor, out: torch.Tensor, weights: torch.Tensor) -> None:
        n = streams.shape[0]
        run_stream_kernel("hc_inject_preact" if n <= BLOCK_TOKENS else "hc_inject", n, streams, out.contiguous(), weights, n)


class Streams:
    """Hyper-connections: every part reads a learned mix of several residual streams and writes to all of them."""

    def __init__(self, dec: "Decoder") -> None:
        lay = dec.layout
        if lay.hidden != WIDTH:
            raise UnsupportedArchitecture(f"streams of {lay.hidden}; the kernels take {WIDTH}")
        self.dec = dec
        self.mixes: List[Tuple[StreamMix, StreamMix]] = [
            tuple(StreamMix(dec, m) for m in (layer.mixer_streams, layer.mlp_streams)) for layer in lay.layers
        ]
        self.final = StreamMix(dec, lay.final_streams)

    def __call__(self, h: torch.Tensor, span: Span) -> torch.Tensor:
        dec, eps = self.dec, self.dec.layout.eps
        streams = h[0].repeat(1, STREAMS)
        for i, (for_mixer, for_mlp) in enumerate(self.mixes):
            if i in dec.memories:
                dec.memories[i](streams, span)
            x, weights = for_mixer.read(streams)
            if i - 1 in span.taps:  # a layer has no output of its own: what follows reads its streams mixed
                span.taps[i - 1] = x
            for_mixer.write(streams, dec.mixers[i](x, x, None, span, None), weights)
            x, weights = for_mlp.read(streams)
            for_mlp.write(streams, dec.mlps[i](x, x, None, eps, None), weights)
        x, _ = self.final.read(streams)
        if len(self.mixes) - 1 in span.taps:
            span.taps[len(self.mixes) - 1] = x
        return x

"""The wide residual: running sums that every part reads through its own mix and writes with its own gains."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from water.decoder.layout import UnsupportedArchitecture
from water.decoder.parts import Overlap, Span, apply_linear
from water.targets.cuda_load import file_kernels, launch

if TYPE_CHECKING:
    from water.decoder.decoder import Decoder

SUMS, WIDTH = 3, 3072  # fixed in kernels/wide.cu


@dataclass
class Connection:
    """How one part takes part in the residual: BF16 logits, one per sum. The readout at the end only reads."""

    read: torch.Tensor
    write: Optional[torch.Tensor] = None
    retention: Optional[torch.Tensor] = None


class SquaredReluMLP:
    """`down(relu(up(x))^2)`, with the activation clamped by a tanh."""

    def __init__(self, up, down) -> None:
        self.up, self.down = up, down

    def __call__(self, h, normed, norm, eps: float, residual) -> torch.Tensor:
        if normed is None:
            raise UnsupportedArchitecture("a squared ReLU takes a normalized input")
        x = apply_linear(self.up, normed, None)
        launch(file_kernels("wide", x.device)["clamped_relu2"], (x.numel() + 255) // 256, 256, [x, x.numel()], x.device)
        return apply_linear(self.down, x, residual)


class WideResidual:
    """One kernel writes the output of a part into the sums and reads the normalized inputs of the next one.

    Routed experts read beside the mixer of their layer and are written beside its shared expert, so a step computes
    them on a second stream while the mixer and the shared expert run.
    """

    def __init__(self, dec: "Decoder") -> None:
        lay = dec.layout
        if lay.hidden != WIDTH or lay.final_streams.read.numel() != SUMS or lay.eps != 1e-5:
            raise UnsupportedArchitecture(f"{lay.final_streams.read.numel()} sums of {lay.hidden} with epsilon {lay.eps}; the kernels take {SUMS} of {WIDTH} with 1e-5")
        self.dec, self.routed = dec, Overlap(dec.device)
        self._fns = file_kernels("wide", dec.device)

    def _step(self, sums, written: Optional[Tuple], reads: List[Tuple[Connection, torch.Tensor, torch.Tensor]], n: int) -> None:
        """Write `(connection, output, output of the experts)`, then fill the last tensor of each of `reads`."""
        connection, out, extra = written or (None, None, None)
        (c1, norm1, x1), (c2, norm2, x2) = (*reads, (None, None, None))[:2]
        write = (connection.write, connection.retention) if connection else (None, None)
        launch(
            self._fns["wide_step"], n, WIDTH // 4,
            [sums, *write, out, extra, c1.read, norm1, x1, c2 and c2.read, norm2, x2, int(connection is not None), len(reads), n, WIDTH],
            sums.device,
        )

    def __call__(self, h: torch.Tensor, span: Span) -> torch.Tensor:
        dec, lay, n = self.dec, self.dec.layout, span.n
        if span.taps:
            raise UnsupportedArchitecture("the layers of a wide residual have no outputs of their own for a drafter to read")
        new = lambda name: span.ws(name, 1, n, WIDTH, dtype=dec.dtype)  # noqa: E731
        sums = span.ws("sums", n, SUMS, WIDTH, dtype=torch.float32)
        launch(self._fns["wide_init"], WIDTH // 256, 256, [h.contiguous(), sums, n, WIDTH], h.device, rows=n)
        written = None
        for layer, mixer, mlp, experts in zip(lay.layers, dec.mixers, dec.mlps, dec.experts):
            x, routed = new("mixer_in"), None
            into_mixer = (layer.mixer_streams, layer.norm, x)
            if experts is None:
                self._step(sums, written, [into_mixer], n)
            else:
                into_experts = new("experts_in")
                self._step(sums, written, [(experts.connection, experts.norm, into_experts), into_mixer], n)
                with self.routed.fork(span):
                    routed = experts(into_experts, span)
            written = (layer.mixer_streams, mixer(x, x, None, span, None).contiguous(), None)
            if mlp is None:
                continue
            x = new("mlp_in")
            self._step(sums, written, [(layer.mlp_streams, layer.mlp_norm, x)], n)
            out = mlp(x, x, None, lay.eps, None).contiguous()
            if experts is not None:
                self.routed.join(span)
            written = (layer.mlp_streams, out, routed)
        out = new("out")
        self._step(sums, written, [(lay.final_streams, lay.final_norm, out)], n)
        return out


__all__ = ["Connection", "SquaredReluMLP", "WideResidual"]

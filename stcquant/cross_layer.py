"""Causal, pre-RoPE KV coding. CPU reference with independent stream replay."""

import struct

import torch

from .ball_codec import EnumerativeBallCodec
from .conformal import fwht_power_of_two
from .shared_ball import pack, unpack


MODES = ("uniform", "direct", "history", "cross")
# Method, trellis memory, energy cap, number of tokens and KV heads, head width.
HEADER = struct.Struct("<BBIIHH")
LENGTH = struct.Struct("<H")


def _features(previous):
    # Equalize head norms so high-energy key channels cannot drown out values.
    x = previous.double()
    norms = x.norm(dim=-1, keepdim=True)
    return (x / norms.masked_fill(norms == 0, 1)).flatten(1)


def _predict(mode, features, history, t):
    if t == 0 or mode in ("uniform", "direct"):
        return 0
    past = history[:t].flatten(1).double()
    mean = past.mean(0)
    if mode == "cross" and features is not None and t > 1:
        # Minimum-norm affine least squares on decoded prefix pairs. Centering
        # creates a null direction; use a pseudoinverse of the t by t dual Gram.
        x = features[:t]
        center = x.mean(0)
        z = x - center
        weights = torch.linalg.pinv(z @ z.T, hermitian=True) @ (z @ (features[t] - center))
        mean = mean + weights @ (past - mean)
    return mean.view_as(history[t]).float()


def _process(mode, codec, history, previous, *, source=None, packet_bytes=None, stream=None, prefix=None):
    if previous is not None and previous.shape != history.shape:
        raise ValueError("Previous decoded layer must match current KV geometry")
    features = _features(previous) if previous is not None and mode == "cross" else None
    n, _, heads, d = history.shape
    writing = source is not None
    if writing:
        stream = bytearray(HEADER.pack(MODES.index(mode), codec.nu, codec.K_max, n, heads, d))
    offset = HEADER.size
    start = 0
    if prefix is not None:
        start = n - 1
        stream.extend(prefix[HEADER.size :])
    for t in range(start, n):
        prediction = _predict(mode, features, history, t)
        if writing:
            residual = fwht_power_of_two(source[t - start].float() - prediction).reshape(-1, 2, d)
        decoded = []
        for j in range(heads):
            if writing:
                packet = pack(residual[j], codec, packet_bytes, uniform_only=mode == "uniform")
                stream.extend(LENGTH.pack(len(packet)))
                stream.extend(packet)
            else:
                (size,) = LENGTH.unpack_from(stream, offset)
                offset += LENGTH.size
                packet = stream[offset : offset + size]
                offset += size
            decoded.append(unpack(packet, table=codec))
        innovation = fwht_power_of_two(torch.stack(decoded).view(2, heads, d).float())
        # Round once to the precision actually consumed by the attention layer.
        history[t] = prediction + innovation
    if not writing and offset != len(stream):
        raise ValueError("Unexpected trailing bytes in KV layer")
    return history, bytes(stream)


def encode_layer(kv, previous, codec, *, mode, packet_bytes):
    """Return decoded BF16 KV and bytes. Shape [time, 2, heads, width], CPU.

    previous is the preceding layer's decoded KV, or None at layer zero.
    Each pair of adjacent heads of the same kind shares one byte budget.
    """
    if (
        kv.ndim != 4
        or kv.shape[1] != 2
        or kv.shape[2] % 2
        or kv.shape[3] != codec.D
        or codec.D & (codec.D - 1)
        or kv.device.type != "cpu"
        or kv.dtype != torch.bfloat16
    ):
        raise ValueError("Expected CPU BF16 KV, even head count and power-of-two head width")
    return _process(mode, codec, torch.empty_like(kv), previous, source=kv, packet_bytes=packet_bytes)


def decode_layer(stream, previous):
    """Replay a layer using only its bytes and the preceding decoded layer."""
    method, nu, k, n, heads, d = HEADER.unpack_from(stream)
    codec = EnumerativeBallCodec(d, k, nu)
    history = torch.empty(n, 2, heads, d, dtype=torch.bfloat16)
    return _process(MODES[method], codec, history, previous, stream=stream)[0]


def append_token(stream, kv, previous, *, packet_bytes):
    """Cold replay and append, keeping only one layer of decoded predictor inputs."""
    method, nu, k, n, heads, d = HEADER.unpack_from(stream)
    if kv.shape != (1, 2, heads, d):
        raise ValueError("Expected one new KV token")
    codec = EnumerativeBallCodec(d, k, nu)
    history = torch.empty(n + 1, 2, heads, d, dtype=torch.bfloat16)
    _process(MODES[method], codec, history[:n], None if previous is None else previous[:n], stream=stream)
    return _process(
        MODES[method], codec, history, previous, source=kv, packet_bytes=packet_bytes, prefix=stream
    )

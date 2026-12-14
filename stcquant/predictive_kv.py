"""Protected-basis KV cache. Affine coefficients buy independent layer access."""

import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.nn.functional as F

from .conformal import apply_transform
from .query_kv import _encode, _indices


def basis(previous, anchors, adaptive):
    """Truncated affine regression with rank selected by generalized cross-validation.

    For r retained left singular vectors, the fitted-value projector includes
    the intercept and has trace 1+r. GCV is proportional to RSS/(m-1-r)^2.
    Exclude interpolation and numerical null directions. The zero-rank model
    predicts the protected mean.
    """
    m = len(anchors)
    x = F.normalize(previous.float(), dim=-1).flatten(1)
    center = x.mean(0)
    z = x - center
    y = anchors.float().flatten(1)
    values, u = torch.linalg.eigh(z @ z.T)
    values, u = values.flip(0), u.flip(1)
    valid = values > values[0] * m * torch.finfo(values.dtype).eps
    if adaptive:
        energies = (u.T @ (y - y.mean(0))).square().sum(1)
        rss = energies.flip(0).cumsum(0).flip(0)
        ranks = torch.arange(m - 1, device=x.device)
        score = rss[:-1] / (m - 1 - ranks).square()
        rank = score.masked_fill(ranks > valid.sum(), float("inf")).argmin()
    else:
        rank = valid.sum()
    keep = torch.arange(m, device=x.device) < rank
    inverse = torch.where(keep, values.reciprocal(), 0)
    return center, ((z.T @ u) * inverse) @ u.T, rank


def coefficients(fit, previous):
    center, projection, _ = fit
    w = (F.normalize(previous.float(), dim=-1).flatten(1) - center) @ projection
    return (w - w.mean(1, keepdim=True) + 1 / w.shape[1]).half()


class PredictiveKernel:
    def __init__(self, codec):
        if codec.D != 128 or codec.nu != 4:
            raise ValueError("Expected STC2 D=128, nu=4")
        self.codec = codec
        src = Path(__file__).resolve().parents[1] / "patches/predictive_kv.cu"
        major, minor = torch.cuda.get_device_capability()
        with tempfile.TemporaryDirectory() as tmp:
            so = str(Path(tmp) / "predictive.so")
            subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    f"-arch=sm_{major}{minor}",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(src),
                    "-o",
                    so,
                ],
                check=True,
            )
            self.lib = ct.CDLL(so)
        p, i = ct.c_void_p, ct.c_int
        self.lib.rows.argtypes = [p, i, i, p, p, p]
        self.lib.attend.argtypes = [p] * 7 + [i] * 4 + [p] * 3
        self.lib.rows.restype = self.lib.attend.restype = None

    def _decode(self, data):
        flat = data.reshape(-1, 35)
        out = torch.empty((len(flat), 128), device=data.device, dtype=torch.float32)
        self.lib.rows(
            flat.data_ptr(),
            flat.stride(0),
            len(flat),
            self.codec.mags_t.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        return out.view(-1, 2, 8, 128)

    def encode(self, kv, anchors, coeff, count):
        """Return packed records and only the newly supplied token reconstructions."""
        if kv.shape[1:] != (2, 8, 128) or not kv.is_cuda or not 0 < count <= 16:
            raise ValueError("Expected Qwen3 CUDA KV and 1..16 corrections")
        pred = 0 if coeff is None else (coeff.float() @ anchors.flatten(1).float()).view_as(kv)
        x = apply_transform(kv.float() - pred)
        base = _encode(self.codec, x)
        first = self._decode(base)
        extra = _encode(self.codec, x - first)
        second = first + self._decode(extra)
        low, high = [(pred + apply_transform(v)).bfloat16() for v in (first, second)]
        # Equal-cost independent squared-error reductions: top-count is exact.
        a, b = [(kv.float() - v.float()).square().sum(-1).flatten(1) for v in (low, high)]
        idx = (a - b).topk(count, dim=1).indices
        flags = torch.zeros_like(a, dtype=torch.long).scatter_(1, idx, 1)
        bits = torch.arange(16, device=kv.device).view(8, 2).T.flatten()
        mask = (flags << bits).sum(1)
        chosen = extra.gather(1, _indices(mask, count)[..., None].expand(-1, -1, 35))
        header = torch.stack((mask, mask >> 8), 1).byte()
        record = torch.cat((header, base.flatten(1), chosen.flatten(1)), 1)
        return record, torch.where(flags.view(-1, 2, 8, 1).bool(), high, low)

    def attend(self, q, anchors, records, coeff, cos, sin):
        """Single rotated BF16 query [32,128]; keys are rotated inside CUDA."""
        n, m = len(records) + len(anchors), len(anchors)
        q = q.contiguous()
        tensors = (q, anchors, records, cos, sin, self.codec.mags_t)
        if not (
            q.is_cuda
            and all(t.device == q.device and t.is_contiguous() for t in tensors)
            and q.shape == (32, 128)
            and anchors.shape == (m, 2, 8, 128)
            and cos.shape == sin.shape == (n, 128)
            and all(t.dtype == torch.bfloat16 for t in (q, anchors, cos, sin))
            and records.dtype == torch.uint8
            and records.ndim == 2
            and n > 0
            and (records.size(1) - 2) % 35 == 0
            and 16 <= (records.size(1) - 2) // 35 <= 32
        ):
            raise ValueError("Invalid predictive attention layout")
        if coeff is not None and not (
            coeff.shape == (n - m, m)
            and coeff.dtype == torch.float16
            and coeff.is_contiguous()
            and coeff.device == q.device
        ):
            raise ValueError("Invalid coefficient layout")
        splits = (n + 31) // 32
        parts = torch.empty((32, splits, 130), device=q.device, dtype=torch.float32)
        out = torch.empty_like(q)
        self.lib.attend(
            q.data_ptr(),
            anchors.data_ptr(),
            records.data_ptr(),
            coeff.data_ptr() if coeff is not None else None,
            cos.data_ptr(),
            sin.data_ptr(),
            self.codec.mags_t.data_ptr(),
            m,
            n,
            records.size(1),
            splits,
            parts.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        return out

"""Projected AdamW with STC2 weights and no persistent dense master weights."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import torch
from torch.optim.adamw import adamw
import triton
import triton.language as tl

from .fused_attention import STCQuantTurboCodec


@triton.jit
def _decode_shapes(words, initial, hom_s, hom_t, mags, out, n, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = row < n
    j = tl.arange(0, 8)
    state = tl.load(initial + row, valid, 0).to(tl.int32)
    for i in tl.static_range(8):
        w = tl.load(words + i*n + row, valid, 0).to(tl.uint32)
        for half in tl.static_range(2):
            v = (w >> (16*half)) & 0xffff
            t = (v ^ (v >> 1)) & 0x5555
            t = (t | (t >> 1)) & 0x3333
            t = (t | (t >> 2)) & 0x0f0f
            tau = (t | (t >> 4)) & 0xff
            pair = tl.load(hom_s + state) ^ tl.load(hom_t + tau)
            state = pair & 15
            m = (v[:, None] >> (2*j[None, :])) & 3
            neg = (m ^ (pair[:, None] >> (8+j[None, :]))) & 1
            a = tl.load(mags + m)
            tl.store(out + row[:, None]*128 + i*16 + half*8 + j[None, :],
                     tl.where(neg != 0, -a, a), valid[:, None])


def shapes(codec, words, initial):
    """Decode unit-scale paths, including paths whose stored scale rounded to zero."""
    n = initial.numel()
    out = torch.empty((n, 128), device=initial.device, dtype=torch.float32)
    _decode_shapes[(triton.cdiv(n, 16),)](words, initial, codec.hom_s8_t, codec.hom_t8_t,
                                         codec.mags_t, out, n, ROWS=16)
    return out


class TrellisAdamW:
    """Optimize a flat bank of 128-coordinate blocks; call weights() afresh each step.

    WAVA proposes paths. For each block compare the incumbent, its refitted scale,
    and the proposed path in Adam's diagonal metric. This is a restricted search,
    not an exact minimization over all paths. Optional FP16 residuals accumulate
    rejected motion in parameter space, changing the center of the next projection.
    """

    def __init__(self, codec: STCQuantTurboCodec, packed, *, feedback: bool):
        if codec.D != 128 or codec.nu != 4 or codec.device.type != "cuda":
            raise ValueError("Expected CUDA STC2 with D=128 and nu=4")
        self.codec = codec
        self.words, self.scale, self.state = packed
        n = self.scale.numel()
        if self.words.shape != (8, n) or self.state.shape != (n,) or self.scale.shape != (n,):
            raise ValueError("Invalid STC2 block layout")
        self.words = self.words.contiguous()
        self.state = self.state.contiguous()
        self.m = torch.zeros((n, 128), device=codec.device)
        self.v = torch.zeros_like(self.m)
        self.steps = torch.zeros((), device=codec.device)
        self.residual = torch.zeros_like(self.m, dtype=torch.float16) if feedback else None

    def weights(self):
        unit = shapes(self.codec, self.words, self.state)
        return unit * self.scale[:, None]

    @torch.no_grad()
    def project(self, target, metric):
        """Return the fraction of blocks switching paths, as a device scalar."""
        words, _, state = self.codec.encode_rotated(target, antipodal=True)
        weighted = metric * target

        def cost(unit, scale):
            return (metric * (target - unit * scale[:, None]).square()).sum(1)

        def fit(unit):
            scale = ((weighted * unit).sum(1) / (metric * unit.square()).sum(1)).half()
            return scale, cost(unit, scale)

        old = shapes(self.codec, self.words, self.state)
        old_scale, old_cost = fit(old)
        original = cost(old, self.scale)
        refit = old_cost < original
        old_scale = torch.where(refit, old_scale, self.scale)
        new = shapes(self.codec, words, state)
        new_scale, new_cost = fit(new)
        take = new_cost < torch.where(refit, old_cost, original)
        self.words = torch.where(take[None, :], words, self.words)
        self.state = torch.where(take, state, self.state)
        self.scale = torch.where(take, new_scale, old_scale)
        if self.residual is not None:
            self.residual.copy_(target - torch.where(take[:, None], new, old) * self.scale[:, None])
        return take.float().mean()

    @torch.no_grad()
    def step(self, weights, *, lr, betas, eps, weight_decay):
        """Consume a differentiated weights() buffer as the temporary AdamW proposal."""
        beta1, beta2 = betas
        adamw([weights], [weights.grad], [self.m], [self.v], [], [self.steps],
              fused=True, amsgrad=False, beta1=beta1, beta2=beta2, lr=lr,
              eps=eps, weight_decay=weight_decay, maximize=False)
        metric = (self.v / (1 - beta2**self.steps)).sqrt().add_(eps)
        if self.residual is not None:
            weights.add_(self.residual)
        return self.project(weights, metric)


@lru_cache(None)
def _load_update(capability):
    source = Path(__file__).resolve().parents[1] / "patches" / "trellis_update.cu"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "update.so"
        subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch=sm_{capability[0]}{capability[1]}",
                        "--shared", "-Xcompiler", "-fPIC", str(source), "-o", str(binary)], check=True)
        fn = ct.CDLL(str(binary)).trellis_update
    fn.argtypes = [ct.c_bool] + [ct.c_void_p]*13 + [ct.c_int] + [ct.c_float]*7 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


class FusedTrellisAdamW:
    """One CUDA warp updates one block in place, including both trellis searches.

    Compact mode stores signed int8 first moments and residuals, plus normalized
    FP16 second moments. Each field has its own FP32 scale per 128 weights.
    The control stores FP32 moments and FP16 feedback as in TrellisAdamW.
    """

    def __init__(self, codec: STCQuantTurboCodec, packed, *, compact: bool):
        self.codec = codec
        self.compact = compact
        self.words, self.scale, self.state = (t.contiguous().clone() for t in packed)
        n = self.scale.numel()
        dev = self.words.device
        if (not self.words.is_cuda or codec.nu != 4 or codec.D != 128 or n == 0 or
                self.words.shape != (8, n) or self.scale.shape != (n,) or self.state.shape != (n,) or
                self.words.dtype != torch.int32 or self.scale.dtype != torch.float16 or
                self.state.dtype != torch.uint8 or any(t.device != dev for t in
                    (self.scale, self.state, codec.mags_t, codec.hom_s8_t, codec.hom_t8_t))):
            raise ValueError("Expected packed CUDA STC2 with D=128, nu=4 on a single device")
        self.m = torch.zeros((n, 128), device=dev, dtype=torch.int8 if compact else torch.float32)
        self.v = torch.zeros_like(self.m, dtype=torch.float16 if compact else torch.float32)
        self.residual = torch.zeros_like(self.m, dtype=torch.int8 if compact else torch.float16)
        self.scales = torch.zeros((3 if compact else 0, n), device=dev, dtype=torch.float32)
        self.steps = 0
        self._update = _load_update(torch.cuda.get_device_capability(dev))

    def weights(self):
        return shapes(self.codec, self.words, self.state) * self.scale[:, None]

    @torch.no_grad()
    def step(self, weights, *, lr, betas, eps, weight_decay):
        if any(t is None or t.shape != self.m.shape or t.device != self.m.device or
               t.dtype != torch.float32 or not t.is_contiguous() for t in (weights, weights.grad)):
            raise ValueError("Expected contiguous float32 weights and gradients")
        b1, b2 = betas
        self.steps += 1
        with torch.cuda.device(weights.device):
            switched = torch.empty_like(self.scale, dtype=torch.float32)
            args = (weights, weights.grad, self.m, self.v, self.residual, self.scales,
                    self.words, self.scale, self.state, self.codec.mags_t,
                    self.codec.hom_s8_t, self.codec.hom_t8_t, switched)
            rc = self._update(self.compact, *(t.data_ptr() for t in args), self.scale.numel(),
                              lr, b1, b2, eps, weight_decay, 1-b1**self.steps, 1-b2**self.steps,
                              torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"trellis_update failed with CUDA error {rc}")
            return switched.mean()

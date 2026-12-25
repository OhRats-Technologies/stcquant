#!/usr/bin/env python3
"""`CudaBackend` against the direct path of `get_synthesized_fn`. Needs an NVIDIA GPU.

One synthesized GEMV runs four ways on the same random pack: launched directly with torch buffers, through
`CudaBackend.launch`, through a captured `CudaBackend` graph, and once more by replaying that graph. All four
outputs must be equal bit for bit, because they are the same machine code on the same bytes.

  PYTHONPATH=. .venv-qwen4/bin/python tests/test_cuda_backend.py
"""
import ctypes
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.emit import CODEC_SPECS  # noqa: E402
from water.codecs.codegen import get_synthesized_fn, synthesize_rate_cuda  # noqa: E402
from water.targets.base import Buffer, Launch  # noqa: E402
from water.targets.cuda import CudaBackend  # noqa: E402
from water.targets.cuda_load import driver  # noqa: E402

RATE, ROWS, COLS, TOKENS = 3.5, 256, 2048, 8


def main() -> None:
    be, spec = CudaBackend(), CODEC_SPECS[RATE]
    dev, gen = be.device, torch.Generator().manual_seed(0)
    # Any bits decode to some codebook entry, so random words are a valid pack.
    host = {
        "words": torch.randint(0, 256, (ROWS * COLS * spec.bits_per_pair // 16,), generator=gen, dtype=torch.uint8),
        "codebook": torch.randn(spec.lut_size, 2, generator=gen).half(),
        "x": torch.randn(TOKENS, COLS, generator=gen).half(),
        "scale": torch.rand(ROWS, generator=gen) + 0.5,
    }
    blocks, name = ROWS // 128, f"water_dense_{spec.tag}_bf16_n8"  # four 32-row warps per block, one K split
    scalars = tuple(ctypes.c_int32(v) for v in (ROWS, COLS, TOKENS, 1))
    null = ctypes.c_uint64(0)

    tensors = {k: v.contiguous().to(dev) for k, v in host.items()}
    want = torch.zeros(TOKENS, ROWS, device=dev, dtype=torch.bfloat16)
    args = [ctypes.c_uint64(tensors[k].data_ptr()) for k in ("words", "codebook", "x")]
    args += [null, ctypes.c_uint64(want.data_ptr()), ctypes.c_uint64(tensors["scale"].data_ptr()), *scalars]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream(dev).cuda_stream
    (err,) = driver.cuLaunchKernel(get_synthesized_fn(RATE, name, dev), blocks, 1, 1, 128, 1, 1, 0, stream, ptrs, 0)
    assert err == driver.CUresult.CUDA_SUCCESS, err
    torch.cuda.synchronize(dev)
    want = want.view(torch.uint8).cpu().numpy().tobytes()
    assert any(want), "the direct launch wrote nothing"

    bufs = {}
    for key, value in host.items():
        data = value.contiguous().view(torch.uint8).numpy().tobytes()
        bufs[key] = be.alloc(len(data))
        be.write(bufs[key], data)
        assert be.read(bufs[key]) == data, f"{key}: write then read changed the bytes"
    out: Buffer = be.alloc(2 * TOKENS * ROWS)
    kernel = be.kernel(be.compile(synthesize_rate_cuda(RATE)), name)
    launch = Launch(kernel, (bufs["words"], bufs["codebook"], bufs["x"], null, out, bufs["scale"], *scalars),
                    (blocks, 1, 1), (128, 1, 1))

    def check(label: str) -> None:
        be.synchronize()
        assert be.read(out) == want, f"{label} differs from the direct launch"
        be.write(out, bytes(out.nbytes))
        print(f"[ok] {label} equals the direct launch")

    be.launch(launch)
    check("CudaBackend.launch")
    graph = be.capture([launch])
    be.write(out, bytes(out.nbytes))
    for label in ("captured graph", "second replay"):
        graph.replay()
        check(label)
    memory = be.memory()
    assert 0 < memory.free <= memory.total and not memory.unified
    print(f"[ok] {be.arch()}, {memory.free / 2**30:.1f} of {memory.total / 2**30:.1f} GiB free")


if __name__ == "__main__":
    main()

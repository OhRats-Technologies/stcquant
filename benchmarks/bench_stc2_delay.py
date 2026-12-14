"""Compare delay vs feedback GEMV on every STC2 matrix in a GGUF.

Run with PYTHONPATH=.:external/llama.cpp-stc2/gguf-py. This measures a sweep
of independent matrix-vector products, not inference or token throughput.
"""
import argparse
import ctypes as ct
from pathlib import Path
import statistics
import subprocess
import tempfile

import gguf
import numpy as np
import torch

from stcquant.fused_attention import _build_hom8_tables


def build(folder):
    src = Path(__file__).resolve().parents[1] / "patches"
    so = Path(folder) / "gemv.so"
    major, minor = torch.cuda.get_device_capability()
    subprocess.run(["nvcc", "-O3", f"-arch=sm_{major}{minor}", "--shared",
                    "-Xcompiler", "-fPIC", str(src / "stc2_delay.cu"),
                    str(src / "stc2_swar_dp4a.cu"), "-o", str(so)], check=True)
    lib = ct.CDLL(str(so))
    p, i = ct.c_void_p, ct.c_int
    lib.stc2_pack_delay.argtypes = [p, p, p, i, i, p, p]
    lib.stc2_delay_gemv.argtypes = [p]*5 + [i]*3 + [p]
    lib.launch_swar_b1_stream.argtypes = [p]*6 + [i]*3 + [p]
    lib.swar_dp4a_init.argtypes = [p, p]
    for f in (lib.stc2_pack_delay, lib.stc2_delay_gemv, lib.launch_swar_b1_stream, lib.swar_dp4a_init):
        f.restype = None
    tables = [t.to(torch.uint16) for t in _build_hom8_tables(4, torch.device("cpu"))]
    lib.swar_dp4a_init(*(t.data_ptr() for t in tables))
    return lib


def prepare(lib, tensors):
    data = np.concatenate([t.data for t in tensors], axis=0)
    rows, width = data.shape
    assert width % 36 == 0
    blocks = width // 36
    raw = torch.from_numpy(data).cuda()
    src = raw.view(torch.int32).view(rows, blocks, 9).permute(1, 2, 0)
    a, b, hdr = (t.contiguous() for t in (src[:, 1:5], src[:, 5:], src[:, 0]))
    words = torch.empty((blocks, 8, rows), device="cuda", dtype=torch.int32)
    scales = torch.empty((blocks, rows), device="cuda", dtype=torch.float16)
    bad = torch.zeros(1, device="cuda", dtype=torch.int32)
    stream = torch.cuda.current_stream().cuda_stream
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    lib.stc2_pack_delay(raw.data_ptr(), words.data_ptr(), scales.data_ptr(),
                        rows, blocks, bad.data_ptr(), stream)
    end.record()
    if bad.item():
        raise ValueError(f"{tensors[0].name}: {bad.item()} invalid blocks")
    x = torch.randint(-127, 128, (blocks, 16, 4, 2), dtype=torch.int8, device="cuda")
    xe = x.transpose(-2, -1).contiguous()
    xs = torch.rand(blocks, device="cuda")
    ref = torch.empty(rows, device="cuda")
    out = torch.empty_like(ref)

    def launch(delay, splits):
        stream = torch.cuda.current_stream().cuda_stream
        if delay:
            lib.stc2_delay_gemv(words.data_ptr(), scales.data_ptr(), xe.data_ptr(), xs.data_ptr(),
                                out.data_ptr(), rows, blocks, splits, stream)
        else:
            lib.launch_swar_b1_stream(a.data_ptr(), b.data_ptr(), hdr.data_ptr(), x.data_ptr(), xs.data_ptr(),
                                      ref.data_ptr(), rows, blocks, splits, stream)

    launch(False, 1)
    launch(True, 1)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    return launch, rows, blocks, ref, out, start.elapsed_time(end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--splits", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, required=True)
    parser.add_argument("--group-qwen3", action="store_true",
                        help="Stack Q/K/V and gate/up per layer, sharing one input per group")
    args = parser.parse_args()
    if min(*args.splits, args.repeats) < 1:
        parser.error("splits and repeats must be positive")
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        reader = gguf.GGUFReader(args.model)
        groups = {}
        for t in reader.tensors:
            if t.tensor_type != gguf.GGMLQuantizationType.STC2:
                continue
            name = t.name
            if args.group_qwen3:
                for family in (("attn_q", "attn_k", "attn_v"), ("ffn_gate", "ffn_up")):
                    for proj in family[1:]:
                        name = name.replace(f".{proj}.weight", f".{family[0]}.weight")
            groups.setdefault(name, []).append(t)
        ops = [prepare(lib, g) for g in groups.values()]
        assert ops
        count = sum(m*k for _, m, k, *_ in ops)
        print(torch.cuda.get_device_name(), len(ops), "GEMVs,", count, "blocks: unsplit bitwise parity")
        print(f"Device repacking only: {sum(op[-1] for op in ops):.3f} ms")
        for split in args.splits:
            graphs = []
            for delay in (False, True):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for launch, _, blocks, *_ in ops:
                        launch(delay, min(split, blocks))
                graph.replay()
                graphs.append(graph)
            torch.cuda.synchronize()
            for _, _, _, ref, out, _ in ops:
                torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-5)
            times = [[], []]
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for rep in range(args.repeats):
                for index in (rep % 2, 1 - rep % 2):
                    start.record()
                    graphs[index].replay()
                    stop.record()
                    stop.synchronize()
                    times[index].append(start.elapsed_time(stop))
            for name, size, samples in zip(("feedback", "delay"), (36, 34), times):
                ms = statistics.median(samples)
                print(f"splits={split} {name}: {ms:.3f} ms, {count*size/ms/1e6:.1f} GB/s packed")


if __name__ == "__main__":
    main()

"""Round-trip byte and binary next-symbol models through the same range coder.

Run with PYTHONPATH=. Feed the local WikiText-103 raw folder and a matched
trellis training JSON. The stream includes the model; its mode is out of band.
"""
import argparse
import ctypes as ct
import gzip
import json
import lzma
import math
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import torch
from torch.nn import functional as F

from benchmarks.bench_trellis_mlp import windows, trial, loss
from scripts.convert_stc2_to_gguf_blocks import stc2_tensors_to_ggml_blocks
from stcquant.fused_attention import STCQuantTurboCodec


def binary_objective(shift):
    def objective(w, examples, eye):
        x = eye[examples[:, :4].long()].flatten(1)
        hidden = F.gelu(F.linear(x, w[:1024].view(128, 1024)))
        logits = F.linear(hidden, w[1024:])
        byte = examples[:, 4:5].long()
        # A leading one distinguishes prefixes of different lengths.
        prefix = (256 + byte) >> (shift + 1)
        bits = ((byte >> shift) & 1).float()
        return F.binary_cross_entropy_with_logits(logits.gather(1, prefix), bits, reduction="sum") / len(x)
    return objective


def benchmark(src, encode, decode, repeats, model_bytes=0):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        compressed = encode(src)
        t1 = time.perf_counter()
        raw = decode(compressed)
        t2 = time.perf_counter()
        if raw != src:
            raise ValueError("Lossless round trip failed")
        times.append((t1-t0, t2-t1))
    return dict(input_bytes=len(src), total_bytes=len(compressed), model_bytes=model_bytes,
                bits_per_byte=8*len(compressed)/len(src),
                shared_model_bits_per_byte=8*(len(compressed)-model_bytes)/len(src),
                encode_MBps=len(src)/1e6/median(t[0] for t in times),
                decode_MBps=len(src)/1e6/median(t[1] for t in times), roundtrip=True)


def zstd(size):
    lib = ct.CDLL("libzstd.so")
    for f in (lib.ZSTD_compress, lib.ZSTD_decompress):
        f.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
        f.restype = ct.c_size_t
    lib.ZSTD_compress.argtypes += [ct.c_int]

    def run(src, compress):
        out = ct.create_string_buffer(2*size+1024 if compress else size)
        args = (out, len(out), src, len(src))
        n = lib.ZSTD_compress(*args, 3) if compress else lib.ZSTD_decompress(*args)
        if n > len(out):
            raise RuntimeError("zstd failed")
        return out[:n]
    return lambda src: run(src, True), lambda src: run(src, False)


def native(fn, mode, size, model=None):
    def run(src, decode):
        out = ct.create_string_buffer(size if decode else 16*size + 44800 + 16)
        n = fn(decode, mode, src, len(src), out, len(out), None if decode else model)
        if not n:
            raise RuntimeError("Range coder failed")
        return out[:n]
    return lambda src: run(src, False), lambda src: run(src, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, required=True)
    cli = parser.parse_args()
    ref = json.loads(cli.training.read_text())
    cfg = argparse.Namespace(**ref["config"])
    data = {}
    for split, digest in ref["data_sha256"].items():
        data[split], actual = windows(cli.folder, split, cfg.train_bytes if split=="train" else cfg.eval_bytes)
        assert digest == actual
    src = bytes(data["test"][:, 0].cpu().tolist() + data["test"][-1, 1:].cpu().tolist())
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"text.so"
        subprocess.run(["g++", "-O3", "-march=native", "-ffp-contract=off", "-std=c++17", "-fPIC",
                        "-shared", str(Path(__file__).with_name("bit_text_codec.cpp")), "-o", str(lib)], check=True)
        fn = ct.CDLL(str(lib)).text_codec
    fn.argtypes = [ct.c_bool, ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p]
    fn.restype = ct.c_size_t
    results = {}
    for name, pair in [
        ("gzip6", (lambda x: gzip.compress(x, compresslevel=6, mtime=0), gzip.decompress)),
        ("zstd3", zstd(len(src))),
        ("xz6", (lambda x: lzma.compress(x, preset=6), lzma.decompress)),
        ("adaptive_bits", native(fn, 0, len(src))),
    ]:
        results[name] = benchmark(src, *pair, cli.repeats)
        print(name, results[name], flush=True)
    eye = torch.eye(256, device="cuda")
    codec = STCQuantTurboCodec(device="cuda")
    objectives = [loss, binary_objective(torch.arange(7, -1, -1, device="cuda"))]
    for mode, objective in enumerate(objectives, 1):
        name = "byte_softmax" if mode == 1 else "binary_tree"
        def train(lr, seed, **kwargs):
            return trial("fused_feedback", lr, seed, cfg, data, eye, codec, objective=objective, **kwargs)
        scores = {lr: train(lr, cfg.tune_seed, test=False)["curve"][-1]["validation_nats"] for lr in cfg.rates}
        lr = min(scores, key=scores.get)
        results[name] = dict(lr=lr, validation=scores, runs=[])
        for seed in cfg.seeds:
            payload = []
            def export(words, scale, state):
                blocks = stc2_tensors_to_ggml_blocks(words, scale, state)
                payload.append(blocks[:, [0,1,2,*range(4,36)]].tobytes())
            fit = train(lr, seed, test=True, export=export)
            assert len(payload[0]) == 44800
            pair = native(fn, mode, len(src), payload[0])
            result = benchmark(src, *pair, cli.repeats, model_bytes=len(payload[0]))
            result.update(seed=seed, test_bits_per_byte=fit["test_nats"]/math.log(2))
            results[name]["runs"].append(result)
            print(name, result, flush=True)
    cpu = next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    report = dict(cpu=cpu, repeats=cli.repeats, training=ref["config"], hashes=ref["data_sha256"], results=results)
    cli.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

"""Measured bandwidth ceilings and launch shapes for the local Apple GPU."""

from __future__ import annotations

import ctypes
import json
import os
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from water.codec_emit import CODEC_SPECS
from water.metal_decoder import MetalTuning
from water.targets.base import Buffer, Launch
from water.targets.metal import MetalBackend
from water.targets.metal_synth import PREAMBLE, GemvShape, gemv_name, synthesize_decoder, synthesize_gemv

RUNS = 3
TUNE_ROUNDS = 7
_u32 = ctypes.c_uint32
_STREAM = PREAMBLE + """
kernel void stream_copy(device const uint4* a [[buffer(0)]], device uint4* b [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) { b[i] = a[i]; }
kernel void stream_read(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint4 s = 0u;
    for (uint i = lane; i < n; i += 32u) s ^= a[g * n + i];
    uint v = simd_xor(s.x ^ s.y ^ s.z ^ s.w);
    if (lane == 0u) out[g] = v;
}
"""


def gpu_seconds(be: MetalBackend, launches: Sequence[Launch], replays: int, runs: int = RUNS) -> List[float]:
    """GPU seconds per replay of `runs` timed runs, after one untimed run that warms clocks and pages."""
    graph, out = be.capture(launches), []
    for _ in range(runs + 1):
        graph.replay(replays)
        be.synchronize()
        out.append(be.last_gpu_seconds / replays)
    return out[1:]


def interleaved_seconds(be: MetalBackend, graphs: Dict[Any, Sequence[Launch]], replays: int, rounds: int) -> Dict[Any, List[float]]:
    """GPU seconds per replay of each candidate, one round-robin pass per round.

    Clocks and other load drift over seconds; going round all candidates spreads the drift evenly.
    """
    captured = {key: be.capture(launches) for key, launches in graphs.items()}
    out: Dict[Any, List[float]] = {key: [] for key in graphs}
    for r in range(rounds + 1):
        for key, graph in captured.items():
            graph.replay(replays)
            be.synchronize()
            if r:
                out[key].append(be.last_gpu_seconds / replays)
    return out


def random_buffer(be: MetalBackend, nbytes: int, seed: int = 0) -> Buffer:
    buf = be.alloc(nbytes)
    be.write(buf, np.random.default_rng(seed).bytes(nbytes))
    return buf


def measure_bandwidth(be: MetalBackend, nbytes: int) -> Dict[str, Any]:
    """STREAM-style copy (read + written bytes) and read-only GB/s over `nbytes`."""
    mod, src, dst = be.compile(_STREAM), random_buffer(be, nbytes), be.alloc(nbytes)
    group = 4096
    copy = Launch(be.kernel(mod, "stream_copy"), (src, dst), (nbytes // 16 // 256, 1, 1), (256, 1, 1))
    read = Launch(be.kernel(mod, "stream_read"), (src, dst, _u32(group)), (nbytes // 16 // group, 1, 1), (32, 1, 1))
    copy_s, read_s = gpu_seconds(be, [copy], 8), gpu_seconds(be, [read], 8)
    return {
        "bytes": nbytes,
        "copy_gbs_runs": [2 * nbytes / s / 1e9 for s in copy_s],
        "read_gbs_runs": [nbytes / s / 1e9 for s in read_s],
        "copy_gbs": 2 * nbytes / statistics.median(copy_s) / 1e9,
        "read_gbs": nbytes / statistics.median(read_s) / 1e9,
    }


def gemv_candidates(rate: float) -> Iterable[GemvShape]:
    spaces = ("constant", "threadgroup") if CODEC_SPECS[rate].codec == "trellis2d" else ("constant",)
    return (GemvShape(1 << i, space) for space in spaces for i in range(6))


def tune_gemv(be: MetalBackend, rate: float, rows: int, cols: int, layers: int) -> Tuple[GemvShape, List[dict]]:
    """Fastest launch shape for `rate` on `layers` distinct rows x cols matrices, with every trial."""
    rows, tiles = -(-rows // 32) * 32, -(-cols // 128)
    nbytes = int(rows * tiles * 128 * rate / 8)
    words = [random_buffer(be, nbytes, i) for i in range(layers)]
    lut = 4 * max(1, CODEC_SPECS[rate].lut_size)
    x, scale, y, cb = random_buffer(be, 256 * tiles), be.alloc(4 * rows), be.alloc(4 * rows), be.alloc(lut)
    graphs = {}
    for shape in gemv_candidates(rate):
        kernel = be.kernel(be.compile(synthesize_gemv(rate, shape)), gemv_name(rate, False))
        threads = 32 * shape.simdgroups
        if threads > be.kernel_limits(kernel)[1]:
            continue
        shared = lut if shape.codebook_space == "threadgroup" else 0
        graphs[shape] = [
            Launch(kernel, (w, cb, x, scale, y, _u32(rows), _u32(tiles)),
                   (-(-rows // (16 * shape.simdgroups)), 1, 1), (threads, 1, 1), shared) for w in words
        ]
    trials = []
    for shape, secs in interleaved_seconds(be, graphs, 2, TUNE_ROUNDS).items():
        runs = [layers * nbytes / t / 1e9 for t in secs]
        trials.append({**asdict(shape), "gbs": statistics.median(runs), "gbs_runs": runs})
    best = max(trials, key=lambda t: t["gbs"])
    return GemvShape(best["simdgroups"], best["codebook_space"]), trials


def tune_decoder(be: MetalBackend, config: dict, context: int) -> Tuple[Dict[str, int], Dict[str, List[dict]]]:
    """Fastest attention, head and argmax launch shapes for this model at `context` cached tokens."""
    d, n_h, n_kv = config["head_dim"], config["num_attention_heads"], config["num_key_value_heads"]
    v, hidden = config["vocab_size"], config["hidden_size"]
    last, state = be.alloc(8), be.alloc(8)
    be.write(last, np.array([context - 1, 0], np.uint32))
    q, out = be.alloc(4 * n_h * d), be.alloc(4 * max(n_h * d, v))
    caches = [be.alloc(2 * n_kv * context * d) for _ in range(16)]
    head, x = random_buffer(be, 2 * v * hidden), be.alloc(4 * hidden)
    best: Dict[str, int] = {}
    trials: Dict[str, List[dict]] = {"attention_simdgroups": [], "head_simdgroups": [], "argmax_parts": []}

    graphs: Dict[Tuple[str, int], List[Launch]] = {}

    def trial(key: str, value: int, launches: List[Launch]) -> None:
        if launches[0].group_size[0] <= be.kernel_limits(launches[0].kernel)[1]:
            graphs[(key, value)] = launches

    for n in (4, 8, 16, 32):
        mod = be.compile(synthesize_decoder(d, n))
        trial("attention_simdgroups", n, [
            Launch(be.kernel(mod, "attention"), (q, k, val, last, out, _u32(n_h // n_kv), _u32(context)),
                   (n_h, 1, 1), (32 * n, 1, 1)) for k, val in zip(caches[::2], caches[1::2])
        ])
    mod = be.compile(synthesize_decoder(d, 8))
    for n in (1, 2, 4, 8, 16, 32):
        trial("head_simdgroups", n, [Launch(be.kernel(mod, "head_bf16"), (head, x, out, _u32(v), _u32(hidden // 4)),
                                            (-(-v // (4 * n)), 1, 1), (32 * n, 1, 1))])
    for n in (16, 32, 64, 128, 256):
        part, hist = be.alloc(4 * n), be.alloc(4 * 2 * (TUNE_ROUNDS + 1) * 8 * 5)
        trial("argmax_parts", n, [
            Launch(be.kernel(mod, "argmax_part"), (out, part, _u32(v), _u32(n)), (n, 1, 1), (32, 1, 1)),
            Launch(be.kernel(mod, "argmax_advance"), (out, part, state, hist, _u32(v), _u32(n)), (1, 1, 1), (1, 1, 1)),
        ])
    for (key, value), secs in interleaved_seconds(be, graphs, 8, TUNE_ROUNDS).items():
        trials[key].append({"value": value, "ms": 1e3 * statistics.median(secs) / len(graphs[(key, value)])})
    for key, rows in trials.items():
        best[key] = min(rows, key=lambda r: r["ms"])["value"]
    return best, trials


def tuning_path(device: str) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ohrats-water"
    return base / f"metal_tuning_{device.lower().replace(' ', '_')}.json"


def save_tuning(path: Path, tuning: MetalTuning, trials: dict) -> None:
    record = {
        "gemv": {str(r): asdict(s) for r, s in tuning.gemv.items()},
        "attention_simdgroups": tuning.attention_simdgroups,
        "head_simdgroups": tuning.head_simdgroups,
        "argmax_parts": tuning.argmax_parts,
        "trials": trials,
    }
    path.write_text(json.dumps(record, indent=1))


def load_tuning(path: Path) -> MetalTuning:
    r = json.loads(path.read_text())
    return MetalTuning(
        {float(k): GemvShape(**v) for k, v in r["gemv"].items()},
        r["attention_simdgroups"], r["head_simdgroups"], r["argmax_parts"],
    )

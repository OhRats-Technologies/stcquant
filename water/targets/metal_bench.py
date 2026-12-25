"""Measured bandwidth ceilings and launch shapes for the local Apple GPU."""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import statistics
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from water.codecs.emit import CODEC_SPECS
from water.metal.decoder import MetalTuning
from water.targets.base import Buffer, Launch
from water.targets.metal import MetalBackend
from water.targets.metal_prefill_synth import TILE_ROWS, GemmShape, gemm_name, synthesize_gemm
from water.targets.metal_synth import (
    PREAMBLE,
    AttentionShape,
    GemvShape,
    attention_scratch_bytes,
    gemv_name,
    synthesize_attention,
    synthesize_decoder,
    synthesize_gemv,
)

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


def power_state() -> Dict[str, Any]:
    """Low Power Mode and battery supply lower GPU clocks, so every timing records them."""
    settings = subprocess.check_output(["pmset", "-g"], text=True)
    low = [line.split()[-1] for line in settings.splitlines() if "lowpowermode" in line]
    return {"low_power_mode": low == ["1"],
            "source": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]}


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


def attention_candidates(be: MetalBackend, head_dim: int, heads_per_kv: int) -> Iterable[AttentionShape]:
    for heads, simdgroups, keys in itertools.product((1, 2, 4, 8), (4, 8, 16, 32), (1, 2, 4, 8, 16)):
        shape = AttentionShape(heads, simdgroups, keys)
        if heads_per_kv % heads == 0 and heads <= simdgroups and attention_scratch_bytes(head_dim, shape) <= be.shared_limit():
            yield shape


def tune_decoder(be: MetalBackend, config: dict, context: int) -> Tuple[Dict[str, Any], Dict[str, List[dict]]]:
    """Fastest attention, head and argmax launch shapes for this model at `context` cached tokens."""
    d, n_h, n_kv = config["head_dim"], config["num_attention_heads"], config["num_key_value_heads"]
    v, hidden = config["vocab_size"], config["hidden_size"]
    last, state = be.alloc(8), be.alloc(8)
    be.write(last, np.array([context - 1, 0], np.uint32))
    q, out = be.alloc(4 * n_h * d), be.alloc(4 * max(n_h * d, v))
    caches = [be.alloc(2 * n_kv * context * d) for _ in range(16)]
    head, x = random_buffer(be, 2 * v * hidden), be.alloc(4 * hidden)
    best: Dict[str, Any] = {}
    trials: Dict[str, List[dict]] = {"attention": [], "head_simdgroups": [], "argmax_parts": []}

    graphs: Dict[Tuple[str, Any], List[Launch]] = {}

    def trial(key: str, value: Any, launches: List[Launch]) -> None:
        if launches[0].group_size[0] <= be.kernel_limits(launches[0].kernel)[1]:
            graphs[(key, value)] = launches

    for shape in attention_candidates(be, d, n_h // n_kv):
        kernel = be.kernel(be.compile(synthesize_attention(d, shape)), "attention")
        trial("attention", shape, [
            Launch(kernel, (q, k, val, last, out, _u32(n_h // n_kv), _u32(context)),
                   (n_h // shape.heads, 1, 1), (32 * shape.simdgroups, 1, 1)) for k, val in zip(caches[::2], caches[1::2])
        ])
    mod = be.compile(synthesize_decoder(d))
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


def tune_prefill(be: MetalBackend, rate: float, n: int, k: int, tokens: int) -> Tuple[GemmShape, List[dict]]:
    """Time every legal prefill GEMM shape on `tokens` tokens and one random N x K matrix; returns (best, trials)."""
    spec = CODEC_SPECS[rate]
    words = random_buffer(be, n * k * spec.bits_per_pair // 16)
    cb, x = random_buffer(be, 4 * max(1, spec.lut_size)), be.alloc(2 * tokens * k)
    scale, y, graphs = be.alloc(4 * n), be.alloc(4 * tokens * n), {}
    for simdgroups, rows in itertools.product((4, 8), (16, 32, 64)):
        shape = GemmShape(simdgroups, rows)
        kernel = be.kernel(be.compile(synthesize_gemm(rate, shape)), gemm_name(rate, False))
        if 32 * simdgroups <= be.kernel_limits(kernel)[1]:
            graphs[shape] = [Launch(kernel, (words, cb, x, scale, y, _u32(n), _u32(k // 128), _u32(tokens)),
                                    (-(-tokens // shape.group_tokens), -(-n // TILE_ROWS), 1), (32 * simdgroups, 1, 1))]
    secs = interleaved_seconds(be, graphs, 2, TUNE_ROUNDS)
    trials = [{"value": asdict(shape), "ms": 1e3 * statistics.median(v)} for shape, v in secs.items()]
    return GemmShape(**min(trials, key=lambda r: r["ms"])["value"]), trials


def tuning_path(device: str) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ohrats-water"
    return base / f"metal_tuning_{device.lower().replace(' ', '_')}.json"


def save_tuning(path: Path, tuning: MetalTuning, trials: dict) -> None:
    record = {
        "gemv": {str(r): asdict(s) for r, s in tuning.gemv.items()},
        "attention": asdict(tuning.attention),
        "head_simdgroups": tuning.head_simdgroups,
        "argmax_parts": tuning.argmax_parts,
        "prefill": asdict(tuning.prefill),
        "trials": trials,
    }
    path.write_text(json.dumps(record, indent=1, default=asdict))


def load_tuning(path: Path) -> MetalTuning:
    r = json.loads(path.read_text())
    return MetalTuning(
        {float(k): GemvShape(**v) for k, v in r["gemv"].items()},
        AttentionShape(**r["attention"]), r["head_simdgroups"], r["argmax_parts"], GemmShape(**r["prefill"]),
    )


def tune_model(be: MetalBackend, pack_dir: str, log: Callable[[str], None]) -> MetalTuning:
    """Measure every launch shape this pack needs, save them for this device, and return them."""
    manifest, config = (json.loads((Path(pack_dir) / n).read_text()) for n in ("trellis2d_manifest.json", "config.json"))
    inner, hidden = config["intermediate_size"], config["hidden_size"]
    counts = Counter(e["rate"] for e in manifest["quantized"].values())
    gemv, trials = {}, {}
    for rate in sorted(counts):
        gemv[rate], trials[f"gemv_{rate}"] = tune_gemv(be, rate, inner, hidden, 10)
        log(f"{rate} bpw: {gemv[rate]}")
    best, more = tune_decoder(be, config, 1024)
    best["prefill"], more["prefill"] = tune_prefill(be, counts.most_common(1)[0][0], inner, hidden, 512)
    for name in more:
        log(f"{name}: {best[name]}")
    tuning = MetalTuning(gemv, **best)
    save_tuning(tuning_path(be.arch()), tuning, {**trials, **more})
    return tuning


def saved_tuning(be: MetalBackend, pack_dir: str, log: Callable[[str], None]) -> MetalTuning:
    """The saved shapes of this device, measured first if they are missing or do not cover this pack."""
    path = tuning_path(be.arch())
    manifest = json.loads((Path(pack_dir) / "trellis2d_manifest.json").read_text())
    if path.is_file() and "prefill" in json.loads(path.read_text()):
        tuning = load_tuning(path)
        if {e["rate"] for e in manifest["quantized"].values()} <= set(tuning.gemv):
            return tuning
    log(f"measuring launch shapes for {be.arch()} (once per machine)")
    return tune_model(be, pack_dir, log)

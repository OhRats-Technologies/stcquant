"""Measured kernel fusion at load: join one launch's output stage to the next one's input stage.

Each rule looks for its producer and consumer in the launch list and rewrites every match. A rewrite is legal
only if no other launch touches the buffer that disappears. A legal rewrite is kept only if its logits stay within
the parity limits of the unfused ones and the whole decode step gets faster by more than the noise, taken as the
largest difference between two identical unfused graphs in the same rounds. Decisions are cached per model, device, kernel source and power mode.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from water.codecs.emit import CODEC_SPECS
from water.targets.base import Buffer, Launch
from water.targets.metal import MetalBackend
from water.targets.metal_bench import TUNE_ROUNDS, interleaved_seconds, power_state, tuning_path
from water.targets.metal_parity import compare_logits
from water.targets.metal_synth import GemvShape, gemv_name, rope_outputs, synthesize_gemv

if TYPE_CHECKING:
    from water.metal.decoder import MetalDecoder

_u32 = ctypes.c_uint32
REPLAYS = 2
PROBE_TOKENS = 32  # decoded by both graphs, spread evenly over the vocabulary
Launches = List[Launch]


def _buffers(launch: Launch) -> List[Buffer]:
    return [a for a in launch.args if isinstance(a, Buffer)]


def _overlap(a: Buffer, b: Buffer) -> bool:
    return a.handle is b.handle and a.offset < b.offset + b.nbytes and b.offset < a.offset + a.nbytes


def _only_users(launches: Launches, buf: Buffer, allowed: List[Launch]) -> bool:
    ids = {id(launch) for launch in allowed}
    return all(id(launch) in ids or not any(_overlap(b, buf) for b in _buffers(launch)) for launch in launches)


@dataclass(frozen=True)
class Kernels:
    """Kernel names and modules of the launches being rewritten."""

    be: MetalBackend
    names: Dict[int, str]
    modules: Dict[int, int]

    @staticmethod
    def of(be: MetalBackend) -> "Kernels":
        items = be._kernels.items()
        return Kernels(be, {fn: name for (_, name), fn in items}, {fn: module for (module, _), fn in items})


def fuse_rope_into_gemv(k: Kernels, launches: Launches) -> Optional[Launches]:
    """The q, k and v GEMVs rotate their own heads and write the cache; `rope_kv` disappears."""
    rates = {gemv_name(rate, False): rate for rate in CODEC_SPECS}
    at = [i for i, launch in enumerate(launches) if k.names[launch.kernel] == "rope_kv"]
    if not at or any(i < 3 or any(k.names[p.kernel] not in rates for p in launches[i - 3 : i]) for i in at):
        return None
    out, users = list(launches), [launches[j] for i in at for j in range(i - 3, i + 1)]
    for i in at:
        rope = launches[i]
        qkv, cos, sin, state, q_out, k_cache, v_cache, n_h, n_kv, cap, _ = rope.args
        d = 2 * rope.group_size[0]
        if d % 16 or not _only_users(launches, qkv, users):
            return None
        shape_sg = d // 16  # one threadgroup per head
        for j, (suffix, dest, heads) in enumerate((("_rope_q", (q_out, cos, sin, state), n_h.value),
                                                   ("_rope_k", (k_cache, cos, sin, state), n_kv.value),
                                                   ("_store_v", (v_cache, state), n_kv.value)), start=i - 3):
            old = launches[j]
            words, cb, x, scale, _y, rows, tiles = old.args
            if rows.value != heads * d:
                return None
            rate = rates[k.names[old.kernel]]
            space = "threadgroup" if old.shared_bytes else "constant"
            module = k.be.compile(synthesize_gemv(rate, GemvShape(shape_sg, space), rope_outputs(d)))
            kernel = k.be.kernel(module, gemv_name(rate, False) + suffix)
            if 32 * shape_sg > k.be.kernel_limits(kernel)[1]:
                return None
            out[j] = dataclasses.replace(old, kernel=kernel, args=(words, cb, x, scale, *dest, rows, tiles, cap, _u32(0)),
                                         groups=(heads, 1, 1), group_size=(32 * shape_sg, 1, 1))
    return [launch for i, launch in enumerate(out) if i not in set(at)]


def fuse_norm_into_head(k: Kernels, launches: Launches) -> Optional[Launches]:
    """`lm_head` normalizes its input while reading it; the final `rmsnorm` disappears."""
    if len(launches) < 2 or [k.names[launch.kernel] for launch in launches[-2:]] != ["rmsnorm", "head_bf16"]:
        return None
    norm, head = launches[-2:]
    x, weight, normed, _width, eps = norm.args
    table, _, logits, rows, cols4 = head.args
    if not _only_users(launches, normed, [norm, head]):
        return None
    kernel = k.be.kernel(k.modules[norm.kernel], "head_bf16_rmsnorm")
    return launches[:-2] + [dataclasses.replace(head, kernel=kernel, args=(table, x, weight, logits, rows, cols4, eps))]


RULES: Dict[str, Callable[[Kernels, Launches], Optional[Launches]]] = {
    "rope_into_gemv": fuse_rope_into_gemv,
    "norm_into_head": fuse_norm_into_head,
}


def _cache_path(dec: "MetalDecoder", power: dict) -> Path:
    h = hashlib.sha256(json.dumps([dec.pack.manifest, dec.cfg, repr(dec.tuning), power["low_power_mode"]],
                                  sort_keys=True).encode())
    here = Path(__file__).resolve()
    for source in (here, here.with_name("metal_synth.py"), here.with_name("metal_parity.py"), here.parents[1] / "codecs" / "emit.py",
                   here.parents[1] / "metal" / "decoder.py", here.parents[2] / "kernels" / "metal_host.mm"):
        h.update(source.read_bytes())
    path = tuning_path(dec.be.arch())
    return path.with_name(f"{path.stem.replace('tuning', 'fusion')}_{h.hexdigest()[:16]}.json")


def _time(be: MetalBackend, now: Launches, fused: Launches) -> Dict[str, Any]:
    secs = interleaved_seconds(be, {"a": now, "fused": fused, "b": now}, REPLAYS, TUNE_ROUNDS)
    gain = [(a + b) / 2 - f for a, b, f in zip(secs["a"], secs["b"], secs["fused"])]
    noise = max(abs(a - b) for a, b in zip(secs["a"], secs["b"]))
    return {"unfused_ms": 1e3 * statistics.median(secs["a"] + secs["b"]), "fused_ms": 1e3 * statistics.median(secs["fused"]),
            "gain_ms": 1e3 * statistics.median(gain), "noise_ms": 1e3 * noise}


def _probe_logits(dec: "MetalDecoder", launches: Launches) -> np.ndarray:
    graph, vocab = dec.be.capture(launches), dec.cfg["vocab_size"]
    rows = []
    for pos in range(PROBE_TOKENS):
        dec._set_state(pos, pos * vocab // PROBE_TOKENS)
        graph.replay()
        dec.be.synchronize()
        rows.append(np.frombuffer(dec.be.read(dec.logits), dtype=np.float32))
    return np.stack(rows)


def _measure(dec: "MetalDecoder", now: Launches, fused: Launches) -> Dict[str, Any]:
    logits = compare_logits(zip(_probe_logits(dec, now), _probe_logits(dec, fused)))
    dec._set_state(0, 0)
    timing = _time(dec.be, now, fused)
    return {"applies": True, "launches_removed": len(now) - len(fused), "logits": logits, **timing,
            "kept": logits["pass"] and timing["gain_ms"] > timing["noise_ms"]}


def select_fusions(dec: "MetalDecoder", launches: Launches) -> Tuple[Launches, dict]:
    """Apply each rule in turn, on top of those already kept. Timed at position 0, before any token is decoded."""
    power = power_state()
    path = _cache_path(dec, power)
    record = json.loads(path.read_text()) if path.is_file() else {"device": dec.be.arch(), "power": power, "rules": {}}
    cached = path.is_file()
    dec._set_state(0, 0)
    for name, rule in RULES.items():
        if cached and not record["rules"][name]["kept"]:
            continue
        fused = rule(Kernels.of(dec.be), launches)
        if not cached:
            record["rules"][name] = ({"applies": False, "kept": False} if fused is None
                                     else _measure(dec, launches, fused))
        if record["rules"][name]["kept"]:
            if fused is None:
                raise RuntimeError(f"cached fusion {name} no longer applies: delete {path}")
            launches = fused
    if not cached:
        path.write_text(json.dumps(record, indent=1))
    return launches, {**record, "cached": cached}

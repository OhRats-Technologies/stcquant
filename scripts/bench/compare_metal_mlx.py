#!/usr/bin/env python3
"""Water against one MLX model on the same GPU, in alternating rounds.

Other programs and heat change this GPU's speed over minutes, so separate runs of two models are not comparable.
Here both stay loaded and take turns within seconds, with a rest before each round. The result is the median over
rounds of the paired ratio; the fastest round of each side estimates the undisturbed time. GPU use by other programs
is sampled before the first and after the last round.

  PYTHONPATH=. python scripts/bench/compare_metal_mlx.py --pack-dir P --mlx-dir M [--mlx-bits 5] --json out.json

--mlx-bits quantizes an unquantized MLX-readable model in memory (affine, group size 64).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_metal import eval_ids  # noqa: E402

REST_SECONDS = 1.0
IDLE_SECONDS = 6.0  # the utilization counter still shows our own work for a few seconds
GROUP_SIZE = 64


def other_gpu_use() -> list:
    """Three samples of GPU use in percent, taken while this program is idle."""
    time.sleep(IDLE_SECONDS)
    out = []
    for _ in range(3):
        time.sleep(REST_SECONDS)
        text = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], text=True)
        out.append(int(re.search(r'"Device Utilization %"=(\d+)', text)[1]))
    return out


class Water:
    def __init__(self, pack_dir: str, capacity: int) -> None:
        from water.metal.decoder import MetalDecoder
        from water.targets.metal import MetalBackend
        from water.targets.metal_bench import saved_tuning

        self.dec = MetalDecoder(pack_dir, capacity, saved_tuning(MetalBackend(), pack_dir, print), fuse=False)
        self.info = {"model": os.path.basename(pack_dir.rstrip("/")), "weight_bytes_per_step": self.dec.weight_bytes_per_step,
                     "load_allocated_bytes": self.dec.be._memory()[0]}

    def decode(self, ids, pos: int, steps: int) -> float:
        start = time.perf_counter()
        self.dec.generate(ids[pos], pos, steps)
        return time.perf_counter() - start

    def first_token(self, ids) -> float:
        start = time.perf_counter()
        self.dec.prefill(ids[:-1], 0)
        self.dec.step(ids[-1], len(ids) - 1).argmax()
        return time.perf_counter() - start


class Mlx:
    def __init__(self, model_dir: str, bits: int) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm import load

        self.mx, (self.model, _) = mx, load(model_dir, lazy=True)
        if bits:
            nn.quantize(self.model, group_size=GROUP_SIZE, bits=bits)
        mx.eval(self.model.parameters())
        self.caches = {}
        params = tree_flatten(self.model.parameters())
        self.info = {"model": os.path.basename(model_dir.rstrip("/")), "quantized_in_memory_bits": bits or None,
                     "weight_bytes_per_step": sum(v.nbytes for k, v in params if "embed" not in k),
                     "stored_bytes": sum(v.nbytes for _, v in params), "mlx_version": mx.__version__}

    def _prefill(self, ids):
        """mlx-lm's own way: chunks of 2048 without logits, then the last token."""
        from mlx_lm.models.cache import make_prompt_cache

        cache, tokens = make_prompt_cache(self.model), self.mx.array(ids)[None]
        for i in range(0, len(ids) - 1, 2048):
            self.model.model(tokens[:, i:min(i + 2048, len(ids) - 1)], cache=cache)
            self.mx.eval([c.state for c in cache])
        return cache, tokens[:, -1:]

    def first_token(self, ids) -> float:
        start = time.perf_counter()
        cache, last = self._prefill(ids)
        self.mx.argmax(self.model(last, cache=cache)[:, -1], -1).item()
        return time.perf_counter() - start

    def decode(self, ids, pos: int, steps: int) -> float:
        from mlx_lm.models.cache import trim_prompt_cache

        mx = self.mx
        if pos not in self.caches:
            self.caches[pos] = self._prefill(ids[:pos + 1])[0]
        cache, y = self.caches[pos], mx.array([ids[pos]])
        start = time.perf_counter()
        for _ in range(steps):  # the pipelined greedy loop of mlx-lm
            nxt = mx.argmax(self.model(y[None], cache=cache)[:, -1], -1)
            mx.async_eval(nxt)
            y.item()
            y = nxt
        y.item()
        seconds = time.perf_counter() - start
        trim_prompt_cache(cache, steps)
        return seconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--mlx-dir", required=True)
    ap.add_argument("--mlx-bits", type=int, default=0)
    ap.add_argument("--positions", type=int, nargs="+", default=[0, 512, 4096])
    ap.add_argument("--prompts", type=int, nargs="+", default=[128, 512, 4096])
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    from water.targets.metal_bench import power_state

    longest = max(max(args.positions) + args.steps, max(args.prompts)) + 1
    text = eval_ids(args.pack_dir, 2048)
    ids = (text * (longest // len(text) + 1))[:longest]
    water, mlx = Water(args.pack_dir, longest), Mlx(args.mlx_dir, args.mlx_bits)
    record = {"device": water.dec.be.arch(), "power": power_state(), "steps": args.steps, "rounds": args.rounds,
              "water": water.info, "mlx": mlx.info, "other_gpu_use_percent_before": other_gpu_use(), "decode": [], "first_token": []}
    jobs = [("decode", p, lambda side, p=p: 1e3 * side.decode(ids, p, args.steps) / args.steps) for p in args.positions]
    jobs += [("first_token", n, lambda side, n=n: 1e3 * side.first_token(ids[:n])) for n in args.prompts]
    for kind, size, run in jobs:
        run(water), run(mlx)  # warm up
        ms = {"water": [], "mlx": []}
        for r in range(args.rounds):
            time.sleep(REST_SECONDS)
            order = (("water", water), ("mlx", mlx)) if r % 2 == 0 else (("mlx", mlx), ("water", water))
            for name, side in order:
                ms[name].append(run(side))
        ratios = [m / w for w, m in zip(ms["water"], ms["mlx"])]
        row = {"tokens": size, "water_ms": ms["water"], "mlx_ms": ms["mlx"],
               "water_best_ms": min(ms["water"]), "mlx_best_ms": min(ms["mlx"]),
               "water_speedup_median": statistics.median(ratios), "water_speedup_range": [min(ratios), max(ratios)]}
        record[kind].append(row)
        print(f"{kind:12s} {size:5d}: water {row['water_best_ms']:8.2f} ms, mlx {row['mlx_best_ms']:8.2f} ms, "
              f"water is {row['water_speedup_median']:.3f}x as fast ({min(ratios):.3f} to {max(ratios):.3f})", flush=True)
    record["power_after"], record["other_gpu_use_percent_after"] = power_state(), other_gpu_use()
    print("gpu use by other programs:", record["other_gpu_use_percent_before"], record["other_gpu_use_percent_after"])
    with open(args.json, "w") as f:
        json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()

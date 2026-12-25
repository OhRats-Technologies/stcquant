#!/usr/bin/env python3
"""Split Metal decode time by kernel: replay each kernel's share of the real launch list, interleaved with the whole.

  PYTHONPATH=. python scripts/bench/profile_metal_decode.py --pack-dir P --context 512 --json out.json

The kernel rows keep their barriers, so `sum of kernels` above `whole step` means overlap
between kernels and below it means time that appears only in the full list.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.metal.decoder import MetalDecoder  # noqa: E402
from water.targets.metal_bench import interleaved_seconds, load_tuning, power_state, tuning_path  # noqa: E402
from water.targets.metal import MetalBackend  # noqa: E402

WHOLE = "whole step"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--json")
    ap.add_argument("--fuse", action="store_true")
    args = ap.parse_args()
    dec = MetalDecoder(args.pack_dir, args.context, load_tuning(tuning_path(MetalBackend().arch())), args.fuse)
    names = {fn: name for (_, name), fn in dec.be._kernels.items()}
    whole = dec.launches
    graphs = {WHOLE: whole}
    for launch in whole:
        graphs.setdefault(names[launch.kernel].removesuffix("_res"), []).append(launch)
    dec._set_state(args.context - 1, 0)
    secs = interleaved_seconds(dec.be, graphs, 2, args.rounds)
    rows = []
    for name, launches in graphs.items():
        ms = [1e3 * s for s in secs[name]]
        gemv = name.startswith("gemv")
        nbytes = sum(launch.args[0].nbytes for launch in launches) if gemv or name == "head_bf16" else 0
        rows.append({"kernel": name, "launches": len(launches), "waits": sum(launch.wait for launch in launches),
                     "ms": statistics.median(ms), "ms_iqr": float(np.subtract(*np.percentile(ms, [75, 25]))),
                     "weight_bytes": nbytes, "gbs": nbytes / statistics.median(ms) / 1e6})
    rows.sort(key=lambda r: -r["ms"])
    for r in rows:
        print(f"{r['kernel']:22s} {r['launches']:4d} launches {r['waits']:4d} waits {r['ms']:7.3f} ms (iqr {r['ms_iqr']:.3f})"
              + (f" {r['weight_bytes'] / 1e6:7.1f} MB {r['gbs']:6.1f} GB/s" if r["weight_bytes"] else ""))
    total = sum(r["ms"] for r in rows if r["kernel"] != WHOLE)
    power = power_state()
    print(f"sum of kernels {total:.3f} ms; {power}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"device": dec.be.arch(), "context": args.context, "power": power, "kernels": rows,
                       "sum_of_kernels_ms": total}, f, indent=1)


if __name__ == "__main__":
    main()

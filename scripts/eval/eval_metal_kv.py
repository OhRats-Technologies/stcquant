#!/usr/bin/env python3
"""Logit error of the K4V2 cache of Muse Glimmer at long context, with the server's settings.

  PYTHONPATH=. python scripts/eval/eval_metal_kv.py --pack-dir PACK --ids tokens.npy --at 4096 16384 --rows 64 --out result.json

Reads the same tokens twice, with the packed cache and with the exact one, and compares the logits of the `--rows` tokens
after each length in `--at`. The reference is the exact Metal cache, which tests/test_metal_muse.py compares with the CPU.
One model is loaded at a time.
"""
import argparse
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.serve_metal import CHECK_TOKENS, PROMPT_TOKENS, RING_ROWS  # noqa: E402
from water.metal.muse import MetalMuse  # noqa: E402
from water.targets.metal_parity import compare_logits  # noqa: E402


def read(args: argparse.Namespace, ids: List[int], packed: bool) -> Dict[int, dict]:
    m = MetalMuse(args.pack_dir, max(args.at) + args.rows + CHECK_TOKENS, check_tokens=CHECK_TOKENS, prompt_tokens=PROMPT_TOKENS, ring_rows=RING_ROWS,
                  packed_cache=packed, taps=[], tuning_cache=args.tuning_cache, log=lambda line: None)
    m.be.hold()
    out, base, start = {}, 0, time.perf_counter()
    for at in sorted(args.at):
        while base < at:
            part = ids[base: min(at, base + PROMPT_TOKENS)]
            m.run(m.prompt, part, base)
            base += len(part)
            m.be.refresh()
        rows, times = [], []
        while base < at + args.rows:
            part = ids[base: base + CHECK_TOKENS]
            t = time.perf_counter()
            m.run(m.check, part, base)
            times.append(time.perf_counter() - t)
            rows += [m.softcap(m.raw_logits(m.check, i)).copy() for i in range(len(part))]
            base += len(part)
        out[at] = {"logits": rows, "check_ms": 1000 * float(np.median(times)), "packed_rows": m.sealed, "seconds": time.perf_counter() - start}
        print(f"{'packed' if packed else 'exact'} cache, {at} tokens: {out[at]['seconds']:.0f} s so far, check {out[at]['check_ms']:.0f} ms, "
              f"{m.sealed} rows packed, GPU {m.be._memory()[0] / 2**30:.2f} GiB", flush=True)
    m.be.unhold()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--ids", required=True, help="npy file of token ids of real text")
    ap.add_argument("--at", type=int, nargs="+", required=True, help="context lengths, multiples of the check batch")
    ap.add_argument("--rows", type=int, required=True, help="tokens compared after each length, a multiple of the check batch")
    ap.add_argument("--tuning-cache", default=os.path.expanduser("~/.cache/ohrats-water/metal-dev/muse_tuning.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if any(n % CHECK_TOKENS for n in [args.rows, *args.at]):
        raise SystemExit(f"--at and --rows must be multiples of {CHECK_TOKENS}")
    ids = [int(t) for t in np.load(args.ids)[: max(args.at) + args.rows]]
    if len(ids) < max(args.at) + args.rows:
        raise SystemExit("not enough tokens")
    packed = read(args, ids, True)
    gc.collect()
    exact = read(args, ids, False)
    rows = [{"tokens": at, "packed_rows": packed[at]["packed_rows"], "check_ms_packed": packed[at]["check_ms"], "check_ms_exact": exact[at]["check_ms"],
             **compare_logits(zip(exact[at]["logits"], packed[at]["logits"]))} for at in sorted(args.at)]
    with open(args.out, "w") as f:
        json.dump({"reference": "exact Metal cache", "text": "Python source of this repository", "results": rows}, f, indent=1)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

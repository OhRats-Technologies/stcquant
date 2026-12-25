#!/usr/bin/env python3
"""Check `MetalMuse` against the CPU reference of the same pack, with an exact and with a packed cache.

  PYTHONCASEOK=1 PYTHONPATH=. python water/muse_reference.py --pack-dir PACK --ids ids.npy --out ref.npz --keep 64
  PYTHONCASEOK=1 PYTHONPATH=. python scripts/test_metal_muse.py --pack-dir PACK --reference ref.npz --out result.json

Every kept position goes through a 16-token batch; the tokens between them go through prompt batches where they fit. Each
cache is filled with 5.0 first, so a row that is read before it is written shows up as a large error.

The test is the exact cache: it must meet the parity limits. Rows of `--exact-tails` measure what the lossy K4V2 format costs
and are not a test; they say `within_parity_limits` instead of `pass`. `test_metal_kv.py` and the `--long-ids` run of
`test_metal_muse_session.py` test that the packed cache is computed correctly.
"""
import argparse
import gc
import json
import os
import sys
from typing import Any, Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.metal_muse import MetalMuse  # noqa: E402
from water.targets.metal_kv_synth import SEAL  # noqa: E402
from water.targets.metal_parity import compare_logits  # noqa: E402


def measure(m: MetalMuse, ref: Any, exact_tail: int) -> Dict[str, Any]:
    """Logit error with only the last `exact_tail` tokens before a batch exact in a packed cache."""
    type(m).exact_tail = property(lambda self: exact_tail)
    for layer in m.layers:
        for buf in (layer.k_cache, layer.v_cache, *layer.packed, *layer.sinks):
            m.be.write(buf, np.full(buf.nbytes // 2, np.float16(5.0)).view(np.uint8))
    m.rewind(0)
    ids, keep, pairs, at = ref["ids"].tolist(), ref["keep"].tolist(), [], 0
    while at < len(ids):
        wanted = any(at <= k < at + m.prompt.tokens for k in keep)
        batch = m.check if wanted or len(ids) - at < m.prompt.tokens else m.prompt
        m.run(batch, ids[at:at + batch.tokens], at)
        if batch is m.check:
            pairs += [(ref["logits"][j], m.softcap(m.raw_logits(batch, k - at))) for j, k in enumerate(keep) if at <= k < at + batch.tokens]
        at += min(batch.tokens, len(ids) - at)
    m.be.synchronize()
    return {**compare_logits(pairs), "prompt_tokens": len(ids), "packed_tokens": m.sealed}


def milliseconds(m: MetalMuse, batch: Any) -> float:
    times = []
    for _ in range(5):
        batch.graph.replay()
        m.be.synchronize()
        times.append(m.be.last_gpu_seconds * 1e3)
    return float(np.median(times))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--exact-tails", type=int, nargs="*", default=[], help="also measure a packed cache with this many exact recent tokens")
    ap.add_argument("--tuning-cache", default=os.path.expanduser("~/.cache/ohrats-water/metal-dev/muse_tuning.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref, result = np.load(args.reference), {}
    for tails in ([None], args.exact_tails):
        if not tails:
            continue
        m = MetalMuse(args.pack_dir, 4096, check_tokens=16, prompt_tokens=128, ring_rows=2560, packed_cache=tails != [None], taps=[],
                      tuning_cache=args.tuning_cache, log=lambda line: print(line, flush=True))
        for tail in tails:
            if tail is not None and tail % SEAL:
                raise SystemExit(f"--exact-tails {tail}: need multiples of {SEAL}")
            name = "exact cache" if tail is None else f"packed cache, last {tail} exact"
            result[name] = {**measure(m, ref, tail or m.ring_rows), "check_16_ms": milliseconds(m, m.check), "prompt_128_ms": milliseconds(m, m.prompt),
                            "gpu_gib": m.be._memory()[0] / 2**30}
            if tail is not None:
                result[name]["within_parity_limits"] = result[name].pop("pass")
            print("test:" if tail is None else "measurement, not a test:", name, json.dumps(result[name]), flush=True)
        del m
        gc.collect()  # both models together do not fit
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    ok = result["exact cache"]["pass"]
    print("[ok] the exact cache meets the parity limits" if ok else "[FAIL] the exact cache misses the parity limits")
    sys.exit(not ok)


if __name__ == "__main__":
    main()

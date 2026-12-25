#!/usr/bin/env python3
"""Find the layer where Metal decode leaves the CPU reference, by truncating the model to N layers.

  PYTHONPATH=. python scripts/bench/scan_metal_layers.py --pack-dir P --layers 1 8 40 42 --tokens 48
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import water.codecs.cpu_reference as reference  # noqa: E402
from bench_metal import eval_ids  # noqa: E402
from water.metal.decoder import MetalDecoder  # noqa: E402
from water.targets.metal import MetalBackend  # noqa: E402
from water.targets.metal_bench import load_tuning, tuning_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--fuse", action="store_true")
    args = ap.parse_args()
    ids = eval_ids(args.pack_dir, args.tokens)
    tuning = load_tuning(tuning_path(MetalBackend().arch()))
    original = reference.PackReader.__init__
    for n in args.layers:

        def truncated(self, pack_dir, n=n):
            original(self, pack_dir)
            self.config["num_hidden_layers"] = n

        reference.PackReader.__init__ = truncated  # both the reference and the decoder read through it
        want = reference.reference_logits(args.pack_dir, ids).numpy()
        dec = MetalDecoder(args.pack_dir, len(ids), tuning, args.fuse)
        err = [float(np.linalg.norm(dec.step(t, i) - want[i]) / np.linalg.norm(want[i])) for i, t in enumerate(ids)]
        print(f"{n} layers: mean relative error {np.mean(err):.2e}, max {max(err):.2e} at token {int(np.argmax(err))}", flush=True)


if __name__ == "__main__":
    main()

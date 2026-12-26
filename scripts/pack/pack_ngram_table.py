#!/usr/bin/env python3
"""Pack the n-gram table of Qwen4, a row at a time, so that serving still fetches a row with one read.

  PYTHONPATH=. python scripts/pack/pack_ngram_table.py --source ORIGINAL --out FOLDER

`FOLDER` then goes to `--source-dir`. Files that are already there are kept, so an interrupted run continues.
"""

import argparse
import json
import os
import struct
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.row_table import pack_rows, record_bytes  # noqa: E402

ROWS = 1 << 20  # encoded at once


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(os.path.join(args.source, "model.safetensors.index.json"), encoding="utf-8") as f:
        where = {k: v for k, v in json.load(f)["weight_map"].items() if ".ngram_embedding." in k}
    os.makedirs(args.out, exist_ok=True)
    weight_map = {}
    for name, file in sorted(where.items()):
        target = f"ngram-{name.split('.')[-2]}.safetensors"
        weight_map[name] = target
        path = os.path.join(args.out, target)
        if os.path.isfile(path):
            continue
        with safe_open(os.path.join(args.source, file), "pt") as f:
            table = f.get_slice(name)
            rows, width = table.get_shape()
            size = rows * record_bytes(width)
            head = json.dumps({name: {"dtype": "U8", "shape": [rows, record_bytes(width)], "data_offsets": [0, size]}}).encode()
            head += b" " * (-len(head) % 8)
            with open(path + ".partial", "wb") as out:
                out.write(struct.pack("<Q", len(head)) + head)
                for start in range(0, rows, ROWS):
                    out.write(pack_rows(table[start : start + ROWS].to("cuda")).cpu().numpy().tobytes())
            os.replace(path + ".partial", path)
        print(f"{name}: {rows} rows of {width}, {size / 1e9:.2f} GB", flush=True)
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": weight_map}, f)


if __name__ == "__main__":
    main()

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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.row_table import RowDecoder, pack_rows, record_bytes  # noqa: E402
from water.runtime.streamed import open_checkpoint  # noqa: E402

ROWS = 1 << 20  # encoded at once


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder or Hugging Face repository")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    source = open_checkpoint(args.source)
    os.makedirs(args.out, exist_ok=True)
    weight_map, decode = {}, None
    for name in sorted(k for k in source.files if ".ngram_embedding." in k):
        target = f"ngram-{name.split('.')[-2]}.safetensors"
        weight_map[name] = target
        path = os.path.join(args.out, target)
        if os.path.isfile(path):
            continue
        table = source.read(name)
        rows, width = table.shape
        decode = decode or RowDecoder(width)
        size = rows * record_bytes(width)
        head = json.dumps({name: {"dtype": "U8", "shape": [rows, record_bytes(width)], "data_offsets": [0, size]}}).encode()
        head += b" " * (-len(head) % 8)
        lost = energy = 0.0
        with open(path + ".partial", "wb") as out:
            out.write(struct.pack("<Q", len(head)) + head)
            for start in range(0, rows, ROWS):
                part = table[start : start + ROWS].to("cuda").float()
                packed = pack_rows(part).cpu().numpy()
                out.write(packed.tobytes())
                seen = part[:: ROWS // 1024].cpu()
                lost += float((torch.from_numpy(decode(packed[:: ROWS // 1024])) - seen).pow(2).sum())
                energy += float(seen.pow(2).sum())
        os.replace(path + ".partial", path)
        print(f"{name}: {rows} rows of {width}, {size / 1e9:.2f} GB, error {lost / energy:.4f} of the energy", flush=True)
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": weight_map}, f)


if __name__ == "__main__":
    main()

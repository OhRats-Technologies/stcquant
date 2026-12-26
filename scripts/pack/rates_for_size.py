#!/usr/bin/env python3
"""Rates for a pack of a given size, from packs of the same model at other sizes.

  PYTHONPATH=. python scripts/pack/rates_for_size.py --manifests M1 M2 ... --original REPO --bytes 12400000000 \
      --embedding 4 --out RATES.json

Halving a matrix's error costs half a bit per weight wherever it starts, so the best rates of two sizes differ by one
constant for all matrices. Each manifest then says how far every matrix is from its pack's mean, up to rounding, and the
mean over the manifests takes most of the rounding out. The constant is what makes the size right.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.emit import CODEC_SPECS  # noqa: E402
from water.codecs.trellis2d.encode import FUSED  # noqa: E402
from water.runtime.streamed import open_checkpoint, outside_layers  # noqa: E402

RATES = sorted(CODEC_SPECS)


def packed_bytes(shape, rate: float) -> int:
    rows, cols = shape
    return round(-(-rows // 32) * 32 * -(-cols // 128) * 128 * rate / 8) + 4 * rows + 2 * cols


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--original", required=True, help="folder or Hugging Face repository")
    ap.add_argument("--bytes", type=int, required=True, help="of the whole pack")
    ap.add_argument("--embedding", type=float, required=True, help="rate of the token embeddings, 16 to leave them as they are")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    packs = []
    for path in args.manifests:
        with open(path, encoding="utf-8") as f:
            packs.append(json.load(f))
    source = open_checkpoint(args.original)
    names = sorted(packs[0]["quantized"])
    if any(sorted(p["quantized"]) != names for p in packs):
        raise SystemExit("the packs do not quantize the same matrices")
    shape = {n: source.entry(n)[2]["shape"] for n in names}
    count = {n: shape[n][0] * shape[n][1] for n in names}
    offset = dict.fromkeys(names, 0.0)
    for p in packs:
        rate = {n: float(p["quantized"][n]["rate"]) for n in names}
        mean = sum(rate[n] * count[n] for n in names) / sum(count.values())
        for n in names:
            offset[n] += (rate[n] - mean) / len(packs)

    embedding = outside_layers(source.files, "embed_tokens.weight")
    fixed = 0
    for name in packs[0]["passthrough"]:
        entry = source.entry(name)[2]
        whole = entry["data_offsets"][1] - entry["data_offsets"][0]
        fixed += packed_bytes(entry["shape"], args.embedding) if name == embedding and args.embedding < 16 else whole

    def at(level: float):
        rates = {n: min(RATES, key=lambda r: abs(r - level - offset[n])) for n in names}
        return rates, fixed + sum(packed_bytes(shape[n], rates[n]) for n in names)

    low, high = RATES[0] - 8.0, RATES[-1] + 8.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if at(middle)[1] <= args.bytes else (low, middle)
    rates, size = at(low)
    # Many matrices have the same offset and change together: give the rest to as many of them as fit, first layers first.
    above, together = at(high)[0], defaultdict(list)
    for n in names:
        if above[n] != rates[n]:
            together[(n.rsplit(".", 2)[0], packs[0]["quantized"][n]["rate"]) if n.endswith(FUSED) else n].append(n)
    for group in sorted(together.values(), key=lambda g: [int(p) if p.isdigit() else 0 for p in g[0].split(".")][-4:]):
        more = sum(packed_bytes(shape[n], above[n]) - packed_bytes(shape[n], rates[n]) for n in group)
        if size + more <= args.bytes:
            size += more
            rates.update({n: above[n] for n in group})
    mean = sum(rates[n] * count[n] for n in names) / sum(count.values())
    print(f"{size / 1e9:.3f} GB, {mean:.2f} bits on average, {dict(sorted(Counter(rates.values()).items()))}, {fixed / 1e9:.2f} GB not from the layers")
    if args.embedding < 16:
        rates[embedding] = args.embedding
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rates, f, indent=0)


if __name__ == "__main__":
    main()

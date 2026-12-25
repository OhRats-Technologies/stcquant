#!/usr/bin/env python3
"""Held-out quality of Water packs on Metal and of MLX quantizations, against one float32 reference.

The windows are those of `scripts/eval/eval_model_calibration.py`: 8 x 512 tokens from the second half of the WikiText test
split, 4088 scored predictions. The reference is a CPU float32 pass over the original weights, so neither runtime's
rounding is favoured. Without --reference only perplexity is reported.

  --write-reference BF16_DIR   save the reference logits (2.1 GB) to --reference
  --arm water:DIR | mlx:DIR | mlxq:BF16_DIR:BITS   the last quantizes in memory, affine with group size 64

  PYTHONPATH=. python scripts/eval/eval_metal_quality.py --tokenizer P --parquet W --reference R.npy \
      --arm water:P --json out.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WINDOWS, LENGTH, GROUP_SIZE = 8, 512, 64


def load_windows(tokenizer_dir: str, parquet: str) -> np.ndarray:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    texts = [t for t in pq.read_table(parquet)["text"].to_pylist() if len(t.strip()) > 40]
    joined = "\n\n".join(texts[len(texts) // 2:])
    ids = AutoTokenizer.from_pretrained(tokenizer_dir).encode(joined, add_special_tokens=False)
    return np.array(ids[:WINDOWS * LENGTH]).reshape(WINDOWS, LENGTH)


def water_arm(pack_dir: str):
    from water.metal.decoder import MetalDecoder
    from water.targets.metal import MetalBackend
    from water.targets.metal_bench import load_tuning, tuning_path

    dec = MetalDecoder(pack_dir, LENGTH, load_tuning(tuning_path(MetalBackend().arch())), False)
    info = {"weight_bytes_per_step": dec.weight_bytes_per_step, "stored_bytes": stored_bytes(pack_dir)}
    return info, lambda window: np.stack([dec.step(int(t), i).copy() for i, t in enumerate(window)])


def mlx_arm(model_dir: str, bits: int):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import load

    model, _ = load(model_dir, lazy=True)
    if bits < 16:
        nn.quantize(model, group_size=GROUP_SIZE, bits=bits)
    mx.eval(model.parameters())
    params = tree_flatten(model.parameters())
    info = {"weight_bytes_per_step": sum(v.nbytes for k, v in params if "embed" not in k),
            "stored_bytes": sum(v.nbytes for _, v in params), "mlx_version": mx.__version__}
    return info, lambda window: np.array(model(mx.array(window)[None])[0].astype(mx.float32))


def stored_bytes(directory: str) -> int:
    """Bytes of the tensors the manifest names, so a replaced tensor left in a linked shard is not counted."""
    from water.codecs.cpu_reference import PackReader

    pack = PackReader(directory)
    tensors = [t for name in pack.manifest["quantized"] for t in pack.packed(name).values()]
    return sum(t.numel() * t.element_size() for t in tensors) + sum(
        t.numel() * t.element_size() for t in map(pack.passthrough, pack.manifest["passthrough"]))


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def score(logits_of, windows: np.ndarray, reference) -> dict:
    rows = []
    for w, window in enumerate(windows):
        got = logits_of(window)[:-1]
        assert got.shape[0] == LENGTH - 1, got.shape
        nll, kl, top1, ref_nll = [], [], [], []
        for start in range(0, LENGTH - 1, 64):
            q, target = log_softmax(got[start:start + 64]), window[1:][start:start + 64]
            at = np.arange(len(target))
            nll.append(-q[at, target])
            if reference is not None:
                p = log_softmax(reference[w, start:start + len(target)])
                kl.append((np.exp(p) * (p - q)).sum(-1))
                top1.append(p.argmax(-1) == q.argmax(-1))
                ref_nll.append(-p[at, target])
        row = {"nll": float(np.concatenate(nll).mean())}
        if reference is not None:
            row.update(kl=float(np.concatenate(kl).mean()), top1=float(np.concatenate(top1).mean()),
                       reference_nll=float(np.concatenate(ref_nll).mean()))
        rows.append(row)
    pooled = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    pooled["ppl"] = math.exp(pooled["nll"])
    if reference is not None:
        pooled["reference_ppl"] = math.exp(pooled["reference_nll"])
        pooled["kl_standard_error"] = float(np.std([r["kl"] for r in rows], ddof=1) / math.sqrt(len(rows)))
    return {**pooled, "windows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--write-reference", metavar="BF16_DIR")
    ap.add_argument("--arm")
    ap.add_argument("--json")
    args = ap.parse_args()
    windows = load_windows(args.tokenizer, args.parquet)
    if args.write_reference:
        import torch

        from water.codecs.cpu_reference import DenseReader, model_logits

        np.save(args.reference, model_logits(DenseReader(args.write_reference), torch.from_numpy(windows), True).numpy())
    if not args.arm:
        return
    kind, _, rest = args.arm.partition(":")
    if kind == "water":
        info, logits_of = water_arm(rest)
    elif kind == "mlx":
        info, logits_of = mlx_arm(rest, 16)
    elif kind == "mlxq":
        path, _, bits = rest.rpartition(":")
        info, logits_of = mlx_arm(path, int(bits))
    else:
        raise SystemExit(f"unknown arm {args.arm}")
    reference = np.load(args.reference, mmap_mode="r") if args.reference else None
    result = {"arm": args.arm.replace(os.path.expanduser("~"), "~"), "windows_shape": [WINDOWS, LENGTH], **info,
              **score(logits_of, windows, reference)}
    print(json.dumps({k: v for k, v in result.items() if k != "windows"}), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

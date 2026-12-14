"""Exhaustive packed-SSE oracle and whole matrix round-trip benchmark."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from bench_exact_ball import enumerate_ball
from stcquant import EnumerativeBallCodec, SSTCQQuantizer
from stcquant.shared_ball import HEADER, pack
from stcquant.exact_ball import _ball_dp


def exhaustive(q):
    # Independent scale oracle: bracket the rational optimum in the sorted
    # list of all nonnegative finite binary16 values, testing both neighbors.
    grid = np.arange(0x7C00, dtype=np.uint16).view(np.float16).tolist()
    checked = tagged = 0
    for d in (4, 8):
        codec = EnumerativeBallCodec(d, 5, 4)
        paths = enumerate_ball(d, 5, 4)
        energies = ((paths**2).sum(1) - d) // 8
        costs = [int((energies <= k).sum() - 1).bit_length() for k in energies]
        widths = sorted(set(costs))
        tags = (len(widths) - 1).bit_length()
        # Row 60 from the single-vector frontier has a strict gain at 9 bits.
        # Paired with zero, the 16-bit payload favors tagged (0,9) over (8,8).
        witness = torch.randn(256, 8, generator=torch.Generator().manual_seed(42))[60, :d]
        for x in (
            torch.randn(4, d),
            torch.randn(4, d) * torch.tensor([0.0, 0.0, 1.0, 16.0])[:, None],
            torch.ones(4, d, dtype=torch.double)
            * torch.tensor([2.0**-26, 2.0**-15, 1.00048828125, 1e5])[:, None],
            torch.stack([torch.zeros_like(witness), witness]),
        ):
            errors = []
            for row in x.tolist():
                scores = []
                norm = sum(Fraction(v) ** 2 for v in row)
                for c in paths:
                    p = abs(sum(Fraction(v) * int(w) for v, w in zip(row, c)))
                    m = int(c @ c)
                    i = bisect_left(grid, 2 * p / m)
                    scores.append(
                        min(norm - p * s + m * s * s / 4 for s in map(Fraction, grid[max(0, i - 1) : i + 1]))
                    )
                errors.append({b: min(s for s, w in zip(scores, costs) if w <= b) for b in widths})
            options = []
            for alloc in product(widths, repeat=len(x)):
                bits = sum(alloc) + (0 if len(set(alloc)) == 1 else len(x) * tags)
                options.append((bits, sum(e[b] for e, b in zip(errors, alloc))))
            for extra in range((len(x) * (max(widths) + tags) + 7) // 8 + 1):
                cap = 14 + 2 * len(x) + extra
                stream = q.encode_shared(x, codec, max_bytes=cap)
                decoded = q.decode_shared(stream)
                actual = sum(
                    (Fraction(v) - Fraction(w)) ** 2
                    for v, w in zip(x.flatten().tolist(), decoded.flatten().tolist())
                )
                assert len(stream) <= cap and actual == min(e for b, e in options if b <= extra * 8)
                if d == 8 and len(x) == 2 and extra == 2:
                    assert stream[9] == 1
                checked += 1
                tagged += stream[9]
    assert 0 < tagged < checked
    return dict(budgets_checked=checked, tagged=tagged, misses=0)


def measure(q, x, cap, repeats, uniform):
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        codec = EnumerativeBallCodec(128, 234, 4)
        data = pack(x, codec, cap, uniform_only=True) if uniform else q.encode_shared(x, codec, max_bytes=cap)
        middle = perf_counter()
        decoded = q.decode_shared(data)
        end = perf_counter()
        timings.append([(middle - start) * 1000, (end - middle) * 1000, (end - start) * 1000])
    assert len(data) <= cap
    return dict(
        actual_bytes=len(data),
        bpe=len(data) * 8 / x.numel(),
        tagged=bool(data[9]),
        nmse=float((decoded - x).square().sum() / x.double().square().sum()),
        median_ms=dict(zip(("encode", "decode", "roundtrip"), map(median, zip(*timings)))),
        trials_ms=timings,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    q = SSTCQQuantizer(nu=4, device="cpu")
    report = dict(
        seed=42,
        native=_ball_dp is not None,
        threads=1,
        nu=4,
        k=234,
        oracle=exhaustive(q),
        shape=[16, 128],
        results={},
    )
    print(report["oracle"], flush=True)
    x = torch.randn(16, 128)
    cases = {"iid": x, "heterogeneous": x * torch.logspace(-1, 1, 16)[:, None]}
    if args.snapshot:
        from safetensors import safe_open

        weights = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        parts = []
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.down_proj"):
            name = f"model.layers.0.{proj}.weight"
            with safe_open(args.snapshot / weights[name], framework="pt", device="cpu") as f:
                parts.append(f.get_slice(name)[:4, :128].float())
        cases["qwen3_layer0_q_k_v_down"] = torch.cat(parts)
        report["snapshot"] = args.snapshot.name
    cap = HEADER.size + 16 * (2 + 128 // 8)
    report["max_bytes"] = cap
    for name, x in cases.items():
        results = report["results"][name] = {}
        for label in ("uniform", "shared"):
            r = results[label] = measure(q, x, cap, args.repeats, label == "uniform")
            print(name, label, r["actual_bytes"], r["bpe"], r["nmse"], r["median_ms"], flush=True)
        assert results["shared"]["nmse"] <= results["uniform"]["nmse"]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

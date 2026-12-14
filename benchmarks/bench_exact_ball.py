"""Exact constrained search vs independent enumeration and the former radial search."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from stcquant import SSTCQQuantizer, find_kmax_for_rate
from stcquant.exact_ball import _ball_dp
from stcquant.trellis import trellis_reconstruct_from_magnitudes


def enumerate_ball(d, k, nu):
    def generate(left, remaining):
        if not left:
            yield ()
            return
        for m in range(remaining + 1):
            cost = m * (m + 1) // 2
            if cost > remaining:
                break
            for tail in generate(left - 1, remaining - cost):
                yield (m, *tail)

    magnitudes = np.array(list(generate(d, k)), dtype=np.int64)
    # Independent GF(2) inverse, not a traceback from the search.
    paths = trellis_reconstruct_from_magnitudes(magnitudes, nu)
    return (paths * 2).astype(np.int64)


def radial(q, y, k):
    # Reproduce the old zero-gap settings, including the original safeguard.
    return q._encode_ball_with_sign_radial(y, k, 0.0, gap_tol=0.0, secant_eta=0.25)


def verify(d, k, nu, y):
    q = SSTCQQuantizer(nu=nu, device="cpu")
    paths = enumerate_ball(d, k, nu)
    valid = set(map(tuple, paths))
    norms = (paths**2).sum(1)
    candidate = {}
    for name in ("dot", "alignment", "radial"):
        if name == "radial":
            u, s = radial(q, y.float(), k)
        elif name == "alignment":
            u, s = q._encode_ball_with_sign_certified(y, k, tol_delta=0.0, gap_tol=0.0)
        else:
            u, s = q.encode_ball_exact(y, k, objective=name)
        if name != "radial" and _ball_dp is not None:
            with patch("stcquant.exact_ball._ball_dp", None):
                ref, polarity = q.encode_ball_exact(y, k, objective=name)
            assert torch.equal(ref, u) and torch.equal(polarity, s)
        assert all(tuple(v) in valid for v in (2 * u).tolist())
        assert s.abs().eq(1).all()
        candidate[name] = (2 * u * s[:, None]).long().numpy()
    misses = {"dot": 0, "alignment": 0}
    old = dict(misses)
    for i, row in enumerate(y.tolist()):
        # Multiply by a power of two so even near ties compare exactly.
        denom = max(v.as_integer_ratio()[1] for v in row)
        x = [int(Fraction(v) * denom) for v in row]
        dots = [abs(sum(a * int(b) for a, b in zip(x, c))) for c in paths]
        best = max(Fraction(v * v, int(n)) for v, n in zip(dots, norms))
        for name, arr in candidate.items():
            c = arr[i]
            score = sum(a * int(b) for a, b in zip(x, c))
            alignment = Fraction(score**2, int(c @ c))
            if name == "radial":
                old["dot"] += int(abs(score) != max(dots))
                old["alignment"] += int(alignment != best)
            else:
                assert score >= 0
                misses[name] += int(score != max(dots) if name == "dot" else alignment != best)
    assert not any(misses.values()), misses
    return dict(
        d=d, k=k, nu=nu, queries=len(y), paths_per_sign=len(paths), exact_misses=misses, radial_misses=old
    )


def check_frontier(y):
    q = SSTCQQuantizer(nu=4, device="cpu")
    # At d=8, 10 shape bits permit several distinct shells of equal rank width.
    paths = enumerate_ball(8, 10, 4)
    energies = ((paths**2).sum(1) - 8) // 8
    assert len(paths) > 1024
    points = q.alignment_frontier(y, shape_bits=10)
    assert all(p.shape_bits < r.shape_bits and p.alignment < r.alignment for p, r in zip(points, points[1:]))
    # In self-IP coordinates t, NMSE <= L iff (t-a)^2 <= a*(L-1+a).
    # Test intersection with the allowed bias interval on every enumerated path.
    x = [Fraction(t) for t in y.tolist()]
    norm = sum(a * a for a in x)
    choices = []
    for c, energy in zip(paths, energies):
        width = (int((energies <= energy).sum()) - 1).bit_length()
        if width <= 10:
            a = sum(v * int(w) for v, w in zip(x, c)) ** 2 / (norm * int(c @ c))
            choices.append((width, a))
    for bias in (Fraction(0), Fraction(1, 4), Fraction(1)):
        for limit in (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(2)):
            feasible = [b for b, a in choices if a and max(0, 1 - bias - a) ** 2 <= a * (limit - 1 + a)]
            got = q.minimum_shape_bits(y, shape_bits=10, max_nmse=limit, max_abs_bias=bias)
            assert got == min(feasible, default=None)
    for bits in range(11):
        cap = max(k for k in range(11) if (energies <= k).sum() <= 2**bits)
        brute = max(
            sum(a * int(b) for a, b in zip(x, c)) ** 2 / (norm * int(c @ c)) for c in paths[energies <= cap]
        )
        assert max(p.alignment for p in points if p.shape_bits <= bits) == brute
        recon = q.quantize_rotated_exact(y.double(), shape_bits=bits)
        nmse = (y.double() - recon).square().sum() / y.double().square().sum()
        assert math.isclose(float(nmse), float(1 - brute), rel_tol=1e-12, abs_tol=1e-15)
    return [dict(bits=p.shape_bits, k=p.energy, alignment=float(p.alignment)) for p in points]


def timing(fn, repeats):
    fn()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        times.append((perf_counter() - start) * 1000)
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, required=True)
    args = p.parse_args()
    if args.repeats <= 0:
        p.error("repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    y = torch.randn(256, 8)
    checks = [verify(8, 4, 4, y)]
    for d, k, nu in [(4, 12, 2), (8, 0, 4), (12, 4, 6), (8, 4, 8)]:
        batch = torch.cat((torch.zeros(1, d), torch.ones(1, d), torch.randn(12, d)))
        checks.append(verify(d, k, nu, batch))
    # Mixed exponents force arbitrary-precision integer scores.
    checks.append(verify(4, 4, 4, torch.tensor([[1.0, -1.0, 2.0**-90, 2.0**-91]], dtype=torch.float64)))
    points = check_frontier(y[60])
    print("Exhaustive checks:", checks, flush=True)
    print("Row 60 rate frontier:", points, flush=True)
    timings = []
    q = SSTCQQuantizer(nu=4, device="cpu")
    for d, k, n in [
        (8, 4, 256),
        (32, find_kmax_for_rate(32, 2.0)[0], 4),
        (128, find_kmax_for_rate(128, 2.0)[0], 1),
    ]:
        x = y if d == 8 else torch.randn(n, d)
        exact = timing(lambda: q.encode_ball_exact(x, k, objective="alignment"), args.repeats)
        approx = timing(lambda: radial(q, x, k), args.repeats)
        reference = None
        if _ball_dp is not None:
            result = q.encode_ball_exact(x, k, objective="alignment")
            with patch("stcquant.exact_ball._ball_dp", None):
                ref = q.encode_ball_exact(x, k, objective="alignment")
                assert all(torch.equal(a, b) for a, b in zip(result, ref))
                reference = timing(lambda: q.encode_ball_exact(x, k, objective="alignment"), args.repeats)
            print(f"Matched NumPy: {median(reference) / n:.4f} ms/vector")
        timings.append(dict(d=d, k=k, nu=4, batch=n, exact_ms=exact, radial_ms=approx, numpy_ms=reference))
        print(
            f"D={d}, K={k}, n={n}: exact {median(exact) / n:.4f}, radial {median(approx) / n:.4f} ms/vector"
        )
    report = dict(
        seed=42,
        native_available=_ball_dp is not None,
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=1,
        cpu=next(
            s.split(":")[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        checks=checks,
        frontier_row60=points,
        timings=timings,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

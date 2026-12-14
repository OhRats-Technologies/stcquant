"""Exact energy-constrained search on the antipodal tail-biting ball.

For fixed start, polarity, current state and triangular energy, only the
largest signed dot product can contribute to a winner. Every suffix has
the same feasibility and adds the same score to all such prefixes.
The norm on shell k is fixed: 4 ||u||² = D + 8k. Compare shells only
after enforcing closure, never by comparing prefix cosines.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal, NamedTuple

import numpy as np
import torch

from .ball_codec import EnumerativeBallCodec
from .trellis import build_trellis_tables, tail_biting_inverse_matrix

try:
    from . import _ball_dp
except ImportError:
    _ball_dp = None


class BallPoint(NamedTuple):
    """An undominated shell. Shape bits exclude the separate signed scale."""

    shape_bits: int
    energy: int
    alignment: Fraction

    def constrained_nmse(self, max_abs_bias: Fraction) -> Fraction | None:
        """Least NMSE at a relative self-IP bias cap, for a nonzero target."""
        cap = Fraction(max_abs_bias)
        if cap < 0:
            raise ValueError("Negative bias cap")
        a = self.alignment
        if 1 - a <= cap:
            return 1 - a
        if not a:
            return None
        return 1 - a + (1 - cap - a) ** 2 / a


def shape_costs(d, nu, shape_bits):
    """Exact fixed-slot rank widths for all affordable shells, including k=0.

    Double the search interval until integer cardinality proves that every
    larger ball exceeds the budget. No floating-point log or saddle-point fit.
    """
    if not isinstance(shape_bits, int) or shape_bits < 0 or d < 1:
        raise ValueError("Expected nonnegative integer shape_bits and positive dimension")
    k = 1
    while True:
        codec = EnumerativeBallCodec(d, k, nu)
        if codec.total_bits > shape_bits:
            return [(n - 1).bit_length() for n in codec.table[0] if (n - 1).bit_length() <= shape_bits]
        k *= 2


def _incoming(nu):
    """Predecessor and emission sign at each destination for m modulo four."""
    _, _, next_s, next_c = build_trellis_tables(nu)
    source = np.arange(len(next_s))
    incoming = []
    for m in range(4):
        tau = (m * (m + 1) // 2) & 1
        bit = (source & 1) ^ tau
        dest = next_s[source, bit]
        # Each magnitude acts as a permutation for the supported feedback taps.
        if not np.array_equal(np.sort(dest), source):
            raise ValueError("The magnitude transition must be invertible")
        pred = np.argsort(dest)
        sign = np.where(next_c[source, bit] == m, 1, -1)
        incoming.append((pred, sign[pred]))
    return incoming


def _integer_target(row):
    # All finite binary floats have power-of-two denominators, so their
    # largest denominator is a common denominator. It cancels in both scores.
    fractions = [v.as_integer_ratio() for v in row]
    denom = max(d for _, d in fractions)
    return [n * (denom // d) for n, d in fractions]


def _solve(target, incoming, budget, objective, costs=None):
    d = len(target)
    states = len(incoming[0][0])
    max_m = (math.isqrt(1 + 8 * budget) - 1) // 2
    bound = (2 * max_m + 1) * sum(map(abs, target))
    # Even after adding any suffix, an unreachable prefix scores below -bound.
    unreachable = -2 * bound - 1
    dtype = np.int64 if 3 * bound + 1 <= np.iinfo(np.int64).max else object
    branches = []
    for m in range(max_m + 1):
        pred, sign = incoming[m % 4]
        branches.append((m * (m + 1) // 2, pred, sign.astype(dtype) * (2 * m + 1)))

    def solve_rows(starts, polarities, limit, trace=None):
        # Axes: signed start, current state, exact energy. The second pass
        # recomputes just the winning signed start, saving a factor 2*S in trace.
        dp = np.full((len(starts), states, limit + 1), unreachable, dtype=dtype)
        dp[np.arange(len(starts)), starts, 0] = 0
        nxt = np.empty_like(dp)
        for i, value in enumerate(target):
            q = (polarities * value)[:, None, None]
            for m, (energy, pred, emitted) in enumerate(branches):
                if energy > limit:
                    break
                dest = nxt[:, :, energy:]
                candidate = dp[:, pred, : limit + 1 - energy] + q * emitted[None, :, None]
                # m=0 covers the whole table and initializes every destination.
                if m == 0:
                    dest[:] = candidate
                else:
                    if trace is not None:
                        trace[i, :, energy:][candidate[0] > dest[0]] = m
                    np.maximum(dest, candidate, out=dest)
            dp, nxt = nxt, dp
        return dp[np.arange(len(starts)), starts]

    starts = np.tile(np.arange(states), 2)
    signs = np.repeat(np.array([1, -1], dtype=dtype), states)
    native = _ball_dp is not None and dtype is np.int64
    if native:
        edges = np.concatenate([2 * pred + (sign < 0) for pred, sign in incoming]).tolist()
        raw_scores = _ball_dp.run(target, edges, budget, 0, -1, 1)
        closed = np.frombuffer(raw_scores, dtype=np.int64).reshape(2 * states, budget + 1)
    else:
        closed = solve_rows(starts, signs, budget)
    if objective == "scores":
        return closed.max(axis=0)
    # A score is sum_i target_i * (2*u_i), with the polarity included.
    # Compare exact rational scores by cross multiplication in Python integers.
    best_num, best_den = -1, 1
    points = []
    target_sq = sum(v * v for v in target)
    for k, raw in enumerate(closed.max(axis=0)):
        if objective == "shell" and k != budget:
            continue
        score = int(raw)
        if score < 0:  # unreachable shell: both antipodes were considered
            continue
        num, den = (score, 1) if objective == "dot" else (score**2, d + 8 * k)
        if num * best_den > best_num * den:
            best_num, best_den = num, den
            winner = int(closed[:, k].argmax())
            shell = k
            if costs is not None:
                # A larger shell can improve alignment for the same rank width.
                if points and points[-1].shape_bits == costs[k]:
                    points.pop()
                alignment = Fraction(num, den * target_sq) if target_sq else Fraction(0)
                points.append(BallPoint(costs[k], k, alignment))

    if objective == "shell" and best_num < 0:
        raise ValueError("Unreachable shell")
    if costs is not None:
        return points

    if native:
        sign = int(signs[winner])
        path = [0.0] * d

        def recover(lo, hi, start, end, energy):
            # For a zero-energy interval every magnitude is forced. Otherwise
            # split at the ancestor actually chosen by the forward recurrence.
            if energy == 0 or hi - lo == 1:
                m = (math.isqrt(1 + 8 * energy) - 1) // 2
                cost, pred, emitted = branches[m]
                score = 0
                for i in reversed(range(lo, hi)):
                    value = int(emitted[end])
                    path[i] = value / 2
                    score += sign * target[i] * value
                    end = int(pred[end])
                if end != start or cost != energy:
                    raise RuntimeError("Invalid constrained leaf")
                return score
            score, state, left = _ball_dp.run(target[lo:hi], edges, energy, start, end, sign)
            mid = (lo + hi) // 2
            actual = recover(lo, mid, start, state, left) + recover(mid, hi, state, end, energy - left)
            if actual != score:
                raise RuntimeError("Constrained midpoint score mismatch")
            return score

        start = int(starts[winner])
        del raw_scores
        expected = int(closed[winner, shell])
        del closed
        if recover(0, d, start, start, shell) != expected:
            raise RuntimeError("Constrained traceback score mismatch")
        return path, sign

    trace = np.zeros((d, states, shell + 1), dtype=np.min_scalar_type(max_m))
    result = solve_rows(starts[winner : winner + 1], signs[winner : winner + 1], shell, trace)
    if result[0, shell] != closed[winner, shell]:
        raise RuntimeError("Constrained traceback score mismatch")
    state = starts[winner]
    path = [0.0] * d
    for i in reversed(range(d)):
        m = int(trace[i, state, shell])
        energy, pred, emitted = branches[m]
        path[i] = int(emitted[state]) / 2
        state = pred[state]
        shell -= energy
    if state != starts[winner] or shell != 0:
        raise RuntimeError("Constrained traceback did not close at the selected energy")
    return path, int(signs[winner])


def alignment_frontier(y: torch.Tensor, nu: int, shape_bits: int) -> list[BallPoint]:
    """All strictly improving squared cosines for a single vector and rank budget.

    Alignment is defined as zero for a zero target. A point with alignment a
    has minimum relative squared error 1-a for nonzero targets and real scales.
    """
    if y.ndim != 1 or not y.is_floating_point() or not torch.isfinite(y).all():
        raise ValueError("Expected a single finite floating point vector")
    costs = shape_costs(y.numel(), nu, shape_bits)
    return _solve(_integer_target(y.tolist()), _incoming(nu), len(costs) - 1, "alignment", costs)


@torch.no_grad()
def exact_ball(
    y: torch.Tensor, nu: int, K_max: int, *, objective: Literal["alignment", "dot"]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (base TB path, antipodal sign) maximizing alignment or signed dot.

    Alignment means (y dot u)^2 / ||u||². Positive polarity wins exact sign
    ties within a shell. CPU reference, O(D S² (K+1) (1+sqrt(K))) operations,
    Native int64 workspace O(S(K+1)+D), S=2^nu, K=K_max. The NumPy fallback
    (including arbitrary precision) uses O((S² + D S)(K+1)) score/trace cells.
    """
    if objective not in ("alignment", "dot"):
        raise ValueError("objective must be 'alignment' or 'dot'")
    if y.ndim != 2 or not y.is_floating_point() or y.shape[1] == 0:
        raise ValueError("Expected a floating point matrix with positive width")
    if not isinstance(K_max, int) or K_max < 0:
        raise ValueError("K_max must be a nonnegative integer")
    tail_biting_inverse_matrix(nu, y.shape[1])
    incoming = _incoming(nu)
    rows = y.detach().cpu()
    if not torch.isfinite(rows).all():
        raise ValueError("Exact search requires finite coordinates")
    paths, signs = [], []
    for row in rows:
        path, sign = _solve(_integer_target(row.tolist()), incoming, K_max, objective)
        paths.append(path)
        signs.append(sign)
    dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
    return (
        torch.tensor(paths, dtype=dtype, device=y.device).reshape(y.shape),
        torch.tensor(signs, dtype=torch.int8, device=y.device),
    )

"""Validation-only stopping and budget reallocation for packed next-byte MLPs.

Each arm starts at the same warm checkpoint. Charge every matrix multiply in
Fisher scoring, validation, rejected proposals and training. Time nonmatrix
work as well. Score on independent test streams only after selecting weights.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import pyarrow.parquet as pq
import torch

from benchmarks.bench_recursive_calibration import (
    FISHER_MAC,
    TRAIN_MAC,
    byte_loss,
    importance,
    initial,
    matrices,
    measure,
    state_bytes,
    successor,
    train,
)
from benchmarks.bench_trellis_mlp import OPTIONS, windows
from stcquant.trellis_optimizer import FusedTrellisAdamW, STCQuantTurboCodec


def width(opt):
    return opt.scale.numel() // 10


def packed(opt):
    return opt.words, opt.scale, opt.state


def forward_macs(h):
    return (1024 + 256) * h


@torch.no_grad()
def predictive_scores(w, contexts, eye, batch):
    """Single-feature least-squares gain for predicting a disjoint future state.

    Each row of contexts is a sliding window of four bytes. Shift by four so
    the target cannot be recovered by copying overlapping input bytes.
    """
    up, _ = matrices(w)
    h = torch.cat(
        [
            torch.nn.functional.gelu(torch.nn.functional.linear(eye[x.long()].flatten(1), up))
            for x in contexts.split(batch)
        ]
    )
    x = h[:-4] - h[:-4].mean(0)
    y = h[4:] - h[4:].mean(0)
    norm = x.square().sum(0)
    return torch.where(norm > 0, (x.T @ y).square().sum(1) / norm, 0.0)


def cost(opt, args):
    size = sum(t.nbytes for t in packed(opt))
    return args.memory_price * size / (350 * args.widths[0]) + args.compute_price * forward_macs(
        width(opt)
    ) / forward_macs(args.widths[0])


@dataclass
class Budget:
    cap: int
    examples: int = 0
    train_macs: int = 0
    calibration_macs: int = 0
    validation_macs: int = 0

    @property
    def remaining(self):
        return self.cap - self.train_macs - self.calibration_macs - self.validation_macs


def select(policy, codec, checkpoint, data, contexts, validation, indices, eye, args):
    """No test data enters the stopping rule. An unsuccessful cut is terminal."""
    opt = FusedTrellisAdamW(codec, tuple(t.cuda() for t in checkpoint), compact=True)
    budget = Budget(args.budget_steps * args.batch * TRAIN_MAC * args.widths[0])
    decisions = []

    def score(model):
        budget.validation_macs += len(validation) * forward_macs(width(model))
        val = byte_loss(model.weights(), validation, eye, args.batch)
        if not math.isfinite(val):
            raise ValueError("Nonfinite validation score")
        return val + cost(model, args)

    def fit(model, count):
        start = budget.examples
        budget.examples += count
        budget.train_macs += count * width(model) * TRAIN_MAC
        assert budget.remaining >= 0 and budget.examples <= len(indices)
        train(model, data, eye, indices[start : budget.examples], args.batch, args.lr)

    def ranking_macs(h):
        if policy == "predictive":
            return len(contexts) * 1024 * h + (len(contexts) - 4) * h * h
        return len(contexts) * h * FISHER_MAC

    def rank(model):
        budget.calibration_macs += ranking_macs(width(model))
        if policy == "predictive":
            return predictive_scores(model.weights(), contexts, eye, args.batch)
        return importance(model.weights(), contexts, eye, args.batch)

    def retain(scores, h):
        return torch.argsort(scores, descending=True, stable=True)[:h].sort().values

    adaptive = policy in ("refresh", "frozen", "predictive")
    if adaptive:
        best = score(opt)
        scores = None
        for h in args.widths[1:]:
            recalibrate = scores is None or policy != "frozen"
            scoring = ranking_macs(width(opt)) if recalibrate else 0
            probe = args.probe_steps * args.batch
            # Leave enough to evaluate the retained width even on rejection.
            reserve = len(validation) * (forward_macs(h) + forward_macs(width(opt)))
            if budget.remaining < scoring + probe * h * TRAIN_MAC + reserve:
                break
            if recalibrate:
                scores = rank(opt)
            keep = retain(scores, h)
            candidate = successor(opt, keep)
            fit(candidate, probe)
            value = score(candidate)
            accept = value < best
            decisions.append(
                dict(
                    width=h,
                    incumbent=best,
                    proposed=value,
                    accept=accept,
                    recalibrated=recalibrate,
                    remaining=budget.remaining,
                )
            )
            if not accept:
                del candidate
                break
            opt, best = candidate, value
            scores = scores[keep] if policy == "frozen" else None
            del candidate, keep
        del scores
    elif policy.startswith("preset_"):
        # Lock in the schedule before this run. No intermediate validation
        # passes or rejected trials; their cost buys extra supervised updates.
        scores = rank(opt)
        for h in args.widths[1:]:
            keep = retain(scores, h)
            opt = successor(opt, keep)
            if h == args.preset_width:
                break
            fit(opt, args.probe_steps * args.batch)
            scores = rank(opt) if policy == "preset_refresh" else scores[keep]
        del scores, keep
    else:
        h = int(policy.split("_")[1])
        if h != width(opt):
            opt = successor(opt, retain(rank(opt), h))

    # Spend the remaining matrix budget at the selected width, retaining its
    # optimizer state. Do not fall back to a different width after retraining.
    h = width(opt)
    n = (budget.remaining - len(validation) * forward_macs(h)) // (h * TRAIN_MAC)
    if n < 0:
        raise ValueError("Budget too small for validation")
    fit(opt, n)
    final_score = score(opt)
    assert 0 <= budget.remaining < h * TRAIN_MAC
    return opt, dict(
        decisions=decisions,
        width=h,
        reallocated_examples=n,
        final_validation_score=final_score,
        price=cost(opt, args),
        forward_macs=forward_macs(h),
        unused_macs=budget.remaining,
        **vars(budget),
    )


def run_seed(seed, policies, data, validation, tests, eye, codec, args):
    torch.manual_seed(seed)
    pool = args.calibration_batches * args.batch
    last = len(data) - pool - 4
    if last <= 0 or pool <= 4:
        raise ValueError("Not enough training contexts")
    warm = torch.randint(last, (args.warm_steps * args.batch,), device="cuda")
    max_count = args.budget_steps * args.batch * args.widths[0] // args.widths[-1]
    indices = torch.randint(last, (max_count,), device="cuda")
    opt = initial(codec, args.widths[0])
    train(opt, data, eye, warm, args.batch, args.lr)
    checkpoint = tuple(t.cpu() for t in packed(opt))
    del opt
    base = torch.cuda.memory_allocated()
    runs = {}
    for policy in policies:
        # Include the common checkpoint restore, then release superseded models.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        opt, row = select(policy, codec, checkpoint, data, data[-pool:, :4], validation, indices, eye, args)
        torch.cuda.synchronize()
        row["seconds"] = perf_counter() - t0
        row["peak_bytes"] = torch.cuda.max_memory_allocated() - base
        row["model_optimizer_bytes"] = state_bytes(opt)
        row["weight_bytes"] = sum(t.nbytes for t in packed(opt))
        row["tests"] = {}
        for name, test in tests.items():
            result = measure(opt, test, eye, args.batch, args.repeats)
            row["tests"][name] = dict(
                bpb=result["test_bpb"],
                objective=result["test_bpb"] + row["price"],
                batch_us=result["forward_us_per_batch"],
            )
        runs[policy] = row
        del opt
    a, b = (runs[p]["decisions"] for p in ("refresh", "frozen"))
    if not a or a[0] != b[0]:
        raise RuntimeError("Missing or unpaired first decision")
    return dict(seed=seed, runs=runs)


def summarize(rows, policies, tests):
    summary = {}
    for policy in policies:
        runs = [r["runs"][policy] for r in rows]
        selected = [r["width"] for r in runs]
        out = dict(
            width_counts={w: selected.count(w) for w in sorted(set(selected))},
            median_seconds=median(r["seconds"] for r in runs),
            max_peak_bytes=max(r["peak_bytes"] for r in runs),
            mean_weight_bytes=mean(r["weight_bytes"] for r in runs),
            mean_forward_macs=mean(r["forward_macs"] for r in runs),
        )
        for name in tests:
            results = [r["tests"][name] for r in runs]
            diff = [
                r["runs"]["refresh"]["tests"][name]["objective"] - v["objective"]
                for r, v in zip(rows, results)
            ]
            out[name] = dict(
                mean_bpb=mean(v["bpb"] for v in results),
                mean_objective=mean(v["objective"] for v in results),
                median_batch_us=median(v["batch_us"] for v in results),
                refresh_minus_control=mean(diff),
                paired_sd=stdev(diff),
                refresh_wins=sum(d < 0 for d in diff),
                ties=diff.count(0),
            )
        summary[policy] = out
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wiki", type=Path)
    p.add_argument("gsm", type=Path)
    p.add_argument("output", type=Path)
    for key in (
        "train-bytes",
        "validation-bytes",
        "test-bytes",
        "wiki-offset",
        "gsm-offset",
        "batch",
        "warm-steps",
        "budget-steps",
        "probe-steps",
        "calibration-batches",
        "repeats",
    ):
        p.add_argument("--" + key, required=True, type=int)
    for key in ("memory-price", "compute-price", "lr"):
        p.add_argument("--" + key, required=True, type=float)
    p.add_argument("--widths", nargs="+", type=int, required=True)
    p.add_argument("--preset-width", type=int, help="Compare against a prespecified staged reduction")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    args = p.parse_args()
    cfg = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    if (
        len(args.widths) < 3
        or args.widths != sorted(set(args.widths), reverse=True)
        or any(w <= 0 or w % 128 for w in args.widths)
    ):
        p.error("Expected decreasing widths divisible by 128")
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        p.error("Expected distinct paired seeds")
    if (
        any(
            not math.isfinite(v) or v <= 0
            for k, v in cfg.items()
            if v is not None and not isinstance(v, list) and k not in ("wiki_offset", "gsm_offset")
        )
        or min(args.wiki_offset, args.gsm_offset) < 0
        or args.test_bytes < args.batch
    ):
        p.error("Invalid budget, price or data size")
    data, train_hash = windows(args.wiki, "train", args.train_bytes)
    val, val_hash = windows(args.wiki, "validation", args.validation_bytes)
    wiki, prefix_hash = windows(args.wiki, "test", args.wiki_offset + args.test_bytes)
    questions = pq.read_table(args.gsm, columns=["question"]).column(0).to_pylist()
    raw = bytearray("\n".join(questions).encode()[args.gsm_offset : args.gsm_offset + args.test_bytes + 4])
    if len(raw) != args.test_bytes + 4:
        p.error("GSM8K stream too short")
    tests = dict(
        wiki=wiki[args.wiki_offset :], gsm8k=torch.frombuffer(raw, dtype=torch.uint8).cuda().unfold(0, 5, 1)
    )
    eye = torch.eye(256, device="cuda")
    codec = STCQuantTurboCodec(device="cuda")
    policies = ["refresh", "frozen", "predictive"] + [f"once_{w}" for w in args.widths]
    if args.preset_width is not None:
        if args.preset_width not in args.widths[2:]:
            p.error("The preset needs at least two cuts")
        policies = [
            "refresh",
            "frozen",
            "preset_frozen",
            "preset_refresh",
            f"once_{args.preset_width}",
            f"once_{args.widths[0]}",
        ]
    report = dict(
        config=cfg,
        adam=OPTIONS,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        hashes=dict(
            train=train_hash,
            validation=val_hash,
            wiki_prefix=prefix_hash,
            gsm8k=hashlib.sha256(raw).hexdigest(),
        ),
        results=[],
    )
    # Warm up all CUDA kernels before recording per-policy costs.
    tmp = initial(codec, args.widths[0])
    train(tmp, data, eye, torch.arange(args.batch, device="cuda"), args.batch, args.lr)
    importance(tmp.weights(), data[: args.batch, :4], eye, args.batch)
    predictive_scores(tmp.weights(), data[: args.calibration_batches * args.batch, :4], eye, args.batch)
    successor(tmp, torch.arange(args.widths[1], device="cuda"))
    del tmp
    for i, seed in enumerate(args.seeds):
        j = i % len(policies)
        row = run_seed(seed, policies[j:] + policies[:j], data, val, tests, eye, codec, args)
        report["results"].append(row)
        print(seed, [(k, row["runs"][k]["width"]) for k in policies[:2]], flush=True)
    report["summary"] = summarize(report["results"], policies, tests)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

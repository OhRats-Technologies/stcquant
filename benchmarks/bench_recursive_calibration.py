"""Does recalibrating a compressed successor beat a single initial calibration?

Run with PYTHONPATH=. and the WikiText-103 raw parquet directory. All models
share an STC2 initialization and warm start per seed. Only the policy uses
unlabelled contexts; the subsequent training updates use real training labels.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import torch
from torch.nn import functional as F

from benchmarks.bench_trellis_mlp import OPTIONS, windows
from stcquant.trellis_optimizer import FusedTrellisAdamW, STCQuantTurboCodec


POLICIES = ("refresh", "frozen", "frozen_reinvest", "random", "fixed_width")
# Per example per hidden unit. Backprop computes dW1, dW2 and dh, not dx.
TRAIN_MAC = 1024 + 256 + 1024 + 256 + 256
FISHER_MAC = 1024 + 256 + 2 * 256


def matrices(w):
    h = w.shape[0] // 10
    return w[: 8 * h].view(h, 1024), w[8 * h :].view(256, h)


def forward(w, contexts, eye):
    up, down = matrices(w)
    x = eye[contexts.long()].flatten(1)
    hidden = F.gelu(F.linear(x, up))
    return hidden, F.linear(hidden, down)


@torch.no_grad()
def importance(w, contexts, eye, batch):
    """Expected squared derivative of log p(y|x) wrt a multiplicative unit gate.

    E over y ~ p is evaluated exactly. Only model predictions and inputs enter.
    This diagonal Fisher is local, not an exact cost for dropping many units.
    """
    _, down = matrices(w)
    score = torch.zeros(down.shape[1], device=w.device)
    squared = down.square()
    for x in contexts.split(batch):
        hidden, logits = forward(w, x, eye)
        p = logits.softmax(1)
        variance = (p @ squared - (p @ down).square()).clamp_min_(0)
        score += (hidden.square() * variance).sum(0)
    return score / len(contexts)


def state_bytes(opt):
    fields = (opt.words, opt.scale, opt.state, opt.m, opt.v, opt.scales, opt.residual)
    return sum(t.nbytes for t in fields) + 8  # host step counter


def initial(codec, width):
    w = torch.empty((10 * width, 128), device="cuda")
    for matrix in matrices(w):
        torch.nn.init.kaiming_uniform_(matrix, a=math.sqrt(5))
    return FusedTrellisAdamW(codec, codec.encode_rotated(w, antipodal=True), compact=True)


@torch.no_grad()
def successor(opt, keep):
    """Preserve incoming rows byte-for-byte. Outgoing columns need new blocks."""
    _, down = matrices(opt.weights())
    tail = opt.codec.encode_rotated(down[:, keep].reshape(-1, 128), antipodal=True)
    idx = (8 * keep[:, None] + torch.arange(8, device=keep.device)).flatten()
    packed = (
        torch.cat((opt.words[:, idx], tail[0]), 1),
        torch.cat((opt.scale[idx], tail[1])),
        torch.cat((opt.state[idx], tail[2])),
    )
    return FusedTrellisAdamW(opt.codec, packed, compact=True)


def train(opt, data, eye, indices, batch, lr):
    for idx in indices.split(batch):
        examples = data[idx]
        w = opt.weights().requires_grad_()
        _, logits = forward(w, examples[:, :4], eye)
        F.cross_entropy(logits, examples[:, 4].long()).backward()
        opt.step(w, lr=lr, **OPTIONS)


@torch.no_grad()
def byte_loss(w, heldout, eye, batch):
    nll = torch.zeros((), device=w.device)
    for examples in heldout.split(batch):
        _, logits = forward(w, examples[:, :4], eye)
        nll += F.cross_entropy(logits, examples[:, 4].long(), reduction="sum")
    bpb = nll.item() / (len(heldout) * math.log(2))
    if not math.isfinite(bpb):
        raise ValueError("Nonfinite evaluation loss")
    return bpb


@torch.no_grad()
def measure(opt, heldout, eye, batch, repeats):
    bpb = byte_loss(opt.weights(), heldout, eye, batch)
    x = heldout[:batch, :4]
    # Include decoding the packed weights in every forward measurement.
    forward(opt.weights(), x, eye)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        forward(opt.weights(), x, eye)
    end.record()
    end.synchronize()
    return dict(
        test_bpb=bpb,
        forward_us_per_batch=start.elapsed_time(end) * 1000 / repeats,
        weight_bytes=opt.words.nbytes + opt.scale.nbytes + opt.state.nbytes,
        model_optimizer_bytes=state_bytes(opt),
    )


def run_seed(args, seed, data, test, eye, codec, order):
    torch.manual_seed(seed)
    batch = args.batch
    widths = args.widths
    # Reserve the final part of the training prefix exclusively for calibration.
    # A four-byte gap keeps the labelled and unlabelled windows disjoint.
    pool = args.calibration_batches * batch
    train_size = len(data) - pool - 4
    if train_size < 1:
        raise ValueError("Calibration consumes all training data")
    contexts = data[-pool:, :4]
    warm = torch.randint(train_size, (args.warm_steps * batch,), device="cuda")
    # Independent streams per round ensure extra training cannot shift later batches.
    largest = batch * args.round_steps + math.ceil(
        FISHER_MAC * pool * max(widths) / (TRAIN_MAC * min(widths))
    )
    samples = torch.randint(train_size, (len(widths) - 1, largest), device="cuda")
    ranks = torch.rand(widths[0], device="cuda")
    opt = initial(codec, widths[0])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() - state_bytes(opt) + 8
    t0 = perf_counter()
    train(opt, data, eye, warm, batch, args.lr)
    torch.cuda.synchronize()
    prefix = dict(
        train_s=perf_counter() - t0,
        peak_bytes=torch.cuda.max_memory_allocated() - base,
        macs=warm.numel() * TRAIN_MAC * widths[0],
    )
    prefix.update(measure(opt, test, eye, batch, args.repeats))
    # All arms reset optimizer state at each boundary, including the first.
    checkpoint = tuple(t.cpu() for t in (opt.words, opt.scale, opt.state))
    del opt
    base = torch.cuda.memory_allocated()
    runs = {}
    for policy in order:
        opt = FusedTrellisAdamW(codec, tuple(t.cuda() for t in checkpoint), compact=True)
        frozen = None
        curve = []
        for r, (before, after) in enumerate(zip(widths, widths[1:])):
            cap = args.round_steps * batch * after * TRAIN_MAC + pool * before * FISHER_MAC
            width = widths[0] if policy == "fixed_width" else after
            calibrate = policy == "refresh" or (r == 0 and policy.startswith("frozen"))
            cal_macs = pool * before * FISHER_MAC if calibrate else 0
            examples = (
                (cap - cal_macs) // (TRAIN_MAC * width)
                if policy in ("frozen_reinvest", "fixed_width")
                else args.round_steps * batch
            )
            macs = cal_macs + examples * width * TRAIN_MAC
            assert 0 < examples <= largest and macs <= cap
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = perf_counter()
            if policy == "fixed_width":
                opt = FusedTrellisAdamW(codec, (opt.words, opt.scale, opt.state), compact=True)
            else:
                if calibrate:
                    frozen = importance(opt.weights(), contexts, eye, batch)
                elif policy == "random" and r == 0:
                    frozen = ranks
                keep = torch.argsort(frozen, descending=True, stable=True)[:after].sort().values
                opt = successor(opt, keep)
                frozen = frozen[keep] if policy != "refresh" else None
                del keep
            torch.cuda.synchronize()
            boundary = perf_counter()
            train(opt, data, eye, samples[r, :examples], batch, args.lr)
            torch.cuda.synchronize()
            end = perf_counter()
            row = dict(
                round=r + 1,
                width=width,
                calibrated=calibrate,
                examples=examples,
                macs=macs,
                cap_macs=cap,
                calibration_and_repack_s=boundary - begin,
                train_s=end - boundary,
                total_s=end - begin,
                peak_bytes=torch.cuda.max_memory_allocated() - base,
                ranking_bytes=0 if frozen is None else frozen.nbytes,
            )
            row.update(measure(opt, test, eye, batch, args.repeats))
            curve.append(row)
        runs[policy] = curve
        del opt, frozen
    for arm in ("frozen", "frozen_reinvest"):
        assert runs[arm][0]["test_bpb"] == runs["refresh"][0]["test_bpb"]
    return dict(seed=seed, warm_start=prefix, runs=runs)


def summarize(results):
    summary = {}
    for policy in POLICIES:
        curves = [row["runs"][policy] for row in results]
        diff = [
            row["runs"]["refresh"][-1]["test_bpb"] - curve[-1]["test_bpb"]
            for row, curve in zip(results, curves)
        ]
        summary[policy] = dict(
            round_bpb=[mean(r["test_bpb"] for r in step) for step in zip(*curves)],
            post_warm_macs=sum(r["macs"] for r in curves[0]),
            post_warm_s_median=median(sum(r["total_s"] for r in c) for c in curves),
            final_peak_bytes=max(c[-1]["peak_bytes"] for c in curves),
            final_forward_us_median=median(c[-1]["forward_us_per_batch"] for c in curves),
            final_persistent_bytes=curves[0][-1]["model_optimizer_bytes"] + curves[0][-1]["ranking_bytes"],
            paired_refresh_minus_control=mean(diff),
            paired_sd=stdev(diff),
            refresh_wins=sum(d < 0 for d in diff),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    for key in (
        "train-bytes",
        "test-bytes",
        "test-offset",
        "batch",
        "warm-steps",
        "round-steps",
        "calibration-batches",
        "repeats",
    ):
        p.add_argument("--" + key, required=True, type=int)
    p.add_argument("--widths", type=int, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--lr", required=True, type=float)
    args = p.parse_args()
    config = {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
    if (
        len(args.widths) < 3
        or any(w <= 0 or w % 128 for w in args.widths)
        or any(a <= b for a, b in zip(args.widths, args.widths[1:]))
    ):
        p.error("Use at least three strictly decreasing widths divisible by 128")
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        p.error("Use distinct paired seeds")
    if (
        any(v <= 0 for k, v in config.items() if not isinstance(v, list) and k != "test_offset")
        or args.test_offset < 0
        or args.test_bytes < args.batch
    ):
        p.error("Invalid sizes or learning rate")
    data, train_hash = windows(args.folder, "train", args.train_bytes)
    test, test_hash = windows(args.folder, "test", args.test_bytes + args.test_offset)
    test = test[args.test_offset :]
    eye = torch.eye(256, device="cuda")
    codec = STCQuantTurboCodec(device="cuda")
    # Trigger JIT compilation and library workspaces before timing the shared prefix.
    tmp = initial(codec, args.widths[0])
    train(tmp, data, eye, torch.arange(args.batch, device="cuda"), args.batch, args.lr)
    importance(tmp.weights(), data[: args.batch, :4], eye, args.batch)
    del tmp
    report = dict(
        config=config,
        adam=OPTIONS,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        train_sha256=train_hash,
        test_prefix_sha256=test_hash,
        results=[],
    )
    for i, seed in enumerate(args.seeds):
        j = i % len(POLICIES)
        row = run_seed(args, seed, data, test, eye, codec, POLICIES[j:] + POLICIES[:j])
        report["results"].append(row)
        print(seed, {k: round(v[-1]["test_bpb"], 4) for k, v in row["runs"].items()}, flush=True)
    report["summary"] = summarize(report["results"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

"""Matched next-byte training on the official WikiText-103 raw splits.

Use PYTHONPATH=. and pass the local wikitext-103-raw-v1 directory. The model
maps four one-hot bytes through a bias-free 1024 -> 128 -> 256 GELU MLP.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from torch.optim.adamw import adamw

from stcquant.trellis_optimizer import FusedTrellisAdamW, STCQuantTurboCodec, TrellisAdamW, shapes


METHODS = ("adamw", "trellis", "trellis_feedback", "fused_feedback", "fused_compact")
ADAM = torch.optim.AdamW([torch.zeros(1)]).defaults
OPTIONS = {key: ADAM[key] for key in ("betas", "eps", "weight_decay")}


def windows(folder, split, n):
    data = bytearray()
    path = next(iter(sorted(folder.glob(f"{split}-*.parquet"))))
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
        data.extend("".join(batch.column(0).to_pylist()).encode())
        if len(data) >= n + 4:
            break
    if len(data) < n + 4:
        raise ValueError(f"Not enough bytes in {path}")
    data = data[:n+4]
    return torch.frombuffer(data, dtype=torch.uint8).cuda().unfold(0, 5, 1), hashlib.sha256(data).hexdigest()


def loss(w, examples, eye):
    x = eye[examples[:, :4].long()].flatten(1)
    hidden = F.gelu(F.linear(x, w[:1024].view(128, 1024)))
    return F.cross_entropy(F.linear(hidden, w[1024:]), examples[:, 4].long())


@torch.no_grad()
def evaluate(w, dataset, eye, batch, objective):
    return sum(objective(w, part, eye) * len(part) for part in dataset.split(batch)).item() / len(dataset)


def trial(method, lr, seed, args, data, eye, codec, *, test, objective=loss, export=None,
          time_target=None):
    torch.manual_seed(seed)
    batches = torch.randint(len(data["train"]), (args.steps, args.batch), device="cuda")
    # Both methods start from exactly the same representable FP32 weights.
    initial = torch.empty((1280, 128), device="cuda")
    torch.nn.init.kaiming_uniform_(initial[:1024].view(128, 1024), a=math.sqrt(5))
    torch.nn.init.kaiming_uniform_(initial[1024:], a=math.sqrt(5))
    packed = codec.encode_rotated(initial, antipodal=True)
    del initial
    gc.collect()
    base = torch.cuda.memory_allocated() - sum(t.nbytes for t in packed)
    if method.startswith("fused_"):
        opt = FusedTrellisAdamW(codec, packed, compact=method == "fused_compact")
        # Three scales per block for compact state; a host step index for bias correction.
        metadata = opt.scales.nbytes + 8
    else:
        opt = TrellisAdamW(codec, packed, feedback=method == "trellis_feedback")
        metadata = opt.steps.nbytes
    weight_bytes = sum(t.nbytes for t in packed)
    state_bytes = opt.m.nbytes + opt.v.nbytes + metadata
    if opt.residual is not None:
        state_bytes += opt.residual.nbytes
    del packed
    if method == "adamw":
        dense = opt.weights()
        weight_bytes = dense.nbytes
        m, v, count = opt.m, opt.v, opt.steps
        del opt

    def weights():
        return dense if method == "adamw" else opt.weights()

    def step(idx):
        w = weights().requires_grad_()
        ce = objective(w, data["train"][idx], eye)
        ce.backward()
        with torch.no_grad():
            if method == "adamw":
                adamw([w], [w.grad], [m], [v], [], [count], fused=True, amsgrad=False,
                      beta1=OPTIONS["betas"][0], beta2=OPTIONS["betas"][1],
                      lr=lr, eps=OPTIONS["eps"], weight_decay=OPTIONS["weight_decay"], maximize=False)
                w.grad = None
            else:
                movement.add_(opt.step(w, lr=lr, **OPTIONS))
            train_loss.add_(ce.detach())

    def val():
        return evaluate(weights(), data["validation"], eye, args.batch, objective)

    curve = [{"step": 0, "validation_nats": val()}]
    train_loss = torch.zeros((), device="cuda")
    movement = torch.zeros_like(train_loss)
    seconds = peak = 0
    for start in range(0, args.steps, args.interval):
        stop = min(start + args.interval, args.steps)
        train_loss.zero_()
        movement.zero_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        for i in range(start, stop):
            step(batches[i])
        torch.cuda.synchronize()
        seconds += perf_counter() - t
        peak = max(peak, torch.cuda.max_memory_allocated() - base)
        if time_target is not None and seconds < time_target:
            if stop == args.steps:
                raise ValueError("Step ceiling reached before timing target")
            continue
        curve.append(dict(step=stop, seconds=seconds, validation_nats=val(),
                          training_nats=train_loss.item()/(stop-start),
                          path_switch_fraction=None if method == "adamw" else movement.item()/(stop-start)))
        if time_target is not None:
            break
    result = dict(method=method, seed=seed, lr=lr, curve=curve, seconds=seconds,
                  peak_cuda_bytes=peak, weights_bytes=weight_bytes, optimizer_bytes=state_bytes)
    if test:
        result["test_nats"] = evaluate(weights(), data["test"], eye, args.batch, objective)
        result["test_bits_per_byte"] = result["test_nats"]/math.log(2)
    if method == "adamw":
        # Same storage budget at inference, no online projection cost.
        torch.cuda.synchronize()
        start = perf_counter()
        words, scale, state = codec.encode_rotated(dense.detach(), antipodal=True)
        torch.cuda.synchronize()
        result["post_encode_seconds"] = perf_counter() - start
        post = shapes(codec, words, state) * scale[:, None]
        result["post_validation_nats"] = evaluate(post, data["validation"], eye, args.batch, objective)
        if test:
            result["post_test_nats"] = evaluate(post, data["test"], eye, args.batch, objective)
    if export is not None:
        if method == "adamw":
            raise ValueError("Packed export requires a trellis optimizer")
        export(opt.words, opt.scale, opt.state)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    for key in ("steps", "interval", "batch", "train_bytes", "eval_bytes", "tune_seed"):
        parser.add_argument("--"+key.replace("_", "-"), type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--rates", type=float, nargs="+", required=True)
    args = parser.parse_args()
    if min(args.steps, args.interval, args.batch, args.train_bytes, args.eval_bytes, *args.rates) <= 0:
        parser.error("Sizes and rates must be positive")
    if args.tune_seed in args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct tuning and evaluation seeds")
    data, hashes = {}, {}
    for split in ("train", "validation", "test"):
        n = args.train_bytes if split == "train" else args.eval_bytes
        data[split], hashes[split] = windows(args.folder, split, n)
    eye = torch.eye(256, device="cuda")
    codec = STCQuantTurboCodec(device="cuda")
    report = dict(config={k: v for k, v in vars(args).items() if not isinstance(v, Path)},
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), adam=OPTIONS,
                  data_sha256=hashes, tuning=[], runs=[], selected_rates={})
    # Exclude compilation and first-use initialization. All projected steps
    # include unpacking, search, scale refitting and repacking in the timer.
    warmup = argparse.Namespace(**{**vars(args), "steps": 3})
    for method in METHODS:
        trial(method, args.rates[0], args.tune_seed, warmup, data, eye, codec, test=False)
    for method in METHODS:
        scores = {}
        post_scores = {}
        for lr in args.rates:
            row = trial(method, lr, args.tune_seed, args, data, eye, codec, test=False)
            report["tuning"].append(row)
            scores[lr] = row["curve"][-1]["validation_nats"]
            if method == "adamw":
                post_scores[lr] = row["post_validation_nats"]
        if post_scores:
            report["selected_rates"]["adamw_post"] = min(post_scores, key=post_scores.get)
            print("adamw_post validation nats", post_scores, flush=True)
        report["selected_rates"][method] = min(scores, key=scores.get)
        print(method, "validation nats", scores, flush=True)
    for i, seed in enumerate(args.seeds):
        # Rotate order across paired seeds to distribute thermal drift.
        offset = i % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            row = trial(method, report["selected_rates"][method], seed, args, data, eye, codec, test=True)
            report["runs"].append(row)
            print(seed, method, "test bpb %.4f, %.3fs" % (row["test_bits_per_byte"], row["seconds"]), flush=True)
            if method == "adamw":
                post_lr = report["selected_rates"]["adamw_post"]
                post = row if row["lr"] == post_lr else trial("adamw", post_lr, seed, args, data, eye, codec, test=True)
                report.setdefault("post_training", []).append(dict(
                    seed=seed, lr=post_lr, test_nats=post["post_test_nats"],
                    test_bits_per_byte=post["post_test_nats"]/math.log(2),
                    seconds=post["seconds"]+post["post_encode_seconds"]))
    for method in METHODS:
        rows = [r for r in report["runs"] if r["method"] == method]
        print(method, {k: mean(r[k] for r in rows) for k in (
            "test_nats", "test_bits_per_byte", "seconds", "peak_cuda_bytes", "weights_bytes", "optimizer_bytes")})
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

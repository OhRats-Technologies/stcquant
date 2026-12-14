"""Pair dense and post-training scores on one checkpoint, by steps and by time."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import torch

from benchmarks.bench_trellis_mlp import OPTIONS, trial, windows
from stcquant.fused_attention import STCQuantTurboCodec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("tuning", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--time-target", type=float, required=True)
    p.add_argument("--check-steps", type=int, required=True)
    p.add_argument("--step-ceiling", type=int, required=True)
    args = p.parse_args()
    ref = json.loads(args.tuning.read_text())
    cfg = argparse.Namespace(**ref["config"])
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2 or cfg.tune_seed in args.seeds:
        p.error("Use distinct paired seeds, excluding the tuning seed")
    if args.offset < 0 or min(args.time_target, args.check_steps, args.step_ceiling) <= 0:
        p.error("Expected positive timing parameters and a nonnegative offset")
    lr = ref["selected_rates"]["adamw_post"]
    assert (
        lr == ref["selected_rates"]["fused_feedback"]
        and OPTIONS["weight_decay"] == ref["adam"]["weight_decay"]
    )
    data = {}
    for split, n in (("train", cfg.train_bytes), ("validation", cfg.eval_bytes)):
        data[split], digest = windows(args.folder, split, n)
        assert digest == ref["data_sha256"][split]
    test, digest = windows(args.folder, "test", args.offset + cfg.eval_bytes)
    data["test"] = test[args.offset :]
    eye = torch.eye(256, device="cuda")
    codec = STCQuantTurboCodec(device="cuda")
    methods = ("adamw", "fused_feedback")
    for method in methods:
        warm = argparse.Namespace(**{**vars(cfg), "steps": args.check_steps})
        trial(method, lr, cfg.tune_seed, warm, data, eye, codec, test=False)
    report = dict(
        training=ref["config"],
        gpu=torch.cuda.get_device_name(),
        lr=lr,
        adam=OPTIONS,
        test_offset=args.offset,
        test_prefix_sha256=digest,
        time_target=args.time_target,
        check_steps=args.check_steps,
        step_ceiling=args.step_ceiling,
        results={},
    )
    for timed in (False, True):
        if timed:
            cfg.steps, cfg.interval = args.step_ceiling, args.check_steps
        rows = []
        for i, seed in enumerate(args.seeds):
            pair = {}
            for method in methods[:: (-1 if (i + timed) % 2 else 1)]:
                run = trial(
                    method,
                    lr,
                    seed,
                    cfg,
                    data,
                    eye,
                    codec,
                    test=True,
                    time_target=args.time_target if timed else None,
                )
                pair[method] = run
            dense, projected = pair["adamw"], pair["fused_feedback"]
            assert dense["curve"][0]["validation_nats"] == projected["curve"][0]["validation_nats"]
            rows.append(
                dict(
                    seed=seed,
                    dense_steps=dense["curve"][-1]["step"],
                    projected_steps=projected["curve"][-1]["step"],
                    dense_bpb=dense["test_bits_per_byte"],
                    post_bpb=dense["post_test_nats"] / math.log(2),
                    projected_bpb=projected["test_bits_per_byte"],
                    dense_s=dense["seconds"],
                    encode_s=dense["post_encode_seconds"],
                    post_s=dense["seconds"] + dense["post_encode_seconds"],
                    projected_s=projected["seconds"],
                )
            )
        diffs = [row["post_bpb"] - row["projected_bpb"] for row in rows]
        summary = {
            k: dict(mean=mean(r[k] for r in rows), sd=stdev(r[k] for r in rows))
            for k in rows[0]
            if k != "seed"
        }
        summary["post_minus_projected"] = dict(
            mean=mean(diffs), sd=stdev(diffs), projected_wins=sum(x > 0 for x in diffs)
        )
        name = "time_target" if timed else "equal_steps"
        report["results"][name] = dict(rows=rows, summary=summary)
        print(name, summary, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

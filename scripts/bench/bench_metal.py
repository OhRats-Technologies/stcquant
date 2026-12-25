#!/usr/bin/env python3
"""Metal decode benchmark for a Water pack, with the CPU reference and MLX 4-bit as comparisons.

  --tune       measure launch shapes for this GPU and save them (run once, on an idle machine)
  --reference  write float32 CPU logits for the evaluation tokens (slow, needed once)
  --parity     teacher-forced Metal logits against that reference
  --speed      end-to-end decode, with measured bandwidth as the ceiling
  --mlx-dir D  the same decode in MLX on the 4-bit model in D

  PYTHONPATH=. python scripts/bench/bench_metal.py --pack-dir P --work-dir W --speed --json out.json

The parity limits are in `water/targets/metal_parity.py`.
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = 3
EVAL_TEXT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "PHILOSOPHY.md")


def eval_ids(pack_dir: str, n: int):
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(pack_dir)(open(EVAL_TEXT).read())["input_ids"]
    if len(ids) < n:
        raise SystemExit(f"{EVAL_TEXT} has only {len(ids)} tokens")
    return ids[:n]


def parity(dec, ids, ref):
    from water.targets.metal_parity import compare_logits

    return compare_logits((ref[pos], dec.step(tok, pos)) for pos, tok in enumerate(ids))


def speed(dec, token, positions, steps):
    out = []
    for pos in positions:
        wall, gpu = [], []
        for r in range(RUNS + 1):
            t0 = time.perf_counter()
            dec.generate(token, pos, steps)
            dt = time.perf_counter() - t0
            if r:
                wall.append(1e3 * dt / steps)
                gpu.append(1e3 * dec.be.last_gpu_seconds / steps)
        ms = statistics.median(wall)
        kv = 2 * dec.cfg["num_hidden_layers"] * 2 * dec.cfg["num_key_value_heads"] * dec.cfg["head_dim"]
        read = dec.weight_bytes_per_step + kv * (pos + steps / 2)
        out.append({"start_pos": pos, "steps": steps, "ms_per_token": ms, "ms_per_token_runs": wall,
                    "gpu_ms_per_token": statistics.median(gpu), "tok_s": 1e3 / ms,
                    "weight_gbs": dec.weight_bytes_per_step / ms / 1e6, "weight_and_kv_gbs": read / ms / 1e6})
    return out


def mlx_speed(model_dir, ids, positions, steps):
    """MLX's own pipelined greedy loop: prefill to each position, then time `steps` tokens."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, _ = load(model_dir)
    nbytes = sum(v.nbytes for k, v in __import__("mlx").utils.tree_flatten(model.parameters()) if "embed" not in k)
    out = []
    for pos in positions:
        wall = []
        for r in range(RUNS + 1):
            cache = make_prompt_cache(model)
            prompt = mx.array((ids * (pos // len(ids) + 1))[:pos] if pos else ids[:1])[None]
            y = mx.argmax(model(prompt, cache=cache)[:, -1], -1)
            mx.eval(y)
            t0 = time.perf_counter()
            for _ in range(steps):
                nxt = mx.argmax(model(y[None], cache=cache)[:, -1], -1)
                mx.async_eval(nxt)
                y.item()
                y = nxt
            y.item()
            dt = time.perf_counter() - t0
            if r:
                wall.append(1e3 * dt / steps)
        ms = statistics.median(wall)
        out.append({"start_pos": pos, "steps": steps, "ms_per_token": ms, "ms_per_token_runs": wall, "tok_s": 1e3 / ms,
                    "weight_gbs": nbytes / ms / 1e6})
    return {"model": "openbmb/MiniCPM5-2B-MLX", "bits": 4, "group_size": 64, "weight_bytes_per_step": nbytes,
            "mlx_version": mx.__version__, "decode": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--work-dir", required=True, help="holds the reference logits")
    ap.add_argument("--mlx-dir")
    for flag in ("--tune", "--reference", "--parity", "--speed"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--fuse", action="store_true", help="keep the kernel fusions that measure faster at load")
    ap.add_argument("--eval-tokens", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=4352)
    ap.add_argument("--positions", type=int, nargs="+", default=[0, 512, 4096])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--json")
    args = ap.parse_args()
    ref_path = os.path.join(args.work_dir, f"reference_{args.eval_tokens}.npy")
    ids = eval_ids(args.pack_dir, args.eval_tokens)
    record = {"model": "MiniCPM5-2B-Water/4.0b"}

    if args.reference:
        from water.codecs.cpu_reference import reference_logits

        np.save(ref_path, reference_logits(args.pack_dir, ids, progress=True).numpy())

    from water.targets.metal import MetalBackend
    from water.targets.metal_bench import load_tuning, measure_bandwidth, power_state, tune_model, tuning_path

    be = MetalBackend()
    path = tuning_path(be.arch())
    record["device"], record["power"] = be.arch(), power_state()
    if args.tune:
        tune_model(be, args.pack_dir, print)
        print("saved", path)
    if args.speed:
        record["bandwidth"] = measure_bandwidth(be, 512 << 20)
        print(json.dumps(record["bandwidth"]), flush=True)
    if args.parity or args.speed:
        from water.metal.decoder import MetalDecoder

        t0 = time.perf_counter()
        dec = MetalDecoder(args.pack_dir, args.max_seq_len, load_tuning(path), args.fuse)
        record.update(load_seconds=time.perf_counter() - t0, launches_per_token=dec.launch_count, fusion=dec.fusion,
                      weight_bytes_per_step=dec.weight_bytes_per_step, kv_bytes=dec.kv_bytes,
                      metal_allocated_bytes=dec.be._memory()[0], tuning=json.loads(path.read_text()))
        record["tuning"].pop("trials")
        if args.parity:
            record["parity"] = parity(dec, ids, np.load(ref_path, mmap_mode="r"))
            print(json.dumps(record["parity"], indent=1), flush=True)
        if args.speed:
            record["decode"] = speed(dec, ids[0], args.positions, args.steps)
            for row in record["decode"]:
                row["fraction_of_copy_bandwidth"] = row["weight_and_kv_gbs"] / record["bandwidth"]["copy_gbs"]
                print(json.dumps(row), flush=True)
        del dec
    if args.mlx_dir:
        record["mlx_4bit"] = mlx_speed(args.mlx_dir, ids, args.positions, args.steps)
        print(json.dumps(record["mlx_4bit"]), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(record, f, indent=1)
    if "parity" in record and not record["parity"]["pass"]:
        raise SystemExit("parity outside tolerance")


if __name__ == "__main__":
    main()

"""Paired Qwen3 measurements: identical protected prefix, STC2 codes and wire budgets."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bench_cross_layer import Run, evaluate
from stcquant import STCQuantTurboCodec
from stcquant.query_kv import encode, decode


class PackedRun(Run):
    def __init__(self, mode, codec, count, protected):
        super().__init__(mode, codec, None)
        self.count = count
        self.protected = protected

    def packed_kv(self, i, kv, q, positions):
        previous = self.previous if self.mode.startswith("cross") else None
        if self.incremental:
            anchors, old = self.cache[i]
            positions = tuple(torch.cat([p, s], 1) for p, s in zip(self.positions, positions))
        else:
            anchors = kv[: self.protected].clone()
            kv, q = kv[self.protected :], q[self.protected :]
        packet = encode(
            self.codec,
            anchors,
            previous,
            kv,
            q,
            tuple(p[0] for p in positions),
            count=self.count,
            query_sensitive=self.mode.endswith("query"),
        )
        if self.incremental:
            packet = torch.cat([old, packet])
            self.cache[i] = (anchors, packet)
        else:
            self.cache.append((anchors, packet))
        result = decode(self.codec, anchors, previous, packet)
        if self.mode.startswith("cross"):
            self.previous = result
        return result

    def size(self):
        return sum(x.untyped_storage().nbytes() for pair in self.cache for x in pair)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--offsets", type=int, nargs="+", required=True)
    p.add_argument("--protected", type=int, required=True)
    p.add_argument("--counts", type=int, nargs="+", required=True)
    args = p.parse_args()
    assert 0 < args.protected < args.tokens - 1 and all(0 < r <= 16 for r in args.counts)
    assert min(args.offsets) >= 0 and all(
        b - a > args.tokens for a, b in zip(sorted(args.offsets), sorted(args.offsets)[1:])
    )
    name = "Qwen/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    text = "\n".join(pq.read_table(args.parquet, columns=["text"])["text"].to_pylist())
    tokens = tok.encode(text, add_special_tokens=False)
    model = (
        AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    )
    codec = STCQuantTurboCodec(D=128, nu=4, device="cuda")
    modes = ["direct_sse", "direct_query", "cross_sse", "cross_query"]
    report = dict(
        model=name,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        source=args.parquet.name,
        offsets=args.offsets,
        tokens=args.tokens,
        protected=args.protected,
        counts=args.counts,
        results={},
        summary={},
    )
    inputs = [torch.tensor([tokens[t : t + args.tokens + 1]], device="cuda") for t in args.offsets]
    assert all(x.shape[1] == args.tokens + 1 for x in inputs)
    native = []
    report["native_ppl"] = []
    for x in inputs:
        y = model(x[:, :-1], use_cache=False).logits.float()
        report["native_ppl"].append(float(torch.nn.functional.cross_entropy(y[0], x[0, 1:]).exp()))
        native.append(y.argmax(-1))
        del y
    # Warm up the code paths on a separate slice, including the cold append shape.
    warm = torch.tensor([tokens[: args.tokens + 1]], device="cuda")
    for run in [Run("bf16", None, None)] + [
        PackedRun(m, codec, r, args.protected) for r in args.counts for m in modes
    ]:
        evaluate(model, warm, run, None, native[0])
        run.cache.clear()
        run.outputs.clear()
        run.previous = None
    del run
    for index, (ids, baseline) in enumerate(zip(inputs, native)):
        reference = None
        for count in [None] + args.counts:
            for mode in ["bf16"] if count is None else modes[index % 4 :] + modes[: index % 4]:
                run = (
                    Run("bf16", None, None)
                    if count is None
                    else PackedRun(mode, codec, count, args.protected)
                )
                torch.cuda.reset_peak_memory_stats()
                metrics, reference = evaluate(model, ids, run, reference, baseline)
                if count is not None:
                    expected = len(model.model.layers) * (
                        args.protected * 4096 + (args.tokens - args.protected) * (2 + 35 * (16 + count))
                    )
                    assert metrics["bytes"] == expected
                    if mode.startswith("cross"):
                        prev = None
                        for anchors, records in run.cache:
                            prev = decode(codec, anchors, prev, records)
                        assert torch.equal(prev, run.previous)
                        del prev
                label = "bf16" if count is None else f"{mode}_{count}"
                report["results"].setdefault(label, []).append(metrics)
                print(index, label, metrics["bytes"], metrics["ppl"], metrics["cold_append_s"], flush=True)
                run.cache.clear()
                run.outputs.clear()
                run.previous = None
    for label, rows in report["results"].items():
        summary = dict(
            ppl=math.exp(sum(sum(r["nll"]) for r in rows) / (len(rows) * args.tokens)),
            attention_nmse=sum(r["attention_nmse"] for r in rows) / len(rows),
            bytes=rows[0]["bytes"],
            bpe=rows[0]["packed_bpe"],
            peak_cuda_bytes=max(r["peak_cuda_bytes"] for r in rows),
            prefill_ms=median(r["prefill_s"] for r in rows) * 1000,
            append_ms=median(r["cold_append_s"] for r in rows) * 1000,
        )
        report["summary"][label] = summary
        print(label, summary, flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

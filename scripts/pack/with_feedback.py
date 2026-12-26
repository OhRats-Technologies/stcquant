#!/usr/bin/env python3
"""Encode the matrices of a pack again with error feedback, at the rates they have or at others.

  PYTHONPATH=. python scripts/pack/with_feedback.py --pack-dir P [P ...] --source ORIGINAL --text TEXT.json --ridge 0.01 --out P2 [P2 ...]

The original model runs over the text one layer at a time, so it never has to fit in memory. Each matrix is encoded with
the second moment of its own inputs. What the pack does not quantize is copied from it.

Several sizes are made in one pass: `--pack-dir`, `--out` and `--rates` take one entry per size. The original is read once,
its statistics are gathered once, and a matrix that has the same rate in two sizes is encoded once.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import FUSED, pack_moe_trellis2d, pack_tensor_trellis2d  # noqa: E402
from water.runtime.streamed import StreamedModel  # noqa: E402
from water.runtime.tokenizer import load_tokenizer  # noqa: E402

MANIFEST = "trellis2d_manifest.json"
DEV = torch.device("cuda")


def stored(folder: str, entry: dict) -> Dict[str, torch.Tensor]:
    with safe_open(os.path.join(folder, entry["shard"]), "pt") as f:
        return {k: f.get_tensor(full) for k, full in entry["keys"].items()}


def read_manifest(folder: str) -> dict:
    with open(os.path.join(folder, MANIFEST), encoding="utf-8") as f:
        return json.load(f)


class Size:
    """One pack being made from another: its rates, what is written so far, and what is left to copy."""

    def __init__(self, source: str, rates: Optional[str], out: str, made_with: dict, reuse: Optional[str]) -> None:
        self.source, self.out, self.bytes = source, out, 0
        self.old = old = read_manifest(source)
        self.rates = {k: float(v["rate"]) for kind in ("quantized", "moe_quantized") for k, v in old[kind].items()}
        if rates:
            with open(rates, encoding="utf-8") as f:
                changed = json.load(f)
            unknown = [k for k in changed if k not in self.rates and k not in old["passthrough"]]
            if unknown:
                raise SystemExit(f"not in {source}: {unknown[:3]}")
            self.rates.update({k: float(v) for k, v in changed.items()})
        self.ready = {}
        if reuse:
            other = read_manifest(reuse)
            if {k: other["feedback"].get(k) for k in made_with} != made_with:
                raise SystemExit(f"{reuse} was made with {other['feedback']}, not {made_with}")
            self.ready = {k: v for kind in ("quantized", "moe_quantized") for k, v in other[kind].items() if float(v["rate"]) == self.rates.get(k)}
        os.makedirs(out)
        self.manifest = {**old, "quantized": {}, "moe_quantized": {}, "passthrough": dict(old["passthrough"]), "feedback": made_with}
        self.elements: Dict[str, int] = {}

    def shard(self, file: str, packed: Dict[str, Dict[str, torch.Tensor]], kind: str = "quantized") -> None:
        tensors = {}
        for name, parts in packed.items():
            keys = {k: f"{name}::{k}" for k in parts}
            tensors.update({keys[k]: v.contiguous() for k, v in parts.items()})
            rate = float(parts["rate"]) if kind == "quantized" else int(parts["meta"][4]) / 10
            self.manifest[kind][name] = {"shard": file, "rate": rate, "keys": keys}
            self.manifest["passthrough"].pop(name, None)
            if kind == "quantized":
                self.elements[name] = int(parts["shape"].prod())
        save_file(tensors, os.path.join(self.out, file))
        self.bytes += sum(v.numel() * v.element_size() for v in tensors.values())

    def finish(self, tokens: int, whole: bool) -> None:
        """Copy what was not encoded and write the manifest."""
        old, new = self.old, self.manifest
        left = sorted(set(old["quantized"]) - set(new["quantized"]))
        if left:
            self.shard("kept.safetensors", {name: stored(self.source, old["quantized"][name]) for name in left})
        print(f"copied unchanged: {len(left)} matrices {left[:4]}", flush=True)
        plain = {}
        for name, shard in new["passthrough"].items():
            with safe_open(os.path.join(self.source, shard), "pt") as f:
                plain[name] = f.get_tensor(name)
            new["passthrough"][name] = "plain.safetensors"
        save_file(plain, os.path.join(self.out, "plain.safetensors"))
        self.bytes += sum(v.numel() * v.element_size() for v in plain.values())
        if whole and set(new["moe_quantized"]) != set(old["moe_quantized"]):
            raise SystemExit("some experts of the old pack were not encoded")
        for file in os.listdir(self.source):
            path = os.path.join(self.source, file)
            # The report describes the tensors of the old pack.
            if file not in (MANIFEST, "pack_report.json") and not file.endswith(".safetensors") and os.path.isfile(path):
                shutil.copyfile(path, os.path.join(self.out, file))
        new["feedback"] = {**new["feedback"], "tokens": tokens}
        new["total_bytes"] = self.bytes
        new["avg_bpw"] = round(sum(n * new["quantized"][k]["rate"] for k, n in self.elements.items()) / sum(self.elements.values()), 4)
        with open(os.path.join(self.out, MANIFEST), "w", encoding="utf-8") as f:
            json.dump(new, f)
        print(f"{self.bytes / 1e9:.2f} GB in {self.out}", flush=True)


class ExpertInputs:
    """Second moments of what the two matrices of every expert read, weighted as their outputs are."""

    def __init__(self, experts: nn.Module) -> None:
        e, k, inner = experts.num_experts, experts.hidden_dim, experts.intermediate_dim
        self.experts, self.count = experts, torch.zeros(e, device=DEV)
        self.gate_up = torch.zeros(k, k, device=DEV)
        self.down = torch.zeros(e, inner, inner, device=DEV)

    def __call__(self, _, args) -> None:
        hidden, index, weight = args
        for e in index.unique().tolist():
            token, place = torch.where(index == e)
            read = hidden[token]
            gate, up = nn.functional.linear(read, self.experts.gate_up_proj[e]).chunk(2, dim=-1)
            share = weight[token, place, None].float()
            for total, x in ((self.gate_up, read), (self.down[e], self.experts.act_fn(gate) * up)):
                x = x.float() * share
                total.addmm_(x.T, x)
            self.count[e] += len(token)

    def moments(self) -> Dict[str, torch.Tensor]:
        """An expert that few tokens reached leans on the mean of all: that counts as many tokens as its matrix has columns."""
        inner, tokens = self.down.shape[-1], self.count.sum()
        mean = self.down.sum(0) / tokens
        return {"gate_up_proj": self.gate_up / tokens, "down_proj": (self.down + inner * mean) / (self.count + inner)[:, None, None]}


def watch(linears: Dict[str, nn.Linear], run) -> Dict[str, torch.Tensor]:
    """Second moments of the inputs of `linears` during `run`. Matrices that read the same tensor share one."""
    sums, count, now = {}, 0, {}

    def hook(name: str):
        def add(_, args) -> None:
            x = args[0]
            owner = now.setdefault(id(x), (name, x))[0]
            shared[name] = owner
            if owner != name:
                return
            flat = x.reshape(-1, x.shape[-1]).float()
            if name not in sums:
                sums[name] = torch.zeros(flat.shape[1], flat.shape[1], device=DEV)
            sums[name].addmm_(flat.T, flat)
        return add

    shared: Dict[str, str] = {}
    handles = [m.register_forward_pre_hook(hook(n)) for n, m in linears.items()]
    for tokens in run():
        count += tokens
        now.clear()
    for h in handles:
        h.remove()
    for s in sums.values():
        s.div_(count)
    return {n: sums[shared[n]] for n in linears}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True, nargs="+")
    ap.add_argument("--source", required=True)
    ap.add_argument("--text", required=True, help="JSON list of texts, from write_text.py")
    ap.add_argument("--length", type=int, required=True, help="tokens of each text to read")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--ridge", type=float, required=True, help="added to the diagonal of the statistics, as a share of its mean")
    ap.add_argument("--rates", nargs="+", help="JSON of tensor name to rate, for those that change; a token embedding can be named too")
    ap.add_argument("--tables", help="folder with the n-gram table, for a model that has one (pack_ngram_table.py)")
    ap.add_argument("--reuse", help="a pack this script made from the same original, text and ridge: matrices at the same rate are copied")
    ap.add_argument("--layers", type=int, help="stop after this many, to try the script")
    ap.add_argument("--out", required=True, nargs="+")
    args = ap.parse_args()
    if len(args.out) != len(args.pack_dir) or args.rates and len(args.rates) != len(args.out):
        ap.error("--pack-dir, --out and --rates need one entry for each size")

    with open(args.text, "rb") as f:
        made_with = {"source": args.source, "ridge": args.ridge, "length": args.length, "text": hashlib.sha256(f.read()).hexdigest()}
    sizes = [Size(*paths, made_with, args.reuse) for paths in zip(args.pack_dir, args.rates or [None] * len(args.out), args.out)]

    tok = load_tokenizer(args.source)
    with open(args.text, encoding="utf-8") as f:
        rows = [tok.encode(t, add_special_tokens=False)[: args.length] for t in json.load(f)]
    rows = [r for r in rows if len(r) == args.length]
    rows = torch.tensor(rows[: len(rows) // args.batch * args.batch])
    print(f"{rows.shape[0]} texts of {args.length} tokens", flush=True)

    model = StreamedModel(args.source, rows, args.batch, DEV, args.tables)

    def encode(name: str, weight: torch.Tensor, moment: torch.Tensor, rate: float) -> Dict[str, torch.Tensor]:
        return pack_tensor_trellis2d(weight, rate, DEV, col_rms=moment.diagonal().sqrt().cpu().numpy(),
                                     shared_col_scale=name.endswith(FUSED), second_moment=moment, ridge=args.ridge)

    def shard(file: str, matrices: Dict[str, tuple]) -> None:
        """The matrices, given as weight and moment, at the rate of every size. Two sizes that agree share the result."""
        made = {}
        for size in sizes:
            packed = {}
            for name, (weight, moment) in matrices.items():
                rate = size.rates.get(name, 16.0)
                if rate >= 16.0:
                    continue
                if (name, rate) not in made:
                    made[name, rate] = stored(args.reuse, size.ready[name]) if name in size.ready else encode(name, weight, moment, rate)
                packed[name] = made[name, rate]
            if packed:
                size.shard(file, packed)

    for i, (layer, names, run) in enumerate(model.steps()):
        if i == args.layers:
            break
        t0 = time.time()
        linears = {names[f"{n}.weight"]: m for n, m in layer.named_modules()
                   if isinstance(m, nn.Linear) and any(z.rates.get(names.get(f"{n}.weight"), 16.0) < 16.0 for z in sizes)}
        routed = {n: m for n, m in layer.named_modules() if isinstance(getattr(m, "gate_up_proj", None), nn.Parameter)}
        inputs = {n: ExpertInputs(m) for n, m in routed.items()}
        handles = [routed[n].register_forward_pre_hook(i_) for n, i_ in inputs.items()]
        moments = watch(linears, run)
        for h in handles:
            h.remove()
        t1 = time.time()
        shard(f"layer-{i:03d}.safetensors", {n: (m.weight.data, moments[n]) for n, m in linears.items()})
        for path, seen in inputs.items():
            for part, moment in seen.moments().items():
                name = names[f"{path}.{part}"]
                weight, made = getattr(routed[path], part).data, {}
                for size in sizes:
                    rate = size.rates[name]
                    if rate not in made:
                        made[rate] = (stored(args.reuse, size.ready[name]) if name in size.ready
                                      else pack_moe_trellis2d(weight, rate, DEV, second_moment=moment, ridge=args.ridge))
                    size.shard(f"layer-{i:03d}-{part}.safetensors", {name: made[rate]}, "moe_quantized")
        inputs.clear()
        del moments
        print(f"layer {i}: {len(linears)} matrices, statistics {t1 - t0:.0f} s, encoding {time.time() - t1:.0f} s", flush=True)

    # A model whose output head is the embedding has one matrix for both, encoded for what the head reads.
    head_name, head = model.head()
    head_name = head_name or model.embedding_name
    if args.layers is None and any(z.rates.get(head_name, 16.0) < 16.0 for z in sizes):
        moment = 0
        for x in model.outputs():
            flat = x.reshape(-1, x.shape[-1]).float()
            moment = moment + flat.T @ flat / rows.numel()
        shard("head.safetensors", {head_name: (head, moment)})
    name, made = model.embedding_name, {}
    for size in sizes:
        rate = size.rates.get(name, 16.0)
        if rate < 16.0 and name != head_name:
            if rate not in made:
                made[rate] = pack_tensor_trellis2d(model.embedding, rate, DEV)
            size.shard("embedding.safetensors", {name: made[rate]})
        size.finish(rows.numel(), whole=args.layers is None)


if __name__ == "__main__":
    main()

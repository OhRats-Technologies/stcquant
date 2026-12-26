#!/usr/bin/env python3
"""Encode the matrices of a pack again with error feedback, at the rates they have or at others.

  PYTHONPATH=. python scripts/pack/with_feedback.py --pack-dir P --source ORIGINAL --text TEXT.json --ridge 0.01 --out P2

The original model runs over the text one layer at a time, so it never has to fit in memory. Each matrix is encoded with
the second moment of its own inputs. What the pack does not quantize is copied from it.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import FUSED, pack_moe_trellis2d, pack_tensor_trellis2d  # noqa: E402
from water.runtime.streamed import StreamedModel  # noqa: E402

MANIFEST = "trellis2d_manifest.json"
DEV = torch.device("cuda")


class Writer:
    def __init__(self, out: str, manifest: dict) -> None:
        self.out, self.manifest, self.bytes = out, manifest, 0

    def shard(self, file: str, packed: Dict[str, Dict[str, torch.Tensor]], kind: str = "quantized") -> None:
        tensors = {}
        for name, parts in packed.items():
            keys = {k: f"{name}::{k}" for k in parts}
            tensors.update({keys[k]: v.contiguous() for k, v in parts.items()})
            rate = float(parts["rate"]) if kind == "quantized" else int(parts["meta"][4]) / 10
            self.manifest[kind][name] = {"shard": file, "rate": rate, "keys": keys}
        save_file(tensors, os.path.join(self.out, file))
        self.bytes += sum(v.numel() * v.element_size() for v in tensors.values())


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


def stored(folder: str, entry: dict) -> Dict[str, torch.Tensor]:
    with safe_open(os.path.join(folder, entry["shard"]), "pt") as f:
        return {k: f.get_tensor(full) for k, full in entry["keys"].items()}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--text", required=True, help="JSON list of texts, from write_text.py")
    ap.add_argument("--length", type=int, required=True, help="tokens of each text to read")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--ridge", type=float, required=True, help="added to the diagonal of the statistics, as a share of its mean")
    ap.add_argument("--rates", help="JSON of tensor name to rate, for those that change; a token embedding can be named too")
    ap.add_argument("--tables", help="folder with the n-gram table, for a model that has one (pack_ngram_table.py)")
    ap.add_argument("--reuse", help="a pack this script made from the same original, text and ridge: matrices at the same rate are copied")
    ap.add_argument("--layers", type=int, help="stop after this many, to try the script")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.pack_dir, MANIFEST), encoding="utf-8") as f:
        old = json.load(f)
    rates = {k: float(v["rate"]) for kind in ("quantized", "moe_quantized") for k, v in old[kind].items()}
    if args.rates:
        with open(args.rates, encoding="utf-8") as f:
            changed = json.load(f)
        unknown = [k for k in changed if k not in rates and k not in old["passthrough"]]
        if unknown:
            raise SystemExit(f"not in {args.pack_dir}: {unknown[:3]}")
        rates.update({k: float(v) for k, v in changed.items()})
    with open(args.text, "rb") as f:
        made_with = {"source": args.source, "ridge": args.ridge, "length": args.length, "text": hashlib.sha256(f.read()).hexdigest()}
    ready = {}
    if args.reuse:
        with open(os.path.join(args.reuse, MANIFEST), encoding="utf-8") as f:
            other = json.load(f)
        if {k: other["feedback"].get(k) for k in made_with} != made_with:
            raise SystemExit(f"{args.reuse} was made with {other['feedback']}, not {made_with}")
        ready = {k: v for k, v in other["quantized"].items() if float(v["rate"]) == rates[k]}
    os.makedirs(args.out)
    new = {**old, "quantized": {}, "moe_quantized": {}, "passthrough": dict(old["passthrough"]), "feedback": {**made_with, "tokens": 0}}
    writer = Writer(args.out, new)

    tok = AutoTokenizer.from_pretrained(args.source)
    with open(args.text, encoding="utf-8") as f:
        rows = [tok.encode(t, add_special_tokens=False)[: args.length] for t in json.load(f)]
    rows = [r for r in rows if len(r) == args.length]
    rows = torch.tensor(rows[: len(rows) // args.batch * args.batch])
    new["feedback"]["tokens"] = rows.numel()
    print(f"{rows.shape[0]} texts of {args.length} tokens", flush=True)

    model = StreamedModel(args.source, rows, args.batch, DEV, args.tables)

    def encode(name: str, weight: torch.Tensor, moment: torch.Tensor) -> Dict[str, torch.Tensor]:
        if name in ready:
            return stored(args.reuse, ready[name])
        return pack_tensor_trellis2d(weight, rates[name], DEV, col_rms=moment.diagonal().sqrt().cpu().numpy(),
                                     shared_col_scale=name.endswith(FUSED), second_moment=moment, ridge=args.ridge)

    done = set()
    for i, (layer, names, run) in enumerate(model.steps()):
        if i == args.layers:
            break
        t0 = time.time()
        linears = {names[f"{n}.weight"]: m for n, m in layer.named_modules()
                   if isinstance(m, nn.Linear) and rates.get(names.get(f"{n}.weight"), 16.0) < 16.0}
        routed = {n: m for n, m in layer.named_modules() if isinstance(getattr(m, "gate_up_proj", None), nn.Parameter)}
        inputs = {n: ExpertInputs(m) for n, m in routed.items()}
        handles = [routed[n].register_forward_pre_hook(i_) for n, i_ in inputs.items()]
        moments = watch(linears, run)
        for h in handles:
            h.remove()
        t1 = time.time()
        writer.shard(f"layer-{i:03d}.safetensors", {n: encode(n, m.weight.data, moments[n]) for n, m in linears.items()})
        done |= set(linears)
        for path, seen in inputs.items():
            for part, moment in seen.moments().items():
                name = names[f"{path}.{part}"]
                weight = getattr(routed[path], part).data
                writer.shard(f"layer-{i:03d}-{part}.safetensors", {name: pack_moe_trellis2d(
                    weight, rates[name], DEV, second_moment=moment, ridge=args.ridge)}, "moe_quantized")
        inputs.clear()
        del moments
        print(f"layer {i}: {len(linears)} matrices, statistics {t1 - t0:.0f} s, encoding {time.time() - t1:.0f} s", flush=True)

    head = next((k for k in rates if k.endswith("lm_head.weight") and rates[k] < 16.0), None)
    if head and args.layers is None:
        moment = 0
        for x in model.outputs():
            flat = x.reshape(-1, x.shape[-1]).float()
            moment = moment + flat.T @ flat / rows.numel()
        writer.shard("head.safetensors", {head: encode(head, model.head()[1], moment)})
        done.add(head)
    embed_name = model.embedding_name
    if rates.get(embed_name, 16.0) < 16.0:
        writer.shard("embedding.safetensors", {embed_name: pack_tensor_trellis2d(model.embedding, rates[embed_name], DEV)})
        new["passthrough"].pop(embed_name, None)
        done.add(embed_name)

    kept: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    left = sorted(set(old["quantized"]) - done)
    for name in left:
        kept[name] = stored(args.pack_dir, old["quantized"][name])
    if kept:
        writer.shard("kept.safetensors", kept)
    print(f"copied unchanged: {len(left)} matrices {left[:4]}", flush=True)
    plain = {}
    for name, shard in new["passthrough"].items():
        with safe_open(os.path.join(args.pack_dir, shard), "pt") as f:
            plain[name] = f.get_tensor(name)
        new["passthrough"][name] = "plain.safetensors"
    save_file(plain, os.path.join(args.out, "plain.safetensors"))
    if args.layers is None and set(new["moe_quantized"]) != set(old["moe_quantized"]):
        raise SystemExit("some experts of the old pack were not encoded")
    for file in os.listdir(args.pack_dir):
        if file != MANIFEST and not file.endswith(".safetensors") and os.path.isfile(os.path.join(args.pack_dir, file)):
            with open(os.path.join(args.pack_dir, file), "rb") as src, open(os.path.join(args.out, file), "wb") as dst:
                dst.write(src.read())
    with open(os.path.join(args.out, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(new, f)
    total = writer.bytes + sum(v.numel() * v.element_size() for v in plain.values())
    print(f"{total / 1e9:.2f} GB in {args.out}")


if __name__ == "__main__":
    main()

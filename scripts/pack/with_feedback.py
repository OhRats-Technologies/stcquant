#!/usr/bin/env python3
"""Encode the matrices of a pack again with error feedback, at the rates they have or at others.

  PYTHONPATH=. python scripts/pack/with_feedback.py --pack-dir P --source ORIGINAL --text TEXT.json --ridge 0.01 --out P2

The original model runs over the text one layer at a time, so it never has to fit in memory. Each matrix is encoded with
the second moment of its own inputs. Experts and everything the pack does not quantize are copied from it.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from typing import Dict, List

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import FUSED, pack_tensor_trellis2d  # noqa: E402

MANIFEST = "trellis2d_manifest.json"
DEV = torch.device("cuda")
LAYER = re.compile(r"^(?!.*(?:vis|audio)).*?\blayers\.(\d+)\.(.+)$")


class Source:
    def __init__(self, folder: str) -> None:
        self.folder = folder
        with open(os.path.join(folder, "model.safetensors.index.json"), encoding="utf-8") as f:
            self.files = json.load(f)["weight_map"]

    def read(self, name: str) -> torch.Tensor:
        with safe_open(os.path.join(self.folder, self.files[name]), "pt") as f:
            return f.get_tensor(name)

    def only(self, suffix: str) -> str:
        found = [k for k in self.files if k.endswith(suffix) and not re.search("vis|audio", k) and not LAYER.match(k)]
        if len(found) != 1:
            raise SystemExit(f"{self.folder} has {len(found)} tensors that end in {suffix}, not one")
        return found[0]


class Seen(Exception):
    """Ends the forward pass once every layer's arguments are known."""


class Recorder(nn.Module):
    """Stands in for a layer, to learn what the model passes to it."""

    def __init__(self, layer: nn.Module, last: bool) -> None:
        super().__init__()
        self.layer, self.last, self.kwargs = layer, last, None

    def forward(self, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        self.kwargs = kwargs
        if self.last:
            raise Seen
        return hidden


class Writer:
    def __init__(self, out: str, manifest: dict) -> None:
        self.out, self.manifest, self.bytes = out, manifest, 0

    def shard(self, file: str, packed: Dict[str, Dict[str, torch.Tensor]]) -> None:
        tensors = {}
        for name, parts in packed.items():
            keys = {k: f"{name}::{k}" for k in parts}
            tensors.update({keys[k]: v.contiguous() for k, v in parts.items()})
            self.manifest["quantized"][name] = {"shard": file, "rate": float(parts["rate"]), "keys": keys}
        save_file(tensors, os.path.join(self.out, file))
        self.bytes += sum(v.numel() * v.element_size() for v in tensors.values())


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
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--text", required=True, help="JSON list of texts, from write_text.py")
    ap.add_argument("--length", type=int, required=True, help="tokens of each text to read")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--ridge", type=float, required=True, help="added to the diagonal of the statistics, as a share of its mean")
    ap.add_argument("--rates", help="JSON of tensor name to rate, for those that change; a token embedding can be named too")
    ap.add_argument("--layers", type=int, help="stop after this many, to try the script")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(os.path.join(args.pack_dir, MANIFEST), encoding="utf-8") as f:
        old = json.load(f)
    rates = {k: float(v["rate"]) for k, v in old["quantized"].items()}
    if args.rates:
        with open(args.rates, encoding="utf-8") as f:
            changed = json.load(f)
        unknown = [k for k in changed if k not in rates and k not in old["passthrough"]]
        if unknown:
            raise SystemExit(f"not in {args.pack_dir}: {unknown[:3]}")
        rates.update({k: float(v) for k, v in changed.items()})
    os.makedirs(args.out)
    new = {**old, "quantized": {}, "passthrough": dict(old["passthrough"]), "feedback": {"ridge": args.ridge, "tokens": 0}}
    writer, source = Writer(args.out, new), Source(args.source)

    tok = AutoTokenizer.from_pretrained(args.source)
    with open(args.text, encoding="utf-8") as f:
        rows = [tok.encode(t, add_special_tokens=False)[: args.length] for t in json.load(f)]
    rows = [r for r in rows if len(r) == args.length]
    rows = torch.tensor(rows[: len(rows) // args.batch * args.batch])
    new["feedback"]["tokens"] = rows.numel()
    print(f"{rows.shape[0]} texts of {args.length} tokens", flush=True)

    config = AutoConfig.from_pretrained(args.source)
    text = config.get_text_config()
    text._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text, dtype=torch.bfloat16)
    inner = model.model
    # What a module computes from the config has no value on the meta device: build those parts for real.
    inner.rotary_emb = type(inner.rotary_emb)(text).to(DEV)
    embed_name = source.only("embed_tokens.weight")
    embedding = source.read(embed_name).to(torch.bfloat16)
    finish = getattr(inner.embed_tokens, "embed_norm", None)
    if finish is not None and any(True for _ in finish.parameters()):
        finish.to_empty(device=DEV)
        finish.load_state_dict({n: source.read(source.only(f"embed_norm.{n}")) for n, _ in finish.named_parameters()})
    batches: List[torch.Tensor] = []
    for ids in rows.split(args.batch):
        h = embedding[ids].to(DEV)
        batches.append((h if finish is None else finish(h)).cpu())
    count = len(inner.layers)
    stands = nn.ModuleList(Recorder(l, i == count - 1) for i, l in enumerate(inner.layers))
    layers, inner.layers = list(inner.layers), stands
    try:
        inner(inputs_embeds=batches[0].to(DEV), use_cache=False)
    except Seen:
        pass
    passed = [s.kwargs for s in stands]

    by_layer = defaultdict(dict)
    for name in source.files:
        m = LAYER.match(name)
        if m:
            by_layer[int(m[1])][m[2]] = name

    def encode(name: str, weight: torch.Tensor, moment: torch.Tensor) -> Dict[str, torch.Tensor]:
        return pack_tensor_trellis2d(weight, rates[name], DEV, col_rms=moment.diagonal().sqrt().cpu().numpy(),
                                     shared_col_scale=name.endswith(FUSED), second_moment=moment, ridge=args.ridge)

    done = set()
    for i, layer in enumerate(layers[: args.layers]):
        t0 = time.time()
        layer.to_empty(device=DEV)
        layer.load_state_dict({k: source.read(n) for k, n in by_layer[i].items()})
        linears = {by_layer[i][f"{n}.weight"]: m for n, m in layer.named_modules()
                   if isinstance(m, nn.Linear) and rates.get(by_layer[i].get(f"{n}.weight"), 16.0) < 16.0}

        def run():
            for b, hidden in enumerate(batches):
                out = layer(hidden.to(DEV), **passed[i])
                batches[b] = (out[0] if isinstance(out, tuple) else out).cpu()
                yield hidden.shape[0] * hidden.shape[1]

        moments = watch(linears, run)
        t1 = time.time()
        writer.shard(f"layer-{i:03d}.safetensors", {n: encode(n, m.weight.data, moments[n]) for n, m in linears.items()})
        done |= set(linears)
        layer.to("meta")
        del moments
        torch.cuda.empty_cache()
        print(f"layer {i}: {len(linears)} matrices, statistics {t1 - t0:.0f} s, encoding {time.time() - t1:.0f} s", flush=True)

    head = next((k for k in rates if k.endswith("lm_head.weight") and rates[k] < 16.0), None)
    if head and args.layers is None:
        inner.norm.to_empty(device=DEV)
        inner.norm.load_state_dict({n: source.read(source.only(f".norm.{n}")) for n, _ in inner.norm.named_parameters()})
        width = batches[0].shape[-1]
        moment = torch.zeros(width, width, device=DEV)
        for hidden in batches:
            x = inner.norm(hidden.to(DEV)).reshape(-1, width).float()
            moment.addmm_(x.T, x)
        writer.shard("head.safetensors", {head: encode(head, source.read(head), moment / rows.numel())})
        done.add(head)
    if rates.get(embed_name, 16.0) < 16.0:
        writer.shard("embedding.safetensors", {embed_name: pack_tensor_trellis2d(embedding, rates[embed_name], DEV)})
        new["passthrough"].pop(embed_name, None)
        done.add(embed_name)

    kept: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    left = sorted(set(old["quantized"]) - done)
    for name in left:
        entry = old["quantized"][name]
        with safe_open(os.path.join(args.pack_dir, entry["shard"]), "pt") as f:
            kept[name] = {k: f.get_tensor(full) for k, full in entry["keys"].items()}
    if kept:
        writer.shard("kept.safetensors", kept)
    print(f"copied unchanged: {len(left)} matrices {left[:4]}", flush=True)
    plain = {}
    for name, shard in new["passthrough"].items():
        with safe_open(os.path.join(args.pack_dir, shard), "pt") as f:
            plain[name] = f.get_tensor(name)
        new["passthrough"][name] = "plain.safetensors"
    save_file(plain, os.path.join(args.out, "plain.safetensors"))
    if old["moe_quantized"]:
        raise SystemExit("this pack has experts, which this script does not copy yet")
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

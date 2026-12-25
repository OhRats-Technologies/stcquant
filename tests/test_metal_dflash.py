#!/usr/bin/env python3
"""Check the Metal DFlash-2 drafter against `water/runtime/dflash2.py` on the CPU, on the same packed weights and hidden states.

  PYTHONPATH=. python tests/test_metal_dflash.py --pack-dir PACK --drafter DRAFT --ids ids.npy --out result.json

The Metal model runs first and is freed before the CPU model decodes its weights, so both fit in 16 GB.
"""
import argparse
import gc
import json
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.codecs.cpu_reference import PackReader, load_codebooks  # noqa: E402
from water.models.muse_reference import PREFIX, packed_product  # noqa: E402
from water.targets.metal_parity import compare_logits  # noqa: E402


def on_metal(args: argparse.Namespace, ids: np.ndarray, taps_of: list) -> dict:
    from water.metal.dflash import MetalDFlash
    from water.metal.muse import MetalMuse

    m = MetalMuse(args.pack_dir, 4096, check_tokens=16, prompt_tokens=128, ring_rows=2560, packed_cache=False, taps=taps_of,
                  tuning_cache=args.tuning_cache, log=lambda line: None)
    drafter, taps, n = MetalDFlash(args.drafter, m, args.tuning_cache), [], len(ids) - 1
    at = 0
    while at < n:
        batch = m.prompt if n - at >= m.prompt.tokens else m.check
        part = ids[at:min(n, at + batch.tokens)].tolist()
        m.run(batch, part, at)
        taps.append(np.frombuffer(m.be.host_view(batch.taps), np.float16).reshape(batch.tokens, -1)[: len(part)].copy())
        drafter.ingest(batch, at, range(len(part)))
        at += len(part)
    guesses, scores = (x.copy() for x in drafter.draft(int(ids[-1]), n))
    logits = np.stack([m.raw_logits(m.check, row) for row in range(16)])
    times = []
    for _ in range(5):
        drafter._draft.replay()
        m.be.synchronize()
        times.append(m.be.last_gpu_seconds * 1e3)
    return {"taps": np.concatenate(taps), "guesses": guesses, "scores": scores, "logits": logits, "draft_ms": float(np.median(times))}


@torch.no_grad()
def on_cpu(args: argparse.Namespace, ids: np.ndarray, taps: np.ndarray) -> np.ndarray:
    stub = types.ModuleType("cuda.bindings")  # `water/runtime/dflash2.py` imports CUDA but does not need it on the CPU
    stub.driver = None
    sys.modules.update({"cuda": types.ModuleType("cuda"), "cuda.bindings": stub})
    from water.runtime import dflash2

    # The CPU path of the fused convolution lacks an import; this is the same formula, from the same module.
    dflash2.fused_grouped_dynamic_conv_bf16 = dflash2._grouped_dynamic_conv
    pack, target, books = PackReader(args.drafter), PackReader(args.pack_dir), load_codebooks()
    config = {**pack.config, "dflash_config": {k: v for k, v in pack.config["dflash_config"].items() if k != "selector_rank"}}
    with torch.device("meta"):
        oracle = dflash2.DFlash2DraftModel(config)

    class Streamed(torch.nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return packed_product(pack, self.name, books, x)

    for name, module in list(oracle.named_modules()):
        if isinstance(module, torch.nn.Linear):
            parent, _, leaf = name.rpartition(".")
            setattr(oracle.get_submodule(parent), leaf, Streamed(name))
    for name, _ in list(oracle.named_parameters()):
        parent, _, leaf = name.rpartition(".")
        setattr(oracle.get_submodule(parent), leaf, torch.nn.Parameter(pack.passthrough(name).float()))
    oracle.rotary_emb = type(oracle.rotary_emb)(config["head_dim"], theta=config["rope_parameters"]["rope_theta"])
    oracle.ingest_target_features(torch.from_numpy(taps).float()[None])
    embedding = target.passthrough(PREFIX + "embed_tokens.weight")
    kept = {}

    def head(h: torch.Tensor) -> torch.Tensor:
        kept["logits"] = packed_product(target, "lm_head", books, h)
        return kept["logits"]

    oracle.draft_tree(int(ids[-1]), embed_fn=lambda t: embedding[t].float(), lm_head_fn=head)
    return kept["logits"][0].numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--tuning-cache", default=os.path.expanduser("~/.cache/ohrats-water/metal-dev/muse_tuning.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = np.load(args.ids)
    with open(os.path.join(args.drafter, "config.json")) as f:
        taps_of = json.load(f)["dflash_config"]["target_layer_ids"]
    got = on_metal(args, ids, taps_of)
    gc.collect()
    want = on_cpu(args, ids, got["taps"])
    result = {**compare_logits(list(zip(want[1:], got["logits"][1:]))), "context_tokens": len(ids) - 1, "draft_ms": got["draft_ms"],
              "best_guesses_agree": bool((got["scores"] == -np.sort(-got["logits"], -1)[:, : got["scores"].shape[1]]).all()
                                         and (np.take_along_axis(got["logits"], got["guesses"].astype(np.int64), -1) == got["scores"]).all())}
    print(json.dumps(result, indent=1))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    sys.exit(not (result["pass"] and result["best_guesses_agree"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""KL and best-token agreement of packs with their original, which runs one layer at a time and need not fit in memory.

  PYTHONPATH=. python scripts/eval/pack_kl.py ORIGINAL --packs NAME=DIR ... --text TEST.parquet --reference REF.pt --out RESULT.json

Protocol of the published Muse comparison: two pieces of 2,048 tokens from the start of WikiText-2 test, and
the predictions in the second half of each. The packs run on the kernels that serve them.
"""

import argparse
import gc
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.runtime.generic_runner import GenericWaterRunner  # noqa: E402
from water.runtime.streamed import StreamedModel  # noqa: E402
from water.runtime.tokenizer import load_tokenizer  # noqa: E402

DEV = torch.device("cuda")
LENGTH, FIRST = 2048, 1024


def tokens(folder: str, parquet: str, pieces: int) -> torch.Tensor:
    import pyarrow.parquet as pq

    text = "".join(pq.read_table(parquet)["text"].to_pylist())
    ids = load_tokenizer(folder).encode(text)
    return torch.tensor(ids[: pieces * LENGTH]).view(pieces, LENGTH)


@torch.no_grad()
def reference(folder: str, ids: torch.Tensor, tables: Optional[str]) -> torch.Tensor:
    model = StreamedModel(folder, ids, 1, DEV, tables)
    for _, _, run in model.steps():
        for _ in run():
            pass
    head = model.head()[1].to(DEV, torch.bfloat16)
    # Muse scales and caps its logits; both are in the config and the serving kernels do the same.
    scale = getattr(model.inner.config, "output_multiplier", None)
    cap = getattr(model.inner.config, "final_logit_softcapping", None)
    out = []
    for hidden in model.outputs():
        logits = F.linear(hidden[0, FIRST : LENGTH - 1], head).float()
        if scale:
            logits = logits * scale
        if cap:
            logits = torch.tanh(logits / cap) * cap
        out.append(F.log_softmax(logits, -1).cpu())
    return torch.stack(out)


@torch.no_grad()
def score(folder: str, ids: torch.Tensor, want: torch.Tensor, tables: Optional[str], decoded: bool) -> dict:
    if decoded:
        found = iter(reference(folder, ids, tables))
    else:
        runner = GenericWaterRunner(folder, max_seq_len=LENGTH, text_only=True, source_dir=tables)
        found = (F.log_softmax(runner.forward_logits(piece[None].to(DEV))[0, FIRST : LENGTH - 1].float(), -1) for piece in ids)
    kl, same = [], []
    for got, ref in zip(found, want):
        got = got.to(DEV)
        ref = ref.to(DEV)
        kl.append((ref.exp() * (ref - got)).sum(-1))
        same.append(ref.argmax(-1) == got.argmax(-1))
    kl, same = torch.cat(kl), torch.cat(same).float()
    size = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder) if f.endswith(".safetensors"))
    return {"gb": round(size / 1e9, 3), "kl": round(float(kl.mean()), 5), "kl_standard_error": round(float(kl.std() / len(kl) ** 0.5), 5),
            "kl_p99": round(float(kl.quantile(0.99)), 4), "top1": round(100 * float(same.mean()), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("--packs", nargs="*", default=[], help="NAME=DIR")
    ap.add_argument("--text", required=True)
    ap.add_argument("--pieces", type=int, default=2)
    ap.add_argument("--reference", required=True, help="written when it does not exist")
    ap.add_argument("--tables", help="folder with the n-gram table, for a model that has one (pack_ngram_table.py)")
    ap.add_argument("--decoded", action="store_true", help="run the packs' decoded weights in the original model's code, not on the serving kernels")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = tokens(args.original, args.text, args.pieces)
    if not os.path.isfile(args.reference):
        torch.save({"ids": ids, "logprobs": reference(args.original, ids, args.tables).half()}, args.reference)
        gc.collect()
        torch.cuda.empty_cache()
    saved = torch.load(args.reference)
    if not torch.equal(saved["ids"], ids):
        raise SystemExit(f"{args.reference} is for other tokens")
    want = F.log_softmax(saved["logprobs"].float(), -1)
    nll = -want.gather(-1, ids[:, FIRST + 1 :, None]).mean()
    result = {"tokens": want.shape[0] * want.shape[1], "original_perplexity": round(float(nll.exp()), 4), "packs": {}}
    if os.path.isfile(args.out):
        with open(args.out, encoding="utf-8") as f:
            result["packs"] = json.load(f)["packs"]
    print(json.dumps({k: v for k, v in result.items() if k != "packs"}), flush=True)
    for name, folder in (p.split("=", 1) for p in args.packs):
        # A process for each pack: its end gives back all of the GPU's memory.
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as one:
            result["packs"][name] = one.submit(score, folder, ids, want, args.tables, args.decoded).result()
        print(name, json.dumps(result["packs"][name]), flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

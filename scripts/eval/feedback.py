#!/usr/bin/env python3
"""What error feedback buys: KL of one model packed with and without it, at the same rates.

  PYTHONPATH=. python scripts/eval/feedback.py MODEL_DIR --rates 2,3,4 --ridges 0.01,0.1 --text TEST.parquet --out RESULT.json

The statistics come from text that the model writes itself. Every arm decodes the packed bytes with the CPU reference's
arithmetic and runs in transformers, so the kernels play no part.
"""

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.cpu_reference import decode_tiles, load_codebooks  # noqa: E402
from water.codecs.rht import get_rht_perm, largest_pow2_divisor, rht_inv  # noqa: E402
from water.codecs.trellis2d.encode import pack_tensor_trellis2d  # noqa: E402

DEV = torch.device("cuda")


@torch.no_grad()
def own_text(model, sequences: int, length: int) -> torch.Tensor:
    """Text sampled from the model, starting from random tokens of its vocabulary."""
    torch.manual_seed(0)
    first = torch.randint(0, model.get_input_embeddings().weight.shape[0] * 3 // 4, (sequences, 1), device=DEV)
    return model.generate(first, attention_mask=torch.ones_like(first), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                          max_new_tokens=length - 1, min_new_tokens=length - 1, pad_token_id=0)


@torch.no_grad()
def second_moments(model, layers: Dict[str, torch.nn.Linear], text: torch.Tensor) -> Dict[str, torch.Tensor]:
    sums = {n: torch.zeros(m.in_features, m.in_features, device=DEV) for n, m in layers.items()}

    def hook(name):
        def add(_, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            sums[name].addmm_(x.T, x)
        return add

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in layers.items()]
    for row in text.split(4):
        model(row)
    for h in handles:
        h.remove()
    return {n: s / text.numel() for n, s in sums.items()}


@torch.no_grad()
def unpack(packed: Dict[str, torch.Tensor]) -> torch.Tensor:
    n, k, seed = (int(v) for v in packed["shape"])
    code = torch.from_numpy(decode_tiles(packed["W_packed"].numpy(), float(packed["rate"]), load_codebooks().get(float(packed["rate"]))))
    code = code[:n, :k].to(DEV) * packed["row_eff_scale"].float().to(DEV)[:, None]
    plain = rht_inv(code, largest_pow2_divisor(k), seed).index_select(1, get_rht_perm(k, DEV, seed + 31)[1])
    return plain / packed["col_scale"].float().to(DEV) if "col_scale" in packed else plain


@torch.no_grad()
def compare(model, want: Dict[str, torch.Tensor], texts: Dict[str, torch.Tensor]) -> dict:
    out = {}
    for name, ids in texts.items():
        kl = same = count = 0.0
        for i, row in enumerate(ids):
            got = F.log_softmax(model(row[None].to(DEV)).logits[0].float(), -1)
            ref = want[name][i].to(DEV).float()
            kl += float((ref.exp() * (ref - got)).sum()); same += float((ref.argmax(-1) == got.argmax(-1)).sum()); count += len(row)
        out[name] = {"kl": round(kl / count, 5), "top1": round(100 * same / count, 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--rates", required=True)
    ap.add_argument("--ridges", required=True)
    ap.add_argument("--text", required=True, help="WikiText-2 test parquet")
    ap.add_argument("--sequences", type=int, required=True, help="of 512 tokens for the statistics")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).to(DEV).eval()
    wiki = [t for t in pq.read_table(args.text)["text"].to_pylist() if len(t.strip()) > 40]
    code = "".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(os.path.dirname(json.__file__), "*.py"))))
    texts = {n: torch.tensor(tok.encode(t, add_special_tokens=False)[: 8 * 512]).view(8, 512) for n, t in (("wikitext", "\n\n".join(wiki[len(wiki) // 2 :])), ("code", code))}
    with torch.no_grad():
        want = {n: [F.log_softmax(model(row[None].to(DEV)).logits[0].float(), -1).cpu() for row in ids] for n, ids in texts.items()}
    skip = ("lm_head", "embed", "visual", "vision")
    layers = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and min(m.weight.shape) >= 128 and not any(s in n for s in skip)}
    t0 = time.time(); text = own_text(model, args.sequences, 512); t1 = time.time(); moments = second_moments(model, layers, text)
    print(f"{len(layers)} layers, {text.numel()} own tokens in {t1 - t0:.0f} s, statistics in {time.time() - t1:.0f} s", flush=True)
    original = {n: m.weight.data.cpu().clone() for n, m in layers.items()}
    result = {"model": os.path.basename(args.model_dir.rstrip("/")), "own_tokens": text.numel(), "arms": []}
    arms = [("plain", None), ("scales", None)] + [("feedback", float(r)) for r in args.ridges.split(",")]
    for rate in (float(r) for r in args.rates.split(",")):
        for kind, ridge in arms:
            t0, loss = time.time(), 0.0
            for n, m in layers.items():
                w, h = original[n].to(DEV).float(), moments[n]
                rms = None if kind == "plain" else h.diagonal().sqrt().cpu().numpy()
                packed = pack_tensor_trellis2d(w, rate, DEV, col_rms=rms, second_moment=h if kind == "feedback" else None, ridge=ridge or 0.0)
                got = unpack(packed)
                e = got - w
                loss += float(((e @ h) * e).sum() / ((w @ h) * w).sum()) / len(layers)
                m.weight.data.copy_(got)
            row = {"rate": rate, "arm": kind, "ridge": ridge, "relative_output_error": round(loss, 5), **compare(model, want, texts), "pack_s": round(time.time() - t0)}
            print(json.dumps(row), flush=True)
            result["arms"].append(row)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

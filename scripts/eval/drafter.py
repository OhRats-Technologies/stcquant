#!/usr/bin/env python3
"""How many guesses of a drafter the model accepts, and how fast the pair writes.

  PYTHONPATH=. python scripts/eval/drafter.py PACK DRAFTER [--source-dir DIR] [--tokens 256] [--out RESULT.json]

Greedy answers to fixed prompts. The text does not depend on the drafter, so runs with several drafters compare directly.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.serving.chat import _render_chat_prompt  # noqa: E402
from water.serving.engine import WaterEngine  # noqa: E402

PROMPTS = {
    "code": "Write a Python class for a least recently used cache, with comments.",
    "code edit": "Rewrite this function with type hints and a docstring:\ndef f(a, b):\n    r = []\n    for x in a:\n        if x in b:\n            r.append(x)\n    return r",
    "math": "A train leaves at 9:40 and travels 210 km at 84 km/h. When does it arrive? Show each step.",
    "prose": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "explain": "Explain how vaccines train the immune system, for a curious teenager.",
    "list": "List twelve European capitals with their country and river, as a Markdown table.",
    "portuguese": "Explique em portugues como funciona a fotossintese.",
    "json": "Return a JSON object describing three fictional employees with name, age, role and skills.",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("drafter", nargs="?", help="without one, the speed of the model alone")
    ap.add_argument("--source-dir")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--out")
    args = ap.parse_args()
    engine = WaterEngine(args.pack, args.drafter, device=torch.device("cuda"), max_seq_len=4096, source_dir=args.source_dir)
    rows = {}
    for name, text in PROMPTS.items():
        ids = _render_chat_prompt(engine.tokenizer, [{"role": "user", "content": text}], [], {})
        ids = engine.tokenizer.encode(ids, add_special_tokens=False) if isinstance(ids, str) else list(ids)
        count, stats = 0, {}
        for tokens, stats in engine.generate_stream(ids, max_new_tokens=args.tokens):
            count += len(tokens)
        rows[name] = {"tokens": count, "steps": stats["steps"], "decode_s": round(stats["decode_s"], 3)}
    total = {k: sum(r[k] for r in rows.values()) for k in ("tokens", "steps", "decode_s")}
    result = {
        "pack": args.pack, "drafter": args.drafter, "gpu": torch.cuda.get_device_name(),
        "drafter_bytes": sum(e.stat().st_size for e in os.scandir(args.drafter) if e.name.endswith(".safetensors")) if args.drafter else 0,
        "gpu_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "tokens_per_step": round(total["tokens"] / total["steps"], 3),
        "tok_s": round(total["tokens"] / total["decode_s"], 1), "prompts": rows,
    }
    print(json.dumps(result))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Text for the statistics of `with_feedback.py`, sampled from a language model. No dataset is involved.

  PYTHONPATH=. python scripts/pack/write_text.py MODEL_DIR --texts 384 --tokens 640 --batch 100 --out TEXT.json
"""

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--texts", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True, help="of each text")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).to("cuda").eval()
    torch.manual_seed(0)
    first = torch.randint(0, len(tok) * 3 // 4, (args.texts, 1), device="cuda")
    texts = []
    for start in first.split(args.batch):
        ids = model.generate(start, attention_mask=torch.ones_like(start), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                             max_new_tokens=args.tokens, min_new_tokens=args.tokens, pad_token_id=0)
        texts += tok.batch_decode(ids, skip_special_tokens=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(texts, f)


if __name__ == "__main__":
    main()

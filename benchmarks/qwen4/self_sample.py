#!/usr/bin/env python3
"""Sample the token contexts used by the Fisher probe and the route-flip model.

Token 0 of each 2,048-token chunk is the first evaluation token. Token t+1 is drawn
from the BF16 model's next-token distribution at position t of the evaluation chunk
(one-step samples from the stored reference logits, seed 2027). No labels and no other
corpus enter, but each sample is conditioned on the evaluation prefix, so the contexts
are not independent of the evaluation text. A fully autoregressive sample removes that
dependence.

Output: benchmarks/results/qwen4_self_tokens.npz with `token_ids` of shape (2, 2048).
"""
import os
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF_DIR = "/models/Qwen4-35B-A3B-f2bp-eval"


@torch.no_grad()
def main():
    t0 = time.time()
    ids = torch.load(os.path.join(REF_DIR, "wt_ids.pt"), map_location="cpu")
    ref = torch.load(os.path.join(REF_DIR, "wt_ref_logits_3090.pt"), map_location="cpu", weights_only=False)
    chunks = []
    torch.manual_seed(2027)
    for ci in range(2):
        probs = torch.softmax(ref[ci].to("cuda", dtype=torch.float32), dim=-1)
        sampled = torch.multinomial(probs, 1).squeeze(-1).cpu()
        seq = torch.empty(2048, dtype=torch.long)
        seq[0] = ids[0, ci * 2048]
        seq[1:] = sampled
        chunks.append(seq[None, :])
        del probs, sampled
        torch.cuda.empty_cache()
        print(f"[self-sample] chunk {ci} at {time.time() - t0:.1f}s", flush=True)
    token_ids = torch.cat(chunks, dim=0)
    np.savez(os.path.join(ROOT, "benchmarks", "results", "qwen4_self_tokens.npz"), token_ids=token_ids.numpy())


if __name__ == "__main__":
    main()

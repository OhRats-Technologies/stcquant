#!/usr/bin/env python3
"""Diagnostic p_self sample from uncompressed BF16 next-token logits."""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.run_qwen4_pself_routing import routing_counts_from_tokens

REF_DIR = "/models/Qwen4-35B-A3B-f2bp-eval"


@torch.no_grad()
def main():
    t0 = time.time()
    ids = torch.load(os.path.join(REF_DIR, "wt_ids.pt"), map_location="cpu")
    ref = torch.load(os.path.join(REF_DIR, "wt_ref_logits_3090.pt"), map_location="cpu", weights_only=False)
    chunks = []
    torch.manual_seed(2027)
    for ci in range(2):
        # Sample next tokens from uncompressed BF16 next-token distribution at each position.
        logits = ref[ci].to("cuda", dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs, 1).squeeze(-1).cpu()
        seq = torch.empty(2048, dtype=torch.long)
        seq[0] = ids[0, ci * 2048]
        seq[1:] = sampled
        chunks.append(seq[None, :])
        del logits, probs, sampled
        torch.cuda.empty_cache()
        print(f"[pself-ref] sampled chunk {ci} at {time.time() - t0:.1f}s", flush=True)
    token_ids = torch.cat(chunks, dim=0)
    np.savez(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_tokens.npz"),
             token_ids=token_ids.numpy())
    counts, mass, p_iso = routing_counts_from_tokens(token_ids)
    p_self = (counts.astype(np.float64) + 0.25) / (counts.sum(axis=1, keepdims=True) + 0.25 * 256)
    wt_counts = np.load(os.path.join(ROOT, "benchmarks", "results", "qwen4_piso_vs_wt_routing.npz"))["wt_counts"]
    corrs, logcorrs = [], []
    for L in range(40):
        wt_p = (wt_counts[L].astype(np.float64) + 0.25) / (wt_counts[L].sum() + 0.25 * 256)
        corrs.append(float(np.corrcoef(p_self[L], wt_p)[0, 1]))
        logcorrs.append(float(np.corrcoef(np.log(p_self[L] + 1e-6), np.log(wt_p + 1e-6))[0, 1]))
    out = {
        "tokens": int(token_ids.numel()),
        "generator": "uncompressed BF16 next-token logits sampled per position",
        "self_vs_wt_pearson_mean": float(np.mean(corrs)),
        "self_vs_wt_pearson_median": float(np.median(corrs)),
        "self_vs_wt_log_pearson_mean": float(np.mean(logcorrs)),
        "per_layer_self_vs_wt_pearson": [round(x, 4) for x in corrs],
        "seconds": time.time() - t0,
    }
    np.savez(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing.npz"),
             p_self=p_self, counts=counts, mass=mass, p_iso=p_iso)
    json.dump(out, open(os.path.join(ROOT, "benchmarks", "results", "qwen4_pself_ref_routing_audit.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()

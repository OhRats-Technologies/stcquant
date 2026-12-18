#!/usr/bin/env python3
"""Single source for the Qwen4-35B-A3B Pareto wall.

Reads the measured runs (benchmarks/results/qwen4_breakthrough_matched_2046.json), the
ideal-codec ceiling and attribution, and the matched Unsloth GGUF baselines. Writes
benchmarks/results/qwen4_pareto_wall.json with:
  wall_kl / wall_top1  runs on the KL or Top-1 frontier, with their recipe
  superseded           every other run, with the frontier run that dominates it
  ideal_ceiling        same-bytes Gaussian test-channel codec per size (headroom)
  attribution          headroom per component (routed, engram, trunk)
  unsloth_matched      matched-protocol GGUF baselines
  floors               cross-kernel exact BF16 disagreement (Dead End #70)
All metrics are on the matched 2,046-token protocol against the stored BF16 reference,
except ideal-ceiling deltas, which are paired against the in-run BF16 path.
"""
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RECIPE = ("size_gb", "routed_gb", "engram_gb", "trunk_gb", "r_eng", "trunk_profile", "exact_prefix_k", "plan_hist")


def main():
    runs = json.load(open(os.path.join(R, "qwen4_breakthrough_matched_2046.json")))
    ceil = json.load(open(os.path.join(R, "qwen4_ideal_codec_ceiling.json")))
    attr = json.load(open(os.path.join(R, "qwen4_ideal_codec_attribution.json")))
    pts = sorted((x for x in runs["results"] if "matched_kl_mean" in x), key=lambda x: (x["size_gb"], x["matched_kl_mean"]))

    tol = 0.01  # GB: runs within 10 MB count as the same size

    def frontier(key, better):
        """Runs that no other run matches or beats at equal or smaller size."""
        out = []
        for x in pts:
            if not any(y is not x and y["size_gb"] <= x["size_gb"] + tol and
                       (better(y[key], x[key]) or (y[key] == x[key] and y["size_gb"] < x["size_gb"] - tol))
                       for y in pts):
                out.append(x)
        return out

    wall_kl = frontier("matched_kl_mean", lambda a, b: a < b)
    wall_t1 = frontier("matched_top1_agreement", lambda a, b: a > b)
    on_wall = {x["name"] for x in wall_kl + wall_t1}

    def entry(x):
        e = {k: x[k] for k in RECIPE if k in x}
        e.update(name=x["name"], kl=x["matched_kl_mean"], top1=x["matched_top1_agreement"],
                 ppl=x.get("matched_ppl_quant"))
        return e

    superseded = []
    for x in pts:
        if x["name"] in on_wall:
            continue
        dom = [w for w in wall_kl if w["size_gb"] <= x["size_gb"] + tol and w["matched_kl_mean"] <= x["matched_kl_mean"]]
        superseded.append({"name": x["name"], "size_gb": x["size_gb"], "kl": x["matched_kl_mean"],
                           "dominated_by": dom[-1]["name"] if dom else None})

    out = {
        "protocol": runs["protocol"],
        "wall_kl": [entry(x) for x in wall_kl],
        "wall_top1": [entry(x) for x in wall_t1],
        "superseded": superseded,
        "ideal_ceiling": ceil["rows"],
        "attribution": attr.get("attribution", []),
        "unsloth_matched": runs["unsloth_matched_reference"],
        "floors": {
            "cross_kernel_bf16": {"h200_vs_3090_ref": {"kl": 0.02424, "top1": 0.9335},
                                  "3090_ref_vs_inrun": {"kl": 0.02390, "top1": 0.9291},
                                  "h200_ref_vs_inrun": {"kl": 0.02308, "top1": 0.9296},
                                  "source": "docs/dead_ends/trellis_and_codebooks.md #70"},
        },
    }
    path = os.path.join(R, "qwen4_pareto_wall.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wall_kl={len(wall_kl)} wall_top1={len(wall_t1)} superseded={len(superseded)} -> {path}")
    for x in out["wall_kl"]:
        print(f"  {x['size_gb']:6.2f} GB  KL={x['kl']:.5f}  Top1={x['top1']*100:6.2f}%  {x['name']}")


if __name__ == "__main__":
    main()

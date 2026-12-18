#!/usr/bin/env python3
"""Download and run matched 2,046-token llama-perplexity evaluations for Unsloth
low-end (UD-IQ2_XS, UD-Q2_K_XL, UD-Q3_K_XL) and high-end (UD-Q8_K_XL) tiers on CPU,
updating qwen4_breakthrough_matched_2046.json and regenerating f2bp_vs_unsloth.{png,svg}
after each completed tier.
"""
import glob
import json
import os
import subprocess
import sys
import time
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = "/home/fer/.cache/unsloth_qwen4"
REPO_ID = "unsloth/Qwen4-35B-A3B-GGUF"
TIERS = [
    ("UD-IQ2_XS", "IQ2_XS"),
    ("UD-Q2_K_XL", "Q2_K_XL"),
    ("UD-Q3_K_XL", "Q3_K_XL"),
    ("UD-Q8_K_XL", "Q8_K_XL"),
]
MATCHED_JSON = os.path.join(ROOT, "benchmarks", "results", "qwen4_breakthrough_matched_2046.json")


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs("/tmp/opencode", exist_ok=True)

    for tier, short in TIERS:
        t0 = time.time()
        tier_dir = os.path.join(CACHE, tier)
        os.makedirs(tier_dir, exist_ok=True)
        files = [
            f"{tier}/Qwen4-35B-A3B-{tier}-00001-of-00002.gguf",
            f"{tier}/Qwen4-35B-A3B-{tier}-00002-of-00002.gguf",
        ]
        print(f"[sweep] === {tier}: downloading {len(files)} shards ===", flush=True)
        local_paths = []
        for fn in files:
            p = hf_hub_download(
                repo_id=REPO_ID,
                filename=fn,
                local_dir=CACHE,
            )
            local_paths.append(p)
        total_bytes = sum(os.path.getsize(p) for p in local_paths)
        print(f"[sweep] {tier}: ready ({total_bytes/1e9:.3f} GB) in {time.time()-t0:.1f}s", flush=True)

        # Run matched llama-perplexity on CPU
        cmd = [
            sys.executable,
            os.path.join(ROOT, "benchmarks", "run_unsloth_gguf_matched.py"),
            "--model", local_paths[0],
            "--name", short,
            "--threads", "16",
            "--ngl", "0",
        ]
        print(f"[sweep] {tier}: running llama-perplexity...", flush=True)
        proc = subprocess.run(cmd, check=False)
        res_path = os.path.join(ROOT, "benchmarks", "results", f"qwen4_unsloth_matched_{short}.json")
        if proc.returncode != 0 or not os.path.exists(res_path):
            print(f"[sweep] {tier}: FAILED (rc={proc.returncode})", flush=True)
            continue
        res = json.load(open(res_path))
        if res.get("kl_mean") is None or res.get("top1_percent") is None:
            print(f"[sweep] {tier}: missing parsed metrics: {res}", flush=True)
            continue

        # Update matched frontier JSON
        data = json.load(open(MATCHED_JSON))
        data.setdefault("unsloth_matched_reference", {})[tier] = {
            "size_gb": round(total_bytes / 1e9, 3),
            "matched_kl_mean": res["kl_mean"],
            "matched_top1_percent": res["top1_percent"],
        }
        json.dump(data, open(MATCHED_JSON, "w"), indent=1)
        print(
            f"[sweep] {tier}: UPDATED {MATCHED_JSON} | {total_bytes/1e9:.3f}G "
            f"KL={res['kl_mean']:.5f} Top1={res['top1_percent']:.3f}% ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # Regenerate plot
        subprocess.run(["/usr/bin/python3", os.path.join(ROOT, "benchmarks", "plot_f2bp_ladder.py")], check=False)

    print("[sweep] ALL TIERS COMPLETE", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run llama-perplexity KLD against the local HF WikiText reference logits file."""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_REF = "/home/fer/.cache/qwen4_wikitext_hfref_llama_logits.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="first split GGUF path")
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=-1)
    ap.add_argument("--ngl", type=int, default=0)
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    binary = "/home/fer/.cache/llama.cpp/build/bin/llama-perplexity"
    if not os.path.exists(binary):
        binary = "llama-perplexity"
    cmd = [
        binary, "-m", args.model, "-c", "2048", "-b", "2048",
        "-t", str(args.threads), "-ngl", str(args.ngl), "--load-mode", "mmap",
        "--lazy-mode", "on", "--kl-divergence", "--kl-divergence-base", args.ref,
        "-ot", "per_layer_token_embd=CPU", "--no-warmup",
    ]
    if args.chunks >= 0:
        cmd += ["--chunks", str(args.chunks)]
    t0 = time.time()
    log_path = args.log or f"/tmp/opencode/llama_kl_{args.name}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    text = open(log_path).read()
    print(text[-5000:], flush=True)
    kld = re.search(r"Mean\s+KLD:\s+([0-9.]+)", text)
    top = re.search(r"Mean\s+Top(?:-1|[- ]same)[^:]*:\s+([0-9.]+)", text)
    # fallback parse from summary lines if label differs
    tops = re.findall(r"Same top p:\s+([0-9.]+)\s*±", text)
    out = {
        "name": args.name,
        "model": args.model,
        "ref": args.ref,
        "returncode": proc.returncode,
        "seconds": time.time() - t0,
        "kl_mean": float(kld.group(1)) if kld else None,
        "top1_percent": float(tops[-1]) if tops else None,
        "log": log_path,
        "command": cmd,
    }
    print(json.dumps(out, indent=1), flush=True)
    outp = os.path.join(ROOT, "benchmarks", "results", f"qwen4_unsloth_matched_{args.name}.json")
    json.dump(out, open(outp, "w"), indent=1)
    print("Saved", outp, flush=True)


if __name__ == "__main__":
    main()

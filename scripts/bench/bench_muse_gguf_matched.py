#!/usr/bin/env python3
"""Pipelined WikiText-2 KLD + Top-1 benchmark: Water Quants vs Unsloth GGUFs & Official NVFP4.

- Uses `/home/fer/.cache/llama.cpp/build/bin/llama-perplexity` (supports `inkling2` + `muse-glimmer`).
- Reuses `/home/fer/.cache/muse_wikitext_hfref_llama_logits.bin` (2x2048 -> 2,046 held-out WikiText-2 tokens).
- Overlaps network I/O and GPU compute: prefetches GGUF `i+1` in a background thread while
  `llama-perplexity` evaluates GGUF `i` on the RTX 3090, deleting GGUF `i` right after scoring.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess
import time
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF_BIN = "/home/fer/.cache/muse_wikitext_hfref_llama_logits.bin"
OUT_JSON = os.path.join(ROOT, "benchmarks", "results", "muse_glimmer_matched_baselines.json")
GGUF_DIR = "/home/fer/.cache/muse_gguf_eval"

LLAMA_BIN_DIR = "/home/fer/.cache/llama.cpp/build/bin"
LLAMA_PERPLEXITY = os.path.join(LLAMA_BIN_DIR, "llama-perplexity")

UNSLOTH_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
GGUFS = [
    ("NVFP4",      "Muse-Glimmer-1.5-30B-NVFP4.gguf"),
    ("UD-Q4_K_XL", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
    ("UD-IQ4_XS",  "Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"),
    ("UD-Q3_K_XL", "Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf"),
    ("UD-Q2_K_XL", "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"),
    ("UD-IQ2_XXS", "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"),
]


def _download_gguf(name: str, fname: str) -> str:
    t0 = time.time()
    print(f"[prefetch] Downloading {UNSLOTH_REPO}/{fname} ...", flush=True)
    path = hf_hub_download(repo_id=UNSLOTH_REPO, filename=fname, local_dir=GGUF_DIR)
    print(f"[prefetch] {name} ready ({os.path.getsize(path)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return path


def _cleanup_gguf(local_path: str):
    try:
        if os.path.islink(local_path):
            real = os.path.realpath(local_path)
            os.remove(local_path)
            if os.path.isfile(real):
                os.remove(real)
        elif os.path.isfile(local_path):
            os.remove(local_path)
    except Exception as e:
        print(f"  [warn] cleanup {local_path}: {e}", flush=True)


def run_llama_kld(name: str, gguf_path: str) -> dict:
    size_gb = os.path.getsize(gguf_path) / 1e9
    log_path = f"/tmp/muse_llama_kl_{name}.log"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    cmd = [
        LLAMA_PERPLEXITY,
        "-m", gguf_path,
        "-c", "2048", "-b", "2048",
        "-t", "12", "-ngl", "99",
        "--kl-divergence", "--kl-divergence-base", REF_BIN,
        "--no-warmup",
    ]
    t0 = time.time()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    text = open(log_path, errors="replace").read()

    if proc.returncode != 0 and ("out of memory" in text.lower() or "failed to allocate" in text.lower()):
        print(f"  [retry] {name} OOM at -ngl 99, retrying with -ngl 40 ...", flush=True)
        cmd[cmd.index("99")] = "40"
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        text = open(log_path, errors="replace").read()

    kld_m = re.search(r"Mean\s+KLD:\s+([0-9.]+)", text)
    p99_m = re.search(r"99\.0%\s+KLD:\s+([0-9.]+)", text)
    p999_m = re.search(r"99\.9%\s+KLD:\s+([0-9.]+)", text)
    tops = re.findall(r"Same top p:\s+([0-9.]+)\s*±", text)

    res = {
        "name": name,
        "text_size_gb": round(size_gb, 3),
        "total_with_bf16_mmproj_gb": round(size_gb + 3.85, 3),
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "kl_mean": float(kld_m.group(1)) if kld_m else None,
        "kl_p99": float(p99_m.group(1)) if p99_m else None,
        "kl_p999": float(p999_m.group(1)) if p999_m else None,
        "top1_percent": float(tops[-1]) if tops else None,
        "log": log_path,
    }
    print(
        f"  [gguf] {name:10s} | text={size_gb:5.2f} GB (+3.85G vis={size_gb+3.85:5.2f} GB) | "
        f"KL={res['kl_mean']} | p99={res['kl_p99']} | p99.9={res['kl_p999']} | top1={res['top1_percent']}% | "
        f"rc={proc.returncode} ({res['seconds']}s)",
        flush=True,
    )
    if proc.returncode != 0:
        print(text[-1000:], flush=True)
    return res


def main():
    assert os.path.isfile(REF_BIN), f"Missing {REF_BIN}"
    assert os.path.isfile(LLAMA_PERPLEXITY), f"Missing {LLAMA_PERPLEXITY}"
    os.makedirs(GGUF_DIR, exist_ok=True)

    results = {}
    if os.path.isfile(OUT_JSON):
        results = json.load(open(OUT_JSON))
    results.setdefault("gguf_matched", {})

    todo = [
        (name, fname) for name, fname in GGUFS
        if results["gguf_matched"].get(name, {}).get("kl_mean") is None
    ]
    if not todo:
        print("[DONE] All GGUFs already scored.", flush=True)
        return

    with ThreadPoolExecutor(max_workers=1) as dl_pool:
        # Kick off first download
        cur_fut = dl_pool.submit(_download_gguf, todo[0][0], todo[0][1])

        for idx, (name, fname) in enumerate(todo):
            local_path = cur_fut.result()
            # Immediately prefetch next GGUF in background while GPU scores current GGUF
            if idx + 1 < len(todo):
                cur_fut = dl_pool.submit(_download_gguf, todo[idx + 1][0], todo[idx + 1][1])
            else:
                cur_fut = None

            res = run_llama_kld(name, local_path)
            results["gguf_matched"][name] = res
            with open(OUT_JSON + ".tmp", "w") as f:
                json.dump(results, f, indent=2)
            os.replace(OUT_JSON + ".tmp", OUT_JSON)
            _cleanup_gguf(local_path)

    print(f"[DONE] Saved matched GGUF results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

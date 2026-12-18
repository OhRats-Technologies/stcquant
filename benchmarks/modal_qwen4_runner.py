"""Modal runner for the checkpointed Qwen4-35B-A3B matched-protocol experiments.

Runs one of the layer-checkpointed runners unchanged on a cloud GPU:
  benchmarks/run_qwen4_ideal_codec_ceiling.py   (--attribute for per-component paths)
  benchmarks/run_qwen4_calibrated_routing.py
Each runner takes --art-dir and resumes from <art-dir>/latest.pt, which this wrapper
keeps on a Modal Volume and commits after every layer, so a preempted container
restarts at most one layer back. Both runners score against their own in-run BF16
path, so the cloud kernels need no matching reference file.

Volumes are mounted at the paths the harness hardcodes:
  qwen4-weights  -> /models/Qwen4-35B-A3B            (Qwen/Qwen4-35B-A3B from the Hub)
  qwen4-eval     -> /models/Qwen4-35B-A3B-f2bp-eval  (uploaded once from this machine)
  stcquant-runs  -> /runs                            (art dirs and result JSON)

One-time setup, then a run:
  modal volume create qwen4-weights && modal volume create qwen4-eval && modal volume create stcquant-runs
  modal volume put qwen4-eval /models/Qwen4-35B-A3B-f2bp-eval/ /
  modal run benchmarks/modal_qwen4_runner.py::download_weights
  modal run --detach benchmarks/modal_qwen4_runner.py::run --script run_qwen4_ideal_codec_ceiling.py --args "--attribute"
  modal volume get stcquant-runs <run-name>/ ./artifacts/
"""
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

import modal

REPO_LOCAL = pathlib.Path(__file__).resolve().parents[1]
REPO = "/root/stcquant"
RUNS = "/runs"
HF_REPO = "Qwen/Qwen4-35B-A3B"

# Versions match .venv-qwen4 (benchmarks/README.md).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "triton==3.9.0",
        "transformers==5.26.0",
        "flash-linear-attention==0.6.2",
        "safetensors",
        "numpy",
        "huggingface_hub",
        "matplotlib",
    )
    .run_commands("ln -sf $(command -v python) /usr/bin/python3")
    .add_local_dir(
        REPO_LOCAL,
        REPO,
        ignore=[
            ".git", ".lake", ".venv*", "artifacts", "paper", "STCQuant", "**/__pycache__",
            ".env", "**/*.pt", "**/*.png", "**/*.svg", "**/*.gguf",
        ],
    )
)

weights = modal.Volume.from_name("qwen4-weights", create_if_missing=True)
evalv = modal.Volume.from_name("qwen4-eval", create_if_missing=True)
runs = modal.Volume.from_name("stcquant-runs", create_if_missing=True)
app = modal.App("stcquant-qwen4", image=image)


@app.function(volumes={"/models/Qwen4-35B-A3B": weights}, timeout=4 * 3600, cpu=8)
def download_weights():
    from huggingface_hub import HfApi, snapshot_download

    snapshot_download(HF_REPO, local_dir="/models/Qwen4-35B-A3B", max_workers=16)
    weights.commit()
    # Hub LFS hashes, to compare against the local checkpoint the eval files came from.
    info = HfApi().model_info(HF_REPO, files_metadata=True)
    rows = [f"{s.lfs.sha256}  {s.rfilename}" for s in info.siblings if s.lfs]
    return f"revision {info.sha}\n" + "\n".join(sorted(rows, key=lambda r: r.split()[1]))


@app.function(
    gpu="A100-80GB",
    volumes={"/models/Qwen4-35B-A3B": weights, "/models/Qwen4-35B-A3B-f2bp-eval": evalv, RUNS: runs},
    timeout=8 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
    memory=96 * 1024,
)
def run(script: str, args: str = "", name: str = ""):
    name = name or pathlib.Path(script).stem
    art = pathlib.Path(RUNS) / name
    art.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": REPO, "TRITON_DEFAULT_FP_FUSION": "1",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    cmd = [sys.executable, "-u", f"{REPO}/benchmarks/{script}", "--art-dir", str(art), *shlex.split(args)]
    t_start = time.time()
    log = open(art / "run.log", "a")
    proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    ck = art / "latest.pt"
    last = ck.stat().st_mtime if ck.exists() else 0.0
    while proc.poll() is None:
        time.sleep(20)
        if ck.exists() and ck.stat().st_mtime > last:
            last = ck.stat().st_mtime
            runs.commit()
    log.close()
    for res in (pathlib.Path(REPO) / "benchmarks" / "results").glob("*.json"):
        if res.stat().st_mtime > t_start:  # only results this run wrote
            shutil.copy2(res, art / res.name)
    runs.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"{script} exited with {proc.returncode}; resumable from {ck}")

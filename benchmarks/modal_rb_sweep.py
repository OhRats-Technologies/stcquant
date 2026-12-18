"""Modal runner for the checkpointed 2 GB to 34 GB rb sweep.

Volumes are mounted at the exact paths the local harness hardcodes, so the
research scripts run unchanged:
  qwen4-weights  -> /models/Qwen4-35B-A3B            (Qwen/Qwen4-35B-A3B from the Hub)
  qwen4-eval     -> /models/Qwen4-35B-A3B-f2bp-eval  (uploaded once from this machine)
  stcquant-runs  -> <repo>/artifacts/rb_sweep_2g_34g (per-layer checkpoints, results)

Resume contract: the sweep resumes from the highest existing layer_XX.pt. The
watcher commits the volume after every new layer and keeps only the two newest
layer files, so a preempted or crashed container restarts at most one layer back.

Usage (one-time setup, then the run):
  modal volume create qwen4-weights && modal volume create qwen4-eval && modal volume create stcquant-runs
  modal volume put qwen4-eval /models/Qwen4-35B-A3B-f2bp-eval/ /
  modal run benchmarks/modal_rb_sweep.py::download_weights
  modal run --detach benchmarks/modal_rb_sweep.py::rb_sweep
  modal volume get stcquant-runs results/ ./artifacts/rb_sweep_2g_34g/
"""
import os
import pathlib
import shutil
import subprocess
import sys
import time

import modal

REPO_LOCAL = pathlib.Path(__file__).resolve().parents[1]
REPO = "/root/stcquant"
ART = f"{REPO}/artifacts/rb_sweep_2g_34g"
HF_REPO = "Qwen/Qwen4-35B-A3B"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "triton==3.9.0",
        "transformers==5.26.0",
        "safetensors",
        "numpy",
        "huggingface_hub",
        "matplotlib",
    )
    # The sweep calls /usr/bin/python3 for its plot step.
    .run_commands("ln -sf $(command -v python) /usr/bin/python3")
    .add_local_dir(
        REPO_LOCAL,
        REPO,
        ignore=[
            ".git", ".lake", "artifacts", "paper", "STCQuant", "**/__pycache__",
            ".env", "**/*.pt", "**/*.png", "**/*.svg", "**/*.gguf",
        ],
    )
)

weights = modal.Volume.from_name("qwen4-weights", create_if_missing=True)
evalv = modal.Volume.from_name("qwen4-eval", create_if_missing=True)
runs = modal.Volume.from_name("stcquant-runs", create_if_missing=True)
app = modal.App("stcquant-rb-sweep", image=image)


@app.function(volumes={"/models/Qwen4-35B-A3B": weights}, timeout=4 * 3600, cpu=8)
def download_weights():
    from huggingface_hub import HfApi, snapshot_download

    snapshot_download(HF_REPO, local_dir="/models/Qwen4-35B-A3B", max_workers=16)
    weights.commit()
    # Record the Hub LFS hashes so the local reference checkpoint can be compared.
    info = HfApi().model_info(HF_REPO, files_metadata=True)
    rows = [f"{s.lfs.sha256}  {s.rfilename}" for s in info.siblings if s.lfs]
    return f"revision {info.sha}\n" + "\n".join(sorted(rows, key=lambda r: r.split()[1]))


def _layer_files(ckpt: pathlib.Path):
    return sorted(ckpt.glob("layer_[0-9][0-9].pt"))


@app.function(
    gpu="A100-80GB",
    volumes={
        "/models/Qwen4-35B-A3B": weights,
        "/models/Qwen4-35B-A3B-f2bp-eval": evalv,
        ART: runs,
    },
    timeout=8 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
    memory=96 * 1024,
)
def rb_sweep():
    ckpt = pathlib.Path(ART) / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": REPO, "TRITON_DEFAULT_FP_FUSION": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-u", f"{REPO}/benchmarks/run_qwen4_rb_sweep_2g_to_34g.py"],
        cwd=REPO, env=env,
    )
    seen = {p.name for p in _layer_files(ckpt)}
    while proc.poll() is None:
        time.sleep(20)
        files = _layer_files(ckpt)
        if {p.name for p in files} - seen:
            for old in files[:-2]:
                old.unlink()
            runs.commit()
            seen = {p.name for p in _layer_files(ckpt)}
    if proc.returncode != 0:
        runs.commit()
        raise RuntimeError(f"sweep exited with {proc.returncode}; resumable from {sorted(seen)[-1:] }")
    out = pathlib.Path(ART) / "results"
    out.mkdir(exist_ok=True)
    for name in ("qwen4_breakthrough_matched_2046.json", "f2bp_vs_unsloth_2g_to_34g.png"):
        src = pathlib.Path(REPO) / "benchmarks" / "results" / name
        if src.exists():
            shutil.copy2(src, out / name)
    runs.commit()

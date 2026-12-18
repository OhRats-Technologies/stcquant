#!/usr/bin/env python3
"""Cloud-portable, checkpoint-resumable wrapper for the 2 GB to 34 GB rb_0.03 sweep.

Designed for Hugging Face Jobs (`hf jobs run`) with Hub checkpoint sync so crashes
or preemptions resume from the last completed layer without recomputing earlier layers.
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def sync_from_hub(repo_id: str, local_dir: str, token: str | None):
    if not repo_id:
        return
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            token=token,
            ignore_patterns=["*.tmp"],
        )
        print(f"[hf-sync] pulled checkpoints from {repo_id} -> {local_dir}", flush=True)
    except Exception as exc:
        print(f"[hf-sync] initial pull skipped ({exc})", flush=True)


def push_to_hub(repo_id: str, local_dir: str, commit_message: str, token: str | None):
    if not repo_id:
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=commit_message,
        )
        print(f"[hf-sync] pushed {local_dir} -> {repo_id} ({commit_message})", flush=True)
    except Exception as exc:
        print(f"[hf-sync] push warning ({exc})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", default=os.environ.get("HF_CKPT_REPO", ""),
                    help="Private HF dataset repo ID for checkpoint sync (e.g. abert036/qwen4-rb-sweep-ckpts)")
    ap.add_argument("--art-dir", default=os.environ.get("RB_ART_DIR", os.path.join(ROOT, "artifacts/rb_sweep_2g_34g")))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    os.makedirs(args.art_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.art_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    sync_from_hub(args.hf_repo, args.art_dir, token)

    if args.dry_run:
        done = sorted(f for f in os.listdir(ckpt_dir) if f.endswith(".pt"))
        print(f"[dry-run] ckpt_dir={ckpt_dir} existing_layers={len(done)} hf_repo={args.hf_repo!r}")
        return

    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    script = os.path.join(ROOT, "benchmarks/run_qwen4_rb_sweep_2g_to_34g.py")

    proc = subprocess.Popen([sys.executable, script], env=env)
    last_uploaded = -1
    try:
        while proc.poll() is None:
            done_layers = [
                int(fn[6:8]) for fn in os.listdir(ckpt_dir)
                if fn.startswith("layer_") and fn.endswith(".pt")
            ]
            latest = max(done_layers) if done_layers else -1
            if latest > last_uploaded and (latest % 4 == 0 or latest == 39):
                push_to_hub(args.hf_repo, args.art_dir, f"checkpoint layer {latest:02d}", token)
                last_uploaded = latest
            time.sleep(30)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)

    push_to_hub(args.hf_repo, args.art_dir, "final rb_0.03 sweep artifacts", token)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

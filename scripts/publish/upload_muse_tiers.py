#!/usr/bin/env python3
"""Checkpointed, retry-safe uploader for Muse-Glimmer Water tiers to OhRats/Muse-Glimmer-1.5-30B-Water."""
import argparse
import os
import time
from huggingface_hub import HfApi

REPO_ID = "OhRats/Muse-Glimmer-1.5-30B-Water"


def upload_with_retry(api: HfApi, local_dir: str, tier: str, retries: int = 8):
    for attempt in range(retries):
        try:
            api.upload_folder(
                folder_path=local_dir,
                path_in_repo=tier,
                repo_id=REPO_ID,
                repo_type="model",
                ignore_patterns=["*.meta.json", "*.tmp", ".uploaded*"],
                commit_message=f"Upload {tier} Water checkpoint for Muse-Glimmer-1.5-30B",
            )
            return
        except Exception as e:
            if attempt + 1 >= retries:
                raise
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            wait_s = 180 * (attempt + 1) if is_429 else 20 * (attempt + 1)
            print(f"[upload retry {attempt+1}/{retries}] {tier}: {e} (sleep {wait_s}s)", flush=True)
            time.sleep(wait_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/home/fer/water_muse_out")
    ap.add_argument("--tiers", required=True, help="Comma-separated tier dirs, e.g. water-24g,water-20g")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)

    for spec in [t.strip() for t in args.tiers.split(",") if t.strip()]:
        if ":" in spec:
            local_name, remote_name = spec.split(":", 1)
        else:
            local_name = remote_name = spec
        local_dir = os.path.join(args.out_root, local_name)
        manifest = None
        for mname in ("trellis2d_manifest.json", "water_manifest.json"):
            cand = os.path.join(local_dir, mname)
            if os.path.isfile(cand):
                manifest = cand
                break
        if manifest is None:
            print(f"[upload] SKIP {local_name}: missing manifest in {local_dir}", flush=True)
            continue
        mtime = f"{os.path.getmtime(manifest):.2f}"
        marker = os.path.join(local_dir, f".uploaded_mtime_{remote_name}")
        if os.path.isfile(marker) and open(marker).read().strip() == mtime:
            print(f"[upload] SKIP {local_name} -> {remote_name}: already uploaded (mtime={mtime})", flush=True)
            continue
        t0 = time.time()
        print(f"[upload] pushing {local_name} -> {REPO_ID}/{remote_name} ...", flush=True)
        upload_with_retry(api, local_dir, remote_name)
        with open(marker, "w") as f:
            f.write(mtime + "\n")
        print(f"[upload] {remote_name} done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

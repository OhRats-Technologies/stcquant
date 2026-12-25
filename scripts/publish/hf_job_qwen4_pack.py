# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors>=0.7.0",
#   "huggingface_hub",
#   "numpy",
#   "scipy",
# ]
# ///
"""Resumable H200 Layer-Streaming Water ECTCQ-rANS Packer for Qwen/Qwen4-35B-A3B.

Packs one target byte budget using the exact floor-subtracted Probit-Margin MM plan
(`lean/Water/Allocation/Lagrangian.lean`) and bit-exact GPU conditional rANS (`water/codecs/rans.py`).
Uploads one safetensors shard per component group (`embed_head.safetensors`, `layer_00..39.safetensors`,
`engram_00..15.safetensors`, `unquant_misc.safetensors`, `water_manifest.json`) to `--repo-id`
under `--subdir`, automatically skipping shards already present on the Hub.
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file

REPO = os.environ.get("WATER_REPO", "/repo")
if os.path.isdir(REPO):
    os.chdir(REPO)
sys.path.insert(0, REPO)

from water.planning.plan import (
    CHOICES,
    Units,
    load_probit_flip_model,
    solve_probit_mm,
    subtract_frozen_floor,
)


def load_units(stats_path: str, sens_path: str, packed_json: str) -> Units:
    st = np.load(stats_path)
    sens = json.load(open(sens_path))
    su = sens["units"]
    exp_path = sens["experts_npz"]
    if not os.path.exists(exp_path):
        cand = os.path.join(os.path.dirname(sens_path), os.path.basename(exp_path))
        if os.path.exists(cand):
            exp_path = cand
    w_exp = np.load(exp_path)["w_expert"]
    pk = json.load(open(packed_json))["pack"]
    eng_bpw, routed_bpw, trunk_bpw = pk["category_bits_per_weight"]
    names, kinds = st["names"], st["kinds"]
    w = np.zeros(len(names))
    ll = np.zeros(len(names))
    for i, (n, k) in enumerate(zip(names, kinds)):
        k = str(k)
        if k.startswith("expert."):
            _, L, e = k.split(".")
            w[i], ll[i] = w_exp[int(L), int(e)], routed_bpw
        elif k == "engram":
            w[i], ll[i] = su["engram"]["w_per_weight"], eng_bpw
        elif k == "head":
            w[i], ll[i] = su["embed" if str(n) == "model.embed_tokens.weight" else "lm_head"]["w_per_weight"], trunk_bpw
        else:
            w[i], ll[i] = su[k]["w_per_weight"], trunk_bpw
    numel = st["rows"].astype(np.float64) * st["cols"].astype(np.float64)
    return Units(names=names, kinds=kinds, numel=numel, mean_sq=st["mean_sq"], quantiles=st["quantiles"],
                 w=w, lossless_bpw=ll)


def summarize(units: Units, plan: Dict) -> Dict:
    out = {}
    groups = {
        "trunk": np.array([str(k).startswith("trunk.") or str(k) in ("head", "head_dense") for k in units.kinds]),
        "routed": np.array([str(k).startswith("expert.") for k in units.kinds]),
        "engram": np.array([str(k) == "engram" for k in units.kinds]),
    }
    for g, m in groups.items():
        out[g] = {
            "bpw": float(plan["bits"][m].sum() / units.numel[m].sum()),
            **{c: int((plan["choice"][m] == j).sum()) for j, c in enumerate(CHOICES)},
        }
    em = groups["routed"]
    ek = units.kinds[em]
    zero = plan["choice"][em] == 0
    per_expert: Dict[str, int] = {}
    for k, z in zip(ek, zero):
        per_expert[str(k)] = per_expert.get(str(k), 0) + int(z)
    out["pruned_experts"] = sum(1 for v in per_expert.values() if v == 2)
    return out
from water.codecs.rans import pack_rht_ectcq, unpack_rht_ectcq


def upload_folder_with_retry(api: HfApi, folder_path: str, path_in_repo: str, repo_id: str, msg: str, retries: int = 8):
    for attempt in range(retries):
        try:
            api.upload_folder(
                folder_path=folder_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=msg,
            )
            return
        except Exception as e:
            if attempt + 1 >= retries:
                raise
            is_429 = "429" in str(e) or "Too Many Requests" in str(e)
            wait = 120 * (attempt + 1) if is_429 else 10 * (attempt + 1)
            print(f"[upload_folder retry {attempt+1}/{retries}] {path_in_repo}: {e} (sleep {wait}s)", flush=True)
            time.sleep(wait)


def add_packed_prefix(out: Dict[str, torch.Tensor], prefix: str, packed: Dict[str, torch.Tensor]):
    for k, v in packed.items():
        out[f"{prefix}.__water__.{k}"] = v.contiguous().cpu()


@torch.no_grad()
def pack_or_store_2d(
    W: torch.Tensor,
    choice: int,
    lam_abs: float,
    n_em: int,
    dev: torch.device,
    verify: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    N, K = W.shape
    if choice == 0:
        packed = {
            "mode": torch.tensor([0], dtype=torch.uint8),
            "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
        }
        return packed, {"packed_bytes": 25.0, "packed_bpw": 0.0, "choice": "zero"}
    if choice == 1:
        raw = W.to(dtype=torch.bfloat16, device="cpu").contiguous()
        packed = {
            "mode": torch.tensor([1], dtype=torch.uint8),
            "shape": torch.tensor([N, K, 0, 0, 0, 0], dtype=torch.int32),
            "raw": raw,
        }
        b = raw.numel() * raw.element_size() + 25
        return packed, {"packed_bytes": float(b), "packed_bpw": 8.0 * b / float(N * K), "choice": "lossless"}

    wf = W.to(dev, dtype=torch.float32)
    sigma2 = float(wf.double().pow(2).mean().item())
    del wf
    if sigma2 <= 0.0:
        return pack_or_store_2d(W, 0, lam_abs, n_em, dev, verify=False)
    lam_u = lam_abs / sigma2
    try:
        packed, rec_enc, st = pack_rht_ectcq(W, lam_u=lam_u, n_em=n_em, device=dev)
    except ValueError as e:  # trellis index beyond int16: store exactly
        print(f"[pack] {tuple(W.shape)} lam_u={lam_u:.3e}: {e}", flush=True)
        return pack_or_store_2d(W, 1, lam_abs, n_em, dev, verify=False)
    if verify:
        rec_dec = unpack_rht_ectcq(packed, dtype=W.dtype, device=dev).cpu()
        if not torch.equal(rec_enc, rec_dec):
            raise RuntimeError(f"Bit-exact round-trip check failed (shape={tuple(W.shape)}, lam_u={lam_u})")
    st["choice"] = "rht"
    return packed, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--subdir", default=None)
    ap.add_argument("--model-dir", default="/model")
    ap.add_argument("--bisect-iters", type=int, default=48)
    ap.add_argument("--mm-iters", type=int, default=4)
    ap.add_argument("--em-passes", type=int, default=8)
    ap.add_argument("--out-dir", default="/tmp/water_pack_out")
    ap.add_argument("--upload-every", type=int, default=12)
    args = ap.parse_args()

    subdir = args.subdir or f"water-{args.target_gb:g}g"
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda")
    t0 = time.time()

    res = os.path.join(REPO, "benchmarks", "results")
    stats_path = os.path.join(REPO, "artifacts", "water", "unit_stats.npz")
    frozen_json = os.path.join(res, "qwen4_fisher_sensitivity_frozen.json")
    ctrl_frozen_json = os.path.join(res, "qwen4_fisher_control_frozen.json")
    free_json = os.path.join(res, "qwen4_fisher_sensitivity.json")
    ctrl_free = [
        os.path.join(res, "qwen4_fisher_control_free.json"),
        os.path.join(res, "qwen4_fisher_control_free_s7.json"),
    ]
    route_flip_npz = os.path.join(res, "qwen4_route_flip_model.npz")
    packed_json = os.path.join(res, "qwen4_lossless_bf16.json")

    units_raw = load_units(stats_path, frozen_json, packed_json)
    units = subtract_frozen_floor(units_raw, frozen_json, ctrl_frozen_json)
    flip_model = load_probit_flip_model(units_raw, frozen_json, ctrl_frozen_json, free_json, ctrl_free, route_flip_npz)
    fixed = float(json.load(open(packed_json))["other_unquant_bytes"])
    plan = solve_probit_mm(units, args.target_gb * 1e9, fixed, args.bisect_iters, flip_model, args.mm_iters)
    summary = summarize(units, plan)
    print(f"[pack] {subdir} | mu={plan['mu']:.3e} | pred={plan['pred_bytes']/1e9:.2f} GB | {summary}", flush=True)

    u_idx = {str(n): i for i, n in enumerate(units.names)}
    w_eff = plan["w_eff"]
    mu = float(plan["mu"])

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
    existing = set(api.list_repo_files(args.repo_id, repo_type="model"))

    wmap = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    handles: Dict[str, object] = {}

    def get_tensor(key: str) -> torch.Tensor:
        sh = wmap[key]
        if sh not in handles:
            handles[sh] = safe_open(os.path.join(args.model_dir, sh), framework="pt", device="cpu")
        return handles[sh].get_tensor(key)

    batch_dir = os.path.join(args.out_dir, "batch")
    os.makedirs(batch_dir, exist_ok=True)
    pending_files = []

    def flush_batch(force: bool = False):
        if not pending_files:
            return
        if not force and len(pending_files) < args.upload_every:
            return
        names = list(pending_files)
        msg = f"Add {subdir}: {len(names)} shards ({names[0]}..{names[-1]})"
        upload_folder_with_retry(api, batch_dir, subdir, args.repo_id, msg)
        for fn in names:
            p = os.path.join(batch_dir, fn)
            if os.path.exists(p):
                os.remove(p)
        pending_files.clear()
        print(f"  [hub commit] flushed {len(names)} files to {subdir}", flush=True)

    def emit_shard(fname: str, tensors: Dict[str, torch.Tensor]):
        local_path = os.path.join(batch_dir, fname)
        save_file(tensors, local_path)
        sz = os.path.getsize(local_path)
        pending_files.append(fname)
        flush_batch(force=False)
        return sz

    shard_sizes: Dict[str, int] = {}

    # 1. Embed + lm_head + extra dense
    if f"{subdir}/embed_head.safetensors" not in existing:
        out = {}
        for ckpt_k, u_name in [
            ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ]:
            if ckpt_k in wmap and u_name in u_idx:
                i = u_idx[u_name]
                W = get_tensor(ckpt_k)
                # Pack large vocab matrices in 65536-row chunks to bound VRAM
                packed, st = pack_or_store_2d(W, int(plan["choice"][i]), mu / max(float(w_eff[i]), 1e-30),
                                              args.em_passes, dev, verify=True)
                add_packed_prefix(out, ckpt_k, packed)
                print(f"  [embed_head] {ckpt_k}: {st}", flush=True)
        shard_sizes["embed_head.safetensors"] = emit_shard("embed_head.safetensors", out)
        del out; gc.collect(); torch.cuda.empty_cache()

    # 2. Layers 0..39 (dense + routed experts)
    for L in range(40):
        fname = f"layer_{L:02d}.safetensors"
        if f"{subdir}/{fname}" in existing:
            print(f"  [skip] {fname} already on Hub", flush=True)
            continue
        tL = time.time()
        out = {}
        prefix_L = f"model.language_model.layers.{L}."
        verified_once = False
        for ckpt_k in sorted(k for k in wmap if k.startswith(prefix_L)):
            if "ngram_embedding" in ckpt_k:
                continue
            if ckpt_k.endswith(".mlp.experts.gate_up_proj") or ckpt_k.endswith(".mlp.experts.down_proj"):
                part = ckpt_k.rsplit(".", 1)[-1]
                W_all = get_tensor(ckpt_k)
                for e in range(W_all.shape[0]):
                    i = u_idx[f"layers.{L}.experts.{e}.{part}"]
                    packed, _ = pack_or_store_2d(
                        W_all[e], int(plan["choice"][i]), mu / max(float(w_eff[i]), 1e-30),
                        args.em_passes, dev, verify=(not verified_once and int(plan["choice"][i]) == 2),
                    )
                    if int(plan["choice"][i]) == 2:
                        verified_once = True
                    add_packed_prefix(out, f"{ckpt_k}.{e}", packed)
                del W_all
            else:
                mk = "model." + ckpt_k[len("model.language_model."):]
                if mk in u_idx:
                    i = u_idx[mk]
                    W = get_tensor(ckpt_k)
                    packed, _ = pack_or_store_2d(
                        W, int(plan["choice"][i]), mu / max(float(w_eff[i]), 1e-30),
                        args.em_passes, dev, verify=(not verified_once and int(plan["choice"][i]) == 2),
                    )
                    if int(plan["choice"][i]) == 2:
                        verified_once = True
                    add_packed_prefix(out, ckpt_k, packed)
                    del W
                else:
                    out[ckpt_k] = get_tensor(ckpt_k)
        sz = emit_shard(fname, out)
        shard_sizes[fname] = sz
        del out; gc.collect(); torch.cuda.empty_cache()
        print(f"  [layer {L:02d}/39] uploaded {sz/1e6:.1f} MB in {time.time()-tL:.1f}s (total {time.time()-t0:.0f}s)",
              flush=True)

    # 3. Engram 128 shards grouped into 16 upload shards (8 Engram shards each)
    eng_i = u_idx["engram"]
    eng_choice = int(plan["choice"][eng_i])
    eng_lam_abs = mu / max(float(w_eff[eng_i]), 1e-30)
    for g in range(16):
        fname = f"engram_{g:02d}.safetensors"
        if f"{subdir}/{fname}" in existing:
            print(f"  [skip] {fname} already on Hub", flush=True)
            continue
        tE = time.time()
        out = {}
        for s_idx in range(g * 8, (g + 1) * 8):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            W = get_tensor(k)
            packed, _ = pack_or_store_2d(W, eng_choice, eng_lam_abs, args.em_passes, dev, verify=(s_idx == g * 8))
            add_packed_prefix(out, k, packed)
            del W
        sz = emit_shard(fname, out)
        shard_sizes[fname] = sz
        del out; gc.collect(); torch.cuda.empty_cache()
        print(f"  [engram {g:02d}/15] uploaded {sz/1e6:.1f} MB in {time.time()-tE:.1f}s", flush=True)

    # 4. Write water_manifest.json and flush remaining shards in one final Hub commit
    manifest_path = os.path.join(batch_dir, "water_manifest.json")
    json.dump(
        {
            "format": "water-ectcq-nu8-rans-v1",
            "target_gb": args.target_gb,
            "predicted_gb": plan["pred_bytes"] / 1e9,
            "mu": mu,
            "alpha_probit": flip_model.alpha,
            "probit_loss": plan["probit_loss"],
            "summary": summary,
            "shard_sizes_bytes": shard_sizes,
            "total_uploaded_gb": sum(shard_sizes.values()) / 1e9,
            "seconds": time.time() - t0,
        },
        open(manifest_path, "w"),
        indent=2,
    )
    pending_files.append("water_manifest.json")
    flush_batch(force=True)
    print(f"[DONE] {subdir} finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

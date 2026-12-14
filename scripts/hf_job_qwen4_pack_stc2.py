# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors>=0.7.0",
#   "huggingface_hub",
#   "numpy",
# ]
# ///
"""Full Raw-BF16 Qwen/Qwen4-35B-A3B -> STC2-2.19 (2.1875 bpw) Packer on HF Jobs (1x H200).

Streams all 33 raw-BF16 shards directly from /model (hf://models/Qwen/Qwen4-35B-A3B),
packs:
  - Routed MoE experts (gate_up_proj, down_proj, 32.21B params) -> STC2-2.19 (35 B / 128 wts)
  - Layer-1/2 Engram n-gram tables (ngram_embedding.shard_*, 20.48B params) -> STC2-2.19 (O(1) row-contiguous mmap!)
  - Shared trunk, DeltaNet/Sparse Attention, routers, norms, embeddings, LM head -> preserved in BF16
    (honoring the exact +2.50 bpw KKT water-filling gap for 8/256 MoE routing).

Total runtime on 1x H200: ~4-5 minutes (~$0.40).
Uploads directly to OhRats/Qwen4-35B-A3B-STCQuant/stc2-2.19/.
"""
import gc
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from huggingface_hub import HfApi
from safetensors.torch import safe_open, save_file

sys.path.insert(0, "/stcquant_root")
from stcquant import apply_transform, make_rht_signs
from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.fused_attention import STCQuantTurboCodec


def upload_with_retry(api: HfApi, local_path: str, repo_path: str, repo_id: str, msg: str, retries: int = 8):
    for attempt in range(retries):
        try:
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=repo_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=msg,
            )
            return
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = min(60, 3 * (2 ** attempt))
            print(f"  [upload retry {attempt+1}/{retries}] {repo_path}: {e} (sleep {wait}s)", flush=True)
            time.sleep(wait)


@torch.no_grad()
def pack_tensor_stc2(
    t_bf16: torch.Tensor,
    codec: STCQuantTurboCodec,
    signs: tuple[torch.Tensor, ...],
    antipodal: bool = True,
    row_contiguous: bool = False,
    chunk_blocks: int = 262144,
    measure_nmse: bool = False,
):
    """Pack any tensor whose last dim divides by 128 into STC2 (35 B / 128 weights)."""
    orig_shape = list(t_bf16.shape)
    D_last = orig_shape[-1]
    assert D_last % 128 == 0, f"Last dim {D_last} not divisible by 128"
    n_blk = t_bf16.numel() // 128
    flat = t_bf16.reshape(n_blk, 128)
    M_out = torch.empty((8, n_blk), dtype=torch.int32, device="cpu")
    sc_out = torch.empty((n_blk,), dtype=torch.float16, device="cpu")
    s0_out = torch.empty((n_blk,), dtype=torch.uint8, device="cpu")

    nmse = -1.0
    for st in range(0, n_blk, chunk_blocks):
        en = min(st + chunk_blocks, n_blk)
        yb = apply_transform(flat[st:en].to("cuda", torch.float32), signs)
        M_p, sc_p, s0_p = codec.encode_rotated(yb, antipodal=antipodal)
        M_out[:, st:en] = M_p.cpu()
        sc_out[st:en] = sc_p.cpu()
        s0_out[st:en] = s0_p.cpu()
        if measure_nmse and st == 0:
            ns = min(4096, en - st)
            rec = _decode_stc2_block_vectorized(codec, M_p[:, :ns], sc_p[:ns], s0_p[:ns])
            nmse = (yb[:ns] - rec).pow(2).sum().item() / max(yb[:ns].pow(2).sum().item(), 1e-12)

    if row_contiguous:
        # For O(1) Engram mmap: reshape to (..., D_last//128, 8) int32
        bpr = D_last // 128
        M_out = M_out.t().contiguous().reshape(*orig_shape[:-1], bpr, 8)
        sc_out = sc_out.reshape(*orig_shape[:-1], bpr)
        s0_out = s0_out.reshape(*orig_shape[:-1], bpr)
    return M_out, sc_out, s0_out, torch.tensor(orig_shape, dtype=torch.int32), nmse


def main():
    repo_id = "OhRats/Qwen4-35B-A3B-STCQuant"
    subdir = "stc2-2.19"
    model_dir = "/model"
    out_dir = "/tmp/qwen4_stc2"
    os.makedirs(out_dir, exist_ok=True)

    print(f"[0] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    api = HfApi()
    existing = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))

    codec = STCQuantTurboCodec(D=128, device="cuda")
    signs = make_rht_signs(128, seed=42, device="cuda")
    codec.encode_rotated(torch.randn((1024, 128), device="cuda"), antipodal=True)
    torch.cuda.synchronize()

    shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    todo = [f for f in shards if f"{subdir}/{f}" not in existing]
    print(f"[0] Found {len(shards)} shards in {model_dir}; {len(todo)} remaining to pack", flush=True)

    prefetch_dir = "/tmp/qwen4_prefetch"
    os.makedirs(prefetch_dir, exist_ok=True)
    t_all = time.time()
    summary = {}
    tot_in_gb = 0.0
    tot_out_gb = 0.0
    exp_nmses = []
    eng_nmses = []

    # Parallel prefetch up to 4 shards ahead into local NVMe + async upload!
    def _copy_local(fname):
        src = os.path.join(model_dir, fname)
        dst = os.path.join(prefetch_dir, fname)
        shutil.copyfile(src, dst)
        return dst

    io_pool = ThreadPoolExecutor(max_workers=6)
    up_pool = ThreadPoolExecutor(max_workers=4)
    prefetch_futs = {}
    upload_futs = []
    for f0 in todo[:6]:
        prefetch_futs[f0] = io_pool.submit(_copy_local, f0)

    for idx_t, fname in enumerate(todo):
        repo_path = f"{subdir}/{fname}"
        # Keep prefetch queue filled 6 shards ahead
        if idx_t + 6 < len(todo):
            f_next = todo[idx_t + 6]
            prefetch_futs[f_next] = io_pool.submit(_copy_local, f_next)

        in_path = prefetch_futs.pop(fname).result()
        out_path = os.path.join(out_dir, fname)
        t0 = time.time()
        out_tensors = {}
        n_exp = 0
        n_eng = 0

        with safe_open(in_path, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                t = f.get_tensor(k)
                is_expert = (".mlp.experts." in k) and (t.ndim >= 2) and (t.shape[-1] % 128 == 0)
                is_engram = ("ngram_embedding.shard_" in k) and (t.ndim == 2) and (t.shape[-1] % 128 == 0)
                if is_expert:
                    M, sc, s0, sh, nmse = pack_tensor_stc2(
                        t, codec, signs, antipodal=True, row_contiguous=False, measure_nmse=(len(exp_nmses) < 8)
                    )
                    out_tensors[f"{k}.stc2_m"] = M
                    out_tensors[f"{k}.stc2_scale"] = sc
                    out_tensors[f"{k}.stc2_s0"] = s0
                    out_tensors[f"{k}.shape"] = sh
                    if nmse >= 0:
                        exp_nmses.append(nmse)
                    n_exp += 1
                elif is_engram:
                    M, sc, s0, sh, nmse = pack_tensor_stc2(
                        t, codec, signs, antipodal=False, row_contiguous=True, measure_nmse=(len(eng_nmses) < 4)
                    )
                    out_tensors[f"{k}.stc2_m"] = M
                    out_tensors[f"{k}.stc2_scale"] = sc
                    out_tensors[f"{k}.stc2_s0"] = s0
                    out_tensors[f"{k}.shape"] = sh
                    if nmse >= 0:
                        eng_nmses.append(nmse)
                    n_eng += 1
                else:
                    out_tensors[k] = t

        save_file(out_tensors, out_path)
        in_gb = os.path.getsize(in_path) / 1e9
        out_gb = os.path.getsize(out_path) / 1e9
        os.remove(in_path)
        tot_in_gb += in_gb
        tot_out_gb += out_gb
        pack_s = round(time.time() - t0, 2)

        def _up_and_rm(lp=out_path, rp=repo_path):
            upload_with_retry(api, lp, rp, repo_id, f"Add {rp} (Qwen4 STC2-2.19)")
            os.remove(lp)

        upload_futs.append(up_pool.submit(_up_and_rm))
        summary[fname] = {"in_gb": round(in_gb, 3), "out_gb": round(out_gb, 3), "n_exp": n_exp, "n_eng": n_eng, "pack_s": pack_s}
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{idx_t+1:02d}/{len(todo)}] {fname}: {in_gb:.2f} -> {out_gb:.2f} GB ({pack_s}s pack, async upload)", flush=True)

    for fut in upload_futs:
        fut.result()
    io_pool.shutdown(wait=True)
    up_pool.shutdown(wait=True)

    # Also copy config.json & tokenizer files so repo is self-contained
    for cfg_name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        p = os.path.join(model_dir, cfg_name)
        if os.path.exists(p) and cfg_name not in existing:
            upload_with_retry(api, p, cfg_name, repo_id, f"Copy {cfg_name} from Qwen/Qwen4-35B-A3B")

    manifest = {
        "base_model": "Qwen/Qwen4-35B-A3B",
        "format": "stc2-2.19",
        "packed_bpw": 2.1875,
        "rht_seed": 42,
        "rht_block": 128,
        "nu": 4,
        "total_in_gb": round(tot_in_gb, 3),
        "total_out_gb": round(tot_out_gb, 3),
        "mean_expert_nmse": round(sum(exp_nmses) / max(len(exp_nmses), 1), 6),
        "mean_engram_nmse": round(sum(eng_nmses) / max(len(eng_nmses), 1), 6),
        "total_wall_s": round(time.time() - t_all, 1),
        "shards": summary,
    }
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    upload_with_retry(api, mpath, f"{subdir}/manifest.json", repo_id, "Add Qwen4 STC2-2.19 manifest")
    print(f"\n[ALL DONE] Qwen4-35B-A3B STC2-2.19: {tot_in_gb:.2f} GB -> {tot_out_gb:.2f} GB in {time.time()-t_all:.1f}s!", flush=True)
    print(f"  mean_expert_nmse={manifest['mean_expert_nmse']}, mean_engram_nmse={manifest['mean_engram_nmse']}", flush=True)


if __name__ == "__main__":
    main()

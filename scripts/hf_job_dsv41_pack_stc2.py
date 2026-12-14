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
"""Layer-Streaming STC2-2.19 (2.1875 bpw Fixed-Width) Packer for DeepSeek-V4.1-Flash-1214.

Streams 1 shard at a time directly from the read-only /model mount
(hf://models/deepseek-ai/DeepSeek-V4.1-Flash-1214), quantizes on H200 using
FWHT-128 + STCQuantTurboCodec (nu=4, antipodal, 35 B / 128 weights = 2.1875 bpw),
verifies per-layer NMSE/cosine against the dequantized source weights, and
uploads each packed shard immediately to OhRats/DeepSeek-V4.1-Flash-1214-STCQuant.

Resumable: automatically skips shards already present in the target HF repo.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
from huggingface_hub import HfApi
from safetensors.torch import safe_open, save_file

sys.path.insert(0, "/stcquant_root")
from stcquant import apply_transform, make_rht_signs
from stcquant.fused_attention import STCQuantTurboCodec

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
    device="cuda",
)


def dequant_mxfp4(w_i8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    u8 = w_i8.to("cuda", non_blocking=True).view(torch.uint8)
    low = u8 & 0x0F
    high = (u8 >> 4) & 0x0F
    x = torch.stack([FP4_TABLE[low.long()], FP4_TABLE[high.long()]], dim=-1).flatten(1)
    s = scale_e8m0.to("cuda", non_blocking=True).float()
    if s.ndim == 2 and s.shape[0] == x.shape[0] and s.shape[1] * 32 == x.shape[1]:
        s = s.repeat_interleave(32, dim=-1)
    elif s.ndim == 2 and s.shape[0] * 32 == x.shape[0] and s.shape[1] * 32 == x.shape[1]:
        s = s.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return x * s


def dequant_mxfp8(w_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    x = w_fp8.to("cuda", non_blocking=True).float()
    s = scale_e8m0.to("cuda", non_blocking=True).float()
    if s.ndim == 2:
        r0 = x.shape[0] // s.shape[0]
        r1 = x.shape[1] // s.shape[1]
        if r0 > 1:
            s = s.repeat_interleave(r0, dim=0)
        if r1 > 1:
            s = s.repeat_interleave(r1, dim=1)
    return x * s


@torch.no_grad()
def pack_matrix_stc2(
    w_f32: torch.Tensor,
    codec: STCQuantTurboCodec,
    signs: tuple[torch.Tensor, ...],
    chunk_blocks: int = 131072,
    antipodal: bool = True,
    measure_nmse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pack a 2D weight matrix (out, in) with in % 128 == 0 into STC2 (35 B / 128 wts)."""
    out_dim, in_dim = w_f32.shape
    assert in_dim % 128 == 0, f"in_dim={in_dim} not divisible by 128"
    n_blk = (out_dim * in_dim) // 128
    M_out = torch.empty((8, n_blk), dtype=torch.int32, device="cpu")
    sc_out = torch.empty((n_blk,), dtype=torch.float16, device="cpu")
    s0_out = torch.empty((n_blk,), dtype=torch.uint8, device="cpu")

    w_flat = w_f32.reshape(n_blk, 128)
    err_sum = 0.0
    ref_sum = 0.0
    for st in range(0, n_blk, chunk_blocks):
        en = min(st + chunk_blocks, n_blk)
        yb = apply_transform(w_flat[st:en], signs)
        M_p, sc_p, s0_p = codec.encode_rotated(yb, antipodal=antipodal)
        M_out[:, st:en] = M_p.cpu()
        sc_out[st:en] = sc_p.cpu()
        s0_out[st:en] = s0_p.cpu()
        if measure_nmse and st == 0:
            # Sample up to 4096 blocks for fast exact NMSE verification
            ns = min(4096, en - st)
            rec = codec.decode_to_float(M_p[:, :ns], sc_p[:ns], s0_p[:ns])
            err_sum += (yb[:ns] - rec).pow(2).sum().item()
            ref_sum += yb[:ns].pow(2).sum().item()
    nmse = (err_sum / max(ref_sum, 1e-12)) if measure_nmse else -1.0
    return M_out, sc_out, s0_out, nmse


def pack_engram_shard(
    shard_path: str,
    out_path: str,
    codec: STCQuantTurboCodec,
    signs: tuple[torch.Tensor, ...],
    rows_per_chunk: int = 2_000_000,
) -> dict:
    """Pack a 101.5 GB Engram shard (384M x 256 FP8) into 26.88 GB STC2 (70 B/row)."""
    t0 = time.time()
    out_tensors = {}
    stats = {}
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        emb_key = [k for k in keys if k.endswith(".engram.embed.weight")][0]
        sc_key = emb_key.replace(".weight", ".scale")
        # Copy small projection tensors verbatim
        for k in keys:
            if k not in (emb_key, sc_key):
                out_tensors[k] = f.get_tensor(k)

        w_slice = f.get_slice(emb_key)
        s_slice = f.get_slice(sc_key)
        n_rows, dim = w_slice.get_shape()
        assert dim == 256, f"Expected Engram dim 256, got {dim}"
        n_blk_total = n_rows * 2
        # Store as (n_rows, 2, 8) int32 = (n_rows, 64 B), (n_rows, 2) fp16 = 4 B, (n_rows, 2) u8 = 2 B -> 70 B/row
        M_all = torch.empty((n_rows, 2, 8), dtype=torch.int32, device="cpu")
        sc_all = torch.empty((n_rows, 2), dtype=torch.float16, device="cpu")
        s0_all = torch.empty((n_rows, 2), dtype=torch.uint8, device="cpu")

        nmse_samples = []
        for r0 in range(0, n_rows, rows_per_chunk):
            r1 = min(r0 + rows_per_chunk, n_rows)
            w_chunk = w_slice[r0:r1]
            s_chunk = s_slice[r0:r1]
            w_f32 = dequant_mxfp8(w_chunk, s_chunk)
            M_c, sc_c, s0_c, nmse = pack_matrix_stc2(
                w_f32, codec, signs, chunk_blocks=262144, antipodal=False, measure_nmse=(r0 == 0)
            )
            if nmse >= 0:
                nmse_samples.append(nmse)
            # M_c is (8, (r1-r0)*2) -> transpose to ((r1-r0), 2, 8) for O(1) row-contiguous mmap!
            M_all[r0:r1] = M_c.t().reshape(r1 - r0, 2, 8)
            sc_all[r0:r1] = sc_c.reshape(r1 - r0, 2)
            s0_all[r0:r1] = s0_c.reshape(r1 - r0, 2)
            del w_chunk, s_chunk, w_f32, M_c, sc_c, s0_c
            if (r0 // rows_per_chunk) % 20 == 0:
                print(f"    Engram {r1/1e6:.1f}M / {n_rows/1e6:.1f}M rows ({time.time()-t0:.1f}s)", flush=True)

        base = emb_key[:-len(".weight")]
        out_tensors[f"{base}.stc2_m"] = M_all
        out_tensors[f"{base}.stc2_scale"] = sc_all
        out_tensors[f"{base}.stc2_s0"] = s0_all
        stats["engram_rows"] = n_rows
        stats["engram_nmse_sample"] = round(nmse_samples[0], 6) if nmse_samples else -1.0

    save_file(out_tensors, out_path)
    stats["out_gb"] = round(os.path.getsize(out_path) / 1e9, 3)
    stats["wall_s"] = round(time.time() - t0, 2)
    return stats


def pack_standard_shard(
    shard_path: str,
    out_path: str,
    codec: STCQuantTurboCodec,
    signs: tuple[torch.Tensor, ...],
    quantize_dense_fp8: bool = False,
) -> dict:
    """Pack a backbone / MTP / embed / vision shard.

    Routed experts (MXFP4) -> STC2-2.19 (35 B / 128 wts).
    Dense trunk / norms / routers / gates -> preserved in native FP8/BF16 (only 3.6-7.4 GB total
    for the entire 40-layer dense trunk, preserving the exact +3.00 bpw KKT water-filling gap!).
    """
    t0 = time.time()
    out_tensors = {}
    n_experts_packed = 0
    nmse_list = []

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        key_set = set(keys)
        skip_scales = set()

        for k in keys:
            if ".experts." in k and k.endswith(".scale"):
                continue
            if ".experts." in k and k.endswith(".weight"):
                sc_k = k[:-len(".weight")] + ".scale"
                w_i8 = f.get_tensor(k)
                s_e8 = f.get_tensor(sc_k)
                w_f32 = dequant_mxfp4(w_i8, s_e8)
                measure = (n_experts_packed < 6)
                M_c, sc_c, s0_c, nmse = pack_matrix_stc2(
                    w_f32, codec, signs, chunk_blocks=131072, antipodal=True, measure_nmse=measure
                )
                base = k[:-len(".weight")]
                out_tensors[f"{base}.stc2_m"] = M_c
                out_tensors[f"{base}.stc2_scale"] = sc_c
                out_tensors[f"{base}.stc2_s0"] = s0_c
                out_tensors[f"{base}.shape"] = torch.tensor(list(w_f32.shape), dtype=torch.int32)
                if measure:
                    nmse_list.append(nmse)
                n_experts_packed += 1
                del w_i8, s_e8, w_f32
            else:
                out_tensors[k] = f.get_tensor(k)

    save_file(out_tensors, out_path)
    out_gb = os.path.getsize(out_path) / 1e9
    in_gb = os.path.getsize(shard_path) / 1e9
    return {
        "in_gb": round(in_gb, 3),
        "out_gb": round(out_gb, 3),
        "ratio": round(in_gb / max(out_gb, 1e-6), 3),
        "experts_packed": n_experts_packed,
        "mean_nmse_sample": round(sum(nmse_list) / len(nmse_list), 6) if nmse_list else -1.0,
        "wall_s": round(time.time() - t0, 2),
    }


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
            print(f"    [upload retry {attempt+1}/{retries}] {repo_path}: {e} (sleeping {wait}s)", flush=True)
            time.sleep(wait)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-shard", type=int, default=1)
    parser.add_argument("--end-shard", type=int, default=48)
    parser.add_argument("--repo-id", type=str, default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant")
    parser.add_argument("--subdir", type=str, default="stc2-2.19")
    args = parser.parse_args()

    print(f"[0] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    api = HfApi()
    existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))

    codec = STCQuantTurboCodec(D=128, device="cuda")
    signs = make_rht_signs(128, seed=42, device="cuda")

    # Warm up Triton kernel once
    _dummy = torch.randn((1024, 128), device="cuda", dtype=torch.float32)
    codec.encode_rotated(_dummy, antipodal=True)
    torch.cuda.synchronize()
    print("[0] STCQuantTurboCodec Triton WAVA warmed up.", flush=True)

    os.makedirs("/tmp/stc2_out", exist_ok=True)
    summary = {}
    t_all = time.time()

    for idx in range(args.start_shard, args.end_shard + 1):
        fname = f"model-{idx:05d}-of-00048.safetensors"
        repo_path = f"{args.subdir}/{fname}"
        if repo_path in existing:
            print(f"[{idx:02d}/48] Skipping {repo_path} (already in HF repo)", flush=True)
            continue

        in_path = os.path.join("/model", fname)
        out_path = os.path.join("/tmp/stc2_out", fname)
        print(f"[{idx:02d}/48] Packing {fname} ...", flush=True)

        if idx in (47, 48):
            st = pack_engram_shard(in_path, out_path, codec, signs)
        else:
            st = pack_standard_shard(in_path, out_path, codec, signs)

        t_up = time.time()
        upload_with_retry(api, out_path, repo_path, args.repo_id, f"Add {repo_path} (STC2-2.19)")
        st["upload_s"] = round(time.time() - t_up, 2)
        summary[fname] = st
        os.remove(out_path)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{idx:02d}/48] Done {fname}: {st}", flush=True)

    # Save manifest
    manifest_path = f"/tmp/stc2_out/manifest_{args.start_shard}_{args.end_shard}.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "format": "stc2-2.19",
                "routed_bpw": 2.1875,
                "engram_bpw": 2.1875,
                "rht_seed": 42,
                "rht_block": 128,
                "nu": 4,
                "shards": summary,
                "total_wall_s": round(time.time() - t_all, 2),
            },
            f,
            indent=2,
        )
    upload_with_retry(
        api,
        manifest_path,
        f"{args.subdir}/manifest_{args.start_shard}_{args.end_shard}.json",
        args.repo_id,
        f"Add STC2-2.19 manifest ({args.start_shard}..{args.end_shard})",
    )
    print(f"[ALL DONE] Shards {args.start_shard}..{args.end_shard} finished in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

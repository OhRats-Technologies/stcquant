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
"""Layer-Streaming Variable-Rate Gibbs-rANS STCQuant Packer for DeepSeek-V4.1-Flash-1214.

Supports arbitrary continuous rates (e.g., STC-1.5 targeting ~1.5-1.7 packed bpw for
4/8/12 GB VRAM + 128 GB RAM machines, plus optional 2.50 bpw ultra-light dense trunk
for 4 GB VRAM GPUs).

Resumable: automatically skips shards already uploaded to the target HF repo.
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
from stcquant import SphericalTrellisQuantizer, apply_transform, make_rht_signs
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate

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


@torch.no_grad()
def pack_matrix_rans(
    w_f32: torch.Tensor,
    q: SphericalTrellisQuantizer,
    codec: GibbsRANSCodec,
    rate_bpe: float,
    signs: tuple[torch.Tensor, ...],
    D: int = 256,
    chunk_blocks: int = 32768,
    measure_nmse: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    out_dim, in_dim = w_f32.shape
    assert in_dim % D == 0, f"in_dim={in_dim} not divisible by D={D}"
    n_blk = (out_dim * in_dim) // D
    slots_out = torch.empty((n_blk, codec.slot_bytes), dtype=torch.uint8, device="cpu")
    sc_out = torch.empty((n_blk,), dtype=torch.float16, device="cpu")
    w_flat = w_f32.reshape(n_blk, D)
    nmse = -1.0
    for st in range(0, n_blk, chunk_blocks):
        en = min(st + chunk_blocks, n_blk)
        yb = apply_transform(w_flat[st:en], signs)
        sl_gpu, sc_gpu = q.encode_rotated_packed(yb, rate_bpe=rate_bpe, codec=codec)
        slots_out[st:en] = sl_gpu.cpu()
        sc_out[st:en] = sc_gpu.cpu()
        if measure_nmse and st == 0:
            ns = min(1024, en - st)
            rec = q.quantize_rotated(yb[:ns], rate_bpe=rate_bpe)
            nmse = (yb[:ns] - rec).pow(2).sum().item() / max(yb[:ns].pow(2).sum().item(), 1e-12)
    return slots_out, sc_out, nmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-shard", type=int, default=1)
    parser.add_argument("--end-shard", type=int, default=46)
    parser.add_argument("--block-dim", type=int, default=256)
    parser.add_argument("--rate-bpe", type=float, default=1.45)
    parser.add_argument("--dense-rate-bpe", type=float, default=2.50)
    parser.add_argument("--quantize-dense", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--repo-id", type=str, default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant")
    parser.add_argument("--subdir", type=str, default="stc-1.5")
    args = parser.parse_args()

    D = args.block_dim
    print(f"[0] GPU: {torch.cuda.get_device_name(0)}, D={D}, rate_bpe={args.rate_bpe}, subdir={args.subdir}", flush=True)
    api = HfApi()
    existing = set() if args.overwrite else set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))

    K_max, exact_r = find_kmax_for_rate(D, args.rate_bpe)
    codec = GibbsRANSCodec(D, K_max, nu=4, q_bits=8, l_bits=16, device="cuda")
    q = SphericalTrellisQuantizer(nu=4, device="cuda", tol_delta=0.10)
    signs = make_rht_signs(D, seed=42, device="cuda")
    packed_bpw = ((codec.slot_bytes + 2) * 8.0) / D
    print(f"[0] Gibbs-rANS D={D}: rate={args.rate_bpe} -> K_max={K_max}, slot={codec.slot_bytes}B + 2B scale = {packed_bpw:.4f} packed bpw", flush=True)

    dense_codec = None
    if args.quantize_dense:
        K_d, _ = find_kmax_for_rate(D, args.dense_rate_bpe)
        dense_codec = GibbsRANSCodec(D, K_d, nu=4, q_bits=8, l_bits=16, device="cuda")
        print(f"[0] Dense Gibbs-rANS D={D}: rate={args.dense_rate_bpe} -> slot={dense_codec.slot_bytes}B", flush=True)

    os.makedirs("/tmp/rans_out", exist_ok=True)
    t_all = time.time()
    summary = {}

    for idx in range(args.start_shard, args.end_shard + 1):
        fname = f"model-{idx:05d}-of-00048.safetensors"
        repo_path = f"{args.subdir}/{fname}"
        if repo_path in existing:
            print(f"[{idx:02d}/48] Skipping {repo_path} (already in HF repo)", flush=True)
            continue

        in_path = os.path.join("/model", fname)
        out_path = os.path.join("/tmp/rans_out", fname)
        t0 = time.time()
        out_tensors = {}
        nmse_list = []
        n_exp = 0

        with safe_open(in_path, framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            for k in keys:
                if ".experts." in k and k.endswith(".scale"):
                    continue
                if ".experts." in k and k.endswith(".weight"):
                    sc_k = k[:-len(".weight")] + ".scale"
                    w_f32 = dequant_mxfp4(f.get_tensor(k), f.get_tensor(sc_k))
                    measure = (n_exp < 4)
                    sl, sc, nmse = pack_matrix_rans(
                        w_f32, q, codec, args.rate_bpe, signs, D=D, measure_nmse=measure
                    )
                    base = k[:-len(".weight")]
                    out_tensors[f"{base}.rans_slots"] = sl
                    out_tensors[f"{base}.rans_scale"] = sc
                    out_tensors[f"{base}.shape"] = torch.tensor(list(w_f32.shape), dtype=torch.int32)
                    if measure:
                        nmse_list.append(nmse)
                    n_exp += 1
                    del w_f32
                elif args.quantize_dense and k.endswith(".weight") and (k[:-len(".weight")] + ".scale") in keys and ".engram." not in k:
                    sc_k = k[:-len(".weight")] + ".scale"
                    w_raw = f.get_tensor(k)
                    if w_raw.ndim == 2 and w_raw.shape[1] % D == 0 and w_raw.dtype == torch.float8_e4m3fn:
                        w_f32 = dequant_mxfp8(w_raw, f.get_tensor(sc_k))
                        sl, sc, _ = pack_matrix_rans(w_f32, q, dense_codec, args.dense_rate_bpe, signs, D=D)
                        base = k[:-len(".weight")]
                        out_tensors[f"{base}.rans_slots"] = sl
                        out_tensors[f"{base}.rans_scale"] = sc
                        out_tensors[f"{base}.shape"] = torch.tensor(list(w_f32.shape), dtype=torch.int32)
                        del w_f32
                    else:
                        out_tensors[k] = w_raw
                elif args.quantize_dense and k.endswith(".scale") and ".engram." not in k:
                    # Skip scale if weight was quantized above
                    w_k = k[:-len(".scale")] + ".weight"
                    if w_k in keys:
                        w_sh = f.get_slice(w_k).get_shape()
                        if len(w_sh) == 2 and w_sh[1] % D == 0:
                            continue
                    out_tensors[k] = f.get_tensor(k)
                else:
                    out_tensors[k] = f.get_tensor(k)

        save_file(out_tensors, out_path)
        t_up = time.time()
        upload_with_retry(api, out_path, repo_path, args.repo_id, f"Add {repo_path} ({args.subdir})")
        st = {
            "in_gb": round(os.path.getsize(in_path) / 1e9, 3),
            "out_gb": round(os.path.getsize(out_path) / 1e9, 3),
            "packed_bpw": round(packed_bpw, 4),
            "experts_packed": n_exp,
            "mean_nmse_sample": round(sum(nmse_list) / len(nmse_list), 6) if nmse_list else -1.0,
            "wall_s": round(t_up - t0, 2),
            "upload_s": round(time.time() - t_up, 2),
        }
        summary[fname] = st
        os.remove(out_path)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{idx:02d}/48] Done {fname}: {st}", flush=True)

    manifest_path = f"/tmp/rans_out/manifest_{args.start_shard}_{args.end_shard}.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "format": args.subdir,
                "block_dim": D,
                "rate_bpe": args.rate_bpe,
                "packed_bpw": round(packed_bpw, 4),
                "slot_bytes": codec.slot_bytes,
                "K_max": K_max,
                "nu": 4,
                "rht_seed": 42,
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
        f"Add {args.subdir} manifest ({args.start_shard}..{args.end_shard})",
    )
    print(f"[ALL DONE] {args.subdir} shards {args.start_shard}..{args.end_shard} in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

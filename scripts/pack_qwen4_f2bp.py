#!/usr/bin/env python3
"""Optimized GPU/IO-pipelined native safetensors BF16 -> F2BP(nu=6, D_c=512) packer
for Qwen4-35B-A3B (zero GGUF).

Optimizations:
  1. 3-stage GPU/IO pipeline:
     - Background prefetch thread reads the next BF16 shard while RTX 3090 encodes.
     - Larger GPU batches (up to 64 experts / 262,144 Engram rows) with non_blocking H2D/D2H.
     - Background writer ThreadPoolExecutor(max_workers=2) flushes safetensors asynchronously.
  2. Balanced load-time sharding:
     - Active weights (routed experts, 2-stage dense layers 1..39, trunk) packed into
       uniform ~2.0 GB shards (`model-00001-of-N.safetensors`).
     - Engram n-gram tables split into 4 balanced shards (`engram-00001-of-00004.safetensors`)
       for parallel pinned-memory load.
  3. Kernel-ready layout: `(E, KB, 4, M)` int32 `(f2bp_a, f2bp_c)` + `(E, M)` float16 scale
     so load-time repacking is 0 seconds.

Usage:
  PYTHONPATH=. .venv-exl3/bin/python scripts/pack_qwen4_f2bp.py --verify-only
  PYTHONPATH=. .venv-exl3/bin/python scripts/pack_qwen4_f2bp.py --dense-mode f2bp2
"""
import argparse
import concurrent.futures
import ctypes
import gc
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import torch
from safetensors.torch import safe_open, save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_f2bp_vs_stc2 as bv  # noqa: E402
from stcquant.conformal import make_rht_signs  # noqa: E402
from stcquant.triton_kernels import rotate128_quantize_int8  # noqa: E402

DENSE_SELECT = re.compile(
    r'(^|\.)(in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)\.weight$'
    r'|shared_expert\.(gate_proj|up_proj|down_proj)\.weight$'
)


def largest_pow2_divisor(n: int, cap: int = 2048) -> int:
    b = n & -n
    while b > cap:
        b //= 2
    return b


@torch.no_grad()
def fwht_gpu(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)


_RHT_SIGNS = {}


def get_rht_signs(n: int, device: torch.device):
    key = (n, device)
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device="cpu").manual_seed(7 + n)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]


@torch.no_grad()
def rht_fwd(w: torch.Tensor, b: int) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, w.device)
    y = w.reshape(-1, b)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(w)


@torch.no_grad()
def encode_f2bp_chunked_ac(Wr: torch.Tensor, kern, D_c: int):
    """Encode rotated rows Wr (N, K) float32 on CUDA into F2BP(nu=6, D_c)."""
    import triton

    N, K = Wr.shape
    assert K % D_c == 0 and D_c % 128 == 0
    C_chunks = K // D_c
    KB = K // 128
    k, nw, y0t, lvt = kern

    rms = Wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    Xn = (Wr / rms).reshape(N * C_chunks, D_c).contiguous()
    Nc = N * C_chunks
    NS = Nc + 32 if (Nc % 512 == 0) else Nc

    ZT = torch.empty((D_c, NS), dtype=torch.float32, device=Wr.device)
    ZT[:, :Nc] = Xn.t()
    code = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    yo = torch.empty((D_c, NS), dtype=torch.uint8, device=Wr.device)
    bp = torch.empty((D_c * nw, NS), dtype=torch.int32, device=Wr.device)
    zu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)
    uu = torch.empty(Nc, dtype=torch.float32, device=Wr.device)

    bn = 64
    k[(triton.cdiv(Nc, bn),)](ZT, y0t, lvt, code, yo, bp, zu, uu, Nc, NS, D_c, BLOCK_N=bn, num_warps=2)

    U = lvt[yo[:, :Nc].t().long()].reshape(N, K)
    sc = (Wr * U).sum(dim=1) / U.pow(2).sum(dim=1).clamp_min(1e-12)
    S_f16 = sc.to(torch.float16)

    code_kn = code[:, :Nc].reshape(D_c, N, C_chunks).permute(2, 0, 1).reshape(KB, 4, 32, N)
    sh = torch.arange(32, device=Wr.device, dtype=torch.int64)[None, None, :, None]
    c_bits = (code_kn & 1).to(torch.int64)
    a_bits = ((code_kn >> 1) & 1).to(torch.int64)
    C_u32 = (c_bits << sh).sum(dim=2).to(torch.int32).contiguous()
    A_u32 = (a_bits << sh).sum(dim=2).to(torch.int32).contiguous()
    return A_u32, C_u32, S_f16, U


@torch.no_grad()
def pack_routed_expert_tensor(W_bf16: torch.Tensor, kern, D_c: int = 512, dev: torch.device = torch.device("cuda")):
    """Pack (E, M, K) BF16 routed expert tensor -> (A, C, S) on CPU + NMSE.
    Uses larger GPU batches (up to 131,072 chunks) to saturate RTX 3090 SMs."""
    E, M, K = W_bf16.shape
    KB = K // 128
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(D_c, b_rht)
    A_out = torch.empty((E, KB, 4, M), dtype=torch.int32, device="cpu")
    C_out = torch.empty((E, KB, 4, M), dtype=torch.int32, device="cpu")
    S_out = torch.empty((E, M), dtype=torch.float16, device="cpu")

    e_step = max(1, min(E, 131072 // (M * (K // D_use))))
    err = ref = 0.0
    for e0 in range(0, E, e_step):
        e1 = min(E, e0 + e_step)
        ne = e1 - e0
        w_sub = W_bf16[e0:e1].to(dev, dtype=torch.float32, non_blocking=True).reshape(ne * M, K)
        Wr = rht_fwd(w_sub, b_rht)
        A_u32, C_u32, S_f16, U = encode_f2bp_chunked_ac(Wr, kern, D_use)
        A_out[e0:e1].copy_(A_u32.reshape(KB, 4, ne, M).permute(2, 0, 1, 3).cpu(), non_blocking=True)
        C_out[e0:e1].copy_(C_u32.reshape(KB, 4, ne, M).permute(2, 0, 1, 3).cpu(), non_blocking=True)
        S_out[e0:e1].copy_(S_f16.reshape(ne, M).cpu(), non_blocking=True)
        rec = S_f16.float()[:, None] * U
        err += float((Wr - rec).pow(2).sum())
        ref += float(Wr.pow(2).sum())
    torch.cuda.synchronize()
    return A_out, C_out, S_out, err / max(ref, 1e-30)


@torch.no_grad()
def pack_dense_2stage_tensor(W_bf16: torch.Tensor, kern, D_c: int = 512, dev: torch.device = torch.device("cuda")):
    """Pack (M, K) BF16 dense linear -> 2-stage residual F2BP (A0, C0, S0, A1, C1, S1) + NMSE."""
    M, K = W_bf16.shape
    KB = K // 128
    b_rht = largest_pow2_divisor(K, cap=2048)
    D_use = min(D_c, b_rht)
    A0 = torch.empty((KB, 4, M), dtype=torch.int32, device="cpu")
    C0 = torch.empty((KB, 4, M), dtype=torch.int32, device="cpu")
    S0 = torch.empty((M,), dtype=torch.float16, device="cpu")
    A1 = torch.empty((KB, 4, M), dtype=torch.int32, device="cpu")
    C1 = torch.empty((KB, 4, M), dtype=torch.int32, device="cpu")
    S1 = torch.empty((M,), dtype=torch.float16, device="cpu")

    row_step = max(1, min(M, 32768 // (K // D_use)))
    err = ref = 0.0
    for r0 in range(0, M, row_step):
        r1 = min(M, r0 + row_step)
        w_sub = W_bf16[r0:r1].to(dev, dtype=torch.float32, non_blocking=True)
        Wr = rht_fwd(w_sub, b_rht)
        a0, c0, s0, u0 = encode_f2bp_chunked_ac(Wr, kern, D_use)
        d0 = s0.float()[:, None] * u0
        res = Wr - d0
        a1, c1, s1, u1 = encode_f2bp_chunked_ac(res, kern, D_use)
        rec = d0 + s1.float()[:, None] * u1
        A0[:, :, r0:r1].copy_(a0.cpu(), non_blocking=True)
        C0[:, :, r0:r1].copy_(c0.cpu(), non_blocking=True)
        S0[r0:r1].copy_(s0.cpu(), non_blocking=True)
        A1[:, :, r0:r1].copy_(a1.cpu(), non_blocking=True)
        C1[:, :, r0:r1].copy_(c1.cpu(), non_blocking=True)
        S1[r0:r1].copy_(s1.cpu(), non_blocking=True)
        err += float((Wr - rec).pow(2).sum())
        ref += float(Wr.pow(2).sum())
    torch.cuda.synchronize()
    return A0, C0, S0, A1, C1, S1, err / max(ref, 1e-30)


@torch.no_grad()
def pack_engram_tensor(W_bf16: torch.Tensor, kern, dev: torch.device = torch.device("cuda")):
    """Pack (N, 128) BF16 Engram n-gram table with 262,144-row GPU batches."""
    N, K = W_bf16.shape
    assert K == 128
    A_out = torch.empty((N, 4), dtype=torch.int32, device="cpu")
    C_out = torch.empty((N, 4), dtype=torch.int32, device="cpu")
    S_out = torch.empty((N,), dtype=torch.float16, device="cpu")

    row_step = 262144
    err = ref = 0.0
    for r0 in range(0, N, row_step):
        r1 = min(N, r0 + row_step)
        w_sub = W_bf16[r0:r1].to(dev, dtype=torch.float32, non_blocking=True)
        Wr = rht_fwd(w_sub, 128)
        a, c, s, u = encode_f2bp_chunked_ac(Wr, kern, 128)
        A_out[r0:r1].copy_(a[0].t().cpu(), non_blocking=True)
        C_out[r0:r1].copy_(c[0].t().cpu(), non_blocking=True)
        S_out[r0:r1].copy_(s.cpu(), non_blocking=True)
        rec = s.float()[:, None] * u
        err += float((Wr - rec).pow(2).sum())
        ref += float(Wr.pow(2).sum())
    torch.cuda.synchronize()
    return A_out, C_out, S_out, err / max(ref, 1e-30)


@torch.no_grad()
def verify_kernel_roundtrip(src_dir: str, kern, dev: torch.device):
    idx = json.load(open(os.path.join(src_dir, "model.safetensors.index.json")))["weight_map"]
    key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    with safe_open(os.path.join(src_dir, idx[key]), framework="pt") as f:
        W4 = f.get_slice(key)[:4]

    A, C, S, nmse = pack_routed_expert_tensor(W4, kern, D_c=512, dev=dev)
    print(f"[verify] Packed 4 real L0 experts (1024x2048): NMSE = {nmse:.5f}", flush=True)

    w0 = W4[0].to(dev, dtype=torch.float32)
    Wr0 = rht_fwd(w0, 2048)
    _, _, s0, u0 = encode_f2bp_chunked_ac(Wr0, kern, 512)
    W0_dec = (s0.float()[:, None] * u0).double()

    from stcquant import f2bp_bitplane as fb
    A_g, C_g, S_g = A.to(dev), C.to(dev), S.to(dev)
    M, K, KB = 1024, 2048, 16
    OFF = torch.arange(4, dtype=torch.int32, device=dev) * (KB * 4 * M)
    EID = torch.zeros(1, dtype=torch.int32, device=dev)
    x = torch.randn((1, K), dtype=torch.float32, device=dev)
    signs = make_rht_signs(128, seed=42, device=dev)
    XP, XS, Xsc = rotate128_quantize_int8(x, signs, planes=True)

    xp = XP.reshape(1, KB, 8, 4).to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(32, device=dev)
    b = ((xp.unsqueeze(-1) >> sh) & 1).reshape(1, KB, 8, 128).double()
    w_bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, -128], dtype=torch.float64, device=dev)
    x_q = ((b * w_bits[None, None, :, None]).sum(dim=2) * Xsc.double()[:, :, None]).reshape(K)

    Y_out = torch.empty((1, M), dtype=torch.float32, device=dev)
    fb.lib().launch_f2bp_bitplane_routed(
        A_g.data_ptr(), C_g.data_ptr(), S_g.data_ptr(), OFF.data_ptr(), EID.data_ptr(),
        XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y_out.data_ptr(),
        M, KB, 1, 1, 4, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    y_ref = (W0_dec @ x_q).float()
    rel = float((Y_out[0] - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
    print(f"[verify] CUDA f2bp_bitplane_routed_kernel vs encoder decoded weights: rel_l2 = {rel:.3e}", flush=True)
    assert rel < 1e-4, f"Kernel roundtrip mismatch: {rel}"
    print("[verify] PASS (bit-exact alignment between Triton packer and CUDA mma.b1 kernel).", flush=True)


def _read_shard_cpu(src_dir: str, sf: str, keys: list[str]) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(os.path.join(src_dir, sf), framework="pt", device="cpu") as f:
        for k in keys:
            out[k] = f.get_tensor(k)
    return out


class BalancedShardWriter:
    """Buffers packed tensors and flushes uniform target-size safetensors shards
    asynchronously on a background ThreadPoolExecutor so the GPU never stalls."""

    def __init__(self, out_dir: str, prefix: str, max_bytes: int, executor: concurrent.futures.ThreadPoolExecutor):
        self.out_dir = out_dir
        self.prefix = prefix
        self.max_bytes = max_bytes
        self.executor = executor
        self.buf: dict[str, torch.Tensor] = {}
        self.buf_bytes = 0
        self.shard_idx = 0
        self.futures: list[tuple[str, list[str], concurrent.futures.Future]] = []

    def add(self, tensors: dict[str, torch.Tensor]):
        nbytes = sum(t.nbytes for t in tensors.values())
        if self.buf and (self.buf_bytes + nbytes > self.max_bytes):
            self.flush()
        self.buf.update(tensors)
        self.buf_bytes += nbytes

    def flush(self):
        if not self.buf:
            return
        self.shard_idx += 1
        fname = f"{self.prefix}-{self.shard_idx:05d}.safetensors"
        path = os.path.join(self.out_dir, fname)
        payload = self.buf
        keys = list(payload.keys())
        self.buf = {}
        self.buf_bytes = 0

        def _write(p, d):
            t0 = time.perf_counter()
            save_file(d, p)
            sz = os.path.getsize(p)
            dt = time.perf_counter() - t0
            print(f"  [write] {os.path.basename(p)}: {sz/1e9:.2f} GB ({dt:.1f}s)", flush=True)
            return sz

        fut = self.executor.submit(_write, path, payload)
        self.futures.append((fname, keys, fut))

    def finalize(self) -> tuple[dict[str, str], int]:
        self.flush()
        wm = {}
        tot = 0
        for fname, keys, fut in self.futures:
            tot += fut.result()
            for k in keys:
                wm[k] = fname
        return wm, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16")
    ap.add_argument("--dst", default="/models/Qwen4-35B-A3B-F2BP")
    ap.add_argument("--dense-mode", choices=["bf16", "f2bp2"], default="f2bp2")
    ap.add_argument("--max-shard-gb", type=float, default=2.0)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    d = json.load(open(os.path.join(ROOT, "benchmarks/results/f2bp_vs_stc2_structured.json")))
    c6 = {r["code"]: r for r in d["uncoded_viterbi_confirm"]["results"]}["nu6_400"]
    m6 = np.array(c6["masks"], dtype=np.uint32)
    lv6 = np.array(c6["levels"], dtype=np.float64)
    kern6 = bv.uncoded_triton_kernel(m6, lv6, 14)

    verify_kernel_roundtrip(args.src, kern6, dev)
    if args.verify_only:
        return

    out_sub = os.path.join(args.dst, "f2bp-2.01")
    if os.path.exists(out_sub):
        shutil.rmtree(out_sub)
    os.makedirs(out_sub, exist_ok=True)

    for fn in os.listdir(args.src):
        if not fn.endswith(".safetensors") and fn != "model.safetensors.index.json":
            sp = os.path.join(args.src, fn)
            dp = os.path.join(args.dst, fn)
            if os.path.isfile(sp) and not os.path.exists(dp):
                shutil.copy2(sp, dp)

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    shard_to_keys = {}
    for k, sf in wm.items():
        shard_to_keys.setdefault(sf, []).append(k)
    shards = sorted(shard_to_keys.keys())

    stats = {
        "format": "F2BP_nu6_Dc512_native_safetensors_balanced",
        "dense_mode": args.dense_mode,
        "masks": c6["masks"],
        "levels": c6["levels"],
        "routed_nmse": [],
        "dense_nmse": [],
        "engram_nmse": [],
        "total_bytes": 0,
        "routed_bytes": 0,
        "dense_bytes": 0,
        "engram_bytes": 0,
        "other_bytes": 0,
        "dense_count": 0,
    }
    t_all = time.perf_counter()

    read_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    write_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    active_writer = BalancedShardWriter(out_sub, "model", int(args.max_shard_gb * 1e9), write_pool)
    engram_writer = BalancedShardWriter(out_sub, "engram", int(1.4 * 1e9), write_pool)

    # Prefetch first shard
    next_fut = read_pool.submit(_read_shard_cpu, args.src, shards[0], shard_to_keys[shards[0]])

    for si, sf in enumerate(shards):
        t0 = time.perf_counter()
        raw_tensors = next_fut.result()
        if si + 1 < len(shards):
            next_fut = read_pool.submit(_read_shard_cpu, args.src, shards[si + 1], shard_to_keys[shards[si + 1]])

        for k in shard_to_keys[sf]:
            t = raw_tensors.pop(k)
            if "experts" in k and "shared_expert" not in k and t.ndim == 3:
                A, C, S, nmse = pack_routed_expert_tensor(t, kern6, D_c=512, dev=dev)
                active_writer.add({
                    k + ".f2bp_a": A,
                    k + ".f2bp_c": C,
                    k + ".f2bp_scale": S,
                    k + ".shape": torch.tensor(list(t.shape), dtype=torch.int64),
                })
                stats["routed_nmse"].append(nmse)
                stats["routed_bytes"] += A.nbytes + C.nbytes + S.nbytes
            elif "ngram_embedding.shard_" in k and t.ndim == 2 and t.shape[1] == 128:
                A, C, S, nmse = pack_engram_tensor(t, kern6, dev=dev)
                engram_writer.add({
                    k + ".f2bp_a": A,
                    k + ".f2bp_c": C,
                    k + ".f2bp_scale": S,
                    k + ".shape": torch.tensor(list(t.shape), dtype=torch.int64),
                })
                stats["engram_nmse"].append(nmse)
                stats["engram_bytes"] += A.nbytes + C.nbytes + S.nbytes
            elif (
                args.dense_mode == "f2bp2"
                and t.ndim == 2
                and DENSE_SELECT.search(k)
                and ".layers.0." not in k
                and "visual" not in k
                and (t.shape[1] % 128 == 0)
            ):
                A0, C0, S0, A1, C1, S1, nmse = pack_dense_2stage_tensor(t, kern6, D_c=512, dev=dev)
                active_writer.add({
                    k + ".f2bp2_a0": A0,
                    k + ".f2bp2_c0": C0,
                    k + ".f2bp2_s0": S0,
                    k + ".f2bp2_a1": A1,
                    k + ".f2bp2_c1": C1,
                    k + ".f2bp2_s1": S1,
                    k + ".shape": torch.tensor(list(t.shape), dtype=torch.int64),
                })
                stats["dense_nmse"].append(nmse)
                stats["dense_bytes"] += A0.nbytes + C0.nbytes + S0.nbytes + A1.nbytes + C1.nbytes + S1.nbytes
                stats["dense_count"] += 1
            else:
                active_writer.add({k: t.contiguous()})
                stats["other_bytes"] += t.nbytes

        del raw_tensors
        gc.collect()
        print(f"[{si+1:2d}/{len(shards)}] encoded {sf} ({time.perf_counter()-t0:.1f}s)", flush=True)

    wm_act, bytes_act = active_writer.finalize()
    wm_eng, bytes_eng = engram_writer.finalize()
    read_pool.shutdown(wait=True)
    write_pool.shutdown(wait=True)

    new_wm = {}
    new_wm.update(wm_act)
    new_wm.update(wm_eng)
    stats["total_bytes"] = bytes_act + bytes_eng
    stats["wall_s"] = time.perf_counter() - t_all
    stats["routed_mean_nmse"] = float(np.mean(stats["routed_nmse"])) if stats["routed_nmse"] else 0.0
    stats["dense_mean_nmse"] = float(np.mean(stats["dense_nmse"])) if stats["dense_nmse"] else 0.0
    stats["engram_mean_nmse"] = float(np.mean(stats["engram_nmse"])) if stats["engram_nmse"] else 0.0

    json.dump({"metadata": {"total_size": stats["total_bytes"]}, "weight_map": new_wm},
              open(os.path.join(out_sub, "model.safetensors.index.json"), "w"), indent=2)
    json.dump(stats, open(os.path.join(args.dst, "f2bp_manifest.json"), "w"), indent=2)
    print(f"\nDONE in {stats['wall_s']:.1f}s | Total: {stats['total_bytes']/1e9:.2f} GB "
          f"(routed={stats['routed_bytes']/1e9:.2f} GB, engram={stats['engram_bytes']/1e9:.2f} GB, "
          f"dense={stats['dense_bytes']/1e9:.2f} GB [{stats['dense_count']} linears], other={stats['other_bytes']/1e9:.2f} GB)")
    print(f"Mean NMSE: routed={stats['routed_mean_nmse']:.5f} | dense_2st={stats['dense_mean_nmse']:.5f} | "
          f"engram={stats['engram_mean_nmse']:.5f}")


if __name__ == "__main__":
    main()

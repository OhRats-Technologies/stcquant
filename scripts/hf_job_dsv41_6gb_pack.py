# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors>=0.7.0",
#   "huggingface_hub",
#   "transformers",
#   "tokenizers",
#   "numpy",
#   "sympy",
#   "Pillow",
# ]
# ///
"""Pack the experimental 6 GB DeepSeek-V4.1-Flash-1214 student.

Inputs: calibration/ (private repo) from hf_job_dsv41_6gb_calib.py, and the source checkpoint
at /model. The byte plan is computed from safetensors headers before any encoding, and the job
exits without uploading if the planned total exceeds the budget.

Kept routed experts: per layer, top-K by usage x sensitivity (sens / total usage).
  Pruned experts are not stored. Their router bias is set to PRUNED_BIAS, so top-k routing
  never selects them, and the normalized top-k weights renormalize over the survivors.
Dense trunk (attention, shared experts, embed, head): Gibbs-rANS at --dense-rate (stc-1.0 path).
Routed experts: Gibbs-rANS at --rate-bpe 0.80 (1.125 packed bpw, stc-1.0 path).
Engram: per engram layer, the accessed rows in calibration (up to --engram-cap) are hot rows
  stored as STC2 Turbo codes (70 B per row). Every other row id returns one shared fallback
  row: the count-weighted mean of the hot rows. Nothing is dropped from the lookup contract.
Dropped: MTP heads and the vision tower (text-only evaluation).
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import safe_open, save_file

sys.path.insert(0, "/stcquant_root")
from stcquant import SphericalTrellisQuantizer, make_rht_signs  # noqa: E402
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate  # noqa: E402
from stcquant.fused_attention import STCQuantTurboCodec  # noqa: E402

from hf_job_dsv41_pack_rans import dequant_mxfp4, dequant_mxfp8, pack_matrix_rans  # noqa: E402
from hf_job_dsv41_pack_stc2 import pack_matrix_stc2  # noqa: E402

PRUNED_BIAS = -1.0e4
N_LAYERS = 40
N_EXPERTS = 384
ROUTED_D = 256
ENGRAM_LAYERS = (1, 14)
SRC = "/model"
NSHARDS = 48
BUDGET_BYTES = 6.0e9


def shard_name(i):
    return f"model-{i:05d}-of-{NSHARDS:05d}.safetensors"


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


DT_SIZE = {"F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8}


def numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def is_quant_dense(k, hdr, keys):
    """Dense 2D weights that go through rANS: FP8 with a block scale, or the BF16 embed/head."""
    engram_skip = ".engram." in k and not k.endswith(".engram.wkv.weight")  # engram wkv is quantized too
    if any(t in k for t in (".experts.", ".gate.", "mtp", "vision", "aligner")) or engram_skip:
        return False
    if not k.endswith(".weight"):
        return False
    info = hdr[k]
    shp = info["shape"]
    if len(shp) != 2 or shp[1] % ROUTED_D != 0:
        return False
    base = k[: -len(".weight")]
    if info["dtype"] == "F8_E4M3" and (base + ".scale") in keys:
        return True
    return k in ("embed.weight", "head.weight") and info["dtype"] == "BF16"


def is_dropped(k):
    return k.startswith(("mtp", "vision", "aligner", "image_"))


def layer_expert_id(k):
    if ".ffn.experts." not in k:
        return None, None
    L = int(k.split(".")[1])
    eid = int(k.split(".ffn.experts.")[1].split(".")[0])
    return L, eid


def plan(hdrs, kept, slot_e, slot_d, n_hot_bytes_fn):
    """Return per-category byte estimates before encoding. slot_* are rANS slot bytes incl. scale."""
    cat = {}
    def add(c, b):
        cat[c] = cat.get(c, 0) + b
    for idx, hdr in hdrs.items():
        keys = set(hdr)
        for k, info in hdr.items():
            if is_dropped(k):
                add("dropped_mtp_vision", 0)
                continue
            if ".ffn.experts." in k:
                L, eid = layer_expert_id(k)
                if k.endswith(".weight") and eid in kept[L]:
                    blocks = (numel(info["shape"]) * (2 if info["dtype"] == "I8" else 1)) // ROUTED_D
                    add("routed_experts_rans", blocks * (slot_e + 2))
                continue
            if ".engram.embed." in k:
                continue
            if k.endswith(".scale") and (k[: -len(".scale")] + ".weight") in hdr and is_quant_dense(k[: -len(".scale")] + ".weight", hdr, keys):
                continue
            if is_quant_dense(k, hdr, keys):
                blocks = numel(info["shape"]) // ROUTED_D
                add("dense_rans", blocks * (slot_d + 2))
                continue
            if ".engram." in k:
                add("engram_verbatim", info["data_offsets"][1] - info["data_offsets"][0])
                continue
            add("raw_small", info["data_offsets"][1] - info["data_offsets"][0])
    for lid in ENGRAM_LAYERS:
        add("engram_hot_rows", n_hot_bytes_fn(lid))
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=12, help="kept routed experts per layer")
    ap.add_argument("--engram-cap", type=int, default=3_000_000, help="max hot rows per engram layer")
    ap.add_argument("--rate-bpe", type=float, default=0.80)
    ap.add_argument("--dense-rate", type=float, default=2.50)
    ap.add_argument("--repo-id", default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp")
    ap.add_argument("--subdir", default="stc-6gb")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda"
    print(f"[0] GPU {torch.cuda.get_device_name(0)}, K={args.K}, engram_cap={args.engram_cap}", flush=True)

    # Calibration inputs (private repo).
    rid = args.repo_id
    cs = np.load(hf_hub_download(rid, "calibration/calib_stats.npz", repo_type="model"))
    ec = np.load(hf_hub_download(rid, "calibration/engram_counts.npz", repo_type="model"))
    counts, sens = cs["counts"], cs["sens"]
    usage = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    sens_mean = sens / np.maximum(counts, 1.0)
    score = usage * sens_mean  # usage x sensitivity (equals sens / total usage per layer)
    kept = {}
    kept_report = {}
    for L in range(N_LAYERS):
        order = np.argsort(-score[L], kind="stable")
        ids = sorted(int(i) for i in order[: args.K])
        kept[L] = set(ids)
        kept_report[L] = {"kept": ids, "kept_score_share": round(float(score[L][ids].sum() / max(score[L].sum(), 1e-30)), 4),
                          "kept_usage_share": round(float(usage[L][ids].sum()), 4)}
    engram_hot = {}
    for lid in ENGRAM_LAYERS:
        ids = ec[f"ids_L{lid}"]
        cnt = ec[f"counts_L{lid}"]
        order = np.argsort(-cnt, kind="stable")[: args.engram_cap]
        sel = order
        engram_hot[lid] = {"ids": ids[sel].astype(np.int64), "counts": cnt[sel].astype(np.int64),
                           "accesses_total": int(cnt.sum()), "accesses_covered": int(cnt[sel].sum()),
                           "unique_total": int(ids.size)}
        o = np.argsort(engram_hot[lid]["ids"])
        engram_hot[lid]["ids"] = engram_hot[lid]["ids"][o]
        engram_hot[lid]["counts"] = engram_hot[lid]["counts"][o]

    # Codecs.
    K_e, _ = find_kmax_for_rate(ROUTED_D, args.rate_bpe)
    codec_e = GibbsRANSCodec(ROUTED_D, K_e, nu=4, q_bits=8, l_bits=16, device=device)
    K_d, _ = find_kmax_for_rate(ROUTED_D, args.dense_rate)
    codec_d = GibbsRANSCodec(ROUTED_D, K_d, nu=4, q_bits=8, l_bits=16, device=device)
    q = SphericalTrellisQuantizer(nu=4, device=device, tol_delta=0.10)
    signs = make_rht_signs(ROUTED_D, seed=42, device=device)
    slot_e = codec_e.slot_bytes
    slot_d = codec_d.slot_bytes
    print(f"[0] rANS experts rate {args.rate_bpe}: slot {slot_e} B + 2 B scale per 256 weights = {(slot_e+2)*8/256:.4f} bpw", flush=True)
    print(f"[0] rANS dense rate {args.dense_rate}: slot {slot_d} B + 2 B scale per 256 weights = {(slot_d+2)*8/256:.4f} bpw", flush=True)

    codec_stc2 = STCQuantTurboCodec(D=128, device=device)
    signs128 = make_rht_signs(128, seed=42, device=device)

    # Byte plan.
    hdrs = {}
    for i in range(1, NSHARDS + 1):
        hdrs[i] = read_header(os.path.join(SRC, shard_name(i)))
    def hot_bytes(lid):
        n = engram_hot[lid]["ids"].size
        return n * (4 + 64 + 4 + 2) + 256 * 2  # per row: int32 id, 64 B M, 2 x fp16 scale, 2 x u8 s0; fallback bf16
    # plan with the same structure as the writer (per shard headers)
    cat = plan(hdrs, kept, slot_e, slot_d, hot_bytes)
    plan_total = sum(cat.values())
    for c, b in sorted(cat.items()):
        print(f"    plan {c:24s} {b/1e9:9.4f} GB", flush=True)
    print(f"    plan total (before metadata, tokenizer, code) {plan_total/1e9:.4f} GB; budget {BUDGET_BYTES/1e9:.2f} GB", flush=True)
    if plan_total > BUDGET_BYTES * 0.995:
        print("[ABORT] planned total exceeds budget; lower --K or --engram-cap", flush=True)
        sys.exit(2)
    if args.plan_only:
        print("[plan-only] done", flush=True)
        return

    api = HfApi()
    api.create_repo(repo_id=rid, repo_type="model", private=True, exist_ok=True)
    import hf_job_dsv41_6gb_common as C  # noqa: E402  (watchdog)
    C.WATCHDOG.start()
    C.WATCHDOG.stage_begin("pack", 100 * 60, compute=False)
    info = api.repo_info(repo_id=rid, repo_type="model", files_metadata=True)
    remote_size = {sib.rfilename: (sib.size or 0) for sib in info.siblings}
    os.makedirs("/tmp/pack6", exist_ok=True)
    actual = {}

    for idx in range(1, NSHARDS + 1):
        fname = shard_name(idx)
        in_path = os.path.join(SRC, fname)
        out_path = os.path.join("/tmp/pack6", fname)
        t1 = time.time()
        if f"{args.subdir}/{fname}" in remote_size:
            actual[fname] = {"bytes": int(remote_size[f"{args.subdir}/{fname}"]), "experts": None,
                             "tensors": None, "wall_s": 0.0, "resumed": True}
            print(f"[{idx:02d}/48] {fname}: already in repo ({actual[fname]['bytes']/1e9:.4f} GB), skipped", flush=True)
            C.WATCHDOG.beat("skip")
            continue
        out = {}
        hdr = hdrs[idx]
        keys = set(hdr)
        n_exp = 0
        with safe_open(in_path, framework="pt", device="cpu") as f:
            for k in sorted(hdr):
                C.WATCHDOG.beat("tensor")
                if is_dropped(k):
                    continue
                if ".ffn.experts." in k:
                    L, eid = layer_expert_id(k)
                    if not k.endswith(".weight") or eid not in kept[L]:
                        continue
                    base = k[: -len(".weight")]
                    w = dequant_mxfp4(f.get_tensor(k), f.get_tensor(base + ".scale"))
                    sl, sc, _ = pack_matrix_rans(w, q, codec_e, args.rate_bpe, signs, D=ROUTED_D)
                    out[base + ".rans_slots"] = sl
                    out[base + ".rans_scale"] = sc
                    out[base + ".shape"] = torch.tensor(list(w.shape), dtype=torch.int32)
                    n_exp += 1
                    del w
                    continue
                if k.startswith("layers.") and k.endswith(".ffn.gate.bias"):
                    L = int(k.split(".")[1])
                    b = f.get_tensor(k).clone()
                    mask = torch.ones(N_EXPERTS, dtype=torch.bool)
                    for e in kept[L]:
                        mask[e] = False
                    b[mask] = PRUNED_BIAS
                    out[k] = b
                    continue
                if ".engram.embed." in k:
                    continue
                if k.endswith(".scale") and (k[: -len(".scale")] + ".weight") in hdr and is_quant_dense(k[: -len(".scale")] + ".weight", hdr, keys):
                    continue
                if is_quant_dense(k, hdr, keys):
                    base = k[: -len(".weight")]
                    w_raw = f.get_tensor(k)
                    if w_raw.dtype == torch.float8_e4m3fn:
                        w = dequant_mxfp8(w_raw, f.get_tensor(base + ".scale"))
                    else:
                        w = w_raw.to(device).float()
                    sl, sc, _ = pack_matrix_rans(w, q, codec_d, args.dense_rate, signs, D=ROUTED_D)
                    out[base + ".rans_slots"] = sl
                    out[base + ".rans_scale"] = sc
                    out[base + ".shape"] = torch.tensor(list(w.shape), dtype=torch.int32)
                    del w, w_raw
                    continue
                out[k] = f.get_tensor(k)

            # Engram hot table for this shard.
            for lid in ENGRAM_LAYERS:
                if idx != (47 if lid == 1 else 48):
                    continue
                hot = engram_hot[lid]
                ids = hot["ids"]
                N = ids.size
                # Bulk coalesced fetch of exactly the hot rows (no per-row mount reads).
                ids_f, Wraw, Sraw = C.fetch_engram_rows(in_path, lid, ids)
                assert np.array_equal(ids_f, ids), "fetched ids differ from hot ids"
                M_all = torch.empty((N, 2, 8), dtype=torch.int32)
                sc_all = torch.empty((N, 2), dtype=torch.float16)
                s0_all = torch.empty((N, 2), dtype=torch.uint8)
                fb_acc = torch.zeros(256, dtype=torch.float64, device=device)
                cnt_t = torch.from_numpy(hot["counts"]).to(device, torch.float64)
                step = 65536
                nmse_chunk = -1.0
                for st in range(0, N, step):
                    en = min(st + step, N)
                    Wt = torch.from_numpy(Wraw[st:en]).view(torch.float8_e4m3fn).to(device).float()
                    St = torch.exp2(torch.from_numpy(Sraw[st:en]).to(device).float() - 127.0)  # E8M0
                    vals = (Wt.unflatten(-1, (-1, 32)) * St.unsqueeze(-1)).flatten(-2)
                    M_c, sc_c, s0_c, nmse = pack_matrix_stc2(vals, codec_stc2, signs128, chunk_blocks=262144, antipodal=False, measure_nmse=(st == 0))
                    if st == 0:
                        nmse_chunk = nmse
                    M_all[st:en] = M_c.t().reshape(en - st, 2, 8)
                    sc_all[st:en] = sc_c.reshape(en - st, 2).cpu()
                    s0_all[st:en] = s0_c.reshape(en - st, 2).cpu()
                    fb_acc += (vals.double() * cnt_t[st:en].unsqueeze(-1)).sum(dim=0)
                    del Wt, St, vals
                fb = (fb_acc / cnt_t.sum()).to(torch.bfloat16).cpu()
                base = f"layers.{lid}.engram.hot"
                out[f"{base}.ids"] = torch.from_numpy(ids.astype(np.int32))
                out[f"{base}.stc2_m"] = M_all
                out[f"{base}.stc2_scale"] = sc_all
                out[f"{base}.stc2_s0"] = s0_all
                out[f"{base}.fallback"] = fb
                print(f"    engram L{lid}: {N} hot rows, STC2 nmse(sample)={nmse_chunk:.4f}", flush=True)

        if not out:
            print(f"[{idx:02d}/48] {fname}: no kept tensors, skipped", flush=True)
            continue
        save_file(out, out_path)
        size = os.path.getsize(out_path)
        api.upload_file(path_or_fileobj=out_path, path_in_repo=f"{args.subdir}/{fname}", repo_id=rid,
                        repo_type="model", commit_message=f"Add {args.subdir}/{fname} (6GB exp)")
        actual[fname] = {"bytes": size, "experts": n_exp, "tensors": len(out), "wall_s": round(time.time() - t1, 1)}
        print(f"[{idx:02d}/48] {fname}: {size/1e9:.4f} GB, experts={n_exp}, {time.time()-t1:.0f}s", flush=True)
        os.remove(out_path)
        torch.cuda.empty_cache()

    # Small files: config, tokenizer, and inference code.
    small = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
    small_bytes = 0
    for fn in small:
        p = os.path.join(SRC, fn)
        api.upload_file(path_or_fileobj=p, path_in_repo=f"{args.subdir}/{fn}", repo_id=rid, repo_type="model",
                        commit_message=f"Add {fn}")
        small_bytes += os.path.getsize(p)
    inf_dir = os.path.join(SRC, "inference")
    for fn in sorted(os.listdir(inf_dir)):
        if fn.endswith(".py") or fn == "config.json":
            p = os.path.join(inf_dir, fn)
            api.upload_file(path_or_fileobj=p, path_in_repo=f"{args.subdir}/inference/{fn}", repo_id=rid,
                            repo_type="model", commit_message=f"Add inference/{fn}")
            small_bytes += os.path.getsize(p)

    manifest = {
        "format": "stc-6gb-exp",
        "K_per_layer": args.K,
        "kept_experts": {str(L): kept_report[L] for L in range(N_LAYERS)},
        "router": "pruned experts masked with gate bias -1e4; top-k weights renormalized over survivors",
        "dense": {"codec": "gibbs-rans", "rate_bpe": args.dense_rate, "slot_bytes": slot_d},
        "experts": {"codec": "gibbs-rans", "rate_bpe": args.rate_bpe, "slot_bytes": slot_e},
        "engram": {str(lid): {"hot_rows": int(engram_hot[lid]["ids"].size),
                              "accesses_total": engram_hot[lid]["accesses_total"],
                              "accesses_covered": engram_hot[lid]["accesses_covered"],
                              "unique_rows_in_calibration": engram_hot[lid]["unique_total"],
                              "cold_lookup": "shared fallback row (count-weighted mean of hot rows)"}
                   for lid in ENGRAM_LAYERS},
        "dropped": ["mtp", "vision", "aligner", "image tokens"],
        "planned_bytes": {k: int(v) for k, v in cat.items()},
        "shards": actual,
        "small_files_bytes": small_bytes,
        "wall_s": round(time.time() - t0, 1),
    }
    mp = "/tmp/pack6/manifest.json"
    with open(mp, "w") as f:
        json.dump(manifest, f, indent=2)
    api.upload_file(path_or_fileobj=mp, path_in_repo=f"{args.subdir}/manifest.json", repo_id=rid,
                    repo_type="model", commit_message="Add 6GB manifest")
    total_shards = sum(v["bytes"] for v in actual.values())
    print(f"[DONE] shards {total_shards/1e9:.4f} GB, small files {small_bytes/1e9:.4f} GB, wall {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

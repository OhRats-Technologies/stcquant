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
#   "datasets",
# ]
# ///
"""Calibration job for the experimental 6 GB DeepSeek-V4.1-Flash-1214 student.

One batched teacher-forced pass over 128 x 512 = 65,536 calibration tokens (prose, code,
math). Records per-layer, per-expert routing usage, routing mass, and sensitivity
sum_t w_te ||E_e(x_t)||, plus engram row access counts. A held-out pass (32 x 512 tokens,
disjoint documents) stores the teacher top-64 log-probs for the student evaluation. Teacher
greedy continuations of three prompts are also stored.

Outputs are uploaded to the private repo under calibration/.
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_job_dsv41_6gb_common as C  # noqa: E402

L = 512
N_CAL = {"prose": 48, "code": 40, "math": 40}
N_HO = {"prose": 12, "code": 10, "math": 10}


def fineweb_docs(skip: int, n: int):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    out = []
    for i, ex in enumerate(ds):
        if i < skip:
            continue
        out.append(ex["text"])
        if len(out) >= n:
            break
    return out


def code_docs(split: str, n: int):
    """MBPP Python problems (public). Calibration uses train+validation; held-out uses test."""
    from datasets import load_dataset
    splits = ["train", "validation"] if split == "train" else [split]
    out = []
    for sp in splits:
        ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
        for ex in ds:
            out.append(ex["text"] + "\n" + ex["code"] + "\n" + "\n".join(ex["test_list"]))
            if len(out) >= n:
                return out, f"mbpp:{'+'.join(splits)}"
    return out, f"mbpp:{'+'.join(splits)}"


def math_docs(split: str, n: int):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for ex in ds:
        out.append(ex["question"] + "\n" + ex["answer"])
        if len(out) >= n:
            break
    return out


def pack_seqs(tok, docs, n_seq: int):
    toks = []
    need = n_seq * L
    for d in docs:
        toks.extend(tok(d, add_special_tokens=False)["input_ids"])
        toks.append(tok.eos_token_id)
        if len(toks) >= need:
            break
    if len(toks) < need:
        raise RuntimeError(f"only {len(toks)} tokens for {n_seq} x {L}")
    return np.asarray(toks[:need], dtype=np.int64).reshape(n_seq, L)


def balance_stats(counts: np.ndarray):
    """Per-layer usage balance. counts: [layers, experts]."""
    out = []
    E_ = counts.shape[1]
    for l in range(counts.shape[0]):
        c = counts[l].astype(np.float64)
        tot = c.sum()
        p = c / max(tot, 1.0)
        nz = p[p > 0]
        H = float(-(nz * np.log(nz)).sum()) / np.log(E_)
        srt = np.sort(c)[::-1]
        cum = np.cumsum(srt) / max(tot, 1.0)
        out.append({
            "layer": l,
            "assignments": int(tot),
            "experts_used": int((c > 0).sum()),
            "entropy_norm": round(H, 4),
            "gini": round(C.gini(c), 4),
            "max_over_mean": round(float(c.max() / max(tot / E_, 1e-9)), 3),
            "max_over_min_nonzero": round(float(c.max() / max(c[c > 0].min(), 1.0)), 2) if (c > 0).any() else None,
            "experts_for_50pct": int(np.searchsorted(cum, 0.5) + 1),
            "experts_for_90pct": int(np.searchsorted(cum, 0.9) + 1),
        })
    return out

LOCAL_SRC = "/tmp/src"


def log_ram():
    import subprocess
    print(subprocess.run(["free", "-g"], capture_output=True, text=True).stdout, flush=True)


def prefetch_shards(shard_ids):
    """Copy source shards from the /model mount to local disk with parallel workers.

    Logs bytes, seconds and GB/s per shard and in total. Layer shards are read every forward,
    so local NVMe replaces repeated mount reads of about 300 GB.
    """
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(LOCAL_SRC, exist_ok=True)
    t0 = time.time()

    def one(i):
        name = f"model-{i:05d}-of-00048.safetensors"
        src, dst = os.path.join("/model", name), os.path.join(LOCAL_SRC, name)
        t = time.time()
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            print(f"    prefetch shard {i:02d}: local copy size matches, skipped", flush=True)
        else:
            shutil.copyfile(src, dst)
        nb = os.path.getsize(dst)
        dt = time.time() - t
        return i, nb, dt

    total = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, nb, dt in ex.map(one, shard_ids):
            C.WATCHDOG.beat("prefetch")
            total += nb
            print(f"    prefetch shard {i:02d}: {nb/1e9:.2f} GB in {dt:.1f}s ({nb/1e9/max(dt,1e-6):.2f} GB/s)", flush=True)
    el = time.time() - t0
    print(f"[prefetch] {len(shard_ids)} shards, {total/1e9:.1f} GB in {el:.0f}s = {total/1e9/max(el,1e-6):.2f} GB/s", flush=True)


def gpu_sampler(stop_evt, period=15):
    """Print GPU utilization and memory every period seconds; any nonzero reading feeds the watchdog."""
    import subprocess
    import threading

    def run():
        while not stop_evt.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            try:
                util = int(out.split(",")[0])
            except ValueError:
                util = -1
            if util > 0:
                C.WATCHDOG.gpu_busy()
            print(f"    [gpu] util {util}%, mem {out}", flush=True)
            stop_evt.wait(period)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp")
    ap.add_argument("--batch-chunk", type=int, default=32)
    ap.add_argument("--attn-batch", type=int, default=8)
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--ckpt-every", type=int, default=2, help="save calibration stats every N groups")
    args = ap.parse_args()
    device = torch.device("cuda")
    C.WATCHDOG.start()
    print(f"[0] GPU {torch.cuda.get_device_name(0)} {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    t0 = time.time()
    ckpt = C.Ckpt(args.repo_id)
    tok = AutoTokenizer.from_pretrained("/model")

    print("[1] Building datasets", flush=True)
    prose_c = fineweb_docs(0, 80)
    code_c, code_src = code_docs("train", 600)
    math_c = math_docs("train", 160)
    prose_h = fineweb_docs(3000, 60)
    code_h, _ = code_docs("test", 120)
    math_h = math_docs("test", 40)
    cal_seqs = np.concatenate([
        pack_seqs(tok, prose_c, N_CAL["prose"]),
        pack_seqs(tok, code_c, N_CAL["code"]),
        pack_seqs(tok, math_c, N_CAL["math"]),
    ])
    ho_seqs = np.concatenate([
        pack_seqs(tok, prose_h, N_HO["prose"]),
        pack_seqs(tok, code_h, N_HO["code"]),
        pack_seqs(tok, math_h, N_HO["math"]),
    ])
    cal_t = torch.from_numpy(cal_seqs)
    ho_t = torch.from_numpy(ho_seqs)
    print(f"    calibration tokens: {cal_seqs.size}, held-out tokens: {ho_seqs.size}, code source: {code_src}", flush=True)

    # Stage: prefetch (skips shards whose local size already matches).
    C.WATCHDOG.stage_begin("prefetch", 40 * 60, compute=False)
    log_ram()
    t_pf = time.time()
    prefetch_shards(list(range(1, 3)) + list(range(3, 43)) + [43])
    print(f"[prefetch] done in {time.time()-t_pf:.0f}s", flush=True)
    stop_evt = threading.Event()
    gpu_sampler(stop_evt)

    # Stage: build the teacher (lazy experts from local disk, engram placeholder).
    C.WATCHDOG.stage_begin("build", 30 * 60, compute=False)
    stats = C.CalStats(device)
    net, cache = C.build_net("/model", LOCAL_SRC, "/model", "native", tok, device,
                             max_seq_len=L, max_batch=args.batch_chunk, cache_entries=0, stats=stats,
                             attn_batch=args.attn_batch)
    print(f"[2] Teacher built in {time.time()-t0:.0f}s, VRAM {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    # Stage: engram rows. Precompute ids without a forward, bulk-fetch, keep in RAM.
    C.WATCHDOG.stage_begin("engram", 45 * 60, compute=False)
    if ckpt.has("engram.done"):
        cz = np.load(ckpt.get("engram_counts.npz"))
        cal_counts = {lid: (cz[f"ids_L{lid}"], cz[f"counts_L{lid}"]) for lid in C.ENGRAM_LAYER_IDS}
        for lid in C.ENGRAM_LAYER_IDS:
            z = np.load(ckpt.get(f"engram_L{lid}.npz"))
            net.layers[lid].engram.embed = C.BulkEngram(z["ids"], z["W"], z["S"], lid, stats, device)
    else:
        cal_counts = C.precompute_engram_ids(net, [cal_t], device)
        ho_counts = C.precompute_engram_ids(net, [ho_t], device)
        for lid in C.ENGRAM_LAYER_IDS:
            u = np.union1d(cal_counts[lid][0], ho_counts[lid][0])
            ids_u, W, S = C.fetch_engram_rows(os.path.join("/model", C.engram_shard_for_layer(lid)), lid, u)
            C.WATCHDOG.beat("fetch done")
            np.savez(f"/tmp/ckpt_engram_L{lid}.npz", ids=ids_u, W=W, S=S)
            ckpt.put(f"/tmp/ckpt_engram_L{lid}.npz", f"engram_L{lid}.npz")
            net.layers[lid].engram.embed = C.BulkEngram(ids_u, W, S, lid, stats, device)
        np.savez("/tmp/ckpt_engram_counts.npz", **{f"ids_L{l}": cal_counts[l][0] for l in C.ENGRAM_LAYER_IDS},
                 **{f"counts_L{l}": cal_counts[l][1] for l in C.ENGRAM_LAYER_IDS})
        ckpt.put("/tmp/ckpt_engram_counts.npz", "engram_counts.npz")
        ckpt.put_json({"done": True}, "engram.done")
    log_ram()

    # Stage: calibration forwards (resumable by group).
    C.WATCHDOG.stage_begin("calibration", 90 * 60, compute=True)
    N = cal_t.shape[0]
    bc = args.batch_chunk
    groups = [(0, 1)] + [(c, min(c + bc, N)) for c in range(1, N, bc)]
    done = 0
    if ckpt.has("calib_progress.json"):
        prog = json.load(open(ckpt.get("calib_progress.json")))
        z = np.load(ckpt.get("calib_stats.npz"))
        stats.counts = torch.from_numpy(z["counts"]).to(device)
        stats.mass = torch.from_numpy(z["mass"]).to(device)
        stats.sens = torch.from_numpy(z["sens"]).to(device)
        done = prog["groups_done"]
        print(f"    resuming calibration at group {done} of {len(groups)}", flush=True)
    for gi, (a, b) in enumerate(groups):
        if gi < done:
            continue
        t_c = time.time()
        _ = C.batched_prefill_hidden(net, cal_t[a:b], device)
        torch.cuda.synchronize()
        dt = time.time() - t_c
        stats.engram_rows.clear()
        torch.cuda.empty_cache()
        C.WATCHDOG.beat("calib")
        print(f"    group {gi} seqs {a}..{b-1}: {dt:.0f}s, {(b-a)*L/dt:.0f} tok/s, "
              f"max_memory_allocated {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        if (gi + 1) % args.ckpt_every == 0 or gi == len(groups) - 1:
            np.savez("/tmp/ckpt_calib_stats.npz", counts=stats.counts.cpu().numpy(),
                     mass=stats.mass.cpu().numpy(), sens=stats.sens.cpu().numpy())
            ckpt.put("/tmp/ckpt_calib_stats.npz", "calib_stats.npz")
            ckpt.put_json({"groups_done": gi + 1, "groups_total": len(groups)}, "calib_progress.json")
            print(f"    checkpoint saved at group {gi+1}/{len(groups)}", flush=True)
    counts = stats.counts.cpu().numpy()
    mass = stats.mass.cpu().numpy()
    sens = stats.sens.cpu().numpy()
    n_cal_assign = int(counts.sum() / 40)

    # Stage: held-out teacher targets (after calibration statistics are saved).
    C.WATCHDOG.stage_begin("heldout", 30 * 60, compute=True)
    if ckpt.has("heldout.done"):
        hz = np.load(ckpt.get("heldout.npz"))
        t_idx, t_logp, t_logz, t_tgt = (torch.from_numpy(hz[k]) for k in ("top_idx", "top_logp", "logz", "tgt_logit"))
    else:
        hidden = C.batched_prefill_hidden(net, ho_t, device)
        t_idx, t_logp, t_logz, t_tgt = C.teacher_targets(net, hidden, ho_t)
        del hidden
        torch.cuda.synchronize()
        np.savez("/tmp/ckpt_heldout.npz", top_idx=t_idx.numpy(), top_logp=t_logp.numpy(),
                 logz=t_logz.numpy(), tgt_logit=t_tgt.numpy())
        ckpt.put("/tmp/ckpt_heldout.npz", "heldout.npz")
        ckpt.put_json({"done": True}, "heldout.done")
    print(f"[4] held-out teacher targets ready", flush=True)

    # Stage: teacher greedy continuations.
    C.WATCHDOG.stage_begin("teacher_gen", 30 * 60, compute=True)
    cache.max_entries = 600
    for lid in C.ENGRAM_LAYER_IDS:
        be = net.layers[lid].engram.embed
        be.shard_path = os.path.join("/model", C.engram_shard_for_layer(lid))
        be.allow_fetch = True  # generated tokens may hit rows outside the calibration set
    if ckpt.has("teacher_gen.json"):
        gens = json.load(open(ckpt.get("teacher_gen.json")))
    else:
        gens = {}
        for p in C.GEN_PROMPTS:
            t3 = time.time()
            gens[p] = C.greedy_generate(net, tok, p, device, n_new=args.n_gen)
            C.WATCHDOG.beat("gen")
            print(f"[5] teacher gen ({time.time()-t3:.0f}s): {p!r} -> {gens[p]!r}", flush=True)
        ckpt.put_json(gens, "teacher_gen.json")
    stop_evt.set()

    # Summaries and final outputs.
    bal = balance_stats(counts)
    eng_summary, npz_eng = {}, {}
    os.makedirs("/tmp/calib_out", exist_ok=True)
    for lid, (ids, cnt) in cal_counts.items():
        total = int(cnt.sum())
        n1 = int((cnt == 1).sum())
        eng_summary[str(lid)] = {
            "accesses": total, "unique_rows": int(ids.size), "singletons": n1,
            "good_turing_unseen_mass": round(n1 / max(total, 1), 6), "max_count": int(cnt.max()),
            "top1000_share": round(float(np.sort(cnt)[::-1][:1000].sum() / total), 4),
        }
        npz_eng[f"ids_L{lid}"] = ids.astype(np.int64)
        npz_eng[f"counts_L{lid}"] = cnt.astype(np.int64)
    np.savez_compressed("/tmp/calib_out/calib_stats.npz", counts=counts, mass=mass, sens=sens)
    np.savez_compressed("/tmp/calib_out/engram_counts.npz", **npz_eng)
    ho_teacher_nll = float((t_logz - t_tgt).mean().item())
    np.savez_compressed("/tmp/calib_out/heldout_teacher.npz", eval_ids=ho_seqs.astype(np.int32),
                        top_idx=t_idx.numpy(), top_logp=t_logp.numpy(), logz=t_logz.numpy(),
                        tgt_logit=t_tgt.numpy())
    summary = {
        "calibration_tokens": int(cal_seqs.size),
        "calibration_categories": {"prose": N_CAL["prose"], "code": N_CAL["code"], "math": N_CAL["math"]},
        "code_source": code_src,
        "heldout_tokens_scored": int(ho_seqs.shape[0] * (L - 1)),
        "heldout_teacher_ppl": round(float(np.exp(ho_teacher_nll)), 4),
        "assignments_per_layer": n_cal_assign,
        "balance_per_layer": bal,
        "engram": eng_summary,
        "teacher_greedy": gens,
        "wall_s": round(time.time() - t0, 1),
        "batch_chunk": bc, "attn_batch": args.attn_batch,
    }
    with open("/tmp/calib_out/calib_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("balance_per_layer",)}, indent=2), flush=True)
    ent = [b["entropy_norm"] for b in bal]
    gi_ = [b["gini"] for b in bal]
    print(f"[6] balance: entropy_norm min/mean/max {min(ent):.3f}/{np.mean(ent):.3f}/{max(ent):.3f}, "
          f"gini min/mean/max {min(gi_):.3f}/{np.mean(gi_):.3f}/{max(gi_):.3f}", flush=True)
    for fn in ["calib_stats.npz", "engram_counts.npz", "heldout_teacher.npz", "calib_summary.json"]:
        ckpt.api.upload_file(path_or_fileobj=os.path.join("/tmp/calib_out", fn), path_in_repo=f"calibration/{fn}",
                             repo_id=args.repo_id, repo_type="model", commit_message=f"calibration: {fn}")
    print(f"[DONE] uploaded calibration/ to {args.repo_id} (private) in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

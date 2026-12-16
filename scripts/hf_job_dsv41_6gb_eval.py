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
"""Held-out evaluation of the 6 GB student (and the stc-1.0 reference with --mode stc1).

Teacher-forced metrics use the 32 x 512 held-out sequences from calibration/heldout_teacher.npz
(teacher top-64 log-probs and target logits computed by the full native model). Metrics:
top-1 agreement, top-5 containment of the teacher top-1, KL lower bound (top-64 support plus one
tail bucket), and student PPL against the held-out next tokens. Three greedy generations are
compared with the teacher's greedy continuations from calibration/calib_summary.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_job_dsv41_6gb_common as C  # noqa: E402


def common_prefix_chars(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pack", "stc1"], default="pack")
    ap.add_argument("--repo-id", default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant-6GB-exp")
    ap.add_argument("--model-dir", default="/stc6/stc-6gb")
    ap.add_argument("--shard-dir", default="/stc6/stc-6gb")
    ap.add_argument("--engram-dir", default="/stc6/stc-6gb")
    ap.add_argument("--cache-entries", type=int, default=600)
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--label", default="student")
    args = ap.parse_args()
    device = torch.device("cuda")
    t0 = time.time()
    C.WATCHDOG.stall_s = 900.0  # expert reads from the artifact can take minutes per layer
    C.WATCHDOG.gpu_idle_s = 900.0
    C.WATCHDOG.start()
    C.WATCHDOG.stage_begin("eval", 90 * 60, compute=False)
    ckpt = C.Ckpt(args.repo_id)
    if ckpt.has(f"eval_{args.label}.json"):
        print(f"    resuming: checkpoints/eval_{args.label}.json already present; nothing to do", flush=True)
        print("[RESULT] " + open(ckpt.get(f"eval_{args.label}.json")).read(), flush=True)
        return
    print(f"[0] {args.label}: mode={args.mode} shard_dir={args.shard_dir} GPU={torch.cuda.get_device_name(0)}", flush=True)

    C.WATCHDOG.beat("start")
    tz = np.load(hf_hub_download(args.repo_id, "calibration/heldout_teacher.npz", repo_type="model"))
    summ = json.load(open(hf_hub_download(args.repo_id, "calibration/calib_summary.json", repo_type="model")))
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    net, cache = C.build_net(args.model_dir, args.shard_dir, args.engram_dir, args.mode, tok, device,
                             max_seq_len=512, max_batch=32, cache_entries=args.cache_entries,
                             rate_bpe=0.80, dense_rate=2.50)
    print(f"[1] built in {time.time()-t0:.0f}s, VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    C.WATCHDOG.beat("built")
    ids = torch.from_numpy(tz["eval_ids"].astype(np.int64))
    t1 = time.time()
    hidden = C.batched_prefill_hidden(net, ids, device)
    m = C.student_vs_teacher(
        net, hidden, ids,
        torch.from_numpy(tz["top_idx"]), torch.from_numpy(tz["top_logp"]),
        torch.from_numpy(tz["logz"]), torch.from_numpy(tz["tgt_logit"]),
    )
    del hidden
    torch.cuda.empty_cache()
    m["teacher_ppl_heldout"] = summ["heldout_teacher_ppl"]
    m["eval_s"] = round(time.time() - t1, 1)
    print(f"[2] teacher-forced ({args.label}): " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)

    gens = {}
    for p in C.GEN_PROMPTS:
        t2 = time.time()
        g = C.greedy_generate(net, tok, p, device, n_new=args.n_gen)
        ref = summ["teacher_greedy"][p]
        cp = common_prefix_chars(g, ref)
        gens[p] = {"student": g, "teacher": ref, "common_prefix_chars": cp,
                   "teacher_chars": len(ref), "gen_s": round(time.time() - t2, 1)}
        print(f"[3] gen {p!r}\n    student: {g!r}\n    teacher: {ref!r}\n    common prefix chars: {cp}/{len(ref)}", flush=True)

    out = {"label": args.label, "mode": args.mode, "teacher_forced": m, "generation": gens,
           "wall_s": round(time.time() - t0, 1)}
    print("[RESULT] " + json.dumps(out), flush=True)
    ckpt.put_json(out, f"eval_{args.label}.json")


if __name__ == "__main__":
    main()

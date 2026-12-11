#!/usr/bin/env python3
"""
Multi-Seed 1,048,576-Token RULER Evaluation on Qwen4-35B-A3B (Single 24 GB RTX 3090, OPQuant)
==============================================================================================
Runs 5 independent random seeds x 3 RULER tasks = 15 queries at ~955K-token prefix inside a
1,048,576-token KV context (100% VRAM + all 10,240 experts + MTP). Every seed randomizes:
  - 4 distinct 7-digit MK-NIAH magic numbers and jittered needle depths
  - 5-hop VT literal value and jittered assignment depths
  - Top-3 FWE coded target words (shuffled from a 15-word pool) and random positions
Uses prefix pinning so each seed pays one 1M prefill (~13.5 min) and answers all 3 tasks (~6s).
Saves incrementally after each seed and computes exact Wilson 95% CI on task-level recall.
"""

import json
import math
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
OUT_PATH = OPQ_DIR / "benchmarks" / "results" / "qwen4_35b_ruler_1m_multiseed_opquant_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks" / "scripts"))
import bench_aalcr_ruler as bar

SEEDS = [101, 202, 303, 404, 505]
WORD_POOL = [
    "zephyrine", "quasaric", "velveteen", "alabaster", "obsidian",
    "cobaltine", "tangerine", "cinnabar", "gossamer", "halcyon",
    "boulder", "lantern", "cistern", "spindle", "granite",
    "thicket", "mariner", "cobble",
]


def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def build_randomized_ruler(tok, target_tokens: int, seed: int, _depth: int = 0):
    rng = random.Random(seed)
    mk_pairs = [
        ("K-ALPHA-91", str(rng.randint(1000000, 9999999))),
        ("K-BETA-44", str(rng.randint(1000000, 9999999))),
        ("K-GAMMA-77", str(rng.randint(1000000, 9999999))),
        ("K-DELTA-23", str(rng.randint(1000000, 9999999))),
    ]
    vt_val = str(rng.randint(10000, 99999))
    vt_hops = [
        f"ASSIGNMENT LOG: VAR X0 = {vt_val}.",
        "ASSIGNMENT LOG: VAR X1 = X0.",
        "ASSIGNMENT LOG: VAR X2 = X1.",
        "ASSIGNMENT LOG: VAR X3 = X2.",
        "ASSIGNMENT LOG: VAR X4 = X3.",
        "ASSIGNMENT LOG: VAR X5 = X4.",
    ]
    pool = list(WORD_POOL)
    rng.shuffle(pool)
    fwe_targets = [(pool[0], 16), (pool[1], 13), (pool[2], 10)]
    fwe_distractors = pool[3:11]

    filler_tpl = [
        "Archive record #{i}: Regional telemetry station S-{a} logged pressure {b} hPa and wind {c} km/h under standard operating watch.",
        "Archive record #{i}: Municipal ledger entry L-{a} reconciled batch {b} with audit code {c} and zero pending discrepancies.",
        "Archive record #{i}: Transit corridor T-{a} dispatched freight consist {b} past milepost {c} on nominal schedule.",
    ]
    # Calibrate exact tokens/line on 120 sample lines so prefix lands cleanly at ~960K tokens (no overshoot!)
    sample_lines = [
        filler_tpl[i % 3].format(i=10000 + i, a=512, b=5120, c=512)
        for i in range(120)
    ]
    tpl_est = len(tok.encode("\n".join(sample_lines), add_special_tokens=False)) / 120.0
    n_lines = max(100, int((target_tokens - 1500) / tpl_est))
    lines = [
        filler_tpl[i % 3].format(i=i, a=rng.randint(100, 999), b=rng.randint(1000, 9999), c=rng.randint(100, 999))
        for i in range(n_lines)
    ]

    # Jittered MK-NIAH positions across 8%..92%
    base_mk = [0.09, 0.34, 0.64, 0.89]
    used = set()
    for idx, (k, v) in enumerate(mk_pairs):
        pos = max(5, min(n_lines - 5, int(n_lines * (base_mk[idx] + rng.uniform(-0.025, 0.025)))))
        while pos in used:
            pos += 1
        used.add(pos)
        lines[pos] = f"SPECIAL RECORD: The magic number for key {k} is {v}."

    # Jittered 5-hop VT positions
    for idx, stmt in enumerate(vt_hops):
        pos = max(5, min(n_lines - 5, int(n_lines * (0.14 + idx * 0.145 + rng.uniform(-0.02, 0.02)))))
        while pos in used:
            pos += 1
        used.add(pos)
        lines[pos] = stmt

    # FWE targets & distractors
    for word, count in fwe_targets:
        for c in range(count):
            pos = max(2, min(n_lines - 3, int(n_lines * (0.04 + 0.92 * (c + 0.5) / count)) + rng.randint(-5, 5)))
            while pos in used:
                pos = (pos + 1) % (n_lines - 3) + 2
            used.add(pos)
            lines[pos] = f"CODED WORD ENTRY: {word}."
    for word in fwe_distractors:
        for _ in range(3):
            pos = rng.randint(5, n_lines - 5)
            while pos in used:
                pos = (pos + 7) % (n_lines - 5) + 2
            used.add(pos)
            lines[pos] = f"CODED WORD ENTRY: {word}."

    header = "<|im_start|>user\nBelow is a long archive of records.\n\n"
    prefix_ids = tok.encode(header + "\n".join(lines), add_special_tokens=False)
    max_pref = target_tokens - 1200
    if len(prefix_ids) > max_pref and _depth < 4:
        ratio = max_pref / len(prefix_ids)
        return build_randomized_ruler(tok, int(target_tokens * ratio * 0.97), seed=seed, _depth=_depth + 1)

    queries = [
        {
            "task": "MK-NIAH",
            "prompt": "\n\nQuestion: From the SPECIAL RECORD entries above, list the exact magic numbers for keys K-ALPHA-91, K-BETA-44, K-GAMMA-77, and K-DELTA-23.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": [v for _, v in mk_pairs],
        },
        {
            "task": "VT-5hop",
            "prompt": f"\n\nQuestion: From the ASSIGNMENT LOG entries above, trace all variable assignments and list EVERY variable name (X0 through X5) that holds the value {vt_val}.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": ["X0", "X1", "X2", "X3", "X4", "X5"],
        },
        {
            "task": "FWE-Top3",
            "prompt": "\n\nQuestion: From the CODED WORD ENTRY lines above, what are the 3 most frequently occurring coded words? List them.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            "targets": [w for w, _ in fwe_targets],
        },
    ]
    items = []
    for q in queries:
        suf = tok.encode(q["prompt"], add_special_tokens=False)
        items.append({"task": q["task"], "targets": q["targets"], "full_ids": prefix_ids + suf, "pin": len(prefix_ids)})
    return {"seed": seed, "prefix_tokens": len(prefix_ids), "items": items}


def score_item(task: str, targets: list[str], pred: str) -> float:
    low = pred.lower()
    hits = 0
    for t in targets:
        if task == "VT-5hop":
            if re.search(rf"\b{re.escape(t.lower())}\b", low):
                hits += 1
        else:
            if t.lower() in low:
                hits += 1
    return hits / max(len(targets), 1)


def main():
    t0 = time.time()
    print(f"=== 1M-TOKEN MULTI-SEED RULER ({len(SEEDS)} seeds x 3 tasks = {len(SEEDS)*3} queries) STARTED: {datetime.now()} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bar.TOK_DIR, local_files_only=True)

    payload = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {
        "model": "Qwen4-35B-A3B (OPQuant K4/V2 + Q8 indexer)",
        "max_context": 1048576,
        "max_new": 2048,
        "seeds": {},
    }

    for seed in SEEDS:
        skey = str(seed)
        if skey in payload["seeds"]:
            print(f"[SKIP] Seed {seed} already completed.", flush=True)
            continue

        suite = build_randomized_ruler(tok, 965000, seed=seed)
        print(f"\n>>> [Seed {seed}] Built 1M RULER prefix: {suite['prefix_tokens']:,} tokens", flush=True)
        srv = bar.StrataServer(bar.AKVQ_BIN, 1048576, f"akvq1m_s{seed}")
        seed_res = {"seed": seed, "prefix_tokens": suite["prefix_tokens"], "tasks": []}
        try:
            for item in suite["items"]:
                out_ids, meta = srv.generate(item["full_ids"], max_new=2048, pin=item["pin"])
                pred = tok.decode(out_ids, skip_special_tokens=True).strip()
                sc = score_item(item["task"], item["targets"], pred)
                seed_res["tasks"].append({
                    "task": item["task"],
                    "score": round(sc, 4),
                    "exact_pass": sc == 1.0,
                    "targets": item["targets"],
                    "n_out_tokens": len(out_ids),
                    "meta": meta,
                    "pred_preview": pred[:300],
                })
                print(
                    f"  [Seed {seed} | {item['task']:8s}] score={sc*100:6.2f}% | "
                    f"pf={meta['pf_ms']/1000:.1f}s dec={meta['dec_ms']/1000:.2f}s n_gen={meta['n_gen']}",
                    flush=True,
                )
        finally:
            try:
                srv.proc.terminate()
                srv.proc.wait(timeout=15)
            except Exception:
                srv.proc.kill()
            srv.stderr_log.close()

        payload["seeds"][skey] = seed_res
        # Recompute aggregate stats & Wilson 95% CI after every seed
        all_tasks = [t for s in payload["seeds"].values() for t in s["tasks"]]
        n_q = len(all_tasks)
        mean_sc = sum(t["score"] for t in all_tasks) / max(n_q, 1)
        exact_n = sum(int(t["exact_pass"]) for t in all_tasks)
        ci_lo, ci_hi = wilson_ci(exact_n, n_q)
        per_task = {}
        for tn in ("MK-NIAH", "VT-5hop", "FWE-Top3"):
            ts = [t for t in all_tasks if t["task"] == tn]
            per_task[tn] = {
                "n": len(ts),
                "mean_score": round(sum(t["score"] for t in ts) / max(len(ts), 1), 4),
                "exact_passes": sum(int(t["exact_pass"]) for t in ts),
            }
        payload["summary"] = {
            "completed_seeds": len(payload["seeds"]),
            "total_queries": n_q,
            "mean_fractional_score": round(mean_sc, 4),
            "exact_passes": exact_n,
            "exact_pass_rate": round(exact_n / max(n_q, 1), 4),
            "wilson_95ci_exact_pass": [round(ci_lo, 4), round(ci_hi, 4)],
            "per_task": per_task,
            "wall_min": round((time.time() - t0) / 60.0, 2),
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2))

    print(f"\n=== 1M MULTI-SEED RULER COMPLETE ===\n{json.dumps(payload['summary'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()

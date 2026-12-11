#!/usr/bin/env python3
"""
Resume OPQuant Final Benchmarks:
  1. Finishes the remaining Clean RULER 32K rows on Qwen3-4B (kivi_2b, polykv_k8v3, opquant_k6v4)
     while preserving the 7 already-completed rows from the overnight run.
  2. Runs the RTX 3090 GPU quantization microbenchmark.
  3. Frees PyTorch GPU memory and runs Qwen4-35B-A3B RULER 1M (100% VRAM + MTP, max_new=2048).
  4. Generates docs/BENCHMARKS.md, commits all results/scripts, and pushes to OhRats-Technologies/opq.
"""

import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"
sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_qwen3_followup as bf
import run_overnight_suite as ros

# Exact 7 Clean RULER 32K rows already completed in /tmp/opq_followup.log
COMPLETED_RULER_32K = {
    "bf16":               {"packed_bpe": 16.000, "MK-NIAH": 1.0000, "VT-5hop": 1.0000, "FWE-Top3": 1.0000, "mean": 1.0000, "wall_s": 127.3},
    "opquant":            {"packed_bpe":  3.313, "MK-NIAH": 1.0000, "VT-5hop": 1.0000, "FWE-Top3": 1.0000, "mean": 1.0000, "wall_s": 151.6},
    "opquant_k4lm_v2":    {"packed_bpe":  3.125, "MK-NIAH": 0.8750, "VT-5hop": 1.0000, "FWE-Top3": 1.0000, "mean": 0.9583, "wall_s": 164.4},
    "opquant_k5v3":       {"packed_bpe":  4.125, "MK-NIAH": 1.0000, "VT-5hop": 1.0000, "FWE-Top3": 1.0000, "mean": 1.0000, "wall_s": 152.3},
    "turboquant_mse_3.5": {"packed_bpe":  3.625, "MK-NIAH": 0.5000, "VT-5hop": 0.6667, "FWE-Top3": 0.8333, "mean": 0.6667, "wall_s": 205.7},
    "turboquant_mse_3.0": {"packed_bpe":  3.125, "MK-NIAH": 0.0000, "VT-5hop": 0.0000, "FWE-Top3": 0.0000, "mean": 0.0000, "wall_s": 276.6},
    "uniform_fwht_q3":    {"packed_bpe":  3.500, "MK-NIAH": 0.7500, "VT-5hop": 1.0000, "FWE-Top3": 0.0000, "mean": 0.5833, "wall_s": 198.5},
}


@torch.no_grad()
def run_remaining_ruler_and_microbench():
    device = torch.device("cuda:0")
    print(f"=== [STAGE 1] Loading {bq.MODEL_ID} for remaining RULER 32K + GPU microbench ===", flush=True)
    tok = AutoTokenizer.from_pretrained(bq.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
    )
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    seeds = (101, 202)
    suites = [bq.build_dense_ruler_suite(tok, 32768, s) for s in seeds]
    for s in suites:
        for q in s["queries"]:
            q["suffix"] = q["suffix"].replace("<think></think>", "")

    eos_ids = {tok.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)

    remaining_specs = [
        ("kivi_2b", 2.500),
        ("polykv_k8v3", 5.500),
        ("opquant_k6v4", 5.125),
    ]

    ruler_res = dict(COMPLETED_RULER_32K)
    for method, bpe in remaining_specs:
        t0 = time.time()
        task_scores = {"MK-NIAH": [], "VT-5hop": [], "FWE-Top3": []}
        details = []
        for s_idx, suite in enumerate(suites):
            quantizer = bf.ExtendedKVQuantizer(method, head_dim, num_layers, device, seed=2026 + s_idx * 17)
            prefix_cache = bq.QuantizedDynamicCache(quantizer, num_layers)
            pref_tensor = torch.tensor([suite["prefix_ids"]], dtype=torch.long, device=device)
            pref_len = pref_tensor.shape[1]
            for st in range(0, pref_len, 2048):
                en = min(st + 2048, pref_len)
                _ = model(input_ids=pref_tensor[:, st:en], past_key_values=prefix_cache, use_cache=True)

            cpu_snap = prefix_cache.snapshot_cpu()
            del prefix_cache
            gc.collect()
            torch.cuda.empty_cache()

            for q in suite["queries"]:
                q_cache = bq.QuantizedDynamicCache.from_cpu_snapshot(quantizer, cpu_snap)
                suf_ids = tok.encode(q["suffix"], add_special_tokens=False)
                suf_tensor = torch.tensor([suf_ids], dtype=torch.long, device=device)
                out = model(input_ids=suf_tensor, past_key_values=q_cache, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_tokens = [int(next_tok.item())]
                for _ in range(1024 - 1):
                    if gen_tokens[-1] in eos_ids:
                        break
                    out = model(input_ids=next_tok, past_key_values=q_cache, use_cache=True)
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    gen_tokens.append(int(next_tok.item()))

                ans = tok.decode(gen_tokens, skip_special_tokens=True)
                sc = bq.score_ruler_task(q["task"], ans, q["targets"])
                task_scores[q["task"]].append(sc)
                details.append({"seed": seeds[s_idx], "task": q["task"], "score": sc, "out_tok": len(gen_tokens), "pred": ans[:260]})
                del q_cache, out
                gc.collect()
                torch.cuda.empty_cache()

            del cpu_snap, quantizer
            gc.collect()
            torch.cuda.empty_cache()

        dt_s = time.time() - t0
        avg_mk = sum(task_scores["MK-NIAH"]) / len(task_scores["MK-NIAH"])
        avg_vt = sum(task_scores["VT-5hop"]) / len(task_scores["VT-5hop"])
        avg_fwe = sum(task_scores["FWE-Top3"]) / len(task_scores["FWE-Top3"])
        avg_all = (avg_mk + avg_vt + avg_fwe) / 3.0
        ruler_res[method] = {
            "packed_bpe": bpe,
            "MK-NIAH": round(avg_mk, 4),
            "VT-5hop": round(avg_vt, 4),
            "FWE-Top3": round(avg_fwe, 4),
            "mean": round(avg_all, 4),
            "wall_s": round(dt_s, 1),
            "details": details,
        }
        print(
            f"  {method:20s} ({bpe:5.3f} bpe) | MK={avg_mk*100:5.1f}% | VT={avg_vt*100:5.1f}% | FWE={avg_fwe*100:5.1f}% | Mean={avg_all*100:5.1f}% | {dt_s:.1f}s",
            flush=True,
        )

    # Save RULER 32K results into followup JSON
    followup_p = RESULTS_DIR / "qwen3_4b_followup_pareto_3090.json"
    followup = json.loads(followup_p.read_text())
    followup["ruler_32k_clean"] = ruler_res
    followup_p.write_text(json.dumps(followup, indent=2))

    # Run GPU microbenchmark and save into main competition JSON
    micro = bq.eval_gpu_microbench(device)
    main_p = RESULTS_DIR / "qwen3_4b_vs_competition_3090.json"
    main_d = json.loads(main_p.read_text())
    main_d["gpu_microbench"] = micro
    main_p.write_text(json.dumps(main_d, indent=2))

    # Completely release PyTorch GPU memory before launching Strata 1M
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return followup


def main():
    t0 = time.time()
    print(f"=== OPQUANT FINAL RESUME STARTED: {datetime.now()} ===", flush=True)

    # Stage 1: Finish remaining RULER 32K rows + GPU microbenchmark
    followup = run_remaining_ruler_and_microbench()

    # Intermediate commit + push right after Qwen3-4B finishes
    bf.update_benchmarks_report(followup)
    subprocess.run(["git", "add", "benchmarks/", "docs/"], cwd=OPQ_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        subprocess.run([
            "git", "commit", "-m",
            "exp(opq): complete Qwen3-4B RULER 32K (all 10 methods), GPU microbench, and Pareto BENCHMARKS.md"
        ], cwd=OPQ_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=OPQ_DIR, check=True)

    # Stage 2: Qwen4-35B-A3B RULER 1M (100% VRAM + MTP) in a clean subprocess so CUDA memory is 100% released
    print("\n=== [STAGE 2] Launching Qwen4-35B-A3B RULER 1M in clean subprocess ===", flush=True)
    subprocess.run([
        "/home/fer/Projects/jepa-loop-world-model/.venv/bin/python", "-c",
        "import sys; sys.path.insert(0, '/home/fer/Documents/OhRats-Technologies/opq/benchmarks'); "
        "import run_overnight_suite as ros; ros.run_ruler_1m_opquant()"
    ], check=True)

    # Stage 3: Regenerate BENCHMARKS.md with 1M RULER row and final push
    bf.update_benchmarks_report(followup)
    subprocess.run(["git", "add", "benchmarks/", "docs/"], cwd=OPQ_DIR, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        subprocess.run([
            "git", "commit", "-m",
            "exp(opq): record Qwen4-35B-A3B RULER 1M (100% VRAM + MTP) and finalize BENCHMARKS.md"
        ], cwd=OPQ_DIR, check=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=OPQ_DIR, check=True)

    print(f"\n=== ALL RESUMED BENCHMARKS COMPLETE in {(time.time() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()

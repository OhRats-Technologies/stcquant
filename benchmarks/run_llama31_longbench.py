#!/usr/bin/env python3
"""
Resume Meta-Llama-3.1-8B-Instruct Official LongBench-E Evaluation
Saves JSON after each method finishes, then commits & pushes to OhRats-Technologies/opq.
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
OUT_PATH = RESULTS_DIR / "llama31_8b_competition_longbench_3090.json"

sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
import bench_qwen3_competition as bq
import bench_llama31_suite as bl


@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print(f"=== LLAMA-3.1-8B LONGBENCH-E RESUME STARTED: {datetime.now()} ===", flush=True)

    report = json.loads(OUT_PATH.read_text())
    lb_res = report.get("longbench_e", {})

    tok = AutoTokenizer.from_pretrained(bl.MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(bl.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    num_layers = model.config.num_hidden_layers
    head_dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)

    lb_methods = [
        ("bf16", 16.000),
        ("opquant", 3.313),
        ("opquant_k5v3", 4.125),
        ("turboquant_outlier_3.5", 3.625),
        ("turboquant_outlier_2.5", 2.625),
        ("kivi_2b", 2.500),
    ]

    for method, bpe in lb_methods:
        if method in lb_res:
            print(f"Skipping already completed LongBench-E method: {method}", flush=True)
            continue
        res = bl.eval_longbench_e(model, tok, num_layers, head_dim, device, [(method, bpe)], per_bucket=8)
        lb_res[method] = res[method]
        report["longbench_e"] = lb_res
        OUT_PATH.write_text(json.dumps(report, indent=2))
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== ALL LONGBENCH-E METHODS COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)
    # Regenerate figures if script exists
    fig_script = OPQ_DIR / "paper" / "scripts" / "generate_figures.py"
    if fig_script.exists():
        subprocess.run(["/usr/bin/python3", str(fig_script)], cwd=OPQ_DIR, check=False)

    subprocess.run(["git", "add", "benchmarks/results/llama31_8b_competition_longbench_3090.json", "benchmarks/bench_llama31_suite.py", "benchmarks/run_llama31_longbench.py"], cwd=OPQ_DIR, check=False)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        subprocess.run(["git", "commit", "-m", "exp(opq): complete Meta-Llama-3.1-8B-Instruct LongBench-E (6 methods x 13 tasks)"], cwd=OPQ_DIR, check=False)
        subprocess.run(["git", "push", "origin", "main"], cwd=OPQ_DIR, check=False)


if __name__ == "__main__":
    main()

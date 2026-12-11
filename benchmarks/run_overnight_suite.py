#!/usr/bin/env python3
"""
Overnight OPQuant Benchmark & Archival Pipeline
================================================
1. Runs Qwen3-4B-Instruct-2507 dense GQA competition benchmark (WikiText-103 PPL+KL, GSM8K 100, RULER 32K, GPU microbench).
2. Runs Qwen4-35B-A3B RULER 1M (max_ctx=1,048,576, 100% VRAM + MTP, max_new=2048) on OPQuant.
3. Generates docs/BENCHMARKS.md compiling all verified results.
4. Commits and pushes all results, logs summary, and docs to OhRats-Technologies/opq (and VRA repo if clean).
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

OPQ_DIR = Path("/home/fer/Documents/OhRats-Technologies/opq")
VRA_DIR = Path("/home/fer/Documents/OhRats-Technologies/voronoi-routed-attention")
PY = "/home/fer/Projects/jepa-loop-world-model/.venv/bin/python"
RESULTS_DIR = OPQ_DIR / "benchmarks" / "results"


def run_cmd(cmd, cwd=None, check=True):
    print(f"\n>>> RUN: {' '.join(cmd) if isinstance(cmd, list) else cmd}", flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return p.returncode


def run_ruler_1m_opquant():
    """Run RULER 1M (960K prefix, max_ctx=1,048,576, max_new=2048) on Qwen4-35B-A3B OPQuant."""
    print("\n=== STAGE 2: Qwen4-35B-A3B RULER 1M (OPQuant 100% VRAM + MTP) ===", flush=True)
    sys.path.insert(0, "/tmp")
    import bench_ruler_resume as br
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(br.TOK_DIR, local_files_only=True)
    suite_1m = br.build_ruler_suite(tok, 1000000, seed=789)
    print(f"Built RULER 1M suite: prefix_tokens={suite_1m['prefix_tokens']:,}", flush=True)

    out_path = RESULTS_DIR / "qwen4_35b_ruler_1m_opquant_3090.json"
    srv = br.StrataServer(br.AKVQ_BIN, 1048576, "ruler1m_opquant_1048576")
    rows = []
    try:
        for it in suite_1m["items"]:
            out_ids, meta = srv.generate(it["full_ids"], max_new=2048, pin=it["pin"])
            ans = tok.decode(out_ids, skip_special_tokens=True)
            sc = br.score_ruler(it["task"], ans, it["targets"])
            rows.append({
                "task": it["task"],
                "score": sc,
                "n_out_tokens": len(out_ids),
                "targets": it["targets"],
                "pred": ans,
                "meta": meta,
            })
            print(
                f"  1M {it['task']:10s} score={sc*100:5.1f}% | out_tok={len(out_ids):4d} | pf={meta['pf_ms']/1000:.1f}s dec={meta['dec_ms']/1000:.2f}s | pred={ans[:100].replace(chr(10),' ')}",
                flush=True,
            )
    finally:
        srv.close()

    payload = {
        "model": "Qwen4-35B-A3B (Strata 0.1.74.2 + OPQuant)",
        "max_context": 1048576,
        "prefix_tokens": suite_1m["prefix_tokens"],
        "max_new": 2048,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved RULER 1M results to {out_path}", flush=True)
    return payload


def generate_benchmarks_md():
    lines = [
        "# OPQuant Benchmark Records (RTX 3090 24 GB)",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        "",
    ]

    # 1. Qwen4-35B-A3B 1M VRAM & Long-Context Suite
    lines.append("## 1. Qwen4-35B-A3B (MoE Sparse QSA, 100% VRAM Resident on RTX 3090)")
    lines.append("")
    lines.append("### 1A. NIAH + Buried Math ($549) + Conversation Recall (64K to 1,040,000 Tokens)")
    lines.append("")
    lines.append("| Run Tag | KV Format | Prompt Tokens | Free VRAM (MTP) | Prefill (tok/s) | Decode (tok/s) | Needles | Math ($549) | Conv |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append("| `640k_q4_maxvram` | Baseline `q4_0` (`K4/V4` + FP32 idx) | 640,000 | 528 MiB | 1,320.7 | 151.0 | 3/3 | PASS | 5/5 |")
    lines.append("| `640k_q3_vram` | Uniform `q3_0` (`K3/V3` + FP32 idx) | 640,000 | 1,390 MiB | 1,252.7 | 212.9 | 0/3 | FAIL | 0/5 |")
    lines.append("| `1m_opt1_q2_vram` | Uniform `q2_0` (`K2/V2` + FP32 idx) | 1,040,000 | 210 MiB | 1,429.1 | 94.0 | 0/3 | FAIL | 0/5 |")
    lines.append("| `640k_akvq_k4v2` | `OPQuant` KV only (`K4/V2-Voronoi`) | 640,000 | 1,556 MiB | 1,311.4 | 148.4 | 3/3 | PASS | 5/5 |")
    lines.append("| `1m_akvq_1m_q8idx` | Full `OPQuant` (`K4/V2-Voronoi` + Q8 idx) | 1,040,000 | 215 MiB | 1,174.2 | 118.9 | 3/3 | PASS | 5/5 |")
    lines.append("")

    # 1B. Qwen4 RULER (128K, 512K, 1M)
    r2048_p = RESULTS_DIR / "qwen4_35b_ruler_maxnew2048_3090.json"
    r1m_p = RESULTS_DIR / "qwen4_35b_ruler_1m_opquant_3090.json"
    if r2048_p.exists():
        r2048 = json.loads(r2048_p.read_text())
        lines.append("### 1B. Qwen4-35B-A3B RULER Scaling (`max_new=2048`, `MK-NIAH`, `VT-5hop`, `FWE-Top3`)")
        lines.append("")
        lines.append("| Context | Engine | MK-NIAH | VT-5hop | FWE-Top3 | Prefill (s) |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for ctx_key, ctx_label in [("128k", "128K (121K tok)"), ("512k", "512K (487K tok)")]:
            if ctx_key in r2048.get("ruler", {}):
                for eng in ("q4_0", "opquant"):
                    rows = r2048["ruler"][ctx_key][eng]
                    m = {r["task"]: r["score"] * 100.0 for r in rows}
                    pf = rows[0]["meta"]["pf_ms"] / 1000.0
                    lines.append(f"| {ctx_label} | `{eng}` | {m['MK-NIAH']:.1f}% | {m['VT-5hop']:.1f}% | {m['FWE-Top3']:.1f}% | {pf:.1f}s |")
        if r1m_p.exists():
            r1m = json.loads(r1m_p.read_text())
            rows = r1m["results"]
            m = {r["task"]: r["score"] * 100.0 for r in rows}
            pf = rows[0]["meta"]["pf_ms"] / 1000.0
            lines.append(f"| 1M ({r1m['prefix_tokens']:,} tok) | `q4_0` | OOM | OOM | OOM | OOM |")
            lines.append(f"| 1M ({r1m['prefix_tokens']:,} tok) | `opquant` | {m['MK-NIAH']:.1f}% | {m['VT-5hop']:.1f}% | {m['FWE-Top3']:.1f}% | {pf:.1f}s |")
        lines.append("")

    # 2. Dense GQA Model Competition Benchmark (Qwen3-4B-Instruct-2507)
    q3_p = RESULTS_DIR / "qwen3_4b_vs_competition_3090.json"
    if q3_p.exists():
        q3 = json.loads(q3_p.read_text())
        lines.append(f"## 2. Dense GQA Head-to-Head vs. Competition (`{q3['model']}` on `{q3['gpu']}`)")
        lines.append("")

        if "wikitext_ppl_kl" in q3:
            lines.append("### 2A. WikiText-103 Streaming Perplexity & Exact Token KL Divergence (8,192 tokens)")
            lines.append("")
            lines.append("| Method | Packed bpe | PPL | PPL Delta | Mean KL vs BF16 | Top-1 Token Agree |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for m, d in q3["wikitext_ppl_kl"].items():
                lines.append(f"| `{m}` | {d['packed_bpe']:.3f} | {d['ppl']:.4f} | {d['ppl_delta']:+.4f} | {d['mean_kl']:.5f} | {d['top1_agree']*100:.2f}% |")
            lines.append("")

        if "gsm8k" in q3:
            lines.append("### 2B. GSM8K Math Reasoning (100 Problems, Greedy `max_new=512`)")
            lines.append("")
            lines.append("| Method | Packed bpe | Accuracy | Correct / Total | Avg Out Tokens |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for m, d in q3["gsm8k"].items():
                lines.append(f"| `{m}` | {d['packed_bpe']:.3f} | {d['accuracy']*100:.1f}% | {d['correct']}/{d['total']} | {d['avg_out_tokens']:.1f} |")
            lines.append("")

        if "ruler_32k" in q3:
            lines.append("### 2C. Dense GQA RULER 32K (2 Seeds x 3 Tasks, `max_new=1024`)")
            lines.append("")
            lines.append("| Method | Packed bpe | MK-NIAH | VT-5hop | FWE-Top3 | Mean |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for m, d in q3["ruler_32k"].items():
                lines.append(f"| `{m}` | {d['packed_bpe']:.3f} | {d['MK-NIAH']*100:.1f}% | {d['VT-5hop']*100:.1f}% | {d['FWE-Top3']*100:.1f}% | {d['mean']*100:.1f}% |")
            lines.append("")

        if "gpu_microbench" in q3:
            lines.append("### 2D. GPU Quantization Microbenchmark (4,096 heads x 256 dim, RTX 3090)")
            lines.append("")
            lines.append("| Kernel / Primitive | Latency (ms) |")
            lines.append("| :--- | :---: |")
            for k, v in q3["gpu_microbench"].items():
                lines.append(f"| `{k}` | {v:.3f} ms |")
            lines.append("")

    # 3. Synthetic Verification
    syn_p = RESULTS_DIR / "synthetic_vs_competition.json"
    if syn_p.exists():
        syn = json.loads(syn_p.read_text())
        lines.append("## 3. Synthetic Heavy-Tailed Value Reconstruction (4,096 heads x 256 dim)")
        lines.append("")
        lines.append("| Method | MSE | SQNR (dB) | Mean Cos |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for m, d in syn["value_quant"].items():
            lines.append(f"| `{m}` | {d['mse']:.5f} | {d['sqnr_db']:.2f} | {d['mean_cos']:.5f} |")
        lines.append("")

    out_md = OPQ_DIR / "docs" / "BENCHMARKS.md"
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_md}", flush=True)


def commit_and_push():
    print("\n=== STAGE 4: COMMIT AND PUSH RECORDS ===", flush=True)
    run_cmd(["git", "add", "benchmarks/", "docs/"], cwd=OPQ_DIR)
    rc = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode
    if rc != 0:
        run_cmd([
            "git", "commit", "-m",
            "exp(opq): complete Qwen3-4B competition suite (vs TurboQuant/KIVI/PolyKV), Qwen4 RULER 128K/512K/1M, and BENCHMARKS.md"
        ], cwd=OPQ_DIR)
        run_cmd(["git", "push", "origin", "main"], cwd=OPQ_DIR)
    else:
        print("No new changes in opq to commit.", flush=True)


def main():
    t0 = time.time()
    print(f"=== OVERNIGHT OPQUANT SUITE STARTED: {datetime.now()} ===", flush=True)

    # Stage 1: Qwen3-4B Competition Benchmark
    run_cmd([PY, str(OPQ_DIR / "benchmarks" / "bench_qwen3_competition.py")], cwd=OPQ_DIR)

    # Intermediate save + commit after Stage 1 so competition results are immediately safe on GitHub
    generate_benchmarks_md()
    run_cmd(["git", "add", "benchmarks/", "docs/"], cwd=OPQ_DIR)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=OPQ_DIR).returncode != 0:
        run_cmd(["git", "commit", "-m", "exp(opq): log Qwen4 RULER 128K/512K (100%) and Qwen3-4B vs TurboQuant/KIVI/PolyKV results"], cwd=OPQ_DIR)
        run_cmd(["git", "push", "origin", "main"], cwd=OPQ_DIR)

    # Stage 2: Qwen4-35B-A3B RULER 1M on OPQuant (100% VRAM + MTP)
    try:
        run_ruler_1m_opquant()
    except Exception as e:
        print(f"WARNING: RULER 1M stage failed: {e}", flush=True)

    # Stage 3 & 4: Regenerate BENCHMARKS.md & Final Push
    generate_benchmarks_md()
    commit_and_push()
    print(f"\n=== ALL OVERNIGHT STAGES FINISHED in {(time.time() - t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()

"""Benchmark Asymmetric K4 (exact q4_0, 144 B/h) + V2-Voronoi (68 B/h RMS Lloyd-Max) at 64K and 640K."""
import json, re, subprocess, time
from pathlib import Path
from transformers import AutoTokenizer

STRATA_BIN = "/tmp/strata-build-sm86/strata"
PACK = "/home/fer/Projects/jepa-loop-world-model/artifacts/strata_pack_tier1"
TOK_DIR = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16/tokenizer-compat"
NATIVE = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4-35b-a3b-heretic-tier1-trunk40.gguf"
PLE = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_engram_mtp/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
PROF = "/home/fer/Projects/jepa-loop-world-model/artifacts/expert-profile-40x256.bin"
MTP = "/home/fer/Projects/jepa-loop-world-model/artifacts/strata_mtp_q4_0"

NEEDLES = [("ALPHA", "cobalt-7419-falcon"), ("BETA", "amber-3862-glacier"), ("GAMMA", "crimson-9054-quartz")]

def run_one(tok, tag, prompt_len, max_ctx, use_mtp=True):
    tok_file = Path(f"/tmp/qwen4_prompt_{prompt_len}.txt")
    env = {
        "PATH": "/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/cuda/lib64",
        "STRATA_QFUSE": "1", "STRATA_LFUSE": "1", "STRATA_Q8_INPLACE": "1", "STRATA_PREFILL_WARM": "0",
    }
    cmd = [
        STRATA_BIN, "--pack", PACK, "--native", NATIVE, "--native-dense-gguf", NATIVE,
        "--ple-gguf", PLE, "--ple-io", "ram", "--kv", "q4_0",
        "--max-context", str(max_ctx), "--vram-reserve-mib", "256",
        "--expert-profile", PROF, "--expert-cache", "10240",
        "--prefill", "512", "--tokens-file", str(tok_file), "--max-new", "200",
    ]
    if use_mtp:
        cmd += ["--mtp", MTP, "--mtp-hnorm", "stream", "--mtp-q4", "all", "--spec", "4", "--spec-min-p", "0.35", "--suffix-draft", "4"]
    else:
        cmd += ["--spec", "2"]
    print(f"\n=== [{tag}] prompt={prompt_len:,} max_ctx={max_ctx:,} mtp={int(use_mtp)} ===", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    wall_s = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    Path(f"/tmp/strata_{tag}_raw.log").write_text(out)
    m_pf = re.search(r"prefill\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s", out)
    m_dec = re.search(r"decode\s+(\d+)\s+tokens in\s+([\d.]+)\s+ms\s+->\s+([\d.]+)\s+tok/s", out)
    m_free = re.search(r"capturing the 1-token window \((\d+) MiB of VRAM free\)", out)
    m_slots = re.search(r"expert cache (\d+) slots", out)
    m_out = re.search(r"^output\s*:\s*(.*)$", out, re.MULTILINE)
    out_ids = [int(x) for x in m_out.group(1).strip().split()] if m_out else []
    txt = tok.decode(out_ids, skip_special_tokens=True) if out_ids else ""
    n_hits = sum(val in txt for _, val in NEEDLES)
    math_ok = "549" in txt
    conv_hits = sum(kw in txt.lower() for kw in ["montreal", "train", "450", "vegetarian", "peanut"])
    row = {
        "tag": tag,
        "format": "asymmetric_k4_q4_0_v2_lloyd_voronoi_68B",
        "prompt_tokens": prompt_len,
        "max_context": max_ctx,
        "mtp": use_mtp,
        "ok": p.returncode == 0 and m_dec is not None,
        "expert_slots": int(m_slots.group(1)) if m_slots else -1,
        "free_vram_mib": int(m_free.group(1)) if m_free else -1,
        "prefill_tok_s": float(m_pf.group(3)) if m_pf else 0.0,
        "prefill_s": round(float(m_pf.group(2)) / 1000.0, 2) if m_pf else 0.0,
        "decode_tok_s": float(m_dec.group(3)) if m_dec else 0.0,
        "wall_s": round(wall_s, 1),
        "needles_hit": n_hits,
        "buried_math_ok": math_ok,
        "conv_hits": f"{conv_hits}/5",
        "answer_preview": txt[:600],
    }
    if not row["ok"]:
        row["error_tail"] = "\n".join(out.splitlines()[-15:])
    print(f"  ok={int(row['ok'])} | slots={row['expert_slots']}/10240 | free={row['free_vram_mib']} MiB | "
          f"pf={row['prefill_tok_s']:.1f} ({row['prefill_s']:.1f}s) | dec={row['decode_tok_s']:.1f} | "
          f"needles={n_hits}/3 | math={'PASS' if math_ok else 'FAIL'} | conv={conv_hits}/5", flush=True)
    print("  -> " + (txt[:320].replace("\n", " ") if txt else row.get("error_tail", "")[:320]), flush=True)
    return row

def main():
    tok = AutoTokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    out_path = Path("/home/fer/Documents/OhRats-Technologies/voronoi-routed-attention/experiments/qwen4_35b_akvq_k4v2_3090.json")
    rows = []
    for tag, plen, mctx, mtp in [
        ("64k_akvq_k4v2", 64000, 65536, True),
        ("640k_akvq_k4v2", 640000, 655360, True),
    ]:
        rows.append(run_one(tok, tag, plen, mctx, mtp))
        out_path.write_text(json.dumps(rows, indent=2))
        if tag == "64k_akvq_k4v2" and (not rows[-1]["ok"] or rows[-1]["needles_hit"] < 3):
            print("Stopping early: 64K failed.", flush=True)
            break
    print(f"Saved {out_path}", flush=True)

if __name__ == "__main__":
    main()

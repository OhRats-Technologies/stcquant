"""Head-to-head benchmark: baseline q4_0 vs AKVQ-1M on AA-LCR v1.1 and RULER (128K -> 512K) with early stopping."""
import csv, json, os, random, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer

BASE_BIN = "/home/fer/Projects/jepa-loop-world-model/external/strata-q4-lite/strata"
AKVQ_BIN = "/tmp/strata_akvq_1m"
PACK = "/home/fer/Projects/jepa-loop-world-model/artifacts/strata_pack_tier1"
TOK_DIR = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16/tokenizer-compat"
NATIVE = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4-35b-a3b-heretic-tier1-trunk40.gguf"
PLE = "/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_engram_mtp/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
PROF = "/home/fer/Projects/jepa-loop-world-model/artifacts/expert-profile-40x256.bin"
MTP = "/home/fer/Projects/jepa-loop-world-model/artifacts/strata_mtp_q4_0"

OUT_PATH = Path("/home/fer/Documents/OhRats-Technologies/voronoi-routed-attention/experiments/qwen4_35b_aalcr_ruler_3090.json")


class StrataServer:
    def __init__(self, binary, max_context, tag):
        self.binary = binary
        self.max_context = max_context
        self.tag = tag
        env = {
            "PATH": "/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH": "/opt/cuda/lib64",
            "STRATA_QFUSE": "1", "STRATA_LFUSE": "1",
            "STRATA_Q8_INPLACE": "1", "STRATA_PREFILL_WARM": "0",
        }
        cmd = [
            binary, "--serve", "--pack", PACK, "--native", NATIVE, "--native-dense-gguf", NATIVE,
            "--ple-gguf", PLE, "--ple-io", "ram", "--kv", "q4_0",
            "--max-context", str(max_context), "--vram-reserve-mib", "256",
            "--expert-profile", PROF, "--expert-cache", "10240",
            "--mtp", MTP, "--mtp-hnorm", "stream", "--mtp-q4", "all",
            "--spec", "4", "--spec-min-p", "0.35", "--suffix-draft", "4",
            "--prefill", "512",
            "--prompt-cache", "8", "--conversation-cache-mib", "8192",
        ]
        self.stderr_log = open(f"/tmp/serve_{tag}_{max_context}.stderr.log", "w")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_log,
            env=env, text=True, bufsize=1,
        )
        t0 = time.perf_counter()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"StrataServer {tag} died before READY (rc={self.proc.poll()})")
            if line.startswith("READY"):
                print(f"  [server:{tag}] READY in {time.perf_counter()-t0:.1f}s ({line.strip()})", flush=True)
                break

    def generate(self, token_ids, max_new=384, pin=0):
        id_str = ",".join(str(i) for i in token_ids)
        if pin > 0:
            req = f"GEN {max_new} pin={pin} {id_str}\n"
        else:
            req = f"GEN {max_new} ckpt=0 {id_str}\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(req)
        self.proc.stdin.flush()
        out_ids = []
        done_line = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"StrataServer {self.tag} EOF during GEN")
            line = line.strip()
            if line.startswith("T "):
                out_ids.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                done_line = line
                break
            elif line.startswith("ERR ") or line.startswith("FATAL "):
                raise RuntimeError(f"StrataServer {self.tag} error: {line}")
        wall_s = time.perf_counter() - t0
        # Parse DONE: DONE <n_gen> <n_prompt> <pf_ms> <dec_ms> <reason> ...
        parts = done_line.split()
        pf_ms = float(parts[3]) if len(parts) > 4 else 0.0
        dec_ms = float(parts[4]) if len(parts) > 4 else 0.0
        return out_ids, {"wall_s": round(wall_s, 2), "pf_ms": pf_ms, "dec_ms": dec_ms, "n_gen": len(out_ids)}

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        self.stderr_log.close()


def score_aalcr_answer(pred: str, gold: str) -> tuple[bool, str]:
    """Conservative normalized matcher for AA-LCR v1.1 answers (saved alongside full text for inspection)."""
    p = pred.lower().replace(",", "").replace("$", "").strip()
    g = gold.lower().replace(",", "").replace("$", "").strip()
    # Direct substring match
    if g in p:
        return True, "exact_sub"
    # Multi-line / list answers: check all key tokens/numbers/names
    g_items = [x.strip() for x in re.split(r"[\n,;]+", g) if x.strip()]
    # Strip numbering like "1. "
    g_clean = [re.sub(r"^\d+\.\s*", "", x).strip() for x in g_items]
    g_clean = [x for x in g_clean if len(x) >= 2]
    if g_clean and all(x in p for x in g_clean):
        return True, "all_items"
    # Extract numbers from gold if gold is primarily numeric
    g_nums = re.findall(r"\d+(?:\.\d+)?", g)
    if g_nums and len(g_clean) <= 2:
        # e.g. "$16,400,000" -> "16400000" or "16.4 million"
        if g == "16400000" and ("16400000" in p or "16.4 million" in p or "16.4m" in p):
            return True, "num_million"
        if len(g_nums) == 1 and re.search(rf"\b{re.escape(g_nums[0])}\b", p):
            # If gold is just a number (like "6" or "211"), require it near the end or final answer
            if re.fullmatch(r"\d+(?:\.\d+)?%?", g):
                tail = p[-200:]
                if re.search(rf"\b{re.escape(g_nums[0])}\b", tail):
                    return True, "num_tail"
    return False, "miss"


def build_aalcr_bundles(tok):
    with open("/tmp/aa_lcr/AA-LCR_Dataset.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_set = defaultdict(list)
    for r in rows:
        by_set[(r["document_category"], r["document_set_id"])].append(r)

    target_sets = [
        ("Company_Documents", "co_pro_transcripts_2023"),
        ("Government_Consultations", "gc_wnc"),
    ]
    bundles = []
    for cat, sid in target_sets:
        qlist = by_set[(cat, sid)]
        docs_dir = Path(f"/tmp/aa_lcr/extracted/lcr/{cat}/{sid}")
        flist = qlist[0]["data_source_filenames"].split(";")
        docs_text = "\n\n".join(
            f"BEGIN DOCUMENT {i+1}:\n{(docs_dir / fn).read_text(encoding='utf-8', errors='replace')}\nEND DOCUMENT {i+1}"
            for i, fn in enumerate(flist)
        )
        prefix_str = (
            "<|im_start|>user\n"
            "BEGIN INPUT DOCUMENTS\n\n"
            f"{docs_text}\n\n"
            "END INPUT DOCUMENTS\n\n"
            "Answer the following question using the input documents provided above.\n\n"
            "START QUESTION\n\n"
        )
        prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
        items = []
        for r in qlist:
            suffix_str = (
                f"{r['question']}\n\n"
                "END QUESTION\n"
                "Be concise and state the exact final answer clearly at the end.<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
            suffix_ids = tok.encode(suffix_str, add_special_tokens=False)
            items.append({
                "qid": r["question_id"],
                "question": r["question"],
                "gold": r["answer"],
                "full_ids": prefix_ids + suffix_ids,
                "pin": len(prefix_ids),
            })
        bundles.append({"name": f"{cat}/{sid}", "prefix_tokens": len(prefix_ids), "items": items})
    return bundles


def build_ruler_suite(tok, target_tokens: int, seed: int = 123):
    """Build a shared-prefix RULER haystack of `target_tokens` containing MK-NIAH (4 keys), VT (5-hop), and FWE (top-3)."""
    rng = random.Random(seed)
    mk_pairs = [
        ("K-ALPHA-91", "7384920"),
        ("K-BETA-44", "5192837"),
        ("K-GAMMA-77", "9041625"),
        ("K-DELTA-23", "2847193"),
    ]
    vt_val = "64918"
    vt_hops = [
        f"ASSIGNMENT LOG: VAR X0 = {vt_val}.",
        "ASSIGNMENT LOG: VAR X1 = X0.",
        "ASSIGNMENT LOG: VAR X2 = X1.",
        "ASSIGNMENT LOG: VAR X3 = X2.",
        "ASSIGNMENT LOG: VAR X4 = X3.",
        "ASSIGNMENT LOG: VAR X5 = X4.",
    ]
    fwe_targets = [("zephyrine", 16), ("quasaric", 13), ("velveteen", 10)]
    fwe_distractors = ["boulder", "lantern", "cistern", "spindle", "granite", "thicket", "mariner", "cobble"]

    # Build filler chunks (~35 tokens each)
    filler_tpl = [
        "Archive record #{i}: Regional telemetry station S-{a} logged pressure {b} hPa and wind {c} km/h under standard operating watch.",
        "Archive record #{i}: Municipal ledger entry L-{a} reconciled batch {b} with audit code {c} and zero pending discrepancies.",
        "Archive record #{i}: Transit corridor T-{a} dispatched freight consist {b} past milepost {c} on nominal schedule.",
    ]
    # Estimate ~28 tokens per filler line
    n_lines = max(200, int(target_tokens / 27))
    lines = []
    for i in range(n_lines):
        tpl = filler_tpl[i % len(filler_tpl)]
        lines.append(tpl.format(i=i, a=rng.randint(100, 999), b=rng.randint(1000, 9999), c=rng.randint(100, 999)))

    # Inject MK-NIAH at 10%, 35%, 65%, 90%
    for idx, (k, v) in enumerate(mk_pairs):
        pos = int(n_lines * [0.10, 0.35, 0.65, 0.90][idx])
        lines[pos] = f"SPECIAL RECORD: The magic number for key {k} is {v}."

    # Inject 5-hop VT at 15%, 30%, 45%, 60%, 75%, 88%
    for idx, stmt in enumerate(vt_hops):
        pos = int(n_lines * (0.15 + idx * 0.145))
        lines[pos] = stmt

    # Inject FWE target words scattered uniformly across haystack
    fwe_positions = set()
    for word, count in fwe_targets:
        for c in range(count):
            pos = int(n_lines * (0.04 + 0.92 * (c + 0.5) / count)) + rng.randint(-3, 3)
            pos = max(2, min(n_lines - 3, pos))
            while pos in fwe_positions or lines[pos].startswith(("SPECIAL", "ASSIGNMENT")):
                pos += 1
            fwe_positions.add(pos)
            lines[pos] = f"CODED WORD ENTRY: {word}."
    # Inject each distractor word 3 times
    for word in fwe_distractors:
        for c in range(3):
            pos = rng.randint(5, n_lines - 5)
            while pos in fwe_positions or lines[pos].startswith(("SPECIAL", "ASSIGNMENT")):
                pos = (pos + 7) % (n_lines - 5)
            fwe_positions.add(pos)
            lines[pos] = f"CODED WORD ENTRY: {word}."

    header = "<|im_start|>user\nBelow is a long archive of records.\n\n"
    body = "\n".join(lines)
    prefix_ids = tok.encode(header + body, add_special_tokens=False)
    # Trim or pad gently to stay under target_tokens - 600
    max_pref = target_tokens - 800
    if len(prefix_ids) > max_pref:
        # Rebuild with exact ratio
        ratio = max_pref / len(prefix_ids)
        return build_ruler_suite(tok, int(target_tokens * ratio * 0.97), seed=seed)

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
        items.append({
            "task": q["task"],
            "targets": q["targets"],
            "full_ids": prefix_ids + suf,
            "pin": len(prefix_ids),
        })
    return {"prefix_tokens": len(prefix_ids), "items": items}


def score_ruler(task: str, text: str, targets: list[str]) -> float:
    tl = text.lower()
    hits = sum(1 for t in targets if t.lower() in tl)
    return round(hits / len(targets), 4)


def run_aalcr_engine(tok, binary, tag, bundles):
    srv = StrataServer(binary, 131072, f"aalcr_{tag}")
    res = {}
    try:
        for b in bundles:
            b_rows = []
            hits = 0
            print(f"\n--- AA-LCR [{tag}] bundle={b['name']} (prefix={b['prefix_tokens']:,} tok, {len(b['items'])} Qs) ---", flush=True)
            for idx, it in enumerate(b["items"]):
                out_ids, meta = srv.generate(it["full_ids"], max_new=320, pin=it["pin"])
                ans = tok.decode(out_ids, skip_special_tokens=True)
                ok, reason = score_aalcr_answer(ans, it["gold"])
                hits += int(ok)
                b_rows.append({
                    "qid": it["qid"], "ok": ok, "reason": reason,
                    "gold": it["gold"], "pred": ans, "meta": meta,
                })
                print(f"  Q{it['qid']:>3s} [{idx+1:2d}/{len(b['items'])}] ok={int(ok)} ({reason:9s}) | pf={meta['pf_ms']/1000:.1f}s dec={meta['dec_ms']/1000:.2f}s | pred={ans[:95].replace(chr(10),' ')}", flush=True)
            res[b["name"]] = {"hits": hits, "total": len(b["items"]), "rows": b_rows}
    finally:
        srv.close()
    return res


def run_ruler_engine(tok, binary, tag, suite, max_ctx):
    srv = StrataServer(binary, max_ctx, f"ruler_{tag}_{max_ctx}")
    rows = []
    try:
        print(f"\n--- RULER [{tag}] ctx={max_ctx:,} (prefix={suite['prefix_tokens']:,} tok) ---", flush=True)
        for it in suite["items"]:
            out_ids, meta = srv.generate(it["full_ids"], max_new=220, pin=it["pin"])
            ans = tok.decode(out_ids, skip_special_tokens=True)
            sc = score_ruler(it["task"], ans, it["targets"])
            rows.append({"task": it["task"], "score": sc, "targets": it["targets"], "pred": ans, "meta": meta})
            print(f"  {it['task']:10s} score={sc*100:5.1f}% | pf={meta['pf_ms']/1000:.1f}s dec={meta['dec_ms']/1000:.2f}s | pred={ans[:100].replace(chr(10),' ')}", flush=True)
    finally:
        srv.close()
    return rows


def main():
    tok = AutoTokenizer.from_pretrained(TOK_DIR, local_files_only=True)
    report = {"aalcr": {}, "ruler": {}, "early_stopped": False, "early_stop_reason": None}

    # === PART 1: AA-LCR v1.1 ===
    bundles = build_aalcr_bundles(tok)
    b1_name = bundles[0]["name"]

    # Run Bundle 1 on baseline q4_0 then AKVQ-1M first to enable immediate early stopping
    report["aalcr"]["q4_0"] = run_aalcr_engine(tok, BASE_BIN, "q4_0_b1", [bundles[0]])
    report["aalcr"]["akvq_1m"] = run_aalcr_engine(tok, AKVQ_BIN, "akvq_b1", [bundles[0]])
    OUT_PATH.write_text(json.dumps(report, indent=2))

    b1_base = report["aalcr"]["q4_0"][b1_name]["hits"]
    b1_akvq = report["aalcr"]["akvq_1m"][b1_name]["hits"]
    print(f"\n[AA-LCR Bundle 1 Check] q4_0={b1_base}/12 vs AKVQ-1M={b1_akvq}/12", flush=True)
    if b1_akvq <= b1_base - 3:
        report["early_stopped"] = True
        report["early_stop_reason"] = f"AA-LCR bundle 1 drop: AKVQ-1M {b1_akvq}/12 vs q4_0 {b1_base}/12"
        OUT_PATH.write_text(json.dumps(report, indent=2))
        print("EARLY STOPPED:", report["early_stop_reason"], flush=True)
        return

    # Bundle 2
    r_b2_base = run_aalcr_engine(tok, BASE_BIN, "q4_0_b2", [bundles[1]])
    r_b2_akvq = run_aalcr_engine(tok, AKVQ_BIN, "akvq_b2", [bundles[1]])
    report["aalcr"]["q4_0"].update(r_b2_base)
    report["aalcr"]["akvq_1m"].update(r_b2_akvq)
    OUT_PATH.write_text(json.dumps(report, indent=2))

    # === PART 2: RULER 128K ===
    suite_128k = build_ruler_suite(tok, 128000, seed=123)
    r128_base = run_ruler_engine(tok, BASE_BIN, "q4_0", suite_128k, 131072)
    r128_akvq = run_ruler_engine(tok, AKVQ_BIN, "akvq_1m", suite_128k, 131072)
    report["ruler"]["128k"] = {"q4_0": r128_base, "akvq_1m": r128_akvq}
    OUT_PATH.write_text(json.dumps(report, indent=2))

    for rb, ra in zip(r128_base, r128_akvq):
        if ra["score"] < rb["score"] - 0.15:
            report["early_stopped"] = True
            report["early_stop_reason"] = f"RULER 128K {rb['task']} drop: AKVQ-1M {ra['score']} vs q4_0 {rb['score']}"
            OUT_PATH.write_text(json.dumps(report, indent=2))
            print("EARLY STOPPED:", report["early_stop_reason"], flush=True)
            return

    # === PART 3: RULER 512K (both fit 100% in VRAM!) ===
    suite_512k = build_ruler_suite(tok, 512000, seed=456)
    r512_base = run_ruler_engine(tok, BASE_BIN, "q4_0", suite_512k, 524288)
    r512_akvq = run_ruler_engine(tok, AKVQ_BIN, "akvq_1m", suite_512k, 524288)
    report["ruler"]["512k"] = {"q4_0": r512_base, "akvq_1m": r512_akvq}
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print("\nALL BENCHMARKS COMPLETE! Saved:", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()

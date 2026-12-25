#!/usr/bin/env python3
"""Speed of Muse Glimmer on a Mac on two coding tasks, behind prompts of chosen lengths.

  PYTHONPATH=. python scripts/bench/bench_metal_muse.py --pack-dir PACK --drafter DRAFT --context 262144 \\
      --copy-match 8 --lengths 0 4096 32768 --runs 3 --new 512 --out result.json

`edit` asks for a file of this repository with one change, so most of the answer repeats the prompt. `write` asks for new
code. A length of 0 is the task alone; otherwise source files of this repository come first until the prompt has that many
tokens. Greedy, with the chat format and low reasoning effort. Decode speed counts every generated token, reasoning included.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from scripts.serve_metal import add_model_arguments, load_session  # noqa: E402
from water.metal.session import Sampling  # noqa: E402
from water.models.muse_chat import MuseChat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EDIT_FILE = "scripts/chat_metal.py"
TASKS = {
    "edit": "Here is a file.\n\n```python\n{file}```\n\nAdd a `--quiet` flag that hides the statistics lines, and change nothing else. "
            "Reply with the complete new file in one code block.",
    "write": "Write a Python module with a class `IntervalMap` that maps half-open integer intervals to values. It needs `set(lo, hi, value)`, which "
             "overwrites and splits existing intervals, `get(key)`, `delete(lo, hi)`, iteration in order, and merging of equal neighbours. Use bisect. "
             "Include docstrings and unittest tests. Reply with one code block.",
}


def source(revision: str) -> str:
    """Python files of a commit, in a fixed order, so the filler does not change with the working tree."""
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", revision, "water", "scripts"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return "\n\n".join(f"# file: {n}\n" + subprocess.run(["git", "show", f"{revision}:{n}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
                       for n in names if n.endswith(".py"))


def swapped_out() -> int:
    """Bytes the Mac has written to swap since it started, by all programs."""
    lines = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout.splitlines()
    page = int(lines[0].split("page size of ")[1].split()[0])
    return page * int(next(line for line in lines if line.startswith("Swapouts")).split()[-1].rstrip("."))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_arguments(ap)
    ap.add_argument("--lengths", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    ap.add_argument("--runs", type=int, required=True)
    ap.add_argument("--new", type=int, required=True, help="tokens to generate")
    ap.add_argument("--rest", type=float, required=True, help="idle seconds before each run; a fanless Mac slows down as it heats up")
    ap.add_argument("--filler-revision", default="c4c9810")
    ap.add_argument("--show", action="store_true", help="print the answers")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    chat = MuseChat(AutoTokenizer.from_pretrained(args.pack_dir))
    with open(os.path.join(args.pack_dir, "generation_config.json")) as f:
        stops = json.load(f)["eos_token_id"]
    session = load_session(args, stops, lambda line: print(line, flush=True))
    file = subprocess.run(["git", "show", f"HEAD:{EDIT_FILE}"], cwd=ROOT, capture_output=True, text=True).stdout or open(os.path.join(ROOT, EDIT_FILE)).read()
    filler = chat.tokenizer.encode(source(args.filler_revision), add_special_tokens=False) if max(args.lengths) else []
    rows: List[Dict[str, Any]] = []
    for length in args.lengths:
        session.forget()  # the first run of a length reads its prompt from scratch, unless --cache-dir has it
        prompts = {}
        for task in args.tasks:
            question = TASKS[task].replace("{file}", file)
            bare = len(chat.encode([{"role": "user", "content": question}], [], "low")[0])
            need = max(0, length - bare)
            if need > len(filler):
                raise SystemExit(f"only {len(filler)} filler tokens, {need} needed")
            text = chat.decode(filler[:need]) + "\n\n" if need else ""
            prompts[task] = chat.encode([{"role": "user", "content": text + question}], [], "low")[0]
        common = len(os.path.commonprefix(list(prompts.values())))  # saved with --cache-dir
        for task, prompt in prompts.items():
            for run in range(args.runs):
                time.sleep(args.rest)
                swapped = swapped_out()
                new = list(session.complete(prompt, args.new, Sampling(0, 1), (common,)))
                s = session.stats
                rows.append({"length": length, "task": task, "run": run, "prompt_tokens": s.prompt_tokens, "reused_tokens": s.reused_tokens,
                             "restored_tokens": s.restored_tokens, "swapped_out_mib": (swapped_out() - swapped) / 2**20,
                             "first_token_seconds": s.first_token_seconds, "new_tokens": s.new_tokens, "tokens_per_second": s.new_tokens / s.decode_seconds,
                             "rounds": dict(s.rounds), "accepted": dict(s.accepted), "finish": s.finish})
                print(json.dumps(rows[-1]), flush=True)
            if args.show:
                print(chat.decode(new), flush=True)
    summary = [{"length": n, "task": t, "median_tokens_per_second": float(np.median([r["tokens_per_second"] for r in rows if (r["length"], r["task"]) == (n, t)])),
                "first_token_seconds": [r["first_token_seconds"] for r in rows if (r["length"], r["task"]) == (n, t)]} for n in args.lengths for t in args.tasks]
    with open(args.out, "w") as f:
        json.dump({"device": session.model.be.arch(), "arguments": {k: v for k, v in vars(args).items() if k not in ("pack_dir", "drafter", "tuning_cache", "cache_dir", "out")},
                   "gpu_gib": session.model.be._memory()[0] / 2**30, "summary": summary, "runs": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

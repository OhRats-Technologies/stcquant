"""Isolated subprocess worker for deterministic Water evaluation (probe & side-by-side diff).

Emits newline-delimited JSON events to stdout so water_server/jobs.py can stream
live tokens and metrics over SSE without importing PyTorch in the webserver process.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _emit(kind: str, payload: dict) -> None:
    print(json.dumps({"event": kind, **payload}), flush=True)


def run_probe(model_dir: str, draft_dir: str | None, prompt: str, max_new_tokens: int) -> None:
    import torch
    from scripts.serve_water import WaterEngine

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _emit("status", {"message": f"Loading {Path(model_dir).name}..."})
    eng = WaterEngine(
        model_dir,
        draft_dir or None,
        device=dev,
        max_seq_len=2048,
        use_selector=False,
        use_tree=False,
    )
    t_in = eng.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    pids = eng.tokenizer.encode(t_in, add_special_tokens=False)

    ids: list[int] = []
    st: dict = {}
    chunks: list[str] = []
    for toks, s in eng.generate_stream(pids, max_new_tokens=max_new_tokens, temperature=0.0):
        ids.extend(toks)
        st = s
        txt = eng.tokenizer.decode(toks, skip_special_tokens=True)
        chunks.append(txt)
        steps = max(st.get("steps", 1), 1)
        dec_s = max(st.get("decode_s", 1e-6), 1e-6)
        _emit(
            "token",
            {
                "text": txt,
                "n_tokens": len(ids),
                "tok_s": round(max(len(ids) - 1, 0) / dec_s, 1),
                "tau": round(max(len(ids) - 1, 0) / steps, 3),
                "step_ms": round(dec_s * 1000.0 / steps, 2),
                "prefill_ms": round(float(st.get("prefill_ms", 0.0)), 1),
            },
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        vram_gb = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
    else:
        vram_gb = 0.0
    steps = max(st.get("steps", 1), 1)
    dec_s = max(st.get("decode_s", 1e-6), 1e-6)
    _emit(
        "done",
        {
            "output_text": "".join(chunks),
            "prefill_ms": round(float(st.get("prefill_ms", 0.0)), 1),
            "tok_s": round(max(len(ids) - 1, 0) / dec_s, 1),
            "tau": round(max(len(ids) - 1, 0) / steps, 3),
            "step_ms": round(dec_s * 1000.0 / steps, 2),
            "vram_gb": vram_gb,
        },
    )


def run_diff(model_a: str, model_b: str, prompt: str, max_new_tokens: int) -> None:
    import gc
    import torch
    from scripts.serve_water import WaterEngine

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _run_one(mdir: str, label: str):
        _emit("status", {"message": f"Running {label} ({Path(mdir).name})..."})
        eng = WaterEngine(mdir, None, device=dev, max_seq_len=2048, use_selector=False, use_tree=False)
        t_in = eng.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        pids = eng.tokenizer.encode(t_in, add_special_tokens=False)
        ids: list[int] = []
        for toks, _ in eng.generate_stream(pids, max_new_tokens=max_new_tokens, temperature=0.0):
            ids.extend(toks)
        text = eng.tokenizer.decode(ids, skip_special_tokens=True)
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return ids, text

    ids_a, txt_a = _run_one(model_a, "Model A")
    ids_b, txt_b = _run_one(model_b, "Model B")
    n = min(len(ids_a), len(ids_b))
    first_div = n
    agree = 0
    for i in range(n):
        if ids_a[i] == ids_b[i]:
            agree += 1
        elif first_div == n:
            first_div = i
    agree_pct = round(100.0 * agree / max(n, 1), 2)
    _emit(
        "done",
        {
            "output_text": txt_a,
            "compare_text": txt_b,
            "diff_first_idx": first_div,
            "diff_agree_pct": agree_pct,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "diff"], required=True)
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--drafter-a", default=None)
    ap.add_argument("--model-b", default=None)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()
    if args.mode == "probe":
        run_probe(args.model_a, args.drafter_a, args.prompt, args.max_new_tokens)
    else:
        assert args.model_b, "--model-b required for diff mode"
        run_diff(args.model_a, args.model_b, args.prompt, args.max_new_tokens)


if __name__ == "__main__":
    main()

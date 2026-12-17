#!/usr/bin/env python3
"""End-to-end validation and benchmark of the native safetensors F2BP Qwen4-35B-A3B checkpoint:
  - Load time (zero repacking) and VRAM footprint
  - 271-token held-out NLL (same HELDOUT texts as bench_dense_int8_oracle.py)
  - Official 8-question Chat QA suite (greedy, thinking off, Qwen4ChatEncoder)
  - Single-token decode throughput (T=1, 64 tokens)
"""
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import run_qwen4_stc2_local as rq  # noqa: E402
import bench_dense_int8_oracle as dbo  # noqa: E402

QA = [
    ("What is 17 * 23 + 144 / 12? Answer with the number only at the end.", "403"),
    ("What is the capital of Australia?", "Canberra"),
    ("How many prime numbers are there below 30?", "10"),
    ("Who wrote 'Pride and Prejudice'?", "Austen"),
    ("What is the chemical symbol for gold?", "Au"),
    ("If a train travels 210 km at 84 km/h, how many hours does it take?", "2.5"),
    ("What is the derivative of x^3 + 2x?", "3x^2"),
    ("Which planet has the most moons as of 2023? One word.", "Saturn"),
]


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)

    md = "/models/Qwen4-35B-A3B-F2BP"
    tok = AutoTokenizer.from_pretrained(md, trust_remote_code=True)
    sys.path.insert(0, md)
    from encoding_qwen4 import Qwen4ChatEncoder

    enc = Qwen4ChatEncoder(tok)
    EOS = {248044, 248046, tok.convert_tokens_to_ids("<|im_end|>")}

    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    model = rq.load_model(md, dev, vision=False).eval()
    rq.patch_dense_int8(model)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    vram_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    print(f"[e2e] Loaded F2BP Qwen4-35B-A3B in {load_s:.2f}s | VRAM={vram_gb:.2f} GiB (peak {peak_gb:.2f} GiB)", flush=True)

    # 1. Held-out 271-token NLL
    nlls = []
    tot_tok = 0
    for text in dbo.HELDOUT:
        ids = tok(text, return_tensors="pt").input_ids.to(dev)
        out = model(ids).logits[0, :-1].float()
        lp = torch.log_softmax(out, dim=-1)
        tgt = ids[0, 1:]
        nlls.append(-lp[torch.arange(tgt.numel(), device=dev), tgt].cpu())
        tot_tok += tgt.numel()
    nll = float(torch.cat(nlls).mean())
    print(f"[e2e] Held-out NLL ({tot_tok} tokens): {nll:.5f} (STC2-2.19 baseline: 0.94996)", flush=True)

    # 2. Official 8-question Chat QA
    qa_rows = []
    ok = 0
    for q, ans in QA:
        ids = enc.to_tokens(enc.encode([{"role": "user", "content": q}],
                                       add_generation_prompt=True, enable_thinking=False))
        x = torch.tensor([ids], device=dev)
        L = x.shape[1]
        cache, first = rq._prefill_static(model, {"input_ids": x}, L, dev, L + 176)
        gen = [first]
        while len(gen) < 160 and gen[-1] not in EOS:
            gen += rq._decode_loop(model, gen[-1], L + len(gen) - 1, cache, 1, dev, -1, False)
        txt = tok.decode(gen, skip_special_tokens=True)
        hit = ans.replace(" ", "") in txt.replace(" ", "").replace("²", "^2")
        ok += int(hit)
        qa_rows.append({"q": q, "ans": ans, "hit": bool(hit), "tail": txt[-140:]})
        print(f"  QA [{int(hit)}] {ans:10s} | {txt[-100:]!r}", flush=True)
    print(f"[e2e] Chat QA: {ok}/{len(QA)}", flush=True)

    # 3. Single-token decode speed (128 tokens, CUDA graph captured!)
    prompt_ids = enc.to_tokens(enc.encode(
        [{"role": "user", "content": "Explain how binary tensor cores accelerate quantized matrix multiplication."}],
        add_generation_prompt=True, enable_thinking=False,
    ))
    x = torch.tensor([prompt_ids], device=dev)
    L = x.shape[1]
    n_dec = 128
    # First run 16-token warmup + graph capture via rq._decode_loop(..., use_graph=True)
    cache, first = rq._prefill_static(model, {"input_ids": x}, L, dev, L + n_dec + 32)
    _ = rq._decode_loop(model, first, L, cache, 8, dev, -1, True)
    torch.cuda.synchronize()
    cache, first = rq._prefill_static(model, {"input_ids": x}, L, dev, L + n_dec + 32)
    torch.cuda.synchronize()
    t_d0 = time.perf_counter()
    _ = rq._decode_loop(model, first, L, cache, n_dec, dev, -1, True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t_d0
    tok_s = n_dec / dt
    print(f"[e2e] T=1 CUDA-graph decode ({n_dec} tokens): {tok_s:.2f} tok/s ({dt*1000/n_dec:.2f} ms/tok)", flush=True)

    res = {
        "model": md,
        "gpu": torch.cuda.get_device_name(0),
        "load_s": load_s,
        "vram_gib": vram_gb,
        "peak_vram_gib": peak_gb,
        "heldout_tokens": tot_tok,
        "heldout_nll": nll,
        "qa_ok": ok,
        "qa_tot": len(QA),
        "qa": qa_rows,
        "decode_tokens": n_dec,
        "decode_tok_s": tok_s,
        "decode_ms_per_tok": dt * 1000.0 / n_dec,
    }
    out_path = os.path.join(ROOT, "benchmarks", "results", "f2bp_qwen4_e2e.json")
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

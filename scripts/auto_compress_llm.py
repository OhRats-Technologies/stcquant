#!/usr/bin/env python3
"""
Zero-Dataset Riemannian Auto-Compression CLI & Live STC2-Walsh CUDA Inference
=============================================================================
Usage:
  python scripts/auto_compress_llm.py \
      --model Qwen/Qwen3-4B-Instruct-2507 \
      --prompt "Explain why spherical shaping beats scalar quantization in two sentences:" \
      --max-new-tokens 64 \
      --eval-wikitext
"""
import argparse
import glob
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stcquant.auto_compress import auto_compress_causal_lm


@torch.no_grad()
def eval_ppl_kl(logits_cpu: torch.Tensor, ref_logits_cpu: torch.Tensor, targets_cpu: torch.Tensor):
    shift_l = logits_cpu[:, :-1, :].float()
    shift_r = ref_logits_cpu[:, :-1, :].float()
    shift_t = targets_cpu[:, 1:]
    ppl = math.exp(F.cross_entropy(shift_l.reshape(-1, shift_l.size(-1)), shift_t.reshape(-1)).item())
    T = shift_l.shape[1]
    kl_sum = 0.0
    t1 = 0
    for st in range(0, T, 256):
        sl = shift_l[:, st : st + 256, :]
        sr = shift_r[:, st : st + 256, :]
        p_r = F.softmax(sr, dim=-1)
        kl_sum += (p_r * (F.log_softmax(sr, dim=-1) - F.log_softmax(sl, dim=-1))).sum(dim=-1).sum().item()
        t1 += (sr.argmax(dim=-1) == sl.argmax(dim=-1)).sum().item()
    return ppl, kl_sum / T, 100.0 * t1 / T


def main():
    ap = argparse.ArgumentParser(description="Zero-dataset Riemannian Auto-Compressor + Live STC2-Walsh CUDA Inference")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--local-files-only", action="store_true", default=True)
    ap.add_argument("--n-self-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--prompt", type=str, default="Explain why spherical shaping beats scalar quantization in two sentences:")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--eval-wikitext", action="store_true")
    ap.add_argument("--save", type=str, default=None, help="Optional path to save compressed state_dict")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", local_files_only=args.local_files_only
    )
    model.eval()

    wt_eval_ids = None
    ref_wt = None
    if args.eval_wikitext:
        import pyarrow.parquet as pq
        wt_paths = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/test-00000-of-00001.parquet"))
        if wt_paths:
            wt_tbl = pq.read_table(wt_paths[0])
            wt_texts = [t for t in wt_tbl["text"].to_pylist() if len(t.strip()) > 100]
            wt_eval_ids = tok("\n\n".join(wt_texts[200:320]), return_tensors="pt", truncation=True, max_length=2048)["input_ids"].to(device)
            with torch.no_grad():
                ref_wt = model(wt_eval_ids).logits.detach().cpu()

    torch.cuda.reset_peak_memory_stats()
    vram_before = torch.cuda.memory_allocated() / 1e9
    stats = auto_compress_causal_lm(
        model, tok, n_self_seqs=args.n_self_seqs, seq_len=args.seq_len, antipodal=True, device=device, verbose=True
    )
    torch.cuda.empty_cache()
    vram_after = torch.cuda.memory_allocated() / 1e9
    print(f"[VRAM] Model GPU memory: {vram_before:.2f} GB (BF16) -> {vram_after:.2f} GB (Live STC2-Walsh CUDA)")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"[Save] Wrote packed checkpoint to {args.save} ({os.path.getsize(args.save)/1e9:.3f} GB)")

    if wt_eval_ids is not None and ref_wt is not None:
        with torch.no_grad():
            q_wt = model(wt_eval_ids).logits.detach().cpu()
        ppl, kl, t1 = eval_ppl_kl(q_wt, ref_wt, wt_eval_ids.cpu())
        print(f"[Held-Out WikiText-103 (2048 tok)] PPL = {ppl:.4f} | KL vs BF16 = {kl:.5f} | Top-1 Agree = {t1:.2f}%")

    # Live greedy generation using STC2-Walsh CUDA GEMV kernel!
    messages = [{"role": "user", "content": args.prompt}]
    chat_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inp = tok(chat_text, return_tensors="pt").to(device)
    # Warmup 2 tokens
    with torch.no_grad():
        _ = model.generate(**inp, max_new_tokens=2, do_sample=False)
    torch.cuda.synchronize()
    t_g0 = time.time()
    with torch.no_grad():
        gen_out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
    torch.cuda.synchronize()
    dt = time.time() - t_g0
    n_new = gen_out.shape[1] - inp["input_ids"].shape[1]
    reply = tok.decode(gen_out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
    print(f"\n[Live STC2-Walsh CUDA Generation ({n_new} tok in {dt:.2f}s = {n_new/dt:.1f} tok/s)]")
    print(f"Prompt: {args.prompt}")
    print(f"Reply : {reply}")


if __name__ == "__main__":
    main()

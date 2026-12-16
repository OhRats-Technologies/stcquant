#!/usr/bin/env python3
"""Chat QA answer check with the official Qwen4 encoder (thinking off), greedy, 160 tokens.

Usage: PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_chat_qa.py {bf16|int8}
Prompts must come from Qwen4ChatEncoder: hand-written templates without the system
reasoning-effort turn and exact <think></think> prefill make bf16 loop."""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts')); import run_qwen4_stc2_local as rq
from transformers import AutoTokenizer
dev = torch.device('cuda'); rq.load_swar_lib(); rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant'); tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
sys.path.insert(0, md); from encoding_qwen4 import Qwen4ChatEncoder
enc = Qwen4ChatEncoder(tok)
EOS = {248044, 248046, tok.convert_tokens_to_ids('<|im_end|>')}
# Experts always run the bit-plane path. Mode selects the dense linears: int8 (runner
# default, per-row int8 GEMV) or bf16.
m = rq.load_model(md, dev, vision=False).eval()
if sys.argv[1] == 'int8': rq.patch_dense_int8(m)
Q = [("What is 17 * 23 + 144 / 12? Answer with the number only at the end.", "403"),
     ("What is the capital of Australia?", "Canberra"),
     ("How many prime numbers are there below 30?", "10"),
     ("Who wrote 'Pride and Prejudice'?", "Austen"),
     ("What is the chemical symbol for gold?", "Au"),
     ("If a train travels 210 km at 84 km/h, how many hours does it take?", "2.5"),
     ("What is the derivative of x^3 + 2x?", "3x^2"),
     ("Which planet has the most moons as of 2023? One word.", "Saturn")]
ok = 0
for q, a in Q:
    ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': q}], add_generation_prompt=True,
                                   enable_thinking=False))
    x = torch.tensor([ids], device=dev); L = x.shape[1]
    cache, first = rq._prefill_static(m, {'input_ids': x}, L, dev, L + 176)
    gen = [first]
    while len(gen) < 160 and gen[-1] not in EOS:
        gen += rq._decode_loop(m, gen[-1], L + len(gen) - 1, cache, 1, dev, -1, False)
    t = tok.decode(gen, skip_special_tokens=True)
    hit = a.replace(' ', '') in t.replace(' ', '').replace('²', '^2')
    ok += hit; rep = len(set(t.split('\n'))) < len(t.split('\n')) // 2 and len(t.split('\n')) > 6
    print(sys.argv[1], int(hit), 'REPEAT' if rep else '', repr(t[-140:]), flush=True)
print(sys.argv[1], 'correct', ok, '/', len(Q))

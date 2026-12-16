#!/usr/bin/env python3
"""DSV41 stc2-2.19 Phase 2 quality gate and Phase 3 DSpark block-5 acceptance oracle.

Modes (one model load per process, one GPU job at a time):
  logits  teacher-forced next-token logits on fixed held-out texts, saved to --logits-out.
          With --ref-logits, also reports NLL, top-1 agreement and KL(ref || this) against a
          reference dump (the BF16 dense + BF16 head run of the same routed STC2 experts).
  oracle  T=1 greedy trunk decode; after every verified token the DSpark stages draft a block of
          5 (forward_spec). Acceptance is the longest draft prefix equal to the greedy
          continuation, so the simulated block-5 cycle emits exactly the T=1 greedy tokens.
          Routed expert sets per token are traced to measure 6-token sharing.

Example:
  PYTHONPATH=. python scripts/dsv41_phase_eval.py --mode logits --no-dense-fp8 --no-head-int8 \
      --expert-cache-gb 4 --logits-out /tmp/ref.pt
  PYTHONPATH=. python scripts/dsv41_phase_eval.py --mode logits,oracle --dspark \
      --expert-cache-gb 11 --ref-logits /tmp/ref.pt --out benchmarks/results/x.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F

import run_dsv41_stc2_swar as R
from stcquant import bitplane, dsv41_dense
from stcquant import dsv41_verify as V
from stcquant.conformal import make_rht_signs

QUALITY_TEXTS = [
    ("prose", "The lighthouse keeper climbed the spiral stairs every evening at dusk, counting the "
     "steps out of habit rather than necessity. The lamp had been automated for years, yet the "
     "village council still paid him a small stipend to watch the horizon. On clear nights he could "
     "see the lights of three harbors and the slow procession of cargo ships heading north. He kept "
     "a ledger of every vessel, noting the hour, the direction of travel, and the colour of its "
     "running lights. Nobody ever asked to read the ledger, but he filled a new volume each winter "
     "and stacked the old ones in the storeroom beside the spare lenses."),
    ("code", "def merge_intervals(intervals):\n    \"\"\"Merge overlapping closed intervals.\"\"\"\n"
     "    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda iv: iv[0])\n"
     "    merged = [list(intervals[0])]\n    for start, end in intervals[1:]:\n"
     "        last = merged[-1]\n        if start <= last[1]:\n            last[1] = max(last[1], end)\n"
     "        else:\n            merged.append([start, end])\n    return [tuple(iv) for iv in merged]\n\n\n"
     "def test_merge_intervals():\n    assert merge_intervals([]) == []\n"
     "    assert merge_intervals([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]\n"
     "    assert merge_intervals([(5, 7), (1, 2)]) == [(1, 2), (5, 7)]\n"),
    ("math", "Let f(x) = x^3 - 6x^2 + 11x - 6. To find its roots we first test small integers. "
     "Since f(1) = 1 - 6 + 11 - 6 = 0, x = 1 is a root, so (x - 1) divides f. Polynomial division "
     "gives f(x) = (x - 1)(x^2 - 5x + 6), and the quadratic factors as (x - 2)(x - 3). Therefore "
     "the roots are 1, 2 and 3. The derivative f'(x) = 3x^2 - 12x + 11 vanishes at "
     "x = 2 +/- 1/sqrt(3), which locates the local maximum and minimum between the roots."),
]

ORACLE_PROMPTS = [
    ("math", "A train travels 180 km in 2.5 hours. What is its average speed in km/h, and how long "
             "would it take to travel 300 km at the same speed? Show the steps."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a "
             "docstring and two example calls."),
    ("prose", "Explain in a short paragraph why the sky appears blue during the day and red at sunset."),
]


def encode_chat(tok, text):
    try:
        ids = tok.apply_chat_template([{"role": "user", "content": text}],
                                      add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids), "chat_template"
    except Exception:
        return tok.encode(text), "plain_encode"


def install_logit_capture(net, head_int8):
    """Wrap the head so a flag returns full-sequence logits (float32)."""
    state = {"capture": False, "full": False, "logits": None}
    if head_int8:
        base = net.head.forward
    else:
        w = net.head.weight

        def base(x, full_logits=False):
            if not full_logits:
                x = x[:, -1]
            xf = x.float()
            outs = [F.linear(xf, w[r0:r0 + 16384].float()) for r0 in range(0, w.shape[0], 16384)]
            return torch.cat(outs, dim=-1)

    def fwd(x, full_logits=False):
        if state["full"]:
            return base(x, full_logits=True).float()
        if state["capture"]:
            lg = base(x, full_logits=True).float()
            state["logits"] = lg
            return lg if full_logits else lg[:, -1]
        return base(x, full_logits=full_logits)

    net.head.forward = fwd
    return state


@torch.no_grad()
def run_logits(net, tok, device, cap, out_path, ref_path):
    dump, rows = {}, []
    ref = torch.load(ref_path) if ref_path else None
    for name, text in QUALITY_TEXTS:
        ids = tok.encode(text)[:256]
        cap["capture"] = True
        t0 = time.perf_counter()
        with torch.device(device):
            net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        cap["capture"] = False
        lg = cap["logits"][0]            # [T, V] float32
        tgt = torch.tensor(ids[1:], device=device)
        lp = lg[:-1].log_softmax(-1)
        nll = float(-lp.gather(1, tgt[:, None]).mean())
        row = {"text": name, "tokens": len(ids), "prefill_s": round(dt, 2), "nll": round(nll, 5)}
        if ref is not None:
            r = ref[name]
            assert r["ids"] == ids, name
            rl = r["logits"].to(device).float()
            rlp = rl[:-1].log_softmax(-1)
            kl = (rlp.exp() * (rlp - lp)).sum(-1)
            row.update(ref_nll=round(float(-rlp.gather(1, tgt[:, None]).mean()), 5),
                       kl_ref_to_this_mean=round(float(kl.mean()), 6),
                       kl_ref_to_this_max=round(float(kl.max()), 5),
                       top1_agreement=round(float((rl.argmax(-1) == lg.argmax(-1)).float().mean()), 4))
        rows.append(row)
        dump[name] = {"ids": ids, "logits": lg.half().cpu()}
        print("[logits] " + json.dumps(row), flush=True)
    if out_path:
        torch.save(dump, out_path)
    return rows


@torch.no_grad()
def run_oracle(net, tok, device, n_new):
    eos = tok.eos_token_id
    results = []
    for name, q in ORACLE_PROMPTS:
        ids, enc = encode_chat(tok, q)
        P = len(ids)
        R.TRACE = []
        step_marks = []        # TRACE index range per greedy token (trunk layers only)
        drafts, confs, t_draft, t_trunk = [], [], [], []

        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.device(device):
            out, _, mh = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        torch.cuda.synchronize(); t_prefill = time.perf_counter() - t0
        with torch.device(device):
            net.forward_spec(out, mh, start_pos=0)            # seeds the DSpark window KV
        gen = [int(out[0])]
        pos = P - 1                                            # position whose main_hidden is mh_last
        mh_last = mh[:, -1:]
        while True:
            # draft block for positions pos+2 .. pos+6 given verified token gen[-1] at pos+1
            torch.cuda.synchronize(); t0 = time.perf_counter()
            mark = len(R.TRACE)
            with torch.device(device):
                oid, _, conf = net.forward_spec(torch.tensor([gen[-1]], device=device), mh_last, start_pos=pos)
            torch.cuda.synchronize(); t_draft.append(time.perf_counter() - t0)
            del R.TRACE[mark:]                                 # keep trunk routing only
            drafts.append([int(v) for v in oid[0, 1:].tolist()])
            confs.append([round(float(v), 4) for v in conf[0].float().tolist()])
            if len(gen) >= n_new or gen[-1] == eos:
                break
            pos += 1
            m0 = len(R.TRACE)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.device(device):
                out, _, mh = net.forward(torch.tensor([[gen[-1]]], dtype=torch.long, device=device), start_pos=pos)
            torch.cuda.synchronize(); t_trunk.append(time.perf_counter() - t0)
            step_marks.append((m0, len(R.TRACE)))
            gen.append(int(out[0]))
            mh_last = mh
        trace = R.TRACE
        R.TRACE = None
        # drafts[i] is drafted after gen[i] is known and predicts gen[i+1 .. i+5].
        acc = []
        for i, d in enumerate(drafts):
            a = 0
            while a < 5 and i + 1 + a < len(gen) and d[a] == gen[i + 1 + a]:
                a += 1
            acc.append(a)
        # Simulated block-5 cycles over the greedy sequence (only full-horizon drafts count).
        horizon = len(gen) - 6
        cycles, i = [], 0
        while i <= horizon:
            cycles.append(acc[i])
            i += acc[i] + 1
        # Routed expert sharing. step_marks[k] holds the 40 trunk routings of the token fed at
        # step k (gen[k]); the T=6 verify of a cycle starting at gen[i] routes gen[i .. i+5].
        tok_sets = []
        for a, b in step_marks:
            per_layer = {}
            for layer, eids in trace[a:b]:
                if layer < 40:
                    per_layer[layer] = set(eids)
            tok_sets.append(per_layer)
        uniq6, uniq_acc, uniq1 = [], [], []
        j = 0
        while j + 6 <= len(tok_sets):
            u = sum(len(set().union(*(tok_sets[j + k].get(l, set()) for k in range(6)))) for l in range(40))
            uniq6.append(u)
            j += 6
        for ts in tok_sets:
            uniq1.append(sum(len(v) for v in ts.values()))
        res = {
            "prompt": name, "encoding": enc, "prompt_tokens": P, "generated": len(gen),
            "text": tok.decode(gen, skip_special_tokens=True),
            "prefill_s": round(t_prefill, 2),
            "trunk_t1_ms_mean": round(1000 * sum(t_trunk) / max(1, len(t_trunk)), 1),
            "draft_ms_mean": round(1000 * sum(t_draft) / max(1, len(t_draft)), 1),
            "draft_ms_median": round(1000 * sorted(t_draft)[len(t_draft) // 2], 1),
            "accept_hist_0_to_5": [acc[:horizon + 1].count(k) for k in range(6)],
            "mean_accept_all_positions": round(sum(acc[:horizon + 1]) / max(1, horizon + 1), 3),
            "sim_cycles": len(cycles),
            "sim_tokens_per_cycle": round(sum(a + 1 for a in cycles) / max(1, len(cycles)), 3),
            "routed_unique_experts_per_token": round(sum(uniq1) / max(1, len(uniq1)), 1),
            "routed_unique_experts_per_6tok_window": round(sum(uniq6) / max(1, len(uniq6)), 1),
            "sharing_ratio_6tok": round(6 * (sum(uniq1) / max(1, len(uniq1))) / max(1e-9, sum(uniq6) / max(1, len(uniq6))), 3),
            "conf_first5": confs[:5],
        }
        print("[oracle] " + json.dumps({k: v for k, v in res.items() if k not in ("text", "conf_first5")}), flush=True)
        results.append(res)
    return results


@torch.no_grad()
def greedy_t1(net, device, ids, n_new, eos):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.device(device):
        out, _, _ = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
    torch.cuda.synchronize(); t_pre = time.perf_counter() - t0
    gen, pos = [int(out[0])], len(ids)
    t0 = time.perf_counter()
    while len(gen) < n_new and gen[-1] != eos:
        with torch.device(device):
            out, _, _ = net.forward(torch.tensor([[gen[-1]]], dtype=torch.long, device=device), start_pos=pos)
        gen.append(int(out[0]))
        pos += 1
    torch.cuda.synchronize()
    return gen, t_pre, time.perf_counter() - t0


@torch.no_grad()
def spec_decode(net, device, cap, ids, n_new, eos):
    """DSpark block-5 draft, T<=6 trunk verify, deferred commit. Greedy (temperature 0)."""
    P = len(ids)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.device(device):
        out, _, mh = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        net.forward_spec(out, mh, start_pos=0)
    torch.cuda.synchronize(); t_pre = time.perf_counter() - t0
    gen, pos, mh_last = [int(out[0])], P - 1, mh[:, -1:]
    cyc = []
    t_start = time.perf_counter()
    while len(gen) < n_new and gen[-1] != eos:
        c0 = time.perf_counter()
        with torch.device(device):
            oid, _, _ = net.forward_spec(torch.tensor([gen[-1]], device=device), mh_last, start_pos=pos)
        drafts = [int(v) for v in oid[0, 1:].tolist()]
        torch.cuda.synchronize(); c1 = time.perf_counter()
        block = [gen[-1]] + drafts
        V.STATE["on"] = True
        cap["full"] = True
        try:
            with torch.device(device):
                o, _, mhv = net.forward(torch.tensor([block], dtype=torch.long, device=device), start_pos=pos + 1)
        finally:
            V.STATE["on"] = False
            cap["full"] = False
        o = [int(v) for v in o[0].tolist()]
        torch.cuda.synchronize(); c2 = time.perf_counter()
        a = 0
        while a < 5 and drafts[a] == o[a]:
            a += 1
        V.commit(net, a + 1)
        V.commit_dspark(net, mhv[:, :a], pos + 1)
        torch.cuda.synchronize(); c3 = time.perf_counter()
        gen.extend(drafts[:a] + [o[a]])
        pos += a + 1
        mh_last = mhv[:, a:a + 1]
        cyc.append({"acc": a, "draft_ms": 1000 * (c1 - c0), "verify_ms": 1000 * (c2 - c1), "commit_ms": 1000 * (c3 - c2)})
    torch.cuda.synchronize()
    return gen, t_pre, time.perf_counter() - t_start, cyc


def run_spec(net, tok, device, cap, n_new):
    eos = tok.eos_token_id
    a = R.net_arena(net)
    snap = lambda: (a.disk_bytes, a.misses, a.hits)
    rows = []
    for name, q in ORACLE_PROMPTS:
        ids, enc = encode_chat(tok, q)
        g_ref, _, t_ref1 = greedy_t1(net, device, ids, n_new, eos)       # cold-ish pass: reference tokens
        s0 = snap(); g_spec, _, t_spec, cyc = spec_decode(net, device, cap, ids, n_new, eos); s1 = snap()
        g_ref2, _, t_ref2 = greedy_t1(net, device, ids, n_new, eos); s2 = snap()
        n = min(len(g_ref), len(g_spec))
        match = next((i for i in range(n) if g_ref[i] != g_spec[i]), n)
        nc = max(1, len(cyc))
        row = {"prompt": name, "encoding": enc, "prompt_tokens": len(ids),
               "ref_tokens": len(g_ref), "spec_tokens": len(g_spec),
               "greedy_prefix_match": match, "exact_parity": match == n and len(g_ref) == len(g_spec),
               "ref_t1_tok_s_pass1": round((len(g_ref) - 1) / t_ref1, 3),
               "ref_t1_tok_s_pass2_warm": round((len(g_ref2) - 1) / t_ref2, 3),
               "spec_tok_s": round((len(g_spec) - 1) / t_spec, 3),
               "cycles": len(cyc),
               "tokens_per_cycle": round((len(g_spec) - 1) / nc, 3),
               "accept_hist_0_to_5": [sum(1 for c in cyc if c["acc"] == k) for k in range(6)],
               "draft_ms_mean": round(sum(c["draft_ms"] for c in cyc) / nc, 1),
               "verify_ms_mean": round(sum(c["verify_ms"] for c in cyc) / nc, 1),
               "commit_ms_mean": round(sum(c["commit_ms"] for c in cyc) / nc, 2),
               "spec_disk_mb_per_tok": round((s1[0] - s0[0]) / 1e6 / max(1, len(g_spec) - 1), 1),
               "ref2_disk_mb_per_tok": round((s2[0] - s1[0]) / 1e6 / max(1, len(g_ref2) - 1), 1),
               "spec_vram_misses_per_tok": round((s1[1] - s0[1]) / max(1, len(g_spec) - 1), 2),
               "ref2_vram_misses_per_tok": round((s2[1] - s1[1]) / max(1, len(g_ref2) - 1), 2),
               "spec_text": tok.decode(g_spec, skip_special_tokens=True)}
        if not row["exact_parity"]:
            row["first_divergence"] = {"index": match, "ref": g_ref[match:match + 4], "spec": g_spec[match:match + 4]}
        print("[spec] " + json.dumps({k: v for k, v in row.items() if k != "spec_text"}), flush=True)
        rows.append(row)
    return rows


@torch.no_grad()
def run_parity(net, tok, device, cap, n_tok):
    """Teacher-forced T=1 vs T=6 deferred-commit verify on the same greedy token stream.
    Reports argmax disagreements with the T=1 top-1/top-2 logit margin at each one."""
    eos = tok.eos_token_id
    rows = []
    for name, q in ORACLE_PROMPTS[:2]:
        ids, _ = encode_chat(tok, q)
        P = len(ids)
        with torch.device(device):
            out, _, _ = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        seq, margins, arg1 = [int(out[0])], [], []
        pos = P
        cap["full"] = True
        while len(seq) < n_tok:
            with torch.device(device):
                o, lg, _ = net.forward(torch.tensor([[seq[-1]]], dtype=torch.long, device=device), start_pos=pos)
            top = lg[0, -1].float().topk(2).values
            margins.append(float(top[0] - top[1])); arg1.append(int(o[0, -1]))
            seq.append(int(o[0, -1])); pos += 1
        cap["full"] = False
        # T=6 verify: re-prefill, then feed seq in blocks of 6 at start_pos, commit all 6.
        with torch.device(device):
            net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        arg6, pos, i = [], P, 0
        while i + 6 <= len(seq) - 1:
            V.STATE["on"] = True; cap["full"] = True
            with torch.device(device):
                o, _, _ = net.forward(torch.tensor([seq[i:i + 6]], dtype=torch.long, device=device), start_pos=pos)
            V.STATE["on"] = False; cap["full"] = False
            V.commit(net, 6)
            arg6.extend(int(v) for v in o[0].tolist())
            i += 6; pos += 6
        n = len(arg6)
        dis = [k for k in range(n) if arg6[k] != arg1[k]]
        row = {"prompt": name, "positions": n, "disagreements": len(dis),
               "disagree_margins": [round(margins[k], 4) for k in dis],
               "min_margin_all": round(min(margins[:n]), 4),
               "margin_quantiles_all": [round(sorted(margins[:n])[int(qq * (n - 1))], 4) for qq in (0.01, 0.05, 0.5)]}
        print("[parity] " + json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-dir', default=os.path.expanduser('~/Documents/OhRats-Technologies/stcquant/dsv41_local'))
    ap.add_argument('--mode', default='logits')
    ap.add_argument('--dense-fp8', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--head-int8', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--dspark', action='store_true')
    ap.add_argument('--expert-cache-gb', type=float, default=11.0)
    ap.add_argument('--ram-cache-gb', type=float, default=40.0)
    ap.add_argument('--logits-out', default=None)
    ap.add_argument('--ref-logits', default=None)
    ap.add_argument('--oracle-tokens', type=int, default=96)
    ap.add_argument('--spec-tokens', type=int, default=64)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    modes = args.mode.split(',')
    device = torch.device('cuda')
    bitplane.lib()
    R.SIGNS = make_rht_signs(128, seed=42, device=device)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    net, tok, margs = R.load_model(args.local_dir, device, vision=False,
                                   expert_budget_gb=args.expert_cache_gb, ram_cache_gb=args.ram_cache_gb,
                                   dense_fp8=args.dense_fp8, head_int8=args.head_int8,
                                   dspark=args.dspark or 'oracle' in modes or 'spec' in modes or 'parity' in modes)
    net.eval()
    report = {"host_gpu": torch.cuda.get_device_name(0), "artifact": "dsv41_local/stc2-2.19",
              "dense_fp8": args.dense_fp8, "head_int8": args.head_int8,
              "expert_cache_gb": args.expert_cache_gb, "ram_cache_gb": args.ram_cache_gb,
              "load_s": round(time.perf_counter() - t0, 1),
              "vram_after_load_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}
    print("[load] " + json.dumps(report), flush=True)
    cap = install_logit_capture(net, args.head_int8)
    if 'spec' in modes or 'parity' in modes:
        ds_model = sys.modules['model']
        if args.dense_fp8:
            wo_fn = lambda a, o: dsv41_dense.fp8_grouped_wo_a(o, a.wo_a.weight, a.wo_a.scale, a.n_local_groups, a.o_lora_rank)
        else:
            def wo_fn(a, o):
                ds_model.act_quant(o, ds_model.fp8_block_size, ds_model.scale_fmt, ds_model.scale_dtype, True)
                return torch.einsum("bsgd,grd->bsgr", o, a.wo_a.weight.view(a.n_local_groups, a.o_lora_rank, -1))
        V.install(ds_model, net, wo_fn)
        V._MOD["dspark_act_quant"] = not args.dense_fp8
    if 'logits' in modes:
        report["quality"] = run_logits(net, tok, device, cap, args.logits_out, args.ref_logits)
    if 'oracle' in modes:
        report["dspark_block_size"] = margs.dspark_block_size
        report["oracle"] = run_oracle(net, tok, device, args.oracle_tokens)
    if 'spec' in modes:
        report["dspark_block_size"] = margs.dspark_block_size
        report["spec"] = run_spec(net, tok, device, cap, args.spec_tokens)
    if 'parity' in modes:
        report["parity"] = run_parity(net, tok, device, cap, args.spec_tokens)
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    a = R.net_arena(net)
    report.update(arena_capacity=a.capacity, vram_hits=a.hits, vram_misses=a.misses,
                  ram_hits=a.ram_hits, ram_misses=a.ram_misses, disk_bytes=a.disk_bytes)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
    print("[done] peak_vram_gb=%s" % report["peak_vram_gb"], flush=True)


if __name__ == '__main__':
    main()

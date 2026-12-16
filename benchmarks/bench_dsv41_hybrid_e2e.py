#!/usr/bin/env python3
"""End-to-end benchmark for the 3-Tier Hybrid DeepSeek-V4.1-Flash-1214 (STC2-2.19) stack:
  - NVMe checkpoint (/models/dsv41_local/stc2-2.19)
  - Exact BF16-TC FP8 dense + fused 8-group wo_a (patches/dsv41_fp8_tc_gemm.cu)
  - Exact fused Hyper-Connection + Sinkhorn-20 + RMSNorm (patches/dsv41_hc_fused.cu)
  - Exact fused Sparse Attention (patches/dsv41_sparse_attn.cu)
  - 3-Tier Hybrid Arena: non-evicting VRAM bit-plane + CPU AVX2 RAM in-place + NVMe->CPU
  - Confidence-gated DSpark block-5 speculative decode (ParetoWall Dinkelbach stopping)

Saves benchmarks/results/dsv41_hybrid_e2e.json.
"""
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import run_dsv41_stc2_swar as R  # noqa: E402
from dsv41_phase_eval import ORACLE_PROMPTS, encode_chat, install_logit_capture  # noqa: E402
from stcquant import bitplane, dsv41_dense, dsv41_verify as V  # noqa: E402
from stcquant.conformal import make_rht_signs  # noqa: E402

LOCAL_DIR = '/models/dsv41_local'
FREQ_PATH = os.path.join(ROOT, 'benchmarks', 'results', 'dsv41_routing_freq.npz')
OUT_JSON = os.path.join(ROOT, 'benchmarks', 'results', 'dsv41_hybrid_e2e.json')


@torch.no_grad()
def run_t1_decode(net, ids, max_new, device, eos_id):
    arena = net.layers[0].ffn.arena
    arena.reset_stats()
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    t_pf0 = time.perf_counter()
    with torch.device(device):
        out_id, _, main_h = net.forward(inp, start_pos=0)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pf0
    pf_stats = arena.stats()

    arena.reset_stats()
    cur = int(out_id.item())
    gen = [cur]
    pos = len(ids)
    t0 = time.perf_counter()
    for _ in range(max_new - 1):
        if cur == eos_id:
            break
        with torch.device(device):
            out_id, _, _ = net.forward(torch.tensor([[cur]], dtype=torch.long, device=device), start_pos=pos)
        cur = int(out_id.item())
        gen.append(cur)
        pos += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n_dec = max(1, len(gen) - 1)
    st = arena.stats()
    return gen, {
        'prefill_s': round(prefill_s, 3),
        'decoded_tokens': n_dec,
        'decode_s': round(dt, 3),
        'ms_per_tok': round(dt * 1000.0 / n_dec, 2),
        'tok_s': round(n_dec / dt, 2),
        'disk_mb_per_tok': round(st['disk_bytes'] / 1e6 / n_dec, 1),
        'vram_hit_rate': round(st['vram_hits'] / max(1, st['vram_hits'] + st['vram_misses']), 4),
        'ram_hit_rate': round(st['ram_hits'] / max(1, st['ram_hits'] + st['ram_misses']), 4),
        'arena': st,
        'prefill_disk_gb': round(pf_stats['disk_bytes'] / 1e9, 2),
    }


@torch.no_grad()
def run_dspark_decode(net, cap, ids, max_new, device, eos_id, use_dinkelbach=True):
    arena = net.layers[0].ffn.arena
    arena.reset_stats()
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    t_pf0 = time.perf_counter()
    with torch.device(device):
        out_id, _, main_h = net.forward(inp, start_pos=0)
        # Seed DSpark stage window caches during prefill
        net.forward_spec(inp[:, -1], main_h, start_pos=0)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pf0

    arena.reset_stats()
    cur = int(out_id.item())
    gen = [cur]
    pos = len(ids)
    last_main_h = main_h[:, -1:, :]
    # Online Dinkelbach state (ParetoWall.lean): start with conservative full block-5 until 2 cycles measured
    lam = 0.005  # tok / ms
    tot_emitted = 0.0
    tot_ms = 0.0
    obs_acc = 0.0
    sum_pred = 0.0
    t_draft_ms_sum = 0.0
    t_verify_ms_sum = 0.0
    t_commit_ms_sum = 0.0
    cycles = 0
    accept_hist = [0] * 6
    teff_hist = [0] * 7

    t_start = time.perf_counter()
    while len(gen) < max_new and cur != eos_id:
        cycles += 1
        # 1. Draft block of 5 in ONE parallel MTP pass
        td0 = time.perf_counter()
        with torch.device(device):
            draft_ids, _, conf = net.forward_spec(
                torch.tensor([cur], dtype=torch.long, device=device),
                last_main_h, start_pos=pos - 1)
        torch.cuda.synchronize()
        dt_d = (time.perf_counter() - td0) * 1000.0
        t_draft_ms_sum += dt_d

        # Choose T_eff in 1..6 via DSparkConfidenceHead + online calibrated Dinkelbach
        cand = draft_ids[0, 1:6].tolist()  # 5 drafted tokens
        probs = torch.sigmoid(conf[0].float()).cpu().tolist()  # 5 acceptance probs
        alpha = min(1.0, (obs_acc + 1.0) / (sum_pred + 1.0))
        if use_dinkelbach and cycles > 2:
            # Estimate marginal per-extra-verify-token cost from measured verify latency
            mean_v = t_verify_ms_sum / max(1, cycles - 1)
            # Marginal verify cost per extra token (dominated by ~120 extra unique experts/tok vs 240 at T=1)
            dc_per_tok = max(1.0, mean_v * 0.14)
            k_eff = 0
            g_prod = 1.0
            for j in range(5):
                g_prod *= probs[j]
                if alpha * g_prod >= lam * dc_per_tok:
                    k_eff = j + 1
                else:
                    break
        else:
            k_eff = 5
        rem = max_new - len(gen)
        k_eff = min(k_eff, rem)
        T_eff = 1 + k_eff
        teff_hist[T_eff] += 1

        # 2. Multi-token deferred-commit verify on trunk
        tv0 = time.perf_counter()
        blk_ids = torch.tensor([[cur] + cand[:k_eff]], dtype=torch.long, device=device)
        V.STATE['on'] = True
        cap['full'] = True
        try:
            with torch.device(device):
                _, logits_v, main_h_v = net.forward(blk_ids, start_pos=pos)
        finally:
            V.STATE['on'] = False
            cap['full'] = False
        torch.cuda.synchronize()
        dt_v = (time.perf_counter() - tv0) * 1000.0
        t_verify_ms_sum += dt_v

        # Greedy acceptance prefix
        preds = logits_v[0].argmax(dim=-1).tolist()  # length T_eff
        n_acc = 0
        for j in range(k_eff):
            if preds[j] == cand[j]:
                n_acc += 1
            else:
                break
        accept_hist[n_acc] += 1

        # Update online calibration ratio on tested draft positions
        for j in range(k_eff):
            sum_pred += probs[j]
            if j < n_acc:
                obs_acc += 1.0

        # Emit n_acc accepted drafts + 1 bonus/correction token from preds[n_acc]
        emitted = cand[:n_acc] + [preds[n_acc]]
        n_commit = n_acc + 1  # number of trunk positions verified & committed (pos .. pos + n_acc)

        # 3. Exact commit on trunk + DSpark stage window caches
        tc0 = time.perf_counter()
        with torch.device(device):
            V.commit(net, n_commit)
            V.commit_dspark(net, main_h_v[:, :n_acc, :], pos)
        torch.cuda.synchronize()
        dt_c = (time.perf_counter() - tc0) * 1000.0
        t_commit_ms_sum += dt_c

        tot_emitted += n_commit
        tot_ms += dt_d + dt_v + dt_c
        lam = tot_emitted / max(1.0, tot_ms)

        for tok_e in emitted:
            gen.append(tok_e)
            if tok_e == eos_id or len(gen) >= max_new:
                break
        cur = emitted[-1]
        last_main_h = main_h_v[:, n_commit - 1:n_commit, :]
        pos += n_commit

    dt = time.perf_counter() - t_start
    n_dec = max(1, len(gen) - 1)
    st = arena.stats()
    return gen, {
        'prefill_s': round(prefill_s, 3),
        'decoded_tokens': n_dec,
        'decode_s': round(dt, 3),
        'ms_per_tok': round(dt * 1000.0 / n_dec, 2),
        'tok_s': round(n_dec / dt, 2),
        'cycles': cycles,
        'tok_per_cycle': round(n_dec / max(1, cycles), 3),
        'draft_ms_mean': round(t_draft_ms_sum / max(1, cycles), 2),
        'verify_ms_mean': round(t_verify_ms_sum / max(1, cycles), 2),
        'commit_ms_mean': round(t_commit_ms_sum / max(1, cycles), 2),
        'accept_hist': accept_hist,
        'teff_hist': teff_hist,
        'disk_mb_per_tok': round(st['disk_bytes'] / 1e6 / n_dec, 1),
        'vram_hit_rate': round(st['vram_hits'] / max(1, st['vram_hits'] + st['vram_misses']), 4),
        'ram_hit_rate': round(st['ram_hits'] / max(1, st['ram_hits'] + st['ram_misses']), 4),
        'arena': st,
    }


def main():
    try:
        os.nice(10)
    except OSError:
        pass
    t0 = time.perf_counter()
    device = torch.device('cuda')
    bitplane.lib()
    R.SIGNS = make_rht_signs(128, seed=42, device=device)

    net, tok, margs = R.load_model(
        LOCAL_DIR, device, vision=False,
        expert_budget_gb=11.0, ram_cache_gb=24.0,
        dense_fp8=True, head_int8=True, dspark=True,
        hybrid=True, freq_path=FREQ_PATH, preload_vram=True, preload_ram_gb=0.0,
    )
    net.eval()
    import model as ds_model
    V.install(ds_model, net, lambda self, o: dsv41_dense.fp8_grouped_wo_a(o, self.wo_a.weight, self.wo_a.scale, self.n_local_groups, self.o_lora_rank))
    cap = install_logit_capture(net, head_int8=True)
    arena = net.layers[0].ffn.arena
    load_s = round(time.perf_counter() - t0, 1)
    vram_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"[hybrid-e2e] loaded in {load_s}s, VRAM={vram_gb} GB, "
          f"vram_cap={arena.capacity}, ram_cap={arena.ram_capacity}", flush=True)

    eos_id = tok.eos_token_id
    out = {
        'host': 'fernix',
        'artifact': f'{LOCAL_DIR}/stc2-2.19',
        'load_s': load_s,
        'vram_gb': vram_gb,
        'vram_capacity': arena.capacity,
        'ram_capacity': arena.ram_capacity,
        'prompts': {},
    }

    for name, prompt in ORACLE_PROMPTS:
        ids, enc = encode_chat(tok, prompt)
        print(f"\n=== Prompt: {name} (P={len(ids)}, {enc}) ===", flush=True)
        # Pass 1: T=1 cold (fills RAM cache from NVMe)
        g_t1_cold, st_t1_cold = run_t1_decode(net, ids, 64, device, eos_id)
        print(f"  T=1 cold  : {st_t1_cold['tok_s']:5.2f} tok/s ({st_t1_cold['ms_per_tok']:6.1f} ms/tok) | "
              f"disk={st_t1_cold['disk_mb_per_tok']:5.1f} MB/tok | "
              f"vram={st_t1_cold['vram_hit_rate']*100:4.1f}% ram={st_t1_cold['ram_hit_rate']*100:4.1f}% | "
              f"nvme={st_t1_cold['arena']['t_nvme_s']:.2f}s pack={st_t1_cold['arena']['t_pack_s']:.2f}s cpu={st_t1_cold['arena']['t_cpu_gemm_s']:.2f}s",
              flush=True)

        # Pass 2: T=1 warm (working set in VRAM + CPU RAM -> measures zero-NVMe speed!)
        g_t1_warm, st_t1_warm = run_t1_decode(net, ids, 64, device, eos_id)
        print(f"  T=1 warm  : {st_t1_warm['tok_s']:5.2f} tok/s ({st_t1_warm['ms_per_tok']:6.1f} ms/tok) | "
              f"disk={st_t1_warm['disk_mb_per_tok']:5.1f} MB/tok | "
              f"vram={st_t1_warm['vram_hit_rate']*100:4.1f}% ram={st_t1_warm['ram_hit_rate']*100:4.1f}% | "
              f"nvme={st_t1_warm['arena']['t_nvme_s']:.2f}s cpu={st_t1_warm['arena']['t_cpu_gemm_s']:.2f}s",
              flush=True)

        # Pass 3: DSpark confidence-gated (Dinkelbach) warm
        g_sp, st_sp = run_dspark_decode(net, cap, ids, 64, device, eos_id, use_dinkelbach=True)
        n_min = min(len(g_t1_warm), len(g_sp))
        match_n = next((i for i in range(n_min) if g_t1_warm[i] != g_sp[i]), n_min)
        print(f"  DSpark DK : {st_sp['tok_s']:5.2f} tok/s ({st_sp['ms_per_tok']:6.1f} ms/tok) | "
              f"tok/cyc={st_sp['tok_per_cycle']:.2f} draft={st_sp['draft_ms_mean']:.1f}ms verify={st_sp['verify_ms_mean']:.1f}ms | "
              f"disk={st_sp['disk_mb_per_tok']:5.1f} MB/tok | teff={st_sp['teff_hist'][1:]} | "
              f"parity={match_n}/{n_min}", flush=True)
        print(f"  Text      : {tok.decode(g_sp, skip_special_tokens=True)[:180]!r}", flush=True)

        out['prompts'][name] = {
            't1_cold': st_t1_cold,
            't1_warm': st_t1_warm,
            'dspark_dk_warm': st_sp,
            'parity_prefix': match_n,
            'parity_total': n_min,
            'exact_parity': (match_n == n_min),
            'text': tok.decode(g_sp, skip_special_tokens=True),
        }

    out['elapsed_s'] = round(time.perf_counter() - t0, 1)
    out['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=1)
    print(f"\nWrote {OUT_JSON} in {out['elapsed_s']}s (peak VRAM {out['peak_vram_gb']} GB)", flush=True)


if __name__ == '__main__':
    main()

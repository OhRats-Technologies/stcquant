#!/usr/bin/env python3
"""Zero-NVMe Routing Oracle (B1) for DeepSeek-V4.1-Flash-1214 (stc2-2.19 on NVMe).

1. Collects disjoint routing frequencies (counts + weight sums) across all 40x384 experts
   on ~1,024 calibration tokens (WikiText-103 train + disjoint code + math), saved to
   benchmarks/results/dsv41_routing_freq.npz.
2. Computes exact full-384 reference logits (native BF16-TC FP8 dense + full BF16 head)
   on the 3 canonical QUALITY_TEXTS (prose, code, math; 491 tokens).
3. Evaluates global water-filled resident expert budgets N_res in {6000, 4500, 3000, 1225}
   (where 6000 = 12 GB VRAM + 46 GB RAM, 1225 = 12 GB VRAM ONLY -> 100% GPU!) across
   three zero-NVMe policies:
     - cold_skip_raw    : exact 384-expert gate; skip non-resident slots, keep weights raw
     - cold_skip_renorm : exact 384-expert gate; skip non-resident slots, renormalize surviving weights
     - restrict_top6    : mask non-resident experts to -inf before top-6 selection

Saves benchmarks/results/dsv41_zero_nvme_oracle.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import run_dsv41_stc2_swar as R  # noqa: E402
from dsv41_phase_eval import QUALITY_TEXTS, install_logit_capture  # noqa: E402
from stcquant import bitplane  # noqa: E402
from stcquant.conformal import make_rht_signs  # noqa: E402

LOCAL_DIR = '/models/dsv41_local'
FREQ_OUT = os.path.join(ROOT, 'benchmarks', 'results', 'dsv41_routing_freq.npz')
JSON_OUT = os.path.join(ROOT, 'benchmarks', 'results', 'dsv41_zero_nvme_oracle.json')

# Strictly disjoint calibration texts (prose + code + math; ~900 tokens)
CAL_TEXTS = [
    ("cal_prose",
     "During the late nineteenth century, maritime navigation underwent a rapid transformation as "
     "steamships displaced sail along transoceanic trade routes. Port authorities dredged deeper "
     "channels, built concrete breakwaters, and installed electric cranes to shorten turnaround "
     "times. Coaling stations emerged at strategic islands and straits, turning remote outposts "
     "into vital nodes of commercial and naval logistics. Meanwhile, submarine telegraph cables "
     "allowed merchants in London, Hamburg, and New York to track vessel arrivals within hours "
     "rather than weeks, compressing price spreads across distant commodity markets. Insurance "
     "syndicates standardized hull inspections and load-line regulations, reducing losses during "
     "winter crossings of the North Atlantic. By the turn of the century, scheduled liner services "
     "operated on timetables nearly as regular as continental railways, reshaping migration patterns "
     "and industrial supply chains on every continent."),
    ("cal_code",
     "from collections import deque\n\n"
     "def shortest_path_grid(grid, start, goal):\n"
     "    \"\"\"Breadth-first search for shortest path on a 4-connected binary grid.\"\"\"\n"
     "    rows, cols = len(grid), len(grid[0])\n"
     "    q = deque([(start[0], start[1], 0)])\n"
     "    seen = {start}\n"
     "    while q:\n"
     "        r, c, d = q.popleft()\n"
     "        if (r, c) == goal:\n"
     "            return d\n"
     "        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):\n"
     "            nr, nc = r + dr, c + dc\n"
     "            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:\n"
     "                if (nr, nc) not in seen:\n"
     "                    seen.add((nr, nc))\n"
     "                    q.append((nr, nc, d + 1))\n"
     "    return -1\n\n"
     "def top_k_frequent(nums, k):\n"
     "    counts = {}\n"
     "    for x in nums:\n"
     "        counts[x] = counts.get(x, 0) + 1\n"
     "    buckets = [[] for _ in range(len(nums) + 1)]\n"
     "    for val, freq in counts.items():\n"
     "        buckets[freq].append(val)\n"
     "    res = []\n"
     "    for f in range(len(nums), 0, -1):\n"
     "        for val in buckets[f]:\n"
     "            res.append(val)\n"
     "            if len(res) == k:\n"
     "                return res\n"
     "    return res\n"),
    ("cal_math",
     "Consider a symmetric positive-definite matrix A of size n by n with eigenvalues lambda_1 >= "
     "lambda_2 >= ... >= lambda_n > 0. The condition number kappa(A) = lambda_1 / lambda_n governs "
     "the convergence rate of steepest descent on the quadratic objective f(x) = (1/2) x^T A x - "
     "b^T x. Specifically, at step k the A-norm error satisfies ||e_k||_A <= ((kappa - 1)/(kappa + 1))^k "
     "||e_0||_A. Conjugate gradients improves this bound to 2 * ((sqrt(kappa) - 1)/(sqrt(kappa) + 1))^k "
     "by building a Krylov subspace K_k(A, r_0) and minimizing the quadratic exactly over it. When "
     "eigenvalues cluster into m tight groups, Chebyshev polynomial bounds show that conjugate "
     "gradients converges in roughly m iterations independent of the total dimension n. Preconditioning "
     "with M approximately equal to A transforms the spectrum to M^{-1/2} A M^{-1/2}, shrinking both "
     "the extreme ratio and the effective cluster count."),
]


def install_oracle_moe(net):
    """Wrap SWARMoE forward so we can (a) record routing stats and (b) switch zero-NVMe policies."""
    ctrl = {
        'record': False,
        'counts': np.zeros((len(net.layers), 384), dtype=np.int64),
        'wsum': np.zeros((len(net.layers), 384), dtype=np.float64),
        'policy': 'exact',          # 'exact' | 'cold_skip_raw' | 'cold_skip_renorm' | 'restrict_top6'
        'res_mask': None,           # (40, 384) bool tensor on GPU
        'res_sets': None,           # list of 40 python sets
        'eval_slots_total': 0,
        'eval_slots_hit': 0,
        'eval_wmass_total': 0.0,
        'eval_wmass_hit': 0.0,
    }

    for lid, layer in enumerate(net.layers):
        moe = layer.ffn

        def make_fwd(m, layer_id):
            def fwd(x, image_mask=None):
                shape = x.size()
                x2 = x.view(-1, m.dim)
                T = x2.shape[0]
                pol = ctrl['policy']
                if pol == 'restrict_top6':
                    # Exact Gate.forward with non-resident experts masked to -inf before topk
                    g = m.gate
                    scores = F.linear(x2.float(), g.weight.float()) / g.gate_temp
                    if g.score_func == "softmax":
                        scores = scores.softmax(dim=-1)
                    elif g.score_func == "sigmoid":
                        scores = scores.sigmoid()
                    else:
                        scores = F.softplus(scores).sqrt()
                    bias = g.bias
                    if image_mask is not None and g.bias_vl is not None:
                        bias = torch.where(image_mask.flatten().unsqueeze(-1), g.bias_vl, bias)
                    sel_scores = (scores + bias).masked_fill(~ctrl['res_mask'][layer_id], float('-inf'))
                    indices = sel_scores.topk(g.topk, dim=-1)[1]
                    weights = scores.gather(1, indices)
                    if g.norm_topk_prob and g.topk > 1:
                        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
                    weights = weights * g.route_scale
                else:
                    weights, indices = m.gate(x2, None if image_mask is None else image_mask.flatten())

                if ctrl['record']:
                    idx_np = indices.cpu().numpy().reshape(-1)
                    w_np = weights.float().cpu().numpy().reshape(-1)
                    np.add.at(ctrl['counts'][layer_id], idx_np, 1)
                    np.add.at(ctrl['wsum'][layer_id], idx_np, w_np)

                S = indices.shape[1]
                if pol in ('cold_skip_raw', 'cold_skip_renorm'):
                    keep = ctrl['res_mask'][layer_id][indices]  # (T, S) bool
                    w_orig = weights.float()
                    ctrl['eval_slots_total'] += int(keep.numel())
                    ctrl['eval_slots_hit'] += int(keep.sum().item())
                    ctrl['eval_wmass_total'] += float(w_orig.sum().item())
                    ctrl['eval_wmass_hit'] += float((w_orig * keep.float()).sum().item())

                    if pol == 'cold_skip_renorm':
                        orig_sum = w_orig.sum(dim=-1, keepdim=True)
                        surv_sum = (w_orig * keep.float()).sum(dim=-1, keepdim=True)
                        scale = torch.where(surv_sum > 1e-12, orig_sum / surv_sum.clamp_min(1e-12),
                                            torch.zeros_like(orig_sum))
                        w_eff = w_orig * keep.float() * scale
                    else:
                        w_eff = w_orig * keep.float()

                    # Gather ONLY surviving (tok, eid) pairs so ZERO non-resident experts are touched!
                    nz_t, nz_s = torch.nonzero(keep, as_tuple=True)
                    y = torch.zeros((T, m.dim), dtype=torch.float32, device=x.device)
                    if nz_t.numel() > 0:
                        e_nz = indices[nz_t, nz_s]
                        w_nz = w_eff[nz_t, nz_s]
                        eids_list = e_nz.tolist()
                        uniq = sorted(set(eids_list))
                        slots = m.arena.ensure(layer_id, uniq)
                        eid_slots = torch.tensor([slots[e] for e in eids_list], dtype=torch.int32, device=x.device)
                        x_sub = x2[nz_t]
                        A, U, H, OFF = m.arena.gu_arena
                        gu = bitplane.linear(x_sub, R.SIGNS, A, U, H, OFF, eid_slots, (4608, 5120), expand=1)
                        gate, up = gu.chunk(2, dim=-1)
                        if m.swiglu_limit > 0:
                            up = torch.clamp(up, min=-m.swiglu_limit, max=m.swiglu_limit)
                            gate = torch.clamp(gate, max=m.swiglu_limit)
                        up = up * w_nz.unsqueeze(1)
                        A, U, H, OFF = m.arena.dn_arena
                        d = bitplane.linear_silu(gate, up, R.SIGNS, A, U, H, OFF, eid_slots, (5120, 2304))
                        y.index_add_(0, nz_t, d)
                    y += m.shared_experts(x2).float()
                    return y.type_as(x).view(shape)

                # Standard exact or restrict_top6 execution
                eids_list = indices.reshape(-1).tolist()
                uniq = sorted(set(eids_list))
                slots = m.arena.ensure(layer_id, uniq)
                eid_slots = torch.tensor([slots[e] for e in eids_list], dtype=torch.int32, device=x.device)
                A, U, H, OFF = m.arena.gu_arena
                gu = bitplane.linear(x2, R.SIGNS, A, U, H, OFF, eid_slots, (4608, 5120), expand=S)
                gate, up = gu.chunk(2, dim=-1)
                if m.swiglu_limit > 0:
                    up = torch.clamp(up, min=-m.swiglu_limit, max=m.swiglu_limit)
                    gate = torch.clamp(gate, max=m.swiglu_limit)
                up = up * weights.reshape(-1, 1).float()
                A, U, H, OFF = m.arena.dn_arena
                d = bitplane.linear_silu(gate, up, R.SIGNS, A, U, H, OFF, eid_slots, (5120, 2304))
                y = torch.zeros((T, m.dim), dtype=torch.float32, device=x.device)
                tok = torch.arange(T, device=x.device).repeat_interleave(S)
                y.index_add_(0, tok, d)
                y += m.shared_experts(x2).float()
                return y.type_as(x).view(shape)
            return fwd

        moe.forward = make_fwd(moe, lid)
    return ctrl


@torch.no_grad()
def score_texts(net, tok, device, cap, ref_logits=None):
    rows = []
    out_logits = {}
    tot_tok = 0
    tot_kl = 0.0
    tot_agree = 0
    tot_nll = 0.0
    t_start = time.perf_counter()
    for name, text in QUALITY_TEXTS:
        ids = tok.encode(text)[:256]
        cap['capture'] = True
        with torch.device(device):
            net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        torch.cuda.synchronize()
        cap['capture'] = False
        lg = cap['logits'][0]  # [T, V] f32
        tgt = torch.tensor(ids[1:], device=device)
        lp = lg[:-1].log_softmax(-1)
        nll = float(-lp.gather(1, tgt[:, None]).mean())
        nt = len(ids) - 1
        row = {'text': name, 'tokens': nt, 'nll': round(nll, 5)}
        tot_tok += nt
        tot_nll += nll * nt
        if ref_logits is None:
            out_logits[name] = lg.half().cpu()
        else:
            rl = ref_logits[name].to(device).float()
            rlp = rl[:-1].log_softmax(-1)
            kl = (rlp.exp() * (rlp - lp)).sum(-1)
            ag = int((rl[:-1].argmax(-1) == lg[:-1].argmax(-1)).sum().item())
            row['kl_mean'] = round(float(kl.mean()), 5)
            row['kl_p99'] = round(float(kl.quantile(0.99)), 5)
            row['top1'] = round(ag / nt, 4)
            tot_kl += float(kl.sum())
            tot_agree += ag
        rows.append(row)
    dt = time.perf_counter() - t_start
    summary = {'tokens': tot_tok, 'nll': round(tot_nll / tot_tok, 5), 'wall_s': round(dt, 2), 'per_text': rows}
    if ref_logits is not None:
        summary['kl_mean'] = round(tot_kl / tot_tok, 5)
        summary['top1'] = round(tot_agree / tot_tok, 4)
    return summary, out_logits


def main():
    t0 = time.perf_counter()
    device = torch.device('cuda')
    R.SIGNS = make_rht_signs(128, seed=42, device=device)

    # Use NVMe /models/dsv41_local, native BF16-TC FP8 dense, full BF16 head (exact FP32 logits)
    net, tok, _margs = R.load_model(
        LOCAL_DIR, device, vision=False,
        expert_budget_gb=11.5, ram_cache_gb=45.0,
        dense_fp8=True, head_int8=False, dspark=False,
    )
    arena = net.layers[0].ffn.arena
    cap = install_logit_capture(net, head_int8=False)
    ctrl = install_oracle_moe(net)
    print(f"[oracle] loaded from {LOCAL_DIR} in {time.perf_counter()-t0:.1f}s | "
          f"arena_cap={arena.capacity}, ram_gb=45.0, vram={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # 1. Disjoint calibration pass (or reload saved freq table)
    if os.path.exists(FREQ_OUT):
        fz = np.load(FREQ_OUT)
        counts, wsum = fz['counts'], fz['wsum']
        print(f"[oracle] loaded cached routing freq from {FREQ_OUT}", flush=True)
    else:
        ctrl['record'] = True
        t_cal = time.perf_counter()
        cal_toks = 0
        for cname, ctext in CAL_TEXTS:
            ids = tok.encode(ctext)[:384]
            cal_toks += len(ids)
            with torch.device(device):
                net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
            torch.cuda.synchronize()
            print(f"  cal {cname}: {len(ids)} toks ({time.perf_counter()-t_cal:.1f}s, "
                  f"disk={arena.disk_bytes/1e9:.1f} GB)", flush=True)
        ctrl['record'] = False
        counts, wsum = ctrl['counts'].copy(), ctrl['wsum'].copy()
        np.savez_compressed(FREQ_OUT, counts=counts, wsum=wsum, cal_tokens=cal_toks)
        print(f"[oracle] saved {FREQ_OUT} ({cal_toks} toks, {time.perf_counter()-t_cal:.1f}s)", flush=True)

    # 2. Exact full-384 reference on QUALITY_TEXTS
    ctrl['policy'] = 'exact'
    d_before = arena.disk_bytes
    ref_sum, ref_logits = score_texts(net, tok, device, cap, ref_logits=None)
    print(f"[ref exact 384] nll={ref_sum['nll']:.5f} wall={ref_sum['wall_s']:.1f}s "
          f"disk_delta={(arena.disk_bytes-d_before)/1e9:.2f} GB", flush=True)

    # 3. Global water-filled resident sets ranked strictly by disjoint calibration weight sum!
    #    Guarantee at least 6 experts per layer for restrict_top6.
    flat_order = np.argsort(wsum.reshape(-1))[::-1]

    def build_mask(N_res):
        mask = np.zeros((40, 384), dtype=bool)
        # Ensure minimum 6 per layer first
        rem = N_res
        for l in range(40):
            top6 = np.argsort(wsum[l])[::-1][:6]
            mask[l, top6] = True
            rem -= 6
        for idx in flat_order:
            if rem <= 0:
                break
            l, e = divmod(int(idx), 384)
            if not mask[l, e]:
                mask[l, e] = True
                rem -= 1
        return mask

    # Report per-budget calibration routing mass coverage and test all zero-NVMe policies!
    results = {
        'host': 'fernix',
        'artifact': f'{LOCAL_DIR}/stc2-2.19',
        'dense_fp8_tc': True,
        'head_bf16_fp32': True,
        'arena_capacity': arena.capacity,
        'ram_cache_gb': 45.0,
        'ref_exact': ref_sum,
        'variants': {},
    }

    for N_res in (5800, 4500, 3000, 1225):
        mask_np = build_mask(N_res)
        cal_mass = float(wsum[mask_np].sum() / wsum.sum())
        per_layer_k = mask_np.sum(axis=1)
        mask_gpu = torch.from_numpy(mask_np).to(device)
        ctrl['res_mask'] = mask_gpu
        print(f"\n=== Budget N_res={N_res} ({N_res*9.68/1024:.1f} GB stored, "
              f"K/layer min={per_layer_k.min()} med={int(np.median(per_layer_k))} max={per_layer_k.max()}, "
              f"cal_mass={cal_mass*100:.1f}%) ===", flush=True)

        for pol in ('cold_skip_raw', 'cold_skip_renorm', 'restrict_top6'):
            ctrl['policy'] = pol
            ctrl['eval_slots_total'] = 0
            ctrl['eval_slots_hit'] = 0
            ctrl['eval_wmass_total'] = 0.0
            ctrl['eval_wmass_hit'] = 0.0
            d0 = arena.disk_bytes
            s, _ = score_texts(net, tok, device, cap, ref_logits=ref_logits)
            d_gb = (arena.disk_bytes - d0) / 1e9
            slot_hit = (ctrl['eval_slots_hit'] / ctrl['eval_slots_total']) if ctrl['eval_slots_total'] else None
            wmass_hit = (ctrl['eval_wmass_hit'] / ctrl['eval_wmass_total']) if ctrl['eval_wmass_total'] else None
            key = f'N{N_res}_{pol}'
            results['variants'][key] = {
                'N_res': N_res,
                'policy': pol,
                'stored_gb': round(N_res * 9.677 / 1024.0, 2),
                'cal_mass': round(cal_mass, 4),
                'eval_slot_hit': round(slot_hit, 4) if slot_hit is not None else None,
                'eval_wmass_hit': round(wmass_hit, 4) if wmass_hit is not None else None,
                'disk_delta_gb': round(d_gb, 3),
                **s,
            }
            sh_str = f"slot_hit={slot_hit*100:.1f}% wmass={wmass_hit*100:.1f}%" if slot_hit is not None else "top6-res"
            print(f"  {key:28s}: KL={s['kl_mean']:.5f} top1={s['top1']*100:5.2f}% "
                  f"nll={s['nll']:.4f} (ref {ref_sum['nll']:.4f}) | {sh_str} | "
                  f"wall={s['wall_s']:.1f}s disk={d_gb:.2f}GB", flush=True)

    results['elapsed_s'] = round(time.perf_counter() - t0, 1)
    with open(JSON_OUT, 'w') as f:
        json.dump(results, f, indent=1)
    print(f"\nWrote {JSON_OUT} in {results['elapsed_s']}s", flush=True)


if __name__ == '__main__':
    main()

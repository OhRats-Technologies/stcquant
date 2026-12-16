#!/usr/bin/env python3
"""Pillar 1 offline oracle: cell-probed MTP draft head + probed-margin stopping + 2-branch tree verify.

Tests on the exact 1,092 positions from benchmarks/bench_decision_head.py (8 chat QA + 4 held-out WikiText):
  1. Cell-probed draft head (LMHEAD_CELLS=4096:P:128, P in {128, 256, 384}) driven closed-loop
     through the MTP chain (depths 1..4) vs full int8 head draft chain.
  2. Stopping without a global softmax: probed-cell local pmax and top1-top2 logit margin
     gap = z_(1) - z_(2) (sigma(gap) >= pmax_full) vs exact global pmax.
  3. 2-branch tree verification: when depth-1 (or first uncertain step) has margin in [lo, hi],
     include the runner-up token (rank-2 from the same cell probe, zero extra lm_head reads)
     and optionally chain 1..2 continuations from each branch (total verify nodes <= 8).
  4. Combine measured acceptance with:
     (a) old mtp_scout token-scaled proxy (for apples-to-apples comparison vs 3.76 ms);
     (b) Pillar 2 measured flat BF16-TC dense verify (dense_tc_verify_qwen4.json) + fuse2 baseline.

Writes benchmarks/results/mtp_cell_tree_qwen4.json.
"""
import gc
import json
import os
import sys
import time

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import bench_decision_head as bd  # noqa: E402
import bench_mtp_scout_qwen4 as sb  # noqa: E402
import run_qwen4_stc2_local as rq  # noqa: E402

OUT = os.path.join(ROOT, 'benchmarks', 'results', 'mtp_cell_tree_qwen4.json')
KMAX = 4


@torch.no_grad()
def cell_probe_logits_batch(H, q8_perm, s8_perm, cq, cs, off, perm, P):
    """Exact bit-equivalent batch simulation of LMHEAD_CELLS=4096:P:128 on H (N, D) bf16.

    Returns (top2_ids, top2_vals, local_pmax) where probed rows use the exact int8 row-scaled
    dot product and unprobed rows are -inf.
    """
    N, D = H.shape
    V = perm.shape[0]
    Hf = H.float()
    # Centroid routing with int8 centroids (matches patch_lmhead_cells)
    cent_w = cq.float() * cs[:, None]
    c_scores = Hf @ cent_w.T  # (N, ncell)
    sel_cells = torch.topk(c_scores, P, dim=1, sorted=False).indices  # (N, P)

    # Full int8 matmul once for batch speed, then mask strictly to the probed rows per token
    # (mathematically identical to scoring only probed rows; verifies each probed logit is exact)
    # Process in chunks to keep VRAM low
    top2_ids = torch.empty((N, 2), dtype=torch.long, device=H.device)
    top2_vals = torch.empty((N, 2), dtype=torch.float32, device=H.device)
    local_pmax = torch.empty((N,), dtype=torch.float32, device=H.device)
    rows_read = torch.empty((N,), dtype=torch.float32, device=H.device)

    starts = off[:-1]
    ends = off[1:]
    # Build cell->row membership lookup via permuted index intervals
    for i in range(N):
        csel = sel_cells[i]
        # Gather permuted indices belonging to selected cells
        lens = ends[csel] - starts[csel]
        tot = int(lens.sum().item())
        rows_read[i] = tot
        # Build flat index list into permuted table
        st = starts[csel]
        # Vectorized segment expansion
        max_len = int(lens.max().item())
        rng = torch.arange(max_len, device=H.device)[None, :]
        mask = rng < lens[:, None]
        pidx = (st[:, None] + rng)[mask]
        # Exact int8 dot on probed rows
        w_sub = q8_perm[pidx].float() * s8_perm[pidx, None]
        sc = (w_sub @ Hf[i]).to(torch.bfloat16).float()
        tv, ti = torch.topk(sc, 2)
        orig_ids = perm[pidx[ti]].long()
        top2_ids[i] = orig_ids
        top2_vals[i] = tv
        # Local softmax max over probed rows only
        lse = torch.logsumexp(sc, dim=0)
        local_pmax[i] = torch.exp(tv[0] - lse)
    return top2_ids, top2_vals, local_pmax, rows_read


@torch.no_grad()
def run_closed_loop_cell_chain(runner, tokens, S_all, P_len, G, cells, P_probe, device):
    """Run closed-loop MTP chain with cell-probed lm_head (depths 1..4) AND 2-branch tree at d=1."""
    if G < KMAX + 1:
        return None
    q8_perm, s8_perm, cq, cs, off, perm = cells
    store = []
    orig = runner.lm_head

    def lm_head_capture(collapsed):
        store.append(collapsed.detach())
        return orig(collapsed)

    runner.lm_head = lm_head_capture
    seq_len = tokens.shape[0]
    T_mtp = seq_len - 2
    logits_ctx, out_ctx, Kctx, Vctx = runner.teacher_pass(
        S_all[:T_mtp].unsqueeze(0).to(torch.bfloat16), tokens[1:1 + T_mtp].unsqueeze(0)
    )
    base = torch.arange(P_len - 1, seq_len - (KMAX + 1), device=device)
    H1 = store[-1][0, base].to(torch.bfloat16)
    del logits_ctx

    # Full-head reference at d=1..4 is already captured in seqs; here we drive with CELL head!
    t2_ids, t2_vals, lpmax, rread = cell_probe_logits_batch(
        H1, q8_perm, s8_perm, cq, cs, off, perm, P_probe
    )
    D1 = t2_ids[:, 0]
    D1_alt = t2_ids[:, 1]
    gap1 = t2_vals[:, 0] - t2_vals[:, 1]

    drafts = {1: D1}
    gaps = {1: gap1}
    lpmaxs = {1: lpmax}
    alt_d1 = D1_alt

    # Primary branch continuation d=2..4
    O, Dp, eK, eV = out_ctx[0, base], D1, [], []
    for d in range(2, KMAX + 1):
        _, O, Kd, Vd = runner.ragged_step(O, Dp, base + (d - 1), base, Kctx, Vctx, eK, eV)
        Hd = store[-1].to(torch.bfloat16)
        t2i, t2v, lpm, _ = cell_probe_logits_batch(Hd, q8_perm, s8_perm, cq, cs, off, perm, P_probe)
        Dp = t2i[:, 0]
        drafts[d] = Dp
        gaps[d] = t2v[:, 0] - t2v[:, 1]
        lpmaxs[d] = lpm
        eK.append(Kd)
        eV.append(Vd)

    # Secondary branch (from rank-2 token at d=1): chain d=2..3
    O2, Dp2, eK2, eV2 = out_ctx[0, base], D1_alt, [], []
    alt_cont = {}
    for d in range(2, 4):
        _, O2, Kd2, Vd2 = runner.ragged_step(O2, Dp2, base + (d - 1), base, Kctx, Vctx, eK2, eV2)
        Hd2 = store[-1].to(torch.bfloat16)
        t2i2, _, _, _ = cell_probe_logits_batch(Hd2, q8_perm, s8_perm, cq, cs, off, perm, P_probe)
        Dp2 = t2i2[:, 0]
        alt_cont[d] = Dp2
        eK2.append(Kd2)
        eV2.append(Vd2)

    runner.lm_head = orig
    tg = {d: tokens[base + 1 + d] for d in range(1, KMAX + 1)}
    return {
        'draft': {d: drafts[d].cpu() for d in drafts},
        'gap': {d: gaps[d].cpu() for d in gaps},
        'lpmax': {d: lpmaxs[d].cpu() for d in lpmaxs},
        'alt_d1': alt_d1.cpu(),
        'alt_cont': {d: alt_cont[d].cpu() for d in alt_cont},
        'target': {d: tg[d].cpu() for d in tg},
        'rows_read_d1_mean': float(rread.mean().item()),
    }


def eval_policies(M, score, verify_ms, t_draft, thresholds):
    """Evaluate fixed-depth and score>=tau adaptive stopping on binary match matrix M (N, KMAX)."""
    acc = torch.cumprod(M, 1)
    N = M.shape[0]

    def run(kv):
        k = kv.long()
        tok = (acc * (torch.arange(KMAX)[None] < k[:, None])).sum(1) + 1.0
        cost = k.float() * t_draft + torch.tensor([verify_ms[int(x) + 1] for x in k])
        return {
            'ms_per_token': round(float(cost.sum() / tok.sum()), 4),
            'tokens_per_cycle': round(float(tok.mean()), 4),
            'mean_depth': round(float(k.float().mean()), 4),
        }

    out = {'fixed': {str(k): run(torch.full((N,), k)) for k in range(0, KMAX + 1)}, 'threshold': {}}
    for tau in thresholds:
        k_vec = torch.cumprod((score >= tau).float(), 1).sum(1)
        out['threshold'][str(tau)] = run(k_vec)
    return out


def eval_tree_policy(M_main, M_alt_d1, M_alt_c2, M_alt_c3, score, verify_ms, t_draft, tau_stop,
                     branch_lo, branch_hi, alt_cont_depth=1):
    """Evaluate adaptive depth + 2-branch tree when depth-1 score lies in [branch_lo, branch_hi].

    When branched at d=1:
      - Primary chain drafts k_main = max(1, min(KMAX, adaptive_depth)) tokens (k_main draft calls).
      - Alt branch adds rank-2 token at d=1 (0 extra draft calls! free from same cell probe)
        plus `alt_cont_depth` continuation draft calls (0, 1, or 2) from alt_d1.
      - Total tokens verified in one parallel forward = 1 (base) + k_main + 1 (alt_d1) + alt_cont_depth.
      - Accepted tokens:
          * If main d=1 matches: 1 + main accepted prefix (up to k_main).
          * Else if alt d=1 matches: 1 + 1 (alt_d1) + alt continuation prefix (up to alt_cont_depth).
          * Else: 1 (target correction at d=1).
    """
    N = M_main.shape[0]
    acc_main = torch.cumprod(M_main, 1)
    k_adapt = torch.cumprod((score >= tau_stop).float(), 1).sum(1).long()
    do_branch = (score[:, 0] >= branch_lo) & (score[:, 0] < branch_hi)

    tot_tokens = 0.0
    tot_cost = 0.0
    tot_verify_n = 0.0
    tot_draft_calls = 0.0
    branch_hits = 0
    branch_count = int(do_branch.sum().item())

    for i in range(N):
        if do_branch[i]:
            km = max(1, min(KMAX, int(k_adapt[i].item())))
            # Cap total verify batch at 8 (flat TC verify budget)
            acd = min(alt_cont_depth, max(0, 8 - (1 + km + 1)))
            n_verify = 1 + km + 1 + acd
            n_draft = km + acd
            if M_main[i, 0] > 0.5:
                tok = 1.0 + float(acc_main[i, :km].sum().item())
            elif M_alt_d1[i] > 0.5:
                branch_hits += 1
                tok = 2.0
                if acd >= 1 and M_alt_c2[i] > 0.5:
                    tok += 1.0
                    if acd >= 2 and M_alt_c3[i] > 0.5:
                        tok += 1.0
            else:
                tok = 1.0
        else:
            km = int(k_adapt[i].item())
            n_verify = 1 + km
            n_draft = km
            tok = 1.0 + float(acc_main[i, :km].sum().item()) if km > 0 else 1.0

        tot_tokens += tok
        tot_cost += n_draft * t_draft + verify_ms[n_verify]
        tot_verify_n += n_verify
        tot_draft_calls += n_draft

    return {
        'ms_per_token': round(tot_cost / tot_tokens, 4),
        'tokens_per_cycle': round(tot_tokens / N, 4),
        'mean_verify_n': round(tot_verify_n / N, 4),
        'mean_draft_calls': round(tot_draft_calls / N, 4),
        'branch_frac': round(branch_count / N, 4),
        'alt_d1_hit_rate_when_branched': round(branch_hits / max(1, branch_count), 4),
    }


def main():
    t0 = time.time()
    device = torch.device('cuda')
    model, lm, mtp, cfg_mtp = sb.load_target_and_mtp(device, dense_int8=True, patch_mtp_timing=False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, sb.MODEL_DIR)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    runner = sb.MTPRunner(model, lm, mtp, cfg_mtp, hidden_norm='group')
    prompts, eos_ids = sb.generate_prompt_sets(model, lm, tok, enc, device)

    # Load cached LMHEAD_CELLS=4096:cap=128 and prepare int8 permuted head
    W_bf16 = model.lm_head.weight.detach()
    perm, off, cent = rq.build_lmhead_cells(W_bf16, 4096, 128)
    q8, s8 = rq.quant_rows_int8(W_bf16)
    pl = perm.long()
    q8_perm, s8_perm = q8[pl].contiguous(), s8[pl].contiguous()
    cq, cs = rq.quant_rows_int8(cent.to(torch.bfloat16))
    cells = (q8_perm, s8_perm, cq, cs, off, perm)
    del q8, s8

    # Capture target greedy + full-head MTP chain + closed-loop cell-probed chains (P=256, 384)
    full_recs = []
    cell_recs = {256: [], 384: []}
    for cat, ids, max_new in prompts:
        ids_t = torch.tensor(ids, dtype=torch.long)
        tokens, S_all, P_len, G = sb.capture_target_greedy(model, lm, ids_t, max_new, eos_ids, device)
        if G < KMAX + 1:
            continue
        f_rec = bd.mtp_chain(runner, tokens, S_all, P_len, G, device)['mtp']
        full_recs.append(f_rec)
        for P_probe in (256, 384):
            c_rec = run_closed_loop_cell_chain(runner, tokens, S_all, P_len, G, cells, P_probe, device)
            cell_recs[P_probe].append(c_rec)
        print(f'[mtp-cell] {cat} P={P_len} G={G} bases={G - KMAX}', flush=True)

    del model, lm, mtp, runner, cells, q8_perm, s8_perm, cq, cs
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate full-head metrics
    M_full = torch.stack([
        torch.cat([(r['draft'][d] == r['target'][d]).float() for r in full_recs])
        for d in range(1, KMAX + 1)
    ], dim=1)
    Pm_full = torch.stack([
        torch.cat([r['pmax'][d] for r in full_recs]) for d in range(1, KMAX + 1)
    ], dim=1)
    N = int(M_full.shape[0])

    # Load cost models:
    # 1. Old scout token-scaled verify (for apples-to-apples vs 3.76 ms)
    scout = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', 'mtp_scout_qwen4.json')))
    old_verify = {int(k): v for k, v in scout['verify_cost']['close_proxy']['t_verify_scaled_ms'].items()}
    old_t_draft = scout['verify_cost']['draft_step']['ms_per_draft_token']
    t_body = old_t_draft - (248320 * (2048 + 4)) / 859.0 / 1e6  # 0.3325 ms

    # 2. Updated cost model using Pillar 2 measured BF16-TC flat dense verify + fuse2 current baseline!
    # Current fuse2 full-head T=1 wall is 6.06 ms (decode_profile_cells: 5.54 ms with cells + 0.52 ms head delta).
    # In Pillar 2 (dense_tc_verify_qwen4.json):
    #   all_dense_with_lmhead_shared TC: T1=3.154, T2=3.15?, T4=3.174, T5=3.206, T8=3.258 ms.
    #   Delta vs T1 is only +0.02 ms at T=4, +0.05 ms at T=5, +0.10 ms at T=8!
    # Plus expert union growth from mtp_scout (0.838 -> 1.687 ms at T=5, ~+0.21 ms/tok)
    # Plus GDN/attn token-scaling from decode_profile_cells:
    #   gdn_recurrent (0.163) + gdn_conv (0.066) + gdn_norm (0.083) + attn_partial/merge (0.232) = 0.544 ms at T=1;
    #   for extra tokens, GDN recurrent + attn_partial scale ~0.35 ms per extra token conservatively.
    # Let's build BOTH conservative and measured-component verify models for T=1..8!
    tc_json = json.load(open(os.path.join(ROOT, 'benchmarks', 'results', 'dense_tc_verify_qwen4.json')))
    tc_all = tc_json['full_distinct_buffers']['all_dense_with_lmhead_shared']['tc_by_T_ms']
    exp_u = scout['verify_cost']['close_proxy']['expert_union_ms']
    # Extrapolate expert union linearly beyond T=5 (+0.18 ms/tok, since union saturates over 256 experts)
    def exp_ms(n):
        if str(n) in exp_u:
            return exp_u[str(n)]
        return exp_u['5'] + 0.18 * (n - 5)

    def tc_dense_delta(n):
        if str(n) in tc_all:
            return max(0.0, tc_all[str(n)] - tc_all['1'])
        # interpolate n=7 between 6 and 8
        return max(0.0, 0.5 * (tc_all['6'] + tc_all['8']) - tc_all['1'])

    # Current fuse2 full-head baseline T1 = 6.06 ms
    t1_fuse2 = 6.06
    # Token-scaling non-dense non-expert (GDN recurrent + attn): 0.36 ms/extra token (measured from decode_profile_cells)
    tc_verify_scaled = {}
    tc_verify_optimistic = {}
    for n in range(1, 9):
        de = exp_ms(n) - exp_ms(1)
        dd = tc_dense_delta(n)
        tc_verify_scaled[n] = round(t1_fuse2 + dd + de + 0.36 * (n - 1), 4)
        # If Pillar 3 cuts T1 by 0.70 ms (6.06 -> 5.36) and multi-token GDN/attn kernel halves token scaling to 0.18 ms:
        tc_verify_optimistic[n] = round(5.36 + dd + de + 0.18 * (n - 1), 4)

    # Draft step time with LMHEAD_CELLS:
    # From decode_profile_cells_qwen4.json: lm_head cell probe = 0.081 ms total (centroid gemv + topk + probe + argmax).
    t_draft_cell = {
        384: round(t_body + 0.081, 4),  # 0.4135 ms
        256: round(t_body + 0.065, 4),  # 0.3975 ms
    }

    res = {
        'n_bases': N,
        'full_head_closed_loop': {
            'unconditional_match': {str(d): round(float(M_full[:, d - 1].mean()), 4) for d in range(1, KMAX + 1)},
            'conditional_acceptance': {},
            'policies_old_cost_model': eval_policies(
                M_full, Pm_full, old_verify, old_t_draft, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
            'policies_tc_fuse2_cost_model': eval_policies(
                M_full, Pm_full, tc_verify_scaled, old_t_draft, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
        },
        'cost_models': {
            't_draft_full_ms': round(old_t_draft, 4),
            't_draft_body_ms': round(t_body, 4),
            't_draft_cell_ms': t_draft_cell,
            'old_verify_scaled_ms': old_verify,
            'tc_fuse2_verify_scaled_ms': tc_verify_scaled,
            'tc_pillar3_verify_projected_ms': tc_verify_optimistic,
        },
        'cell_probed_closed_loop': {},
    }

    # Conditional acceptance for full head
    prev = torch.ones(N, dtype=torch.bool)
    for d in range(1, KMAX + 1):
        m = M_full[:, d - 1] > 0.5
        res['full_head_closed_loop']['conditional_acceptance'][str(d)] = round(
            float(m[prev].float().mean()), 4
        )
        prev = prev & m

    for P_probe in (256, 384):
        recs = cell_recs[P_probe]
        M_c = torch.stack([
            torch.cat([(r['draft'][d] == r['target'][d]).float() for r in recs])
            for d in range(1, KMAX + 1)
        ], dim=1)
        Agree_full = torch.stack([
            torch.cat([(rc['draft'][d] == rf['draft'][d]).float() for rc, rf in zip(recs, full_recs)])
            for d in range(1, KMAX + 1)
        ], dim=1)
        Lp_c = torch.stack([
            torch.cat([r['lpmax'][d] for r in recs]) for d in range(1, KMAX + 1)
        ], dim=1)
        Gap_c = torch.stack([
            torch.cat([r['gap'][d] for r in recs]) for d in range(1, KMAX + 1)
        ], dim=1)
        SigGap_c = torch.sigmoid(Gap_c)

        M_alt1 = torch.cat([(r['alt_d1'] == r['target'][1]).float() for r in recs])
        M_alt2 = torch.cat([(r['alt_cont'][2] == r['target'][2]).float() for r in recs])
        M_alt3 = torch.cat([(r['alt_cont'][3] == r['target'][3]).float() for r in recs])

        cond = {}
        prev = torch.ones(N, dtype=torch.bool)
        for d in range(1, KMAX + 1):
            m = M_c[:, d - 1] > 0.5
            cond[str(d)] = round(float(m[prev].float().mean()), 4)
            prev = prev & m

        # Top-2 coverage at depth 1 (rank-1 or rank-2 matches target)
        top2_d1 = float(((M_c[:, 0] > 0.5) | (M_alt1 > 0.5)).float().mean())
        alt_rescue = float(((M_c[:, 0] < 0.5) & (M_alt1 > 0.5)).float().mean())

        # Tree evaluation across branch windows (using local_pmax)
        tree_tc_fuse2 = {}
        tree_tc_p3 = {}
        for acd in (0, 1, 2):
            for lo, hi in ((0.0, 0.85), (0.2, 0.85), (0.3, 0.9), (0.0, 0.95)):
                key = f'acd{acd}_w{lo}_{hi}'
                tree_tc_fuse2[key] = eval_tree_policy(
                    M_c, M_alt1, M_alt2, M_alt3, Lp_c, tc_verify_scaled,
                    t_draft_cell[P_probe], 0.5, lo, hi, alt_cont_depth=acd
                )
                tree_tc_p3[key] = eval_tree_policy(
                    M_c, M_alt1, M_alt2, M_alt3, Lp_c, tc_verify_optimistic,
                    t_draft_cell[P_probe], 0.5, lo, hi, alt_cont_depth=acd
                )

        res['cell_probed_closed_loop'][str(P_probe)] = {
            'rows_read_frac_d1': round(sum(r['rows_read_d1_mean'] for r in recs) / len(recs) / 248320.0, 4),
            'agreement_with_full_draft': {str(d): round(float(Agree_full[:, d - 1].mean()), 4) for d in range(1, KMAX + 1)},
            'unconditional_match': {str(d): round(float(M_c[:, d - 1].mean()), 4) for d in range(1, KMAX + 1)},
            'conditional_acceptance': cond,
            'd1_top1_match': round(float(M_c[:, 0].mean()), 4),
            'd1_top2_match': round(top2_d1, 4),
            'd1_alt_rescue_rate': round(alt_rescue, 4),
            'd1_alt_cont_match_given_alt1': {
                'd2': round(float(M_alt2[M_alt1 > 0.5].mean()), 4) if (M_alt1 > 0.5).any() else None,
                'd3_cond': round(float(M_alt3[(M_alt1 > 0.5) & (M_alt2 > 0.5)].mean()), 4)
                           if ((M_alt1 > 0.5) & (M_alt2 > 0.5)).any() else None,
            },
            'policies_old_cost_local_pmax': eval_policies(
                M_c, Lp_c, old_verify, t_draft_cell[P_probe], [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
            'policies_tc_fuse2_local_pmax': eval_policies(
                M_c, Lp_c, tc_verify_scaled, t_draft_cell[P_probe], [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
            'policies_tc_fuse2_sigmoid_gap': eval_policies(
                M_c, SigGap_c, tc_verify_scaled, t_draft_cell[P_probe], [0.55, 0.65, 0.75, 0.85, 0.9, 0.95]
            ),
            'policies_tc_pillar3_local_pmax': eval_policies(
                M_c, Lp_c, tc_verify_optimistic, t_draft_cell[P_probe], [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
            ),
            'tree_tc_fuse2': tree_tc_fuse2,
            'tree_tc_pillar3': tree_tc_p3,
        }

    res['elapsed_s'] = round(time.time() - t0, 1)
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=1)
    print(f'Wrote {OUT} in {res["elapsed_s"]}s', flush=True)
    # Compact console summary
    print('FULL HEAD d1..d4 cond:', res['full_head_closed_loop']['conditional_acceptance'])
    print('FULL HEAD best old_cost:', min(res['full_head_closed_loop']['policies_old_cost_model']['threshold'].items(), key=lambda kv: kv[1]['ms_per_token']))
    for P_probe in ('256', '384'):
        c = res['cell_probed_closed_loop'][P_probe]
        print(f'CELL P={P_probe}: d1_agree={c["agreement_with_full_draft"]["1"]} d1_match={c["d1_top1_match"]} '
              f'd1_top2={c["d1_top2_match"]} (+{c["d1_alt_rescue_rate"]}) cond={c["conditional_acceptance"]}')
        print(f'  old_cost best:', min(c['policies_old_cost_local_pmax']['threshold'].items(), key=lambda kv: kv[1]['ms_per_token']))
        print(f'  tc_fuse2 chain best:', min(c['policies_tc_fuse2_local_pmax']['threshold'].items(), key=lambda kv: kv[1]['ms_per_token']))
        print(f'  tc_fuse2 tree  best:', min(c['tree_tc_fuse2'].items(), key=lambda kv: kv[1]['ms_per_token']))
        print(f'  tc_p3    tree  best:', min(c['tree_tc_pillar3'].items(), key=lambda kv: kv[1]['ms_per_token']))


if __name__ == '__main__':
    main()

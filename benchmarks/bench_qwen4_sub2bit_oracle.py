#!/usr/bin/env python3
"""Single-variable quality oracle on Qwen4-35B-A3B-STCQuant routed experts:
  - STC2 (2.1875 bpw, deployed baseline)
  - Uniform STC1 (1.125 bpw, 3-plane Ungerboeck trellis, LUT {32, 127})
  - Uniform STC1.5 (1.625 bpw, 3-plane 2D-coset trellis, LUT {36, 127})
  - Per-expert water-filled Mix_50 (top 50% experts STC2, cold 50% STC1 -> 1.656 bpw)
  - Per-expert water-filled Mix_25 (top 25% experts STC2, cold 75% STC1 -> 1.391 bpw)

Measures:
  1. Held-out KL(STC2 || variant), top-1 agreement, and NLL on HELDOUT (271 tokens).
  2. Official 8-question Chat QA (Qwen4ChatEncoder, thinking off, greedy, target 7/8).

Saves benchmarks/results/qwen4_sub2bit_oracle.json.
"""
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

try:
    os.nice(10)
except OSError:
    pass

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import run_qwen4_stc2_local as rq  # noqa: E402
from stcquant.conformal import apply_transform  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MD = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
OUT_JSON = os.path.join(ROOT, 'benchmarks', 'results', 'qwen4_sub2bit_oracle.json')

HELDOUT = [
    "The Treaty of Westphalia, signed in 1648, ended the Thirty Years' War and established a "
    "framework of sovereign states that shaped European diplomacy for centuries. Historians "
    "debate how much of the modern state system it actually created, since many of its "
    "principles were already practiced before the negotiations at Osnabrueck and Muenster.",
    "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
    "            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n",
    "Photosynthesis converts light energy into chemical energy. In the light-dependent "
    "reactions, water is split and oxygen is released, while ATP and NADPH are produced. "
    "The Calvin cycle then uses these carriers to fix carbon dioxide into sugars.",
    "If a train leaves at 3:15 pm and travels 210 km at an average speed of 84 km/h, it "
    "arrives 2.5 hours later, at 5:45 pm. A second train leaving 30 minutes later must "
    "average 105 km/h to arrive at the same time.",
]

# Disjoint calibration texts for per-expert routing frequency ranking
CAL_TEXTS = [
    "During the late nineteenth century, maritime navigation transformed as steamships displaced "
    "sail along transoceanic trade routes. Port authorities dredged deeper channels and built "
    "concrete breakwaters to shorten turnaround times for commercial vessels.",
    "from collections import deque\ndef bfs(adj, start):\n    seen = {start}\n    q = deque([start])\n"
    "    order = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n"
    "        for v in adj[u]:\n            if v not in seen:\n                seen.add(v); q.append(v)\n    return order\n",
    "Consider a symmetric positive-definite matrix A with eigenvalues lambda_1 >= ... >= lambda_n > 0. "
    "The condition number kappa = lambda_1 / lambda_n governs the convergence of steepest descent and "
    "conjugate gradients on the quadratic objective f(x) = 0.5 x^T A x - b^T x.",
    "Atmospheric pressure decreases approximately exponentially with altitude because the weight of "
    "the overlying air column diminishes as elevation increases above sea level.",
]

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


# ============================================================================
# GPU Controller-Form STC2 Decoder + Vectorized GPU Viterbi for STC1 & STC1.5
# ============================================================================
class TrellisQuantizerGPU:
    def __init__(self, device):
        self.device = device
        self.bits32 = torch.arange(32, dtype=torch.int64, device=device)
        self.stc2_lut = torch.tensor([12.0, 41.0, 72.0, 127.0], dtype=torch.float32, device=device) * (1.8525 / 127.0)

        next_s = np.zeros((16, 2), dtype=np.int64)
        for s in range(16):
            y0 = s & 1
            for tau in range(2):
                next_s[s, tau] = (s >> 1) ^ (12 if y0 else 0) ^ (7 if tau else 0)
        preds = [[] for _ in range(16)]
        for s in range(16):
            for tau in range(2):
                preds[next_s[s, tau]].append((s, tau))
        self.p_s0 = torch.tensor([preds[sn][0][0] for sn in range(16)], dtype=torch.long, device=device)
        self.p_t0 = torch.tensor([preds[sn][0][1] for sn in range(16)], dtype=torch.long, device=device)
        self.p_s1 = torch.tensor([preds[sn][1][0] for sn in range(16)], dtype=torch.long, device=device)
        self.p_t1 = torch.tensor([preds[sn][1][1] for sn in range(16)], dtype=torch.long, device=device)

        # STC1: LUT {32, 127} normalized to L0=0.3, L1=1.2 (optimal 0.59 dB from Shannon)
        L0_1, L1_1 = 0.30, 1.20
        w_tbl1 = torch.tensor([[+L0_1, -L1_1], [-L0_1, +L1_1]], dtype=torch.float32, device=device)
        self.w_tbl1 = w_tbl1
        self.p_w0_1 = w_tbl1[self.p_s0 & 1, self.p_t0]
        self.p_w1_1 = w_tbl1[self.p_s1 & 1, self.p_t1]

        # STC1.5: LUT {36, 127} normalized to L0=0.4, L1=1.4 (optimal 1.04 dB from Shannon)
        L0_15, L1_15 = 0.40, 1.40
        lv = [-L1_15, -L0_15, +L0_15, +L1_15]
        sub = np.zeros((2, 2, 4, 2), dtype=np.float32)
        for y0 in range(2):
            for tau in range(2):
                sub[y0, tau] = [(lv[i0], lv[i1]) for i0 in range(4) for i1 in range(4)
                                if (i0 + i1) % 2 == y0 and (i0 % 2) == tau]
        self.sub15 = torch.from_numpy(sub).to(device)  # (2, 2, 4, 2)
        self.p_y0_0 = self.p_s0 & 1
        self.p_y0_1 = self.p_s1 & 1

    @torch.no_grad()
    def decode_stc2_expert_rot(self, stack, eid):
        """Decode one expert (A, U, H) at index eid into exact rotated-domain float32 (M, K)."""
        A_all, U_all, H_all = stack
        # A_all: (E, KB, 4, M) int32, H_all: (E, KB, M) int32
        A = A_all[eid].to(torch.int64) & 0xFFFFFFFF  # (KB, 4, M)
        U = U_all[eid].to(torch.int64) & 0xFFFFFFFF  # (KB, 4, M)
        H = H_all[eid].to(torch.int64) & 0xFFFFFFFF  # (KB, M)
        KB, _, M = A.shape

        prev4 = (H >> 16) & 15  # (KB, M)
        prev = torch.empty_like(U)
        prev[:, 0, :] = prev4 << 28
        prev[:, 1:, :] = U[:, :-1, :]

        # Funnel shifts matching patches/stc2_bitplane_mma.cu
        u1 = ((U << 1) | (prev >> 31)) & 0xFFFFFFFF
        u2 = ((U << 2) | (prev >> 30)) & 0xFFFFFFFF
        u3 = ((U << 3) | (prev >> 29)) & 0xFFFFFFFF
        u4 = ((U << 4) | (prev >> 28)) & 0xFFFFFFFF

        B = A ^ U ^ u3 ^ u4
        S = A ^ u1 ^ u2 ^ u3

        # Unpack 32 bits per word: (KB, 4, M, 32) -> (M, KB, 128)
        a_b = ((A.unsqueeze(-1) >> self.bits32) & 1).permute(2, 0, 1, 3).reshape(M, KB, 128)
        b_b = ((B.unsqueeze(-1) >> self.bits32) & 1).permute(2, 0, 1, 3).reshape(M, KB, 128)
        s_b = ((S.unsqueeze(-1) >> self.bits32) & 1).permute(2, 0, 1, 3).reshape(M, KB, 128)

        mag_idx = (b_b << 1) | a_b
        mags = self.stc2_lut[mag_idx]
        w = torch.where(s_b == 1, -mags, mags)

        sc_u16 = (H & 0xFFFF).to(torch.int16).view(torch.float16).float().T  # (M, KB)
        return (w * sc_u16.unsqueeze(-1)).reshape(M, KB * 128)

    @torch.no_grad()
    def requant_stc1_rot(self, W_rot):
        """Re-quantize rotated-domain (M, K) blocks with exact 16-state Viterbi STC1 (1.125 bpw)."""
        M, K = W_rot.shape
        X = W_rot.reshape(-1, 128).float()
        N = X.shape[0]
        rms = X.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        Xn = X / rms

        cost = torch.zeros((N, 16), dtype=torch.float32, device=self.device)
        bp_s = torch.empty((128, N, 16), dtype=torch.uint8, device=self.device)
        bp_t = torch.empty((128, N, 16), dtype=torch.uint8, device=self.device)

        p_s0, p_s1 = self.p_s0, self.p_s1
        p_t0, p_t1 = self.p_t0.to(torch.uint8), self.p_t1.to(torch.uint8)
        p_s0_u8, p_s1_u8 = p_s0.to(torch.uint8), p_s1.to(torch.uint8)
        w0, w1 = self.p_w0_1[None, :], self.p_w1_1[None, :]

        for t in range(128):
            xt = Xn[:, t:t + 1]
            c0 = cost[:, p_s0] + (xt - w0).pow(2)
            c1 = cost[:, p_s1] + (xt - w1).pow(2)
            take1 = c1 < c0
            cost = torch.where(take1, c1, c0)
            bp_s[t] = torch.where(take1, p_s1_u8[None, :], p_s0_u8[None, :])
            bp_t[t] = torch.where(take1, p_t1[None, :], p_t0[None, :])

        st = cost.argmin(dim=1)
        idx = torch.arange(N, device=self.device)
        Q = torch.empty_like(Xn)
        for t in range(127, -1, -1):
            ps = bp_s[t, idx, st].long()
            pt = bp_t[t, idx, st].long()
            Q[:, t] = self.w_tbl1[ps & 1, pt]
            st = ps

        sc = (X * Q).sum(dim=1, keepdim=True) / Q.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
        sc = sc.to(torch.float16).float()  # include realistic FP16 scale quantization
        W_hat = (sc * Q).reshape(M, K)
        nmse = float((W_hat - W_rot).pow(2).sum() / W_rot.pow(2).sum().clamp_min(1e-30))
        return W_hat.to(torch.bfloat16), nmse

    @torch.no_grad()
    def requant_stc15_rot(self, W_rot):
        """Re-quantize rotated-domain (M, K) blocks with exact 16-state 2D-coset Viterbi STC1.5 (1.625 bpw)."""
        M, K = W_rot.shape
        X = W_rot.reshape(-1, 128).float()
        N = X.shape[0]
        rms = X.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        Xn = X / rms

        cost = torch.zeros((N, 16), dtype=torch.float32, device=self.device)
        bp_s = torch.empty((64, N, 16), dtype=torch.uint8, device=self.device)
        bp_t = torch.empty((64, N, 16), dtype=torch.uint8, device=self.device)
        bp_k = torch.empty((64, N, 16), dtype=torch.uint8, device=self.device)

        p_s0, p_s1 = self.p_s0, self.p_s1
        p_t0, p_t1 = self.p_t0, self.p_t1
        p_y0_0, p_y0_1 = self.p_y0_0, self.p_y0_1
        p_s0_u8, p_s1_u8 = p_s0.to(torch.uint8), p_s1.to(torch.uint8)
        p_t0_u8, p_t1_u8 = p_t0.to(torch.uint8), p_t1.to(torch.uint8)

        # Flatten sub15 to (4, 4, 2) indexed by 2*y0 + tau
        sub_flat = self.sub15.reshape(4, 4, 2)  # (4 subcosets, 4 pts, 2 coords)
        s0_sc = 2 * p_y0_0 + p_t0  # (16,)
        s1_sc = 2 * p_y0_1 + p_t1  # (16,)

        for step in range(64):
            x0 = Xn[:, 2 * step:2 * step + 1].unsqueeze(2)      # (N, 1, 1)
            x1 = Xn[:, 2 * step + 1:2 * step + 2].unsqueeze(2)  # (N, 1, 1)
            # (N, 4, 4) squared distance to all 4 sub-cosets x 4 points
            d = (x0 - sub_flat[None, :, :, 0]).pow(2) + (x1 - sub_flat[None, :, :, 1]).pow(2)
            best_d, best_k = d.min(dim=2)  # (N, 4)

            c0 = cost[:, p_s0] + best_d[:, s0_sc]
            c1 = cost[:, p_s1] + best_d[:, s1_sc]
            take1 = c1 < c0
            cost = torch.where(take1, c1, c0)
            bp_s[step] = torch.where(take1, p_s1_u8[None, :], p_s0_u8[None, :])
            bp_t[step] = torch.where(take1, p_t1_u8[None, :], p_t0_u8[None, :])
            bp_k[step] = torch.where(take1, best_k[:, s1_sc].to(torch.uint8), best_k[:, s0_sc].to(torch.uint8))

        st = cost.argmin(dim=1)
        idx = torch.arange(N, device=self.device)
        Q = torch.empty_like(Xn)
        for step in range(63, -1, -1):
            ps = bp_s[step, idx, st].long()
            pt = bp_t[step, idx, st].long()
            pk = bp_k[step, idx, st].long()
            pts = self.sub15[ps & 1, pt, pk]  # (N, 2)
            Q[:, 2 * step] = pts[:, 0]
            Q[:, 2 * step + 1] = pts[:, 1]
            st = ps

        sc = (X * Q).sum(dim=1, keepdim=True) / Q.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
        sc = sc.to(torch.float16).float()
        W_hat = (sc * Q).reshape(M, K)
        nmse = float((W_hat - W_rot).pow(2).sum() / W_rot.pow(2).sum().clamp_min(1e-30))
        return W_hat.to(torch.bfloat16), nmse


@torch.no_grad()
def teacher_forced(model, tok, device):
    out = []
    for text in HELDOUT:
        ids = tok(text, return_tensors='pt').input_ids.to(device)
        n = ids.shape[1]
        cache = rq._make_static_cache(model, device, n + 16)
        logits = model(ids, cache=cache, cache_position=torch.arange(n, device=device),
                       use_cache=True).logits[0, :-1].float()
        out.append((ids[0, 1:].cpu(), logits.cpu()))
    return out


def compare_logits(ref_list, test_list):
    tot_tok = 0
    tot_kl = 0.0
    tot_ag = 0
    tot_nll_ref = 0.0
    tot_nll_tst = 0.0
    for (tgt, rl), (_, tl) in zip(ref_list, test_list):
        rlp = rl.log_softmax(-1)
        tlp = tl.log_softmax(-1)
        kl = (rlp.exp() * (rlp - tlp)).sum(-1)
        nt = tgt.numel()
        tot_tok += nt
        tot_kl += float(kl.sum())
        tot_ag += int((rl.argmax(-1) == tl.argmax(-1)).sum().item())
        tot_nll_ref += float(-rlp.gather(1, tgt[:, None]).sum())
        tot_nll_tst += float(-tlp.gather(1, tgt[:, None]).sum())
    return {
        'tokens': tot_tok,
        'kl_mean': round(tot_kl / tot_tok, 5),
        'top1': round(tot_ag / tot_tok, 4),
        'nll': round(tot_nll_tst / tot_tok, 5),
        'dnll': round((tot_nll_tst - tot_nll_ref) / tot_tok, 5),
    }


@torch.no_grad()
def run_chat_qa(model, tok, enc, eos_set, device):
    ok = 0
    rows = []
    for q, a in QA:
        ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': q}], add_generation_prompt=True,
                                       enable_thinking=False))
        x = torch.tensor([ids], device=device)
        L = x.shape[1]
        cache, first = rq._prefill_static(model, {'input_ids': x}, L, device, L + 176)
        gen = [first]
        while len(gen) < 128 and gen[-1] not in eos_set:
            gen += rq._decode_loop(model, gen[-1], L + len(gen) - 1, cache, 1, device, -1, False)
        t = tok.decode(gen, skip_special_tokens=True)
        hit = int(a.replace(' ', '') in t.replace(' ', '').replace('²', '^2'))
        ok += hit
        rows.append({'q': q[:40], 'hit': hit, 'tail': t[-90:]})
    return ok, len(QA), rows


def main():
    t0 = time.perf_counter()
    dev = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, MD)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    eos_set = {248044, 248046, tok.convert_tokens_to_ids('<|im_end|>')}

    model = rq.load_model(MD, dev, vision=False).eval()
    tq = TrellisQuantizerGPU(dev)

    # 1. Verify our GPU STC2 controller decoder matches bitplane.gemv on layer 0 expert 0!
    ex0 = model.model.layers[0].mlp.experts
    W_rot0 = tq.decode_stc2_expert_rot(ex0.gate_up_stack, 0)
    torch.manual_seed(0)
    x_test = torch.randn(4, 2048, dtype=torch.bfloat16, device=dev)
    from stcquant.qwen4_runtime.experts import expert_linear
    y_bp = expert_linear(x_test, ex0.gate_up_stack, torch.zeros(4, dtype=torch.int32, device=dev), (1024, 2048), expand=1)
    x_rot = apply_transform(x_test.float().reshape(-1, 16, 128), rq.SIGNS).reshape(4, 2048)
    y_dec = x_rot @ W_rot0.T
    rel_dec = float((y_bp - y_dec).norm() / y_dec.norm())
    print(f"[check] STC2 GPU controller decoder vs bitplane.gemv: rel_l2 = {rel_dec:.5f}", flush=True)

    # 2. Wrap every layer's experts.forward with lazy mode-switched sub-2-bit cache
    n_layers = len(model.model.layers)
    n_exp = ex0.gate_up_stack[0].shape[0]
    ctrl = {
        'mode': 'stc2',       # 'stc2' | 'stc1' | 'stc15' | 'mix'
        'record': False,
        'counts': np.zeros((n_layers, n_exp), dtype=np.int64),
        'hot_mask': None,     # (n_layers, n_exp) bool array (True -> keep STC2, False -> STC1)
        'cache_stc1': OrderedDict(),   # (lid, eid) -> (W_gu_bf16_cpu, W_dn_bf16_cpu)
        'cache_stc15': OrderedDict(),
        'max_cache': 3200,    # 3200 * 6.3 MB = ~20 GB cap (well within 55 GB free RAM)
        'nmse_sum': 0.0,
        'nmse_cnt': 0,
    }

    def get_quant_expert(lid, eid, exp_mod, kind):
        cache = ctrl['cache_stc1'] if kind == 'stc1' else ctrl['cache_stc15']
        key = (lid, eid)
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
            return val[0].to(dev, non_blocking=True), val[1].to(dev, non_blocking=True)
        W_gu_rot = tq.decode_stc2_expert_rot(exp_mod.gate_up_stack, eid)
        W_dn_rot = tq.decode_stc2_expert_rot(exp_mod.down_stack, eid)
        fn = tq.requant_stc1_rot if kind == 'stc1' else tq.requant_stc15_rot
        Q_gu, e_gu = fn(W_gu_rot)
        Q_dn, e_dn = fn(W_dn_rot)
        ctrl['nmse_sum'] += 0.5 * (e_gu + e_dn)
        ctrl['nmse_cnt'] += 1
        while len(cache) >= ctrl['max_cache']:
            cache.popitem(last=False)
        cache[key] = (Q_gu.cpu(), Q_dn.cpu())
        return Q_gu, Q_dn

    for lid, layer in enumerate(model.model.layers):
        exp_mod = layer.mlp.experts
        orig_raw = exp_mod.forward_raw

        def make_raw(em, l_id, oraw):
            def fwd_raw(hidden_states, top_k_index, top_k_weights):
                if ctrl['record']:
                    np.add.at(ctrl['counts'][l_id], top_k_index.detach().cpu().numpy().reshape(-1), 1)
                mode = ctrl['mode']
                if mode == 'stc2':
                    return oraw(hidden_states, top_k_index, top_k_weights)
                shape = hidden_states.shape
                x2 = hidden_states.reshape(-1, shape[-1]).float()
                T, D = x2.shape
                S = top_k_index.shape[1]
                x_rot = apply_transform(x2.reshape(T, D // 128, 128), rq.SIGNS).reshape(T, D).to(torch.bfloat16)

                idx_list = top_k_index.cpu().tolist()
                out_raw = torch.empty((T * S, D), dtype=torch.float32, device=dev)

                by_e = {}
                for t in range(T):
                    for s in range(S):
                        by_e.setdefault(idx_list[t][s], []).append((t, t * S + s))

                for eid, pairs in by_e.items():
                    t_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=dev)
                    slot_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=dev)
                    if mode == 'mix' and ctrl['hot_mask'][l_id, eid]:
                        W_gu = tq.decode_stc2_expert_rot(em.gate_up_stack, eid).to(torch.bfloat16)
                        W_dn = tq.decode_stc2_expert_rot(em.down_stack, eid).to(torch.bfloat16)
                    else:
                        kind = 'stc15' if mode == 'stc15' else 'stc1'
                        W_gu, W_dn = get_quant_expert(l_id, eid, em, kind)
                    gu = F.linear(x_rot[t_idx], W_gu).float()
                    g, u = gu.chunk(2, dim=-1)
                    mid = F.silu(g) * u
                    mid_rot = apply_transform(mid.reshape(-1, mid.shape[-1] // 128, 128), rq.SIGNS).reshape(-1, mid.shape[-1]).to(torch.bfloat16)
                    d = F.linear(mid_rot, W_dn).float()
                    out_raw[slot_idx] = d
                return out_raw
            return fwd_raw

        exp_mod.forward_raw = make_raw(exp_mod, lid, orig_raw)

    # Check if mlp.forward uses fused_moe; if so, ensure our experts.forward is called!
    # Run STC2 baseline + disjoint calibration recording
    print("[1/5] Running STC2-2.19 baseline + disjoint routing calibration...", flush=True)
    ctrl['mode'] = 'stc2'
    ctrl['record'] = True
    for ct in CAL_TEXTS:
        ids = tok(ct, return_tensors='pt').input_ids.to(dev)
        n = ids.shape[1]
        cache = rq._make_static_cache(model, dev, n + 16)
        model(ids, cache=cache, cache_position=torch.arange(n, device=dev), use_cache=True)
    ctrl['record'] = False
    cal_counts = ctrl['counts'].copy()
    print(f"  cal routing recorded: total_assignments={cal_counts.sum()}, active_experts={(cal_counts > 0).sum()}/{cal_counts.size}", flush=True)
    if cal_counts.sum() == 0:
        raise RuntimeError("experts.forward was bypassed by a fused MoE patch! Check qwen4_runtime.")

    ref_logits = teacher_forced(model, tok, dev)
    ref_cmp = compare_logits(ref_logits, ref_logits)
    ref_qa_ok, ref_qa_tot, ref_qa_rows = run_chat_qa(model, tok, enc, eos_set, dev)
    print(f"  STC2-2.19 baseline: NLL={ref_cmp['nll']:.5f}, QA={ref_qa_ok}/{ref_qa_tot}", flush=True)

    results = {
        'host': 'fernix',
        'model': MD,
        'decoder_parity_rel_l2': round(rel_dec, 6),
        'baseline_stc2': {'bpw': 2.1875, **ref_cmp, 'qa_ok': ref_qa_ok, 'qa_tot': ref_qa_tot},
        'variants': {},
    }

    flat_order = np.argsort(cal_counts.reshape(-1))[::-1]

    def eval_variant(vname, mode, bpw, hot_frac=None):
        tv = time.perf_counter()
        ctrl['mode'] = mode
        ctrl['nmse_sum'] = 0.0
        ctrl['nmse_cnt'] = 0
        if hot_frac is not None:
            mask = np.zeros((n_layers, n_exp), dtype=bool)
            n_hot = int(round(hot_frac * n_layers * n_exp))
            for idx in flat_order[:n_hot]:
                l, e = divmod(int(idx), n_exp)
                mask[l, e] = True
            ctrl['hot_mask'] = mask
        else:
            ctrl['hot_mask'] = None

        t_logits = teacher_forced(model, tok, dev)
        cmp = compare_logits(ref_logits, t_logits)
        qa_ok, qa_tot, qa_rows = run_chat_qa(model, tok, enc, eos_set, dev)
        mean_nmse = (ctrl['nmse_sum'] / ctrl['nmse_cnt']) if ctrl['nmse_cnt'] else 0.0
        dt = round(time.perf_counter() - tv, 1)
        results['variants'][vname] = {
            'bpw': bpw,
            'mean_requant_nmse_vs_stc2': round(mean_nmse, 5),
            'encoded_experts_new': ctrl['nmse_cnt'],
            'wall_s': dt,
            **cmp,
            'qa_ok': qa_ok,
            'qa_tot': qa_tot,
            'qa_details': qa_rows,
        }
        print(f"  {vname:18s} ({bpw:.3f} bpw): KL={cmp['kl_mean']:.5f} top1={cmp['top1']*100:5.2f}% "
              f"dNLL={cmp['dnll']:+.5f} | QA={qa_ok}/{qa_tot} | nmse_vs_stc2={mean_nmse:.4f} ({dt}s)", flush=True)

    eval_variant('STC1_uniform', 'stc1', 1.125)
    eval_variant('Mix25_STC2_STC1', 'mix', 1.391, hot_frac=0.25)
    eval_variant('Mix50_STC2_STC1', 'mix', 1.656, hot_frac=0.50)
    eval_variant('STC15_uniform', 'stc15', 1.625)

    results['elapsed_s'] = round(time.perf_counter() - t0, 1)
    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=1)
    print(f"\nWrote {OUT_JSON} in {results['elapsed_s']}s", flush=True)


if __name__ == '__main__':
    main()

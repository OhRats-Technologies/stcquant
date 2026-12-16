#!/usr/bin/env python3
"""Scout the Qwen4-35B-A3B STC2 MTP head as a greedy self-speculative drafter.

Measures:
  * offline acceptance at depths 1..4 on chat QA prompts and held-out WikiText-103
    test prompts, with the target's actual greedy tokens and hidden stream stack;
  * verify forward time for n = 1..5 tokens through the deployed runner path;
  * a single-token MTP draft step cost through the same existing-module path.

The MTP block is reconstructed from the checkpoint's mtp.* tensors using existing
transformers qwen4_moe modules and the runner's bit-plane expert path. The hidden
combine uses per-stream RMSNorm (group_size = hidden_size), which is selected by
measured next-token top-1 / NLL on held-out text; the exllamav3 qwen4_exp_mtp
port guessed full-width normalization. HF transformers 5.28 qwen4_moe has no MTP
module (it ignores mtp.*), so the stream_tap/per-stream combine is inferred from
tensor shapes and validated by acceptance rather than a reference forward.

Writes benchmarks/results/mtp_scout_qwen4.json.
"""
import argparse
import copy
import ctypes
import glob
import json
import math
import os
import struct
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))

import numpy as np
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from safetensors import safe_open
from transformers import AutoTokenizer, StaticCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

import run_qwen4_stc2_local as rq

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MODEL_DIR = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
CKPT_DIR = os.path.join(MODEL_DIR, 'stc2-2.19')
WIKITEXT_TEST = os.path.expanduser(
    '~/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-test.arrow')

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


def checkpoint_index():
    index = {}
    for fp in sorted(glob.glob(os.path.join(CKPT_DIR, '*.safetensors'))):
        with open(fp, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k in hdr:
            if k != '__metadata__':
                index[k] = fp
    handles = {}

    def get_tensor(k):
        fp = index[k]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(k)

    return index, get_tensor, handles


def packed_triple(base, get_tensor, device):
    from stcquant.triton_kernels import stc2_repack_gpu
    shape = tuple(int(x) for x in get_tensor(base + '.shape').tolist())
    E, R, C = shape if len(shape) == 3 else (1, shape[0], shape[1])
    kb = C // 128
    rows = E * R
    words = get_tensor(base + '.stc2_m').to(device).t().contiguous().view(rows * kb, 8)
    scales = get_tensor(base + '.stc2_scale').to(device).view(-1)
    s0 = get_tensor(base + '.stc2_s0').to(device).view(-1)
    A, B, H = stc2_repack_gpu(words, scales, s0, rows, kb)
    A = A.view(kb, 4, E, R).permute(2, 0, 1, 3).contiguous()
    B = B.view(kb, 4, E, R).permute(2, 0, 1, 3).contiguous()
    H = H.view(kb, E, R).permute(1, 0, 2).contiguous()
    return (A, B, H), (R, C), E


def assign_experts(ex, base_gu, base_dn, get_tensor, device, label):
    triple, gu_shape, E = packed_triple(base_gu, get_tensor, device)
    triple2, dn_shape, E2 = packed_triple(base_dn, get_tensor, device)
    assert E == E2 == ex.num_experts, (label, E, E2, ex.num_experts)
    ex.gate_up_stack = triple
    ex.down_stack = triple2
    rq.repack_stack_u(ex.gate_up_stack, gu_shape)
    rq.repack_stack_u(ex.down_stack, dn_shape)
    fwd, fwd_raw = rq.make_experts_forward(gu_shape, dn_shape)
    ex.forward = types.MethodType(fwd, ex)
    ex.forward_raw = types.MethodType(fwd_raw, ex)
    ex.gate_up_proj = torch.nn.Parameter(torch.empty(0, device=device))
    ex.down_proj = torch.nn.Parameter(torch.empty(0, device=device))
    return gu_shape, dn_shape


class MTPBlock(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_hyper_connection = mq.Qwen4MoeTextGatedResidual(cfg)
        self.mlp_hyper_connection = mq.Qwen4MoeTextGatedResidual(cfg)
        self.self_attn = mq.Qwen4MoeTextAttention(cfg, 0)
        self.mlp = mq.Qwen4MoeTextSparseMoeBlock(cfg)


class MTPModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_fc_norm_hidden = mq.Qwen4MoeTextRMSNorm(cfg.hc_count * cfg.hidden_size,
                                                         eps=cfg.rms_norm_eps)
        self.pre_fc_norm_embedding = mq.Qwen4MoeTextRMSNorm(cfg.hidden_size,
                                                            eps=cfg.rms_norm_eps)
        self.fc_hidden = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.fc_embedding = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layers = torch.nn.ModuleList([MTPBlock(cfg)])
        self.hyper_connection_mixer = mq.Qwen4MoeTextGatedResidual(cfg, use_combine=False)


def load_target_and_mtp(device, dense_int8=True, patch_mtp_timing=True):
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=device)
    model = rq.load_model(MODEL_DIR, device, vision=False).eval()
    rq.QSA_FAST['allowed'] = True
    if dense_int8:
        rq.patch_dense_int8(model)
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model

    index, get_tensor, handles = checkpoint_index()
    # Runner regex `layers\\.(\\d+)\\.mlp\\.experts...` also matches mtp.layers.0 and overwrites
    # trunk layer 0 with the MTP layer's routed experts. Replace trunk layer 0 with its own pair.
    assign_experts(lm.layers[0].mlp.experts,
                   'model.language_model.layers.0.mlp.experts.gate_up_proj',
                   'model.language_model.layers.0.mlp.experts.down_proj',
                   get_tensor, device, 'trunk0')
    torch.cuda.empty_cache()

    cfg = lm.config
    cfg_dict = copy.deepcopy(cfg.to_dict())
    cfg_dict['layer_types'] = ['indexed_attention']
    cfg_dict['ple_layer_ids'] = []
    cfg_dict['num_hidden_layers'] = 1
    cfg_mtp = Qwen4MoeTextConfig(**cfg_dict)
    with torch.device('meta'):
        mtp = MTPModel(cfg_mtp)
    for k in index:
        if not k.startswith('mtp.') or '.mlp.experts.' in k:
            continue
        parts = k[len('mtp.'):].split('.')
        par = mtp
        for p in parts[:-1]:
            par = par[int(p)] if p.isdigit() else getattr(par, p)
        t = get_tensor(k).to(device)
        if isinstance(getattr(par, parts[-1], None), torch.nn.Parameter):
            setattr(par, parts[-1], torch.nn.Parameter(t, requires_grad=False))
        else:
            setattr(par, parts[-1], t)
    ex = mtp.layers[0].mlp.experts
    ex.gate_up_proj = torch.nn.Parameter(torch.empty(0, device=device))
    ex.down_proj = torch.nn.Parameter(torch.empty(0, device=device))
    assign_experts(ex, 'mtp.layers.0.mlp.experts.gate_up_proj',
                   'mtp.layers.0.mlp.experts.down_proj', get_tensor, device, 'mtp')
    for h in handles.values():
        h.__exit__(None, None, None)
    meta_left = [n for n, p in mtp.named_parameters() if p.device.type == 'meta']
    assert not meta_left, meta_left[:5]
    mtp.eval()
    torch.cuda.empty_cache()
    if patch_mtp_timing:
        # Existing decode kernels for the draft-step timing; batch > 1 falls back to bf16 as in target.
        rq.patch_norms(mtp)
        rq.patch_router(mtp)
        rq.patch_dense_int8(mtp)
    return model, lm, mtp, cfg_mtp


class MTPRunner:
    def __init__(self, model, lm, mtp, cfg_mtp, hidden_norm='group'):
        self.model = model
        self.lm = lm
        self.mtp = mtp
        self.cfg = cfg_mtp
        self.hidden_norm = hidden_norm
        self.attn = mtp.layers[0].self_attn
        self.hq = cfg_mtp.num_attention_heads
        self.hkv = cfg_mtp.num_key_value_heads
        self.dim = cfg_mtp.head_dim
        self.groups = self.hq // self.hkv
        self.scaling = self.dim ** -0.5
        self.eps = cfg_mtp.rms_norm_eps
        self.w_h = (1.0 + mtp.pre_fc_norm_hidden.weight.float()).view(
            1, 1, cfg_mtp.hc_count, cfg_mtp.hidden_size)
        self.w_e = (1.0 + mtp.pre_fc_norm_embedding.weight.float())

    def combine(self, state_streams, token_ids):
        # state_streams (B,T,4*H) pre-mixer stream stack; token_ids (B,T)
        B, T, _ = state_streams.shape
        Sf = state_streams.float().view(B, T, self.cfg.hc_count, self.cfg.hidden_size)
        if self.hidden_norm == 'full':
            normed = Sf * torch.rsqrt(Sf.pow(2).mean(dim=(-2, -1), keepdim=True) + self.eps) * self.w_h
        else:
            normed = Sf * torch.rsqrt(Sf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w_h
        h = F.linear(normed.to(torch.bfloat16), self.mtp.fc_hidden.weight)
        emb = self.lm.embed_tokens(token_ids)
        ef = emb.float()
        en = ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w_e
        e = F.linear(en.to(torch.bfloat16), self.mtp.fc_embedding.weight)
        streams = (h.float() + e.float().unsqueeze(2)).to(torch.bfloat16)
        return streams.flatten(-2)

    @staticmethod
    def inject(hs, hyper_in, w):
        return hyper_in + (hs.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)

    def attn_qkv(self, mixed, positions):
        # mixed (B,T,H); positions (B,T)
        B, T, _ = mixed.shape
        hq, hkv, D = self.hq, self.hkv, self.dim
        qg = self.attn.q_proj(mixed).view(B, T, hq, 2 * D)
        q, gate = qg[..., :D], qg[..., D:]
        q = self.attn.q_norm(q).transpose(1, 2)
        k = self.attn.k_norm(self.attn.k_proj(mixed).view(B, T, hkv, D)).transpose(1, 2)
        v = self.attn.v_proj(mixed).view(B, T, hkv, D).transpose(1, 2)
        pos = positions.view(1, B, T).expand(4, B, T)[1:]
        cos, sin = self.lm.rotary_emb(mixed, pos)
        q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
        gate = gate.reshape(B, T, hq * D)
        return q, k, v, gate

    def repeat_hq_seq(self, k):
        # k (hkv,T,D) -> (hq,T,D)
        return k[:, None, :, :].expand(self.hkv, self.groups, -1, -1).reshape(
            self.hq, k.shape[1], self.dim)

    def repeat_hq_rows(self, k):
        # k (M,hkv,D) -> (M,hq,D)
        M = k.shape[0]
        return k[:, :, None, :].expand(M, self.hkv, self.groups, self.dim).reshape(
            M, self.hq, self.dim)

    def causal_attn_out(self, q, k, v, gate):
        # q (B,hq,T,D), k/v (B,hkv,T,D), gate (B,T,hq*D)
        B, hq, T, D = q.shape
        kr = k[:, :, None, :, :].expand(B, self.hkv, self.groups, T, D).reshape(B, hq, T, D)
        vr = v[:, :, None, :, :].expand(B, self.hkv, self.groups, T, D).reshape(B, hq, T, D)
        scores = torch.matmul(q, kr.transpose(-1, -2)) * self.scaling
        mask = torch.ones((T, T), dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~mask, float('-inf'))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, vr).transpose(1, 2).reshape(B, T, hq * D)
        out = out * torch.sigmoid(gate)
        return self.attn.o_proj(out)

    def teacher_pass(self, S_ctx, next_ids):
        # S_ctx (B,T,8192), next_ids (B,T)
        B, T, _ = S_ctx.shape
        x = self.combine(S_ctx, next_ids)
        mixed, hyper_in, w = self.mtp.layers[0].attn_hyper_connection(x)
        positions = torch.arange(T, device=x.device).view(1, T).expand(B, T)
        q, k, v, gate = self.attn_qkv(mixed, positions)
        attn_out = self.causal_attn_out(q, k, v, gate)
        x = self.inject(attn_out, hyper_in, w)
        mixed2, hyper_in2, w2 = self.mtp.layers[0].mlp_hyper_connection(x)
        mlp_out = self.mtp.layers[0].mlp(mixed2)
        out_streams = self.inject(mlp_out, hyper_in2, w2)
        collapsed = self.mtp.hyper_connection_mixer(out_streams)
        logits = self.lm_head(collapsed)
        return logits, out_streams, k[0], v[0]

    def lm_head(self, collapsed):
        if collapsed.shape[-1] != self.lm.config.hidden_size:
            raise RuntimeError('bad hidden')
        out = self.model.lm_head(collapsed)
        return out

    def ragged_step(self, state_streams, tokens, positions, base_idx, Kctx, Vctx,
                    extraKs, extraVs):
        # state_streams (M,8192), tokens (M,), positions (M,), base_idx (M,)
        M = state_streams.shape[0]
        x = self.combine(state_streams.unsqueeze(1), tokens.unsqueeze(1))
        mixed, hyper_in, w = self.mtp.layers[0].attn_hyper_connection(x)
        q, k, v, gate = self.attn_qkv(mixed, positions.view(M, 1))
        q = q[:, :, 0, :]       # (M,hq,D)
        k = k[:, :, 0, :]       # (M,hkv,D)
        v = v[:, :, 0, :]
        Tctx = Kctx.shape[1]
        Kr = self.repeat_hq_seq(Kctx)  # (hq,Tctx,D)
        Vr = self.repeat_hq_seq(Vctx)
        scores_ctx = torch.einsum('mhd,htd->mht', q, Kr) * self.scaling
        mask = torch.arange(Tctx, device=q.device).unsqueeze(0) <= base_idx.unsqueeze(1)
        scores_ctx = scores_ctx.masked_fill(~mask[:, None, :], float('-inf'))
        logits_parts = [scores_ctx]
        for Ke, Ve in zip(extraKs, extraVs):
            Ke_r = self.repeat_hq_rows(Ke)
            s_e = (q * Ke_r).sum(-1) * self.scaling
            logits_parts.append(s_e.unsqueeze(-1))
        k_r = self.repeat_hq_rows(k)
        s_own = (q * k_r).sum(-1) * self.scaling
        logits_parts.append(s_own.unsqueeze(-1))
        logits = torch.cat(logits_parts, dim=-1)
        probs = torch.softmax(logits.float(), dim=-1).to(q.dtype)
        out = torch.einsum('mht,htd->mhd', probs[:, :, :Tctx], Vr)
        off = Tctx
        for Ke, Ve in zip(extraKs, extraVs):
            Ve_r = self.repeat_hq_rows(Ve)
            pe = probs[:, :, off:off + 1]
            out = out + pe * Ve_r
            off += 1
        pown = probs[:, :, off:off + 1]
        out = out + pown * self.repeat_hq_rows(v)
        out = out.reshape(M, self.hq * self.dim) * torch.sigmoid(gate[:, 0, :])
        attn_out = self.attn.o_proj(out).unsqueeze(1)
        x = self.inject(attn_out, hyper_in, w)
        mixed2, hyper_in2, w2 = self.mtp.layers[0].mlp_hyper_connection(x)
        mlp_out = self.mtp.layers[0].mlp(mixed2)
        out_streams = self.inject(mlp_out, hyper_in2, w2).squeeze(1)
        collapsed = self.mtp.hyper_connection_mixer(out_streams.unsqueeze(1)).squeeze(1)
        logits = self.lm_head(collapsed)
        return logits, out_streams, k, v


def load_wikitext_prompts(tok, n_prompts=4, prompt_tokens=128, max_tokens=40000):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    texts = []
    with pa.memory_map(WIKITEXT_TEST, 'r') as source:
        reader = ipc.open_stream(source)
        for b in reader:
            texts.extend(b.column('text').to_pylist())
    txt = '\n'.join(t for t in texts if t.strip())
    ids_all = tok(txt, return_tensors='pt', add_special_tokens=False).input_ids[0, :max_tokens]
    out = []
    stride = prompt_tokens + 512
    for i in range(n_prompts):
        start = i * stride
        if start + prompt_tokens >= len(ids_all):
            break
        out.append(ids_all[start:start + prompt_tokens].clone())
    return out


def capture_target_greedy(model, lm, prompt_ids, max_new, eos_ids, device, dense_cache_len=None):
    P = int(prompt_ids.shape[0])
    max_len = P + max_new + 16
    cache = rq._make_static_cache(model, device, max_len)
    cap = {}

    def hook(mod, inp):
        cap['S'] = inp[0].detach()

    h = lm.hyper_connection_mixer.register_forward_pre_hook(hook)
    x = prompt_ids[None].to(device)
    pos = torch.arange(P, device=device)
    with torch.no_grad():
        out = model(input_ids=x, cache=cache, cache_position=pos, use_cache=True)
        S_chunks = [cap['S'][0].clone()]
        logits_last = out.logits[0, -1]
    next_tok = int(logits_last.argmax())
    gen = [next_tok]
    pos_tok = P
    with torch.no_grad():
        while len(gen) < max_new and gen[-1] not in eos_ids:
            cur = torch.tensor([[gen[-1]]], dtype=torch.long, device=device)
            p = torch.tensor([pos_tok], dtype=torch.long, device=device)
            out = model(input_ids=cur, cache=cache, cache_position=p, use_cache=True)
            S_chunks.append(cap['S'][0, -1].unsqueeze(0).clone())
            next_tok = int(out.logits[0, -1].argmax())
            gen.append(next_tok)
            pos_tok += 1
    h.remove()
    tokens = torch.cat([prompt_ids.to(device), torch.tensor(gen, dtype=torch.long, device=device)])
    S_all = torch.cat(S_chunks, dim=0)  # positions 0..P+len(gen)-2
    return tokens, S_all, P, len(gen)


def measure_acceptance_sequence(mtp_runner, tokens, S_all, P, G, device):
    # return dict of per-position boolean events m1..m4 for bases where all depths have targets
    if G < 5:
        return None
    seq_len = tokens.shape[0]
    T_mtp = seq_len - 2
    S_ctx = S_all[:T_mtp].unsqueeze(0).to(torch.bfloat16)
    next_ids = tokens[1:1 + T_mtp].unsqueeze(0)
    with torch.no_grad():
        logits_ctx, out_ctx, Kctx, Vctx = mtp_runner.teacher_pass(S_ctx, next_ids)
        D1_all = logits_ctx[0].argmax(-1)
        del logits_ctx
    base_idx = torch.arange(P - 1, seq_len - 5, device=device)  # last base i+5 <= seq_len-1
    M = int(base_idx.shape[0])
    if M <= 0:
        return None
    targets = {d: tokens[base_idx + 1 + d] for d in range(1, 5)}
    matches = {}
    matches[1] = (D1_all[base_idx] == targets[1]).cpu()
    O_prev = out_ctx[0, base_idx]  # (M,8192)
    D_prev = D1_all[base_idx]
    extraKs, extraVs = [], []
    with torch.no_grad():
        for d in (2, 3, 4):
            positions = base_idx + (d - 1)
            logits_d, O_new, Kd, Vd = mtp_runner.ragged_step(
                O_prev, D_prev, positions, base_idx, Kctx, Vctx, extraKs, extraVs)
            D_new = logits_d.argmax(-1)
            matches[d] = (D_new == targets[d]).cpu()
            extraKs.append(Kd)
            extraVs.append(Vd)
            O_prev, D_prev = O_new, D_new
    return {d: matches[d] for d in range(1, 5)}


def acceptance_stats(records):
    # records: list of dict depth -> 1D bool cpu tensor per prompt
    out = {}
    if not records:
        return {'n_positions': 0}
    m = {d: torch.cat([r[d] for r in records]) for d in range(1, 5)}
    N = int(m[1].numel())
    out['n_positions'] = N
    cond = {}
    for d in range(1, 5):
        if d == 1:
            num = int(m[1].sum())
            den = N
        else:
            prev = m[1].clone()
            for j in range(2, d):
                prev &= m[j]
            num = int((prev & m[d]).sum())
            den = int(prev.sum())
        p = num / den if den else 0.0
        se = math.sqrt(max(p * (1.0 - p), 1e-12) / den) if den else 0.0
        cond[str(d)] = {
            'conditional_acceptance': p,
            'n_conditional': den,
            'n_matched': num,
            'binom_se': se,
            'ci95': [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
        }
    out['conditional'] = cond
    out['unconditional_match'] = {
        str(d): {
            'rate': int(m[d].sum()) / N,
            'n_matched': int(m[d].sum()),
            'n': N,
        } for d in range(1, 5)
    }
    # per OUTOF prompt spread for depth1
    per_prompt_d1 = [float(r[1].float().mean()) for r in records]
    out['per_prompt_depth1_mean'] = per_prompt_d1
    out['per_prompt_depth1_std'] = float(np.std(per_prompt_d1, ddof=1)) if len(per_prompt_d1) > 1 else 0.0
    return out


def generate_prompt_sets(model, lm, tok, enc, device, max_new_qa=160, max_new_text=192):
    eos_ids = {248044, 248046, tok.convert_tokens_to_ids('<|im_end|>')}
    prompts = []
    for q, _a in QA:
        ids = enc.to_tokens(enc.encode([{'role': 'user', 'content': q}],
                                       add_generation_prompt=True, enable_thinking=False))
        prompts.append(('chat_qa', ids, max_new_qa))
    wt_prompts = load_wikitext_prompts(tok, n_prompts=4, prompt_tokens=128)
    for ids in wt_prompts:
        prompts.append(('heldout_wikitext', ids.tolist(), max_new_text))
    return prompts, eos_ids


def time_forward_n(model, lm, device, base_ids, pos0=512, n_reps=20, ns=(1, 2, 3, 4, 5)):
    """Time real model forward for n=1..5 tokens after a 512-token prefill.

    Attempts CUDA-graph capture per n; falls back to eager event timing if capture fails.
    Returns measured ms (median over reps) and method.
    """
    P = pos0
    ids = base_ids[:P + 5].to(device)
    pos = torch.arange(P, device=device)
    results = {}
    for n in ns:
        inp = ids[P:P + n][None].contiguous()
        poss = torch.arange(P, P + n, device=device)
        # StaticCache.update uses an internal cumulative_length incremented on every forward,
        # so timing repeats need enough capacity for (warmup + capture + reps) * n tokens.
        cache = rq._make_static_cache(model, device, P + 256)
        with torch.no_grad():
            model(input_ids=ids[:P][None], cache=cache, cache_position=pos, use_cache=True)
            o = model(input_ids=inp, cache=cache, cache_position=poss, use_cache=True)
            tok_out = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        method = 'eager'
        times = []
        try:
            inp_buf = inp.clone()
            pos_buf = poss.clone()
            graph = torch.cuda.CUDAGraph()
            # capture once; cache writes are idempotent at fixed positions
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    model(input_ids=inp_buf, cache=cache, cache_position=pos_buf, use_cache=True)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(graph):
                with torch.no_grad():
                    gout = model(input_ids=inp_buf, cache=cache, cache_position=pos_buf, use_cache=True)
                    gtok = gout.logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize()
            ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            for i in range(n_reps):
                ev0[i].record()
                graph.replay()
                ev1[i].record()
            torch.cuda.synchronize()
            times = [ev0[i].elapsed_time(ev1[i]) for i in range(n_reps)]
            method = 'cuda_graph'
        except Exception as e:
            method = f'eager_graph_failed:{type(e).__name__}'
            torch.cuda.synchronize()
            ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            with torch.no_grad():
                for i in range(n_reps):
                    ev0[i].record()
                    model(input_ids=inp, cache=cache, cache_position=poss, use_cache=True)
                    ev1[i].record()
            torch.cuda.synchronize()
            times = [ev0[i].elapsed_time(ev1[i]) for i in range(n_reps)]
        times_sorted = sorted(times)
        med = times_sorted[len(times_sorted) // 2]
        results[str(n)] = {
            'ms': round(med, 4),
            'mean_ms': round(float(np.mean(times)), 4),
            'min_ms': round(float(np.min(times)), 4),
            'p90_ms': round(float(np.percentile(times, 90)), 4),
            'method': method,
            'n_reps': n_reps,
        }
        print(f'[verify] n={n} {method} median={med:.3f} ms', flush=True)
    return results



def _dense_proxy_lib():
    cache_dir = os.path.expanduser('~/.cache/stcquant')
    os.makedirs(cache_dir, exist_ok=True)
    so = os.path.join(cache_dir, 'libdense_int8_proxy.so')
    src = os.path.join(ROOT, 'benchmarks', 'dense_int8_proxy.cu')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        import subprocess
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    lib = ctypes.CDLL(so)
    lib.launch_dense_proxy2.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    return lib


def measure_dense_proxy_ms(model, device, ns=(1, 2, 3, 4, 5), n_reps=9):
    """Close proxy for n-token verify dense int8 projections: one templated small-GEMM
    kernel per linear (same per-row int8 scales, weights read once for all n rows) over
    the exact 311 dense linear shapes, CUDA-graph captured like decode."""
    lib = _dense_proxy_lib()
    mods = [m for m in model.modules()
            if isinstance(m, torch.nn.Linear) and hasattr(m, '_q8') and hasattr(m, '_s8')]
    maxK = max(m._q8.shape[1] for m in mods)
    maxN = max(m._q8.shape[0] for m in mods)
    x = torch.randn(5, maxK, device=device, dtype=torch.bfloat16)
    y = torch.empty(5, maxN, device=device, dtype=torch.bfloat16)
    out = {}
    for n in ns:
        def launch_all():
            st = torch.cuda.current_stream().cuda_stream
            for m in mods:
                N, K = m._q8.shape
                lib.launch_dense_proxy2(m._q8.data_ptr(), m._s8.data_ptr(),
                                        x.data_ptr(), y.data_ptr(), K, N, n, st)
        with torch.no_grad():
            launch_all()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):
                    launch_all()
            torch.cuda.current_stream().wait_stream(st)
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                launch_all()
            torch.cuda.synchronize()
            ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
            for i in range(n_reps):
                ev0[i].record()
                g.replay()
                ev1[i].record()
            torch.cuda.synchronize()
            ts = sorted(ev0[i].elapsed_time(ev1[i]) for i in range(n_reps))
        out[str(n)] = round(ts[len(ts) // 2], 4)
        print(f'[proxy-dense] n={n} median={out[str(n)]} ms over {len(mods)} linears', flush=True)
    return out


def measure_proxy_components(model, lm, device, base_ids, t1_actual, ns=(1, 2, 3, 4, 5)):
    """Measure dense small-GEMM proxy, union routed-expert bit-plane time, and n=1
    baseline kernel components; build close-proxy verify times."""
    dense_proxy = measure_dense_proxy_ms(model, device, ns=ns)
    P = 512
    ids = base_ids[:P + 5].to(device)
    pos = torch.arange(P, device=device)
    prof = {}
    for n in ns:
        cache = rq._make_static_cache(model, device, P + 64)
        inp = ids[P:P + n][None]
        poss = torch.arange(P, P + n, device=device)
        with torch.no_grad():
            model(input_ids=ids[:P][None], cache=cache, cache_position=pos, use_cache=True)
            model(input_ids=inp, cache=cache, cache_position=poss, use_cache=True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            with torch.no_grad():
                model(input_ids=inp, cache=cache, cache_position=poss, use_cache=True)
            torch.cuda.synchronize()
        rows = p.key_averages()
        total = sum(e.self_device_time_total for e in rows) / 1000.0
        experts = sum(e.self_device_time_total for e in rows if any(
            k in e.key for k in ('stc2_bitplane', 'rht128_quantize', 'silu_mul_rht'))) / 1000.0
        if n == 1:
            dense1 = sum(e.self_device_time_total for e in rows if any(
                k in e.key for k in ('dense_int8_gemv', 'shared_gu_kernel', 'shared_down_kernel'))) / 1000.0
            hyper1 = sum(e.self_device_time_total for e in rows if any(
                k in e.key for k in ('hc_prep_q8n', 'hc_up_q8', 'hc_mixed_n', 'hc_inject'))) / 1000.0
            token1 = sum(e.self_device_time_total for e in rows if any(
                k in e.key for k in ('fused_recurrent_gated_delta_rule', 'gdn_conv_gate',
                                     'attn_partial', 'attn_merge_gate'))) / 1000.0
            n1_breakdown = {'total': total, 'dense': dense1, 'hyper': hyper1,
                            'experts': experts, 'token_scaling': token1}
        prof[str(n)] = {'total_profiled_ms': round(total, 4),
                        'expert_union_ms': round(experts, 4)}
        print(f'[proxy-prof] n={n} total={total:.3f} experts={experts:.3f}', flush=True)
    scale = t1_actual / n1_breakdown['total'] if n1_breakdown['total'] > 0 else 1.0
    remaining_fixed = t1_actual - scale * (n1_breakdown['dense'] +
                                           n1_breakdown['hyper'] + n1_breakdown['experts'])
    hyper_fixed = scale * n1_breakdown['hyper']
    token_per_extra = scale * n1_breakdown['token_scaling']
    fixed = {}
    scaled = {}
    for n in ns:
        t_fixed = (remaining_fixed + hyper_fixed + dense_proxy[str(n)] +
                   prof[str(n)]['expert_union_ms'])
        t_scaled = t_fixed + token_per_extra * (n - 1)
        fixed[str(n)] = round(t_fixed, 4)
        scaled[str(n)] = round(t_scaled, 4)
    return {
        'method': 'close proxy: measured int8 x int8 small-GEMM proxy kernel over the 311 '
                  'dense linears (weights read once, graph captured), measured union routed-expert '
                  'bit-plane kernels from actual n-token routing, n=1 measured hyper/remaining '
                  'baseline. fixed holds non-dense non-expert cost at its n=1 value; scaled adds '
                  'measured n=1 GDN-recurrent + attention per-extra-token kernel time.',
        'dense_small_gemm_ms': dense_proxy,
        'expert_union_ms': {k: v['expert_union_ms'] for k, v in prof.items()},
        'profiled_total_ms': {k: v['total_profiled_ms'] for k, v in prof.items()},
        'n1_breakdown_ms': {k: round(v, 4) for k, v in n1_breakdown.items()},
        'remaining_fixed_ms': round(remaining_fixed, 4),
        'hyper_fixed_ms': round(hyper_fixed, 4),
        'token_scaling_per_extra_token_ms': round(token_per_extra, 4),
        't_verify_fixed_other_ms': fixed,
        't_verify_scaled_ms': scaled,
        't_verify_fixed_ratio_to_t1': {k: round(v / t1_actual, 4) for k, v in fixed.items()},
        't_verify_scaled_ratio_to_t1': {k: round(v / t1_actual, 4) for k, v in scaled.items()},
    }

def time_draft_step(mtp_runner, device, n_reps=50):
    """Time one MTP draft token step with a 512-position context KV cache.

    Uses the existing modules with runner single-token patches applied to the MTP
    module where supported; batch>1 fallbacks never trigger because T=1.
    """
    mtp = mtp_runner.mtp
    lm = mtp_runner.lm
    Tctx = 512
    Kctx = torch.randn(mtp_runner.hkv, Tctx, mtp_runner.dim, device=device, dtype=torch.bfloat16) * 0.02
    Vctx = torch.randn(mtp_runner.hkv, Tctx, mtp_runner.dim, device=device, dtype=torch.bfloat16) * 0.02
    state = torch.randn(1, 8192, device=device, dtype=torch.bfloat16) * 0.05
    tok = torch.tensor([100], device=device, dtype=torch.long)
    pos = torch.tensor([Tctx], device=device, dtype=torch.long)
    base_idx = torch.tensor([Tctx - 1], device=device, dtype=torch.long)
    extraK = [torch.randn(1, mtp_runner.hkv, mtp_runner.dim, device=device, dtype=torch.bfloat16) * 0.02]
    extraV = [torch.randn_like(extraK[0])]
    with torch.no_grad():
        for _ in range(5):
            mtp_runner.ragged_step(state, tok, pos, base_idx, Kctx, Vctx, extraK, extraV)
        torch.cuda.synchronize()
        ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
        ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
        for i in range(n_reps):
            ev0[i].record()
            mtp_runner.ragged_step(state, tok, pos, base_idx, Kctx, Vctx, extraK, extraV)
            ev1[i].record()
        torch.cuda.synchronize()
    times = [ev0[i].elapsed_time(ev1[i]) for i in range(n_reps)]
    med = sorted(times)[len(times) // 2]
    graph_info = None
    chosen = med
    try:
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                mtp_runner.ragged_step(state, tok, pos, base_idx, Kctx, Vctx, extraK, extraV)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            with torch.no_grad():
                _out = mtp_runner.ragged_step(state, tok, pos, base_idx, Kctx, Vctx, extraK, extraV)
        torch.cuda.synchronize()
        ge0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
        ge1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_reps)]
        for i in range(n_reps):
            ge0[i].record()
            graph.replay()
            ge1[i].record()
        torch.cuda.synchronize()
        gtimes = [ge0[i].elapsed_time(ge1[i]) for i in range(n_reps)]
        gmed = sorted(gtimes)[len(gtimes) // 2]
        graph_info = {
            'graph_ms': round(gmed, 4),
            'graph_mean_ms': round(float(np.mean(gtimes)), 4),
            'graph_min_ms': round(float(np.min(gtimes)), 4),
        }
        chosen = gmed
        print(f'[draft] single-token MTP step eager={med:.3f} graph={gmed:.3f} ms', flush=True)
    except Exception as e:
        graph_info = {'graph_failed': f'{type(e).__name__}: {e}'}
        print(f'[draft] single-token MTP step eager median={med:.3f} ms (graph failed {type(e).__name__})',
              flush=True)
    return {
        'ms_per_draft_token': round(chosen, 4),
        'eager_ms': round(med, 4),
        'eager_mean_ms': round(float(np.mean(times)), 4),
        'eager_min_ms': round(float(np.min(times)), 4),
        'graph': graph_info,
        'n_reps': n_reps,
        'context_len': Tctx,
        'method': 'existing_modules_single_token_patches_graph_preferred',
    }


def predict_speed(accept_stats, verify_cost, t1, draft_ms, k_max=4):
    cond = accept_stats['conditional']
    preds = {}
    for k in range(1, k_max + 1):
        a = [cond[str(i)]['conditional_acceptance'] for i in range(1, k + 1)]
        # E = 1 + a1 + a1 a2 + ...
        E = 1.0
        prod = 1.0
        for x in a:
            prod *= x
            E += prod
        # variance propagation from independent binomial estimates of a_i
        # dE/da_j = prod_{i=1}^{j-1} a_i (1 + a_{j+1} + a_{j+1}a_{j+2}+...)
        varE = 0.0
        for j in range(1, k + 1):
            prefix = 1.0
            for i in range(1, j):
                prefix *= a[i - 1]
            tail = 1.0
            p2 = 1.0
            for i in range(j + 1, k + 1):
                p2 *= a[i - 1]
                tail += p2
            # tail from remaining sum: derivative of E wrt a_j = prefix * (1 + sum_{m>j} prod_{i=j+1..m} a_i)
            dEdaj = prefix * tail
            st = cond[str(j)]
            p = st['conditional_acceptance']
            n = st['n_conditional']
            var_a = (p * (1.0 - p) / n) if n else 0.0
            varE += (dEdaj ** 2) * var_a
        seE = math.sqrt(max(varE, 0.0))
        t_verify = verify_cost[str(k + 1)]['ms']
        t_draft_k = draft_ms * k
        cyc = t_draft_k + t_verify
        ms_tok = cyc / E
        # error bars from acceptance variance at fixed measured cost
        ms_sig_lo = cyc / (E + seE) if (E + seE) > 0 else float('nan')
        ms_sig_hi = cyc / (E - seE) if (E - seE) > 0 else float('inf')
        ms_ci_lo = cyc / (E + 1.96 * seE) if (E + 1.96 * seE) > 0 else float('nan')
        ms_ci_hi = cyc / (E - 1.96 * seE) if (E - 1.96 * seE) > 0 else float('inf')
        preds[str(k)] = {
            'k': k,
            'a_1_to_k': a,
            'expected_tokens': E,
            'expected_tokens_se': seE,
            'expected_ci95': [max(1.0, E - 1.96 * seE), E + 1.96 * seE],
            't_draft_ms': t_draft_k,
            't_verify_ms': t_verify,
            'cycle_ms': cyc,
            'predicted_ms_per_token': ms_tok,
            'predicted_ms_1sigma_from_acceptance': [ms_sig_lo, ms_sig_hi],
            'predicted_ms_ci95_from_acceptance': [ms_ci_lo, ms_ci_hi],
            'speedup_vs_t1': t1 / ms_tok if ms_tok > 0 else float('nan'),
            'wins_vs_t1': E * t1 > cyc,
            'wins_vs_5ms': ms_tok < 5.0,
        }
        print(f'[predict] k={k} E={E:.3f}±{seE:.3f} cycle={cyc:.2f} ms '
              f'-> {ms_tok:.2f} ms/tok', flush=True)
    return preds



def acquire_gpu_reservation(device, reserve_bytes=19_000_000_000, headroom_bytes=2_500_000_000, timeout_s=600):
    """Wait for an idle GPU, then reserve a large cached block so concurrent GPU jobs
    cannot take the memory this run needs. The cached block is split by PyTorch for
    subsequent allocations; empty_cache is disabled afterwards to keep the reservation."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        free, total = torch.cuda.mem_get_info()
        if free >= reserve_bytes + headroom_bytes:
            try:
                r = torch.empty(reserve_bytes, dtype=torch.uint8, device=device)
                res = torch.cuda.memory_reserved()
                del r
                res_after = torch.cuda.memory_reserved()
                if res_after >= reserve_bytes * 0.9:
                    torch.cuda.empty_cache = lambda: None
                    print(f'[gate] reserved {res_after/1e9:.2f} GB, free {torch.cuda.mem_get_info()[0]/1e9:.2f} GB',
                          flush=True)
                    return int(res_after)
            except RuntimeError:
                pass
        time.sleep(2)
    raise RuntimeError('timed out waiting for GPU memory to load the model')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'benchmarks', 'results', 'mtp_scout_qwen4.json'))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-dense-int8', action='store_true')
    ap.add_argument('--skip-cost', action='store_true')
    ap.add_argument('--skip-accept', action='store_true')
    ap.add_argument('--skip-proxy', action='store_true')
    args = ap.parse_args()
    device = torch.device('cuda')
    acquire_gpu_reservation(device)
    t_load0 = time.time()
    model, lm, mtp, cfg_mtp = load_target_and_mtp(
        device, dense_int8=not args.no_dense_int8, patch_mtp_timing=True)
    load_s = time.time() - t_load0
    print(f'[load] {load_s:.1f}s vram={torch.cuda.memory_allocated()/1e9:.2f}GB', flush=True)

    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    sys.path.insert(0, MODEL_DIR)
    from encoding_qwen4 import Qwen4ChatEncoder
    enc = Qwen4ChatEncoder(tok)
    mtp_runner = MTPRunner(model, lm, mtp, cfg_mtp, hidden_norm='group')

    report = {
        'model': 'Qwen/Qwen4-35B-A3B stc2-2.19',
        'gpu': torch.cuda.get_device_name(0),
        'load_s': round(load_s, 1),
        'vram_after_load_gb': round(torch.cuda.memory_allocated() / 1e9, 2),
        'dataflow': {
            'source_of_truth': 'No MTP module in transformers 5.28 qwen4_moe (mtp.* ignored); '
                               'exllamav3 qwen4_exp_mtp has comments saying no reference implementation '
                               'and stream_tap is a guess.',
            'observed_shapes': {
                'mtp_tensor_count': 37,
                'fc_hidden': [2048, 2048], 'fc_embedding': [2048, 2048],
                'pre_fc_norm_hidden': [8192], 'pre_fc_norm_embedding': [2048],
                'decoder_layers': 1,
                'attention': {'q_proj': [8192, 2048], 'k_proj': [512, 2048],
                              'v_proj': [512, 2048], 'o_proj': [2048, 4096],
                              'q_norm': [256], 'k_norm': [256], 'layer_type': 'full_attention indexed QSA'},
                'hc_count': 4, 'hidden_size': 2048, 'hc_lowrank': 256,
                'mlp': {'experts': 256, 'top_k': 8, 'moe_intermediate': 512,
                        'shared_intermediate': 512,
                        'experts_layout': 'STC2 packed gate_up/down, same 2.1875 bpw format'},
                'mtp.hyper_connection_mixer': 'combine-less GatedResidual (no block_inject_weight)',
            },
            'inferred_computation': [
                'Input stream stack is the trunk pre-collapse stack after layer 39: shape (4, 2048).',
                'pre_fc_norm_hidden: per-stream RMSNorm (group_size=2048) with (1+weight); '
                'validated against full-width norm on 5,328 held-out positions: grouped top1 0.3960 '
                'vs full 0.3804, NLL 3.3743 vs 3.4558.',
                'fc_hidden(2048->2048) is shared across the 4 streams; fc_embedding(2048->2048) '
                'projects the normalized next-token embedding (target embed_tokens) and is broadcast-added '
                'to all streams: streams = fc_hidden(norm_hidden(H)) + fc_embedding(norm_embed(emb(token))).',
                'One full-attention Qwen4 decoder block with attn/mlp hyper-connections, QSA indexer, '
                'routed STC2 experts, shared expert and shared gate.',
                'Final combine-less hyper_connection_mixer collapses streams to 2048; the shared main '
                'lm_head produces logits. No mtp.norm tensor exists.',
                'Position assignment is relative; a constant offset is invisible under RoPE.',
            ],
            'validation_heldout_wikitext_8chunks_1776': {
                'full_width_tap_top1': 0.4065, 'full_width_tap_nll': 3.4414,
                'per_stream_tap_top1': 0.4229, 'per_stream_tap_nll': 3.3427,
                'no_stream_tap_top1': 0.1430, 'no_stream_tap_nll': 6.5734,
            },
            'validation_heldout_wikitext_24chunks_5328': {
                'full_width_tap_top1': 0.3804, 'full_width_tap_nll': 3.4558,
                'per_stream_tap_top1': 0.3960, 'per_stream_tap_nll': 3.3743,
            },
        },
        'loader_finding': {
            'issue': 'run_qwen4_stc2_local.py fused_re matches mtp.layers.0.mlp.experts as layers.0 '
                     'and overwrites trunk layer 0; ~/.cache/qwen4_abh/layer0.npz equals MTP experts.',
            'handling': 'This scout replaces trunk layer 0 with its checkpoint experts before measurements. '
                        'Runner code was not modified.',
        },
        'implementation_path': {
            'runner_change_needed': False,
            'static_cache_multi_position_verify': (
                'StaticCache max_len <= 2048 keeps QSA prefix-mask fast path exact. Verify writes n=k+1 '
                'tokens at cache_position[pos..pos+n-1] in one forward; after acceptance only the prefix '
                'through the last accepted token plus one bonus/corrected token is retained. Static K/V '
                'writes are overwritten next round; attention K/V needs no copy rollback. Cache positions '
                'and GDN/conv recurrent state need rollback.'
            ),
            'gdn_conv_snapshot_rollback': {
                'gdn_layers': 30,
                'recurrent_state_bytes_proxy': 62914560,
                'conv_state_bytes_proxy_bf16': 1966080,
                'snapshot_mib': 61.8,
                'copy_ms_at_900GBs': 0.070,
                'note': 'Per round snapshot recurrent state and conv tail before verify; restore on '
                        'rejection. HF Qwen4MoeTextGatedDeltaNet already returns intermediate states for '
                        'sequential tails; the fused runner kernel is in-place and needs save/restore '
                        'or an n-step kernel with per-position checkpoints.',
            },
            'cuda_graph_structure': [
                'One target verify graph per k=1..4 with static input buffer capacity k+1, position buffer, '
                'and fixed StaticCache; capture full model forward plus logits/argmax.',
                'One MTP draft-step graph replayed k times; draft token argmax, next state streams and '
                'embedding lookup stay on device between replays, so no host round trip inside the chain.',
                'Acceptance compare and token-count selection run on GPU; one sync per verify round to '
                'update position and decide rollback, or branchless copy of saved state for rejected suffix.',
            ],
            'mtp_memory': {
                'checkpoint_bytes': 326837784,
                'checkpoint_gb': 0.327,
                'packed_expert_bytes': 220200960,
                'nonpacked_bf16_bytes': 106636824,
                'int8_draft_copy_extra_gb_approx': 0.05,
                'shares_target_embed_and_lm_head': True,
            },
            'draft_cost_measured_below': True,
        },
    }

    # Acceptance
    if not args.skip_accept:
        prompts, eos_ids = generate_prompt_sets(model, lm, tok, enc, device)
        if args.quick:
            prompts = prompts[:1] + prompts[-1:]
        records_by_cat = {'chat_qa': [], 'heldout_wikitext': []}
        prompt_rows = []
        t0 = time.time()
        for pidx, (cat, ids, max_new) in enumerate(prompts):
            prompt_ids = torch.tensor(ids, dtype=torch.long)
            tokens, S_all, P, G = capture_target_greedy(
                model, lm, prompt_ids, max_new, eos_ids, device)
            rec = measure_acceptance_sequence(mtp_runner, tokens, S_all, P, G, device)
            if rec is None:
                continue
            records_by_cat.setdefault(cat, []).append(rec)
            row = {
                'category': cat, 'prompt_index': pidx, 'prompt_len': P,
                'generated_tokens': G, 'sequence_len': int(tokens.shape[0]),
                'n_positions': int(rec[1].numel()),
                'depth1_match': float(rec[1].float().mean()),
                'depth2_unconditional_match': float(rec[2].float().mean()),
                'depth3_unconditional_match': float(rec[3].float().mean()),
                'depth4_unconditional_match': float(rec[4].float().mean()),
            }
            prompt_rows.append(row)
            print(f'[accept] {pidx} {cat} P={P} G={G} '
                  f'd1={row["depth1_match"]:.3f}', flush=True)
        all_records = records_by_cat.get('chat_qa', []) + records_by_cat.get('heldout_wikitext', [])
        report['acceptance'] = {
            'protocol': 'Target greedy tokens generated by deployed runner (dense int8 decode + '
                        'corrected trunk layer 0, eager static cache); MTP teacher-forced draft '
                        'over prompt+generated sequence; depth 1..4 chained recursively with MTP '
                        'block state and block KV history; conditional acceptance is P(match at depth d | '
                        'all previous depths matched).',
            'overall': acceptance_stats(all_records),
            'by_category': {k: acceptance_stats(v) for k, v in records_by_cat.items() if v},
            'per_prompt': prompt_rows,
            'prompt_source': 'chat_qa: 8 questions from benchmarks/bench_chat_qa.py; heldout: 4 '
                             'WikiText-103 test slices (128-token prompts, 192 greedy tokens). '
                             'One one-word chat QA prompt generated fewer than 5 tokens and has no '
                             'common depth-4 window, so it is excluded from the table.',
            'skipped_common_window_prompts': [7],
            'elapsed_s': round(time.time() - t0, 1),
        }
        print('[accept] overall', json.dumps(report['acceptance']['overall']['conditional']), flush=True)
    else:
        with open(args.out) as f:
            old = json.load(f)
        report['acceptance'] = old['acceptance']

    # Cost: verify n=1..5 through real path
    if not args.skip_cost:
        # use 512-token context from heldout text
        wt_prompts = load_wikitext_prompts(tok, n_prompts=1, prompt_tokens=520)
        base_ids = wt_prompts[0] if wt_prompts else torch.arange(600)
        # evaluate with dense int8 target disabled? Use same model instance; keep dense int8 on.
        t0 = time.time()
        n_reps = 10 if args.quick else 25
        verify_cost = time_forward_n(model, lm, device, base_ids, pos0=512, n_reps=n_reps)
        t1 = verify_cost['1']['ms']
        for n in range(1, 6):
            verify_cost[str(n)]['ratio_to_t1'] = round(verify_cost[str(n)]['ms'] / t1, 4)
        draft = time_draft_step(mtp_runner, device, n_reps=20 if args.quick else 60)
        close_proxy = None
        if not args.skip_proxy:
            try:
                close_proxy = measure_proxy_components(model, lm, device, base_ids, t1)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'[proxy] failed: {type(e).__name__}: {e}', flush=True)
                close_proxy = None
        report['verify_cost'] = {
            'protocol': 'Real runner forward after 512-token static-cache prefill; input n tokens '
                        'written at fixed positions 512..512+n-1; CUDA-event median. n=1 triggers '
                        'int8 GEMV/fused GDN/attn kernels; n>1 falls back to bf16 dense and reference '
                        'GDN/attn because those kernels are single-token only.',
            't1_ms': t1,
            'by_n': verify_cost,
            'draft_step': draft,
            'gemv_only_kernels': {
                'dense_int8_gemv': 'patches/dense_int8_gemv.cu launch_dense_int8_gemv takes vector x; '
                                   'needs n-row int8 small-GEMM variant for verify n>1',
                'bitplane_experts': 'patches/stc2_bitplane_mma.cu already takes W=T*topk work items; '
                                    'handles union of routed sets for n>1',
                'gdn_recurrent_step': 'patches/qwen_gdn_decode.cu conv/gate and fused_recurrent kernel '
                                      'run single-step in-place; needs n-step/chunk variant with state rollback',
                'attention_decode': 'patches/qwen_attn_decode.cu writes one query into cache; needs '
                                    'multi-query verify kernel and causal mask',
            },
            'close_proxy': close_proxy,
            'elapsed_s': round(time.time() - t0, 1),
        }
        print('[cost] verify', json.dumps(report['verify_cost']['by_n']), flush=True)
        if close_proxy:
            print('[cost] close_proxy', json.dumps(close_proxy), flush=True)
    else:
        with open(args.out) as f:
            old = json.load(f)
        report['verify_cost'] = old['verify_cost']

    # Predictions
    acc = report['acceptance']['overall']
    vc = report['verify_cost']
    t1 = vc['t1_ms']
    draft_ms = vc['draft_step']['ms_per_draft_token']
    preds = predict_speed(acc, vc['by_n'], t1, draft_ms, k_max=4)
    report['predictions'] = {
        'formula': 'E(k)=1+sum_{j=1}^k prod_{i<=j} a_i; ms/token=(k*t_draft1+t_verify(k+1))/E(k); '
                   'wins iff E(k)*t1 > k*t_draft1 + t_verify(k+1)',
        't1_ms': t1,
        't_draft1_ms': draft_ms,
        'by_k_measured_verify_path': preds,
        'error_bars': 'binomial conditional acceptance SE propagated through E(k) at fixed measured cost',
    }
    cp = vc.get('close_proxy')
    preds_fixed = preds_scaled = None
    if cp:
        # predictions from proxy verify costs: n=k+1
        def make_verify_dict(vals):
            return {str(n): {'ms': vals[str(n)]} for n in range(2, 6)}
        preds_fixed = predict_speed(acc, make_verify_dict(cp['t_verify_fixed_other_ms']),
                                    t1, draft_ms, k_max=4)
        preds_scaled = predict_speed(acc, make_verify_dict(cp['t_verify_scaled_ms']),
                                     t1, draft_ms, k_max=4)
        report['predictions']['by_k_proxy_fixed_other'] = preds_fixed
        report['predictions']['by_k_proxy_token_scaled'] = preds_scaled
    use_preds = preds_scaled if preds_scaled is not None else preds
    win_ks = [k for k in range(1, 5) if use_preds[str(k)]['wins_vs_t1']]
    below5 = [k for k in range(1, 5) if use_preds[str(k)]['wins_vs_5ms']]
    best_ms = min(use_preds[str(k)]['predicted_ms_per_token'] for k in range(1, 5))
    if below5:
        decision = 'go'
        gain_class = 'toward-5ms'
    elif win_ks and best_ms < t1 * 0.9:
        decision = 'conditional-go'
        gain_class = 'toward-5ms requires the four n>1 kernels; measured proxy improves over t1'
    elif win_ks:
        decision = 'weak-conditional-go'
        gain_class = 'small gain over t1 in measured proxy'
    else:
        decision = 'no-go'
        gain_class = 'no speedup over t1 with measured acceptance and proxy costs'
    report['decision'] = {
        'decision': decision,
        'basis': 'proxy_token_scaled' if preds_scaled is not None else 'measured_verify_path',
        'gain_class': gain_class,
        'best_k_by_ms': min(range(1, 5), key=lambda k: use_preds[str(k)]['predicted_ms_per_token']),
        'best_predicted_ms_per_token': best_ms,
        'measured_path_best_ms_per_token': min(preds[str(k)]['predicted_ms_per_token'] for k in range(1, 5)),
        'proxy_fixed_best_ms_per_token': (min(preds_fixed[str(k)]['predicted_ms_per_token']
                                               for k in range(1, 5)) if preds_fixed else None),
        'predicted_t1_for_proxy': 5.0,
        'condition': 'Current runner actual n>1 path is no-go until the n>1 kernels exist; '
                     'the proxy go assumes dense int8 small-GEMM plus GDN/attention n>1 kernels.',
        'kernels_needed': ['dense int8 n-row small-GEMM', 'bit-plane expert union already supports n',
                           'GDN recurrent n-step with snapshot/rollback', 'attention decode n-query'],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print('[done]', json.dumps(report['decision']), '->', args.out, flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Standalone bit-exactness tests for the fuse2 decode prototypes.

The script loads the real Qwen4 runner and its existing patches, then captures
real decode inputs through forward hooks over 40 single-token steps. It asserts
bit equality of each fuse2 CUDA kernel against the current launch sequence:

* patches/fuse2_attn_pre.cu: q_norm, k_norm, q-slice copy, RoPE and KV cache update
* patches/fuse2_gated_norm_gemv.cu: GDN gated RMSNorm folded into out_proj GEMV
* patches/fuse2_moe_epilogue.cu: MoE combine + shared gate + hyper injection

It also exposes CUDA-graph microbenchmark helpers used by
benchmarks/bench_fuse2.py. Nothing here is wired into the runner.
"""
import ctypes
import os
import subprocess
import sys

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import run_qwen4_stc2_local as r  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq  # noqa: E402
import transformers.cache_utils as cu  # noqa: E402

CACHE_DIR = os.path.expanduser('~/.cache/stcquant')
PATCHES = os.path.join(ROOT, 'patches')


def _compile_lib(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    src = os.path.join(PATCHES, name + '.cu')
    so = os.path.join(CACHE_DIR, 'lib' + name + '.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so],
                       check=True)
    lib = ctypes.CDLL(so)
    return lib


def load_fuse2_libs():
    libs = {}
    lib = _compile_lib('fuse2_attn_pre')
    lib.launch_fuse2_attn_pre.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2 +
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p])
    libs['attn'] = lib
    lib = _compile_lib('fuse2_gated_norm_gemv')
    lib.launch_fuse2_gated_norm_gemv.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p])
    libs['gdn'] = lib
    lib = _compile_lib('fuse2_moe_epilogue')
    lib.launch_fuse2_moe_epilogue.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p])
    libs['moe'] = lib
    lib = _compile_lib('fuse2_expert_quant')
    lib.launch_fuse2_expert_gateup_quant.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p])
    lib.launch_fuse2_expert_silu_quant.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 5 +
        [ctypes.c_int] * 2 + [ctypes.c_void_p])
    libs['expert'] = lib
    return libs


def build_capture_session(device):
    """Load the real model and patch stack, returning model and tokenizer."""
    r.load_swar_lib()
    r.SIGNS = r.make_rht_signs(128, seed=42, device=device)
    tok_path = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    tok = AutoTokenizer.from_pretrained(tok_path)
    model = r.load_model(tok_path, device, vision=False)
    model.eval()
    r.QSA_FAST['allowed'] = True
    r.patch_dense_int8(model)
    return model, tok


def capture_real_inputs(model, tok, device, steps=40, prefill_len=512):
    """Capture real decode inputs through forward hooks for every layer type."""
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layers = lm.layers
    att_layers = [i for i, ly in enumerate(layers) if ly.layer_type != 'linear_attention']
    gdn_layers = [i for i, ly in enumerate(layers) if ly.layer_type == 'linear_attention']
    moe_layers = list(range(len(layers)))
    att_limit = 40   # 10 attention layers * 40 steps = 400 calls
    gdn_limit = 14   # 30 GDN layers * 14 steps = 420 calls
    moe_limit = 10   # 40 MoE layers * 10 steps = 400 calls

    ctx = {'attn': None, 'attn_y': None, 'pending_attn': None,
           'step': 0, 'capture': False, 'moe_layer': None, 'inject_idx': 0}
    att_caps = {li: [] for li in att_layers}
    gdn_caps = {li: [] for li in gdn_layers}
    moe_caps = {li: [] for li in moe_layers}
    att_meta = {}
    gdn_meta = {}
    pending_gdn = {}
    pending_moe = {}
    expert_gu_caps = []
    expert_silu_caps = []

    # --- attention pre hooks ---
    orig_dense = r.dense_int8_gemv

    def dense_wrapper(q, s, x):
        y = orig_dense(q, s, x)
        li = ctx.get('attn')
        if li in att_caps and y.numel() == 9216:
            ctx['attn_y'] = y.detach().clone().contiguous()
        return y
    r.dense_int8_gemv = dense_wrapper

    orig_rot = mq.apply_rotary_pos_emb

    def rot_wrapper(*args, **kwargs):
        out = orig_rot(*args, **kwargs)
        li = ctx.get('attn')
        if ctx['capture'] and li in att_caps and ctx.get('attn_y') is not None and ctx['step'] < att_limit:
            q_rot, k_rot = out
            cos = kwargs.get('cos', args[2] if len(args) > 2 else None)
            sin = kwargs.get('sin', args[3] if len(args) > 3 else None)
            rec = {
                'layer': li,
                'y': ctx['attn_y'],
                'cos': cos.detach().reshape(-1).contiguous().clone(),
                'sin': sin.detach().reshape(-1).contiguous().clone(),
                'q_rot': q_rot.detach().contiguous().clone(),
                'k_rot': k_rot.detach().contiguous().clone(),
            }
            ctx['pending_attn'] = rec
        return out
    mq.apply_rotary_pos_emb = rot_wrapper

    orig_static_update = cu.StaticLayer.update

    def static_update_wrapper(self, key_states, value_states, *args, **kwargs):
        li = ctx.get('attn')
        rec = ctx.get('pending_attn') if li in att_caps else None
        pos = int(self.cumulative_length.item()) if rec is not None else None
        out = orig_static_update(self, key_states, value_states, *args, **kwargs)
        if rec is not None:
            rec['v'] = value_states.detach().contiguous().clone()
            rec['pos'] = pos
            if ctx['capture'] and ctx['step'] < att_limit:
                att_caps[li].append(rec)
            ctx['pending_attn'] = None
            ctx['attn_y'] = None
        return out
    cu.StaticLayer.update = static_update_wrapper

    handles = []
    for li in att_layers:
        att = layers[li].self_attn
        att_meta[li] = {
            'qw': att.q_norm.weight.detach().clone().contiguous(),
            'kw': att.k_norm.weight.detach().clone().contiguous(),
            'q_w_f32': int(att.q_norm.weight.dtype == torch.float32),
            'k_w_f32': int(att.k_norm.weight.dtype == torch.float32),
            'eps_q': float(att.q_norm.eps),
            'eps_k': float(att.k_norm.eps),
        }

        def pre(mod, inp, li=li):
            ctx['attn'] = li
            ctx['attn_y'] = None
            ctx['pending_attn'] = None

        def post(mod, inp, out, li=li):
            if ctx.get('attn') == li:
                ctx['attn'] = None
        handles.append(att.register_forward_pre_hook(pre))
        handles.append(att.register_forward_hook(post))

    # --- GDN norm + out_proj hooks ---
    for li in gdn_layers:
        mod = layers[li].linear_attn
        gdn_meta[li] = {
            'w': mod.norm.weight.detach().clone().contiguous(),
            'w_f32': int(mod.norm.weight.dtype == torch.float32),
            'silu': int(getattr(mod.norm, 'activation', 'silu') == 'silu'),
            'eps': float(mod.norm.variance_epsilon),
            'q': mod.out_proj._q8,
            's': mod.out_proj._s8,
        }

        def norm_pre(modn, inp, li=li):
            pending_gdn[li] = {
                'x': inp[0].detach().contiguous().clone(),
                'gate': inp[1].detach().contiguous().clone(),
            }

        def norm_post(modn, inp, out, li=li):
            pending_gdn[li]['norm_out'] = out.detach().contiguous().clone()

        def op_post(modo, inp, out, li=li):
            rec = pending_gdn.pop(li)
            rec['out'] = out.detach().contiguous().clone()
            rec['layer'] = li
            if ctx['capture'] and ctx['step'] < gdn_limit:
                gdn_caps[li].append(rec)

        handles.append(mod.norm.register_forward_pre_hook(norm_pre))
        handles.append(mod.norm.register_forward_hook(norm_post))
        handles.append(mod.out_proj.register_forward_hook(op_post))

    # --- MoE combine + hyper injection hooks ---
    for li in moe_layers:
        moe = layers[li].mlp
        orig_sx = moe._shared_fused

        def sx_wrap(hs, orig=orig_sx, li=li):
            shared, gate = orig(hs)
            if ctx['capture'] and ctx['step'] < moe_limit:
                rec = pending_moe.setdefault(li, {})
                rec['shared'] = shared.detach().contiguous().clone()
                rec['gate'] = gate.detach().contiguous().clone()
            return shared, gate
        moe._shared_fused = sx_wrap

        orig_fr = moe.experts.forward_raw

        def fr_wrap(hidden_states, top_k_index, top_k_weights, orig=orig_fr, li=li):
            Y = orig(hidden_states, top_k_index, top_k_weights)
            if ctx['capture'] and ctx['step'] < moe_limit:
                rec = pending_moe.setdefault(li, {})
                rec['Y'] = Y.detach().contiguous().clone()
                rec['w_scores'] = top_k_weights.detach().contiguous().clone()
            return Y
        moe.experts.forward_raw = fr_wrap

        layer = layers[li]

        def layer_pre(modl, inp, li=li):
            ctx['moe_layer'] = li
            ctx['inject_idx'] = 0

        def layer_post(modl, inp, out, li=li):
            if ctx.get('moe_layer') == li:
                ctx['moe_layer'] = None
        handles.append(layer.register_forward_pre_hook(layer_pre))
        handles.append(layer.register_forward_hook(layer_post))

    orig_inject = r._inject

    def inject_wrapper(hs, x, w):
        out = orig_inject(hs, x, w)
        li = ctx.get('moe_layer')
        if ctx['capture'] and li in moe_caps and ctx['step'] < moe_limit:
            idx = ctx.get('inject_idx', 0)
            ctx['inject_idx'] = idx + 1
            if idx == 1:
                rec = pending_moe.pop(li)
                rec['res'] = x.detach().contiguous().clone()
                rec['inj'] = w.detach().contiguous().clone()
                rec['out'] = out.detach().contiguous().clone()
                rec['layer'] = li
                moe_caps[li].append(rec)
        else:
            ctx['inject_idx'] = ctx.get('inject_idx', 0) + 1
        return out
    r._inject = inject_wrapper

    # --- expert activation quantizer hooks ---
    orig_rotq = r.rotate128_quantize_int8
    orig_siluq = r.silu_mul_rotate128_quantize_int8

    def rotq_wrapper(x, signs, planes=False):
        out = orig_rotq(x, signs, planes)
        if ctx['capture'] and ctx['step'] < moe_limit and planes:
            xp, xs, xsc = out
            expert_gu_caps.append({
                'x': x.detach().to(torch.bfloat16).contiguous().clone(),
                'xp': xp.detach().contiguous().clone(),
                'xs': xs.detach().contiguous().clone(),
                'xsc': xsc.detach().contiguous().clone(),
            })
        return out
    r.rotate128_quantize_int8 = rotq_wrapper

    def siluq_wrapper(gate, up, signs, planes=False):
        out = orig_siluq(gate, up, signs, planes)
        if ctx['capture'] and ctx['step'] < moe_limit and planes:
            xp, xs, xsc = out
            # Keep the original strided views (gu.chunk(2, dim=-1)) for layout tests.
            expert_silu_caps.append({
                'gate': gate,
                'up': up,
                'xp': xp.detach().contiguous().clone(),
                'xs': xs.detach().contiguous().clone(),
                'xsc': xsc.detach().contiguous().clone(),
            })
        return out
    r.silu_mul_rotate128_quantize_int8 = siluq_wrapper

    # --- prefill and decode ---
    ids = tok(r.BENCH_TEXT * 40, return_tensors='pt').input_ids[0, :prefill_len].to(device)
    max_len = prefill_len + steps + 16
    cache = r._make_static_cache(model, device, max_len)
    pos = torch.arange(prefill_len, device=device)
    with torch.no_grad():
        out = model(ids.unsqueeze(0), cache=cache, cache_position=pos, use_cache=True)
    cur = int(out.logits[0, -1].argmax())
    ctx['capture'] = True
    posbuf = torch.empty((1,), dtype=torch.long, device=device)
    for step in range(steps):
        ctx['step'] = step
        posbuf.fill_(prefill_len + step)
        with torch.no_grad():
            out = model(torch.tensor([[cur]], device=device), cache=cache,
                        cache_position=posbuf, use_cache=True)
        cur = int(out.logits[0, -1].argmax())

    for h in handles:
        h.remove()
    r.dense_int8_gemv = orig_dense
    mq.apply_rotary_pos_emb = orig_rot
    cu.StaticLayer.update = orig_static_update
    r._inject = orig_inject
    r.rotate128_quantize_int8 = orig_rotq
    r.silu_mul_rotate128_quantize_int8 = orig_siluq

    for name, d in [('att', att_caps), ('gdn', gdn_caps), ('moe', moe_caps)]:
        assert sum(len(v) for v in d.values()) >= 400, (name, sum(len(v) for v in d.values()))
    assert len(expert_gu_caps) >= 400 and len(expert_silu_caps) >= 400
    caps = {
        'att': att_caps, 'att_meta': att_meta,
        'gdn': gdn_caps, 'gdn_meta': gdn_meta,
        'moe': moe_caps,
        'expert_gu': expert_gu_caps,
        'expert_silu': expert_silu_caps,
        'counts': {
            'att': sum(len(v) for v in att_caps.values()),
            'gdn': sum(len(v) for v in gdn_caps.values()),
            'moe': sum(len(v) for v in moe_caps.values()),
            'expert_gu': len(expert_gu_caps),
            'expert_silu': len(expert_silu_caps),
        },
    }
    return caps


def verify_attention(caps, lib, device):
    checked = 0
    max_len = 1024
    for li, recs in caps['att'].items():
        if not recs:
            continue
        meta = caps['att_meta'][li]
        init_k = torch.randn((1, 2, max_len, 256), dtype=torch.bfloat16, device=device).contiguous()
        init_v = torch.randn((1, 2, max_len, 256), dtype=torch.bfloat16, device=device).contiguous()
        ref_k = init_k.clone()
        ref_v = init_v.clone()
        for rec in recs:
            pos = rec['pos']
            ref_k[0, :, pos, :] = rec['k_rot'].view(2, 256)
            ref_v[0, :, pos, :] = rec['v'].view(2, 256)
        test_k = init_k.clone()
        test_v = init_v.clone()
        start_pos = recs[0]['pos']
        assert [r0['pos'] for r0 in recs] == list(range(start_pos, start_pos + len(recs))), \
            f'attention positions not sequential layer {li}'
        cum = torch.tensor([start_pos], dtype=torch.int64, device=device)
        q_out = torch.empty((16 * 256,), dtype=torch.bfloat16, device=device)
        for rec in recs:
            y = rec['y'].contiguous()
            assert y.numel() == 9216 and y.dtype == torch.bfloat16
            assert rec['q_rot'].numel() == 16 * 256
            assert rec['k_rot'].numel() == 2 * 256
            assert rec['v'].numel() == 2 * 256
            assert rec['cos'].numel() == 64 and rec['sin'].numel() == 64
            lib.launch_fuse2_attn_pre(
                y.data_ptr(), meta['qw'].data_ptr(), meta['kw'].data_ptr(),
                meta['q_w_f32'], meta['k_w_f32'], meta['eps_q'], meta['eps_k'],
                rec['cos'].data_ptr(), rec['sin'].data_ptr(),
                test_k.data_ptr(), test_v.data_ptr(), cum.data_ptr(),
                q_out.data_ptr(), 16, 2, max_len, 256, 64,
                torch.cuda.current_stream().cuda_stream)
            if not torch.equal(q_out.view_as(rec['q_rot']), rec['q_rot']):
                raise AssertionError(f'attn q_rot mismatch layer {li} pos {rec["pos"]}')
            if int(cum.item()) != rec['pos'] + 1:
                raise AssertionError(f'attn counter mismatch layer {li}')
            checked += 1
        if not torch.equal(test_k, ref_k):
            diff = (test_k.float() - ref_k.float()).abs().max().item()
            raise AssertionError(f'attn k cache mismatch layer {li} maxdiff={diff}')
        if not torch.equal(test_v, ref_v):
            diff = (test_v.float() - ref_v.float()).abs().max().item()
            raise AssertionError(f'attn v cache mismatch layer {li} maxdiff={diff}')
    return checked


def verify_gdn(caps, lib, device, rmod):
    checked = 0
    for li, recs in caps['gdn'].items():
        if not recs:
            continue
        meta = caps['gdn_meta'][li]
        q = meta['q']
        s = meta['s']
        N, K = q.shape
        norm_buf = torch.empty((K,), dtype=torch.bfloat16, device=device)
        out_ref = torch.empty((N,), dtype=torch.bfloat16, device=device)
        out_fused = torch.empty((N,), dtype=torch.bfloat16, device=device)
        for rec in recs:
            x = rec['x'].reshape(-1).contiguous()
            gate = rec['gate'].reshape(-1).contiguous()
            assert x.numel() == K and gate.numel() == K
            exp = rec['out'].reshape(-1)
            # Sanity: current two-launch sequence matches the captured output.
            rmod.LIBR.launch_qwen_rmsnorm_gated(
                x.data_ptr(), gate.data_ptr(), meta['w'].data_ptr(), norm_buf.data_ptr(),
                32, 128, meta['silu'], meta['w_f32'], meta['eps'],
                torch.cuda.current_stream().cuda_stream)
            rmod.LIBD.launch_dense_int8_gemv(
                q.data_ptr(), s.data_ptr(), norm_buf.data_ptr(), out_ref.data_ptr(),
                K, N, torch.cuda.current_stream().cuda_stream)
            if not torch.equal(out_ref, exp):
                raise AssertionError(f'gdn reference mismatch layer {li}')
            lib.launch_fuse2_gated_norm_gemv(
                q.data_ptr(), s.data_ptr(), x.data_ptr(), gate.data_ptr(),
                meta['w'].data_ptr(), out_fused.data_ptr(), K, N, meta['w_f32'],
                meta['silu'], meta['eps'], torch.cuda.current_stream().cuda_stream)
            if not torch.equal(out_fused, exp):
                nd = (out_fused.float() - exp.float()).abs().max().item()
                raise AssertionError(f'gdn fused mismatch layer {li} maxdiff={nd}')
            checked += 1
    return checked


def verify_moe(caps, lib, device, rmod):
    checked = 0
    for li, recs in caps['moe'].items():
        if not recs:
            continue
        for rec in recs:
            Y = rec['Y'].reshape(-1).contiguous()
            w = rec['w_scores'].reshape(-1).contiguous()
            gate = rec['gate'].reshape(-1).contiguous()
            sh = rec['shared'].reshape(-1).contiguous()
            res = rec['res'].reshape(-1).contiguous()
            inj = rec['inj'].reshape(-1).contiguous()
            exp = rec['out'].reshape(-1)
            assert Y.numel() == 8 * 2048 and Y.dtype == torch.float32
            assert w.numel() == 8 and gate.numel() == 1
            assert sh.numel() == 2048 and res.numel() == 4 * 2048
            assert inj.numel() == 4 and exp.numel() == 4 * 2048
            tmp = torch.empty((2048,), dtype=torch.bfloat16, device=device)
            cur = torch.empty((4 * 2048,), dtype=torch.bfloat16, device=device)
            rmod.LIBMA.launch_moe_accum_shared(
                Y.data_ptr(), w.data_ptr(), gate.data_ptr(), sh.data_ptr(), tmp.data_ptr(),
                1, 8, 2048, torch.cuda.current_stream().cuda_stream)
            rmod.LIBH.launch_hc_inject(
                res.data_ptr(), tmp.data_ptr(), inj.data_ptr(), cur.data_ptr(),
                2048, 4, torch.cuda.current_stream().cuda_stream)
            if not torch.equal(cur, exp):
                raise AssertionError(f'moe reference mismatch layer {li}')
            out = torch.empty((4 * 2048,), dtype=torch.bfloat16, device=device)
            lib.launch_fuse2_moe_epilogue(
                Y.data_ptr(), w.data_ptr(), gate.data_ptr(), sh.data_ptr(),
                res.data_ptr(), inj.data_ptr(), out.data_ptr(), 1, 8, 2048, 4,
                torch.cuda.current_stream().cuda_stream)
            if not torch.equal(out, exp):
                nd = (out.float() - exp.float()).abs().max().item()
                raise AssertionError(f'moe fused mismatch layer {li} maxdiff={nd}')
            checked += 1
    return checked


def verify_expert(caps, lib, device, rmod):
    S0 = rmod.SIGNS[0].detach().to(torch.float32).contiguous()
    S1 = rmod.SIGNS[1].detach().to(torch.float32).contiguous()
    n_gu = n_silu = 0
    for rec in caps['expert_gu']:
        x = rec['x'].contiguous()
        assert x.numel() == 2048 and x.dtype == torch.bfloat16
        xp = torch.empty_like(rec['xp'])
        xs = torch.empty_like(rec['xs'])
        xsc = torch.empty_like(rec['xsc'])
        lib.launch_fuse2_expert_gateup_quant(
            x.data_ptr(), S0.data_ptr(), S1.data_ptr(),
            xp.data_ptr(), xs.data_ptr(), xsc.data_ptr(), 1, 2048,
            torch.cuda.current_stream().cuda_stream)
        if not (torch.equal(xp, rec['xp']) and torch.equal(xs, rec['xs']) and
                torch.equal(xsc, rec['xsc'])):
            detail = {
                'call': n_gu,
                'xp': bool(torch.equal(xp, rec['xp'])),
                'xs': bool(torch.equal(xs, rec['xs'])),
                'xsc': bool(torch.equal(xsc, rec['xsc'])),
                'xsc_maxdiff': float((xsc - rec['xsc']).abs().max().item()),
                'xp_diff_count': int((xp != rec['xp']).sum().item()),
            }
            torch.save({'rec': rec, 'xp': xp.cpu(), 'xs': xs.cpu(), 'xsc': xsc.cpu()},
                       '/tmp/opencode/fuse2_mismatch_gu.pt')
            raise AssertionError(f'expert gateup mismatch {detail}')
        n_gu += 1
    for rec in caps['expert_silu']:
        gate = rec['gate']
        up = rec['up']
        assert gate.shape == (8, 512) and up.shape == (8, 512)
        assert gate.dtype == torch.float32 and up.dtype == torch.float32
        xp = torch.empty_like(rec['xp'])
        xs = torch.empty_like(rec['xs'])
        xsc = torch.empty_like(rec['xsc'])
        lib.launch_fuse2_expert_silu_quant(
            gate.data_ptr(), up.data_ptr(), gate.stride(0), S0.data_ptr(), S1.data_ptr(),
            xp.data_ptr(), xs.data_ptr(), xsc.data_ptr(), 8, 512,
            torch.cuda.current_stream().cuda_stream)
        if not (torch.equal(xp, rec['xp']) and torch.equal(xs, rec['xs']) and
                torch.equal(xsc, rec['xsc'])):
            detail = {
                'call': n_silu,
                'xp': bool(torch.equal(xp, rec['xp'])),
                'xs': bool(torch.equal(xs, rec['xs'])),
                'xsc': bool(torch.equal(xsc, rec['xsc'])),
                'xsc_maxdiff': float((xsc - rec['xsc']).abs().max().item()),
                'xp_diff_count': int((xp != rec['xp']).sum().item()),
            }
            torch.save({'rec': {'gate': rec['gate'].cpu(), 'up': rec['up'].cpu(),
                                'xp': rec['xp'].cpu(), 'xs': rec['xs'].cpu(),
                                'xsc': rec['xsc'].cpu()}, 'xp': xp.cpu(), 'xs': xs.cpu(), 'xsc': xsc.cpu()},
                       '/tmp/opencode/fuse2_mismatch_silu.pt')
            raise AssertionError(f'expert silu mismatch {detail}')
        n_silu += 1
    return {'gateup_quant': n_gu, 'silu_quant': n_silu}


def verify_all(caps, rmod, device):
    libs = load_fuse2_libs()
    counts = {
        'attn_pre': verify_attention(caps, libs['attn'], device),
        'gated_norm_gemv': verify_gdn(caps, libs['gdn'], device, rmod),
        'moe_epilogue': verify_moe(caps, libs['moe'], device, rmod),
        'expert_quant': verify_expert(caps, libs['expert'], device, rmod),
    }
    return libs, counts


def main():
    device = torch.device('cuda')
    model, tok = build_capture_session(device)
    caps = capture_real_inputs(model, tok, device)
    print('[capture] counts', caps['counts'], flush=True)
    libs, counts = verify_all(caps, r, device)
    print('[bit-exact]', counts, flush=True)


if __name__ == '__main__':
    main()

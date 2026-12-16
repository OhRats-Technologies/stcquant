#!/usr/bin/env python3
"""XOR-popcount signed-digit bit-plane STC2 expert GEMV: oracle check and CUDA-graph
timing against the current AND-popcount kernel on identical Qwen4 decode shapes.

The kernel implements the proved identity STCQuant.SignedDigitDot.signed_digit_dot_xorpopc
for 8 signed digits (odd activations in [-255, 255]). The torch oracle decodes the same
controller-form (A, U, H) weights to exact integers and forms the float64 block dot
product against the odd signed-digit activation integers from the same rotated 128-blocks.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_bitplane_xorpopc.py
"""
import ctypes
import json
import math
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'patches', 'stc2_bitplane_xorpopc.cu')
SO = os.path.expanduser('~/.cache/stc2_swar/libstc2_bitplane_xorpopc.so')
MAG = torch.tensor([12, 41, 72, 127], dtype=torch.float64)
LAYERS = 40


def load_lib():
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(SRC):
        os.makedirs(os.path.dirname(SO), exist_ok=True)
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', SRC, '-o', SO], check=True)
    lib = ctypes.CDLL(SO)
    lib.launch_stc2_bitplane_xorpopc.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p])
    return lib


def rht_torch(x, signs):
    N, K = x.shape
    KB = K // 128
    z = x.float().reshape(N * KB, 128)
    inv = 1.0 / math.sqrt(128.0)
    for s in signs:
        z = z * s[None, :].float()
        for _ in range(7):
            z2 = z.reshape(-1, 2, 64)
            a, b = z2[:, 0, :], z2[:, 1, :]
            z = torch.stack([a + b, a - b], dim=-1).reshape(-1, 128)
        z = z * inv
    return z.reshape(N, KB, 128)


def signed_digit_quantize(x, signs):
    """Odd signed-digit quantization: scale max|z|/255, digits 2*floor(t/2)+1."""
    z = rht_torch(x, signs)
    s = (z.abs().amax(-1, keepdim=True) / 255.0).clamp_min(1e-12)
    q = (2.0 * torch.floor((z / s) / 2.0) + 1.0).clamp(-255.0, 255.0)
    return z, s.squeeze(-1).float().contiguous(), q.to(torch.int32)


def pack_signed_digit_planes(q):
    """Pack odd signed-digit integers into eight 128-bit sign-bit planes.

    q = 255 - 2*bitVal, so the digit sign bit planes b_j are bits of bitVal. Layout
    matches the current quantizer: XP[n, kb, 4*j + w] bit t = b_j[32*w + t].
    """
    N, KB, _ = q.shape
    bitval = ((255 - q) >> 1).reshape(N, KB, 4, 32)
    sh = torch.arange(32, device=q.device, dtype=torch.int64)
    planes = []
    for j in range(8):
        bits = ((bitval >> j) & 1).to(torch.int64)
        word = (bits << sh).sum(dim=-1)
        planes.append(word)
    return torch.stack(planes, dim=2).to(torch.int32).reshape(N, KB, 32).contiguous()


def gemv(lib, XP, XSC, stack, OFF, eid, shape, expand=1):
    A, U, H = stack
    M, K = shape
    W = eid.numel()
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device)
    lib.launch_stc2_bitplane_xorpopc(
        A.data_ptr(), U.data_ptr(), H.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
        XP.data_ptr(), XSC.data_ptr(), Y.data_ptr(), M, K // 128, W, expand,
        torch.cuda.current_stream().cuda_stream)
    return Y


def bits(w):
    sh = torch.arange(32, device=w.device)
    b = (w.unsqueeze(-1) >> sh) & 1
    return b.movedim(-3, -2).reshape(*w.shape[:-2], w.shape[-1], 128)


@torch.no_grad()
def oracle_weights(stack, e, M, KB):
    A, U, H = stack
    m32 = 0xFFFFFFFF
    a = A[e].reshape(KB, 4, M).to(torch.int64) & m32
    u = U[e].reshape(KB, 4, M).to(torch.int64) & m32
    h = H[e].reshape(KB, M).to(torch.int64) & m32
    prev = torch.empty_like(u)
    prev[:, 0] = ((h >> 16) & 15) << 28
    prev[:, 1:] = u[:, :-1]
    fl = lambda k: ((u << k) | (prev >> (32 - k))) & m32
    b = a ^ u ^ fl(3) ^ fl(4)
    s = a ^ fl(1) ^ fl(2) ^ fl(3)
    ab, bb, sb = bits(a), bits(b), bits(s)
    w = (1 - 2 * sb).double() * MAG.to(A.device)[ab + 2 * bb]
    sc = (h & 0xFFFF).to(torch.int16).view(torch.float16).double() * (1.8525 / 127.0)
    return w.permute(1, 0, 2), sc.t()


def graph_us(fn, reps=200):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    best = float('inf')
    for _ in range(5):
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000.0 / reps)
    return best


@torch.no_grad()
def bench_shape(name, stack, shape, lib, x, eid, expand, old_res):
    M, K = shape
    KB = K // 128
    W = eid.numel()
    dev = x.device
    OFF = rq._off_tensor(stack[0].shape[0], KB, M, dev)
    eid = eid.to(torch.int32).contiguous()
    # Current symmetric int8 path.
    XP, XS, Xsc = rq.rotate128_quantize_int8(x.float(), rq.SIGNS, planes=True)
    # New odd signed-digit path, same rotated blocks and same weights.
    z, Xsc_odd, q_odd = signed_digit_quantize(x, rq.SIGNS)
    # Verify torch RHT + int8 q agrees with the production Triton quantizer.
    Q_chk, sc_chk = rq.rotate128_quantize_int8(x.float(), rq.SIGNS, planes=False)
    q_int = torch.floor(z / (z.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12) + 0.5)
    q_int = q_int.clamp(-127.0, 127.0).to(torch.int8).reshape(-1, K // 128, 128)
    q_tri = Q_chk.view(torch.int8).reshape_as(q_int)
    q_match = float((q_int == q_tri).float().mean())
    XP_odd = pack_signed_digit_planes(q_odd)
    Y_new = gemv(lib, XP_odd, Xsc_odd, stack, OFF, eid, shape, expand)
    Y_cur = rq.bitplane_linear(XP, XS, Xsc, stack, eid, shape, expand)

    # Exact integer oracle in float64 for the new odd signed-digit activations.
    q_rows = q_odd.reshape(q_odd.shape[0], KB, 128).double()
    Y_ref = torch.empty((W, M), dtype=torch.float64, device=dev)
    unique_e = torch.unique(eid).tolist()
    for e in unique_e:
        items = (eid == e).nonzero(as_tuple=False).flatten()
        w, sc = oracle_weights(stack, int(e), M, KB)
        for i in items.tolist():
            xrow = i // expand
            t = torch.einsum('mkc,kc->mk', w, q_rows[xrow])
            Y_ref[i] = (t * sc * Xsc_odd[xrow].double()).sum(1)
        del w, sc
    rel_new = float((Y_new.double() - Y_ref).norm() / Y_ref.norm())
    # Also check current kernel against the same exact-weight oracle on its int8 q.
    Q_packed = rq.rotate128_quantize_int8(x.float(), rq.SIGNS, planes=False)[0]
    q_cur = Q_packed.view(torch.int8).reshape(-1, KB, 128).double()
    Y_ref_cur = torch.empty((W, M), dtype=torch.float64, device=dev)
    for e in unique_e:
        items = (eid == e).nonzero(as_tuple=False).flatten()
        w, sc = oracle_weights(stack, int(e), M, KB)
        for i in items.tolist():
            xrow = i // expand
            t = torch.einsum('mkc,kc->mk', w, q_cur[xrow])
            Y_ref_cur[i] = (t * sc * Xsc[xrow].double()).sum(1)
        del w, sc
    rel_cur = float((Y_cur.double() - Y_ref_cur).norm() / Y_ref_cur.norm())

    # Timing: both GEMV kernels only, plus current fused quantize+gemv for reference.
    cur_fn = lambda: rq.bitplane_linear(XP, XS, Xsc, stack, eid, shape, expand)
    new_fn = lambda: gemv(lib, XP_odd, Xsc_odd, stack, OFF, eid, shape, expand)
    old_cur = old_res.get(name, {}) if old_res else {}
    res = {
        'shape': [M, K],
        'experts': W,
        'expand': expand,
        'rows': int(x.shape[0]),
        'triton_int8_q_match_frac': q_match,
        'rel_err_vs_int_oracle': {
            'xorpopc_new': rel_new,
            'andpopc_current': rel_cur,
        },
        'us_gemv_only': {
            'xorpopc_signed_digit': round(graph_us(new_fn), 2),
            'andpopc_current_int8': round(graph_us(cur_fn), 2),
            'baseline_saved': old_cur,
        },
    }
    if expand == 1:
        fused_fn = lambda: rq.expert_linear(x, stack, eid, shape, expand)
        res['us_quantize_planes_plus_gemv_current'] = round(graph_us(fused_fn), 2)
    res['implied_ms_per_token_40_layers'] = {
        'xorpopc_signed_digit': round(LAYERS * res['us_gemv_only']['xorpopc_signed_digit'] / 1000.0, 4),
        'andpopc_current_int8': round(LAYERS * res['us_gemv_only']['andpopc_current_int8'] / 1000.0, 4),
    }
    res['implied_ms_per_token_40_layers']['saved'] = round(
        res['implied_ms_per_token_40_layers']['andpopc_current_int8'] -
        res['implied_ms_per_token_40_layers']['xorpopc_signed_digit'], 4)
    print(name, json.dumps(res), flush=True)
    return res


@torch.no_grad()
def main():
    dev = torch.device('cuda')
    lib = load_lib()
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    model = rq.load_model(md, dev, vision=False).eval()
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    ex = lm.layers[int(os.environ.get('LAYER', '20'))].mlp.experts

    old_path = os.path.join(ROOT, 'benchmarks', 'results', 'bitplane_gemv_3090.json')
    old_res = json.load(open(old_path)) if os.path.exists(old_path) else {}
    kern = {'gpu': torch.cuda.get_device_name(0)}
    for name, stack, (M, K) in (('gate_up', ex.gate_up_stack, (1024, 2048)),
                                ('down', ex.down_stack, (2048, 512))):
        torch.manual_seed(0)
        eid = torch.randperm(stack[0].shape[0], device=dev)[:8].to(torch.int32).contiguous()
        x = torch.randn(8, K, device=dev, dtype=torch.bfloat16)
        kern[name] = bench_shape(name, stack, (M, K), lib, x, eid, 1, old_res)
        # Also time the decode-style single activation row expanded over 8 experts.
        x1 = torch.randn(1, K, device=dev, dtype=torch.bfloat16)
        kern[name + '_decode_expand8'] = bench_shape(
            name + '_decode_expand8', stack, (M, K), lib, x1, eid, 8, {})

    total_new = sum(kern[n]['implied_ms_per_token_40_layers']['xorpopc_signed_digit']
                    for n in ('gate_up', 'down'))
    total_cur = sum(kern[n]['implied_ms_per_token_40_layers']['andpopc_current_int8']
                    for n in ('gate_up', 'down'))
    saved = total_cur - total_new
    if saved >= 0.5:
        gain_class = 'large'
    elif saved >= 0.2:
        gain_class = 'medium'
    else:
        gain_class = 'small'

    acc_path = os.path.join(ROOT, 'benchmarks', 'results', 'xorpopc_qwen4.json')
    acc = json.load(open(acc_path)) if os.path.exists(acc_path) else {}
    if 'accuracy' in acc:
        acc = acc['accuracy']
    out = {
        'gpu': kern['gpu'],
        'proved': {
            'module': 'STCQuant/SignedDigitDot.lean',
            'theorems': [
                'signed_digit_unique', 'odd_int8_unique', 'sdVal_odd', 'sdVal_injective',
                'even_not_sdVal', 'xor_popc_identity', 'two_mul_weight',
                'signed_digit_dot_expansion', 'signed_digit_dot_xorpopc',
                'signed_digit_dot_block_128', 'plane_count_comparison',
                'signed_digit_plane_products'],
            'summary': (
                'Odd 8-digit activations in [-255,255] have unique signed-digit '
                'representations; XOR-popcount identity exact; STC2 2*w expansion over '
                '4 bipolar character planes exact; 32 XOR-popc products vs 56 AND-popc '
                'plus block-sum correction.'),
            'axioms': ['propext', 'Classical.choice', 'Quot.sound'],
        },
        'measured': {
            'accuracy': acc,
            'kernel': kern,
        },
        'open': [
            'No fused Triton signed-digit quantizer/plane emitter is implemented; '
            'benchmark timing covers the GEMV kernel only and plane packing uses torch.',
            'End-to-end receipts, chat QA and model logits were not run for the odd '
            'signed-digit activation path.',
            'Kernel is verified against integer weights and odd activations; quality on '
            'full-model output remains measured only by local expert-output rel L2.',
        ],
        'exactness_label': (
            'kernel exact for its quantized inputs (integer identity, fp32 accumulation '
            'rounding ~1e-7 vs fp64 oracle); activation quantizer change is lossy '
            'relative to fp32 and has max output error ratio '
            f"{acc.get('stop_check', {}).get('max_output_error_ratio', 'n/a')} vs current int8"),
        'gain_class': gain_class,
        'ms_per_token_40_layers': {
            'xorpopc_signed_digit': round(total_new, 4),
            'andpopc_current_int8': round(total_cur, 4),
            'saved': round(saved, 4),
            'class_bounds': {'large': '>=0.5', 'medium': '0.2-0.5', 'small': '<0.2'},
        },
    }
    with open(acc_path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('exactness_label', 'gain_class', 'ms_per_token_40_layers')},
                     indent=1), flush=True)


if __name__ == '__main__':
    main()

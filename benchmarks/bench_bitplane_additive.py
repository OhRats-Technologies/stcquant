#!/usr/bin/env python3
"""Additive four-level bit-plane STC2 expert GEMV: integer-oracle exactness and CUDA-graph timing.

Two kernels in patches/stc2_bitplane_additive.cu evaluate the same (a, u) packed codes and
int8 activation planes as patches/stc2_bitplane_mma.cu on the same GPU buffers:
  additive4: LUT (0, 49, 78, 127), c0 = 0, four planes {a, b, sa, sb}.
  additive5: LUT (1, 49, 79, 127), c0 = 1, five planes {a, b, s, sa, sb} plus sum(x).
The deployed table {12, 41, 72, 127} uses seven planes {a, b, ab, s, sa, sb, sab}.
Both additive kernels use the measured scale 1.7784 / 127 (0.96 times the deployed 1.8525
maximum). The oracle decodes (a, u) to integer weights in torch, independent of the CUDA
kernel, and evaluates the same integer dot product and fp16 header scale in float64.

  flock /tmp/stcquant_gpu.lock env PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_bitplane_additive.py
"""
import ctypes
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'patches', 'stc2_bitplane_additive.cu')
SO = os.path.expanduser('~/.cache/stc2_swar/libstc2_bitplane_additive.so')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'additive_kernel_qwen4.json')

DEPLOYED_MAG = torch.tensor([12, 41, 72, 127], dtype=torch.float64)
DEPLOYED_SCALE = 1.8525 / 127.0
ADD_MAG4 = torch.tensor([0, 49, 78, 127], dtype=torch.float64)
ADD_MAG5 = torch.tensor([1, 49, 79, 127], dtype=torch.float64)
ADD_SCALE = 1.7784 / 127.0


def load_additive_lib():
    os.makedirs(os.path.dirname(SO), exist_ok=True)
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(SRC):
        subprocess.run(['nvcc', '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', SRC, '-o', SO],
                       check=True)
    L = ctypes.CDLL(SO)
    args = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    L.launch_stc2_bitplane_additive4.argtypes = args
    L.launch_stc2_bitplane_additive5.argtypes = args
    return L


def additive_linear(L, XP, XS, Xsc, stack, eid, shape, variant):
    A, U, H = stack
    M, K = shape
    W = eid.numel()
    OFF = rq._off_tensor(A.shape[0], K // 128, M, XP.device)
    Y = torch.empty((W, M), dtype=torch.float32, device=XP.device)
    fn = (L.launch_stc2_bitplane_additive4 if variant == 4
          else L.launch_stc2_bitplane_additive5)
    fn(A.data_ptr(), U.data_ptr(), H.data_ptr(), OFF.data_ptr(), eid.data_ptr(),
       XP.data_ptr(), XS.data_ptr(), Xsc.data_ptr(), Y.data_ptr(), M, K // 128, W, 1,
       torch.cuda.current_stream().cuda_stream)
    return Y


def bits(w):
    sh = torch.arange(32, device=w.device)
    b = (w.unsqueeze(-1) >> sh) & 1
    return b.movedim(-3, -2).reshape(*w.shape[:-2], w.shape[-1], 128)


@torch.no_grad()
def oracle_weights(A, U, H, e, M, KB, mag, scale_mul):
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
    w = (1 - 2 * sb).double() * mag.to(A.device)[ab + 2 * bb]
    scale = (h & 0xFFFF).to(torch.int16).view(torch.float16).double() * scale_mul
    return w.permute(1, 0, 2), scale.t()


def graph_us(fn, reps=200):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float('inf')
    for _ in range(5):
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1000.0 / reps)
    return best


def timed(fn, rounds=3):
    vals = sorted(graph_us(fn) for _ in range(rounds))
    return vals[rounds // 2], vals


def main():
    dev = torch.device('cuda')
    rq.load_swar_lib()
    L = load_additive_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    model = rq.load_model(md, dev, vision=False).eval()
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    ex = lm.layers[int(os.environ.get('LAYER', '20'))].mlp.experts
    torch.manual_seed(0)
    res = {
        'gpu': torch.cuda.get_device_name(0),
        'layer': int(os.environ.get('LAYER', '20')),
        'deployed_lut': [12, 41, 72, 127],
        'deployed_planes': 7,
        'additive4_lut': [0, 49, 78, 127],
        'additive4_planes': 4,
        'additive5_lut': [1, 49, 79, 127],
        'additive5_planes': 5,
        'additive_scale': ADD_SCALE,
    }
    for name, stack, (M, K) in (('gate_up', ex.gate_up_stack, (1024, 2048)),
                                ('down', ex.down_stack, (2048, 512))):
        A, U, H = stack
        KB, W = K // 128, 8
        eid = torch.randperm(A.shape[0], device=dev)[:W].to(torch.int32).contiguous()
        x = torch.randn(W, K, device=dev, dtype=torch.bfloat16)
        XP, XS, Xsc = rq.rotate128_quantize_int8(x.float(), rq.SIGNS, planes=True)
        Xq, Xsc2 = rq.rotate128_quantize_int8(x.float(), rq.SIGNS)
        assert torch.equal(Xsc, Xsc2)
        q = Xq.contiguous().view(torch.int8).reshape(W, KB, 128).double()
        Y_cur = rq.bitplane_linear(XP, XS, Xsc, stack, eid, (M, K))
        Y4 = additive_linear(L, XP, XS, Xsc, stack, eid, (M, K), 4)
        Y5 = additive_linear(L, XP, XS, Xsc, stack, eid, (M, K), 5)
        Yref = {k: torch.empty((W, M), dtype=torch.float64, device=dev)
                for k in ('deployed', 'additive4', 'additive5')}
        for i in range(W):
            e = int(eid[i])
            for key, mag, scm in (('deployed', DEPLOYED_MAG, DEPLOYED_SCALE),
                                  ('additive4', ADD_MAG4, ADD_SCALE),
                                  ('additive5', ADD_MAG5, ADD_SCALE)):
                w, sc = oracle_weights(A, U, H, e, M, KB, mag, scm)
                t = torch.einsum('mkc,kc->mk', w, q[i])
                Yref[key][i] = (t * sc * Xsc[i].double()).sum(1)
        rel_cur = float((Y_cur.double() - Yref['deployed']).norm() / Yref['deployed'].norm())
        rel4 = float((Y4.double() - Yref['additive4']).norm() / Yref['additive4'].norm())
        rel5 = float((Y5.double() - Yref['additive5']).norm() / Yref['additive5'].norm())
        us_cur, runs_cur = timed(lambda: rq.bitplane_linear(XP, XS, Xsc, stack, eid, (M, K)))
        us4, runs4 = timed(lambda: additive_linear(L, XP, XS, Xsc, stack, eid, (M, K), 4))
        us5, runs5 = timed(lambda: additive_linear(L, XP, XS, Xsc, stack, eid, (M, K), 5))
        r = {
            'shape': [M, K], 'experts': W,
            'rel_err_vs_int_oracle': {
                'deployed_current_kernel': rel_cur,
                'additive4': rel4,
                'additive5': rel5,
            },
            'us_gemv_only': {
                'deployed_7plane': round(us_cur, 3),
                'additive4_4plane': round(us4, 3),
                'additive5_5plane': round(us5, 3),
            },
            'us_gemv_only_rounds': {
                'deployed_7plane': [round(v, 3) for v in runs_cur],
                'additive4_4plane': [round(v, 3) for v in runs4],
                'additive5_5plane': [round(v, 3) for v in runs5],
            },
            'speedup_vs_current': {
                'additive4': round(us_cur / us4, 4),
                'additive5': round(us_cur / us5, 4),
            },
            'mma_reduction_fraction': {
                'additive4': round(1.0 - 4.0 / 7.0, 4),
                'additive5': round(1.0 - 5.0 / 7.0, 4),
            },
        }
        res[name] = r
        print(name, json.dumps(r), flush=True)
    layers = 40
    us = {k: res[k]['us_gemv_only'] for k in ('gate_up', 'down')}
    res['implied_routed_expert_ms_per_token_40_layers'] = {
        key: round(layers * (us['gate_up'][key] + us['down'][key]) / 1000.0, 4)
        for key in ('deployed_7plane', 'additive4_4plane', 'additive5_5plane')
    }
    cur_ms = res['implied_routed_expert_ms_per_token_40_layers']['deployed_7plane']
    for key in ('additive4_4plane', 'additive5_5plane'):
        ms = res['implied_routed_expert_ms_per_token_40_layers'][key]
        res['implied_routed_expert_ms_per_token_40_layers'][f'{key}_delta_ms'] = round(
            ms - cur_ms, 4)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

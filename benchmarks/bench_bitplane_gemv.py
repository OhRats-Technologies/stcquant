#!/usr/bin/env python3
"""Bit-plane STC2 expert GEMV on real Qwen4 codes: exactness against a torch integer oracle
and CUDA-graph timing.

Decode shapes from one MoE layer: 8 routed experts, gate_up (M=1024, K=2048) and
down (M=2048, K=512). The runner has already relabelled the codes to (a, u) at load.
The oracle decodes (a, u) to integer weights in torch (controller form, independent of the
CUDA kernel) and forms sum_kb w_sc x_sc (W_int . q) in float64 from the same int8
activations; the kernel differs only by fp32 accumulation rounding.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_bitplane_gemv.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import run_qwen4_stc2_local as rq  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAG = torch.tensor([12, 41, 72, 127], dtype=torch.float64)


def bits(w):
    """(..., 4, M) uint32 words as int64 -> (..., M, 128) bits in weight order."""
    sh = torch.arange(32, device=w.device)
    b = (w.unsqueeze(-1) >> sh) & 1                      # (..., 4, M, 32)
    return b.movedim(-3, -2).reshape(*w.shape[:-2], w.shape[-1], 128)


@torch.no_grad()
def oracle_weights(A, U, H, e, M, KB):
    """Integer weights (M, KB, 128) and scales (M, KB) of expert e from the (a, u) layout."""
    m32 = 0xFFFFFFFF
    a = A[e].reshape(KB, 4, M).to(torch.int64) & m32
    u = U[e].reshape(KB, 4, M).to(torch.int64) & m32
    h = H[e].reshape(KB, M).to(torch.int64) & m32
    prev = torch.empty_like(u)
    prev[:, 0] = ((h >> 16) & 15) << 28
    prev[:, 1:] = u[:, :-1]
    fl = lambda k: ((u << k) | (prev >> (32 - k))) & m32   # u_{t-k}
    b = a ^ u ^ fl(3) ^ fl(4)
    s = a ^ fl(1) ^ fl(2) ^ fl(3)
    ab, bb, sb = bits(a), bits(b), bits(s)               # (KB, M, 128)
    w = (1 - 2 * sb).double() * MAG.to(A.device)[ab + 2 * bb]
    scale = (h & 0xFFFF).to(torch.int16).view(torch.float16).double() * (1.8525 / 127.0)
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


def main():
    dev = torch.device('cuda')
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    md = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
    model = rq.load_model(md, dev, vision=False).eval()
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    ex = lm.layers[int(os.environ.get('LAYER', '20'))].mlp.experts
    torch.manual_seed(0)
    res = {'gpu': torch.cuda.get_device_name(0)}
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
        Y = rq.bitplane_linear(XP, XS, Xsc, stack, eid, (M, K))
        Yref = torch.empty((W, M), dtype=torch.float64, device=dev)
        for i in range(W):
            w, sc = oracle_weights(A, U, H, int(eid[i]), M, KB)
            t = torch.einsum('mkc,kc->mk', w, q[i])      # exact integers in float64
            Yref[i] = (t * sc * Xsc[i].double()).sum(1)
        rel = float((Y.double() - Yref).norm() / Yref.norm())
        fused = lambda: rq.expert_linear(x, stack, eid, (M, K))
        kernel = lambda: rq.bitplane_linear(XP, XS, Xsc, stack, eid, (M, K))
        r = {'shape': [M, K], 'experts': W, 'rel_err_vs_int_oracle': rel,
             'us_quantize_planes_plus_gemv': round(graph_us(fused), 2),
             'us_gemv_only': round(graph_us(kernel), 2)}
        res[name] = r
        print(name, json.dumps(r), flush=True)
    path = os.path.join(ROOT, 'benchmarks', 'results', 'bitplane_gemv_3090.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()

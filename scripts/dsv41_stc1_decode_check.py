#!/usr/bin/env python3
"""Decode-correctness and distortion check for dsv41_local/stc-1.0 against stc2-2.19 tensors.

Dense: stc-1.0 rANS decode (runner parameters) vs the exact FP8 E4M3 weight in stc2-2.19.
Routed expert: stc-1.0 rANS decode vs stc2-2.19 STC2 decode of the same matrix (both lossy codes
of one original). Prints NMSE = ||a - b||^2 / ||b||^2 and cosine.
"""
import glob
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from safetensors import safe_open

from hf_job_dsv41_eval_e2e import dequant_mxfp8
from stcquant import apply_inverse_transform, make_rht_signs
from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate
from stcquant.fused_attention import STCQuantTurboCodec


def index(d):
    idx = {}
    for fp in sorted(glob.glob(os.path.join(d, '*.safetensors'))):
        with open(fp, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            for k in json.loads(fh.read(n)):
                idx[k] = fp
    return idx


def get(idx, k):
    with safe_open(idx[k], framework='pt', device='cpu') as f:
        return f.get_tensor(k)


def stats(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return {"nmse": round(float((a - b).square().sum() / b.square().sum()), 5),
            "cos": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 5)}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else 'dsv41_local'
    out = sys.argv[2] if len(sys.argv) > 2 else None
    dev = torch.device('cuda')
    i1, i2 = index(os.path.join(root, 'stc-1.0')), index(os.path.join(root, 'stc2-2.19'))
    s256 = make_rht_signs(256, seed=42, device=dev)
    s128 = make_rht_signs(128, seed=42, device=dev)
    dense_c = GibbsRANSCodec(256, find_kmax_for_rate(256, 2.50)[0], nu=4, q_bits=8, l_bits=16, device=dev)
    routed_c = GibbsRANSCodec(256, find_kmax_for_rate(256, 0.80)[0], nu=4, q_bits=8, l_bits=16, device=dev)
    stc2 = STCQuantTurboCodec(D=128, device=dev)

    def rans(idx, base, codec):
        sl, sc, sh = get(idx, base + '.rans_slots').to(dev), get(idx, base + '.rans_scale').to(dev), get(idx, base + '.shape').tolist()
        dec = codec.decode_reconstruct_gpu(sl, torch.ones((sl.shape[0],), dtype=torch.int8, device=dev), sc)
        return apply_inverse_transform(dec, s256).reshape(sh[0], sh[1])

    res = {}
    for L in (5, 30):
        for name in ('attn.wq_b', 'attn.wo_b', 'ffn.shared_experts.w1'):
            base = f'layers.{L}.{name}'
            if base + '.rans_slots' not in i1:
                continue
            ref = dequant_mxfp8(get(i2, base + '.weight'), get(i2, base + '.scale'), device=dev).float()
            res[f'dense {base}'] = stats(rans(i1, base, dense_c), ref)
        for e in (0, 200):
            base = f'layers.{L}.ffn.experts.{e}.w1'
            sh = get(i2, base + '.shape').tolist()
            dec2 = _decode_stc2_block_vectorized(stc2, get(i2, base + '.stc2_m').to(dev),
                                                 get(i2, base + '.stc2_scale').to(dev), get(i2, base + '.stc2_s0').to(dev))
            w2 = apply_inverse_transform(dec2, s128).reshape(sh[0], sh[1]).float()
            res[f'expert {base} stc1 vs stc2'] = stats(rans(i1, base, routed_c), w2)
    for k, v in res.items():
        print(k, v, flush=True)
    if out:
        with open(out, 'w') as f:
            json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()

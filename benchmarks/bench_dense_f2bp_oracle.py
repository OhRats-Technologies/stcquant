#!/usr/bin/env python3
"""Single-variable oracle: Two-stage residual F2BP(nu=6, 2+2 = 4.016 bpw) and
three-stage F2BP(2+2+2 = 6.023 bpw) on Qwen4-35B-A3B's 311 BF16 dense linears.

Exact same model, 311 dense linears, and 271 held-out tokens as
benchmarks/bench_dense_int8_oracle.py (where int8 gets kl_mean = 0.01748 and
int4r gets kl_mean = 0.08916).
"""
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import bench_f2bp_vs_stc2 as bv
import run_qwen4_stc2_local as rq
import bench_dense_int8_oracle as dbo


def largest_pow2_divisor(n: int, cap: int = 2048) -> int:
    b = n & -n
    while b > cap:
        b //= 2
    return b


@torch.no_grad()
def fwht_gpu(x: torch.Tensor) -> torch.Tensor:
    """In-place-style normalized FWHT along last dim (power of 2)."""
    n = x.shape[-1]
    out = x
    h = 1
    while h < n:
        out = out.view(*x.shape[:-1], -1, 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        h *= 2
    return out * (n ** -0.5)


_RHT_SIGNS = {}


def get_rht_signs(n: int, device: torch.device):
    key = (n, device)
    if key not in _RHT_SIGNS:
        gen = torch.Generator(device='cpu').manual_seed(7 + n)
        s1 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        s2 = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.float32) * 2.0 - 1.0).to(device)
        _RHT_SIGNS[key] = (s1, s2)
    return _RHT_SIGNS[key]


@torch.no_grad()
def rht_fwd(w: torch.Tensor, b: int) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, w.device)
    y = w.reshape(-1, b)
    y = fwht_gpu(y * s1)
    y = fwht_gpu(y * s2)
    return y.reshape_as(w)


@torch.no_grad()
def rht_inv(y: torch.Tensor, b: int) -> torch.Tensor:
    s1, s2 = get_rht_signs(b, y.device)
    w = y.reshape(-1, b)
    w = fwht_gpu(w) * s2
    w = fwht_gpu(w) * s1
    return w.reshape_as(y)


@torch.no_grad()
def f2bp_multistage_roundtrip(w_cpu: torch.Tensor, dst_gpu: torch.Tensor, kern, stages: int = 2, D_c_max: int = 512):
    """Stream row slices from CPU BF16 `w_cpu` -> GPU RHT -> `stages` cascaded F2BP(nu=6)
    -> inverse RHT -> `dst_gpu` so peak extra VRAM stays under 150 MiB even for lm_head."""
    N, K = w_cpu.shape
    dev = dst_gpu.device
    b = largest_pow2_divisor(K, cap=2048)
    D_c = min(D_c_max, b)
    if D_c < 16 or (K % D_c) != 0:
        err = ref = 0.0
        for r0 in range(0, N, 8192):
            r1 = min(N, r0 + 8192)
            w = w_cpu[r0:r1].to(dev, dtype=torch.float32)
            s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
            q = (w / s).round().clamp(-127, 127) * s
            err += float((q - w).pow(2).sum())
            ref += float(w.pow(2).sum())
            dst_gpu[r0:r1].copy_(q.to(dst_gpu.dtype))
        return err / max(ref, 1e-30), 8.0

    _, _, _, lvt = kern
    C = K // D_c
    row_step = max(1, min(8192, 16384 // C))
    err = ref = 0.0

    for r0 in range(0, N, row_step):
        r1 = min(N, r0 + row_step)
        nr = r1 - r0
        w_sub = w_cpu[r0:r1].to(dev, dtype=torch.float32)
        Wr = rht_fwd(w_sub, b)
        res = Wr.clone()
        rec = torch.zeros_like(Wr)
        for _st in range(stages):
            rms = res.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
            Xn = (res / rms).reshape(nr * C, D_c).contiguous()
            _p, _sc, yo = bv.uncoded_encode_gpu(Xn, kern)
            U = lvt[yo.t().long()].reshape(nr, K)
            sc = (res * U).sum(dim=1, keepdim=True) / U.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-12)
            sc16 = sc.to(torch.float16).to(torch.float32)
            delta = sc16 * U
            rec += delta
            res -= delta
        err += float((Wr - rec).pow(2).sum())
        ref += float(Wr.pow(2).sum())
        dst_gpu[r0:r1].copy_(rht_inv(rec, b).to(dst_gpu.dtype))

    bpw = stages * (2.0 + 16.0 / K)
    return err / max(ref, 1e-30), bpw


@torch.no_grad()
def eval_kl(model, tok, ref_logits_list, device):
    kls = []
    top1_ok = 0
    tot = 0
    nlls = []
    for text, ref_logp in zip(dbo.HELDOUT, ref_logits_list):
        ids = tok(text, return_tensors='pt').input_ids.to(device)
        out = model(ids).logits[0, :-1].float()
        logp = torch.log_softmax(out, dim=-1)
        p_ref = ref_logp.exp()
        kl = (p_ref * (ref_logp - logp)).sum(dim=-1)
        kls.append(kl.cpu())
        top1_ok += int((out.argmax(-1) == ref_logp.argmax(-1)).sum())
        tgt = ids[0, 1:]
        nlls.append(-logp[torch.arange(tgt.numel(), device=device), tgt].cpu())
        tot += tgt.numel()
    all_kl = torch.cat(kls)
    all_nll = torch.cat(nlls)
    return dict(
        tokens=tot,
        kl_mean=float(all_kl.mean()),
        kl_p99=float(torch.quantile(all_kl, 0.99)),
        kl_max=float(all_kl.max()),
        top1=top1_ok / tot,
        nll=float(all_nll.mean()),
    )


def main():
    dev = torch.device("cuda")
    d = json.load(open("benchmarks/results/f2bp_vs_stc2_structured.json"))
    c6 = {r["code"]: r for r in d["uncoded_viterbi_confirm"]["results"]}["nu6_400"]
    m6 = np.array(c6["masks"], dtype=np.uint32)
    lv6 = np.array(c6["levels"], dtype=np.float64)
    kern6 = bv.uncoded_triton_kernel(m6, lv6, 14)

    print("Loading Qwen4-35B-A3B-STCQuant (BF16 dense linears)...", flush=True)
    model_dir = os.path.expanduser("~/models/Qwen4-35B-A3B-STCQuant")
    rq.load_swar_lib()
    rq.SIGNS = rq.make_rht_signs(128, seed=42, device=dev)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = rq.load_model(model_dir, dev, vision=False)
    model.eval()

    # Collect BF16 reference logits on HELDOUT
    ref_logps = []
    ref_nlls = []
    with torch.no_grad():
        for text in dbo.HELDOUT:
            ids = tok(text, return_tensors='pt').input_ids.to(dev)
            out = model(ids).logits[0, :-1].float()
            lp = torch.log_softmax(out, dim=-1)
            ref_logps.append(lp)
            tgt = ids[0, 1:]
            ref_nlls.append(-lp[torch.arange(tgt.numel(), device=dev), tgt].cpu())
    ref_nll = float(torch.cat(ref_nlls).mean())
    print(f"BF16 dense baseline: nll={ref_nll:.5f} ({sum(x.shape[0] for x in ref_logps)} tokens)", flush=True)

    # Identify all 311 dense linears matching bench_dense_int8_oracle.py
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and dbo.SELECT.search(name):
            targets.append((name, mod))
    print(f"Found {len(targets)} target dense linears, total weights={sum(m.weight.numel() for _, m in targets)/1e9:.4f}B", flush=True)

    # Save BF16 weights on CPU so we can test multiple configs cleanly
    orig_w = {name: mod.weight.data.cpu().clone() for name, mod in targets}

    configs = [
        ("F2BP_2stage_all",      2, False, False),  # 4.016 bpw on all 311 dense linears
        ("F2BP_2stage_nolmhead", 2, True,  False),  # 4.016 bpw on 310 dense linears, int8/bf16 lm_head
        ("F2BP_2stage_l0_lm",    2, True,  True),   # 4.016 bpw + keep layer 0 & lm_head
        ("F2BP_3stage_all",      3, False, False),  # 6.023 bpw on all 311 dense linears
    ]
    results = {"ref_nll": ref_nll, "n_linears": len(targets), "configs": {}}

    for cname, stages, skip_lm, skip_l0 in configs:
        t0 = time.perf_counter()
        tot_w = 0
        tot_bits = 0.0
        nmses = []
        for name, mod in targets:
            w_cpu = orig_w[name]
            is_lm = name.endswith("lm_head")
            is_l0 = ".layers.0." in name
            if (skip_lm and is_lm) or (skip_l0 and is_l0):
                for r0 in range(0, w_cpu.shape[0], 8192):
                    r1 = min(w_cpu.shape[0], r0 + 8192)
                    w_gpu = w_cpu[r0:r1].to(dev, dtype=torch.float32)
                    s = w_gpu.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
                    q = ((w_gpu / s).round().clamp(-127, 127) * s).to(mod.weight.dtype)
                    mod.weight.data[r0:r1].copy_(q)
                tot_w += w_cpu.numel()
                tot_bits += w_cpu.numel() * 8.0
                continue
            nmse, bpw = f2bp_multistage_roundtrip(w_cpu, mod.weight.data, kern6, stages=stages, D_c_max=512)
            tot_w += w_cpu.numel()
            tot_bits += w_cpu.numel() * bpw
            nmses.append(nmse)
        enc_s = time.perf_counter() - t0
        m = eval_kl(model, tok, ref_logps, dev)
        avg_bpw = tot_bits / tot_w
        mean_nmse = float(np.mean(nmses))
        m.update(avg_bpw=avg_bpw, mean_nmse=mean_nmse, encode_s=enc_s, dnll=m["nll"] - ref_nll)
        results["configs"][cname] = m
        print(f"  {cname:22s}: avg_bpw={avg_bpw:.3f} | KL={m['kl_mean']:.5f} (p99={m['kl_p99']:.4f}) | "
              f"top1={m['top1']*100:5.2f}% | dNLL={m['dnll']:+.5f} | nmse={mean_nmse:.5f} | enc={enc_s:.2f}s", flush=True)

    out_path = "benchmarks/results/dense_f2bp_oracle_qwen4.json"
    json.dump(results, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

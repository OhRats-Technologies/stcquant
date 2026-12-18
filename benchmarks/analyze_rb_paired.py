"""Paired per-token readout of the Solver-34G rb variants from the saved layer-39 checkpoint (CPU only).

Block bootstrap (64-token blocks, 5,000 resamples) on matched rows 1024..2046.
Writes benchmarks/results/qwen4_solver34g_rb_paired.json.
"""
import sys, torch, numpy as np, torch.nn.functional as F
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import Qwen4StreamingHarness
torch.set_num_threads(16)
h = Qwen4StreamingHarness(device="cpu")
d = torch.load(f"{ROOT}/artifacts/solver34g/ckpt/layer_39.pt", map_location="cpu", weights_only=False)["h_states"]
names = ["base","rb_0.03","rb_0.05","rb_0.08"]
out = {}
with torch.no_grad():
    for n in names:
        kl, t1, nll = [], [], []
        for ci in range(2):
            x = h.model.model.hyper_connection_mixer(d[n][ci].float().to(h.model.lm_head.weight.dtype))
            q = h.model.lm_head(x)[0, 1024:2047].float()
            r = h.ref_logits[ci][1024:2047].float()
            t = h.targets[ci][1024:2047].long()
            lp, lq = F.log_softmax(r,-1), F.log_softmax(q,-1)
            kl.append((lp.exp()*(lp-lq)).sum(-1)); t1.append((r.argmax(-1)==q.argmax(-1)).float())
            nll.append(-lq.gather(-1,t[:,None])[:,0])
        out[n] = {k: torch.cat(v).numpy() for k,v in zip(("kl","t1","nll"),(kl,t1,nll))}
        print(n, out[n]["kl"].mean(), out[n]["t1"].mean(), np.exp(out[n]["nll"].mean()), flush=True)

# paired stats vs base: block bootstrap (blocks of 64 tokens) for autocorrelation
res = {"readout": "cpu_fp32", "block": 64, "means": {n: {k: float(out[n][k].mean()) for k in ("kl","t1")} for n in names}, "paired": []}
rng = np.random.default_rng(0); B=64; N=len(out["base"]["kl"]); nb=N//B
for n in names[1:]:
    for k in ("kl","t1"):
        dlt = out[n][k][:nb*B]-out["base"][k][:nb*B]; blk = dlt.reshape(nb,B).mean(1)
        bs = np.array([blk[rng.integers(0,nb,nb)].mean() for _ in range(5000)])
        res["paired"].append({"a": n, "b": "base", "metric": k, "delta": float(dlt.mean()), "ci95": [float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))]})
        print(f"{n} d{k} vs base = {dlt.mean():+.5f}  95%CI [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}]")
    a=out[n]["t1"]; b=out["base"]["t1"]; print(f"   top1 discordant: gain {int(((a==1)&(b==0)).sum())} loss {int(((a==0)&(b==1)).sum())}")
for a_,b_ in (("rb_0.03","rb_0.05"),("rb_0.03","rb_0.08")):
    for k in ("kl","t1"):
        dlt = out[a_][k][:nb*B]-out[b_][k][:nb*B]; blk=dlt.reshape(nb,B).mean(1)
        bs = np.array([blk[rng.integers(0,nb,nb)].mean() for _ in range(5000)])
        res["paired"].append({"a": a_, "b": b_, "metric": k, "delta": float(dlt.mean()), "ci95": [float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))]})
        print(f"{a_}-{b_} d{k} = {dlt.mean():+.5f}  95%CI [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}]")
import json; json.dump(res, open(f"{ROOT}/benchmarks/results/qwen4_solver34g_rb_paired.json","w"), indent=1)

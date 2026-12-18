"""Score the calibrated-routing configs against the in-run BF16 path (same kernels).

The stored reference logits come from a different attention-kernel build; the in-run
BF16 path differs from them by KL ~0.024, the same size as the routing-flip floor.
Reads artifacts/calibrated_routing_34g/latest.pt and writes
benchmarks/results/qwen4_calibrated_routing_34g_inrun.json.
"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from benchmarks.bench_f2bp_dynamic_qwen4 import Qwen4StreamingHarness

@torch.no_grad()
def main():
    h = Qwen4StreamingHarness(); dev = h.device
    for mk in h.dense_linear_names + h.embed_lmhead_names:
        h._set_trunk_param(mk, h.trunk_orig_cpu[mk].to(dev))
    ck = torch.load(os.path.join(ROOT, "artifacts/calibrated_routing_34g/latest.pt"), map_location="cpu", weights_only=False)
    assert ck["layer"] == 39
    S = ck["h_states"]; names = [n for n in S if n != "bf16"]
    logits = lambda n, ci: h.model.lm_head(h.model.model.hyper_connection_mixer(S[n][ci].to(dev)))[0, 1024:2047].float()
    arr = {n: {"kl": [], "t1": []} for n in names}
    for ci in range(len(h.chunks)):
        lp = F.log_softmax(logits("bf16", ci), -1); am = lp.argmax(-1)
        for n in names:
            lq = F.log_softmax(logits(n, ci), -1)
            arr[n]["kl"].append((lp.exp() * (lp - lq)).sum(-1).cpu()); arr[n]["t1"].append((lq.argmax(-1) == am).float().cpu())
    arr = {n: {m: torch.cat(v).numpy() for m, v in d.items()} for n, d in arr.items()}
    res = {"reference": "in-run BF16 path", "means": {n: {m: float(v.mean()) for m, v in d.items()} for n, d in arr.items()}, "paired": []}
    for n in names:
        print(f"  {n:13s} KL={arr[n]['kl'].mean():.5f} Top1={arr[n]['t1'].mean()*100:6.2f}%")
    rng = np.random.default_rng(0); B = 64; nb = len(arr["base"]["kl"]) // B
    for a, b in [("rb_0.03", "base"), ("cal_oracle", "base"), ("cal_shadow", "base"), ("cal_recursion", "base"),
                 ("cal_oracle", "rb_0.03"), ("cal_shadow", "rb_0.03"), ("cal_shadow", "cal_oracle")]:
        for m in ("kl", "t1"):
            dl = arr[a][m][:nb * B] - arr[b][m][:nb * B]; blk = dl.reshape(nb, B).mean(1)
            bs = np.array([blk[rng.integers(0, nb, nb)].mean() for _ in range(5000)])
            ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            res["paired"].append({"a": a, "b": b, "metric": m, "delta": float(dl.mean()), "ci95": ci})
            print(f"  {a}-{b} d{m}={dl.mean():+.5f} CI[{ci[0]:+.5f},{ci[1]:+.5f}]")
    json.dump(res, open(os.path.join(ROOT, "benchmarks/results/qwen4_calibrated_routing_34g_inrun.json"), "w"), indent=1)

if __name__ == "__main__":
    main()

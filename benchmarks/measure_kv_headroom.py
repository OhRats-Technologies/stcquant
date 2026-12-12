"""
Measure information-theoretic headroom left in KV-cache quantization (no quantizer runs).

For every layer and KV head we accumulate second moments of
  K (pre-RoPE and post-RoPE), V, the grouped query second moment Sigma_q (post-RoPE),
  lag-1 cross moments (temporal redundancy), and the Value output metric M_V = sum_h W_O,h^T W_O,h.
Gains are reported under the Gaussian reverse water-filling model at R = 2, 3, 4 bits/coord,
relative to the OPQuant baseline model: a flat (rotated) spectrum quantized with equal rates.

  spectral   : flat(tr S / d) vs reverse water-filling on eig(S)              [MSE]
  mean       : eig(S) vs eig(C) (C = centered covariance, mean stored once)    [MSE]
  metric     : flat(tr S tr M / d^2) vs eig(M^1/2 S M^1/2)                      [task metric]
  temporal   : eig(C) vs eig(C - C1 C^-1 C1^T)  (lag-1 linear prediction)       [MSE]
  nongauss   : exp(2 * mean negentropy) in whitened KLT coordinates (approx.)   [entropy power]
All gains are upper estimates under the Gaussian high-rate model; realized gains will be smaller.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WIKITEXT_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
RATES = (2.0, 3.0, 4.0)


def rwf(lam, R):
    """Gaussian reverse water-filling: per-coordinate distortion at R bits/coord."""
    lam = np.clip(np.asarray(lam, dtype=np.float64), 1e-30, None)
    n = lam.size
    target = n * R
    lo, hi = math.log(lam.min()) - 60.0, math.log(lam.max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        th = math.exp(mid)
        rate = np.sum(np.maximum(0.0, 0.5 * np.log2(lam / th)))
        if rate > target:
            lo = mid
        else:
            hi = mid
    th = math.exp(0.5 * (lo + hi))
    return float(np.sum(np.minimum(th, lam)) / n)


def flat(v, R):
    return float(v * 4.0 ** (-R))


def db(x):
    return 10.0 * math.log10(x)


def rope(x, cos, sin):
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--n-seq", type=int, default=2)
    ap.add_argument("--skip-first", type=int, default=1, help="exclude attention-sink positions")
    ap.add_argument("--sample-stride", type=int, default=4)
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    cfg = model.config
    L, nH, kvH = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    g = nH // kvH
    rot = model.model.rotary_emb
    inv_freq = rot.inv_freq.to(dev, torch.float32)
    att_scale = float(getattr(rot, "attention_scaling", 1.0))
    print(f"{args.model}: L={L} nH={nH} kvH={kvH} d={d}", flush=True)

    f64 = dict(device=dev, dtype=torch.float64)
    acc = {k: torch.zeros(L, kvH, d, d, **f64) for k in ("Kpre", "Kpost", "V", "Qpost", "K1", "V1")}
    mu = {k: torch.zeros(L, kvH, d, **f64) for k in ("Kpre", "Kpost", "V")}
    samples = {k: [[] for _ in range(L)] for k in ("Kpost", "V")}
    counts = {"tok": 0, "pair": 0}
    cur = {}

    def grab(name, li):
        def hook(mod, inp, out):
            cur[(name, li)] = out.detach()
        return hook

    hooks = []
    for li, layer in enumerate(model.model.layers):
        at = layer.self_attn
        qsrc = getattr(at, "q_norm", None) or at.q_proj
        ksrc = getattr(at, "k_norm", None) or at.k_proj
        hooks += [qsrc.register_forward_hook(grab("q", li)), ksrc.register_forward_hook(grab("k", li)),
                  at.v_proj.register_forward_hook(grab("v", li))]

    rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    text = "\n\n".join(r["text"] for r in rows if r["text"].strip())
    ids = tok.encode(text, add_special_tokens=False)[: args.seq_len * args.n_seq]
    t0 = time.time()
    s0 = args.skip_first
    for si in range(args.n_seq):
        inp = torch.tensor([ids[si * args.seq_len:(si + 1) * args.seq_len]], device=dev)
        T = inp.shape[1]
        pos = torch.arange(T, device=dev, dtype=torch.float32)
        fr = torch.outer(pos, inv_freq)
        emb = torch.cat((fr, fr), dim=-1)
        cos, sin = (emb.cos() * att_scale)[:, None, :], (emb.sin() * att_scale)[:, None, :]
        with torch.no_grad():
            model(input_ids=inp, use_cache=False)
        for li in range(L):
            q = cur[("q", li)].reshape(T, nH, d).float()
            k = cur[("k", li)].reshape(T, kvH, d).float()
            v = cur[("v", li)].reshape(T, kvH, d).float()
            qp, kp = rope(q, cos, sin), rope(k, cos, sin)
            sl = slice(s0, T)
            for name, x in (("Kpre", k), ("Kpost", kp), ("V", v)):
                xs = x[sl].double()                          # (T', kvH, d)
                acc[name][li] += torch.einsum("thi,thj->hij", xs, xs)
                mu[name][li] += xs.sum(0)
            qg = qp[sl].double().reshape(-1, kvH, g, d)
            acc["Qpost"][li] += torch.einsum("thgi,thgj->hij", qg, qg) / g
            for name, x in (("K1", k), ("V1", v)):
                xs = x[s0:].double()
                acc[name][li] += torch.einsum("thi,thj->hij", xs[1:], xs[:-1])
            for name, x in (("Kpost", kp), ("V", v)):
                samples[name][li].append(x[sl][:: args.sample_stride].cpu())
        counts["tok"] += T - s0
        counts["pair"] += T - s0 - 1
        cur.clear()
        print(f"  seq {si + 1}/{args.n_seq} done ({time.time() - t0:.1f}s)", flush=True)
    for h in hooks:
        h.remove()

    N, P = counts["tok"], counts["pair"]
    res = {"model": args.model, "tokens": N, "layers": L, "kv_heads": kvH, "head_dim": d, "rates": RATES,
           "skip_first": s0, "per_head": []}
    WO = [layer.self_attn.o_proj.weight.detach().double() for layer in model.model.layers]
    for li in range(L):
        for h in range(kvH):
            S = {k: (acc[k][li, h] / N).cpu().numpy() for k in ("Kpre", "Kpost", "V")}
            m = {k: (mu[k][li, h] / N).cpu().numpy() for k in ("Kpre", "Kpost", "V")}
            Mq = (acc["Qpost"][li, h] / N).cpu().numpy()
            Wh = torch.cat([WO[li][:, (h * g + j) * d:(h * g + j + 1) * d] for j in range(g)], dim=0)
            Mv = sum((WO[li][:, (h * g + j) * d:(h * g + j + 1) * d].T @ WO[li][:, (h * g + j) * d:(h * g + j + 1) * d])
                     for j in range(g)).cpu().numpy()
            entry = {"layer": li, "head": h}
            for name, M in (("K", Mq), ("V", Mv)):
                key = "Kpost" if name == "K" else "V"
                Sx, mx = S[key], m[key]
                C = Sx - np.outer(mx, mx)
                lam_S = np.linalg.eigvalsh(Sx)
                lam_C = np.linalg.eigvalsh(C)
                # metric: eig(M^1/2 S M^1/2) via Cholesky of M (ridge for stability)
                Mr = M + 1e-12 * np.trace(M) / d * np.eye(d)
                Lc = np.linalg.cholesky(Mr)
                lam_MS = np.linalg.eigvalsh(Lc.T @ Sx @ Lc)
                lam_MC = np.linalg.eigvalsh(Lc.T @ C @ Lc)
                # temporal (pre-RoPE frame for keys: RoPE is a known position-dependent rotation)
                tkey = "Kpre" if name == "K" else "V"
                St, mt = (acc[tkey][li, h] / N).cpu().numpy(), (mu[tkey][li, h] / N).cpu().numpy()
                Ct = St - np.outer(mt, mt)
                C1 = (acc[tkey + "1" if tkey == "V" else "K1"][li, h] / P).cpu().numpy() - np.outer(mt, mt)
                Ctr = Ct + 1e-9 * np.trace(Ct) / d * np.eye(d)
                Res = Ct - C1 @ np.linalg.solve(Ctr, C1.T)
                lam_Ct, lam_Res = np.linalg.eigvalsh(Ct), np.linalg.eigvalsh((Res + Res.T) / 2)
                # non-Gaussianity in whitened KLT coordinates of C
                X = torch.cat(samples[key][li], 0)[:, h, :].double().numpy()
                X = X - X.mean(0)
                w, U = np.linalg.eigh(np.cov(X.T) + 1e-12 * np.eye(d))
                Y = (X @ U) / np.sqrt(np.clip(w, 1e-30, None))
                sk = np.mean(Y ** 3, 0)
                ku = np.mean(Y ** 4, 0) - 3.0
                J = sk ** 2 / 12.0 + ku ** 2 / 48.0
                r = {"trS": float(np.trace(Sx)), "mean_energy_frac": float(mx @ mx / np.trace(Sx)),
                     "kurtosis_median": float(np.median(ku)), "nongauss_db": float(db(math.exp(2 * np.mean(J))))}
                for R in RATES:
                    base = flat(np.trace(Sx) / d, R)
                    baseM = flat(np.trace(Sx) * np.trace(M) / d ** 2, R)
                    r[f"R{int(R)}"] = {
                        "spectral_db": db(base / rwf(lam_S, R)),
                        "mean_db": db(rwf(lam_S, R) / rwf(lam_C, R)),
                        "metric_total_db": db(baseM / rwf(lam_MS, R)),
                        "metric_total_centered_db": db(baseM / rwf(lam_MC, R)),
                        "metric_flatness_db": db(np.trace(M) / d / math.exp(np.mean(np.log(np.clip(np.linalg.eigvalsh(Mr), 1e-30, None))))),
                        "temporal_db": db(rwf(lam_Ct, R) / rwf(np.clip(lam_Res, 1e-30, None), R)),
                    }
                entry[name] = r
            res["per_head"].append(entry)

    # aggregate: mean of dB over heads (geometric-mean gain), plus quartiles
    agg = {}
    for name in ("K", "V"):
        agg[name] = {}
        for R in RATES:
            agg[name][f"R{int(R)}"] = {}
            for metric in ("spectral_db", "mean_db", "metric_total_db", "metric_total_centered_db", "metric_flatness_db", "temporal_db"):
                vals = np.array([e[name][f"R{int(R)}"][metric] for e in res["per_head"]])
                agg[name][f"R{int(R)}"][metric] = {"mean": float(vals.mean()), "p25": float(np.percentile(vals, 25)),
                                                    "median": float(np.median(vals)), "p75": float(np.percentile(vals, 75))}
        ng = np.array([e[name]["nongauss_db"] for e in res["per_head"]])
        agg[name]["nongauss_db"] = {"mean": float(ng.mean()), "median": float(np.median(ng))}
        mf = np.array([e[name]["mean_energy_frac"] for e in res["per_head"]])
        agg[name]["mean_energy_frac_median"] = float(np.median(mf))
    res["aggregate"] = agg
    out = Path(__file__).parent / "results" / f"kv_headroom_{args.tag}_3090.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(agg, indent=1))
    print(f"wrote {out} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

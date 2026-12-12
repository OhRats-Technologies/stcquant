"""
Out-of-sample check of the transform-coding headroom.
Transforms are fit on a WikiText calibration split and evaluated on (a) disjoint WikiText articles and
(b) GSM8K text (domain shift). Baselines are centered (OPQuant already applies Key centering).

For each layer/KV head and tensor X in {K (post-RoPE), V} with metric M (Sigma_q for K, W_O^T W_O for V):
  baseline  : flat spectrum tr(C_test) tr(M_test) / d^2, equal rates           (rotation + equal bits)
  klt       : A = U^T (eigvecs of C_train), metric ignored, water-filled rates
  metric    : A = V^T L^T with L L^T = M_train and V eigvecs of L^T C_train L, water-filled rates
Distortion of a fitted A on test data uses the diagonal model D = RWF over {w_i s_i}, with
s_i = (A C_test A^T)_ii and w_i = (A^-T M_test A^-1)_ii (Gaussian, high-resolution, independent coordinates).
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from measure_kv_headroom import WIKITEXT_PARQUET, rwf, flat, db, rope

GSM8K_PARQUET = "/home/fer/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"


def collect(model, ids_list, cfg_info, dev, skip_first=1):
    L, nH, kvH, d, g, inv_freq, att_scale = cfg_info
    f64 = dict(device=dev, dtype=torch.float64)
    S = {k: torch.zeros(L, kvH, d, d, **f64) for k in ("K", "V", "Q")}
    mu = {k: torch.zeros(L, kvH, d, **f64) for k in ("K", "V")}
    cur, n = {}, 0
    hooks = []
    for li, layer in enumerate(model.model.layers):
        at = layer.self_attn
        for nm, mod in (("q", getattr(at, "q_norm", None) or at.q_proj), ("k", getattr(at, "k_norm", None) or at.k_proj), ("v", at.v_proj)):
            hooks.append(mod.register_forward_hook(lambda m, i, o, nm=nm, li=li: cur.__setitem__((nm, li), o.detach())))
    for ids in ids_list:
        inp = torch.tensor([ids], device=dev)
        T = inp.shape[1]
        fr = torch.outer(torch.arange(T, device=dev, dtype=torch.float32), inv_freq)
        emb = torch.cat((fr, fr), -1)
        cos, sin = (emb.cos() * att_scale)[:, None, :], (emb.sin() * att_scale)[:, None, :]
        with torch.no_grad():
            model(input_ids=inp, use_cache=False)
        for li in range(L):
            q = rope(cur[("q", li)].reshape(T, nH, d).float(), cos, sin)[skip_first:].double()
            k = rope(cur[("k", li)].reshape(T, kvH, d).float(), cos, sin)[skip_first:].double()
            v = cur[("v", li)].reshape(T, kvH, d).double()[skip_first:]
            S["K"][li] += torch.einsum("thi,thj->hij", k, k); mu["K"][li] += k.sum(0)
            S["V"][li] += torch.einsum("thi,thj->hij", v, v); mu["V"][li] += v.sum(0)
            qg = q.reshape(-1, kvH, g, d)
            S["Q"][li] += torch.einsum("thgi,thgj->hij", qg, qg) / g
        n += T - skip_first
        cur.clear()
    for h in hooks:
        h.remove()
    out = {}
    for k in ("K", "V"):
        m = (mu[k] / n)
        out[k] = ((S[k] / n) - torch.einsum("lhi,lhj->lhij", m, m)).cpu().numpy()
    out["Q"] = (S["Q"] / n).cpu().numpy()
    return out


def fitted_D(A, C, M, R):
    Ai = np.linalg.inv(A)
    s = np.diag(A @ C @ A.T)
    w = np.diag(Ai.T @ M @ Ai)
    return rwf(np.clip(w * s, 1e-30, None), R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    cfg = model.config
    L, nH, kvH = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    g = nH // kvH
    rot = model.model.rotary_emb
    info = (L, nH, kvH, d, g, rot.inv_freq.to(dev, torch.float32), float(getattr(rot, "attention_scaling", 1.0)))
    rows = pq.read_table(WIKITEXT_PARQUET).to_pylist()
    wt = tok.encode("\n\n".join(r["text"] for r in rows if r["text"].strip()), add_special_tokens=False)
    sl = args.seq_len
    train = [wt[0:sl]]
    test_wt = [wt[len(wt) // 2: len(wt) // 2 + sl]]
    gs = pq.read_table(GSM8K_PARQUET).to_pylist()
    gtxt = tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gs), add_special_tokens=False)
    test_gsm = [gtxt[0:sl]]
    t0 = time.time()
    st_tr = collect(model, train, info, dev)
    st = {"wikitext_heldout": collect(model, test_wt, info, dev), "gsm8k": collect(model, test_gsm, info, dev)}
    WO = [layer.self_attn.o_proj.weight.detach().double().cpu().numpy() for layer in model.model.layers]
    print(f"collected in {time.time() - t0:.1f}s", flush=True)
    res = {"model": args.model, "seq_len": sl, "rates": [2, 3, 4], "per_split": {}}
    for split, ste in st.items():
        rec = {"K": {R: {"klt": [], "metric": [], "oracle_metric": []} for R in (2, 3, 4)},
               "V": {R: {"klt": [], "metric": [], "oracle_metric": []} for R in (2, 3, 4)}}
        for li in range(L):
            for h in range(kvH):
                Mv = sum(WO[li][:, (h * g + j) * d:(h * g + j + 1) * d].T @ WO[li][:, (h * g + j) * d:(h * g + j + 1) * d] for j in range(g))
                for name in ("K", "V"):
                    Ctr, Cte = st_tr[name][li, h], ste[name][li, h]
                    Mtr = st_tr["Q"][li, h] if name == "K" else Mv
                    Mte = ste["Q"][li, h] if name == "K" else Mv
                    rid = lambda X: X + 1e-10 * np.trace(X) / d * np.eye(d)
                    _, U = np.linalg.eigh(rid(Ctr))
                    Lc = np.linalg.cholesky(rid(Mtr))
                    _, V = np.linalg.eigh(Lc.T @ rid(Ctr) @ Lc)
                    A_klt, A_met = U.T, V.T @ Lc.T
                    Lte = np.linalg.cholesky(rid(Mte))
                    for R in (2, 3, 4):
                        base = flat(np.trace(Cte) * np.trace(Mte) / d ** 2, R)
                        rec[name][R]["klt"].append(db(base / fitted_D(A_klt, rid(Cte), rid(Mte), R)))
                        rec[name][R]["metric"].append(db(base / fitted_D(A_met, rid(Cte), rid(Mte), R)))
                        rec[name][R]["oracle_metric"].append(db(base / rwf(np.linalg.eigvalsh(Lte.T @ rid(Cte) @ Lte), R)))
        summ = {}
        for name in ("K", "V"):
            summ[name] = {}
            for R in (2, 3, 4):
                summ[name][f"R{R}"] = {k: {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
                                           "mean": float(np.mean(v)), "min": float(np.min(v))} for k, v in rec[name][R].items()}
        res["per_split"][split] = summ
    out = Path(__file__).parent / "results" / f"kv_headroom_oos_{args.tag}_3090.json"
    out.write_text(json.dumps(res, indent=1))
    for split, summ in res["per_split"].items():
        for name in ("K", "V"):
            r = summ[name]["R3"]
            print(f"{split:17s} {name} R3  klt {r['klt']['median']:5.2f}  metric {r['metric']['median']:5.2f} (p25 {r['metric']['p25']:5.2f}, min {r['metric']['min']:6.2f})  oracle {r['oracle_metric']['median']:5.2f}")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

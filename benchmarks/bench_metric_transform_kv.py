"""
End-to-end test of metric-aware transform coding for the KV cache (OPQuant extension).

Per layer and KV head, a transform y = A x is fit on a disjoint WikiText calibration split:
  Keys   : M_K = grouped post-RoPE query second moment, Sigma_K = centered post-RoPE key covariance
  Values : M_V = sum_h W_O,h^T W_O,h (data-free), Sigma_V = value second moment
  A = V^T L^T with M = L L^T and V the eigenvectors of L^T Sigma L, so A Sigma A^T = diag(lam)
  and A^-T M A^-1 = I (task-metric error equals MSE in the transform domain).
Coordinates are ordered by lam, grouped into 8-D blocks, and each block gets a FIXED radix from an
offline greedy water-filling over a measured E8 distortion table (radix 1 drops the block).
No rank index is needed; rates are matched exactly to the baseline Rank-WF presets (+0.125 bpe FP16
per-vector scale, as in the baseline). Baseline = current OPQuant operator (Key centering + RHT +
Rank-WF E8), identical to the canonical Stage 2 harness.
Variants: base and metK_a{alpha} (metric keys with metric shrinkage M_a = (1-a) M/tr M + a I/d,
baseline values). The first 4 (attention-sink) tokens are kept exact for every variant.
alpha = 0.8 was chosen on a per-layer attention-KL proxy over the first 2K WikiText test tokens (disclosed).
"""
import gc, json, math, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer

OPQ_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OPQ_DIR)); sys.path.insert(0, str(OPQ_DIR / "benchmarks"))
from opq.core import fwht_power_of_two
import bench_qwen3_competition as bq
import bench_llama31_suite as bl
import bench_e8_and_axis6_llm as b2
import bench_rank_wf_e8 as brw

dev = torch.device("cuda:0")
eng = brw.RankWFE8Engine(dev)
RES = OPQ_DIR / "benchmarks" / "results"
presets = json.loads((RES / "rank_wf_e8_3090.json").read_text())["track2_llms"]["synth_presets_128"]
SINK = 4
ALPHAS = (0.0, 0.8)
LADDER = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96, 128]


# ---------------------------------------------------------------- E8 distortion table on N(0, I_8)
@torch.no_grad()
def e8_table(n=60000, seed=7):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, 8, generator=g, device=dev)
    tab = {1: (1.0, 1.0)}
    for q in LADDER[1:]:
        best = (math.inf, None)
        for s in np.linspace(0.25, 1.6, 28):
            d = float(s * 5.0 / q)
            rec = d * eng.voronoi_bijective(x / d, q)
            e = ((x - rec) ** 2).mean().item()
            if e < best[0]:
                best = (e, d)
        tab[q] = best  # (normalized MSE per coordinate, step for unit variance)
    return tab


def allocate(lam, R, tab):
    """Greedy fixed-radix water-filling over 8-D blocks of a descending spectrum; sum log2 q <= nb R."""
    v = lam.reshape(-1, 8).mean(1)
    nb = v.size
    qi = np.zeros(nb, dtype=int)  # index into LADDER
    budget = nb * R
    used = 0.0
    while True:
        best, bj, bcost = 0.0, -1, 0.0
        for j in range(nb):
            if qi[j] + 1 >= len(LADDER):
                continue
            q0, q1 = LADDER[qi[j]], LADDER[qi[j] + 1]
            cost = math.log2(q1) - math.log2(q0)
            if used + cost > budget + 1e-9:
                continue
            gain = v[j] * (tab[q0][0] - tab[q1][0]) / cost
            if gain > best:
                best, bj, bcost = gain, j, cost
        if bj < 0:
            break
        qi[bj] += 1
        used += bcost
    qs = [LADDER[i] for i in qi]
    deltas = [math.sqrt(max(v[j], 1e-30)) * tab[qs[j]][1] for j in range(nb)]
    return qs, deltas, used / nb


# ---------------------------------------------------------------- calibration statistics
class RecLayer(DynamicLayer):
    def __init__(self):
        super().__init__(); self.k = []; self.v = []
    def update(self, k, v, *a, **kw):
        self.k.append(k.detach().float()); self.v.append(v.detach().float())
        return k, v


class RecCache(DynamicCache):
    def __init__(self, n):
        super().__init__(); self.layers = [RecLayer() for _ in range(n)]


@torch.no_grad()
def calib_stats(model, ids):
    cfg = model.config
    L, nH, kvH = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // nH
    g = nH // kvH
    rot = model.model.rotary_emb
    invf = rot.inv_freq.to(dev, torch.float32); sc = float(getattr(rot, "attention_scaling", 1.0))
    cur = {}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        at = layer.self_attn
        src = getattr(at, "q_norm", None) or at.q_proj
        hooks.append(src.register_forward_hook(lambda m, i, o, li=li: cur.__setitem__(li, o.detach())))
    inp = torch.tensor([ids], device=dev); T = inp.shape[1]
    c = RecCache(L)
    model(input_ids=inp, past_key_values=c, use_cache=True)
    for h in hooks:
        h.remove()
    fr = torch.outer(torch.arange(T, device=dev, dtype=torch.float32), invf)
    emb = torch.cat((fr, fr), -1); cos, sin = (emb.cos() * sc)[:, None, :], (emb.sin() * sc)[:, None, :]
    out = []
    WO = [layer.self_attn.o_proj.weight.detach().double() for layer in model.model.layers]
    for li in range(L):
        k = c.layers[li].k[0][0].transpose(0, 1).double()[4:]    # (T', kvH, d) post-RoPE, skip sinks
        v = c.layers[li].v[0][0].transpose(0, 1).double()[4:]
        q = cur[li].reshape(T, nH, d).float()
        x1, x2 = q[..., : d // 2], q[..., d // 2:]
        qp = (q * cos + torch.cat((-x2, x1), -1) * sin).double()[4:].reshape(-1, kvH, g, d)
        n = k.shape[0]
        kc = k - k.mean(0, keepdim=True)
        SK = torch.einsum("thi,thj->hij", kc, kc) / n
        SV = torch.einsum("thi,thj->hij", v, v) / n
        MQ = torch.einsum("thgi,thgj->hij", qp, qp) / n
        MV = torch.stack([sum(WO[li][:, (h * g + j) * d:(h * g + j + 1) * d].T @ WO[li][:, (h * g + j) * d:(h * g + j + 1) * d]
                              for j in range(g)) for h in range(kvH)])
        out.append({"SK": SK.cpu().numpy(), "SV": SV.cpu().numpy(), "MQ": MQ.cpu().numpy(), "MV": MV.cpu().numpy()})
    del c, cur
    torch.cuda.empty_cache()
    return out, (L, kvH, d)


def build_transform(S, M, metric=True, alpha=0.0):
    d = S.shape[0]
    M = (1 - alpha) * M / np.trace(M) + alpha * np.eye(d) / d
    rid = lambda X: (X + X.T) / 2 + 1e-8 * np.trace(X) / d * np.eye(d)
    S, M = rid(S), rid(M)
    if metric:
        Lc = np.linalg.cholesky(M)
        lam, V = np.linalg.eigh(Lc.T @ S @ Lc)
        o = np.argsort(lam)[::-1]; lam, V = lam[o], V[:, o]
        A = V.T @ Lc.T
        Ainv = np.linalg.solve(Lc.T, V)
    else:  # metric-blind KLT; lam_eff includes the metric weight for allocation fairness
        lam0, U = np.linalg.eigh(S)
        w = np.einsum("ij,jk,ki->i", U.T, M, U)
        o = np.argsort(lam0 * w)[::-1]; U = U[:, o]
        lam = (lam0 * w)[o]
        A, Ainv = U.T, U
        # rescale so that MSE in transform domain matches metric weights per coordinate
        sw = np.sqrt(w[o]); A = A * sw[:, None]; Ainv = Ainv / sw[None, :]
    return A, Ainv, np.maximum(lam, 1e-30)


class Plan:
    """Per-layer, per-head transform + fixed block radices, grouped by radix for batched E8 decode."""
    def __init__(self, A, Ainv, lam, R, tab):
        kvH, d, _ = A.shape
        self.A = torch.tensor(A, dtype=torch.float32, device=dev)
        self.Ainv = torch.tensor(Ainv, dtype=torch.float32, device=dev)
        self.lam = torch.tensor(lam, dtype=torch.float32, device=dev)
        self.groups = {}
        rates = []
        for h in range(kvH):
            qs, ds, used = allocate(lam[h], R, tab)
            rates.append(used)
            for b, (q, dl) in enumerate(zip(qs, ds)):
                self.groups.setdefault(q, []).append((h, b, dl))
        self.rate = float(np.mean(rates))
        self.gt = {q: (torch.tensor([x[0] for x in v], device=dev), torch.tensor([x[1] for x in v], device=dev),
                       torch.tensor([x[2] for x in v], dtype=torch.float32, device=dev)) for q, v in self.groups.items()}

    def quant(self, x):  # x: (B, kvH, T, d)
        B, H, T, d = x.shape
        y = torch.einsum("hed,bhtd->bhte", self.A, x.float())
        s = torch.sqrt((y ** 2 / self.lam[None, :, None, :]).mean(-1, keepdim=True).clamp(min=1e-12))
        z = (y / s).permute(0, 2, 1, 3).reshape(B * T, H, d // 8, 8)
        c = torch.zeros_like(z)
        for q, (hi, bi, dl) in self.gt.items():
            if q == 1:
                continue
            sub = z[:, hi, bi, :] / dl[None, :, None]
            n = sub.shape[1]
            rec = eng.voronoi_bijective(sub.reshape(-1, 8), q).reshape(B * T, n, 8) * dl[None, :, None]
            c[:, hi, bi, :] = rec
        c = c.reshape(B, T, H, d).permute(0, 2, 1, 3)
        yc = (y * c).sum(-1, keepdim=True); cc = (c * c).sum(-1, keepdim=True).clamp(min=1e-12)
        yhat = c * (yc / cc)
        return torch.einsum("hde,bhte->bhtd", self.Ainv, yhat)


class KVLayer(DynamicLayer):
    def __init__(self, specK, specV, planK, planV, s1, s2):
        super().__init__()
        self.specK, self.specV, self.planK, self.planV, self.s1, self.s2 = specK, specV, planK, planV, s1, s2
        self.c_k = None; self.q_k = None; self.q_v = None

    def get_seq_length(self, *a, **kw):
        return 0 if self.q_k is None else self.q_k.shape[-2]

    def _fwd(self, x):
        if self.s1 is None:
            return fwht_power_of_two(x.float())
        return fwht_power_of_two(fwht_power_of_two(x.float() * self.s1) * self.s2)

    def _inv(self, x):
        if self.s1 is None:
            return fwht_power_of_two(x.float())
        return fwht_power_of_two(fwht_power_of_two(x.float()) * self.s2) * self.s1

    def update(self, key_states, value_states, *a, **kw):
        kf, vf = key_states.float(), value_states.float()
        if self.c_k is None:
            sl = kf[:, :, 4:min(kf.shape[-2], 260), :] if kf.shape[-2] > 8 else kf
            self.c_k = sl.mean(dim=-2, keepdim=True)
        kf = kf - self.c_k
        if self.planK is None:
            kq = self._inv(eng.quantize_vectors(self._fwd(kf), self.specK, scale_mode="mse"))
        else:
            kq = self.planK.quant(kf)
        if self.planV is None:
            vq = self._inv(eng.quantize_vectors(self._fwd(vf), self.specV, scale_mode="mse"))
        else:
            vq = self.planV.quant(vf)
        kq = (kq + self.c_k).to(key_states.dtype); vq = vq.to(value_states.dtype)
        if self.q_k is None and SINK > 0:
            kq[:, :, :SINK] = key_states[:, :, :SINK]; vq[:, :, :SINK] = value_states[:, :, :SINK]
        if not self.is_initialized:
            self.lazy_initialization(kq, vq); self.keys = None; self.values = None
            self.q_k, self.q_v = kq, vq
        else:
            self.q_k = torch.cat([self.q_k, kq], dim=-2); self.q_v = torch.cat([self.q_v, vq], dim=-2)
        return self.q_k, self.q_v


class KVCache(DynamicCache):
    def __init__(self, layers):
        super().__init__(); self.layers = layers


def run_model(model_id, configs, rht, tab, out):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
    calib_ids = b2.load_wikitext_tokens(tok, 200_000, 4096)[:4096]
    stats, (L, kvH, d) = calib_stats(model, calib_ids)
    if rht:
        gs = torch.Generator(device=dev).manual_seed(2026)
        s1 = [torch.where(torch.rand(d, generator=gs, device=dev) < 0.5, -1.0, 1.0) for _ in range(L)]
        s2 = [torch.where(torch.rand(d, generator=gs, device=dev) < 0.5, -1.0, 1.0) for _ in range(L)]
    else:
        s1 = s2 = [None] * L
    tr = {}
    for a in ALPHAS:
        tr[a] = []
        for li in range(L):
            A, Ai, lam = zip(*[build_transform(stats[li]["SK"][h], stats[li]["MQ"][h], True, a) for h in range(kvH)])
            tr[a].append((np.stack(A), np.stack(Ai), np.stack(lam)))
    test = {"wikitext_8k": torch.tensor([b2.load_wikitext_tokens(tok, 0, 8192)], device=dev)}
    gsm = pq.read_table(b2.bq.GSM8K_PARQUET).to_pylist()
    gids = tok.encode("\n\n".join(r["question"] + "\n" + r["answer"] for r in gsm), add_special_tokens=False)[:4097]
    test["gsm8k_4k"] = torch.tensor([gids], device=dev)
    refs = {k: b2.get_ref_lp(model, v) for k, v in test.items()}
    res = {"model": model_id, "calib": "wikitext test offset 200000, 4096 tok", "bf16_ppl": {k: r[0] for k, r in refs.items()}, "evals": {}}
    for pK, pV, tag, splits in configs:
        RK, RV = presets[pK]["R_raw"], presets[pV]["R_raw"]
        variants = {"base": ([None] * L, [None] * L, 0.5 * (RK + RV) + 0.125)}
        for a in ALPHAS:
            pl = [Plan(*tr[a][li], RK, tab) for li in range(L)]
            variants[f"metK_a{a}"] = (pl, [None] * L, 0.5 * (float(np.mean([p.rate for p in pl])) + RV) + 0.125)
        for split in splits:
            ids = test[split]; ref = refs[split][1]
            for vname, (pk, pv, bpe) in variants.items():
                r = b2.eval_wt_kl(model, ids, ref, lambda pk=pk, pv=pv: KVCache(
                    [KVLayer(presets[pK], presets[pV], pk[i], pv[i], s1[i], s2[i]) for i in range(L)]))
                r["packed_bpe"] = round(bpe, 4)
                res["evals"][f"{split}|{tag}|{vname}"] = r
                print(f"  {model_id.split('/')[-1]:28s} {split:12s} {tag} {vname:7s} bpe={bpe:.3f} KL={r['mean_kl']:.5f} PPL={r['ppl']:.4f} top1={r['top1_agree']*100:.2f}%", flush=True)
        out["models"][model_id] = res
        (RES / "metric_transform_kv_3090.json").write_text(json.dumps(out, indent=1))
    del model; gc.collect(); torch.cuda.empty_cache()
    print(f"  done {model_id} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    tab = e8_table()
    print("E8 table:", {q: (round(v[0], 5), round(v[1], 4)) for q, v in tab.items()}, flush=True)
    out = {"timestamp": datetime.now().isoformat(), "e8_table": {str(q): v for q, v in tab.items()}, "models": {}}
    run_model(bq.MODEL_ID, [("r42", "r26", "3.56b", ["wikitext_8k", "gsm8k_4k"])], True, tab, out)
    run_model(bl.MODEL_ID, [("r40", "r29", "3.61b", ["wikitext_8k", "gsm8k_4k"])], False, tab, out)
    print(f"ALL DONE in {time.time() - t0:.0f}s", flush=True)

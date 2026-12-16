"""Exact CPU oracle for the allocation theorems on sklearn digits (64-128-128-128-10 ReLU MLP).

Quantizer (documented choice): nearest rounding on a grid of step
    step = sqrt(12) * rms(group) * 2^-b,
group = (layer, row of the rotated weight matrix, assigned integer bits b).
This gives D = rms^2 * 4^-b at high rate and D = rms^2 at b = 0 (group zeroed).
Bits are the nominal payload count b per weight. Group scales (side information)
and entropy coding are not counted.

Allocation pool is global over the 4 weight matrices (one theta), total bits = R * N.
Stats: S = E[a a^T] (input second moment), G = E[g g^T] with g = d margin / d layer output
(margin = z_top1 - z_top2 of the float model), all on the calibration split.

Run: PYTHONPATH=. /home/fer/Documents/csi5341-a3/.venv/bin/python benchmarks/bench_toy_allocation.py
"""
import json, math, sys
import numpy as np, torch
from sklearn.datasets import load_digits

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
SEED = 0
LOG4 = math.log(4.0)
RATES = [1, 2, 3]
BANDS = [1, 2, 4, 8]

# ---------------------------------------------------------------- data and model
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16.0); y = torch.tensor(y)
g0 = torch.Generator().manual_seed(SEED)
perm = torch.randperm(len(X), generator=g0)
itr, ical, ite = perm[:900], perm[900:1300], perm[1300:]
Xtr, ytr, Xca, Xte, yte = X[itr], y[itr], X[ical], X[ite], y[ite]

torch.manual_seed(SEED)
dims = [64, 128, 128, 128, 10]
lins = [torch.nn.Linear(dims[i], dims[i + 1]) for i in range(4)]
params = [p for l in lins for p in l.parameters()]
opt = torch.optim.Adam(params, lr=3e-3)


def fwd(x, Ws, bs):
    a = x
    for l in range(4):
        z = a @ Ws[l].T + bs[l]
        a = torch.relu(z) if l < 3 else z
    return a


for ep in range(600):
    opt.zero_grad()
    loss = torch.nn.functional.cross_entropy(fwd(Xtr, [l.weight for l in lins], [l.bias for l in lins]), ytr)
    loss.backward(); opt.step()
Ws = [l.weight.detach().clone() for l in lins]
bs = [l.bias.detach().clone() for l in lins]
with torch.no_grad():
    Lte = fwd(Xte, Ws, bs)
acc = (Lte.argmax(1) == yte).double().mean().item()
assert acc > 0.95, acc
Ntot = sum(W.numel() for W in Ws)
print(f"test acc {acc:.4f}, N weights {Ntot}", flush=True)

# ---------------------------------------------------------------- statistics (calibration)
with torch.no_grad():
    acts, masks, a = [Xca], [], Xca
    for l in range(3):
        z = a @ Ws[l].T + bs[l]; masks.append((z > 0).double()); a = torch.relu(z); acts.append(a)
    Lca = fwd(Xca, Ws, bs)
top2 = Lca.topk(2, dim=1).indices
t1, t2 = top2[:, 0], top2[:, 1]
n = len(Xca)

# autograd gradient of the summed margin wrt each layer output
zs, a = [], Xca.clone().requires_grad_(True)
for l in range(4):
    z = a @ Ws[l].T + bs[l]; z.retain_grad(); zs.append(z)
    a = torch.relu(z) if l < 3 else z
(zs[3].gather(1, t1[:, None]) - zs[3].gather(1, t2[:, None])).sum().backward()
gA = [z.grad.detach() for z in zs]

# analytic Jacobians J_l = d logits / d z_l, shape (n,10,out_l), with ReLU masks
J = [None] * 4
J[3] = torch.eye(10).expand(n, 10, 10).clone()
for l in range(2, -1, -1):
    J[l] = (J[l + 1] @ Ws[l + 1]) * masks[l][:, None, :]
d = torch.zeros(n, 10); d[torch.arange(n), t1] = 1; d[torch.arange(n), t2] = -1
gJ = [torch.einsum('nk,nki->ni', d, J[l]) for l in range(4)]
gdiff = max((gA[l] - gJ[l]).abs().max().item() for l in range(4))
S = [acts[l].T @ acts[l] / n for l in range(4)]
G = [gA[l].T @ gA[l] / n for l in range(4)]
JtJ = [torch.einsum('nki,nkj->ij', J[l], J[l]) / n for l in range(4)]
spec = [torch.linalg.matrix_norm(W, ord=2).item() for W in Ws]
csuf = [float(np.prod(spec[l + 1:]) ** 2) for l in range(4)]  # suffix product of spectral norms, squared


def eigdesc(M):
    e, U = torch.linalg.eigh((M + M.T) / 2)
    idx = torch.argsort(e, descending=True)
    return e[idx].clamp(min=0), U[:, idx]


# ---------------------------------------------------------------- rotations
def hadamard(m, gen):
    if m & (m - 1):
        Q, R = torch.linalg.qr(torch.randn(m, m, generator=gen))
        return Q * torch.sign(torch.diag(R))
    H = torch.ones(1, 1)
    while H.shape[0] < m:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (torch.randint(0, 2, (m, 1), generator=gen) * 2.0 - 1) * H / math.sqrt(m)


gh = torch.Generator().manual_seed(SEED + 1)
HAD = [(hadamard(Ws[l].shape[0], gh), hadamard(Ws[l].shape[1], gh)) for l in range(4)]
I = [(torch.eye(W.shape[0]), torch.eye(W.shape[1])) for W in Ws]
EG = [eigdesc(G[l]) for l in range(4)]
EJ = [eigdesc(JtJ[l]) for l in range(4)]
ES = [eigdesc(S[l]) for l in range(4)]


# ---------------------------------------------------------------- allocation
def wf_theta(w, cnt, target):
    """Reverse water-filling: sum cnt * max(0, log4(w/theta)) = target."""
    pos = w > 0
    lo, hi = math.log(w[pos].min()) - 80 * LOG4, math.log(w[pos].max())
    for _ in range(200):
        mid = (lo + hi) / 2
        bits = (cnt * np.clip((np.log(np.where(pos, w, 1)) - mid) / LOG4, 0, None) * pos).sum()
        lo, hi = (mid, hi) if bits > target else (lo, mid)
    th = math.exp((lo + hi) / 2)
    return th, np.where(pos, np.clip(np.log(np.where(pos, w, 1) / th) / LOG4, 0, None), 0.0)


def sd_coeff(w, r):
    """Sigma-delta schedule over coefficients ordered by descending weight."""
    o = np.argsort(-w, kind='stable')
    Sc = np.concatenate([[0.0], np.cumsum(r[o]) + 1e-7])
    k = np.zeros(len(w), dtype=np.int64)
    k[o] = np.diff(np.floor(Sc)).astype(np.int64)
    return k


def sd_blocks(w, cnt, r):
    """Sigma-delta with error feedback over blocks (one integer rate per block)."""
    o = np.argsort(-w, kind='stable')
    k = np.zeros(len(w), dtype=np.int64)
    T = spent = 0.0
    for i in o:
        T += cnt[i] * r[i]
        k[i] = max(0, int(round((T - spent) / cnt[i])))
        spent += cnt[i] * k[i]
    return k


def pool_alloc(wlist, R):
    """wlist: list of (out,in) weight tensors. Per-coefficient WF + sigma-delta. Returns Bs, real rates, theta."""
    w = np.concatenate([x.numpy().ravel() for x in wlist])
    th, r = wf_theta(w, np.ones_like(w), R * len(w))
    k = sd_coeff(w, r)
    Bs, rs, p = [], [], 0
    for x in wlist:
        m = x.numel(); Bs.append(torch.tensor(k[p:p + m]).reshape(x.shape)); rs.append(r[p:p + m].reshape(x.shape)); p += m
    return Bs, rs, th


def band_alloc(mus, lams, K, R):
    blocks = []  # (layer, rows, cols, weight)
    for l, (mu, lam) in enumerate(zip(mus, lams)):
        ro = np.array_split(np.arange(len(mu)), K); co = np.array_split(np.arange(len(lam)), K)
        for r_ in ro:
            for c_ in co:
                blocks.append((l, r_, c_, mu[r_].mean().item() * lam[c_].mean().item()))
    w = np.array([b[3] for b in blocks]); cnt = np.array([len(b[1]) * len(b[2]) for b in blocks], dtype=float)
    th, r = wf_theta(w, cnt, R * sum(m.numel() for m in Ws))
    k = sd_blocks(w, cnt, r)
    Bs = [torch.zeros(W.shape, dtype=torch.int64) for W in Ws]
    for b, kk in zip(blocks, k):
        Bs[b[0]][np.ix_(b[1], b[2])] = int(kk)
    return Bs


# ---------------------------------------------------------------- quantizer
def quant(Wr, B):
    Q = torch.zeros_like(Wr); var = torch.zeros_like(Wr)
    for b in torch.unique(B).tolist():
        m = (B == b).to(Wr.dtype)
        v = (Wr ** 2 * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        var += m * v
        if b > 0:
            step = (12 * v).sqrt() * 2.0 ** (-b)
            step = torch.where(step == 0, torch.ones_like(step), step)
            Q += m * step * torch.round(Wr / step)
    return Q, var


Lf = Lte
Pf = torch.log_softmax(Lf, 1)
top2te = Lf.topk(2, dim=1).indices
mf = Lf.gather(1, top2te[:, :1]) - Lf.gather(1, top2te[:, 1:])


# first-order (per-sample g, a) margin change on the test split: separates the factorized proxy from nonlinearity
zt, a_ = [], Xte.clone().requires_grad_(True); ate = [Xte]
for l in range(4):
    z = a_ @ Ws[l].T + bs[l]; z.retain_grad(); zt.append(z)
    a_ = torch.relu(z) if l < 3 else z
    if l < 3: ate.append(a_.detach())
(zt[3].gather(1, top2te[:, :1]) - zt[3].gather(1, top2te[:, 1:])).sum().backward()
gte = [z.grad.detach() for z in zt]


def evaluate(Wq):
    with torch.no_grad():
        Lq = fwd(Xte, Wq, bs)
    agree = (Lq.argmax(1) == Lf.argmax(1)).double().mean().item()
    Pq = torch.log_softmax(Lq, 1)
    kl = (Pf.exp() * (Pf - Pq)).sum(1).mean().item()
    mq = Lq.gather(1, top2te[:, :1]) - Lq.gather(1, top2te[:, 1:])
    return agree, kl, ((mq - mf) ** 2).mean().item()


def run_config(rots, Bs, layers=range(4)):
    """Quantize layers in `layers` in basis rots with bits Bs. Returns metrics dict."""
    Wq = list(Ws); lin = torch.zeros(len(Xte)); quad = diag = predA = predB = 0.0; bits = 0
    for l in layers:
        Uo, Ui = rots[l]
        Wr = Uo.T @ Ws[l] @ Ui
        Q, var = quant(Wr, Bs[l])
        Wq[l] = Uo @ Q @ Ui.T
        dW = Wq[l] - Ws[l]
        lin = lin + (gte[l] * (ate[l] @ dW.T)).sum(1)
        quad += torch.trace(G[l] @ dW @ S[l] @ dW.T).item()
        wgt = torch.outer(torch.diag(Uo.T @ G[l] @ Uo), torch.diag(Ui.T @ S[l] @ Ui)).clamp(min=0)
        diag += (wgt * (Q - Wr) ** 2).sum().item()
        f4 = 4.0 ** (-Bs[l].to(torch.float64))
        predA += (wgt * f4).sum().item()
        predB += (wgt * var * f4).sum().item()
        bits += Bs[l].sum().item()
    agree, kl, msq = evaluate(Wq)
    cnt = sum(Ws[l].numel() for l in layers)
    return dict(agree=agree, kl=kl, margin_msq=msq, lin_margin_msq=(lin ** 2).mean().item(), quad=quad, diag_err=diag, pred_A=predA, pred_B=predB,
                bits_per_weight=bits / cnt)


def uniform_B(R, layers=range(4)):
    return [torch.full(W.shape, R, dtype=torch.int64) for W in Ws]


def method_cfgs(R):
    out = {}
    out['uniform'] = (I, uniform_B(R), None)
    out['hadamard_uniform'] = (HAD, uniform_B(R), None)
    wG = [torch.outer(EG[l][0], ES[l][0]) for l in range(4)]
    wJ = [torch.outer(EJ[l][0], ES[l][0]) for l in range(4)]
    wC = [torch.outer(torch.full((Ws[l].shape[0],), csuf[l]), ES[l][0]) for l in range(4)]
    rotG = [(EG[l][1], ES[l][1]) for l in range(4)]
    rotJ = [(EJ[l][1], ES[l][1]) for l in range(4)]
    rotC = [(I[l][0], ES[l][1]) for l in range(4)]
    Bs, rs, th = pool_alloc(wG, R); out['wf_two_sided'] = (rotG, Bs, dict(rates=rs, theta=th, w=wG))
    out['fwd_gram'] = (rotJ, pool_alloc(wJ, R)[0], None)
    out['fwd_suffix'] = (rotC, pool_alloc(wC, R)[0], None)
    for K in BANDS:
        out[f'bands_K{K}'] = (rotG, band_alloc([EG[l][0] for l in range(4)], [ES[l][0] for l in range(4)], K, R), None)
    return out


# ---------------------------------------------------------------- run all
results = {}
for R in RATES:
    for name, (rots, Bs, extra) in method_cfgs(R).items():
        r = run_config(rots, Bs)
        r['method'], r['R'] = name, R
        results[f'{name}@R{R}'] = r
        print(f"R={R} {name:18s} bits/w {r['bits_per_weight']:.3f} agree {r['agree']:.4f} KL {r['kl']:.4g} "
              f"msq {r['margin_msq']:.4g} quad {r['quad']:.4g}", flush=True)


def corr(keys, field):
    a = np.log10([results[k][field] for k in keys]); b = np.log10([results[k]['margin_msq'] for k in keys])
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return dict(pearson_log10=float(np.corrcoef(a, b)[0, 1]), spearman=float(np.corrcoef(ra, rb)[0, 1]), n=len(keys))


keys = list(results)
proxy_corr = {f: corr(keys, f) for f in ['quad', 'diag_err', 'pred_B', 'pred_A']}
proxy_corr_by_R = {R: {f: corr([k for k in keys if k.endswith(f'@R{R}')], f) for f in ['quad', 'pred_B', 'pred_A']}
                   for R in RATES}

# ---------------------------------------------------------------- predicted vs realized WF gain
gain = {'global': {}, 'per_layer_single_layer_quantized': {}}
for R in RATES:
    wG = [torch.outer(EG[l][0], ES[l][0]) for l in range(4)]
    _, rs, th = pool_alloc(wG, R)
    wcat = np.concatenate([w.numpy().ravel() for w in wG])
    pred_unif = float(wcat.sum() * 4.0 ** (-R)); pred_wf = float(np.minimum(wcat, th).sum())
    u, w3 = results[f'uniform@R{R}'], results[f'wf_two_sided@R{R}']
    gain['global'][R] = dict(
        predicted_ratio_unit_variance=pred_unif / pred_wf,
        predicted_ratio_group_variance=u['pred_B'] / w3['pred_B'],
        realized_quad_ratio=u['quad'] / w3['quad'],
        realized_margin_msq_ratio=u['margin_msq'] / w3['margin_msq'],
        realized_diag_ratio=u['diag_err'] / w3['diag_err'],
        theta=th)
    # per layer, only that layer quantized, per-layer budget R per weight
    per = {}
    for l in range(4):
        Bs_l, rs_l, th_l = pool_alloc([wG[l]], R)
        wl = wG[l].numpy()
        act = rs_l[0] > 0
        am = wl[act].mean(); gm = math.exp(np.log(wl[act]).mean())
        BsU = uniform_B(R); Bfull = list(BsU); Bfull[l] = Bs_l[0]
        ru = run_config(I, BsU, [l]); rw = run_config([(EG[i][1], ES[i][1]) for i in range(4)], Bfull, [l])
        per[l] = dict(active_fraction=float(act.mean()), AM_over_GM_active=float(am / gm),
                      predicted_ratio_unit_variance=float(wl.sum() * 4.0 ** (-R) / np.minimum(wl, th_l).sum()),
                      predicted_ratio_group_variance=ru['pred_B'] / rw['pred_B'],
                      realized_quad_ratio=ru['quad'] / rw['quad'],
                      realized_margin_msq_ratio=ru['margin_msq'] / rw['margin_msq'],
                      uniform=ru, wf=rw)
    gain['per_layer_single_layer_quantized'][R] = per

# ---------------------------------------------------------------- Loewner check
loew = {}
gen = torch.Generator().manual_seed(5)
for l in range(4):
    M2 = 2 * JtJ[l] - G[l]; M1 = JtJ[l] - G[l]
    e2 = torch.linalg.eigvalsh((M2 + M2.T) / 2); e1 = torch.linalg.eigvalsh((M1 + M1.T) / 2)
    V = torch.randn(JtJ[l].shape[0], 20000, generator=gen)
    q = lambda M: (V * (M @ V)).sum(0)
    # per-sample check (g.v)^2 <= 2 |J v|^2
    Jv = torch.einsum('nki,ib->nkb', J[l], V[:, :2000]); gv = torch.einsum('ni,ib->nb', gJ[l], V[:, :2000])
    ratio = (gv ** 2 / (2 * (Jv ** 2).sum(1)).clamp(min=1e-300)).max().item()
    nrm = (2 * JtJ[l]).trace().item()
    loew[l] = dict(min_eig_2JtJ_minus_G_over_trace=e2.min().item() / nrm,
                   frac_random_dirs_G_le_2JtJ=float((q(G[l]) <= 2 * q(JtJ[l]) + 1e-12).double().mean()),
                   min_eig_JtJ_minus_G_over_trace=e1.min().item() / nrm,
                   frac_random_dirs_G_le_JtJ=float((q(G[l]) <= q(JtJ[l]) + 1e-12).double().mean()),
                   frac_eig_directions_2JtJ_minus_G_nonneg=float((e2 >= -1e-12 * nrm).double().mean()),
                   persample_max_ratio_gv2_over_2Jv2=ratio,
                   trace_G=G[l].trace().item(), trace_JtJ=JtJ[l].trace().item())

# ---------------------------------------------------------------- two-width loss
tw = {'schedule_level': {}, 'synthetic_gaussian': {}}
for R in RATES:
    wG = [torch.outer(EG[l][0], ES[l][0]) for l in range(4)]
    Bs, rs, th = pool_alloc(wG, R)
    w = np.concatenate([x.numpy().ravel() for x in wG]); k = np.concatenate([b.numpy().ravel() for b in Bs])
    r = np.concatenate([x.ravel() for x in rs])
    tw['schedule_level'][R] = dict(
        ratio_weighted_4pow_int_over_real=float((w * 4.0 ** (-k.astype(float))).sum() / (w * 4.0 ** (-r)).sum()),
        total_bits_int=int(k.sum()), total_bits_real=float(r.sum()))
    rots = [(EG[l][1], ES[l][1]) for l in range(4)]
    var_ideal = diag_real = 0.0
    for l in range(4):
        Uo, Ui = rots[l]; Wr = Uo.T @ Ws[l] @ Ui
        _, var = quant(Wr, Bs[l])
        wgt = torch.outer(EG[l][0], ES[l][0])
        var_ideal += (wgt * var * torch.tensor(4.0 ** (-rs[l]))).sum().item()
    tw['schedule_level'][R]['measured_diag_err_over_ideal_continuous'] = results[f'wf_two_sided@R{R}']['diag_err'] / var_ideal
gs = torch.Generator().manual_seed(9)
xg = torch.randn(1, 400000, generator=gs)
for base in [2, 3, 4]:
    for f in [0.25, 0.5, 0.75]:
        r = np.full(xg.shape[1], base + f); k = sd_coeff(np.arange(xg.shape[1], 0, -1.0), r)  # constant rate
        # stationary mix: shuffle so group scale is not tied to order
        B = torch.tensor(k).reshape(1, -1)
        Q, _ = quant(xg, B)
        mse = ((Q - xg) ** 2).mean().item() / (xg ** 2).mean().item()
        mixed = (1 - f) * 4.0 ** (-base) + f * 4.0 ** (-base - 1)
        tw['synthetic_gaussian'][f'{base}+{f}'] = dict(
            measured_mse_over_continuous=mse / 4.0 ** (-(base + f)),
            lemma_formula_ratio=mixed / 4.0 ** (-(base + f)),
            frac_hi_width=float((B == base + 1).double().mean()))

out = dict(
    command="PYTHONPATH=. /home/fer/Documents/csi5341-a3/.venv/bin/python benchmarks/bench_toy_allocation.py",
    setup=dict(seed=SEED, dims=dims, n_train=len(itr), n_calib=len(ical), n_test=len(ite), test_acc=acc,
               n_weights=Ntot, quantizer="nearest rounding, step=sqrt(12)*rms(row,bits group)*2^-b, b=0 zeroes group",
               allocation_pool="global over 4 weight matrices, total bits = R * N; band methods round per block with error feedback, see bits_per_weight",
               autograd_vs_analytic_margin_grad_maxabs=gdiff, suffix_c=csuf),
    results=results, proxy_correlation_all=proxy_corr, proxy_correlation_by_R=proxy_corr_by_R,
    wf_gain=gain, loewner=loew, two_width=tw)
json.dump(out, open('benchmarks/results/toy_allocation_digits.json', 'w'), indent=1, default=float)
print('autograd/analytic grad diff', gdiff)
print('corr', json.dumps(proxy_corr))
print('global gain', json.dumps(gain['global']))
print('loewner', json.dumps({l: {k: round(v, 5) for k, v in d.items()} for l, d in loew.items()}))
print('two width', json.dumps(tw))

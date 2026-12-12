"""Per-layer attention-KL proxy (sink tokens exempt) for metric-shrinkage sweep on Qwen3-4B, first 2K WikiText test tokens. Used to pick alpha=0.8 (disclosed in bench_metric_transform_kv.py)."""
import sys, math, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import bench_metric_transform_kv as m
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = m.dev
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(m.bq.MODEL_ID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(m.bq.MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True).eval()
tab = m.e8_table(n=20000)
stats, (L, kvH, d) = m.calib_stats(model, m.b2.load_wikitext_tokens(tok, 200_000, 4096)[:4096])
cfg = model.config; nH = cfg.num_attention_heads; g = nH // kvH

@torch.no_grad()
def grab(ids):
    cur = {}; hooks = []
    for li, layer in enumerate(model.model.layers):
        at = layer.self_attn; src = getattr(at, "q_norm", None) or at.q_proj
        hooks.append(src.register_forward_hook(lambda mm, i, o, li=li: cur.__setitem__(li, o.detach())))
    inp = torch.tensor([ids], device=dev); T = inp.shape[1]
    c = m.RecCache(L); model(input_ids=inp, past_key_values=c, use_cache=True)
    for h in hooks: h.remove()
    rot = model.model.rotary_emb; invf = rot.inv_freq.float(); sc = float(getattr(rot, "attention_scaling", 1.0))
    fr = torch.outer(torch.arange(T, device=dev, dtype=torch.float32), invf); emb = torch.cat((fr, fr), -1)
    cos, sin = (emb.cos() * sc)[:, None, :], (emb.sin() * sc)[:, None, :]
    K = [c.layers[li].k[0] for li in range(L)]                      # (1, kvH, T, d)
    Q = []
    for li in range(L):
        q = cur[li].reshape(T, nH, d).float(); x1, x2 = q[..., :d//2], q[..., d//2:]
        Q.append((q * cos + torch.cat((-x2, x1), -1) * sin).permute(1, 0, 2))   # (nH, T, d)
    return K, Q

ids = m.b2.load_wikitext_tokens(tok, 0, 2048)[:2048]
K, Q = grab(ids)
RK = m.presets["r40"]["R_raw"]
gs = torch.Generator(device=dev).manual_seed(2026)
s1 = [torch.where(torch.rand(d, generator=gs, device=dev) < 0.5, -1.0, 1.0) for _ in range(L)]
s2 = [torch.where(torch.rand(d, generator=gs, device=dev) < 0.5, -1.0, 1.0) for _ in range(L)]
T = K[0].shape[2]
mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1)

def att_kl(li, kq, kf):
    e = (kq - kf)[0].clone(); e[:, :4, :] = 0.0
    q = Q[li].reshape(kvH, g, T, d)
    se = torch.einsum("hgtd,hsd->hgts", q, e) / math.sqrt(d)
    s0 = torch.einsum("hgtd,hsd->hgts", q, kf[0]) / math.sqrt(d)
    p0 = torch.softmax(s0.masked_fill(mask, -1e9), -1); p1 = torch.softmax((s0 + se).masked_fill(mask, -1e9), -1)
    return (p0 * (torch.log(p0 + 1e-12) - torch.log(p1 + 1e-12))).sum(-1).mean().item()


pre = m.presets["r40"]
alphas = [0.0, 0.05, 0.2, 0.5, 0.8, 1.0]
names = ["base"] + [f"a{a}" for a in alphas]
acc = {k: [] for k in names}
def shrink(M, a):
    d_ = M.shape[0]; return (1 - a) * M / np.trace(M) + a * np.eye(d_) / d_
for li in range(L):
    kf = K[li].float(); ck = kf[:, :, 4:260, :].mean(2, keepdim=True); kc = kf - ck
    layer = m.KVLayer(pre, m.presets["r20"], None, None, s1[li], s2[li])
    out = {"base": layer._inv(m.eng.quantize_vectors(layer._fwd(kc), pre, scale_mode="mse")) + ck}
    for a in alphas:
        A, Ai, lam = [np.stack(x) for x in zip(*[m.build_transform(stats[li]["SK"][h], shrink(stats[li]["MQ"][h], a), True) for h in range(kvH)])]
        out[f"a{a}"] = m.Plan(A, Ai, lam, RK, tab).quant(kc) + ck
    for k in names:
        acc[k].append(att_kl(li, out[k], kf))
    if li % 6 == 0 or li == L - 1:
        print(f"{li:3d} " + "  ".join(f"{k}={acc[k][-1]:.2e}" for k in names), flush=True)
print("MEAN over all layers: " + "  ".join(f"{k}={np.mean(acc[k]):.3e}" for k in names), flush=True)
print("layers won vs base:   " + "  ".join(f"{k}={sum(a < b for a, b in zip(acc[k], acc['base']))}/{L}" for k in names), flush=True)

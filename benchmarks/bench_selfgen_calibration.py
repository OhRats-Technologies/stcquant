"""FineWeb vs one-step self-sampled calibration statistics for Qwen4 allocation (Kronecker allocation).

Sources (each --nc calibration + --nh held-out sequences of --seq_len tokens, disjoint FineWeb documents):
  F  : FineWeb prefixes.
  Yk : self-sampled sequences after k resampling passes. Pass 1 teacher-forces a FineWeb prefix and replaces token t+1
       by a sample (temperature 1) from the model distribution at position t. Pass 2 repeats this on the pass-1 output.
       This is an on-policy approximation, not free autoregressive generation: each token is a sample given a context
       that is itself a (resampled) sequence, and the first token is kept.
Per layer in --measure: S = sum x x^T (MoE block input) and G = sum d d^T (gradient of the summed top-1 margin with
respect to the MoE block output), accumulated in float64 per group: a (first nc/2 cal), b (second nc/2 cal), h (held-out).
Analysis: cost(w_hat alloc)/cost(w alloc) on held-out w for calibration in {F, Y, F+Y (F_a + Y_a, matched tokens)} and held-out
in {F, Y}; weights mu_i lam_j in the calibration eigenbases, water-filling b >= 0, cost model sum w 4^-b (no quantization).
Each tail pass over the Yk sequences also yields stats for Yk and the samples for Y(k+1), so k = 1 and 2 cost one extra stream.
"""
import argparse, json, re, struct, time
import numpy as np, torch, pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoConfig
from tokenizers import Tokenizer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--parquet", required=True)
p.add_argument("--nc", type=int, default=48, help="calibration sequences per source (even)")
p.add_argument("--nh", type=int, default=16, help="held-out sequences per source")
p.add_argument("--seq_len", type=int, default=512)
p.add_argument("--first_resident", type=int, required=True)
p.add_argument("--measure", type=int, nargs="+", required=True)
p.add_argument("--k", type=int, default=2, help="resampling passes (1 or 2)")
p.add_argument("--rates", type=float, nargs="+", default=[2.0, 3.0])
p.add_argument("--topk", type=int, default=64)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--snap", required=True, help="scratch .pt file for statistics")
p.add_argument("--analyze_only", action="store_true")
p.add_argument("--out", required=True)
a = p.parse_args()
assert all(l >= a.first_resident for l in a.measure) and a.nc % 2 == 0 and a.k in (1, 2)
dev = "cuda"; PFX = "model.language_model."; H = 2048
NS = a.nc + a.nh

def group_of(j): return "a" if j < a.nc // 2 else ("b" if j < a.nc else "h")

def collect():
    T0 = time.time(); tm = {"stream_s": 0.0, "stream_tokens": 0, "fwd_tail_s": 0.0, "fwd_tail_tokens": 0,
                            "bwd_s": 0.0, "bwd_tokens": 0, "offload_s": 0.0, "passes": []}
    cfg = AutoConfig.from_pretrained(a.model).text_config
    cfg._attn_implementation = "sdpa"
    wmap = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]

    def tensors(prefix):
        files = {}
        for k, f in wmap.items():
            if k.startswith(prefix) and ".shard_" not in k: files.setdefault(f, []).append(k)
        out = {}
        for f, ks in files.items():
            with safe_open(f"{a.model}/{f}", "pt") as h:
                for k in ks: out[k[len(prefix):]] = h.get_tensor(k)
        return out

    class MMapRows(torch.nn.Module):
        """Row gather from the memory-mapped n-gram shards; only touched pages are read."""
        def __init__(self, prefix):
            super().__init__()
            keys = sorted((k for k in wmap if k.startswith(prefix + ".shard_")), key=lambda k: int(re.search(r"shard_(\d+)", k).group(1)))
            self.parts, starts, s = [], [], 0
            for k in keys:
                path = f"{a.model}/{wmap[k]}"
                with open(path, "rb") as h:
                    n = struct.unpack("<Q", h.read(8))[0]; hd = json.loads(h.read(n))
                t = hd[k]; assert t["dtype"] == "BF16"
                rows, dim = t["shape"]
                mm = np.memmap(path, dtype=np.int16, mode="r", offset=8 + n + t["data_offsets"][0], shape=(rows, dim))
                self.parts.append(mm); starts.append(s); s += rows
            self.starts = np.array(starts); self.dim = dim
            self.register_buffer("weight", torch.empty(0))
        def forward(self, ids):
            flat = ids.reshape(-1).cpu().numpy()
            out = np.empty((flat.size, self.dim), np.int16)
            part = np.searchsorted(self.starts, flat, side="right") - 1
            for q in np.unique(part):
                sel = part == q
                out[sel] = self.parts[q][flat[sel] - self.starts[q]]
            return torch.from_numpy(out).view(torch.bfloat16).view(*ids.shape, self.dim)

    def build_layer(i):
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, i)
        sd = tensors(f"{PFX}layers.{i}.")
        rows = None
        if layer.ple is not None:
            rows = MMapRows(f"{PFX}layers.{i}.ple.ple_embedding.ngram_embedding")
            layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        layer.to_empty(device=dev)
        if rows is not None:
            layer.ple.ple_embedding.ngram_embedding = rows
        missing, unexpected = layer.load_state_dict({k: v for k, v in sd.items()}, strict=False, assign=True)
        missing = [k for k in missing if "ngram_embedding" not in k]
        assert not missing and not unexpected, (i, missing[:5], unexpected[:5])
        layer.to(dev).to(torch.bfloat16)
        if layer.ple is not None:
            e = layer.ple.ple_embedding
            for b in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                setattr(e, b, sd[f"ple.ple_embedding.{b}"].to(dev))
        for q in layer.parameters(): q.requires_grad_(False)
        return layer.eval()

    tok = Tokenizer.from_file(f"{a.model}/tokenizer-compat/tokenizer.json")
    docs = []
    for b in pq.ParquetFile(a.parquet).iter_batches(batch_size=256, columns=["text"]):
        for t in b.column("text").to_pylist():
            ids = tok.encode(t).ids
            if len(ids) >= a.seq_len: docs.append(ids[:a.seq_len])
            if len(docs) == 2 * NS: break
        if len(docs) == 2 * NS: break
    assert len(docs) == 2 * NS
    F_ids = [torch.tensor(d, device=dev)[None] for d in docs[:NS]]
    P_ids = [torch.tensor(d, device=dev)[None] for d in docs[NS:]]   # prefixes of the self-sampled sources

    emb = tensors(f"{PFX}embed_tokens.")["weight"]   # kept on the CPU: the 1 GB table does not fit beside the tail and logits
    rot = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(dev)
    x0 = torch.nn.functional.embedding(F_ids[0].cpu(), emb).to(dev)
    pos = torch.arange(a.seq_len, device=dev).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(x0, pos)
    masks = {"indexed_attention": create_compression_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None),
             "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None)}
    kw = dict(position_embeddings=pe, attention_mask=masks["indexed_attention"], conv_mask=masks["linear_attention"], cache=None)

    def stream(ids_list):
        """Embed and run layers [0, first_resident) one layer at a time over all sequences; hidden states stay on the CPU."""
        hs = [torch.nn.functional.embedding(x.cpu(), emb).repeat(1, 1, cfg.hc_count).cpu() for x in ids_list]
        t0 = time.time()
        with torch.no_grad():
            for i in range(a.first_resident):
                layer = build_layer(i); t1 = time.time()
                for j in range(len(hs)):
                    hs[j] = layer(hs[j].to(dev), **kw, ple_input_ids=ids_list[j]).cpu()
                del layer; torch.cuda.empty_cache()
                print(f"  layer {i} {time.time() - t1:.1f}s", flush=True)
        torch.cuda.synchronize(); tm["stream_s"] += time.time() - t0; tm["stream_tokens"] += len(hs) * a.seq_len
        return hs

    tail = [build_layer(i) for i in range(a.first_resident, cfg.num_hidden_layers)]
    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.to_empty(device=dev); mixer.load_state_dict(tensors(f"{PFX}hyper_connection_mixer."), assign=True)
    mixer.to(dev).to(torch.bfloat16)
    head = tensors("lm_head.")["weight"].to(dev)
    assert cfg.hidden_size == H
    print(f"setup {time.time() - T0:.0f}s", flush=True)

    # per-group accumulators live on the GPU only while the group is active
    cur = {"g": None, "S": {}, "G": {}}
    stats = {}   # (source, group) -> {"S": {l: ndarray}, "G": {l: ndarray}}
    def flush():
        if cur["g"] is not None:
            stats[cur["g"]] = {"S": {l: cur["S"][l].cpu().numpy() for l in a.measure}, "G": {l: cur["G"][l].cpu().numpy() for l in a.measure}}
            cur["S"], cur["G"] = {}, {}
        cur["g"] = None
    def activate(key):
        if cur["g"] == key: return
        flush()
        if key is not None:
            cur["g"] = key
            for l in a.measure:
                cur["S"][l] = torch.zeros(H, H, device=dev, dtype=torch.float64); cur["G"][l] = torch.zeros(H, H, device=dev, dtype=torch.float64)
    def hook(l):
        def f(mod, inp, out):
            if cur["g"] is None or not out.requires_grad: return
            xi = inp[0].detach().reshape(-1, H).double(); cur["S"][l].add_(xi.T @ xi)
            Gl = cur["G"][l]
            def acc(g):
                gd = g.detach().reshape(-1, H).double(); Gl.add_(gd.T @ gd)
            out.register_hook(acc)
        return f
    for l in a.measure: tail[l - a.first_resident].mlp.register_forward_hook(hook(l))

    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    info = {}
    def tail_pass(hs, ids_list, source, grad_flags, sample):
        """Run the resident layers. grad_flags[j]: accumulate S, G (needs backward). Returns sampled ids if sample."""
        out_ids, nll, agree = [], [], []
        for j in range(len(hs)):
            ids = ids_list[j]
            activate((source[j], group_of(j % NS)) if grad_flags[j] else None)
            torch.cuda.synchronize(); t0 = time.time()
            with torch.set_grad_enabled(grad_flags[j]):
                hj = hs[j].to(dev)
                if grad_flags[j]: hj = hj.requires_grad_(True)
                for layer in tail: hj = layer(hj, **kw, ple_input_ids=ids)
                z = (mixer(hj) @ head.T)[0].float()
            torch.cuda.synchronize(); t1 = time.time(); tm["fwd_tail_s"] += t1 - t0; tm["fwd_tail_tokens"] += a.seq_len
            with torch.no_grad():
                nl, ag, sm = [], [], []
                for c0 in range(0, a.seq_len - 1, 128):   # chunked: full-vocabulary temporaries are 0.5 GB per 512 rows
                    zc = z.detach()[c0:min(c0 + 128, a.seq_len - 1)]; tg = ids[0, c0 + 1:c0 + 1 + zc.shape[0]]
                    nl.append(torch.logsumexp(zc, -1) - zc.gather(1, tg[:, None])[:, 0]); ag.append((zc.argmax(-1) == tg).float())
                    if sample: sm.append(torch.multinomial(torch.softmax(zc, -1), 1, generator=gen)[:, 0])
                nll.append(torch.cat(nl).mean().item()); agree.append(torch.cat(ag).mean().item())
                if sample:
                    nid = ids.clone(); nid[0, 1:] = torch.cat(sm); out_ids.append(nid)
            if grad_flags[j]:
                top = z.topk(2, dim=-1).indices.detach()
                margin = z.gather(1, top[:, :1]) - z.gather(1, top[:, 1:])
                margin.sum().backward()
                torch.cuda.synchronize(); tm["bwd_s"] += time.time() - t1; tm["bwd_tokens"] += a.seq_len
            hs[j] = None; del z
        activate(None)
        return out_ids, float(np.mean(nll)), float(np.mean(agree))

    def offload(to):
        t0 = time.time()
        for layer in tail: layer.to(to)
        torch.cuda.empty_cache(); torch.cuda.synchronize(); tm["offload_s"] += time.time() - t0

    # step 0: FineWeb sequences (stats) and FineWeb prefixes of the self-sampled sources (sampling only)
    t0 = time.time(); print("pass 0: stream F + prefixes", flush=True)
    hs = stream(F_ids + P_ids)
    n = len(F_ids)
    flags = [True] * n + [False] * len(P_ids)
    srcs = ["F"] * n + ["Y0"] * len(P_ids)
    # prefixes are indexed after the F block; group_of uses j % NS only for grad_flags True entries
    new_ids, nll_f, acc_f = tail_pass(hs, F_ids + P_ids, srcs, flags, sample=True)
    cur_ids = new_ids[n:]
    info["F"] = {"nll_real_next_token": float(nll_f), "top1_acc": float(acc_f)}   # mean over F and prefix docs
    tm["passes"].append({"name": "pass0_F_and_prefix_sampling", "seconds": time.time() - t0})
    print(f"pass 0 done {time.time() - t0:.0f}s nll {nll_f:.3f} acc {acc_f:.3f}", flush=True)
    for step in range(1, a.k + 1):
        t0 = time.time(); print(f"pass {step}: stream Y{step}", flush=True)
        offload("cpu")
        hs = stream(cur_ids)
        offload(dev)
        last = step == a.k
        new_ids, nll_y, acc_y = tail_pass(hs, cur_ids, [f"Y{step}"] * len(cur_ids), [True] * len(cur_ids), sample=not last)
        info[f"Y{step}"] = {"nll_own_token": float(nll_y), "top1_acc_on_own_tokens": float(acc_y)}
        if not last: cur_ids = new_ids
        torch.save({"stats": stats, "info": info, "tm": tm}, a.snap)
        tm["passes"].append({"name": f"pass{step}_Y{step}", "seconds": time.time() - t0})
        print(f"pass {step} done {time.time() - t0:.0f}s nll {nll_y:.3f}", flush=True)
    tm["total_collect_s"] = time.time() - T0
    snaps = {"stats": stats, "info": info, "tm": tm}
    torch.save(snaps, a.snap)
    return snaps

def bits(w, R):
    """Water-filling: b = max(0, log4(w/theta)) with mean(b) = R; returns b."""
    lw = torch.log(w.clamp_min(1e-300)); ln4 = float(np.log(4.0))
    lo, hi = lw.min().item() - R * ln4 - 1.0, lw.max().item()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ((lw - mid) / ln4).clamp_min(0).mean().item() > R: lo = mid
        else: hi = mid
    return ((lw - 0.5 * (lo + hi)) / ln4).clamp_min(0)

def eig(C):
    ev, V = torch.linalg.eigh(C); return ev.flip(0).clamp_min(0), V.flip(1)

def analyze(snaps):
    st = snaps["stats"]
    T = lambda x: torch.from_numpy(x).to(dev)
    res = {"model": a.model, "nc": a.nc, "nh": a.nh, "seq_len": a.seq_len, "cal_tokens_per_source": a.nc * a.seq_len,
           "heldout_tokens_per_source": a.nh * a.seq_len, "rates": a.rates, "topk": a.topk, "dim": H, "info": snaps["info"],
           "timing": snaps["tm"], "variants": {}}
    for k in range(1, a.k + 1):
        Y = f"Y{k}"
        def get(src, g, l): return T(st[(src, g)]["S"][l]), T(st[(src, g)]["G"][l])
        var = {}
        for l in a.measure:
            def comb(parts):
                S = sum(get(s, g, l)[0] for s, g in parts); G = sum(get(s, g, l)[1] for s, g in parts); return S, G
            cal = {"F": comb([("F", "a"), ("F", "b")]), "Y": comb([(Y, "a"), (Y, "b")]), "F+Y": comb([("F", "a"), (Y, "a")])}
            ho = {"F": comb([("F", "h")]), "Y": comb([(Y, "h")])}
            out = {"regret": {}, "overlap_top": {}, "trace": {}}
            eigs = {c: (eig(cal[c][0]), eig(cal[c][1])) for c in cal}   # ((lam, V), (mu, U))
            for c in cal:
                (lam, V), (mu, U) = eigs[c]
                what = torch.outer(mu, lam).reshape(-1).clamp_min(1e-300)
                for h in ho:
                    Sho, Gho = ho[h]
                    dv = torch.einsum("ij,ij->j", V, Sho @ V); du = torch.einsum("ij,ij->j", U, Gho @ U)
                    w = torch.outer(du, dv).reshape(-1).clamp_min(1e-300)
                    for R in a.rates:
                        bh = bits(what, R); bo = bits(w, R)
                        ch = (w * 4.0 ** -bh).sum(); co = (w * 4.0 ** -bo).sum(); cu = (w * 4.0 ** -R).sum()
                        act = bh > 0
                        out["regret"][f"cal{c}_ho{h}_R{R}"] = {
                            "regret": float(ch / co), "uniform_over_opt": float(cu / co),
                            "zero_bit_cost_share_what": float(w[~act].sum() / ch), "zero_bit_cost_share_opt": float(w[bo == 0].sum() / co),
                            "zero_bit_fraction_what": float((~act).double().mean()), "zero_bit_fraction_opt": float((bo == 0).double().mean())}
            # split-half noise floor uses single-source halves a and b
            halves = {"F_a": ("F", "a"), "F_b": ("F", "b"), "Y_a": (Y, "a"), "Y_b": (Y, "b")}
            hb = {n: (eig(get(*sg, l)[0])[1], eig(get(*sg, l)[1])[1]) for n, sg in halves.items()}
            def ov(B1, B2):
                sv = torch.linalg.svdvals(B1[:, :a.topk].T @ B2[:, :a.topk]); return {"mean_cos2": float((sv ** 2).mean()), "min_cos": float(sv.min())}
            for side, i in (("S", 0), ("G", 1)):
                out["overlap_top"][f"{side}_F_vs_Y"] = ov(eigs["F"][i][1], eigs["Y"][i][1])
                out["overlap_top"][f"{side}_Fa_vs_Fb"] = ov(hb["F_a"][i], hb["F_b"][i])
                out["overlap_top"][f"{side}_Ya_vs_Yb"] = ov(hb["Y_a"][i], hb["Y_b"][i])
                out["overlap_top"][f"{side}_Fa_vs_Ya"] = ov(hb["F_a"][i], hb["Y_a"][i])
            tr = lambda M_: float(torch.trace(M_))
            out["trace"] = {"S_cal_Y_over_F": tr(cal["Y"][0]) / tr(cal["F"][0]), "G_cal_Y_over_F": tr(cal["Y"][1]) / tr(cal["F"][1]),
                            "S_ho_Y_over_F": tr(ho["Y"][0]) / tr(ho["F"][0]), "G_ho_Y_over_F": tr(ho["Y"][1]) / tr(ho["F"][1]),
                            "S_cal_F_trace_per_token": tr(cal["F"][0]) / (a.nc * a.seq_len), "G_cal_F_trace_per_token": tr(cal["F"][1]) / (a.nc * a.seq_len)}
            for h in ho:   # weights-only: uniform b = R on every coefficient, no activation statistics
                Sho, Gho = ho[h]
                mo = torch.outer(eig(Gho)[0], eig(Sho)[0]).reshape(-1).clamp_min(1e-300)   # held-out own eigenbasis (oracle)
                for R in a.rates:
                    co = (mo * 4.0 ** -bits(mo, R)).sum(); cu = float(torch.trace(Sho) * torch.trace(Gho)) * 4.0 ** -R
                    out["regret"][f"calW_ho{h}_R{R}"] = {"regret": float(cu / co), "denominator": "held-out own-eigenbasis optimum"}
            var[str(l)] = out
            print(f"k={k} layer {l}", {kk: round(v["regret"], 4) for kk, v in out["regret"].items()}, flush=True)
            print("   overlap", {kk: round(v["mean_cos2"], 3) for kk, v in out["overlap_top"].items()}, "trace", {kk: round(v, 4) for kk, v in out["trace"].items()}, flush=True)
        res["variants"][f"k{k}"] = var
    return res

if a.analyze_only: snaps = torch.load(a.snap, weights_only=False)
else: snaps = collect()
t1 = time.time(); res = analyze(snaps); res["analysis_seconds"] = time.time() - t1
json.dump(res, open(a.out, "w"), indent=1)

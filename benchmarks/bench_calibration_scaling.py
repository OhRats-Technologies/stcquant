"""Calibration-size scaling of Qwen4 allocation statistics (Kronecker allocation, DecisionSubspace.lean).

At each measured layer, per-sequence accumulation of
  S = sum_t x_t x_t^T   (MoE block input)
  G = sum_t d_t d_t^T   (gradient of the summed top-1 margin w.r.t. the MoE block output)
as in bench_decision_ranks.py. The first --heldout sequences form a held-out set; the next --pool sequences are a
disjoint calibration pool. Cumulative sums over the first N tokens of the pool are snapshotted at --sizes (in tokens).
Analysis, per layer and N, with U = eigenvectors of G_N and V = eigenvectors of S_N:
  1. principal-angle overlap of the top-k eigenspaces against the largest N: mean cos^2 and min cos.
  2. weights w_hat_ij = mu_i lam_j (eigenvalues of G_N, S_N) against held-out w_ij = (U^T G_ho U)_ii (V^T S_ho V)_jj.
     Water-filling b = max(0, log4(w/theta)) with mean R. Reported: cost(w_hat alloc)/cost(w alloc) on w, and the share of
     held-out cost carried by zero-bit coefficients. No quantization is run; the cost model is sum w 4^-b.
  3. AM/GM of w/w_hat over coefficients active under w_hat.
Documents are one 512-token (seq_len) prefix each, so held-out and pool are disjoint documents.
"""
import argparse, json, re, struct, time, os
import numpy as np, torch, pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoConfig
from tokenizers import Tokenizer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--parquet", required=True)
p.add_argument("--heldout", type=int, default=64); p.add_argument("--pool", type=int, default=256)
p.add_argument("--seq_len", type=int, default=512)
p.add_argument("--first_resident", type=int, required=True)
p.add_argument("--measure", type=int, nargs="+", required=True)
p.add_argument("--sizes", type=int, nargs="+", required=True, help="calibration sizes in tokens")
p.add_argument("--rates", type=float, nargs="+", default=[2.0, 3.0])
p.add_argument("--ks", type=int, nargs="+", default=[64, 256])
p.add_argument("--snap", required=True, help="scratch .pt file for snapshots (resume-safe output)")
p.add_argument("--analyze_only", action="store_true")
p.add_argument("--out", required=True)
a = p.parse_args()
assert all(l >= a.first_resident for l in a.measure)
dev = "cuda"; PFX = "model.language_model."
sizes_seq = [s // a.seq_len for s in a.sizes]
assert all(s % a.seq_len == 0 for s in a.sizes) and max(sizes_seq) <= a.pool
H = 2048

def collect():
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

    nseq = a.heldout + a.pool
    tok = Tokenizer.from_file(f"{a.model}/tokenizer-compat/tokenizer.json")
    docs = []
    for b in pq.ParquetFile(a.parquet).iter_batches(batch_size=256, columns=["text"]):
        for t in b.column("text").to_pylist():
            ids = tok.encode(t).ids
            if len(ids) >= a.seq_len: docs.append(ids[:a.seq_len])
            if len(docs) == nseq: break
        if len(docs) == nseq: break
    assert len(docs) == nseq
    ids = torch.tensor(docs, device=dev)

    emb = tensors(f"{PFX}embed_tokens.")["weight"].to(dev)
    rot = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(dev)
    x0 = torch.nn.functional.embedding(ids[:1], emb)
    pos = torch.arange(a.seq_len, device=dev).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(x0, pos)
    masks = {"indexed_attention": create_compression_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None),
             "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None)}
    kw = dict(position_embeddings=pe, attention_mask=masks["indexed_attention"], conv_mask=masks["linear_attention"], cache=None)
    # hidden states of all sequences live on the CPU between streamed layers
    hs = [torch.nn.functional.embedding(ids[j:j + 1], emb).repeat(1, 1, cfg.hc_count).cpu() for j in range(nseq)]
    del emb, x0; torch.cuda.empty_cache()

    with torch.no_grad():
        for i in range(a.first_resident):
            layer = build_layer(i); t0 = time.time()
            for j in range(nseq):
                hs[j] = layer(hs[j].to(dev), **kw, ple_input_ids=ids[j:j + 1]).cpu()
            del layer; torch.cuda.empty_cache()
            print(f"layer {i} streamed {time.time() - t0:.0f}s", flush=True)

    tail = [build_layer(i) for i in range(a.first_resident, cfg.num_hidden_layers)]
    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.to_empty(device=dev); mixer.load_state_dict(tensors(f"{PFX}hyper_connection_mixer."), assign=True)
    mixer.to(dev).to(torch.bfloat16)
    head = tensors("lm_head.")["weight"].to(dev)
    assert cfg.hidden_size == H

    S = {l: torch.zeros(H, H, device=dev, dtype=torch.float64) for l in a.measure}
    G = {l: torch.zeros(H, H, device=dev, dtype=torch.float64) for l in a.measure}
    def hook(l):
        def f(mod, inp, out):
            xi = inp[0].detach().reshape(-1, H).double(); S[l].add_(xi.T @ xi)
            def acc(g):
                gd = g.detach().reshape(-1, H).double(); G[l].add_(gd.T @ gd)
            out.register_hook(acc)
        return f
    for l in a.measure: tail[l - a.first_resident].mlp.register_forward_hook(hook(l))

    snaps = {"sizes_tokens": a.sizes, "heldout": {}, "cal": {}}
    def snap(dst):
        dst["S"] = {l: S[l].cpu().numpy().copy() for l in a.measure}
        dst["G"] = {l: G[l].cpu().numpy().copy() for l in a.measure}
    agree, t0 = [], time.time()
    for j in range(nseq):
        hj = hs[j].to(dev).requires_grad_(True)
        for layer in tail:
            hj = layer(hj, **kw, ple_input_ids=ids[j:j + 1])
        z = (mixer(hj) @ head.T).float()[0]
        top = z.topk(2, dim=-1).indices.detach()
        margin = z.gather(1, top[:, :1]) - z.gather(1, top[:, 1:])
        margin.sum().backward()
        agree.append((top[:-1, 0] == ids[j, 1:]).float().mean().item())
        hs[j] = None; del hj, z, top, margin; torch.cuda.empty_cache()
        n = j + 1
        if n == a.heldout:
            snap(snaps["heldout"])
            for l in a.measure: S[l].zero_(); G[l].zero_()
        elif n > a.heldout and (n - a.heldout) in sizes_seq:
            snaps["cal"][(n - a.heldout) * a.seq_len] = {}; snap(snaps["cal"][(n - a.heldout) * a.seq_len])
            torch.save(snaps, a.snap)
        if j % 8 == 0: print(f"seq {j + 1}/{nseq} {time.time() - t0:.0f}s acc {np.mean(agree):.3f}", flush=True)
    snaps["top1_accuracy"] = float(np.mean(agree)); snaps["tail_seconds"] = time.time() - t0
    torch.save(snaps, a.snap)
    return snaps

def bits(w, R):
    """Water-filling: b = max(0, log4(w/theta)) with mean(b) = R; returns b and ln theta."""
    lw = torch.log(w.clamp_min(1e-300)); ln4 = float(np.log(4.0))
    lo, hi = lw.min().item() - R * ln4 - 1.0, lw.max().item()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ((lw - mid) / ln4).clamp_min(0).mean().item() > R: lo = mid
        else: hi = mid
    lt = 0.5 * (lo + hi)
    return ((lw - lt) / ln4).clamp_min(0), lt

def eig(C):
    ev, V = torch.linalg.eigh(C); return ev.flip(0).clamp_min(0), V.flip(1)

def analyze(snaps):
    ns = sorted(snaps["cal"]); nref = ns[-1]
    res = {"model": a.model, "heldout_tokens": a.heldout * a.seq_len, "sizes_tokens": ns, "rates": a.rates, "ks": a.ks,
           "dim": H, "top1_accuracy": snaps.get("top1_accuracy"), "layers": {}}
    for l in a.measure:
        T = lambda x: torch.from_numpy(x).to(dev)
        Sho, Gho = T(snaps["heldout"]["S"][l]), T(snaps["heldout"]["G"][l])
        lamR, VR = eig(T(snaps["cal"][nref]["S"][l])); muR, UR = eig(T(snaps["cal"][nref]["G"][l]))
        out = {}
        for n in ns:
            lam, V = eig(T(snaps["cal"][n]["S"][l])); mu, U = eig(T(snaps["cal"][n]["G"][l]))
            r = {}
            for k in a.ks:
                for name, B, BR in (("S", V, VR), ("G", U, UR)):
                    sv = torch.linalg.svdvals(B[:, :k].T @ BR[:, :k])
                    r[f"overlap_{name}_k{k}"] = float((sv ** 2).mean()); r[f"mincos_{name}_k{k}"] = float(sv.min())
            what = torch.outer(mu, lam).reshape(-1).clamp_min(1e-300)
            dv = torch.einsum("ij,ij->j", V, Sho @ V); du = torch.einsum("ij,ij->j", U, Gho @ U)
            w = torch.outer(du, dv).reshape(-1).clamp_min(1e-300)
            for R in a.rates:
                bh, lth = bits(what, R); bo, _ = bits(w, R)
                ch = (w * 4.0 ** -bh).sum(); co = (w * 4.0 ** -bo).sum(); cu = (w * 4.0 ** -R).sum()
                act = bh > 0; ratio = w[act] / what[act]
                r[f"R{R}"] = {"regret_ratio": float(ch / co), "uniform_over_opt": float(cu / co),
                              "zero_bit_cost_share_what": float((w[~act]).sum() / ch),
                              "zero_bit_cost_share_opt": float((w[bo == 0]).sum() / co),
                              "zero_bit_fraction_what": float((~act).double().mean()), "zero_bit_fraction_opt": float((bo == 0).double().mean()),
                              "am_gm_w_over_what": float(torch.exp(torch.log(ratio.mean()) - torch.log(ratio).mean()))}
            out[str(n)] = r
            print(l, n, {k: (round(v, 4) if isinstance(v, float) else {kk: round(vv, 4) for kk, vv in v.items()}) for k, v in r.items() if k.startswith("R") or "k64" in k}, flush=True)
        res["layers"][str(l)] = out
    return res

if a.analyze_only: snaps = torch.load(a.snap, weights_only=False)
else: snaps = collect()
t1 = time.time(); res = analyze(snaps); res["analysis_seconds"] = time.time() - t1; res["tail_seconds"] = snaps.get("tail_seconds")
json.dump(res, open(a.out, "w"), indent=1)

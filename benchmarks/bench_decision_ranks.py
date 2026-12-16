"""Effective input and decision ranks of Qwen4 MoE blocks (DecisionSubspace.lean).

For each measured layer, accumulate over calibration tokens
  S = sum_t x_t x_t^T   (x_t: the MoE block input; world input side, span V)
  G = sum_t d_t d_t^T   (d_t: gradient of the summed top-1 margin z[top1] - z[top2] w.r.t. the block output;
                         decision readout side, span U)
and report, per energy fraction f, the smallest rank holding f of the trace. With rank r on the output side
and s on the input side, the core U^T W V has r*s entries against m*n for the block's 2048 x 2048 map, and
1 - f bounds the share of energy left to the leakage terms of readout_error_le.

d_t sums the margins of every position, so it includes the effect of token t on later positions through
attention. Layers below --first_resident run once, streamed one at a time, without gradients; the rest stay
on the GPU for the backward pass. The n-gram table is memory-mapped and gathered on the CPU.
"""
import argparse, json, re, struct
import numpy as np, torch, pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoConfig
from tokenizers import Tokenizer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--parquet", required=True)
p.add_argument("--seqs", type=int, required=True); p.add_argument("--seq_len", type=int, required=True)
p.add_argument("--first_resident", type=int, required=True)
p.add_argument("--measure", type=int, nargs="+", required=True)
p.add_argument("--fractions", type=float, nargs="+", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
assert all(l >= a.first_resident for l in a.measure)
dev = "cuda"; PFX = "model.language_model."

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
        if len(docs) == a.seqs: break
    if len(docs) == a.seqs: break
ids = torch.tensor(docs, device=dev)

emb = tensors(f"{PFX}embed_tokens.")["weight"].to(dev)
x = torch.nn.functional.embedding(ids, emb); del emb
rot = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(dev)
pos = torch.arange(a.seq_len, device=dev).view(1, 1, -1).expand(3, a.seqs, -1)
pe = rot(x, pos)
masks = {"indexed_attention": create_compression_mask(config=cfg, inputs_embeds=x[:1], attention_mask=None, cache=None),
         "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=x[:1], attention_mask=None, cache=None)}
kw = dict(position_embeddings=pe, attention_mask=masks["indexed_attention"], conv_mask=masks["linear_attention"],
          cache=None, ple_input_ids=ids)
h = x.repeat(1, 1, cfg.hc_count)

with torch.no_grad():
    for i in range(a.first_resident):
        layer = build_layer(i)
        h = torch.cat([layer(h[j:j + 1], **{**kw, "position_embeddings": tuple(t[j:j + 1] for t in pe),
                                            "ple_input_ids": ids[j:j + 1]}) for j in range(a.seqs)])
        del layer; torch.cuda.empty_cache()
        print(f"layer {i} streamed", flush=True)

tail = [build_layer(i) for i in range(a.first_resident, cfg.num_hidden_layers)]
with torch.device("meta"):
    mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
mixer.to_empty(device=dev); mixer.load_state_dict(tensors(f"{PFX}hyper_connection_mixer."), assign=True)
mixer.to(dev).to(torch.bfloat16)
head = tensors("lm_head.")["weight"].to(dev)

H = cfg.hidden_size
S = {l: torch.zeros(H, H, device=dev, dtype=torch.float64) for l in a.measure}
G = {l: torch.zeros(H, H, device=dev, dtype=torch.float64) for l in a.measure}
def hook(l):
    def f(mod, inp, out):
        xi = inp[0].detach().reshape(-1, H).double(); S[l].add_(xi.T @ xi)
        def acc(g):
            gd = g.detach().reshape(-1, H).double(); G[l].add_(gd.T @ gd)  # returns None: a hook may not change the gradient
        out.register_hook(acc)
    return f
for l in a.measure: tail[l - a.first_resident].mlp.register_forward_hook(hook(l))

agree = []
for j in range(a.seqs):
    hj = h[j:j + 1].detach().requires_grad_(True)
    for layer in tail:
        hj = layer(hj, **{**kw, "position_embeddings": tuple(t[j:j + 1] for t in pe), "ple_input_ids": ids[j:j + 1]})
    z = (mixer(hj) @ head.T).float()[0]
    top = z.topk(2, dim=-1).indices.detach()
    margin = z.gather(1, top[:, :1]) - z.gather(1, top[:, 1:])
    margin.sum().backward()
    agree.append((top[:-1, 0] == ids[j, 1:]).float().mean().item())
    print(f"seq {j} backward, next-token top-1 accuracy {agree[-1]:.3f}", flush=True)

def ranks(C):
    ev = torch.linalg.eigvalsh(C).flip(0).clamp_min(0).cpu().numpy()
    cum = np.cumsum(ev) / ev.sum()
    rk = {str(f): int(np.searchsorted(cum, f) + 1) for f in a.fractions}
    # Predicted two-sided gain of the top-k eigenvalues: 10 log10(arithmetic mean / geometric mean).
    gain = {f: float(10 * np.log10(ev[:k].mean() / np.exp(np.log(np.maximum(ev[:k], np.finfo(np.float64).tiny)).mean())))
            for f, k in rk.items()}
    return rk, float(ev.sum() ** 2 / (ev ** 2).sum()), gain, ev

res = {"model": a.model, "tokens": a.seqs * a.seq_len, "dim": H, "top1_accuracy": float(np.mean(agree)), "layers": {}}
eigs = {}
for l in a.measure:
    rs, prs, gs, es = ranks(S[l]); rg, prg, gg, eg = ranks(G[l])
    eigs[f"S_{l}"], eigs[f"G_{l}"] = es, eg
    res["layers"][str(l)] = {"input_rank": rs, "decision_rank": rg, "input_participation": prs,
        "decision_participation": prg, "input_gain_db": gs, "decision_gain_db": gg,
        "core_fraction": {f: rs[f] * rg[f] / H ** 2 for f in rs}}
    print(l, res["layers"][str(l)], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
np.savez(re.sub(r"\.json$", "", a.out) + ".npz", **eigs)

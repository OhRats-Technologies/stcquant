# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.10.0",
#   "triton",
#   "safetensors>=0.7.0",
#   "huggingface_hub",
#   "transformers",
#   "tokenizers",
#   "numpy",
#   "sympy",
#   "Pillow",
#   "datasets",
# ]
# ///
"""Shared builder for the experimental 6 GB DeepSeek-V4.1-Flash-1214 pipeline.

Imports the lazy-expert classes from hf_job_dsv41_eval_e2e (copied next to this file in the
job directory). Three checkpoint modes share one builder:

  native  teacher: source MXFP4/FP8 shards in /model, native engram rows.
  pack    6 GB student: rANS dense trunk, rANS kept experts only (pruned experts are masked in
          the router bias), engram hot rows as STC2 codes plus one shared fallback row.
  stc1    reference: stc-1.0 rANS checkpoint with the full stc2-2.19 engram table.

Every path runs the inference model in batched prefill mode (max_batch_size > 1). The head
can be replaced by an identity so that hidden states are returned and logits are computed in
chunks outside the model (avoids a [B, S, V] fp32 tensor).
"""
import json
import struct
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

from safetensors.torch import safe_open

sys.path.insert(0, "/stcquant_root")
from stcquant import apply_inverse_transform, make_rht_signs  # noqa: E402
from stcquant.auto_compress import _decode_stc2_block_vectorized  # noqa: E402
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate  # noqa: E402
from stcquant.fused_attention import STCQuantTurboCodec  # noqa: E402

import hf_job_dsv41_eval_e2e as E  # noqa: E402  (copied into the job directory)

N_EXPERTS = 384
N_LAYERS = 40
D_MODEL = 5120
ROUTED_BLOCK = 256
PRUNED_BIAS = -1.0e4
NSHARDS = 48
MODEL_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def shard_name(i: int) -> str:
    return f"model-{i:05d}-of-{NSHARDS:05d}.safetensors"


def engram_shard_for_layer(layer_id: int) -> str:
    return "model-00047-of-00048.safetensors" if layer_id == 1 else "model-00048-of-00048.safetensors"


# When True, HotEngram keeps the STC2 codes resident and decodes rows on lookup
# instead of materializing the full BF16 table at load.
HOT_ENGRAM_CODED = False

# When True, HotEngram streams STC2 codes from the shard file on each lookup
# (mmap-backed slices; nothing resident in RAM or VRAM beyond OS page cache).
HOT_ENGRAM_STREAM = False


class HotEngram(nn.Module):
    """Engram lookup with a hot-row table and one shared fallback row.

    Hot rows are STC2 Turbo codes (70 B per 256-dim row). Any row id not in the hot table
    returns the shared fallback row. Ids are sorted int64; lookup is a binary search.
    """

    def __init__(self, shard_path: str, layer_id: int, codec_stc2, signs_128, device, coded: bool = False, stream: bool = False):
        super().__init__()
        base = f"layers.{layer_id}.engram.hot"
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            ids = f.get_tensor(f"{base}.ids")
            M = f.get_tensor(f"{base}.stc2_m")
            sc = f.get_tensor(f"{base}.stc2_scale")
            s0 = f.get_tensor(f"{base}.stc2_s0")
            fb = f.get_tensor(f"{base}.fallback")
        self.n_hot = int(ids.numel())
        self.coded = coded
        self.stream = stream
        self.codec_stc2 = codec_stc2 if (coded or stream) else None
        self.signs_128 = signs_128 if (coded or stream) else None
        if stream:
            self.ids_cpu = ids.to(torch.int32)
            self.ids = self.ids_cpu
            self.fallback = fb.to(device=device, dtype=torch.bfloat16)
            # Row reads go through os.pread on the shard file. Safetensors slice
            # indexing returns views into full-tensor loads (65 MB each here), which
            # would keep one full load alive per requested row.
            self._fd = os.open(shard_path, os.O_RDONLY)
            self._m_base, _, _ = _safetensors_entry(shard_path, f"{base}.stc2_m")
            self._sc_base, _, _ = _safetensors_entry(shard_path, f"{base}.stc2_scale")
            self._s0_base, _, _ = _safetensors_entry(shard_path, f"{base}.stc2_s0")
            self.table = None
            return
        if coded:
            self.ids = ids.to(device=device)
            self.fallback = fb.to(device=device, dtype=torch.bfloat16)
            self.codes_m = M.to(device=device).contiguous()
            self.codes_scale = sc.to(device=device).contiguous()
            self.codes_s0 = s0.to(device=device).contiguous()
            self.table = None
            return
        self.ids = ids.to(device=device, dtype=torch.int64)
        self.fallback = fb.to(device=device, dtype=torch.bfloat16)
        chunks = []
        step = 32768
        for st in range(0, self.n_hot, step):
            en = min(st + step, self.n_hot)
            U = en - st
            M_T = M[st:en].reshape(U * 2, 8).t().contiguous().to(device)
            sc_u = sc[st:en].reshape(-1).to(device)
            s0_u = s0[st:en].reshape(-1).to(device)
            dec_rot = _decode_stc2_block_vectorized(codec_stc2, M_T, sc_u, s0_u)
            chunks.append(apply_inverse_transform(dec_rot, signs_128).reshape(U, 256).to(torch.bfloat16))
        self.table = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, 256), dtype=torch.bfloat16, device=device)

    @torch.no_grad()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if getattr(self, "stream", False):
            return self._forward_stream(indices)
        flat = indices.reshape(-1).to(self.ids.device, self.ids.dtype)
        if self.n_hot == 0:
            return self.fallback.expand(flat.numel(), 256).reshape(*indices.shape, 256)
        pos = torch.searchsorted(self.ids, flat).clamp_(max=self.n_hot - 1)
        hit = self.ids[pos] == flat
        if self.coded:
            u = flat.numel()
            M_T = self.codes_m[pos].reshape(u * 2, 8).t().contiguous()
            sc_u = self.codes_scale[pos].reshape(-1)
            s0_u = self.codes_s0[pos].reshape(-1)
            dec_rot = _decode_stc2_block_vectorized(self.codec_stc2, M_T, sc_u, s0_u)
            rows = apply_inverse_transform(dec_rot, self.signs_128).reshape(u, 256).to(torch.bfloat16)
        else:
            rows = self.table[pos]
        out = torch.where(hit.unsqueeze(-1), rows, self.fallback.unsqueeze(0))
        return out.reshape(*indices.shape, 256)

    @torch.no_grad()
    def _forward_stream(self, indices: torch.Tensor) -> torch.Tensor:
        """Hot-row lookup that reads STC2 codes from the shard file per lookup.

        Ids are mapped through the sorted hot id list on CPU; misses take the shared
        fallback row, exactly as the coded and table modes."""
        dev = indices.device
        flat = indices.reshape(-1).to("cpu", torch.int32)
        if self.n_hot == 0:
            return self.fallback.expand(flat.numel(), 256).reshape(*indices.shape, 256)
        uniq, inv = torch.unique(flat, return_inverse=True)
        pos = torch.searchsorted(self.ids_cpu, uniq).clamp_(max=self.n_hot - 1)
        hit = self.ids_cpu[pos] == uniq
        out_u = self.fallback.unsqueeze(0).expand(uniq.numel(), 256).contiguous()
        hit_rows = pos[hit]
        if hit_rows.numel():
            rows_list = hit_rows.tolist()
            u = len(rows_list)
            m_np = np.empty((u, 2, 8), dtype=np.int32)
            sc_np = np.empty((u, 2), dtype=np.float16)
            s0_np = np.empty((u, 2), dtype=np.uint8)
            for j, r in enumerate(rows_list):
                m_np[j] = np.frombuffer(os.pread(self._fd, 64, self._m_base + r * 64), dtype=np.int32).reshape(2, 8)
                sc_np[j] = np.frombuffer(os.pread(self._fd, 4, self._sc_base + r * 4), dtype=np.float16).reshape(2)
                s0_np[j] = np.frombuffer(os.pread(self._fd, 2, self._s0_base + r * 2), dtype=np.uint8).reshape(2)
            M_T = torch.from_numpy(m_np).to(dev).reshape(u * 2, 8).t().contiguous()
            dec_rot = _decode_stc2_block_vectorized(self.codec_stc2, M_T,
                                                    torch.from_numpy(sc_np).to(dev).reshape(-1),
                                                    torch.from_numpy(s0_np).to(dev).reshape(-1))
            vals = apply_inverse_transform(dec_rot, self.signs_128).reshape(u, 256).to(torch.bfloat16)
            out_u[hit] = vals
        return out_u[inv.to(dev)].reshape(*indices.shape, 256)


class CalStats:
    """Per-layer routing statistics accumulated over one calibration forward."""

    def __init__(self, device):
        self.counts = torch.zeros((N_LAYERS, N_EXPERTS), dtype=torch.float64, device=device)
        self.mass = torch.zeros((N_LAYERS, N_EXPERTS), dtype=torch.float64, device=device)
        self.sens = torch.zeros((N_LAYERS, N_EXPERTS), dtype=torch.float64, device=device)
        self.engram_rows = {}  # layer_id -> list of CPU int64 tensors


class CalMoEWrapper(E.LazyMoEWrapper):
    """LazyMoEWrapper that records usage counts, routing mass, and sensitivity per expert.

    sensitivity(l, e) = sum over routed tokens of w_te * ||expert_e(x_t)||_2 (unweighted
    expert output, routing weight applied once). Usage x sensitivity ranking is derived from it.
    """

    def __init__(self, *args, stats: CalStats, **kw):
        super().__init__(*args, **kw)
        self.stats = stats

    @torch.no_grad()
    def forward(self, x: torch.Tensor, image_mask=None) -> torch.Tensor:
        shape = x.size()
        x2 = x.view(-1, self.dim)
        weights, indices = self.gate(x2, None)
        y = torch.zeros_like(x2, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        active = [i for i in range(self.n_routed_experts) if counts[i] > 0]
        group = 32
        WATCHDOG.beat("moe")
        for g0 in range(0, len(active), group):
            ids_g = active[g0:g0 + group]
            with ThreadPoolExecutor(max_workers=16) as ex:
                wts_g = list(ex.map(lambda i: self._load_expert_bf16(i, x.device), ids_g))
            for i, wts in zip(ids_g, wts_g):
                self._compute_expert(i, wts, x2, indices, weights, y)
            WATCHDOG.beat("moe")
        y += self.shared_experts(x2).float()
        return y.type_as(x).view(shape)

    def _compute_expert(self, i, wts, x2, indices, weights, y):
        """Apply expert i to its routed tokens and accumulate the weighted output into y."""
        w1, w2, w3 = wts
        idx, top = torch.where(indices == i)
        w = weights[idx, top].float()
        xi = x2[idx].to(torch.bfloat16)
        gate = F.linear(xi, w1).float()
        up = F.linear(xi, w3).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        hpre = F.silu(gate) * up
        out_unw = F.linear(hpre.to(torch.bfloat16), w2).float()
        self.stats.counts[self.layer_id, i] += idx.numel()
        self.stats.mass[self.layer_id, i] += w.double().sum()
        self.stats.sens[self.layer_id, i] += (w * out_unw.norm(dim=-1)).double().sum()
        y[idx] += w.unsqueeze(-1) * out_unw


class CalEngram(E.LazyEngramEmbedding):
    """Native engram lookup that records row ids and reads unique rows with parallel workers.

    Per-row reads on the mounted source were the calibration stall (sequential FUSE reads).
    Unique rows of one forward are fetched by a thread pool; the handle is only read from threads.
    """

    def __init__(self, *args, stats: CalStats, workers: int = 32, **kw):
        super().__init__(*args, **kw)
        self.stats = stats
        self.layer_id_rec = self.layer_id
        self.workers = workers

    def _row(self, i: int):
        with torch.device("cpu"):
            return self.w_slice[i], self.s_slice[i]

    @torch.no_grad()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat_cpu = indices.detach().reshape(-1).cpu().to(torch.int64)
        self.stats.engram_rows.setdefault(self.layer_id_rec, []).append(flat_cpu)
        dev = indices.device
        uniq, inv = torch.unique(flat_cpu, return_inverse=True)
        ul = uniq.tolist()
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            pairs = list(ex.map(self._row, ul, chunksize=64))
        with torch.device("cpu"):
            rows_w = torch.stack([p[0] for p in pairs], dim=0).to(dev).float()
            rows_s = torch.stack([p[1] for p in pairs], dim=0).to(dev).float()
        vals = (rows_w.unflatten(-1, (-1, 32)) * rows_s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return vals[inv.to(dev)].reshape(*indices.shape, 256)


def chunk_sparse_attn(attn_batch: int = 8):
    """Wrap the shim sparse_attn so each call sees at most attn_batch sequences, all queries.

    The shim gathers kv as [b, m, topk, d] in fp32 and builds [b, m, h, topk] softmax inputs, so
    peak memory scales linearly with b. Attention rows are independent across b and m, so
    splitting over b returns the same values as one batched call. Must run before `import model`.
    """
    import kernel as _kernel
    orig = _kernel.sparse_attn

    def wrapper(q, kv, attn_sink, topk_idxs, softmax_scale):
        outs = []
        for b0 in range(0, q.shape[0], attn_batch):
            b1 = min(b0 + attn_batch, q.shape[0])
            outs.append(orig(q[b0:b1], kv[b0:b1], attn_sink, topk_idxs[b0:b1], softmax_scale))
        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

    _kernel.sparse_attn = wrapper


def build_net(
    model_dir: str,
    shard_dir: str,
    engram_dir: str,
    mode: str,
    tokenizer,
    device,
    *,
    max_seq_len: int = 512,
    max_batch: int = 1,
    attn_batch: int = 8,
    cache_entries: int = 0,
    stats: CalStats | None = None,
    rate_bpe: float = 0.80,
    dense_rate: float = 2.50,
    engram_hot_rows: int | None = None,
):
    """Build the inference Transformer with lazily streamed experts.

    mode "native": teacher, MoE reads MXFP4 source rows (stats optional).
    mode "pack" or "stc1": rANS experts and dense trunk. Engram is hot STC2 (pack) or full stc2 (stc1).
    """
    E.install_pytorch_kernel_shim()
    chunk_sparse_attn(attn_batch=attn_batch)
    inf_dir = os.path.join(model_dir, "inference")
    if inf_dir not in sys.path:
        sys.path.insert(0, inf_dir)
    import model as ds_model

    with open(os.path.join(inf_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg.update(dtype="bf16", expert_dtype="bf16", dspark_block_size=0, vision_n_layers=0,
               max_seq_len=max_seq_len, max_batch_size=max_batch, temperature=0.0)
    args = ds_model.ModelArgs(**cfg)
    torch.set_default_dtype(torch.bfloat16)

    _orig_linear = ds_model.linear

    def _safe_linear(x, weight, bias=None):
        if weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return F.linear(x.to(weight.dtype), weight, bias.to(weight.dtype) if bias is not None else None)
        return _orig_linear(x, weight, bias)

    ds_model.linear = _safe_linear

    with torch.device("meta"):
        net = ds_model.Transformer(args, tokenizer=tokenizer)
    net.engram_hash = ds_model.NgramHashState(args, net.engram_layout, tokenizer).to(device)

    codec_stc2 = STCQuantTurboCodec(D=128, device=device)
    signs_128 = make_rht_signs(128, seed=42, device=device)
    dense_codec = None
    dense_signs = None
    routed_codec = None
    routed_signs = None
    moe_mode = "native"
    if mode in ("pack", "stc1"):
        K_r, _ = find_kmax_for_rate(ROUTED_BLOCK, rate_bpe)
        routed_codec = GibbsRANSCodec(ROUTED_BLOCK, K_r, nu=4, q_bits=8, l_bits=16, device=device)
        routed_signs = make_rht_signs(ROUTED_BLOCK, seed=42, device=device)
        K_d, _ = find_kmax_for_rate(ROUTED_BLOCK, dense_rate)
        dense_codec = GibbsRANSCodec(ROUTED_BLOCK, K_d, nu=4, q_bits=8, l_bits=16, device=device)
        dense_signs = routed_signs
        moe_mode = "rans"

    with safe_open(os.path.join(shard_dir, shard_name(2)), framework="pt", device="cpu") as f:
        net.embed.weight = nn.Parameter(E._decode_dense_tensor(f, "embed", mode, device, dense_codec, dense_signs).to(torch.bfloat16), requires_grad=False)
    with safe_open(os.path.join(shard_dir, shard_name(43)), framework="pt", device="cpu") as f:
        net.norm.weight = nn.Parameter(f.get_tensor("norm.weight").to(device, torch.float32), requires_grad=False)
        net.head.weight = nn.Parameter(E._decode_dense_tensor(f, "head", mode, device, dense_codec, dense_signs).to(torch.float32), requires_grad=False)

    cache = E.GlobalExpertCache(max_entries=cache_entries)
    for lid in range(N_LAYERS):
        sp = os.path.join(shard_dir, shard_name(lid + 3))
        layer = net.layers[lid]
        with safe_open(sp, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for sub_name, mod in list(layer.named_modules()):
                if ".experts." in sub_name or sub_name.endswith(".experts") or sub_name.startswith("engram"):
                    continue
                prefix = f"layers.{lid}.{sub_name}" if sub_name else f"layers.{lid}"
                if isinstance(mod, ds_model.Linear):
                    w = E._decode_dense_tensor(f, prefix, mode, device, dense_codec, dense_signs)
                    mod.weight = nn.Parameter(w.to(torch.bfloat16), requires_grad=False)
                    mod.scale = None
                else:
                    for pname, _ in list(mod.named_parameters(recurse=False)):
                        full_k = f"{prefix}.{pname}" if sub_name else f"layers.{lid}.{pname}"
                        if full_k in keys:
                            t = f.get_tensor(full_k).to(device)
                            setattr(mod, pname, nn.Parameter(t, requires_grad=False))

        attn = layer.attn
        ds_model.precompute_freqs_cis.cache_clear()
        orig_sl, r_theta = (args.original_seq_len, args.compress_rope_theta) if attn.compress_ratio else (0, args.rope_theta)
        with torch.device(device):
            fc = ds_model.precompute_freqs_cis(
                attn.rope_head_dim, args.max_seq_len, orig_sl, r_theta, args.rope_factor, args.beta_fast, args.beta_slow
            ).to(device)
        attn.register_buffer("freqs_cis", fc, persistent=False)
        if getattr(attn, "indexer", None) is not None:
            attn.indexer.freqs_cis = fc
        for sub_n, sub_m in layer.named_modules():
            for bname, buf in list(sub_m.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    sub_m.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=device), persistent=False)

        layer.ffn.experts = nn.ModuleList()
        if mode == "native" and stats is not None:
            layer.ffn = CalMoEWrapper(lid, layer.ffn, sp, "native", cache, stats=stats)
        else:
            layer.ffn = E.LazyMoEWrapper(lid, layer.ffn, sp, moe_mode, cache, codec=routed_codec, signs=routed_signs, block_dim=ROUTED_BLOCK)

        if layer.engram is not None:
            eng_shard = os.path.join(engram_dir, engram_shard_for_layer(lid))
            with safe_open(eng_shard, framework="pt", device="cpu") as ef:
                for sub_k in ("q_weight", "k_weight"):
                    fk = f"layers.{lid}.engram.{sub_k}"
                    setattr(layer.engram, sub_k, nn.Parameter(ef.get_tensor(fk).to(device), requires_grad=False))
                layer.engram.wkv.weight = nn.Parameter(E._decode_dense_tensor(ef, f"layers.{lid}.engram.wkv", "any", device, dense_codec, dense_signs), requires_grad=False)
                layer.engram.wkv.scale = None
            if mode == "native":
                if stats is not None:
                    layer.engram.embed = CalEngram(eng_shard, lid, "native", stats=stats)
                else:
                    layer.engram.embed = E.LazyEngramEmbedding(eng_shard, lid, "native")
            elif mode == "pack":
                layer.engram.embed = HotEngram(eng_shard, lid, codec_stc2, signs_128, device, coded=HOT_ENGRAM_CODED, stream=HOT_ENGRAM_STREAM)
            else:
                layer.engram.embed = E.LazyEngramEmbedding(eng_shard, lid, "stc2", codec_stc2=codec_stc2, signs_128=signs_128)
        WATCHDOG.beat("build")
        if lid % 10 == 9:
            print(f"    built layers 0..{lid}", flush=True)

    for n, b in net.named_buffers():
        assert b is None or not b.is_meta, f"Meta buffer remaining: {n}"
    for n, p in net.named_parameters():
        assert p is None or not p.is_meta, f"Meta param remaining: {n}"
    return net, cache


def zero_caches(net):
    for n, b in net.named_buffers():
        if b is not None and ("cache" in n):
            b.zero_()


@torch.no_grad()
def batched_prefill_hidden(net, ids: torch.Tensor, device) -> torch.Tensor:
    """Run one batched teacher-forced prefill and return the normed hidden states [B, S, D] bf16."""
    holder = {}
    orig = net.head.forward

    def capture(x, full_logits=True):
        holder["h"] = x.detach()
        return x  # identity; the model's sample() argmax result is ignored

    net.head.forward = capture
    try:
        with torch.device(device):
            net.forward(ids.to(device), start_pos=0)
    finally:
        net.head.forward = orig
    return holder["h"]


@torch.no_grad()
def teacher_targets(net, hidden: torch.Tensor, ids: torch.Tensor, k: int = 64, chunk: int = 4):
    """Top-k log-probs, logZ, and target logit for positions 0..S-2 (predicting tokens 1..S-1).

    Returns CPU tensors: top_idx [B, S-1, k] int32, top_logp [B, S-1, k] fp32, logz [B, S-1],
    tgt_logit [B, S-1], top1 [B, S-1].
    """
    W = net.head.weight.float()
    B, S, _ = hidden.shape
    top_idx = torch.empty((B, S - 1, k), dtype=torch.int32)
    top_logp = torch.empty((B, S - 1, k), dtype=torch.float32)
    logz = torch.empty((B, S - 1), dtype=torch.float32)
    tgt = torch.empty((B, S - 1), dtype=torch.float32)
    for b0 in range(0, B, chunk):
        b1 = min(b0 + chunk, B)
        lg = F.linear(hidden[b0:b1, :-1].float(), W)  # [c, S-1, V]
        lz = torch.logsumexp(lg, dim=-1)
        vals, idx = lg.topk(k, dim=-1)
        tl = lg.gather(-1, ids[b0:b1, 1:].to(device=lg.device).unsqueeze(-1)).squeeze(-1)
        top_idx[b0:b1] = idx.to(torch.int32).cpu()
        top_logp[b0:b1] = (vals - lz.unsqueeze(-1)).cpu()
        logz[b0:b1] = lz.cpu()
        tgt[b0:b1] = tl.cpu()
        del lg
    return top_idx, top_logp, logz, tgt


@torch.no_grad()
def student_vs_teacher(net, hidden: torch.Tensor, ids: torch.Tensor, t_idx, t_logp, t_logz, t_tgt, chunk: int = 4):
    """Teacher-forced metrics for a student on the same held-out ids.

    KL is the coarse-grained lower bound on the full-vocabulary KL(teacher || student):
    top-64 teacher support plus one tail bucket on each side (data-processing inequality).
    """
    W = net.head.weight.float()
    B, S, _ = hidden.shape
    kl_sum = 0.0
    n = 0
    top1 = 0
    top5 = 0
    nll = 0.0
    for b0 in range(0, B, chunk):
        b1 = min(b0 + chunk, B)
        lg = F.linear(hidden[b0:b1, :-1].float(), W)
        lz = torch.logsumexp(lg, dim=-1)
        tl = lg.gather(-1, ids[b0:b1, 1:].to(lg.device).unsqueeze(-1)).squeeze(-1)
        nll += (lz - tl).sum().item()
        s_top1 = lg.argmax(dim=-1).cpu()
        s_top5 = lg.topk(5, dim=-1).indices.cpu()
        ti = t_idx[b0:b1].long()
        top1 += (s_top1 == ti[..., 0]).sum().item()
        top5 += (s_top5 == ti[..., :1]).any(dim=-1).sum().item()
        sl = lg.gather(-1, t_idx[b0:b1].long().to(lg.device)) - lz.unsqueeze(-1)  # student logp on teacher support
        pT = torch.exp(t_logp[b0:b1].to(lg.device))
        pS = torch.exp(sl)
        rT = (1.0 - pT.sum(-1)).clamp(min=1e-12)
        rS = (1.0 - pS.sum(-1)).clamp(min=1e-12)
        kl = (pT * (t_logp[b0:b1].to(lg.device) - sl)).sum(-1) + rT * (torch.log(rT) - torch.log(rS))
        kl_sum += kl.sum().item()
        n += kl.numel()
        del lg
    n_top = B * (S - 1)
    return {
        "kl_coarse_lb": kl_sum / n,
        "top1_agree": 100.0 * top1 / n_top,
        "top5_contains_teacher_top1": 100.0 * top5 / n_top,
        "nll_student": nll / n_top,
        "ppl_student": math.exp(nll / n_top),
    }


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    if x.sum() <= 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


@torch.no_grad()
def greedy_generate(net, tokenizer, prompt: str, device, n_new: int = 32):
    ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    zero_caches(net)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.device(device):
        out, _, _ = net.forward(inp, start_pos=0)
    nxt = int(out[0].item())
    gen = [nxt]
    pos = len(ids)
    for _ in range(n_new - 1):
        with torch.device(device):
            out, _, _ = net.forward(torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=pos)
        nxt = int(out[0].item())
        gen.append(nxt)
        pos += 1
        if nxt == tokenizer.eos_token_id:
            break
    return tokenizer.decode(gen, skip_special_tokens=True)


GEN_PROMPTS = [
    "The history of the Roman aqueducts begins with",
    "def merge_sorted(a, b):\n    \"\"\"Merge two sorted lists.\"\"\"\n",
    "Question: A train travels 60 miles in 1.5 hours. What is its average speed?\nAnswer:",
]


# ---------------------------------------------------------------------------
# Engram: precomputed row ids, bulk coalesced fetch, RAM-resident lookup.
# The forward never touches the source mount for engram rows.
# ---------------------------------------------------------------------------

def precompute_engram_ids(net, batches, device, chunk: int = 32):
    """Engram row ids every prefill will touch, without running the model.

    Calls the model's own NgramHashState with start_pos=0 on the same batch shapes the forward
    uses, so its cache writes match. Returns {layer_id: (unique_ids int64 sorted, counts int64)}.
    """
    per = {lid: [] for lid in ENGRAM_LAYER_IDS}
    with torch.no_grad():
        for t in batches:
            for c0 in range(0, t.shape[0], chunk):
                ids = t[c0:c0 + chunk].to(device)
                h = net.engram_hash(ids, 0, None)  # [B, S, n_engram_layers, cols]
                for lid in ENGRAM_LAYER_IDS:
                    li = net.layers[lid].engram.layer_hash_index
                    per[lid].append(h[:, :, li, :].reshape(-1).cpu().to(torch.int64).numpy())
    out = {}
    for lid in ENGRAM_LAYER_IDS:
        allids = np.concatenate(per[lid])
        u, c = np.unique(allids, return_counts=True)
        print(f"    engram L{lid}: {allids.size} lookups, {u.size} unique rows", flush=True)
        out[lid] = (u, c.astype(np.int64))
    return out


ENGRAM_LAYER_IDS = (1, 14)


def _safetensors_entry(path: str, name: str):
    """Absolute byte range of a tensor inside a safetensors file, from its header only."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    info = hdr[name]
    start, end = info["data_offsets"]
    return 8 + n + start, end - start, info["shape"]


def fetch_engram_rows(shard_path: str, lid: int, ids: np.ndarray, workers: int = 16,
                      gap: int = 256 * 1024, max_group: int = 64 * 1024 * 1024):
    """Bulk-read the rows `ids` of an engram table and its per-row scales.

    Row byte offsets are sorted and merged into range reads: neighbours closer than `gap` share a
    read, and a read is capped at `max_group` bytes. Reads run on `workers` threads with os.pread.
    Returns (ids, W uint8 [N, 256], S uint8 [N, 8]) with ids sorted and unique.
    """
    t0 = time.time()
    w_base, w_size, w_shape = _safetensors_entry(shard_path, f"layers.{lid}.engram.embed.weight")
    s_base, s_size, s_shape = _safetensors_entry(shard_path, f"layers.{lid}.engram.embed.scale")
    row_w, row_s = w_shape[1], s_shape[1]
    assert row_w == 256 and row_s == 8, (row_w, row_s)
    ids = np.asarray(ids, dtype=np.int64)
    fd = os.open(shard_path, os.O_RDONLY)

    def groups_for(base, rowb):
        offs = base + ids * rowb
        bounds = []
        g0 = 0
        for i in range(1, len(ids) + 1):
            if i == len(ids) or (offs[i] - (offs[i - 1] + rowb)) > gap or (offs[i] + rowb - offs[g0]) > max_group:
                bounds.append((g0, i))
                g0 = i
        return offs, bounds

    def read_group(offs, rowb, a, b):
        start = int(offs[a])
        end = int(offs[b - 1]) + rowb
        buf = os.pread(fd, end - start, start)
        arr = np.frombuffer(buf, dtype=np.uint8)
        idx = (offs[a:b] - start)[:, None] + np.arange(rowb)[None, :]
        return a, b, arr[idx]

    total_read = 0
    out = {}
    for name, base, rowb in (("W", w_base, row_w), ("S", s_base, row_s)):
        offs, bounds = groups_for(base, rowb)
        arr_out = np.empty((len(ids), rowb), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for a, b, rows in ex.map(lambda ab: read_group(offs, rowb, ab[0], ab[1]), bounds):
                arr_out[a:b] = rows
                WATCHDOG.beat("fetch")
        total_read += sum(int(offs[b - 1]) + rowb - int(offs[a]) for a, b in bounds)
        out[name] = arr_out
    os.close(fd)
    dt = time.time() - t0
    print(f"    engram L{lid} bulk fetch: {len(ids)} rows, read {total_read/1e9:.2f} GB in {dt:.0f}s "
          f"= {total_read/1e9/max(dt,1e-6):.2f} GB/s", flush=True)
    return ids, out["W"], out["S"]


class BulkEngram(nn.Module):
    """Engram lookup from RAM-resident rows. A row id absent from the fetched set raises."""

    def __init__(self, ids: np.ndarray, W: np.ndarray, S: np.ndarray, layer_id: int, stats: CalStats, device):
        super().__init__()
        self.layer_id = layer_id
        self.device = device
        self.stats = stats
        self.ids = ids
        self.W = torch.from_numpy(W)
        self.S = torch.from_numpy(S)
        # Only the teacher generation stage may fetch rows missing from the calibration set
        # (generated tokens are not known in advance). Calibration and held-out forwards must not.
        self.shard_path = None
        self.allow_fetch = False

    def _merge_missing(self, missing: np.ndarray):
        mid, mW, mS = fetch_engram_rows(self.shard_path, self.layer_id, missing)
        ids = np.concatenate([self.ids, mid])
        order = np.argsort(ids)
        self.ids = ids[order]
        o = torch.from_numpy(order)
        self.W = torch.cat([self.W, torch.from_numpy(mW)])[o]
        self.S = torch.cat([self.S, torch.from_numpy(mS)])[o]

    @torch.no_grad()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.detach().reshape(-1).cpu().to(torch.int64)
        self.stats.engram_rows.setdefault(self.layer_id, []).append(flat)
        q = flat.numpy()
        pos = np.searchsorted(self.ids, q)
        pos = np.clip(pos, 0, len(self.ids) - 1)
        miss = self.ids[pos] != q
        if miss.any():
            if not (self.allow_fetch and self.shard_path):
                raise AssertionError(f"engram miss: {int(miss.sum())} ids not in the fetched set (layer {self.layer_id})")
            self._merge_missing(np.unique(q[miss]))
            pos = np.clip(np.searchsorted(self.ids, q), 0, len(self.ids) - 1)
            miss = self.ids[pos] != q
            assert not miss.any(), "engram miss persists after on-demand fetch"
        pt = torch.from_numpy(pos)
        w = self.W[pt].view(torch.float8_e4m3fn).to(self.device).float()
        s = torch.exp2(self.S[pt].to(self.device).float() - 127.0)  # E8M0: 2^(byte - 127)
        vals = (w.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return vals.reshape(*indices.shape, 256)


# ---------------------------------------------------------------------------
# Checkpoints (private repo under checkpoints/) and watchdog.
# ---------------------------------------------------------------------------
import faulthandler  # noqa: E402
import threading  # noqa: E402


class Ckpt:
    """Stage outputs and markers in the private repo under checkpoints/."""

    def __init__(self, repo_id: str):
        from huggingface_hub import HfApi
        self.repo_id = repo_id
        self.api = HfApi()
        self.api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        self.files = set(self.api.list_repo_files(repo_id=repo_id, repo_type="model"))

    def has(self, name: str) -> bool:
        return f"checkpoints/{name}" in self.files

    def get(self, name: str) -> str:
        from huggingface_hub import hf_hub_download
        print(f"    resuming from checkpoints/{name}", flush=True)
        return hf_hub_download(self.repo_id, f"checkpoints/{name}", repo_type="model")

    def put(self, local_path: str, name: str):
        for attempt in range(5):
            try:
                self.api.upload_file(path_or_fileobj=local_path, path_in_repo=f"checkpoints/{name}",
                                     repo_id=self.repo_id, repo_type="model",
                                     commit_message=f"checkpoint: {name}")
                self.files.add(f"checkpoints/{name}")
                return
            except Exception as e:  # transient upload errors
                print(f"    [ckpt retry {attempt+1}] {name}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"checkpoint upload failed: {name}")

    def put_json(self, obj, name: str):
        p = f"/tmp/ckpt_{name.replace('/', '_')}"
        with open(p, "w") as f:
            json.dump(obj, f)
        self.put(p, name)


class Watchdog:
    """Ends the job when progress stops.

    beat() must be called at least every stall_s seconds (per layer, chunk, shard or fetch batch).
    gpu_busy() is called by the GPU sampler. A compute stage also ends if the GPU reports 0% for
    gpu_idle_s. Each stage has a hard time limit. On trigger: dump all thread stacks and exit 3.
    """

    def __init__(self, stall_s: float = 300.0, gpu_idle_s: float = 300.0):
        self.stall_s = stall_s
        self.gpu_idle_s = gpu_idle_s
        self.last_beat = time.time()
        self.last_gpu_busy = time.time()
        self.stage = "start"
        self.stage_start = time.time()
        self.stage_limit = float("inf")
        self.compute = False
        self.lock = threading.Lock()

    def beat(self, what: str = ""):
        with self.lock:
            self.last_beat = time.time()

    def gpu_busy(self):
        with self.lock:
            self.last_gpu_busy = time.time()

    def stage_begin(self, name: str, limit_s: float, compute: bool):
        with self.lock:
            self.stage, self.stage_start, self.stage_limit, self.compute = name, time.time(), limit_s, compute
            self.last_beat = time.time()
            self.last_gpu_busy = time.time()
        print(f"[stage] {name}: limit {limit_s/60:.0f} min, compute={compute}", flush=True)

    def _trigger(self, reason: str):
        print(f"[WATCHDOG] {reason} in stage '{self.stage}'. Dumping all thread stacks, exiting 3.", flush=True)
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(3)

    def start(self, period: float = 20.0):
        def loop():
            while True:
                time.sleep(period)
                now = time.time()
                with self.lock:
                    if now - self.stage_start > self.stage_limit:
                        reason = f"stage time limit {self.stage_limit/60:.0f} min exceeded"
                    elif now - self.last_beat > self.stall_s:
                        reason = f"no progress for {self.stall_s:.0f} s"
                    elif self.compute and now - self.last_gpu_busy > self.gpu_idle_s:
                        reason = f"GPU 0% for {self.gpu_idle_s:.0f} s during compute"
                    else:
                        continue
                self._trigger(reason)
        th = threading.Thread(target=loop, daemon=True)
        th.start()
        return th


WATCHDOG = Watchdog()

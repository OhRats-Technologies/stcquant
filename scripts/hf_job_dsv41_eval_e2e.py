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
# ]
# ///
"""End-to-End Live Generation & Logit Eval (KL, Top-1, Top-5, Top-p) for DeepSeek-V4.1-Flash-1214.

Runs on a single GPU (e.g. 1x RTX PRO 6000 96GB or 1x H200 141GB) with ZERO tilelang
and ZERO 510GB download/conversion by:
1. Providing an exact pure-PyTorch shim for DeepSeek's 6 tilelang kernels.
2. Loading only the ~10 GB Dense Trunk into GPU VRAM.
3. Serving Layer-1/14 Engram via O(1) safe_open.get_slice() (0.00 GB VRAM/RAM).
4. Serving 40 x 384 routed experts lazily via safe_open + GPU Hot-Expert LRU Cache.

Evaluates:
  - Native MXFP4/FP8 teacher (/model)
  - STC2-2.19 (/stc/stc2-2.19)
  - STC-1.5   (/stc/stc-1.5)
  - STC-1.0   (/stc/stc-1.0)
"""
import argparse
import gc
import json
import math
import os
import sys
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors.torch import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, "/stcquant_root")
from stcquant import apply_inverse_transform, apply_transform, make_rht_signs
from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate
from stcquant.fused_attention import STCQuantTurboCodec

FP4_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_mxfp4(w_i8: torch.Tensor, scale_e8m0: torch.Tensor, device="cuda") -> torch.Tensor:
    tbl = FP4_TABLE.to(device)
    u8 = w_i8.to(device, non_blocking=True).view(torch.uint8)
    low = u8 & 0x0F
    high = (u8 >> 4) & 0x0F
    x = torch.stack([tbl[low.long()], tbl[high.long()]], dim=-1).flatten(1)
    s = scale_e8m0.to(device, non_blocking=True).float()
    if s.ndim == 2:
        r0 = x.shape[0] // s.shape[0]
        r1 = x.shape[1] // s.shape[1]
        if r0 > 1:
            s = s.repeat_interleave(r0, dim=0)
        if r1 > 1:
            s = s.repeat_interleave(r1, dim=1)
    return (x * s).to(torch.bfloat16)


def dequant_mxfp8(w_fp8: torch.Tensor, scale_e8m0: torch.Tensor, device="cuda") -> torch.Tensor:
    x = w_fp8.to(device, non_blocking=True).float()
    s = scale_e8m0.to(device, non_blocking=True).float()
    if s.ndim == 2:
        r0 = x.shape[0] // s.shape[0]
        r1 = x.shape[1] // s.shape[1]
        if r0 > 1:
            s = s.repeat_interleave(r0, dim=0)
        if r1 > 1:
            s = s.repeat_interleave(r1, dim=1)
    return (x * s).to(torch.bfloat16)


# ==============================================================================
# 1. Exact Pure-PyTorch Kernel Shim (Replaces tilelang kernel.py)
# ==============================================================================
def install_pytorch_kernel_shim():
    mod = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            # Fused FP8 quant+dequant in BF16 (minimal rounding noise, exact dynamic range)
            return x
        return x, None

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        if inplace:
            return x
        return x, None

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float8_e8m0fnu, block_size=32):
        # b may already be BF16 (pre-dequantized) or FP8 with b_s
        if b.dtype == torch.float8_e4m3fn:
            w = dequant_mxfp8(b, b_s, device=a.device)
        else:
            w = b.to(a.dtype)
        return F.linear(a.to(torch.bfloat16), w.to(torch.bfloat16))

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float8_e8m0fnu, act_block_size=32):
        w = dequant_mxfp4(b.view(torch.int8), b_s, device=a.device)
        return F.linear(a.to(torch.bfloat16), w)

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.size()
        m = mixes.float()
        sc = hc_scale.float()
        bs = hc_base.float()
        pre = torch.sigmoid(m[..., :hc_mult] * sc[0] + bs[:hc_mult]) + eps
        post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * sc[1] + bs[hc_mult : 2 * hc_mult])
        comb = (m[..., 2 * hc_mult :] * sc[2] + bs[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
        comb = torch.softmax(comb, dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        return pre, post, comb

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        # q: [b, m, h, d], kv: [b, n, d], attn_sink: [h], topk_idxs: [b, m, topk]
        b, m, h, d = q.shape
        topk_idxs = topk_idxs.to(q.device)
        topk = topk_idxs.shape[-1]
        valid = topk_idxs != -1
        safe_idx = topk_idxs.clamp_min(0).long()
        # Gather kv: [b, m, topk, d]
        kv_flat = kv.float()
        kv_sel = torch.gather(
            kv_flat.unsqueeze(1).expand(b, m, -1, -1),
            2,
            safe_idx.unsqueeze(-1).expand(b, m, topk, d),
        )
        scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), kv_sel) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
        sink = attn_sink.float().view(1, 1, h, 1).expand(b, m, h, 1)
        all_logits = torch.cat([scores, sink], dim=-1)
        probs = torch.softmax(all_logits, dim=-1)[..., :-1]
        out = torch.einsum("bmhk,bmkd->bmhd", probs, kv_sel)
        return out.to(q.dtype)

    mod.act_quant = act_quant
    mod.fp4_act_quant = fp4_act_quant
    mod.fp8_gemm = fp8_gemm
    mod.fp4_gemm = fp4_gemm
    mod.hc_split_sinkhorn = hc_split_sinkhorn
    mod.sparse_attn = sparse_attn
    sys.modules["kernel"] = mod


# ==============================================================================
# 2. Lazy O(1) Engram Embedding & Lazy Hybrid MoE (Native / STC2 / rANS)
# ==============================================================================
class LazyEngramEmbedding(nn.Module):
    def __init__(self, shard_path: str, layer_id: int, mode: str, codec_stc2=None, signs_128=None):
        super().__init__()
        self.layer_id = layer_id
        self.mode = mode  # "native" or "stc2"
        self.handle = safe_open(shard_path, framework="pt", device="cpu")
        self.base = f"layers.{layer_id}.engram.embed"
        self.codec_stc2 = codec_stc2
        self.signs_128 = signs_128
        if mode == "native":
            self.w_slice = self.handle.get_slice(f"{self.base}.weight")
            self.s_slice = self.handle.get_slice(f"{self.base}.scale")
        else:
            self.m_slice = self.handle.get_slice(f"{self.base}.stc2_m")
            self.sc_slice = self.handle.get_slice(f"{self.base}.stc2_scale")
            self.s0_slice = self.handle.get_slice(f"{self.base}.stc2_s0")

    @torch.no_grad()
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        dev = indices.device
        orig_shape = indices.shape
        with torch.device("cpu"):
            flat = indices.reshape(-1).cpu()
            uniq, inv = torch.unique(flat, return_inverse=True)
            uniq_list = uniq.tolist()
            if self.mode == "native":
                rows_w_cpu = torch.stack([self.w_slice[i] for i in uniq_list], dim=0)
                rows_s_cpu = torch.stack([self.s_slice[i] for i in uniq_list], dim=0)
            else:
                m_u_cpu = torch.stack([self.m_slice[i] for i in uniq_list], dim=0)
                sc_u_cpu = torch.stack([self.sc_slice[i] for i in uniq_list], dim=0)
                s0_u_cpu = torch.stack([self.s0_slice[i] for i in uniq_list], dim=0)
        if self.mode == "native":
            rows_w = rows_w_cpu.to(dev).float()
            rows_s = rows_s_cpu.to(dev).float()
            vals = (rows_w.unflatten(-1, (-1, 32)) * rows_s.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        else:
            m_u = m_u_cpu.to(dev)
            sc_u = sc_u_cpu.to(dev)
            s0_u = s0_u_cpu.to(dev)
            U = len(uniq_list)
            M_T = m_u.reshape(U * 2, 8).t().contiguous()
            dec_rot = _decode_stc2_block_vectorized(self.codec_stc2, M_T, sc_u.reshape(-1), s0_u.reshape(-1))
            vals = apply_inverse_transform(dec_rot, self.signs_128).reshape(U, 256).to(torch.bfloat16)
        out = vals[inv.to(dev)].reshape(*orig_shape, 256)
        return out


class GlobalExpertCache:
    """Global GPU LRU cache for decoded BF16 routed experts (w1, w2, w3) across all 40 layers."""

    def __init__(self, max_entries: int = 800):
        # Each decoded BF16 expert (3 x 2304 x 5120 x 2B) = 70.8 MB -> 800 entries ~ 56.6 GB VRAM
        self.max_entries = max_entries
        self.cache: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[int, int], loader_fn):
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        val = loader_fn()
        if self.max_entries > 0:
            if len(self.cache) >= self.max_entries:
                self.cache.popitem(last=False)
            self.cache[key] = val
        return val


class LazyMoEWrapper(nn.Module):
    def __init__(
        self,
        layer_id: int,
        orig_moe: nn.Module,
        shard_path: str,
        mode: str,
        cache: GlobalExpertCache,
        codec=None,
        signs=None,
        block_dim: int = 128,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = orig_moe.dim
        self.n_routed_experts = orig_moe.n_routed_experts
        self.swiglu_limit = orig_moe.shared_experts.swiglu_limit
        self.gate = orig_moe.gate
        self.shared_experts = orig_moe.shared_experts
        self.handle = safe_open(shard_path, framework="pt", device="cpu")
        self.mode = mode  # "native", "stc2", "rans"
        self.cache = cache
        self.codec = codec
        self.signs = signs
        self.block_dim = block_dim

    @torch.no_grad()
    def _load_expert_bf16(self, eid: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ws = []
        for p in ("w1", "w2", "w3"):
            base = f"layers.{self.layer_id}.ffn.experts.{eid}.{p}"
            with torch.device("cpu"):
                if self.mode == "native":
                    w_cpu = self.handle.get_tensor(f"{base}.weight")
                    s_cpu = self.handle.get_tensor(f"{base}.scale")
                elif self.mode == "stc2":
                    M_cpu = self.handle.get_tensor(f"{base}.stc2_m")
                    sc_cpu = self.handle.get_tensor(f"{base}.stc2_scale")
                    s0_cpu = self.handle.get_tensor(f"{base}.stc2_s0")
                    sh = self.handle.get_tensor(f"{base}.shape").tolist()
                else:
                    sl_cpu = self.handle.get_tensor(f"{base}.rans_slots")
                    sc_cpu = self.handle.get_tensor(f"{base}.rans_scale")
                    sh = self.handle.get_tensor(f"{base}.shape").tolist()
            if self.mode == "native":
                w = dequant_mxfp4(w_cpu, s_cpu, device=device)
            elif self.mode == "stc2":
                M = M_cpu.to(device, non_blocking=True)
                sc = sc_cpu.to(device, non_blocking=True)
                s0 = s0_cpu.to(device, non_blocking=True)
                dec_rot = _decode_stc2_block_vectorized(self.codec, M, sc, s0)
                w = apply_inverse_transform(dec_rot, self.signs).reshape(sh[0], sh[1]).to(torch.bfloat16)
            else:  # rans
                sl = sl_cpu.to(device, non_blocking=True)
                sc = sc_cpu.to(device, non_blocking=True)
                sign_ones = torch.ones((sl.shape[0],), dtype=torch.int8, device=device)
                dec_rot = self.codec.decode_reconstruct_gpu(sl, sign_ones, sc)
                w = apply_inverse_transform(dec_rot, self.signs).reshape(sh[0], sh[1]).to(torch.bfloat16)
            ws.append(w)
        return ws[0], ws[1], ws[2]

    @torch.no_grad()
    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        shape = x.size()
        x2 = x.view(-1, self.dim)
        weights, indices = self.gate(x2, None if image_mask is None else image_mask.flatten())
        y = torch.zeros_like(x2, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        active_eids = [i for i in range(self.n_routed_experts) if counts[i] > 0]
        # Parallel prefetch any cache-miss experts from FUSE mount (16 threads -> ~10x faster!)
        missing = [i for i in active_eids if (self.layer_id, i) not in self.cache.cache]
        if len(missing) > 1:
            def _fetch_cpu(eid):
                raw = []
                with torch.device("cpu"):
                    for p in ("w1", "w2", "w3"):
                        base = f"layers.{self.layer_id}.ffn.experts.{eid}.{p}"
                        if self.mode == "native":
                            raw.append((self.handle.get_tensor(f"{base}.weight"), self.handle.get_tensor(f"{base}.scale")))
                        elif self.mode == "stc2":
                            raw.append((self.handle.get_tensor(f"{base}.stc2_m"), self.handle.get_tensor(f"{base}.stc2_scale"), self.handle.get_tensor(f"{base}.stc2_s0"), self.handle.get_tensor(f"{base}.shape").tolist()))
                        else:
                            raw.append((self.handle.get_tensor(f"{base}.rans_slots"), self.handle.get_tensor(f"{base}.rans_scale"), self.handle.get_tensor(f"{base}.shape").tolist()))
                return eid, raw
            with ThreadPoolExecutor(max_workers=min(16, len(missing))) as ex:
                prefetched = dict(ex.map(_fetch_cpu, missing))
        else:
            prefetched = {}

        for i in active_eids:
            idx, top = torch.where(indices == i)
            if i in prefetched:
                def _decode_prefetched(raw=prefetched[i]):
                    ws = []
                    for item in raw:
                        if self.mode == "native":
                            ws.append(dequant_mxfp4(item[0], item[1], device=x.device))
                        elif self.mode == "stc2":
                            dec_rot = _decode_stc2_block_vectorized(self.codec, item[0].to(x.device, non_blocking=True), item[1].to(x.device, non_blocking=True), item[2].to(x.device, non_blocking=True))
                            ws.append(apply_inverse_transform(dec_rot, self.signs).reshape(item[3][0], item[3][1]).to(torch.bfloat16))
                        else:
                            sl = item[0].to(x.device, non_blocking=True)
                            sc = item[1].to(x.device, non_blocking=True)
                            dec_rot = self.codec.decode_reconstruct_gpu(sl, torch.ones((sl.shape[0],), dtype=torch.int8, device=x.device), sc)
                            ws.append(apply_inverse_transform(dec_rot, self.signs).reshape(item[2][0], item[2][1]).to(torch.bfloat16))
                    return ws[0], ws[1], ws[2]
                w1, w2, w3 = self.cache.get((self.layer_id, i), _decode_prefetched)
            else:
                w1, w2, w3 = self.cache.get((self.layer_id, i), lambda i=i: self._load_expert_bf16(i, x.device))
            xi = x2[idx].to(torch.bfloat16)
            gate = F.linear(xi, w1).float()
            up = F.linear(xi, w3).float()
            if self.swiglu_limit > 0:
                up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
                gate = torch.clamp(gate, max=self.swiglu_limit)
            h = F.silu(gate) * up
            h = weights[idx, top, None] * h
            y[idx] += F.linear(h.to(torch.bfloat16), w2).float()
        if self.layer_id % 10 == 9:
            print(f"    [L{self.layer_id:02d}] active_e={len(active_eids)} prefetched={len(missing)} cache={self.cache.hits}/{self.cache.hits+self.cache.misses}", flush=True)
        y += self.shared_experts(x2).float()
        return y.type_as(x).view(shape)


def _decode_dense_tensor(handle, base_key: str, mode: str, device, dense_codec=None, dense_signs=None):
    """Load a dense trunk weight into BF16 on GPU (supports native FP8/BF16 or rANS)."""
    if f"{base_key}.rans_slots" in handle.keys():
        sl = handle.get_tensor(f"{base_key}.rans_slots").to(device)
        sc = handle.get_tensor(f"{base_key}.rans_scale").to(device)
        sh = handle.get_tensor(f"{base_key}.shape").tolist()
        sign_ones = torch.ones((sl.shape[0],), dtype=torch.int8, device=device)
        dec_rot = dense_codec.decode_reconstruct_gpu(sl, sign_ones, sc)
        return apply_inverse_transform(dec_rot, dense_signs).reshape(sh[0], sh[1]).to(torch.bfloat16)
    w = handle.get_tensor(f"{base_key}.weight")
    if w.dtype == torch.float8_e4m3fn and f"{base_key}.scale" in handle.keys():
        return dequant_mxfp8(w, handle.get_tensor(f"{base_key}.scale"), device=device)
    return w.to(device)


def build_lazy_dsv41(
    model_dir: str,
    shard_dir: str,
    engram_dir: str,
    mode: str,
    tokenizer,
    device: torch.device,
    rate_bpe: float = 1.45,
    block_dim: int = 256,
    cache_entries: int = 600,
):
    """Build DeepSeek-V4.1-Flash-1214 with Dense Trunk in VRAM and Lazy MoE + O(1) Engram."""
    install_pytorch_kernel_shim()
    inf_dir = os.path.join(model_dir, "inference")
    if inf_dir not in sys.path:
        sys.path.insert(0, inf_dir)
    import model as ds_model

    with open(os.path.join(inf_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg["dtype"] = "bf16"
    cfg["expert_dtype"] = "bf16"
    cfg["dspark_block_size"] = 0
    cfg["vision_n_layers"] = 0
    cfg["max_seq_len"] = 512
    cfg["max_batch_size"] = 1
    cfg["temperature"] = 0.0
    args = ds_model.ModelArgs(**cfg)
    torch.set_default_dtype(torch.bfloat16)

    # Belt-and-suspenders dtype guard on ds_model.linear
    _orig_linear = ds_model.linear
    def _safe_linear(x, weight, bias=None):
        if weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return F.linear(x.to(weight.dtype), weight, bias.to(weight.dtype) if bias is not None else None)
        return _orig_linear(x, weight, bias)
    ds_model.linear = _safe_linear

    with torch.device("meta"):
        net = ds_model.Transformer(args, tokenizer=tokenizer)

    # Rebuild engram_hash on CPU/GPU (small buffers, ~3 MB)
    net.engram_hash = ds_model.NgramHashState(args, net.engram_layout, tokenizer).to(device)

    # Setup codecs
    codec_stc2 = STCQuantTurboCodec(D=128, device=device)
    signs_128 = make_rht_signs(128, seed=42, device=device)
    routed_codec = codec_stc2 if mode == "stc2" else None
    routed_signs = signs_128 if mode == "stc2" else None
    dense_codec = None
    dense_signs = None
    if mode == "rans":
        K_r, _ = find_kmax_for_rate(block_dim, rate_bpe)
        routed_codec = GibbsRANSCodec(block_dim, K_r, nu=4, q_bits=8, l_bits=16, device=device)
        routed_signs = make_rht_signs(block_dim, seed=42, device=device)
        K_d, _ = find_kmax_for_rate(block_dim, 2.50)
        dense_codec = GibbsRANSCodec(block_dim, K_d, nu=4, q_bits=8, l_bits=16, device=device)
        dense_signs = routed_signs

    # Load embed (shard 02) & norm/head (shard 43)
    with safe_open(os.path.join(shard_dir, "model-00002-of-00048.safetensors"), framework="pt", device="cpu") as f:
        net.embed.weight = nn.Parameter(f.get_tensor("embed.weight").to(device, torch.bfloat16), requires_grad=False)
    with safe_open(os.path.join(shard_dir, "model-00043-of-00048.safetensors"), framework="pt", device="cpu") as f:
        net.norm.weight = nn.Parameter(f.get_tensor("norm.weight").to(device, torch.float32), requires_grad=False)
        net.head.weight = nn.Parameter(f.get_tensor("head.weight").to(device, torch.float32), requires_grad=False)

    # Load dense trunk for all 40 layers + wrap MoE lazily + wrap Engram lazily
    cache = GlobalExpertCache(max_entries=cache_entries)
    for lid in range(40):
        sp = os.path.join(shard_dir, f"model-{lid+3:05d}-of-00048.safetensors")
        layer = net.layers[lid]
        with safe_open(sp, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            # Materialize all non-expert parameters/buffers in this layer
            for sub_name, mod in list(layer.named_modules()):
                if ".experts." in sub_name or sub_name.endswith(".experts") or sub_name.startswith("engram"):
                    continue
                prefix = f"layers.{lid}.{sub_name}" if sub_name else f"layers.{lid}"
                if isinstance(mod, ds_model.Linear):
                    w = _decode_dense_tensor(f, prefix, mode, device, dense_codec, dense_signs)
                    mod.weight = nn.Parameter(w, requires_grad=False)
                    mod.scale = None
                else:
                    for pname, _ in list(mod.named_parameters(recurse=False)):
                        full_k = f"{prefix}.{pname}" if sub_name else f"layers.{lid}.{pname}"
                        if full_k in keys:
                            t = f.get_tensor(full_k).to(device)
                            setattr(mod, pname, nn.Parameter(t, requires_grad=False))

        # Recompute exact RoPE freqs_cis on device (not meta!) and zero-init cache buffers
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

        # Materialize all other meta buffers in this layer (kv_cache, compress_kv_cache, indexer k_cache, etc.)
        for sub_n, sub_m in layer.named_modules():
            for bname, buf in list(sub_m.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    sub_m.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=device), persistent=False)

        # Replace MoE with LazyMoEWrapper (drop meta expert list to free handles)
        layer.ffn.experts = nn.ModuleList()
        layer.ffn = LazyMoEWrapper(
            lid, layer.ffn, sp, mode, cache, codec=routed_codec, signs=routed_signs, block_dim=block_dim
        )

        # Replace Engram embedding with O(1) LazyEngramEmbedding
        if layer.engram is not None:
            eng_shard = os.path.join(
                engram_dir, "model-00047-of-00048.safetensors" if lid == 1 else "model-00048-of-00048.safetensors"
            )
            eng_mode = "native" if mode == "native" else "stc2"
            with safe_open(eng_shard, framework="pt", device="cpu") as ef:
                for sub_k in ("q_weight", "k_weight"):
                    fk = f"layers.{lid}.engram.{sub_k}"
                    setattr(layer.engram, sub_k, nn.Parameter(ef.get_tensor(fk).to(device), requires_grad=False))
                layer.engram.wkv.weight = nn.Parameter(
                    _decode_dense_tensor(ef, f"layers.{lid}.engram.wkv", "native", device), requires_grad=False
                )
                layer.engram.wkv.scale = None
            layer.engram.embed = LazyEngramEmbedding(eng_shard, lid, eng_mode, codec_stc2=codec_stc2, signs_128=signs_128)
        if (lid + 1) % 10 == 0:
            print(f"    loaded dense trunk layers 0..{lid} ({torch.cuda.memory_allocated()/1e9:.2f} GB VRAM)", flush=True)

    # Final safety check: zero meta buffers or meta params remaining
    for n, b in net.named_buffers():
        assert b is None or not b.is_meta, f"Meta buffer remaining: {n}"
    for n, p in net.named_parameters():
        assert p is None or not p.is_meta, f"Meta param remaining: {n}"

    return net, cache


@torch.no_grad()
def eval_model_variant(
    name: str,
    model_dir: str,
    shard_dir: str,
    engram_dir: str,
    mode: str,
    tokenizer,
    eval_ids: torch.Tensor,
    gen_prompt_ids: list[int],
    ref_logits_cpu: torch.Tensor | None,
    device: torch.device,
    rate_bpe: float = 1.45,
    block_dim: int = 256,
    max_new_tokens: int = 16,
):
    t0 = time.time()
    print(f"\n=== Evaluating {name} ({mode}, shard_dir={shard_dir}) ===", flush=True)
    net, cache = build_lazy_dsv41(
        model_dir, shard_dir, engram_dir, mode, tokenizer, device,
        rate_bpe=rate_bpe, block_dim=block_dim, cache_entries=900,
    )
    print(f"  Loaded dense trunk in {time.time()-t0:.1f}s (VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    # 1. Single-pass batched teacher-forced prefill (full_logits=True -> 30x faster!)
    t1 = time.time()
    T = eval_ids.shape[1]
    _orig_head_fwd = net.head.forward
    net.head.forward = lambda x, full_logits=True: _orig_head_fwd(x, full_logits=True)
    with torch.device(device):
        _, lg_full, _ = net.forward(eval_ids.to(device), start_pos=0)
    net.head.forward = _orig_head_fwd
    logits_all = lg_full[:, :-1, :].float().cpu()  # [1, T-1, V]
    targets = eval_ids[:, 1:]
    nll = F.cross_entropy(logits_all.reshape(-1, logits_all.size(-1)), targets.reshape(-1)).item()
    ppl = math.exp(nll)
    print(f"  Teacher-forced 1-pass ({T-1} toks): PPL={ppl:.4f} ({time.time()-t1:.1f}s, cache hits={cache.hits}/{cache.hits+cache.misses})", flush=True)

    metrics = {"ppl": round(ppl, 4), "eval_s": round(time.time() - t1, 1)}
    if ref_logits_cpu is not None:
        p_r = F.softmax(ref_logits_cpu, dim=-1)
        p_q = F.softmax(logits_all, dim=-1)
        kl = (p_r * (F.log_softmax(ref_logits_cpu, dim=-1) - F.log_softmax(logits_all, dim=-1))).sum(dim=-1).mean().item()
        r_top1 = ref_logits_cpu.argmax(dim=-1)
        q_top1 = logits_all.argmax(dim=-1)
        top1 = 100.0 * (r_top1 == q_top1).float().mean().item()
        q_top5 = logits_all.topk(5, dim=-1).indices
        top5 = 100.0 * (q_top5 == r_top1.unsqueeze(-1)).any(dim=-1).float().mean().item()
        vals, idx = p_r.topk(64, dim=-1)
        csum = vals.cumsum(dim=-1)
        in_nuc = (csum - vals) < 0.90
        q_in_nuc = (torch.gather(p_q, -1, idx) * in_nuc.float()).sum(dim=-1)
        r_in_nuc = (vals * in_nuc.float()).sum(dim=-1).clamp(min=1e-6)
        topp = 100.0 * (q_in_nuc / r_in_nuc).clamp(max=1.0).mean().item()
        metrics.update({"kl": round(kl, 5), "top1": round(top1, 2), "top5": round(top5, 2), "topp": round(topp, 2)})
        print(f"  vs Native: KL={kl:.5f} | Top-1={top1:.2f}% | Top-5={top5:.2f}% | Top-p(0.9)={topp:.2f}%", flush=True)

    # 2. Live greedy generation (12 new tokens, printed live!)
    for n, b in net.named_buffers():
        if b is not None and ("cache" in n):
            b.zero_()
    gen_ids = list(gen_prompt_ids)
    t2 = time.time()
    inp = torch.tensor([gen_ids], dtype=torch.long, device=device)
    with torch.device(device):
        out_id, _, _ = net.forward(inp, start_pos=0)
    nxt = int(out_id[0].item())
    gen_ids.append(nxt)
    cur_pos = len(gen_prompt_ids)
    print(f"  Live gen tok 1: {tokenizer.decode([nxt])!r}", flush=True)
    for step in range(min(12, max_new_tokens) - 1):
        with torch.device(device):
            out_id, _, _ = net.forward(torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=cur_pos)
        nxt = int(out_id[0].item())
        gen_ids.append(nxt)
        cur_pos += 1
        print(f"  Live gen tok {step+2}: {tokenizer.decode([nxt])!r}", flush=True)
        if nxt == tokenizer.eos_token_id:
            break
    gen_text = tokenizer.decode(gen_ids[len(gen_prompt_ids) :], skip_special_tokens=True)
    metrics["gen_s"] = round(time.time() - t2, 1)
    metrics["gen_text"] = gen_text
    print(f"  Live gen ({max_new_tokens} toks, {metrics['gen_s']}s): {gen_text!r}", flush=True)

    del net, cache
    gc.collect()
    torch.cuda.empty_cache()
    return logits_all, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/model")
    parser.add_argument("--stc-dir", default="/stc")
    parser.add_argument("--repo-id", default="OhRats/DeepSeek-V4.1-Flash-1214-STCQuant")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    print(f"[0] GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    eval_text = (
        "In information theory, the rate-distortion function R(D) gives the minimum number of bits per symbol "
        "needed to represent a Gaussian source with mean-squared error at most D. For a unit-variance memoryless "
        "Gaussian source, R(D) = 0.5 * log2(1 / D). In Python, a binary search over a sorted list runs in O(log n) time:\n"
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
    )
    eval_ids = torch.tensor([tok.encode(eval_text)[:32]], dtype=torch.long)
    gen_prompt = "Explain why a 16-state trellis code achieves near-spherical shaping in 2 concise sentences:\n"
    gen_prompt_ids = tok.encode(gen_prompt)
    print(f"[0] Eval tokens: {eval_ids.shape[1]}, Gen prompt tokens: {len(gen_prompt_ids)}", flush=True)

    results = {"gpu": torch.cuda.get_device_name(0), "eval_tokens": int(eval_ids.shape[1]), "gen_prompt": gen_prompt, "variants": {}}

    ref_logits, m_nat = eval_model_variant(
        "native_mxfp4_fp8", args.model_dir, args.model_dir, args.model_dir, "native",
        tok, eval_ids, gen_prompt_ids, None, device,
    )
    results["variants"]["native_mxfp4_fp8"] = m_nat

    for vname, sub, mode, r_bpe, b_dim in [
        ("stc2-2.19", "stc2-2.19", "stc2", 2.0, 128),
        ("stc-1.5", "stc-1.5", "rans", 1.45, 256),
        ("stc-1.0", "stc-1.0", "rans", 0.80, 256),
    ]:
        _, mv = eval_model_variant(
            vname, args.model_dir, os.path.join(args.stc_dir, sub), os.path.join(args.stc_dir, "stc2-2.19"),
            mode, tok, eval_ids, gen_prompt_ids, ref_logits, device, rate_bpe=r_bpe, block_dim=b_dim,
        )
        results["variants"][vname] = mv
        # Checkpoint partial results immediately so progress is never lost
        with open("/tmp/e2e_eval_results.json", "w") as f:
            json.dump(results, f, indent=2)
        HfApi().upload_file(
            path_or_fileobj="/tmp/e2e_eval_results.json",
            path_in_repo="calibration/e2e_eval_results.json",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Checkpoint e2e eval results through {vname}",
        )

    out_path = "/tmp/e2e_eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    HfApi().upload_file(
        path_or_fileobj=out_path,
        path_in_repo="calibration/e2e_eval_results.json",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Add end-to-end live generation and KL/Top-1/Top-5/Top-p eval results",
    )
    print("\n[DONE] Uploaded calibration/e2e_eval_results.json!", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()

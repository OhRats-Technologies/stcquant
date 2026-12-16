"""Local 4 GB / 8 GB / 24 GB VRAM Runner for DeepSeek-V4.1-Flash-1214 (STCQuant).

Runs full 40-layer DeepSeek-V4.1-Flash-1214 locally on consumer GPUs by:
1. Enforcing an explicit hard VRAM cap (--vram-gb 8 by default) via PyTorch memory fraction.
2. Keeping packed Dense Trunk tensors in System RAM (or packed in VRAM) and streaming
   1 layer's dense weights (~350 MB) at a time on GPU -> peak dense VRAM < 1.5 GB.
3. Caching hottest routed experts in remaining GPU VRAM (LRU cache) and serving
   cold routed experts lazily from local NVMe / RAM safetensors shards.
4. Serving Layer-1/14 Engram via O(1) mmap slice reads (0.00 GB VRAM, ~3 KB/token).

Usage:
  # Download stc-1.0 (82.9 GB Core, fits in 64 GB RAM + 24 GB VRAM) + Engram (54.1 GB):
  hf download OhRats/DeepSeek-V4.1-Flash-1214-STCQuant --include "stc-1.0/*" "stc2-2.19/model-00047*" "stc2-2.19/model-00048*" --local-dir ./dsv41_local
  PYTHONPATH=. python scripts/run_dsv41_8gb_local.py --local-dir ./dsv41_local --tier stc-1.0 --vram-gb 8 --prompt "Explain spherical trellis quantization:"
"""
import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_job_dsv41_eval_e2e import (
    LazyEngramEmbedding,
    dequant_mxfp8,
    install_pytorch_kernel_shim,
)
from stcquant import apply_inverse_transform, make_rht_signs
from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.ball_codec import GibbsRANSCodec, find_kmax_for_rate
from stcquant.fused_attention import STCQuantTurboCodec


class LayerStreamDenseLinear(nn.Module):
    """Holds quantized/FP8 dense weight in pinned CPU RAM and streams to GPU on forward."""

    def __init__(self, w_cpu: torch.Tensor | None, s_cpu: torch.Tensor | None, rans_tuple=None, codec=None, signs=None):
        super().__init__()
        self.w_cpu = w_cpu
        self.s_cpu = s_cpu
        self.rans_tuple = rans_tuple  # (slots_cpu, scale_cpu, shape)
        self.codec = codec
        self.signs = signs

    @torch.no_grad()
    def _materialize_gpu(self, dev: torch.device) -> torch.Tensor:
        if self.rans_tuple is not None:
            sl_c, sc_c, sh = self.rans_tuple
            sl = sl_c.to(dev, non_blocking=True)
            sc = sc_c.to(dev, non_blocking=True)
            ones = torch.ones((sl.shape[0],), dtype=torch.int8, device=dev)
            dec_rot = self.codec.decode_reconstruct_gpu(sl, ones, sc)
            return apply_inverse_transform(dec_rot, self.signs).reshape(sh[0], sh[1]).to(torch.bfloat16)
        elif self.s_cpu is not None:
            return dequant_mxfp8(self.w_cpu, self.s_cpu, device=dev)
        else:
            return self.w_cpu.to(dev, torch.bfloat16, non_blocking=True)

    @property
    def weight(self) -> torch.Tensor:
        return self._materialize_gpu(torch.device("cuda:0"))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(torch.bfloat16), self._materialize_gpu(x.device))


class LocalHybridMoE(nn.Module):
    """VRAM-budgeted Hot-Expert LRU Cache + NVMe/RAM mmap cold expert loader."""

    def __init__(self, layer_id, orig_moe, shard_path, mode, cache_dict, max_cache, codec, signs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = orig_moe.dim
        self.n_routed_experts = orig_moe.n_routed_experts
        self.swiglu_limit = orig_moe.shared_experts.swiglu_limit
        self.gate = orig_moe.gate
        self.shared_experts = orig_moe.shared_experts
        self.handle = safe_open(shard_path, framework="pt", device="cpu")
        self.mode = mode
        self.cache = cache_dict  # shared OrderedDict across all 40 layers
        self.max_cache = max_cache
        self.codec = codec
        self.signs = signs

    @torch.no_grad()
    def _load_expert(self, eid: int, device):
        key = (self.layer_id, eid)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        ws = []
        for p in ("w1", "w2", "w3"):
            base = f"layers.{self.layer_id}.ffn.experts.{eid}.{p}"
            with torch.device("cpu"):
                if self.mode == "stc2":
                    M_c = self.handle.get_tensor(f"{base}.stc2_m")
                    sc_c = self.handle.get_tensor(f"{base}.stc2_scale")
                    s0_c = self.handle.get_tensor(f"{base}.stc2_s0")
                    sh = self.handle.get_tensor(f"{base}.shape").tolist()
                else:
                    sl_c = self.handle.get_tensor(f"{base}.rans_slots")
                    sc_c = self.handle.get_tensor(f"{base}.rans_scale")
                    sh = self.handle.get_tensor(f"{base}.shape").tolist()
            if self.mode == "stc2":
                dec_rot = _decode_stc2_block_vectorized(
                    self.codec, M_c.to(device, non_blocking=True), sc_c.to(device, non_blocking=True), s0_c.to(device, non_blocking=True)
                )
            else:
                sl = sl_c.to(device, non_blocking=True)
                sc = sc_c.to(device, non_blocking=True)
                dec_rot = self.codec.decode_reconstruct_gpu(sl, torch.ones((sl.shape[0],), dtype=torch.int8, device=device), sc)
            w = apply_inverse_transform(dec_rot, self.signs).reshape(sh[0], sh[1]).to(torch.bfloat16)
            ws.append(w)
        val = (ws[0], ws[1], ws[2])
        if self.max_cache > 0:
            if len(self.cache) >= self.max_cache:
                self.cache.popitem(last=False)
            self.cache[key] = val
        return val

    @torch.no_grad()
    def forward(self, x: torch.Tensor, image_mask=None) -> torch.Tensor:
        shape = x.size()
        x2 = x.view(-1, self.dim)
        weights, indices = self.gate(x2, None if image_mask is None else image_mask.flatten())
        y = torch.zeros_like(x2, dtype=torch.float32)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.n_routed_experts):
            if counts[i] == 0:
                continue
            idx, top = torch.where(indices == i)
            w1, w2, w3 = self._load_expert(i, x.device)
            xi = x2[idx].to(torch.bfloat16)
            g = F.linear(xi, w1).float()
            u = F.linear(xi, w3).float()
            if self.swiglu_limit > 0:
                u = torch.clamp(u, min=-self.swiglu_limit, max=self.swiglu_limit)
                g = torch.clamp(g, max=self.swiglu_limit)
            y[idx] += F.linear((weights[idx, top, None] * (F.silu(g) * u)).to(torch.bfloat16), w2).float()
        y += self.shared_experts(x2).float()
        return y.type_as(x).view(shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", required=True, help="Local directory containing stc-1.0 / stc-1.5 / stc2-2.19 shards")
    parser.add_argument("--tier", choices=["stc2-2.19", "stc-1.5", "stc-1.0"], default="stc-1.0")
    parser.add_argument("--vram-gb", type=float, default=8.0, help="Hard GPU VRAM cap in GB (4, 8, 12, 24)")
    parser.add_argument("--prompt", default="Explain spherical trellis quantization in two concise sentences:\n")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True,
                        help="enable the vision tower when vision weights are present in the tier shards")
    parser.add_argument("--image", default=None, help="image path to include in the prompt (requires --vision)")
    args = parser.parse_args()
    if args.image and not args.vision:
        parser.error("--image requires --vision")

    device = torch.device("cuda:0")
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    frac = min(0.95, args.vram_gb / total_vram_gb)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    print(f"[0] GPU: {torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GB) -> HARD VRAM CAP = {args.vram_gb:.1f} GB ({frac*100:.1f}%)", flush=True)

    # Vision availability: scan tier shard headers for vision tensors before building the model.
    shard_dir = os.path.join(args.local_dir, args.tier)
    def _shard_header_keys(fp):
        with open(fp, 'rb') as fh:
            n = int.from_bytes(fh.read(8), 'little')
            return json.loads(fh.read(n))
    vision_keys_present = False
    if args.vision:
        for fname in sorted(os.listdir(shard_dir)):
            if fname.endswith('.safetensors'):
                hdr = _shard_header_keys(os.path.join(shard_dir, fname))
                if any(k.startswith('vision.') for k in hdr):
                    vision_keys_present = True
                    break
    vision_on = bool(args.vision and vision_keys_present)
    if args.vision and not vision_on:
        print("[vision] no vision tensors found in tier shards; continuing text-only", flush=True)
    if args.image and not vision_on:
        parser.error("--image requires vision weights in the tier shards (none found)")

    # Fetch lightweight inference/model.py + config.json + tokenizer from HF (cached, <10 MB)
    inf_dir = os.path.join(args.local_dir, "_deepseek_inf")
    os.makedirs(inf_dir, exist_ok=True)
    for fname in ("inference/model.py", "inference/engram.py", "inference/vision.py", "inference/config.json",
                  "inference/image_processor.py"):
        p = hf_hub_download("deepseek-ai/DeepSeek-V4.1-Flash-1214", fname)
        dst = os.path.join(inf_dir, os.path.basename(fname))
        if not os.path.exists(dst):
            os.symlink(p, dst)

    if not vision_on:
        # Minimal mock for image_processor (text-only local mode, zero Pillow needed)
        import types
        ip = types.ModuleType("image_processor")
        ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
        sys.modules["image_processor"] = ip

    install_pytorch_kernel_shim()
    sys.path.insert(0, inf_dir)
    import model as ds_model

    tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V4.1-Flash-1214", trust_remote_code=True)
    with open(os.path.join(inf_dir, "config.json")) as f:
        cfg = json.load(f)
    n_vision = int(cfg.get("vision_config", {}).get("num_hidden_layers", 32)) if vision_on else 0
    cfg.update({"dtype": "bf16", "expert_dtype": "bf16", "dspark_block_size": 0, "vision_n_layers": n_vision, "max_seq_len": 512, "max_batch_size": 1, "temperature": 0.0})
    margs = ds_model.ModelArgs(**cfg)
    torch.set_default_dtype(torch.bfloat16)

    with torch.device("meta"):
        net = ds_model.Transformer(margs, tokenizer=tok)
    net.engram_hash = ds_model.NgramHashState(margs, net.engram_layout, tok).to(device)

    if vision_on:
        vparams = dict(net.named_parameters())
        n_assigned = 0
        for fname in sorted(os.listdir(shard_dir)):
            if not fname.endswith('.safetensors'):
                continue
            with safe_open(os.path.join(shard_dir, fname), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith('vision.') or k.startswith('aligner.') or k in ("image_start", "image_newline", "image_end"):
                        t = f.get_tensor(k)
                        tname = k if k in vparams else None
                        target = vparams.get(k)
                        if target is None:
                            matches = [(n_, p_) for n_, p_ in vparams.items()
                                       if n_ == k or n_.endswith('.' + k) or k.endswith('.' + n_)]
                            if len(matches) == 1:
                                tname, target = matches[0]
                        if target is not None and target.shape == t.shape:
                            parts = tname.split('.')
                            parent = net
                            for pp in parts[:-1]:
                                parent = parent[int(pp)] if pp.isdigit() else getattr(parent, pp)
                            setattr(parent, parts[-1],
                                    nn.Parameter(t.to(device, dtype=target.dtype), requires_grad=False))
                            n_assigned += 1
        print(f"[vision] assigned {n_assigned} vision tensors from tier shards", flush=True)

    mode = "stc2" if args.tier == "stc2-2.19" else "rans"
    rate_bpe = 1.45 if args.tier == "stc-1.5" else 0.80
    codec_stc2 = STCQuantTurboCodec(D=128, device=device)
    signs_128 = make_rht_signs(128, seed=42, device=device)
    routed_codec = codec_stc2 if mode == "stc2" else GibbsRANSCodec(256, find_kmax_for_rate(256, rate_bpe)[0], nu=4, q_bits=8, l_bits=16, device=device)
    routed_signs = signs_128 if mode == "stc2" else make_rht_signs(256, seed=42, device=device)
    dense_codec = None if mode == "stc2" else GibbsRANSCodec(256, find_kmax_for_rate(256, 2.50)[0], nu=4, q_bits=8, l_bits=16, device=device)

    shard_dir = os.path.join(args.local_dir, args.tier)
    engram_dir = os.path.join(args.local_dir, "stc2-2.19")

    # Keep embed (1.3 GB) & head (2.6 GB FP32) on CPU or GPU depending on VRAM cap
    with safe_open(os.path.join(shard_dir, "model-00002-of-00048.safetensors"), framework="pt", device="cpu") as f:
        net.embed.weight = nn.Parameter(f.get_tensor("embed.weight").to(device, torch.bfloat16), requires_grad=False)
    with safe_open(os.path.join(shard_dir, "model-00043-of-00048.safetensors"), framework="pt", device="cpu") as f:
        net.norm.weight = nn.Parameter(f.get_tensor("norm.weight").to(device, torch.float32), requires_grad=False)
        head_w_cpu = f.get_tensor("head.weight").float()
        if args.vram_gb >= 12.0:
            net.head.weight = nn.Parameter(head_w_cpu.to(device), requires_grad=False)
        else:
            # Keep 2.65 GB FP32 lm_head in RAM for 4 GB / 8 GB VRAM GPUs
            net.head.weight = nn.Parameter(head_w_cpu, requires_grad=False)
            net.head.forward = lambda x, full_logits=False: F.linear((x if full_logits else x[:, -1]).float().cpu(), net.head.weight).to(device)

    # Budget decoded BF16 hot-expert cache (~71 MB/expert) cleanly inside --vram-gb
    base_reserve = (8.5 if args.vram_gb >= 12.0 else 4.5) + (3.0 if vision_on else 0.0)
    avail_for_cache_gb = max(0.0, args.vram_gb - base_reserve)
    max_cache = int(avail_for_cache_gb / 0.072)
    global_cache = OrderedDict()
    print(f"[1] Loading 40-layer dense trunk (CPU-streamed to stay inside {args.vram_gb:.1f} GB VRAM, Hot-Expert cache={max_cache} entries) ...", flush=True)

    for lid in range(40):
        sp = os.path.join(shard_dir, f"model-{lid+3:05d}-of-00048.safetensors")
        layer = net.layers[lid]
        with safe_open(sp, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for sub_name, mod in list(layer.named_modules()):
                if ".experts." in sub_name or sub_name.endswith(".experts") or sub_name.startswith("engram"):
                    continue
                prefix = f"layers.{lid}.{sub_name}" if sub_name else f"layers.{lid}"
                if isinstance(mod, ds_model.Linear):
                    if f"{prefix}.rans_slots" in keys:
                        rt = (f.get_tensor(f"{prefix}.rans_slots"), f.get_tensor(f"{prefix}.rans_scale"), f.get_tensor(f"{prefix}.shape").tolist())
                        repl = LayerStreamDenseLinear(None, None, rans_tuple=rt, codec=dense_codec, signs=routed_signs)
                    else:
                        wc = f.get_tensor(f"{prefix}.weight")
                        sc = f.get_tensor(f"{prefix}.scale") if f"{prefix}.scale" in keys else None
                        repl = LayerStreamDenseLinear(wc, sc)
                    parts = sub_name.split(".")
                    parent = layer
                    for p in parts[:-1]:
                        parent = getattr(parent, p)
                    setattr(parent, parts[-1], repl)
                else:
                    for pname, _ in list(mod.named_parameters(recurse=False)):
                        full_k = f"{prefix}.{pname}" if sub_name else f"layers.{lid}.{pname}"
                        if full_k in keys:
                            setattr(mod, pname, nn.Parameter(f.get_tensor(full_k).to(device), requires_grad=False))

        attn = layer.attn
        ds_model.precompute_freqs_cis.cache_clear()
        orig_sl, r_theta = (margs.original_seq_len, margs.compress_rope_theta) if attn.compress_ratio else (0, margs.rope_theta)
        with torch.device(device):
            fc = ds_model.precompute_freqs_cis(attn.rope_head_dim, margs.max_seq_len, orig_sl, r_theta, margs.rope_factor, margs.beta_fast, margs.beta_slow).to(device)
        attn.register_buffer("freqs_cis", fc, persistent=False)
        if getattr(attn, "indexer", None) is not None:
            attn.indexer.freqs_cis = fc
        for _, sub_m in layer.named_modules():
            for bname, buf in list(sub_m.named_buffers(recurse=False)):
                if buf is not None and buf.is_meta:
                    sub_m.register_buffer(bname, torch.zeros(buf.shape, dtype=buf.dtype, device=device), persistent=False)

        layer.ffn.experts = nn.ModuleList()
        layer.ffn = LocalHybridMoE(lid, layer.ffn, sp, mode, global_cache, max_cache, routed_codec, routed_signs)

        if layer.engram is not None:
            eng_shard = os.path.join(engram_dir, "model-00047-of-00048.safetensors" if lid == 1 else "model-00048-of-00048.safetensors")
            with safe_open(eng_shard, framework="pt", device="cpu") as ef:
                for sub_k in ("q_weight", "k_weight"):
                    setattr(layer.engram, sub_k, nn.Parameter(ef.get_tensor(f"layers.{lid}.engram.{sub_k}").to(device), requires_grad=False))
                layer.engram.wkv = LayerStreamDenseLinear(ef.get_tensor(f"layers.{lid}.engram.wkv.weight"), ef.get_tensor(f"layers.{lid}.engram.wkv.scale"))
            layer.engram.embed = LazyEngramEmbedding(eng_shard, lid, "stc2", codec_stc2=codec_stc2, signs_128=signs_128)

    print(f"[2] Ready! Peak VRAM after load: {torch.cuda.max_memory_allocated()/1e9:.2f} GB / {args.vram_gb:.1f} GB cap", flush=True)
    ids = tok.encode(args.prompt)
    vl_images, vl_types = None, None
    if args.image:
        from image_processor import TEXT, ImageInput, image_token_types, load_image
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image({"url": os.path.abspath(args.image)}, margs)
        types = image_token_types(n_llm_h, n_llm_w)
        vl_images = [[ImageInput(0, patches, n_vit_h, n_vit_w, types)]]
        vl_types = types.tolist() + [TEXT] * len(ids)
        ids = [margs.image_token_id] * int(types.numel()) + ids
    t0 = time.time()
    with torch.device(device):
        tt = torch.tensor([vl_types], dtype=torch.long, device=device) if vl_types is not None else None
        out_id, _, _ = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0,
                                   images=vl_images, token_types=tt)
    nxt = int(out_id[0].item())
    gen = [nxt]
    print(tok.decode([nxt]), end="", flush=True)
    cur_pos = len(ids)
    for _ in range(args.max_new_tokens - 1):
        with torch.device(device):
            out_id, _, _ = net.forward(torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=cur_pos)
        nxt = int(out_id[0].item())
        gen.append(nxt)
        print(tok.decode([nxt]), end="", flush=True)
        cur_pos += 1
        if nxt == tok.eos_token_id:
            break
    print(f"\n\n[Done] {len(gen)} tokens in {time.time()-t0:.1f}s | Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()

"""Checkpoint loading, STC2 expert repacking/caching, and model patching for Qwen4-35B-A3B."""
import glob
import json
import os
import re
import struct
import time
import types

import numpy as np
import torch

from stcquant.stc2_repack import repack_stc2
from . import state as _st
from .engram import build_resident_engram, build_tiered_engram
from .experts import _to_gpu_abh, make_experts_forward, repack_stack_u
from .patches_core import patch_hyper, patch_inject, patch_moe, patch_norms, patch_qsa, patch_router

def _entry(path, name):
    with open(path, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    start, end = hdr[name]['data_offsets']
    return 8 + n + start, hdr[name]['shape']


def shard_files(model_dir):
    return sorted(glob.glob(os.path.join(model_dir, 'stc2-2.19', '*.safetensors')))


def load_model(model_dir, device, vision=True):
    from safetensors.torch import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration

    files = shard_files(model_dir)
    if not files:
        raise FileNotFoundError(f"no shards in {model_dir}/stc2-2.19")
    # global tensor index: name -> (file, shape, dtype)
    index = {}
    for fp in files:
        with open(fp, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name, info in hdr.items():
            if name != '__metadata__':
                index[name] = fp

    cfg = AutoConfig.from_pretrained(model_dir)
    cls = Qwen4MoeForConditionalGeneration if vision else Qwen4MoeForCausalLM
    model_cfg = cfg if vision else getattr(cfg, 'text_config', cfg)
    with torch.device('meta'):
        model = cls(model_cfg)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def candidates(ckpt_key):
        cands = [ckpt_key]
        for pre in ('model.language_model.', 'language_model.', 'model.'):
            if ckpt_key.startswith(pre):
                rest = ckpt_key[len(pre):]
                cands += [rest, 'model.' + rest]
        return cands

    # --- trunk BF16 assignment ---
    assigned, skipped = 0, 0
    skipped_names = []
    handles = {}
    def get_tensor(ckpt_key):
        fp = index[ckpt_key]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(ckpt_key)

    packed_bases = set()
    for name in index:
        if name.endswith('.stc2_m'):
            packed_bases.add(name[:-len('.stc2_m')])

    def assign_tensor(cand, tensor):
        parts = cand.split('.')
        parent = model
        for p in parts[:-1]:
            parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
        last = parts[-1]
        if cand in params:
            setattr(parent, last, torch.nn.Parameter(tensor, requires_grad=False))
        else:
            setattr(parent, last, tensor)

    for name, fp in index.items():
        if any(name == b or name.startswith(b + '.') for b in packed_bases):
            continue
        for cand in candidates(name):
            target = params.get(cand)
            if target is None:
                target = buffers.get(cand)
            if target is not None and target.shape == torch.Size(get_tensor(name).shape):
                if cand in params and 'norm' not in cand and 'sink' not in cand:
                    dt = torch.bfloat16
                else:
                    dt = target.dtype
                assign_tensor(cand, get_tensor(name).to(device=device, dtype=dt))
                assigned += 1
                break
        else:
            skipped += 1
            skipped_names.append(name)
    print(f"[load] trunk tensors assigned={assigned} skipped={skipped}", flush=True)
    if skipped_names:
        print(f"[load] skipped sample: {skipped_names[:15]}", flush=True)

    # --- experts: repack to A/B/H on GPU ---
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layers = lm.layers
    # Anchored: mtp.layers.0.mlp.experts.* must not overwrite trunk layer 0.
    fused_re = re.compile(r'^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)\.stc2_m$')
    fused_groups = {}
    for name in index:
        mm = fused_re.search(name)
        if mm:
            fused_groups.setdefault(int(mm.group(1)), {})[mm.group(2)] = name
    print(f"[load] fused expert layers: {len(fused_groups)}", flush=True)

    def packed_fused_np(base):
        shape = tuple(int(x) for x in get_tensor(base + '.shape').tolist())
        if len(shape) == 3:
            E, R, C = shape
        else:
            E, R, C = 1, shape[0], shape[1]
        kb = C // 128
        mw = get_tensor(base + '.stc2_m').numpy().T.reshape(E * R, kb, 8)
        sc = get_tensor(base + '.stc2_scale').numpy().reshape(E * R, kb)
        s0 = get_tensor(base + '.stc2_s0').numpy().reshape(E * R, kb)
        A, B, H = repack_stc2(mw, sc, s0)
        A = A.reshape(kb, 4, E, R).transpose(2, 0, 1, 3)
        B = B.reshape(kb, 4, E, R).transpose(2, 0, 1, 3)
        H = H.reshape(kb, E, R).transpose(1, 0, 2)
        triple = (np.ascontiguousarray(A), np.ascontiguousarray(B), np.ascontiguousarray(H))
        return triple, (R, C), E

    def stack_gpu_triple(triple):
        return tuple(torch.from_numpy(np.ascontiguousarray(t)).cuda().view(torch.int32)
                     for t in triple)

    cache_dir = os.path.expanduser('~/.cache/qwen4_abh')
    os.makedirs(cache_dir, exist_ok=True)

    def load_or_repack(li, gu_base, dn_base):
        cache_fp = os.path.join(cache_dir, f'layer{li}.npz')
        if os.path.exists(cache_fp):
            with np.load(cache_fp) as z:
                gu_triple = (z['gu_A'], z['gu_B'], z['gu_H'])
                dn_triple = (z['dn_A'], z['dn_B'], z['dn_H'])
                gu_shape = tuple(z['gu_shape'].tolist())
                dn_shape = tuple(z['dn_shape'].tolist())
                E1 = int(z['E'])
            return gu_triple, gu_shape, dn_triple, dn_shape, E1
        gu_triple, gu_shape, E1 = packed_fused_np(gu_base)
        dn_triple, dn_shape, E2 = packed_fused_np(dn_base)
        assert E1 == E2
        np.savez(cache_fp, gu_A=gu_triple[0], gu_B=gu_triple[1], gu_H=gu_triple[2],
                 dn_A=dn_triple[0], dn_B=dn_triple[1], dn_H=dn_triple[2],
                 gu_shape=np.array(gu_shape), dn_shape=np.array(dn_shape), E=E1)
        return gu_triple, gu_shape, dn_triple, dn_shape, E1

    t0 = time.time()
    for li, layer in enumerate(layers):
        ex = layer.mlp.experts
        kinds = fused_groups.get(li)
        if kinds is None or 'gate_up_proj' not in kinds or 'down_proj' not in kinds:
            raise RuntimeError(f"layer {li}: missing fused expert tensors; download incomplete?")
        gu_triple, gu_shape, dn_triple, dn_shape, E1 = load_or_repack(
            li, kinds['gate_up_proj'][:-len('.stc2_m')], kinds['down_proj'][:-len('.stc2_m')])
        assert E1 == ex.num_experts, (E1, ex.num_experts)
        ex.gate_up_stack = stack_gpu_triple(gu_triple)
        ex.down_stack = stack_gpu_triple(dn_triple)
        repack_stack_u(ex.gate_up_stack, gu_shape)
        repack_stack_u(ex.down_stack, dn_shape)
        fwd, fwd_raw = make_experts_forward(gu_shape, dn_shape)
        ex.forward = types.MethodType(fwd, ex)
        ex.forward_raw = types.MethodType(fwd_raw, ex)
        ex.gate_up_proj = torch.nn.Parameter(torch.empty(0, device=device))
        ex.down_proj = torch.nn.Parameter(torch.empty(0, device=device))
        if li % 10 == 9 or li == 0:
            print(f"[load] repacked experts through layer {li} ({time.time()-t0:.0f}s)", flush=True)

    # --- engram (PLE) resident mapped embeddings (in-kernel lookup, graph-safe) ---
    for li, layer in enumerate(layers):
        ple = getattr(layer, 'ple', None)
        if ple is None:
            continue
        if _st.ENGRAM_HOT:
            ple.ple_embedding.ngram_embedding = build_tiered_engram(li, index, device, ple.ple_embedding,
                                                                    _st.ENGRAM_HOT)
        else:
            ple.ple_embedding.ngram_embedding = build_resident_engram(li, index, _entry, device)
        print(f"[load] layer {li} engram resident arena rows={ple.ple_embedding.ngram_embedding.M.shape[0]}", flush=True)

    for h in handles.values():
        h.__exit__(None, None, None)
    meta_params = [n for n, p in model.named_parameters() if p.device.type == 'meta']
    if meta_params:
        print(f"[load] WARNING unassigned meta params ({len(meta_params)}): {meta_params[:10]}", flush=True)
        if 'lm_head.weight' in meta_params and 'model.embed_tokens.weight' not in meta_params:
            model.lm_head.weight = model.model.embed_tokens.weight
            print('[load] lm_head re-tied to embed_tokens', flush=True)
    def _materialize_meta(module):
        for name, buf in list(module.named_buffers()):
            if buf.device.type == 'meta':
                parts = name.split('.')
                parent = module
                for p in parts[:-1]:
                    parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
                setattr(parent, parts[-1], torch.empty(buf.shape, dtype=buf.dtype, device=device))
        for name, p in list(module.named_parameters()):
            if p.device.type == 'meta':
                parts = name.split('.')
                parent = module
                for pp in parts[:-1]:
                    parent = parent[int(pp)] if pp.isdigit() else getattr(parent, pp)
                setattr(parent, parts[-1],
                        torch.nn.Parameter(torch.empty(p.shape, dtype=p.dtype, device=device),
                                           requires_grad=False))
    _materialize_meta(model)

    # Buffers computed from config in __init__ (rotary inv_freq, PLE ngram tables) are meta
    # tensors after meta instantiation and would materialize as garbage on .to(device).
    # Recompute them deterministically from config.
    from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers, _find_nth_prime_after
    for mod in model.modules():
        if mod.__class__.__name__ == 'Qwen4MoeTextRotaryEmbedding':
            fresh = mod.__class__(mod.config)
            mod.load_state_dict(fresh.state_dict())
        elif mod.__class__.__name__ == 'Qwen4MoeTextNGramEmbedding':
            sizes, offsets, total = [], [], 0
            for head_idx in range(mod.ngram_heads):
                gidx = mod.ple_layer_index * mod.ngram_heads + head_idx
                size = _find_nth_prime_after(mod.ngram_vocab_size_base - 1, gidx + 1)
                sizes.append(size)
                offsets.append(total)
                total += size
            mod.ngram_heads_vocab_sizes = torch.tensor(sizes, dtype=torch.long, device=device)
            mod.ngram_heads_offsets = torch.tensor(offsets, dtype=torch.long, device=device)
            mod.layer_multipliers = _build_layer_multipliers(
                mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed).to(device)
        elif mod.__class__.__name__ == 'Qwen4MoeVisionRotaryEmbedding':
            fresh = mod.__class__(mod.config)
            mod.inv_freq.data.copy_(fresh.inv_freq.to(mod.inv_freq.device))
            mod.original_inv_freq.data.copy_(fresh.original_inv_freq.to(mod.original_inv_freq.device))
    meta_buffers = [n for n, b in model.named_buffers() if b.device.type == 'meta']
    print(f"[load] meta buffers remaining after recompute: {len(meta_buffers)} {meta_buffers[:5]}", flush=True)
    if model.lm_head.weight.dtype != torch.bfloat16:
        model.lm_head.weight = torch.nn.Parameter(
            model.lm_head.weight.data.to(torch.bfloat16), requires_grad=False)
    if vision:
        _cast = 0
        for _mod in model.model.visual.modules():
            if isinstance(_mod, torch.nn.LayerNorm):
                for _p in (_mod.weight, _mod.bias):
                    if _p is not None and _p.dtype != torch.bfloat16:
                        _p.data = _p.data.to(torch.bfloat16)
                        _cast += 1
        print(f"[load] visual LayerNorm params cast to bf16: {_cast}", flush=True)
    patch_norms(model)
    patch_router(model)
    patch_hyper(model)
    patch_moe(model)
    patch_qsa(model)
    if os.environ.get('NO_INJECT') is None:
        patch_inject(model)
    return model


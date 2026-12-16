#!/usr/bin/env python3
"""Capture per-row output-gradient Fisher statistics for the dense Qwen4 linears.

The packed STCQuant checkpoint does not expose a differentiable graph (its resident
experts, norms, router and hyper-connections use custom CUDA forwards).  This script
streams the matching full BF16 layer weights from the local BF16 artifact one decoder
layer at a time, overrides every selected dense linear and lm_head with the exact BF16
tensor from the STCQuant checkpoint, and runs reverse-mode next-token loss gradients.
The output is only the per-row diagonal Fisher `mean_t (dL/dy_u)^2` and the target-token
histogram for lm_head, saved for benchmarks/bench_mixalloc_oracle.py.

Calibration texts are disjoint from the oracle texts in bench_int4clip_oracle.py.  The
token ids are saved so the oracle script uses the identical calibration sequence.

  PYTHONPATH=. .venv-exl3/bin/python benchmarks/bench_mixalloc_grads.py
"""
import gc
import json
import os
import re
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BF16_DIR = '/home/fer/Projects/jepa-loop-world-model/artifacts/qwen4_heretic_bf16'
STC_DIR = os.path.expanduser('~/models/Qwen4-35B-A3B-STCQuant')
STC_SHARDS = os.path.join(STC_DIR, 'stc2-2.19')
OUT = os.path.join(ROOT, 'benchmarks', 'results', 'mixalloc_grads_qwen4.pt')
CAL_IDS = os.path.join(ROOT, 'benchmarks', 'results', 'mixalloc_cal_ids_qwen4.pt')
PFX = 'model.language_model.'

SELECT = re.compile(r'(^|\.)(lm_head|in_proj_\w+|q_proj|k_proj|v_proj|o_proj|out_proj)$'
                    r'|shared_expert\.(gate_proj|up_proj|down_proj)$')

CAL_TEXTS = [
    "Summarize the main causes of the French Revolution in two sentences. "
    "France faced a fiscal crisis after costly wars, while an outdated estate system "
    "excluded the growing middle class from political power and poor harvests raised "
    "bread prices.",
    "Explain how a vaccine trains the immune system. "
    "A vaccine presents an antigen that prompts B cells to produce antibodies and "
    "creates memory cells, so a later infection triggers a faster and stronger response.",
    "What is the difference between TCP and UDP? Give one example of each. "
    "TCP is connection-oriented and reliable, used for web requests; UDP is connectionless "
    "and does not retransmit lost packets, used for live voice or video streaming.",
    "Describe the stages of the water cycle. "
    "Water evaporates from oceans and lakes, condenses into clouds, falls as precipitation, "
    "and returns to rivers, soil, and groundwater before evaporating again.",
    "Write a short paragraph about the life cycle of a star. "
    "A dense cloud collapses into a protostar, which spends most of its life fusing hydrogen "
    "on the main sequence; later it expands into a red giant and ends as a compact remnant.",
    "Explain why the derivative of x^2 is 2x, step by step. "
    "For f(x) = x^2 the difference quotient is ((x+h)^2 - x^2)/h = 2x + h; taking the limit "
    "as h approaches zero leaves 2x.",
    "Summarize a story about a lighthouse keeper who finds a damaged boat. "
    "The keeper repairs the leaking hull, alerts the coast guard, and learns that the boat "
    "belonged to a missing fisherman who is later found safe on a nearby island.",
    "Describe how a refrigerator moves heat from inside to outside. "
    "A compressor compresses refrigerant so it condenses and releases heat through coils at "
    "the back, then the fluid expands and evaporates inside the cabinet, absorbing heat.",
]


def build_index(directory):
    idx = {}
    for fp in sorted(os.listdir(directory)):
        if not fp.endswith('.safetensors'):
            continue
        path = os.path.join(directory, fp)
        with open(path, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != '__metadata__':
                idx[k] = (path, 8 + n, v['data_offsets'], v['shape'], v['dtype'])
    return idx


def selected_names(keys):
    out = []
    for k in keys:
        if not k.endswith('.weight'):
            continue
        short = k[:-7].replace(PFX, '')
        if SELECT.search(short) and 'visual' not in short:
            out.append(k[:-7])
    return sorted(out)


def main():
    t_start = time.time()
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True
    bf16_index = build_index(BF16_DIR)
    stc_index = build_index(STC_SHARDS)
    cfg = AutoConfig.from_pretrained(BF16_DIR).text_config
    cfg._attn_implementation = 'sdpa'

    tok = AutoTokenizer.from_pretrained('Qwen/Qwen4-35B-A3B', trust_remote_code=True)
    texts = list(CAL_TEXTS)
    if os.environ.get('MIXALLOC_GRAD_LIMIT'):
        texts = texts[:int(os.environ['MIXALLOC_GRAD_LIMIT'])]
    ids_cpu = []
    for text in texts:
        ids = tok(text, return_tensors='pt').input_ids[0]
        if ids.numel() >= 4:
            ids_cpu.append(ids)
    torch.save({'texts': texts, 'ids': ids_cpu}, CAL_IDS)
    total_tokens = int(sum(x.numel() for x in ids_cpu))
    print(f"[ids] {len(ids_cpu)} sequences, {total_tokens} tokens, saved {CAL_IDS}", flush=True)

    bf16_wmap = json.load(open(os.path.join(BF16_DIR, 'model.safetensors.index.json')))['weight_map']
    handles = {}

    def get_bf16(key):
        fp = bf16_index[key][0]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(key)

    def get_stc(key):
        if key not in stc_index:
            return None
        fp, base, (lo, hi), shape, dtype = stc_index[key]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(key)

    def tensors(prefix):
        files = {}
        for k, f in bf16_wmap.items():
            if k.startswith(prefix) and '.shard_' not in k:
                files.setdefault(f, []).append(k)
        out = {}
        for f, ks in files.items():
            with safe_open(os.path.join(BF16_DIR, f), framework='pt', device='cpu') as h:
                for k in ks:
                    out[k[len(prefix):]] = h.get_tensor(k)
        return out

    class MMapRows(torch.nn.Module):
        """Row gather from the memory-mapped n-gram shards; only touched pages are read."""
        def __init__(self, prefix):
            super().__init__()
            keys = sorted((k for k in bf16_wmap if k.startswith(prefix + '.shard_') and '.shard_' in k),
                          key=lambda k: int(re.search(r'shard_(\d+)', k).group(1)))
            self.parts, starts, s = [], [], 0
            for k in keys:
                path = os.path.join(BF16_DIR, bf16_wmap[k])
                with open(path, 'rb') as h:
                    n = struct.unpack('<Q', h.read(8))[0]
                    hd = json.loads(h.read(n))
                t = hd[k]
                assert t['dtype'] == 'BF16'
                rows, dim = t['shape']
                mm = np.memmap(path, dtype=np.int16, mode='r', offset=8 + n + t['data_offsets'][0],
                               shape=(rows, dim))
                self.parts.append(mm)
                starts.append(s)
                s += rows
            self.starts = np.array(starts)
            self.dim = dim
            self.register_buffer('weight', torch.empty(0))

        def forward(self, ids):
            flat = ids.reshape(-1).cpu().numpy()
            out = np.empty((flat.size, self.dim), np.int16)
            part = np.searchsorted(self.starts, flat, side='right') - 1
            for q in np.unique(part):
                sel = part == q
                out[sel] = self.parts[q][flat[sel] - self.starts[q]]
            return torch.from_numpy(out).view(torch.bfloat16).view(*ids.shape, self.dim)

    def build_layer(i):
        with torch.device('meta'):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, i)
        sd = tensors(f'{PFX}layers.{i}.')
        rows = None
        if layer.ple is not None:
            rows = MMapRows(f'{PFX}layers.{i}.ple.ple_embedding.ngram_embedding')
            layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        layer.to_empty(device=device)
        if rows is not None:
            layer.ple.ple_embedding.ngram_embedding = rows
        missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
        missing = [k for k in missing if 'ngram_embedding' not in k]
        assert not missing and not unexpected, (i, missing[:5], unexpected[:5])
        layer.to(device).to(torch.bfloat16)
        if layer.ple is not None:
            e = layer.ple.ple_embedding
            for b in ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets'):
                setattr(e, b, sd[f'ple.ple_embedding.{b}'].to(device))
        # Override selected dense linears with the exact STCQuant BF16 tensor.
        for mod_name, mod in layer.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            key = f'{PFX}layers.{i}.{mod_name}.weight' if mod_name else f'{PFX}layers.{i}.weight'
            short = key[:-7].replace(PFX, '')
            if SELECT.search(short) and key in stc_index:
                w = get_stc(key)
                if w is not None and tuple(w.shape) == tuple(mod.weight.shape):
                    mod.weight.data.copy_(w.to(device=device, dtype=mod.weight.dtype))
        for q in layer.parameters():
            q.requires_grad_(False)
        return layer.eval()

    if os.environ.get('MIXALLOC_BUILD_ONLY'):
        for i in (0, 1):
            t0 = time.time()
            layer = build_layer(i)
            print(f"[build] layer {i} {time.time()-t0:.1f}s "
                  f"{torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
            del layer
            gc.collect()
            torch.cuda.empty_cache()
        return

    sel_names = selected_names(list(bf16_index))
    sel_set = set(sel_names)
    print(f"[select] {len(sel_names)} dense linears", flush=True)

    emb = get_stc(f'{PFX}embed_tokens.weight')
    if emb is None:
        emb = get_bf16(f'{PFX}embed_tokens.weight')
    emb_cpu = emb.to(torch.bfloat16).cpu()

    ids_dev = [x.to(device) for x in ids_cpu]
    rot = M.Qwen4MoeTextRotaryEmbedding(config=cfg).to(device)
    pes, mask_idx, mask_lin = [], [], []
    for ids in ids_cpu:
        T = ids.numel()
        x0 = torch.empty((1, T, cfg.hidden_size), device=device, dtype=torch.bfloat16)
        pos = torch.arange(T, device=device).view(1, 1, -1).expand(3, 1, -1)
        pes.append(rot(x0, pos))
        mask_idx.append(create_compression_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None))
        mask_lin.append(create_recurrent_attention_mask(config=cfg, inputs_embeds=x0, attention_mask=None, cache=None))
    del rot
    torch.cuda.empty_cache()

    # Prior token embedding for duplicated update: scalar 0.0 added into hiddens is exactly invariant.
    # The model's embedding table lookup is not injected with noise; use the real BF16 table.
    emb_cpu = emb_cpu.to(device)
    cur = []
    for ids in ids_cpu:
        x = torch.nn.functional.embedding(ids.to(device), emb_cpu).unsqueeze(0)
        cur.append(x.repeat(1, 1, cfg.hc_count).to(torch.bfloat16).cpu())
    del emb_cpu
    torch.cuda.empty_cache()

    layer_inputs = []
    nlayers = cfg.num_hidden_layers
    for i in range(nlayers):
        t0 = time.time()
        layer = build_layer(i)
        nxt = []
        with torch.no_grad():
            for j, ids in enumerate(ids_dev):
                out = layer(cur[j].to(device), position_embeddings=pes[j],
                            attention_mask=mask_idx[j], conv_mask=mask_lin[j],
                            cache=None, ple_input_ids=ids.unsqueeze(0))
                nxt.append(out.to(torch.bfloat16).cpu())
        layer_inputs.append(cur)
        cur = nxt
        del layer
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[fwd] layer {i} {time.time()-t0:.1f}s mem {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Final mixer, exact STCQuant head, next-token loss gradients and lm_head Fisher.
    with torch.device('meta'):
        mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    msd_prefix = f'{PFX}hyper_connection_mixer.'
    msd = {}
    for key in list(bf16_index):
        if key.startswith(msd_prefix):
            msd[key[len(msd_prefix):]] = get_stc(key)
            if msd[key[len(msd_prefix):]] is None:
                msd[key[len(msd_prefix):]] = get_bf16(key)
    mixer.to_empty(device=device)
    missing, unexpected = mixer.load_state_dict(msd, strict=False, assign=True)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    mixer.to(device).to(torch.bfloat16).eval()
    for q in mixer.parameters():
        q.requires_grad_(False)
    head = get_stc('lm_head.weight')
    if head is None:
        head = get_bf16('lm_head.weight')
    head_f = head.to(device=device, dtype=torch.float32)
    del head
    torch.cuda.empty_cache()

    V = head_f.shape[0]
    lm_fisher = torch.zeros(V, dtype=torch.float64, device=device)
    tok_freq = torch.zeros(V, dtype=torch.float64, device=device)
    grad_h = []
    for j, ids in enumerate(ids_dev):
        t0 = time.time()
        hj = cur[j].to(device).requires_grad_(True)
        mix = mixer(hj)
        logits = torch.nn.functional.linear(mix.float(), head_f)[0]
        targets = ids[1:].long()
        logits = logits[:-1].float()
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction='sum')
        loss_val = float(loss)
        gh = torch.autograd.grad(loss, hj)[0]
        grad_h.append(gh.detach().to(torch.bfloat16).cpu())
        prob = torch.softmax(logits, dim=-1)
        g = prob
        g[torch.arange(targets.numel(), device=device), targets] -= 1.0
        lm_fisher.add_((g * g).sum(dim=0).to(torch.float64))
        tok_freq.index_add_(0, targets, torch.ones_like(targets, dtype=torch.float64))
        del hj, mix, logits, loss, gh, prob, g
        print(f"[head] seq {j+1}/{len(ids_cpu)} {time.time()-t0:.1f}s "
              f"loss {loss_val:.2f}", flush=True)
    del mixer, head_f
    gc.collect()
    torch.cuda.empty_cache()

    shapes = {}
    for name in sel_names:
        key = name + '.weight'
        shapes[name] = (stc_index[key][3][0] if key in stc_index else bf16_index[key][3][0])
    fisher = {name: torch.zeros(shapes[name], dtype=torch.float64) for name in sel_names}
    fisher['lm_head'] = lm_fisher.detach().to(torch.float64).cpu()
    seen = {'lm_head'}
    for i in reversed(range(nlayers)):
        t0 = time.time()
        layer = build_layer(i)
        hook_names = []
        for mod_name, mod in layer.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            key = f'{PFX}layers.{i}.{mod_name}.weight' if mod_name else f'{PFX}layers.{i}.weight'
            name = key[:-7]
            if name not in sel_set:
                continue
            hook_names.append(name)

            def make_hook(nm):
                def hook(mod, inp, out):
                    if isinstance(out, torch.Tensor) and out.requires_grad:
                        def acc(g):
                            rows = g.detach().reshape(-1, g.shape[-1])
                            sq = rows.float().pow(2).sum(dim=0).to(torch.float64).cpu()
                            fisher[nm].add_(sq)
                        out.register_hook(acc)
                return hook
            mod.register_forward_hook(make_hook(name))
        for j, ids in enumerate(ids_dev):
            hin = layer_inputs[i][j].to(device).requires_grad_(True)
            out = layer(hin, position_embeddings=pes[j], attention_mask=mask_idx[j],
                        conv_mask=mask_lin[j], cache=None, ple_input_ids=ids.unsqueeze(0))
            gin = torch.autograd.grad(out, hin, grad_outputs=grad_h[j].to(device))[0]
            grad_h[j] = gin.detach().to(torch.bfloat16).cpu()
            del hin, out, gin
        seen.update(hook_names)
        del layer, layer_inputs[i]
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[bwd] layer {i} {time.time()-t0:.1f}s hooks {len(hook_names)}", flush=True)

    # Diagonal Fisher is the mean per-token second moment of the output gradient.
    norm = float(total_tokens)
    fisher_mean = {name: (fisher[name] / norm).to(torch.float32) for name in sel_names}
    missing_hooks = [name for name in sel_names if name not in seen]
    assert not missing_hooks, missing_hooks[:10]
    out = {
        'model': 'Qwen4-35B-A3B-STCQuant',
        'gradient_reference': BF16_DIR,
        'calibration_texts': texts,
        'calibration_tokens': total_tokens,
        'calibration_sequences': len(ids_cpu),
        'fisher': fisher_mean,
        'lm_head_token_frequency': (tok_freq / max(1.0, float(tok_freq.sum()))).to(torch.float32).cpu(),
        'lm_head_token_counts': tok_freq.to(torch.float64).cpu(),
        'seconds': time.time() - t_start,
        'note': ('per-row diagonal Fisher E_t[(dL/dy_u)^2] for the total next-token loss over '
                 'all calibration tokens; selected dense linears use the exact STCQuant BF16 '
                 'weights; experts and nonlinear modules use the matching BF16 reference layers '
                 'streamed one layer at a time'),
    }
    torch.save(out, OUT)
    print(f"[done] {OUT} in {time.time()-t_start:.0f}s", flush=True)


if __name__ == '__main__':
    main()

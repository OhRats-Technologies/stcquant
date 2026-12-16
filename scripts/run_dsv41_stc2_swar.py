#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash STC2-2.19 local runner with SWAR streamed experts.

Dense trunk (incl. shared experts, embed, FP32 head, engram wkv) is dequantized from
native FP8/BF16 checkpoint tensors and resident BF16 on GPU. Routed experts are served
directly from their STC2 codes by the table-free bit-plane binary tensor-core GEMV
(stcquant.bitplane, patches/stc2_bitplane_mma.cu) on int8 activations: codes are read from
shard files on cache miss, repacked to A/B/H and relabelled to the controller form (a, u)
on GPU, and kept in a VRAM LRU arena (no BF16 expert materialization). Engram tables are streamed by pread
and decoded per lookup. Vision tower is loaded from the checkpoint when present.

Usage:
  PYTHONPATH=. .venv-exl3/bin/python scripts/run_dsv41_stc2_swar.py \
      --local-dir ~/Documents/OhRats-Technologies/stcquant/dsv41_local \
      --prompt "What is the capital of France? Give the full answer and your reasoning." \
      --max-new-tokens 64
  ... --image /path/to/image.png --prompt "What is shown in this image?"
  ... --bench
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
import types
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

from hf_job_dsv41_eval_e2e import dequant_mxfp8, install_pytorch_kernel_shim
from stcquant import bitplane
from stcquant.conformal import apply_inverse_transform, make_rht_signs
from stcquant.triton_kernels import stc2_decode_blocks, stc2_repack_gpu
from stcquant import dsv41_dense

SIGNS = None
TRACE = [] if os.environ.get('DSV_TRACE') else None  # (layer, expert ids) per ensure call
PROF = None


def prof_reset():
    global PROF
    PROF = {'timers_s': {}, 'counts': {}}


def prof_add(name, dt):
    if PROF is not None:
        PROF['timers_s'][name] = PROF['timers_s'].get(name, 0.0) + dt


def prof_count(name, n=1):
    if PROF is not None:
        PROF['counts'][name] = PROF['counts'].get(name, 0) + n


def _entry(path, name):
    with open(path, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    start, end = hdr[name]['data_offsets']
    return 8 + n + start, hdr[name]['shape']


class ExpertArena:
    """VRAM LRU cache of repacked (a, u) bit-plane experts (gate_up and down arenas)."""

    GU_ENTRY_WORDS = 40 * 4 * 4608
    DN_ENTRY_WORDS = 18 * 4 * 5120

    def __init__(self, shard_dir, device, budget_gb=5.0, ram_budget_gb=0.0):
        from safetensors.torch import safe_open
        # Host tier: pinned raw STC2 codes per expert matrix, LRU, between disk and VRAM.
        self.ram = OrderedDict()     # base -> (words (nblk, 8) int32, scale f16, s0 u8, shape)
        self.ram_bytes = 0
        self.ram_budget = int(ram_budget_gb * 1e9)
        self.ram_hits = self.ram_misses = self.disk_reads = self.disk_bytes = self.h2d_bytes = 0
        self.device = device
        self.safe_open = safe_open
        self.shard_dir = shard_dir
        self.files = sorted(glob.glob(os.path.join(shard_dir, '*.safetensors')))
        self.index = {}
        self.where = {}   # name -> (fd, absolute offset, nbytes, dtype, shape)
        np_dt = {'I32': np.int32, 'F16': np.float16, 'U8': np.uint8, 'BF16': np.uint16,
                 'F32': np.float32, 'I64': np.int64, 'F8_E4M3': np.uint8, 'I8': np.int8}
        for fp in self.files:
            with open(fp, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            fd = os.open(fp, os.O_RDONLY)
            for name, v in hdr.items():
                if name != '__metadata__':
                    self.index[name] = fp
                    a, b = v['data_offsets']
                    self.where[name] = (fd, 8 + n + a, b - a, np_dt.get(v['dtype']), v['shape'])
        self.handles = {}
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=int(os.environ.get('DSV_IO_THREADS', '16')))
        entry_bytes = (self.GU_ENTRY_WORDS * 2 + 40 * 4608) * 4 + (self.DN_ENTRY_WORDS * 2 + 18 * 5120) * 4
        self.capacity = max(16, int(budget_gb * 1e9 // entry_bytes))
        dev = device
        self.A_gu = torch.empty(self.capacity * self.GU_ENTRY_WORDS, dtype=torch.int32, device=dev)
        self.B_gu = torch.empty(self.capacity * self.GU_ENTRY_WORDS, dtype=torch.int32, device=dev)
        self.H_gu = torch.empty(self.capacity * 40 * 4608, dtype=torch.int32, device=dev)
        self.A_dn = torch.empty(self.capacity * self.DN_ENTRY_WORDS, dtype=torch.int32, device=dev)
        self.B_dn = torch.empty(self.capacity * self.DN_ENTRY_WORDS, dtype=torch.int32, device=dev)
        self.H_dn = torch.empty(self.capacity * 18 * 5120, dtype=torch.int32, device=dev)
        self.off_gu = (torch.arange(self.capacity, dtype=torch.int32, device=dev) * self.GU_ENTRY_WORDS)
        self.off_dn = (torch.arange(self.capacity, dtype=torch.int32, device=dev) * self.DN_ENTRY_WORDS)
        self.cache = OrderedDict()   # (layer, eid) -> slot
        self.free_slots = list(range(self.capacity - 1, -1, -1))
        self.hits = self.misses = 0
        self.n_layers = 40   # layer ids >= n_layers address DSpark stages under mtp.*
        self.gu_arena = (self.A_gu, self.B_gu, self.H_gu, self.off_gu)
        self.dn_arena = (self.A_dn, self.B_dn, self.H_dn, self.off_dn)

    def _get(self, name):
        fp = self.index[name]
        if fp not in self.handles:
            self.handles[fp] = self.safe_open(fp, framework='pt', device='cpu')
        return self.handles[fp].get_tensor(name)

    def _host_codes(self, base):
        hit = self.ram.get(base)
        if hit is not None:
            self.ram.move_to_end(base)
            return hit
        self.disk_reads += 1
        codes = self._read_codes(base)
        return self._admit(base, codes)

    def _read(self, name):
        # os.pread releases the GIL, so pool threads overlap NVMe requests.
        fd, off, nb, dt, shape = self.where[name]
        return torch.from_numpy(np.frombuffer(os.pread(fd, nb, off), dtype=dt).reshape(shape))

    def _read_codes(self, base):
        shape_t = self._read(base + '.shape')
        shape = [int(v) for v in shape_t.tolist()]
        # words stay (8, nblk) as stored; the transpose runs on the GPU in _repack_into.
        codes = (self._read(base + '.stc2_m'), self._read(base + '.stc2_scale'),
                 self._read(base + '.stc2_s0'), shape)
        self.disk_bytes += sum(int(c.nbytes) for c in codes[:3]) + int(shape_t.nbytes)
        return codes

    def prefetch(self, bases):
        # Read every RAM-missing matrix of a layer concurrently, then admit in order.
        t0 = time.perf_counter()
        uniq = list(dict.fromkeys(bases))
        todo = [b for b in uniq if b not in self.ram]
        self.ram_hits += len(uniq) - len(todo)
        self.ram_misses += len(todo)
        for b, codes in zip(todo, self.pool.map(self._read_codes, todo)):
            self.disk_reads += 1
            self._admit(b, codes)
        prof_add('arena_prefetch_wall', time.perf_counter() - t0)
        prof_count('arena_prefetch_calls')

    def _admit(self, base, codes):
        words, sc, s0, shape = codes
        if self.ram_budget > 0:
            nb = words.nbytes + sc.nbytes + s0.nbytes
            while self.ram and self.ram_bytes + nb > self.ram_budget:
                _, old = self.ram.popitem(last=False)
                self.ram_bytes -= old[0].nbytes + old[1].nbytes + old[2].nbytes
            self.ram[base] = codes
            self.ram_bytes += nb
        return codes

    def _repack_into(self, base, arena_A, arena_B, arena_H, slot, row_off, entry_words, KB, M):
        t0 = time.perf_counter()
        words, sc, s0, shape = self._host_codes(base)
        R, C = shape
        assert C == KB * 128 and row_off + R <= M, (base, shape, row_off, M)
        self.h2d_bytes += int(words.nbytes + sc.nbytes + s0.nbytes)
        words_t = words.to(self.device).T.contiguous()   # (nblk, 8)
        sc_t = sc.to(self.device, non_blocking=True)
        s0_t = s0.to(self.device, non_blocking=True)
        A, B, H = stc2_repack_gpu(words_t, sc_t, s0_t, R, KB)
        bitplane.repack_u(A, B, H, 1, KB, R)              # B -> U, s0 -> start window
        off = slot * entry_words
        A_view = arena_A[off:off + entry_words].view(KB, 4, M)
        B_view = arena_B[off:off + entry_words].view(KB, 4, M)
        H_view = arena_H[slot * KB * M:(slot + 1) * KB * M].view(KB, M)
        A_view[:, :, row_off:row_off + R].copy_(A)
        B_view[:, :, row_off:row_off + R].copy_(B)
        H_view[:, row_off:row_off + R].copy_(H)
        prof_add('arena_repack_wall', time.perf_counter() - t0)
        prof_count('arena_repack_matrices')

    def prefix(self, layer):
        return f'layers.{layer}' if layer < self.n_layers else f'mtp.{layer - self.n_layers}'

    def ensure(self, layer, eids):
        t0 = time.perf_counter()
        if TRACE is not None:
            TRACE.append((int(layer), [int(e) for e in eids]))
        miss = [e for e in eids if (layer, e) not in self.cache]
        if miss:
            self.prefetch([f'{self.prefix(layer)}.ffn.experts.{e}.{w}' for e in miss for w in ('w1', 'w3', 'w2')])
        slots = {}
        for e in eids:
            key = (layer, e)
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                slots[e] = self.cache[key]
                continue
            self.misses += 1
            if not self.free_slots:
                _, old_slot = self.cache.popitem(last=False)
                self.free_slots.append(old_slot)
            slot = self.free_slots.pop()
            gu_base = f'{self.prefix(layer)}.ffn.experts.{e}'
            self._repack_into(gu_base + '.w1', self.A_gu, self.B_gu, self.H_gu,
                              slot, 0, self.GU_ENTRY_WORDS, 40, 4608)
            self._repack_into(gu_base + '.w3', self.A_gu, self.B_gu, self.H_gu,
                              slot, 2304, self.GU_ENTRY_WORDS, 40, 4608)
            self._repack_into(gu_base + '.w2', self.A_dn, self.B_dn, self.H_dn,
                              slot, 0, self.DN_ENTRY_WORDS, 18, 5120)
            self.cache[key] = slot
            slots[e] = slot
        prof_add('arena_ensure_wall', time.perf_counter() - t0)
        prof_count('arena_ensure_calls')
        return slots


class SWARMoE(nn.Module):
    def __init__(self, orig_ffn, arena, layer_id, swiglu_limit):
        super().__init__()
        self.gate = orig_ffn.gate
        self.shared_experts = orig_ffn.shared_experts
        self.dim = orig_ffn.dim
        self.n_routed_experts = orig_ffn.n_routed_experts
        self.arena = arena
        self.layer_id = layer_id
        self.swiglu_limit = swiglu_limit

    def forward(self, x, image_mask=None):
        t_gate0 = time.perf_counter()
        shape = x.size()
        x2 = x.view(-1, self.dim)
        weights, indices = self.gate(x2, None if image_mask is None else image_mask.flatten())
        T, S = indices.shape
        eids_list = indices.reshape(-1).tolist()
        uniq = sorted(set(eids_list))
        prof_add('moe_gate_wall', time.perf_counter() - t_gate0)
        slots = self.arena.ensure(self.layer_id, uniq)
        t0 = time.perf_counter()
        eid_slots = torch.tensor([slots[e] for e in eids_list], dtype=torch.int32, device=x.device)
        A, U, H, OFF = self.arena.gu_arena
        gu = bitplane.linear(x2, SIGNS, A, U, H, OFF, eid_slots, (4608, 5120), expand=S)
        gate, up = gu.chunk(2, dim=-1)
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        up = up * weights.reshape(-1, 1).float()
        A, U, H, OFF = self.arena.dn_arena
        d = bitplane.linear_silu(gate, up, SIGNS, A, U, H, OFF, eid_slots, (5120, 2304))
        t1 = time.perf_counter()
        y = torch.zeros((T, self.dim), dtype=torch.float32, device=x.device)
        tok = torch.arange(T, device=x.device).repeat_interleave(S)
        y.index_add_(0, tok, d)
        y += self.shared_experts(x2).float()
        prof_add('moe_routed_bitplane_wall', t1 - t0)
        prof_add('moe_shared_epilogue_wall', time.perf_counter() - t1)
        prof_count('moe_forward_calls')
        return y.type_as(x).view(shape)


class StreamedDSEngram(nn.Module):
    """Full-table engram streamed by pread (2 blocks of 128 per row)."""

    def __init__(self, shard_path, layer_id, device):
        super().__init__()
        self.fd = os.open(shard_path, os.O_RDONLY)
        base = f'layers.{layer_id}.engram.embed'
        self.m_base, _ = _entry(shard_path, base + '.stc2_m')
        self.sc_base, _ = _entry(shard_path, base + '.stc2_scale')
        self.s0_base, _ = _entry(shard_path, base + '.stc2_s0')
        self.device = device

    @torch.no_grad()
    def forward(self, ids):
        t0 = time.perf_counter()
        shape = ids.shape
        flat = ids.reshape(-1).cpu()
        uniq, inv = torch.unique(flat, return_inverse=True)
        u = uniq.numel()
        m_np = np.empty((u, 16), dtype=np.int32)
        sc_np = np.empty((u, 2), dtype=np.float16)
        s0_np = np.empty((u, 2), dtype=np.uint8)
        for j, gid in enumerate(uniq.tolist()):
            m_np[j] = np.frombuffer(os.pread(self.fd, 64, self.m_base + gid * 64), dtype=np.int32)
            sc_np[j] = np.frombuffer(os.pread(self.fd, 4, self.sc_base + gid * 4), dtype=np.float16)
            s0_np[j] = np.frombuffer(os.pread(self.fd, 2, self.s0_base + gid * 2), dtype=np.uint8)
        words_t = torch.from_numpy(m_np.reshape(-1, 8)).to(self.device)
        dec = stc2_decode_blocks(words_t, torch.from_numpy(sc_np).reshape(-1).to(self.device),
                                 torch.from_numpy(s0_np).reshape(-1).to(self.device))
        if dec is None:
            from stcquant.auto_compress import _decode_stc2_block_vectorized
            from stcquant.fused_attention import STCQuantTurboCodec
            codec = STCQuantTurboCodec(D=128, device=self.device)
            dec = _decode_stc2_block_vectorized(codec, words_t.t().contiguous(),
                                                torch.from_numpy(sc_np).reshape(-1).to(self.device),
                                                torch.from_numpy(s0_np).reshape(-1).to(self.device))
        rows = apply_inverse_transform(dec.reshape(u, 2, 128), SIGNS).reshape(u, 256).to(torch.bfloat16)
        out = rows[inv.to(self.device)].reshape(*shape, 256)
        prof_add('engram_wall', time.perf_counter() - t0)
        prof_count('engram_calls')
        return out


def assign_param(root, full_name, tensor):
    parts = full_name.split('.')
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))


def get_module(root, full_name):
    parent = root
    for p in full_name.split('.'):
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent


@torch.no_grad()
def load_model(local_dir, device, vision=True, expert_budget_gb=5.0, ram_cache_gb=0.0,
               dense_fp8=True, head_int8=True, dspark=False,
               hybrid=False, freq_path=None, preload_vram=True, preload_ram_gb=0.0):
    from safetensors.torch import safe_open
    from transformers import AutoTokenizer

    shard_dir = os.path.join(local_dir, 'stc2-2.19')
    files = sorted(glob.glob(os.path.join(shard_dir, '*.safetensors')))
    if len(files) < 48:
        raise RuntimeError(f"expected 48 stc2-2.19 shards in {shard_dir}, found {len(files)}")
    index = {}
    for fp in files:
        with open(fp, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for name in hdr:
            if name != '__metadata__':
                index[name] = fp
    handles = {}
    def get_tensor(name):
        fp = index[name]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(name)

    inf_dir = os.path.join(local_dir, '_deepseek_inf')
    os.makedirs(inf_dir, exist_ok=True)
    for fname in ("inference/model.py", "inference/engram.py", "inference/vision.py",
                  "inference/config.json", "inference/image_processor.py"):
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("deepseek-ai/DeepSeek-V4.1-Flash-1214", fname)
        dst = os.path.join(inf_dir, os.path.basename(fname))
        if not os.path.exists(dst):
            os.symlink(p, dst)

    vision_keys = [k for k in index if k.startswith('vision.') or k.startswith('aligner.')]
    vision_on = bool(vision and vision_keys)
    if vision and not vision_on:
        print('[load] no vision tensors in shards; vision disabled', flush=True)

    if not vision_on:
        ip = types.ModuleType("image_processor")
        ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = 0, 1, 2, 3
        ip.TEXT = -1  # text-only generate() imports these; images are rejected without vision
        ip.ImageInput = ip.image_token_types = ip.load_image = None
        sys.modules["image_processor"] = ip

    install_pytorch_kernel_shim()
    sys.path.insert(0, inf_dir)
    import model as ds_model

    tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V4.1-Flash-1214", trust_remote_code=True)
    with open(os.path.join(inf_dir, "config.json")) as f:
        cfg = json.load(f)
    n_vision = int(cfg.get("vision_config", {}).get("num_hidden_layers", 32)) if vision_on else 0
    dspark_bs = int(cfg.get("dspark_block_size", 0)) if dspark else 0
    cfg.update({"dtype": "bf16", "expert_dtype": "bf16", "dspark_block_size": dspark_bs,
                "vision_n_layers": n_vision, "max_seq_len": 1024, "max_batch_size": 1, "temperature": 0.0})
    margs = ds_model.ModelArgs(**cfg)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        net = ds_model.Transformer(margs, tokenizer=tok)
    net.engram_hash = ds_model.NgramHashState(margs, net.engram_layout, tok).to(device)

    # --- replace MoE blocks with SWAR or 3-tier Hybrid (VRAM + CPU AVX2 RAM + NVMe) modules ---
    if hybrid:
        from stcquant.dsv41_hybrid_arena import HybridExpertArena, HybridSWARMoE
        arena = HybridExpertArena(shard_dir, device, vram_budget_gb=expert_budget_gb,
                                  ram_budget_gb=ram_cache_gb, freq_path=freq_path,
                                  preload_vram=preload_vram, preload_ram_gb=preload_ram_gb)
        arena.n_layers = len(net.layers)
        for lid, layer in enumerate(net.layers):
            layer.ffn = HybridSWARMoE(layer.ffn, arena, lid, margs.swiglu_limit, SIGNS)
        for sid, stage in enumerate(net.mtp):
            stage.ffn = HybridSWARMoE(stage.ffn, arena, len(net.layers) + sid, margs.swiglu_limit, SIGNS)
    else:
        arena = ExpertArena(shard_dir, device, budget_gb=expert_budget_gb, ram_budget_gb=ram_cache_gb)
        arena.n_layers = len(net.layers)
        for lid, layer in enumerate(net.layers):
            layer.ffn = SWARMoE(layer.ffn, arena, lid, margs.swiglu_limit)
        for sid, stage in enumerate(net.mtp):
            stage.ffn = SWARMoE(stage.ffn, arena, len(net.layers) + sid, margs.swiglu_limit)

    # --- trunk assignment (everything except routed experts / engram embed / vision) ---
    params = dict(net.named_parameters())
    assigned = 0
    head_q8 = head_s8 = None
    for name, p in list(params.items()):
        if '.ffn.experts.' in name or '.engram.embed.' in name:
            continue
        if name.startswith('vision.') or name.startswith('aligner.') or name in ("image_start", "image_newline", "image_end"):
            continue
        if name == 'head.weight' and head_int8:
            wcpu = get_tensor(name)
            V, K = wcpu.shape
            head_q8 = torch.empty((V, K), dtype=torch.int8, device=device)
            head_s8 = torch.empty(V, dtype=torch.float32, device=device)
            for r0 in range(0, V, 4096):
                r1 = min(V, r0 + 4096)
                wf = wcpu[r0:r1].to(device=device).float()
                sc = wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
                head_q8[r0:r1] = torch.round(wf / sc[:, None]).clamp(-127, 127).to(torch.int8)
                head_s8[r0:r1] = sc
            del wcpu
            assign_param(net, name, torch.empty(0, dtype=torch.bfloat16, device=device))
            assigned += 1
            continue
        if name.endswith('.scale') and dense_fp8 and name in index:
            scale_key_name = name[:-len('.scale')] + '.weight'
            if scale_key_name in index:
                st = get_tensor(name)
                assign_param(net, name, st.to(device=device, dtype=torch.float32))
                assigned += 1
                continue
        scale_key = (name[:-len('.weight')] + '.scale') if name.endswith('.weight') else name + '.scale'
        if scale_key in index and name in index:
            w = get_tensor(name)
            if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                if dense_fp8 and w.dtype == torch.float8_e4m3fn:
                    assign_param(net, name, w.to(device=device))
                    mod = get_module(net, name[:-len('.weight')])
                    st = get_tensor(scale_key).to(device=device, dtype=torch.float32)
                    mod.scale = nn.Parameter(st, requires_grad=False)
                    assigned += 2
                    continue
                t = dequant_mxfp8(w, get_tensor(scale_key), device=device).to(torch.bfloat16)
                assign_param(net, name, t)
                assigned += 1
                continue
        if name in index:
            dt = p.dtype if ('norm' in name or 'sink' in name or 'hc_' in name or 'hyper' in name
                             or 'markov_head.head' in name or 'confidence_head' in name) else torch.bfloat16
            assign_param(net, name, get_tensor(name).to(device=device, dtype=dt))
            assigned += 1
    print(f"[load] trunk params assigned={assigned} dense_fp8={dense_fp8} head_int8={head_int8}", flush=True)
    # Dispatch dense linears: native FP8 block-scaled kernel when weight stays FP8, otherwise
    # cast the input to the module's weight dtype (hyper-connection stream runs in FP32).
    n_fp8 = n_other = 0
    for _mod in net.modules():
        if isinstance(_mod, ds_model.Linear):
            if _mod.weight.dtype == torch.float8_e4m3fn:
                scale = _mod.scale
                if scale is None or scale.dtype != torch.float32:
                    raise RuntimeError(f'FP8 linear {_mod} lacks float32 scale')
                def _fp8_forward(x, _w=_mod.weight, _s=scale):
                    return dsv41_dense.fp8_linear(x, _w, _s)
                _mod.forward = _fp8_forward
                n_fp8 += 1
            else:
                def _lin_forward(x, _m=_mod):
                    return torch.nn.functional.linear(x.to(_m.weight.dtype), _m.weight)
                _mod.forward = _lin_forward
                n_other += 1
    print(f"[load] dense linears: fp8_native={n_fp8} bf16_or_f32={n_other}", flush=True)
    dsv41_dense.patch_block_hc_fused(ds_model)
    if dense_fp8:
        dsv41_dense.patch_attention_fp8(ds_model)
        # Patch DSpark attention too when MTP layers exist.
        if hasattr(net, 'mtp') and len(net.mtp) > 0:
            dsv41_dense.patch_dspark_attention_fp8(ds_model)
    if head_int8:
        net.head._q8 = head_q8
        net.head._s8 = head_s8
        net.head.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device=device), requires_grad=False)
        def _head_int8_forward(x, full_logits=False, _m=net.head):
            if not full_logits:
                x = x[:, -1]
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            if x.numel() == _m.dim:
                return dsv41_dense.int8_linear_t1(x, _m._q8, _m._s8)
            return dsv41_dense.int8_linear(x, _m._q8, _m._s8, splitk=4)
        net.head.forward = _head_int8_forward
        print(f"[load] int8 lm_head per-row symmetric (q={head_q8.numel()/1e9:.2f} GB)", flush=True)
    else:
        _hw = net.head.weight
        def _head_forward(x, full_logits=False):
            if not full_logits:
                x = x[:, -1]
            return torch.nn.functional.linear(x.to(_hw.dtype), _hw)
        net.head.forward = _head_forward

    # --- vision assignment ---
    if vision_on:
        n_assigned = 0
        vparams = dict(net.named_parameters())
        for k in vision_keys + ["image_start", "image_newline", "image_end"]:
            if k not in index or k not in vparams:
                continue
            t = get_tensor(k)
            if vparams[k].shape == t.shape:
                assign_param(net, k, t.to(device=device, dtype=vparams[k].dtype))
                n_assigned += 1
        print(f"[load] vision tensors assigned={n_assigned}", flush=True)

    # --- engram streamed embeds ---
    for lid, layer in enumerate(net.layers):
        if layer.engram is None:
            continue
        eng_file = os.path.join(shard_dir, "model-00047-of-00048.safetensors" if lid == 1
                                else "model-00048-of-00048.safetensors")
        layer.engram.embed = StreamedDSEngram(eng_file, lid, device)

    # --- per-layer freqs + remaining meta buffers ---
    for lid, layer in enumerate(list(net.layers) + list(net.mtp)):
        attn = layer.attn
        ds_model.precompute_freqs_cis.cache_clear()
        orig_sl, r_theta = (margs.original_seq_len, margs.compress_rope_theta) if attn.compress_ratio else (0, margs.rope_theta)
        with torch.device(device):
            fc = ds_model.precompute_freqs_cis(attn.rope_head_dim, margs.max_seq_len, orig_sl,
                                               r_theta, margs.rope_factor, margs.beta_fast, margs.beta_slow).to(device)
        attn.register_buffer("freqs_cis", fc, persistent=False)
        if getattr(attn, "indexer", None) is not None:
            attn.indexer.freqs_cis = fc
    for name, buf in list(net.named_buffers()):
        if buf.device.type == 'meta':
            parts = name.split('.')
            parent = net
            for pp in parts[:-1]:
                parent = parent[int(pp)] if pp.isdigit() else getattr(parent, pp)
            setattr(parent, parts[-1], torch.empty(buf.shape, dtype=buf.dtype, device=device))
    meta_params = [n for n, p in net.named_parameters() if p.device.type == 'meta']
    print(f"[load] unassigned meta params: {len(meta_params)} {meta_params[:10]}", flush=True)
    for h in handles.values():
        h.__exit__(None, None, None)
    return net, tok, margs


def generate(net, tok, prompt, n_new, device, image=None, margs=None):
    from image_processor import TEXT, ImageInput, image_token_types, load_image
    ids = tok.encode(prompt)
    vl_images, vl_types = None, None
    if image:
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = load_image({"url": os.path.abspath(image)}, margs)
        types = image_token_types(n_llm_h, n_llm_w)
        vl_images = [[ImageInput(0, patches, n_vit_h, n_vit_w, types)]]
        vl_types = types.tolist() + [TEXT] * len(ids)
        ids = [margs.image_token_id] * int(types.numel()) + ids
    tt = torch.tensor([vl_types], dtype=torch.long, device=device) if vl_types is not None else None
    with torch.no_grad(), torch.device(device):
        out_id, _, _ = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0,
                                   images=vl_images, token_types=tt)
    nxt = int(out_id[0].item())
    gen = [nxt]
    cur = len(ids)
    for _ in range(n_new - 1):
        with torch.no_grad(), torch.device(device):
            out_id, _, _ = net.forward(torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=cur)
        nxt = int(out_id[0].item())
        gen.append(nxt)
        cur += 1
        if nxt == tok.eos_token_id:
            break
    return tok.decode(gen, skip_special_tokens=True)


BENCH_TEXT = ("Spherical trellis quantization stores each block of weights as a point on a "
              "low-rate codebook. The decoder rebuilds the block from a bit stream, applies "
              "the inverse random Hadamard transform, and multiplies by a per-block scale. ")


def bench(net, tok, device, n_prefill=512, n_decode=128, reps=2):
    global TRACE, PROF
    ids = tok.encode(BENCH_TEXT * 40)[:n_prefill]
    def prefill():
        with torch.no_grad(), torch.device(device):
            out, _, _ = net.forward(torch.tensor([ids], dtype=torch.long, device=device), start_pos=0)
        torch.cuda.synchronize()
        return int(out[0].item())
    def decode(first, pos, n):
        nxt = first
        for _ in range(n):
            with torch.no_grad(), torch.device(device):
                out, _, _ = net.forward(torch.tensor([[nxt]], dtype=torch.long, device=device), start_pos=pos)
            nxt = int(out[0].item())
            pos += 1
        torch.cuda.synchronize()
    decode(prefill(), len(ids), 4)
    pre_t, dec_t = [], []
    prof_reset()
    arena = net_arena(net)
    def asnap():
        if arena is None:
            return {}
        return {'hits': arena.hits, 'misses': arena.misses, 'ram_hits': arena.ram_hits,
                'ram_misses': arena.ram_misses, 'disk_reads': arena.disk_reads,
                'disk_bytes': arena.disk_bytes, 'h2d_bytes': arena.h2d_bytes}
    dec_stats = {k: 0 for k in asnap()}
    trace_saved = TRACE
    TRACE = [] if trace_saved is not None else None
    decode_spans = []
    for _ in range(reps):
        saved_prof = PROF
        PROF = None
        torch.cuda.synchronize(); t0 = time.perf_counter()
        first = prefill()
        pre_t.append(time.perf_counter() - t0)
        PROF = saved_prof
        if arena is not None:
            a0 = asnap()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        span0 = len(TRACE) if TRACE is not None else 0
        decode(first, len(ids), n_decode)
        if arena is not None:
            a1 = asnap()
            for k in dec_stats:
                dec_stats[k] += a1[k] - a0[k]
        if TRACE is not None:
            decode_spans.append((span0, len(TRACE)))
        dec_t.append(time.perf_counter() - t0)
    trace = TRACE
    TRACE = trace_saved
    if PROF is not None:
        out_profile = {'profile_wall_s': {k: round(v, 4) for k, v in PROF['timers_s'].items()},
                       'profile_counts': PROF['counts'],
                       'decode_stat_deltas': dec_stats}
    else:
        out_profile = {}
    out = {'prefill_tok_s': round(n_prefill / min(pre_t), 2), 'prefill_s_all': [round(x, 3) for x in pre_t],
           'decode_tok_s': round(n_decode / min(dec_t), 2),
           'decode_ms_per_tok': round(1000 * min(dec_t) / n_decode, 2),
           'decode_s_all': [round(x, 3) for x in dec_t]}
    out.update(out_profile)
    if trace is not None:
        decode_calls = [entry for a, b in decode_spans for entry in trace[a:b]]
        uniq_counts = [len(v) for _, v in decode_calls]
        out['trace_summary'] = {
            'total_ensure_calls': len(trace),
            'decode_ensure_calls': len(decode_calls),
            'decode_unique_experts_mean': round(sum(uniq_counts) / max(1, len(uniq_counts)), 2),
            'decode_unique_experts_max': max(uniq_counts) if uniq_counts else 0,
            'decode_expert_requests': int(sum(len(v) for _, v in decode_calls)),
        }
        if os.environ.get('DSV_TRACE_FILE'):
            with open(os.environ['DSV_TRACE_FILE'], 'w') as f:
                json.dump(trace, f)
    if os.environ.get('DSV_PROFILE_DECODE'):
        from torch.profiler import profile, ProfilerActivity
        torch.cuda.synchronize()
        p_first = prefill()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for i in range(2):
                with torch.no_grad(), torch.device(device):
                    o, _, _ = net.forward(torch.tensor([[p_first]], dtype=torch.long, device=device), start_pos=len(ids) + i)
                p_first = int(o[0].item())
            torch.cuda.synchronize()
        rows = [{'name': e.key, 'cuda_us': round(e.self_device_time_total, 1), 'count': e.count}
                for e in prof.key_averages() if e.self_device_time_total > 0]
        rows.sort(key=lambda r: r['cuda_us'], reverse=True)
        out['gpu_profile_2tok'] = rows[:40]
    return out


def net_arena(net):
    for m in net.modules():
        if isinstance(m, SWARMoE):
            return m.arena
    return None


def main():
    global SIGNS
    ap = argparse.ArgumentParser()
    ap.add_argument('--local-dir', default=os.path.expanduser(
        '~/Documents/OhRats-Technologies/stcquant/dsv41_local'))
    ap.add_argument('--prompt', default='What is the capital of France? Give the full answer and your reasoning.')
    ap.add_argument('--image', default=None)
    ap.add_argument('--max-new-tokens', type=int, default=64)
    ap.add_argument('--expert-cache-gb', type=float, default=5.0)
    ap.add_argument('--ram-cache-gb', type=float, default=30.0,
                    help='pinned host LRU of raw expert codes between disk and the VRAM arena')
    ap.add_argument('--vision', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--profile-json', default=None)
    ap.add_argument('--bench-prefill', type=int, default=512)
    ap.add_argument('--bench-decode', type=int, default=128)
    ap.add_argument('--bench-reps', type=int, default=2)
    ap.add_argument('--dense-fp8', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--head-int8', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--hybrid', action=argparse.BooleanOptionalAction, default=True,
                    help='3-tier non-evicting VRAM + CPU AVX2 RAM + NVMe hybrid MoE arena')
    ap.add_argument('--freq-path', default='benchmarks/results/dsv41_routing_freq.npz')
    ap.add_argument('--preload-vram', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--preload-ram-gb', type=float, default=0.0)
    args = ap.parse_args()

    device = torch.device('cuda')
    bitplane.lib()
    SIGNS = make_rht_signs(128, seed=42, device=device)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    net, tok, margs = load_model(args.local_dir, device, vision=args.vision,
                                 expert_budget_gb=args.expert_cache_gb,
                                 ram_cache_gb=args.ram_cache_gb,
                                 dense_fp8=args.dense_fp8, head_int8=args.head_int8,
                                 hybrid=args.hybrid, freq_path=args.freq_path,
                                 preload_vram=args.preload_vram, preload_ram_gb=args.preload_ram_gb)
    net.eval()
    load_s = time.perf_counter() - t0
    report = {'load_s': round(load_s, 1),
              'peak_at_load_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
              'vram_after_load_gb': round(torch.cuda.memory_allocated() / 1e9, 2),
              'gpu': torch.cuda.get_device_name(0)}
    print(f"[load] {report['load_s']} s, VRAM allocated {report['vram_after_load_gb']} GB", flush=True)
    if args.bench:
        report.update(bench(net, tok, device, n_prefill=args.bench_prefill,
                            n_decode=args.bench_decode, reps=args.bench_reps))
        report['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        a = net_arena(net)
        if a is not None:
            report.update(arena_capacity=a.capacity,
                          ram_tier_gb=round(getattr(a, 'ram_bytes', len(getattr(a, 'ram_cache', ())) * 9953280) / 1e9, 2),
                          total_vram_hits=a.hits, total_vram_misses=a.misses,
                          total_ram_hits=a.ram_hits, total_ram_misses=a.ram_misses,
                          total_disk_reads=a.disk_reads,
                          total_disk_bytes=a.disk_bytes, total_h2d_bytes=a.h2d_bytes)
        print('[bench] ' + json.dumps(report), flush=True)
        pj = args.profile_json or os.environ.get('DSV_PROFILE_JSON')
        if pj:
            with open(pj, 'w') as f:
                json.dump(report, f, indent=2)
        return
    t1 = time.perf_counter()
    text = generate(net, tok, args.prompt, args.max_new_tokens, device,
                    image=args.image, margs=margs)
    torch.cuda.synchronize()
    print(f"[gen {time.perf_counter()-t1:.1f} s] prompt={args.prompt!r}\n{text!r}", flush=True)
    report['peak_vram_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    a = net_arena(net)
    if a is not None:
        report.update(vram_hits=a.hits, vram_misses=a.misses, ram_hits=a.ram_hits,
                      disk_reads=a.disk_reads, ram_tier_gb=round(getattr(a, 'ram_bytes', len(getattr(a, 'ram_cache', ())) * 9953280) / 1e9, 2))
    print('[report] ' + json.dumps(report), flush=True)
    if TRACE is not None and os.environ.get('DSV_TRACE') not in (None, '1'):
        with open(os.environ['DSV_TRACE'], 'w') as f:
            json.dump(TRACE, f)


if __name__ == '__main__':
    main()

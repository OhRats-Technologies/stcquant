"""3-Tier Hybrid Expert Execution Engine for DeepSeek-V4.1-Flash-1214 (STC2-2.19).

Tier 0 (VRAM, ~12 GB / ~1,200 hot experts):
  Bit-plane (a, u) GPU arena executed via binary tensor cores (patches/stc2_bitplane_mma.cu).
  Non-evicting once full (or preloaded from routing frequency ranks) so cold tail misses
  never thrash hot experts out of VRAM.

Tier 1 (Host RAM, ~44 GB / ~4,400 warm experts):
  Row-major controller-form Stc2RamBlock arena executed in place on CPU via AVX2 + OpenMP
  (patches/stc2_cpu_avx2.cpp) with ZERO PCIe weight transfers and ZERO GPU repacking.

Tier 2 (NVMe SSD, e.g. /models/dsv41_local/stc2-2.19):
  Multi-threaded os.pread -> 16x256 LUT CPU packer (~0.75 ms/matrix) -> RAM LRU admission
  -> in-place CPU AVX2 compute, overlapped concurrently with GPU VRAM experts and
  shared_experts.
"""
import ctypes
import glob
import json
import os
import struct
import subprocess
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

from stcquant import bitplane
from stcquant.triton_kernels import rotate128_quantize_int8, stc2_repack_gpu

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE_DIR = os.path.expanduser('~/.cache/dsv41_runtime')

_LIB_CPU = None


def _mem_available_gb():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 64.0


def cpu_avx2_lib():
    global _LIB_CPU
    if _LIB_CPU is None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        src = os.path.join(REPO_ROOT, 'patches', 'stc2_cpu_avx2.cpp')
        so = os.path.join(CACHE_DIR, 'libstc2_cpu_avx2.so')
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            subprocess.run(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC',
                            src, '-o', so], check=True)
        lib = ctypes.CDLL(so)
        lib.stc2_pack_ram_blocks_cpu.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
        lib.stc2_cpu_run_experts_batch.argtypes = [ctypes.c_void_p] * 16 + [ctypes.c_int] * 5 + [ctypes.c_float]
        # Cap OpenMP threads so desktop/Wayland/RC remain responsive (override with DSV_OMP_THREADS)
        max_thr = int(os.environ.get('DSV_OMP_THREADS', '10'))
        try:
            lib.omp_set_num_threads.argtypes = [ctypes.c_int]
            lib.omp_set_num_threads(max_thr)
        except AttributeError:
            pass
        _LIB_CPU = lib
    return _LIB_CPU


class HybridExpertArena:
    """3-Tier non-evicting VRAM + CPU AVX2 RAM + NVMe expert arena."""

    GU_ENTRY_WORDS = 40 * 4 * 4608
    DN_ENTRY_WORDS = 18 * 4 * 5120
    RAM_EXPERT_BYTES = (2304 * 40 * 2 + 5120 * 18) * 36  # 9,953,280 bytes

    def __init__(self, shard_dir, device, vram_budget_gb=11.5, ram_budget_gb=24.0,
                 freq_path=None, preload_vram=True, preload_ram_gb=0.0):
        self.device = device
        self.shard_dir = shard_dir
        self.cpu_lib = cpu_avx2_lib()
        self.n_layers = 40
        self.files = sorted(glob.glob(os.path.join(shard_dir, '*.safetensors')))
        self.where = {}  # tensor name -> (fd, abs_off, nbytes, np_dtype, shape)
        np_dt = {'I32': np.int32, 'F16': np.uint16, 'U8': np.uint8, 'BF16': np.uint16,
                 'F32': np.float32, 'I64': np.int64, 'F8_E4M3': np.uint8, 'I8': np.int8}
        for fp in self.files:
            with open(fp, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            fd = os.open(fp, os.O_RDONLY)
            for name, v in hdr.items():
                if name != '__metadata__':
                    a, b = v['data_offsets']
                    self.where[name] = (fd, 8 + n + a, b - a, np_dt.get(v['dtype']), v['shape'])

        self.io_pool = ThreadPoolExecutor(max_workers=int(os.environ.get('DSV_IO_THREADS', '16')))
        self.cpu_exec = ThreadPoolExecutor(max_workers=1)

        # Tier 0: VRAM bit-plane arena
        entry_bytes = (self.GU_ENTRY_WORDS * 2 + 40 * 4608) * 4 + (self.DN_ENTRY_WORDS * 2 + 18 * 5120) * 4
        self.capacity = max(16, int(vram_budget_gb * 1e9 // entry_bytes))
        self.A_gu = torch.empty(self.capacity * self.GU_ENTRY_WORDS, dtype=torch.int32, device=device)
        self.B_gu = torch.empty(self.capacity * self.GU_ENTRY_WORDS, dtype=torch.int32, device=device)
        self.H_gu = torch.empty(self.capacity * 40 * 4608, dtype=torch.int32, device=device)
        self.A_dn = torch.empty(self.capacity * self.DN_ENTRY_WORDS, dtype=torch.int32, device=device)
        self.B_dn = torch.empty(self.capacity * self.DN_ENTRY_WORDS, dtype=torch.int32, device=device)
        self.H_dn = torch.empty(self.capacity * 18 * 5120, dtype=torch.int32, device=device)
        self.off_gu = torch.arange(self.capacity, dtype=torch.int32, device=device) * self.GU_ENTRY_WORDS
        self.off_dn = torch.arange(self.capacity, dtype=torch.int32, device=device) * self.DN_ENTRY_WORDS
        self.gu_arena = (self.A_gu, self.B_gu, self.H_gu, self.off_gu)
        self.dn_arena = (self.A_dn, self.B_dn, self.H_dn, self.off_dn)

        self.vram_map = {}  # (layer, eid) -> slot (non-evicting once full!)
        self.free_vram = list(range(self.capacity - 1, -1, -1))
        self.vram_locked = False

        # Tier 1: Host RAM Stc2RamBlock LRU arena
        self.ram_capacity = max(16, int(ram_budget_gb * 1e9 // self.RAM_EXPERT_BYTES))
        self.ram_cache = OrderedDict()  # (layer, eid) -> (w1_t, w3_t, w2_t)

        # Persistent CPU scratch buffers (resized lazily for prefill/batch)
        self._max_slots = 0
        self._gate_buf = self._up_buf = self._mid_i8 = self._mid_sc = self._slot_out = None
        self._ensure_scratch(64)

        # Stats
        self.hits = 0          # VRAM hits
        self.misses = 0        # VRAM misses (served by CPU RAM or NVMe->CPU)
        self.ram_hits = 0      # RAM expert hits (zero NVMe!)
        self.ram_misses = 0    # NVMe expert reads
        self.disk_reads = 0
        self.disk_bytes = 0
        self.h2d_bytes = 0
        self.t_nvme_s = 0.0
        self.t_pack_s = 0.0
        self.t_cpu_gemm_s = 0.0

        # Optional preload from disjoint routing frequency table
        if freq_path and os.path.exists(freq_path) and (preload_vram or preload_ram_gb > 0):
            self.preload_from_freq(freq_path, preload_vram=preload_vram, preload_ram_gb=preload_ram_gb)

    def _ensure_scratch(self, n_slots):
        if n_slots <= self._max_slots:
            return
        cap = max(n_slots, self._max_slots * 2, 64)
        self._gate_buf = torch.empty((cap, 2304), dtype=torch.float32)
        self._up_buf = torch.empty((cap, 2304), dtype=torch.float32)
        self._mid_i8 = torch.empty((cap, 2304), dtype=torch.int8)
        self._mid_sc = torch.empty((cap, 18), dtype=torch.float32)
        self._slot_out = torch.empty((cap, 5120), dtype=torch.float32)
        self._max_slots = cap

    def prefix(self, layer):
        return f'layers.{layer}' if layer < self.n_layers else f'mtp.{layer - self.n_layers}'

    def _pread_tensor_np(self, name):
        fd, off, nb, dt, shape = self.where[name]
        raw = os.pread(fd, nb, off)
        try:
            os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        self.disk_bytes += nb
        return np.frombuffer(raw, dtype=dt).reshape(shape)

    def _read_expert_raw(self, layer, eid):
        """Read all 3 matrices (w1, w3, w2) raw STC2 arrays from NVMe."""
        base = f'{self.prefix(layer)}.ffn.experts.{eid}'
        out = {}
        for w in ('w1', 'w3', 'w2'):
            wb = f'{base}.{w}'
            m = self._pread_tensor_np(wb + '.stc2_m')
            sc = self._pread_tensor_np(wb + '.stc2_scale')
            s0 = self._pread_tensor_np(wb + '.stc2_s0')
            sh = self._pread_tensor_np(wb + '.shape')
            out[w] = (m, sc, s0, (int(sh[0]), int(sh[1])))
        return out

    def _pack_expert_cpu(self, raw):
        """Pack raw (w1, w3, w2) into row-major Stc2RamBlock tensors on CPU (~2.2 ms/expert)."""
        res = []
        for w in ('w1', 'w3', 'w2'):
            m, sc, s0, (M, K) = raw[w]
            KB = K // 128
            rb = torch.empty((M * KB, 9), dtype=torch.int32)
            self.cpu_lib.stc2_pack_ram_blocks_cpu(
                m.ctypes.data, sc.ctypes.data, s0.ctypes.data, rb.data_ptr(), M, KB)
            res.append(rb)
        return tuple(res)  # (w1_rb, w3_rb, w2_rb)

    def _load_expert_into_vram(self, layer, eid, raw, slot):
        for w, (A_ar, B_ar, H_ar, row_off, entry_words, KB, M_tot) in (
            ('w1', (self.A_gu, self.B_gu, self.H_gu, 0, self.GU_ENTRY_WORDS, 40, 4608)),
            ('w3', (self.A_gu, self.B_gu, self.H_gu, 2304, self.GU_ENTRY_WORDS, 40, 4608)),
            ('w2', (self.A_dn, self.B_dn, self.H_dn, 0, self.DN_ENTRY_WORDS, 18, 5120)),
        ):
            m, sc, s0, (R, C) = raw[w]
            # copy into writable torch tensor for GPU upload
            words_t = torch.from_numpy(m.copy()).to(self.device).T.contiguous()
            sc_t = torch.from_numpy(sc.view(np.float16).copy()).to(self.device, non_blocking=True)
            s0_t = torch.from_numpy(s0.copy()).to(self.device, non_blocking=True)
            self.h2d_bytes += m.nbytes + sc.nbytes + s0.nbytes
            A, B, H = stc2_repack_gpu(words_t, sc_t, s0_t, R, KB)
            bitplane.repack_u(A, B, H, 1, KB, R)
            off = slot * entry_words
            self.A_gu if A_ar is self.A_gu else self.A_dn
            A_ar[off:off + entry_words].view(KB, 4, M_tot)[:, :, row_off:row_off + R].copy_(A)
            B_ar[off:off + entry_words].view(KB, 4, M_tot)[:, :, row_off:row_off + R].copy_(B)
            H_ar[slot * KB * M_tot:(slot + 1) * KB * M_tot].view(KB, M_tot)[:, row_off:row_off + R].copy_(H)
        self.vram_map[(layer, eid)] = slot

    def preload_from_freq(self, freq_path, preload_vram=True, preload_ram_gb=0.0):
        t0 = time.perf_counter()
        fz = np.load(freq_path)
        wsum = fz['wsum']  # (40, 384)
        order = np.argsort(wsum.reshape(-1))[::-1]
        n_vram = self.capacity if preload_vram else 0
        n_ram = min(self.ram_capacity, int(preload_ram_gb * 1e9 // self.RAM_EXPERT_BYTES))
        pairs = [divmod(int(idx), 384) for idx in order[:n_vram + n_ram]]

        if n_vram > 0:
            v_pairs = pairs[:n_vram]
            # Batch-read from NVMe in parallel chunks of 64 and repack to VRAM
            for i0 in range(0, len(v_pairs), 64):
                chunk = v_pairs[i0:i0 + 64]
                raws = list(self.io_pool.map(lambda p: self._read_expert_raw(p[0], p[1]), chunk))
                for (l, e), raw in zip(chunk, raws):
                    slot = self.free_vram.pop()
                    self._load_expert_into_vram(l, e, raw, slot)
            torch.cuda.synchronize()
            self.vram_locked = True
            print(f"[hybrid] preloaded {n_vram} hot experts into VRAM in {time.perf_counter()-t0:.1f}s "
                  f"(cal mass {wsum.reshape(-1)[order[:n_vram]].sum()/wsum.sum()*100:.1f}%)", flush=True)

        if n_ram > 0:
            t1 = time.perf_counter()
            r_pairs = pairs[n_vram:n_vram + n_ram]
            for i0 in range(0, len(r_pairs), 64):
                chunk = r_pairs[i0:i0 + 64]
                raws = list(self.io_pool.map(lambda p: self._read_expert_raw(p[0], p[1]), chunk))
                for (l, e), raw in zip(chunk, raws):
                    self._admit_ram((l, e), self._pack_expert_cpu(raw))
            print(f"[hybrid] preloaded {n_ram} warm experts into CPU RAM in {time.perf_counter()-t1:.1f}s "
                  f"(combined VRAM+RAM cal mass {wsum.reshape(-1)[order[:n_vram+n_ram]].sum()/wsum.sum()*100:.1f}%)",
                  flush=True)
        # Reset counters after preload so decode stats reflect inference only
        self.disk_bytes = 0
        self.h2d_bytes = 0

    def _admit_ram(self, key, packed):
        if key in self.ram_cache:
            self.ram_cache.move_to_end(key)
            return packed
        # Desktop-safety watchdog: never let RAM arena push host below min_free_ram_gb (default 8 GiB)
        min_free = float(os.environ.get('DSV_MIN_FREE_RAM_GB', '8.0'))
        if (len(self.ram_cache) & 15) == 0 and _mem_available_gb() < min_free:
            # Trim 25% of oldest cached experts immediately to stay out of zram swap
            target = max(16, int(len(self.ram_cache) * 0.75))
            while len(self.ram_cache) > target:
                self.ram_cache.popitem(last=False)
            self.ram_capacity = min(self.ram_capacity, max(16, len(self.ram_cache)))
        while len(self.ram_cache) >= self.ram_capacity:
            self.ram_cache.popitem(last=False)
        self.ram_cache[key] = packed
        return packed

    def ensure_cpu_experts(self, layer, eids):
        """Ensure every eid in `eids` is in self.ram_cache (reads NVMe misses in parallel and packs on CPU)."""
        uniq = list(dict.fromkeys(eids))
        out = {}
        missing = []
        for e in uniq:
            key = (layer, e)
            val = self.ram_cache.get(key)
            if val is not None:
                self.ram_cache.move_to_end(key)
                out[e] = val
            else:
                missing.append(e)
        self.ram_hits += len(out)
        self.ram_misses += len(missing)
        if missing:
            t0 = time.perf_counter()
            raws = list(self.io_pool.map(lambda e: self._read_expert_raw(layer, e), missing))
            self.disk_reads += len(missing) * 3
            t1 = time.perf_counter()
            self.t_nvme_s += (t1 - t0)
            for e, raw in zip(missing, raws):
                packed = self._pack_expert_cpu(raw)
                self._admit_ram((layer, e), packed)
                out[e] = packed
            self.t_pack_s += (time.perf_counter() - t1)
        return out

    def run_cpu_batch(self, layer, cpu_eids, cpu_tids, cpu_weights, Xi_cpu, Xsc_cpu,
                      signs1_cpu, signs2_cpu, T_all, swiglu_limit):
        """Fetch/pack missing CPU experts and execute full SwiGLU w1/w3/w2 on CPU AVX2."""
        # Group slots by unique expert eid (CSR layout so each expert weight is read ONCE across tokens!)
        by_eid = {}
        for e, t, w in zip(cpu_eids, cpu_tids, cpu_weights):
            by_eid.setdefault(e, []).append((t, w))
        uniq_eids = list(by_eid.keys())
        packed_map = self.ensure_cpu_experts(layer, uniq_eids)

        n_exp = len(uniq_eids)
        n_slots = len(cpu_eids)
        self._ensure_scratch(n_slots)

        w1_ptrs = (ctypes.c_void_p * n_exp)()
        w3_ptrs = (ctypes.c_void_p * n_exp)()
        w2_ptrs = (ctypes.c_void_p * n_exp)()
        exp_off = np.empty(n_exp + 1, dtype=np.int32)
        tok_idx = np.empty(n_slots, dtype=np.int32)
        w_slot = np.empty(n_slots, dtype=np.float32)

        cur = 0
        for i, e in enumerate(uniq_eids):
            w1, w3, w2 = packed_map[e]
            w1_ptrs[i] = w1.data_ptr()
            w3_ptrs[i] = w3.data_ptr()
            w2_ptrs[i] = w2.data_ptr()
            exp_off[i] = cur
            for t, w in by_eid[e]:
                tok_idx[cur] = t
                w_slot[cur] = w
                cur += 1
        exp_off[n_exp] = cur

        y_acc = torch.zeros((T_all, 5120), dtype=torch.float32)
        t0 = time.perf_counter()
        self.cpu_lib.stc2_cpu_run_experts_batch(
            w1_ptrs, w3_ptrs, w2_ptrs,
            exp_off.ctypes.data, tok_idx.ctypes.data, w_slot.ctypes.data,
            Xi_cpu.data_ptr(), Xsc_cpu.data_ptr(),
            signs1_cpu.data_ptr(), signs2_cpu.data_ptr() if signs2_cpu is not None else 0,
            self._gate_buf.data_ptr(), self._up_buf.data_ptr(),
            self._mid_i8.data_ptr(), self._mid_sc.data_ptr(),
            self._slot_out.data_ptr(), y_acc.data_ptr(),
            n_exp, n_slots, T_all, 5120, 2304, float(swiglu_limit))
        self.t_cpu_gemm_s += (time.perf_counter() - t0)
        return y_acc

    def reset_stats(self):
        self.hits = self.misses = self.ram_hits = self.ram_misses = 0
        self.disk_reads = self.disk_bytes = self.h2d_bytes = 0
        self.t_nvme_s = self.t_pack_s = self.t_cpu_gemm_s = 0.0

    def stats(self):
        return {
            'vram_capacity': self.capacity,
            'vram_used': len(self.vram_map),
            'ram_capacity': self.ram_capacity,
            'ram_used': len(self.ram_cache),
            'vram_hits': self.hits,
            'vram_misses': self.misses,
            'ram_hits': self.ram_hits,
            'ram_misses': self.ram_misses,
            'disk_reads': self.disk_reads,
            'disk_bytes': self.disk_bytes,
            'h2d_bytes': self.h2d_bytes,
            't_nvme_s': round(self.t_nvme_s, 4),
            't_pack_s': round(self.t_pack_s, 4),
            't_cpu_gemm_s': round(self.t_cpu_gemm_s, 4),
        }


class HybridSWARMoE(nn.Module):
    """Overlapped GPU VRAM-expert + GPU shared_expert + CPU AVX2 RAM/NVMe-expert MoE block."""

    def __init__(self, orig_ffn, arena: HybridExpertArena, layer_id, swiglu_limit, signs_gpu):
        super().__init__()
        self.gate = orig_ffn.gate
        self.shared_experts = orig_ffn.shared_experts
        self.dim = orig_ffn.dim
        self.n_routed_experts = orig_ffn.n_routed_experts
        self.arena = arena
        self.layer_id = layer_id
        self.swiglu_limit = swiglu_limit
        self.signs_gpu = signs_gpu
        self.signs1_cpu = signs_gpu[0].float().cpu().contiguous()
        self.signs2_cpu = signs_gpu[1].float().cpu().contiguous() if len(signs_gpu) > 1 else None

    def forward(self, x, image_mask=None):
        shape = x.size()
        x2 = x.view(-1, self.dim)
        T = x2.shape[0]
        weights, indices = self.gate(x2, None if image_mask is None else image_mask.flatten())
        S = indices.shape[1]

        idx_cpu = indices.cpu().tolist()
        w_cpu = weights.float().cpu().tolist()

        gpu_slots = []
        gpu_tids = []
        gpu_w = []
        cpu_eids = []
        cpu_tids = []
        cpu_w = []

        vmap = self.arena.vram_map
        lid = self.layer_id
        # Lazy VRAM fill if not preloaded yet
        if not self.arena.vram_locked and self.arena.free_vram:
            uniq_new = [e for row in idx_cpu for e in row if (lid, e) not in vmap]
            uniq_new = list(dict.fromkeys(uniq_new))[:len(self.arena.free_vram)]
            if uniq_new:
                raws = list(self.arena.io_pool.map(lambda e: self.arena._read_expert_raw(lid, e), uniq_new))
                for e, raw in zip(uniq_new, raws):
                    slot = self.arena.free_vram.pop()
                    self.arena._load_expert_into_vram(lid, e, raw, slot)
                if not self.arena.free_vram:
                    self.arena.vram_locked = True

        for t in range(T):
            row_e = idx_cpu[t]
            row_w = w_cpu[t]
            for s in range(S):
                e = row_e[s]
                wt = row_w[s]
                slot = vmap.get((lid, e))
                if slot is not None:
                    self.arena.hits += 1
                    gpu_slots.append(slot)
                    gpu_tids.append(t)
                    gpu_w.append(wt)
                else:
                    self.arena.misses += 1
                    cpu_eids.append(e)
                    cpu_tids.append(t)
                    cpu_w.append(wt)

        # 1. Kick off CPU RAM/NVMe experts asynchronously BEFORE launching GPU VRAM + shared experts!
        cpu_fut = None
        if cpu_eids:
            X_i8, XSC = rotate128_quantize_int8(x2, self.signs_gpu, planes=False)
            Xi_cpu = X_i8.cpu().contiguous()
            Xsc_cpu = XSC.cpu().contiguous()
            cpu_fut = self.arena.cpu_exec.submit(
                self.arena.run_cpu_batch,
                lid, cpu_eids, cpu_tids, cpu_w, Xi_cpu, Xsc_cpu,
                self.signs1_cpu, self.signs2_cpu, T, self.swiglu_limit,
            )

        # 2. Run GPU shared_experts + GPU VRAM routed experts concurrently while CPU works!
        y = self.shared_experts(x2).float()
        if gpu_slots:
            eid_slots = torch.tensor(gpu_slots, dtype=torch.int32, device=x.device)
            t_idx = torch.tensor(gpu_tids, dtype=torch.long, device=x.device)
            w_t = torch.tensor(gpu_w, dtype=torch.float32, device=x.device)
            x_sub = x2[t_idx]
            A, U, H, OFF = self.arena.gu_arena
            gu = bitplane.linear(x_sub, self.signs_gpu, A, U, H, OFF, eid_slots, (4608, 5120), expand=1)
            gate, up = gu.chunk(2, dim=-1)
            if self.swiglu_limit > 0:
                up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
                gate = torch.clamp(gate, max=self.swiglu_limit)
            up = up * w_t.unsqueeze(1)
            A, U, H, OFF = self.arena.dn_arena
            d = bitplane.linear_silu(gate, up, self.signs_gpu, A, U, H, OFF, eid_slots, (5120, 2304))
            y.index_add_(0, t_idx, d)

        # 3. Join CPU output (~20 KB/token) and accumulate
        if cpu_fut is not None:
            y_cpu = cpu_fut.result()
            y += y_cpu.to(x.device, non_blocking=True)

        return y.type_as(x).view(shape)

"""Engram (PLE) n-gram embedding tables: streamed, resident, and tiered hot-set."""
import concurrent.futures
import os
import time

import numpy as np
import torch

from stcquant.auto_compress import _decode_stc2_block_vectorized
from stcquant.conformal import apply_inverse_transform
from stcquant.triton_kernels import stc2_decode_blocks
from . import state as _st

class StreamedNGramEmbedding(torch.nn.Module):
    """PLE ngram embedding streamed from STC2 shard pieces by pread."""

    def __init__(self, pieces, device):
        super().__init__()
        self.pieces = pieces  # list of (rows, fd, m_base, sc_base, s0_base) in vocab order
        self.starts = []
        acc = 0
        for rows, *_ in pieces:
            self.starts.append(acc)
            acc += rows
        self.total_rows = acc
        self.device = device
        self.fds = {}
        # NGramEmbedding.forward probes ngram_embedding.weight.device for its execution device.
        self.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)

    def _fd(self, path):
        if path not in self.fds:
            self.fds[path] = os.open(path, os.O_RDONLY)
        return self.fds[path]

    @torch.no_grad()
    def forward(self, ids):
        shape = ids.shape
        flat = ids.reshape(-1).cpu()
        uniq, inv = torch.unique(flat, return_inverse=True)
        u = uniq.numel()
        m_np = np.empty((u, 8), dtype=np.int32)
        sc_np = np.empty((u,), dtype=np.float16)
        s0_np = np.empty((u,), dtype=np.uint8)
        starts = np.array(self.starts)
        for j, gid in enumerate(uniq.tolist()):
            p = int(np.searchsorted(starts, gid, side='right') - 1)
            rows, path, m_base, sc_base, s0_base = self.pieces[p]
            r = gid - self.starts[p]
            fd = self._fd(path)
            m_np[j] = np.frombuffer(os.pread(fd, 32, m_base + r * 32), dtype=np.int32)
            sc_np[j] = np.frombuffer(os.pread(fd, 2, sc_base + r * 2), dtype=np.float16)[0]
            s0_np[j] = np.frombuffer(os.pread(fd, 1, s0_base + r * 1), dtype=np.uint8)[0]
        words_t = torch.from_numpy(m_np).to(self.device)
        sc_t = torch.from_numpy(sc_np).to(self.device)
        s0_t = torch.from_numpy(s0_np).to(self.device)
        dec = stc2_decode_blocks(words_t, sc_t, s0_t)
        if dec is None:
            dec = _decode_stc2_block_vectorized(_st.CODEC128, words_t.t().contiguous(), sc_t, s0_t)
        rows = apply_inverse_transform(dec, _st.SIGNS).to(torch.bfloat16)
        return rows[inv.to(self.device)].reshape(*shape, rows.shape[-1])


class ResidentNGramEmbedding(torch.nn.Module):
    """PLE ngram embedding with codes resident in pinned host memory (zero-copy mapped).

    Pieces are concatenated in vocab order into pinned arenas at load; lookup runs the
    fused engram kernel (trellis decode + inverse RHT in-register) with no host sync,
    making the module CUDA-graph capturable."""

    def __init__(self, pieces, device):
        # Direct construction is not used; see build_resident_engram.
        super().__init__()
        self.device = device
        self.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)

    @torch.no_grad()
    def forward(self, ids):
        shape = ids.shape
        flat = ids.reshape(-1)
        out = torch.empty((flat.numel(), 128), dtype=torch.bfloat16, device=self.device)
        _st.LIBE.launch_engram_lookup(
            self.M.data_ptr(), self.SC.data_ptr(), self.S0.data_ptr(),
            _st.ENG_HS.data_ptr(), _st.ENG_HT.data_ptr(), _st.ENG_MAGS.data_ptr(),
            _st.SIGNS[0].data_ptr(), _st.SIGNS[1].data_ptr(), flat.data_ptr(), out.data_ptr(),
            flat.numel(), torch.cuda.current_stream().cuda_stream)
        return out.view(*shape, 128)


def build_resident_engram(layer_idx, index, entry_fn, device):
    """Build ResidentNGramEmbedding for one PLE layer from shard pieces."""
    import re as _re
    from safetensors.torch import safe_open
    piece_re = _re.compile(r'^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight\.stc2_m$')
    pieces = []
    for name, fp in index.items():
        mm = piece_re.search(name)
        if mm and int(mm.group(1)) == layer_idx:
            base = name[:-len('.stc2_m')]
            with safe_open(fp, framework='pt', device='cpu') as f:
                rows = int(f.get_tensor(base + '.shape').tolist()[0])
            pieces.append((int(mm.group(2)), fp, name, base, rows))
    pieces.sort()
    total = sum(p[4] for p in pieces)
    emb = ResidentNGramEmbedding.__new__(ResidentNGramEmbedding)
    torch.nn.Module.__init__(emb)
    emb.device = device
    emb.M = torch.empty((total, 8), dtype=torch.int32, pin_memory=True)
    emb.SC = torch.empty((total,), dtype=torch.float16, pin_memory=True)
    emb.S0 = torch.empty((total,), dtype=torch.uint8, pin_memory=True)
    emb.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)
    off = 0
    for _, fp, name, base, rows in pieces:
        with safe_open(fp, framework='pt', device='cpu') as f:
            emb.M[off:off + rows] = f.get_tensor(name).reshape(rows, 8)
            emb.SC[off:off + rows] = f.get_tensor(base + '.stc2_scale').reshape(rows)
            emb.S0[off:off + rows] = f.get_tensor(base + '.stc2_s0').reshape(rows)
        off += rows
    return emb


class TieredNGramEmbedding(torch.nn.Module):
    """PLE ngram embedding with only hot rows in pinned host memory.

    Arena = hot rows (sorted ids, slot = rank) + staging rows. Each call maps row ids to
    slots: hits by binary search, misses read from the checkpoint shard (32-byte code row
    by pread) with scale and start state from host RAM, into staging. The lookup kernel
    is unchanged and reads the same bytes as the resident table, so outputs are
    bit-identical. Eager calls resolve ids synchronously. Under CUDA-graph capture the
    kernel reads a fixed pinned slot buffer that prepare_decode() fills before each replay
    from the host-side n-gram hash (same arithmetic as Qwen4MoeTextNGramEmbedding)."""

    STAGE = 16 * 4096

    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, ids):
        shape = ids.shape
        flat = ids.reshape(-1)
        n = flat.numel()
        out = torch.empty((n, 128), dtype=torch.bfloat16, device=self.device)
        stream = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            if n > self.STAGE:
                raise RuntimeError('tiered engram: capture batch exceeds staging')
            self._launch(self.slot_buf, out, n, stream)
            return out.view(*shape, 128)
        host = flat.cpu().numpy()
        for a in range(0, n, self.STAGE):
            b = min(n, a + self.STAGE)
            self._resolve(host[a:b])
            self._launch(self.slot_buf, out[a:b], b - a, stream)
            stream.synchronize()          # staging is reused by the next chunk
        return out.view(*shape, 128)

    def _launch(self, slots, out, n, stream):
        _st.LIBE.launch_engram_lookup(
            self.M.data_ptr(), self.SC.data_ptr(), self.S0.data_ptr(),
            _st.ENG_HS.data_ptr(), _st.ENG_HT.data_ptr(), _st.ENG_MAGS.data_ptr(),
            _st.SIGNS[0].data_ptr(), _st.SIGNS[1].data_ptr(), slots.data_ptr(), out.data_ptr(),
            n, stream.cuda_stream)

    def _resolve(self, ids):
        """Fill slot_buf[:len(ids)] and staging for one batch of row ids."""
        H = self.hot.size
        pos = np.searchsorted(self.hot, ids)
        hit = (pos < H) & (self.hot[np.minimum(pos, H - 1)] == ids)
        slots = np.where(hit, pos, 0).astype(np.int64)
        miss = np.nonzero(~hit)[0]
        if miss.size:
            uniq, inv = np.unique(ids[miss], return_inverse=True)
            stage = H + np.arange(uniq.size)
            self._fetch(uniq, stage)
            slots[miss] = stage[inv]
            self.n_miss += int(uniq.size)
        self.n_lookup += ids.size
        self.slot_np[:ids.size] = slots

    def _fetch(self, rows, slots):
        piece = np.searchsorted(self.piece_start, rows, side='right') - 1
        def one(j):
            r, p = int(rows[j]), int(piece[j])
            fd, off = self.piece_fd[p], self.piece_m_off[p] + (r - int(self.piece_start[p])) * 32
            self.M_np[int(slots[j])] = np.frombuffer(os.pread(fd, 32, off), dtype=np.int32)
        if rows.size > 2:
            list(self.pool.map(one, range(rows.size)))
        else:
            for j in range(rows.size):
                one(j)
        self.SC_np[slots] = self.sc_all[rows]
        self.S0_np[slots] = self.s0_all[rows]

    def host_ids(self, window):
        """Row ids of the last position of a 3-token window, as the module's forward."""
        w = np.asarray(window, dtype=np.int64)
        eos = self.eos
        prev_eos = max([k for k in range(2) if w[k] == eos], default=-1)
        pis = 2 - (prev_eos + 1)
        t = [w[2 - s] if pis >= s else eos for s in range(3)]
        out = []
        for order in (2, 3):
            mixed = t[0] * self.mult[0]
            for s in range(1, order):
                mixed = np.bitwise_xor(mixed, t[s] * self.mult[s])
            a = (order - 2) * self.heads_per_ngram
            sz = self.sizes[a:a + self.heads_per_ngram]
            out.append(np.remainder(mixed, sz) + self.offsets[a:a + self.heads_per_ngram])
        return np.concatenate(out)

    def init_ctx(self, cache):
        self.ctx = [int(x) for x in cache.get_conv_state(self.layer_idx, state_idx=2).reshape(-1)[-2:].tolist()]

    def prepare_decode(self, token):
        ids = self.host_ids(self.ctx + [int(token)])
        self.ctx = [self.ctx[1], int(token)]
        self._resolve(ids)


def build_tiered_engram(layer_idx, index, device, ngram_mod, hot_path):
    import re as _re
    from concurrent.futures import ThreadPoolExecutor
    from safetensors.torch import safe_open
    piece_re = _re.compile(r'^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight\.stc2_m$')
    pieces = []
    for name, fp in index.items():
        mm = piece_re.search(name)
        if mm and int(mm.group(1)) == layer_idx:
            pieces.append((int(mm.group(2)), fp, name))
    pieces.sort()
    emb = TieredNGramEmbedding()
    emb.device = device
    emb.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)
    starts, fds, moffs, scs, s0s, acc = [], [], [], [], [], 0
    for _, fp, name in pieces:
        with open(fp, 'rb') as fh:
            hn = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(hn))
        base = name[:-len('.stc2_m')]
        rows = int(hdr[name]['shape'][0])
        starts.append(acc)
        fds.append(os.open(fp, os.O_RDONLY))
        moffs.append(8 + hn + hdr[name]['data_offsets'][0])
        with safe_open(fp, framework='pt', device='cpu') as f:
            scs.append(f.get_tensor(base + '.stc2_scale').reshape(rows).numpy().copy())
            s0s.append(f.get_tensor(base + '.stc2_s0').reshape(rows).numpy().copy())
        acc += rows
    emb.piece_start = np.asarray(starts, dtype=np.int64)
    emb.piece_fd, emb.piece_m_off = fds, moffs
    emb.sc_all, emb.s0_all = np.concatenate(scs), np.concatenate(s0s)
    hot = np.load(hot_path).astype(np.int64)
    emb.hot = hot[hot < acc]
    H, S = emb.hot.size, TieredNGramEmbedding.STAGE
    emb.M = torch.empty((H + S, 8), dtype=torch.int32, pin_memory=True)
    emb.SC = torch.empty((H + S,), dtype=torch.float16, pin_memory=True)
    emb.S0 = torch.empty((H + S,), dtype=torch.uint8, pin_memory=True)
    emb.slot_buf = torch.zeros((S,), dtype=torch.int64, pin_memory=True)
    emb.M_np, emb.SC_np, emb.S0_np = emb.M.numpy(), emb.SC.numpy(), emb.S0.numpy()
    emb.slot_np = emb.slot_buf.numpy()
    emb.pool = ThreadPoolExecutor(8)
    # Hot rows: sequential pass per piece over the sorted ids.
    piece = np.searchsorted(emb.piece_start, emb.hot, side='right') - 1
    for p, (_, fp, name) in enumerate(pieces):
        sel = np.nonzero(piece == p)[0]
        if sel.size == 0:
            continue
        with safe_open(fp, framework='pt', device='cpu') as f:
            mrows = f.get_tensor(name).reshape(-1, 8).numpy()
            emb.M_np[sel] = mrows[emb.hot[sel] - starts[p]]
        del mrows
    emb.SC_np[:H] = emb.sc_all[emb.hot]
    emb.S0_np[:H] = emb.s0_all[emb.hot]
    # The gather pass paged every code row into the page cache; drop it so misses are
    # real SSD reads and the cold rows do not occupy RAM.
    for fd in fds:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    emb.n_lookup = emb.n_miss = 0
    emb.layer_idx = ngram_mod.layer_idx
    emb.eos = int(ngram_mod.eos_token_id)
    emb.mult = ngram_mod.layer_multipliers.cpu().numpy().astype(np.int64)
    emb.sizes = ngram_mod.ngram_heads_vocab_sizes.cpu().numpy().astype(np.int64)
    emb.offsets = ngram_mod.ngram_heads_offsets.cpu().numpy().astype(np.int64)
    emb.heads_per_ngram = int(ngram_mod.heads_per_ngram)
    pinned = emb.M.numel() * 4 + emb.SC.numel() * 2 + emb.S0.numel() + emb.slot_buf.numel() * 8
    print(f"[load] tiered engram: {H} hot of {acc} rows, pinned {pinned / 1e9:.2f} GB, "
          f"host scale/state {(emb.sc_all.nbytes + emb.s0_all.nbytes) / 1e9:.2f} GB", flush=True)
    return emb



class ResidentF2BPNGramEmbedding(torch.nn.Module):
    """PLE ngram embedding with F2BP(nu=6, D_c=128) codes resident in pinned host memory.
    Lookup runs f2bp_engram_lookup_kernel (zero lookup tables, zero S0, CUDA-graph safe)."""

    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, ids):
        from stcquant import f2bp_bitplane as _fb
        return _fb.engram_lookup(self.A, self.C, self.S, ids, self.device)


def build_resident_f2bp_engram(layer_idx, index, device):
    """Build ResidentF2BPNGramEmbedding for one PLE layer with parallel shard reads."""
    import re as _re
    from safetensors.torch import safe_open
    piece_re = _re.compile(
        r'^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight\.f2bp_a$'
    )
    pieces = []
    for name, fp in index.items():
        mm = piece_re.search(name)
        if mm and int(mm.group(1)) == layer_idx:
            base = name[:-len('.f2bp_a')]
            with safe_open(fp, framework='pt', device='cpu') as f:
                rows = int(f.get_tensor(base + '.shape').tolist()[0])
            pieces.append((int(mm.group(2)), fp, name, base, rows))
    pieces.sort()
    total = sum(p[4] for p in pieces)
    emb = ResidentF2BPNGramEmbedding()
    emb.device = device
    emb.A = torch.empty((total, 4), dtype=torch.int32, pin_memory=True)
    emb.C = torch.empty((total, 4), dtype=torch.int32, pin_memory=True)
    emb.S = torch.empty((total,), dtype=torch.float16, pin_memory=True)
    emb.weight = torch.nn.Parameter(torch.empty(0, device=device), requires_grad=False)

    offsets = []
    off = 0
    for pinfo in pieces:
        offsets.append((off, pinfo))
        off += pinfo[4]

    def _load_piece(item):
        row_off, (_, fp, name, base, rows) = item
        with safe_open(fp, framework='pt', device='cpu') as f:
            emb.A[row_off:row_off + rows] = f.get_tensor(name).reshape(rows, 4)
            emb.C[row_off:row_off + rows] = f.get_tensor(base + '.f2bp_c').reshape(rows, 4)
            emb.S[row_off:row_off + rows] = f.get_tensor(base + '.f2bp_scale').reshape(rows)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_load_piece, offsets))
    # Alias M for loader logging compatibility
    emb.M = emb.A
    return emb

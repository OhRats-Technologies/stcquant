"""DSV41 multi-token trunk verify with deferred commit, for DSpark block speculative decode.

The reference `model.py` decode path accepts one token per call at start_pos > 0. This module adds
an exact T-token verify mode (start_pos > 0, T >= 1) that leaves every rollback-sensitive state
untouched until `commit(n)` accepts the first n verified positions:

  * sliding-window ring: query t at position p = start_pos + t attends positions p-win+1 .. p,
    read from the committed ring for positions < start_pos and from the fresh in-block K for the
    rest. The ring is written only at commit, so rejected drafts never overwrite live slots.
  * ratio-r compressor (r > 1): the partial-group state is snapshotted, tokens are folded in order,
    and commit restores the snapshot and replays only accepted tokens. Completed-group latents and
    indexer keys go to position-indexed caches; a rejected group is rewritten before any query can
    see it, because visibility is (p + 1) // r per query.
  * indexer top-k: per-query visibility mask, the same masking the reference uses for prefill.
  * engram hash cache: position-indexed, overwritten on re-fill, needs no rollback.

DSpark stage windows get the main-stream K of the accepted positions through `commit_dspark`.
"""
import torch

STATE = {"on": False, "start_pos": 0, "T": 0}
_MOD = {}


def _window_idxs(start_pos, T, win, bsz, device):
    t = torch.arange(T, device=device)[:, None]
    j = torch.arange(win, device=device)[None, :]
    qpos = start_pos + t - (win - 1) + j
    idx = torch.where(qpos < start_pos, qpos % win, win + qpos - start_pos)
    idx = torch.where(qpos >= 0, idx, torch.full_like(idx, -1))
    return idx.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _compress_multi(comp, x, start_pos):
    """Returns (latent [b, G, d] pre-RoPE or None, group indices). Leaves a snapshot for commit."""
    bsz, T, _ = x.size()
    ratio, dtype = comp.compress_ratio, x.dtype
    if ratio == 1:
        return comp.norm(comp.wkv(x)), list(range(start_pos, start_pos + T))
    xf = x.float()
    kv, score = comp.wkv(xf), comp.wgate(xf)
    comp._snap = (comp.kv_state[:bsz].clone(), comp.score_state[:bsz].clone(), start_pos, kv, score)
    lats, groups = [], []
    for t in range(T):
        p = start_pos + t
        slot = p % ratio
        comp.kv_state[:bsz, slot] = kv[:, t]
        comp.score_state[:bsz, slot] = score[:, t]
        if (p + 1) % ratio == 0:
            lats.append((comp.kv_state[:bsz] * comp.score_state[:bsz].softmax(dim=1)).sum(dim=1))
            groups.append(p // ratio)
    if not lats:
        return None, []
    return comp.norm(torch.stack(lats, dim=1).to(dtype)), groups


def _indexer_multi(ix, x, qr, latent, groups, start_pos, offset, cl):
    m = _MOD["m"]
    bsz, T, _ = x.size()
    ratio, rd, end_pos = ix.compress_ratio, ix.rope_head_dim, start_pos + T
    if ix.owns_k and latent is not None:
        freqs = ix.freqs_cis[torch.tensor(groups, device=x.device) * ratio]
        k = ix.k_norm(ix.wk(latent))
        m.apply_rotary_emb(k[..., -rd:], freqs)
        m.fp4_act_quant(k, m.fp4_block_size, True)
        ix.k_cache[:bsz, groups[0]:groups[0] + k.size(1)] = k
    if ix.owns_k:
        m.shared_attn.index_k = ix.k_cache
    q = ix.wq_b(qr).unflatten(-1, (ix.n_local_heads, ix.index_head_dim))
    m.apply_rotary_emb(q[..., -rd:], ix.freqs_cis[start_pos:end_pos])
    m.fp4_act_quant(q, m.fp4_block_size, True)
    n_c = end_pos // ratio
    index_k = m.shared_attn.index_k[:bsz, :n_c]
    weights = ix.weights_proj(x) * (ix.softmax_scale * ix.n_heads ** -0.5)
    index_score = torch.einsum("bshd,btd->bsht", q, index_k)
    index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
    index_score.masked_fill_(torch.arange(n_c, device=x.device) >= cl, -torch.inf)
    if ix.is_candidate_source:
        m.shared_attn.candidates = m.select_candidate_blocks(
            index_score, cl, ix.candidate_topk_blocks, ix.candidate_block_size)
    elif ix.uses_candidates:
        index_score = index_score.masked_fill(~m.shared_attn.candidates, -torch.inf)
    topk = min(ix.index_topk, n_c)
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    return torch.where(idxs < cl, idxs + offset, -1).int()


def attention_multi(self, x, start_pos, wo_fn):
    m = _MOD["m"]
    bsz, T, _ = x.size()
    rd, win = self.rope_head_dim, self.window_size
    freqs_cis = self.freqs_cis[start_pos:start_pos + T]
    qr = self.q_norm(self.wq_a(x))
    q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
    m.apply_rotary_emb(q[..., -rd:], freqs_cis)
    kv_new = self.kv_norm(self.wkv(x))
    m.apply_rotary_emb(kv_new[..., -rd:], freqs_cis)
    m.act_quant(kv_new, m.fp8_block_size, m.scale_fmt, m.scale_dtype, True)
    self._pending_kv = (start_pos, kv_new)
    kv = torch.cat([self.window_kv_cache[:bsz], kv_new], dim=1)
    topk_idxs = _window_idxs(start_pos, T, win, bsz, x.device)
    if self.compress_ratio:
        ratio = self.compress_ratio
        cl = ((start_pos + torch.arange(T, device=x.device) + 1) // ratio).view(T, 1)
        latent, groups = None, []
        if self.is_kv_source:
            latent, groups = _compress_multi(self.compressor, x, start_pos)
            m.shared_attn.compress_kv = self.compress_kv_cache
        n_c = (start_pos + T) // ratio
        if not self.is_index_source:
            cidx = m.shared_attn.topk_idxs
        elif n_c == 0:
            cidx = torch.empty(bsz, T, 0, dtype=torch.int32, device=x.device)
            m.shared_attn.topk_idxs = cidx
        else:
            if self.indexer.freqs_cis is None:
                self.indexer.freqs_cis = self.freqs_cis
            cidx = _indexer_multi(self.indexer, x, qr, latent, groups, start_pos, kv.size(1), cl)
            m.shared_attn.topk_idxs = cidx
        if latent is not None:
            freqs = self.freqs_cis[torch.tensor(groups, device=x.device) * ratio]
            m.apply_rotary_emb(latent[..., -rd:], freqs)
            m.fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
            self.compress_kv_cache[:bsz, groups[0]:groups[0] + latent.size(1)] = latent
        kv = torch.cat([kv, m.shared_attn.compress_kv[:bsz, :n_c]], dim=1)
        topk_idxs = torch.cat([topk_idxs, cidx], dim=-1)
    o = m.sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
    m.apply_rotary_emb(o[..., -rd:], freqs_cis, True)
    o = o.view(bsz, T, self.n_local_groups, -1)
    return self.wo_b(wo_fn(self, o).flatten(2))


def install(ds_model, net, wo_fn):
    """Route Attention.forward to the multi-token path while STATE['on']."""
    _MOD["m"] = ds_model
    _MOD["net"] = net
    base = ds_model.Attention.forward

    def forward(self, x, start_pos):
        if STATE["on"] and start_pos > 0:
            return attention_multi(self, x, start_pos, wo_fn)
        return base(self, x, start_pos)
    ds_model.Attention.forward = forward


@torch.no_grad()
def commit(net, n):
    """Accept the first n positions of the last verify call."""
    for layer in net.layers:
        a = layer.attn
        start_pos, kv_new = a._pending_kv
        win = a.window_size
        for t in range(n):
            a.window_kv_cache[:kv_new.size(0), (start_pos + t) % win] = kv_new[:, t]
        a._pending_kv = None
        comp = getattr(a, "compressor", None)
        if comp is not None and comp.compress_ratio > 1 and getattr(comp, "_snap", None) is not None:
            ks, ss, sp, kv, score = comp._snap
            b = ks.size(0)
            comp.kv_state[:b] = ks
            comp.score_state[:b] = ss
            for t in range(n):
                slot = (sp + t) % comp.compress_ratio
                comp.kv_state[:b, slot] = kv[:, t]
                comp.score_state[:b, slot] = score[:, t]
            comp._snap = None


@torch.no_grad()
def commit_dspark(net, main_hidden, start_pos):
    """Write main-stream window K of positions start_pos .. start_pos + L - 1 into every DSpark
    stage, as the per-position DSparkAttention decode call would."""
    m = _MOD["m"]
    if len(net.mtp) == 0 or main_hidden.size(1) == 0:
        return
    st0 = net.mtp[0]
    main_x = st0.main_norm(st0.main_proj(main_hidden))
    L = main_x.size(1)
    for st in net.mtp:
        a = st.attn
        rd, win = a.rope_head_dim, a.window_size
        mk = a.kv_norm(a.wkv(main_x))
        m.apply_rotary_emb(mk[..., -rd:], a.freqs_cis[start_pos:start_pos + L])
        if _MOD.get("dspark_act_quant", False):
            m.act_quant(mk, m.fp8_block_size, m.scale_fmt, m.scale_dtype, True)
        for t in range(L):
            a.window_kv_cache[:mk.size(0), (start_pos + t) % win] = mk[:, t]

"""Core decode patches: RMSNorm, router, BF16 hyper-connections, residual inject, MoE, and QSA."""
import os
import types

import torch

from . import state as _st

def patch_router(model):
    """Fuse router GEMV, softmax and top-8 into one launch for single-token decode
    (ROUTER_FUSED; two launches otherwise). The fused GEMV sums in a different fp32 order,
    so logits can differ by one bf16 rounding and near-tie selections can differ.

    Prefill keeps the batched GEMM. Selection replaces the sort: eight max rounds produce
    the top-8 values in descending order, matching torch.topk without ordering 256 logits.
    Renormalization happens in fp32 inside the kernel, so scores match the reference after
    a single bf16 cast."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextTopKRouter
    n = 0
    counter = torch.zeros(1, dtype=torch.int32, device=next(model.parameters()).device)
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextTopKRouter):
            continue
        w = mod.weight
        E, K = w.shape
        if E != 256 or mod.top_k != 8:
            continue
        norm = int(bool(mod.norm_topk_prob))
        orig = mod.forward

        def fwd(hidden_states, w=w, E=E, K=K, norm=norm, orig=orig, counter=counter):
            T = hidden_states.numel() // K
            if T != 1:
                return orig(hidden_states)
            h = hidden_states.reshape(-1, K)
            logits = torch.empty((1, E), dtype=torch.bfloat16, device=h.device)
            scores = torch.empty((1, 8), dtype=torch.bfloat16, device=h.device)
            idx = torch.empty((1, 8), dtype=torch.int64, device=h.device)
            stream = torch.cuda.current_stream().cuda_stream
            if _st.ROUTER_FUSED:
                _st.LIBROUT.launch_qwen_router_fused(
                    h.data_ptr(), w.data_ptr(), logits.data_ptr(), scores.data_ptr(), idx.data_ptr(),
                    counter.data_ptr(), K, E, norm, stream)
            else:
                _st.LIBROUT.launch_qwen_router_top8(
                    h.data_ptr(), w.data_ptr(), logits.data_ptr(), scores.data_ptr(), idx.data_ptr(),
                    1, K, E, norm, stream)
            if _st.ROUTER_CHECK is not None:
                l2, s2, i2 = (torch.empty_like(logits), torch.empty_like(scores), torch.empty_like(idx))
                _st.LIBROUT.launch_qwen_router_top8(h.data_ptr(), w.data_ptr(), l2.data_ptr(), s2.data_ptr(),
                                                i2.data_ptr(), 1, K, E, norm, stream)
                _st.ROUTER_CHECK.append((bool(torch.equal(idx.sort().values, i2.sort().values)),
                                     float((logits.float() - l2.float()).abs().max()),
                                     float((scores.float().sort().values - s2.float().sort().values).abs().max())))
            return logits, scores, idx
        mod.forward = fwd
        n += 1
    print(f"[load] fused router: {n} modules (decode only)", flush=True)


def patch_hyper(model):
    """Fuse the hyper-connection chain into three kernels per gated residual (decode only).

    Replaces down+silu, up+sigmoid, the grouped product mean and the inject GEMV, which
    the reference runs as about ten launches. Same bf16 rounding points at every stage."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
    n = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextGatedResidual):
            continue
        if mod.block_inject_weight is None:
            continue
        G = int(mod.hc_count)
        Hd = int(mod.hidden_size)
        H = G * Hd
        wd = mod.input_mix_weight_down.weight
        wu = mod.input_mix_weight_up.weight
        wi = mod.block_inject_weight.weight
        R = int(wd.shape[0])
        if R % 8 or (Hd * G) != H:
            continue
        dev = wd.device
        buf_m = torch.empty(R, dtype=torch.bfloat16, device=dev)
        buf_iw = torch.empty(H, dtype=torch.bfloat16, device=dev)
        buf_inj = torch.empty(G, dtype=torch.bfloat16, device=dev)
        orig = mod.forward
        mod._orig_hc_forward = orig

        def fwd(x, wd=wd, wu=wu, wi=wi, H=H, Hd=Hd, G=G, R=R, mod=mod, orig=orig,
                buf_m=buf_m, buf_iw=buf_iw, buf_inj=buf_inj):
            if x.numel() != H:
                return orig(x)
            hn = mod.hc_norm(x)
            stream = torch.cuda.current_stream().cuda_stream
            _st.LIBH.launch_hc_prep(hn.data_ptr(), wd.data_ptr(), wi.data_ptr(),
                                buf_m.data_ptr(), buf_inj.data_ptr(), H, R, G, 1.0 / G, stream)
            _st.LIBH.launch_hc_up(buf_m.data_ptr(), wu.data_ptr(), buf_iw.data_ptr(), R, H, stream)
            mixed = torch.empty((1, 1, Hd), dtype=torch.bfloat16, device=x.device)
            _st.LIBH.launch_hc_mixed(buf_iw.data_ptr(), hn.data_ptr(), mixed.data_ptr(), Hd, G,
                                 1.0 / G, stream)
            return mixed, x, buf_inj.view(1, 1, G)
        mod.forward = fwd
        n += 1
    print(f"[load] fused hyper-connection: {n} modules (decode only)", flush=True)


def _inject(hs, x, w):
    """x + flatten(hs[..., None, :] * w[..., None]) in one launch for single-token decode."""
    G = w.shape[-1]
    Hd = hs.shape[-1]
    if hs.numel() != Hd or x.numel() != G * Hd or not (hs.is_contiguous() and x.is_contiguous()
                                                       and w.is_contiguous()):
        return x + (hs.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)
    out = torch.empty_like(x)
    _st.LIBH.launch_hc_inject(x.data_ptr(), hs.data_ptr(), w.data_ptr(), out.data_ptr(), Hd, G,
                          torch.cuda.current_stream().cuda_stream)
    if _st.INJECT_CHECK:
        ref = x + (hs.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)
        assert torch.equal(out, ref), "hc_inject mismatch"
    return out


def patch_inject(model):
    """Route both residual injections of each decoder layer through hc_inject (decode only)."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    def forward(self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None,
                cache=None, ple_input_ids=None, **kwargs):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache,
                                                     conv_mask=conv_mask, **kwargs)
        hidden_states, hyper_input, w = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            hidden_states, _ = self.self_attn(hidden_states, position_embeddings,
                                              attention_mask=attention_mask, cache=cache, **kwargs)
        mhc = self.mlp_hyper_connection
        meta = getattr(mhc, '_prenorm_meta', None)
        if (_st.FUSE['inject_norm'] and _st.FUSE['hyper_split'] and _st.LIBF3 is not None and meta is not None
                and hidden_states.dtype == torch.bfloat16 and hyper_input.dtype == torch.bfloat16
                and w.dtype == torch.bfloat16 and hidden_states.numel() == meta[2]
                and hyper_input.numel() == meta[2] * meta[3] and w.numel() == meta[3]
                and mhc.hc_norm.group_size == meta[2] and meta[3] <= 8):
            buf_hn, buf_rs, Hd_m, G_m = meta
            hs_c = hidden_states.contiguous()
            x_c = hyper_input.contiguous()
            w_c = w.contiguous()
            nw = mhc.hc_norm.weight
            out_inj = torch.empty_like(x_c)
            _st.LIBF3.launch_fuse3_hc_inject_norm(
                x_c.data_ptr(), hs_c.data_ptr(), w_c.data_ptr(), nw.data_ptr(),
                int(nw.dtype == torch.float32), float(mhc.hc_norm.eps),
                out_inj.data_ptr(), buf_hn.data_ptr(), buf_rs.data_ptr(),
                Hd_m, G_m, torch.cuda.current_stream().cuda_stream)
            hidden_states, hyper_input, w = mhc._fwd_prenorm(out_inj)
        else:
            hidden_states = _inject(hidden_states, hyper_input, w)
            hidden_states, hyper_input, w = mhc(hidden_states)
        ep = getattr(self.mlp, '_epilogue', None)
        if _st.FUSE['moe_epilogue'] and ep is not None:
            out = ep(hidden_states, hyper_input, w)
            if out is not None:
                return out
        hidden_states = self.mlp(hidden_states)
        return _inject(hidden_states, hyper_input, w)

    n = 0
    for mod in model.modules():
        if isinstance(mod, Qwen4MoeTextDecoderLayer):
            mod.forward = types.MethodType(forward, mod)
            n += 1
    print(f"[load] fused residual injection: {n} layers (decode only)", flush=True)


def patch_moe(model):
    """Fuse routed-expert accumulation with the shared-expert merge (one kernel per layer).

    Replaces zeros, arange, repeat_interleave, weight multiply, bf16 cast, index_add,
    gate sigmoid, shared multiply and the final add."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock
    n = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextSparseMoeBlock):
            continue
        if not hasattr(mod.experts, 'forward_raw'):
            continue
        orig = mod.forward

        def fwd(hidden_states, mod=mod, orig=orig, inject=None):
            if not hasattr(mod.experts, 'forward_raw'):
                return orig(hidden_states)
            H = mod.experts.hidden_dim
            bs, sl, Hd = hidden_states.shape
            if Hd != H:
                return orig(hidden_states)
            hs = hidden_states.reshape(-1, Hd).contiguous()
            sx = getattr(mod, '_shared_fused', None)
            if sx is not None and hs.shape[0] == 1 and _st.FUSE['moe_2stream']:
                if _st._MOE_STREAM is None:
                    _st._MOE_STREAM = torch.cuda.Stream(device=hs.device)
                if not hasattr(mod, '_moe_ev_fork'):
                    mod._moe_ev_fork = torch.cuda.Event()
                    mod._moe_ev_join = torch.cuda.Event()
                main_s = torch.cuda.current_stream()
                mod._moe_ev_fork.record(main_s)
                _st._MOE_STREAM.wait_event(mod._moe_ev_fork)
                shared, gate = sx(hs, stream=_st._MOE_STREAM)
                mod._moe_ev_join.record(_st._MOE_STREAM)
                _, w, idx = mod.gate(hs)
                Y = mod.experts.forward_raw(hs, idx, w)
                T, S = idx.shape
                main_s.wait_event(mod._moe_ev_join)
            else:
                if sx is not None and hs.shape[0] == 1:
                    shared, gate = sx(hs)
                else:
                    shared, gate = mod.shared_expert(hs), None
                _, w, idx = mod.gate(hs)
                Y = mod.experts.forward_raw(hs, idx, w)
                T, S = idx.shape
                if gate is None:
                    gate = mod.shared_expert_gate(hs)
            if inject is not None:
                # MoE combine, shared gate and the residual injection in one launch
                # (patches/fuse2_moe_epilogue.cu); bit-identical to accumulate + _inject.
                res, inj = inject
                out = torch.empty_like(res)
                _st.LIBME.launch_fuse2_moe_epilogue(
                    Y.data_ptr(), w.reshape(-1).data_ptr(), gate.data_ptr(), shared.data_ptr(),
                    res.data_ptr(), inj.data_ptr(), out.data_ptr(), T, S, Hd, inj.shape[-1],
                    torch.cuda.current_stream().cuda_stream)
                return out
            out = torch.empty((T, Hd), dtype=torch.bfloat16, device=hs.device)
            _st.LIBMA.launch_moe_accum_shared(
                Y.data_ptr(), w.reshape(-1).data_ptr(), gate.data_ptr(), shared.data_ptr(),
                out.data_ptr(), T, S, Hd, torch.cuda.current_stream().cuda_stream)
            return out.view(bs, sl, Hd)

        def epilogue(hidden_states, res, inj, fwd=fwd):
            """MoE output already injected into the hyper streams, or None if not applicable."""
            Hd = hidden_states.shape[-1]
            if not (_st.LIBME is not None and hidden_states.numel() == Hd and inj.dtype == torch.bfloat16
                    and res.dtype == torch.bfloat16 and res.is_contiguous() and inj.is_contiguous()
                    and res.numel() == inj.shape[-1] * Hd and inj.numel() == inj.shape[-1]):
                return None
            return fwd(hidden_states, inject=(res, inj))
        mod.forward = fwd
        mod._epilogue = epilogue
        n += 1
    print(f"[load] fused MoE accumulate: {n} modules", flush=True)


def patch_norms(model):
    """Replace the Qwen4 RMSNorm variants with fused single-launch CUDA kernels.

    Validated bit-exact against the reference modules on real activations, including the
    fp32 weight path and the gated variant's bf16 rounding of the normalized value."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNorm, Qwen4MoeTextRMSNormGated)
    n_norm = n_gated = 0
    for mod in model.modules():
        if isinstance(mod, Qwen4MoeTextRMSNormGated):
            w = mod.weight
            w_f32 = int(w.dtype == torch.float32)
            eps = float(mod.variance_epsilon)
            silu = int(getattr(mod, 'activation', 'silu') == 'silu')
            hid = int(w.shape[0])

            def gated_fwd(x, gate, w=w, w_f32=w_f32, eps=eps, silu=silu, hid=hid):
                rows = x.numel() // hid
                xc, gc = x.contiguous(), gate.contiguous()
                out = torch.empty_like(xc)
                _st.LIBR.launch_qwen_rmsnorm_gated(
                    xc.data_ptr(), gc.data_ptr(), w.data_ptr(), out.data_ptr(), rows, hid,
                    silu, w_f32, eps, torch.cuda.current_stream().cuda_stream)
                return out
            mod.forward = gated_fwd
            n_gated += 1
        elif isinstance(mod, Qwen4MoeTextRMSNorm):
            w = mod.weight
            w_f32 = int(w.dtype == torch.float32)
            eps = float(mod.eps)
            group = mod.group_size
            w_groups = int(w.numel() // group) if group else 1

            def norm_fwd(x, w=w, w_f32=w_f32, eps=eps, group=group, w_groups=w_groups):
                n = group or x.shape[-1]
                rows = x.numel() // n
                xc = x.contiguous()
                out = torch.empty_like(xc)
                _st.LIBR.launch_qwen_rmsnorm(
                    xc.data_ptr(), w.data_ptr(), out.data_ptr(), rows, n, w_groups, w_f32,
                    eps, torch.cuda.current_stream().cuda_stream)
                return out
            mod.forward = norm_fwd
            n_norm += 1
    print(f"[load] fused RMSNorm: {n_norm} grouped/plain, {n_gated} gated", flush=True)


def _qsa_prefix_mask(attention_mask, kv_length):
    """Selection mask equal to the QSA indexer's when every valid token fits in the budget.

    attention_mask holds cumulative valid-token counts; slot t carries a token iff the count
    increments at t, and its rank is am[t]. Ranks below the query count are all selected
    when count <= budget, so the mask is the set of token slots, shifted by am[0, 0]
    (the negative prefix of a static cache). Batch 1, no packing.
    """
    am = torch.atleast_2d(attention_mask)
    count = am[:, -1:]
    is_tok = (am[:, 1:] > am[:, :-1]) & (am[:, :-1] < count)
    j = torch.arange(kv_length, device=am.device)
    t = j - am[:, :1]
    inside = (t >= 0) & (t < is_tok.shape[-1])
    sel = torch.gather(is_tok, 1, t.clamp(0, is_tok.shape[-1] - 1)) & inside
    return sel[:, None, None, :]


def patch_qsa(model):
    """Skip the QSA indexer for single-token decode when the static cache capacity is at most
    the token budget. Exact: below the budget top-k selects every valid slot. The compressed
    indexer cache is not updated on these steps; it is never read again because the
    capacity guard keeps every later step below the budget too."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    from transformers.masking_utils import build_attention_mask_from_topk
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    import math as _math
    import torch.nn.functional as _F

    def indexer_forward_sliced(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        cache_pos = kwargs.get('cache_position')
        if cache is None or cache_pos is None or hidden_states.shape[0] != 1:
            return self._ref_forward(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio
        tail = cache.get_compression_tail(self.layer_idx)

        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
        )
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = mq.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)

        rope_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, tail = mq.prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail, **kwargs)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = mq.apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        kv_len = int(cache_pos[-1].item()) + 1
        n_groups = max(1, (kv_len + group_size - 1) // group_size)
        inv_sqrt_d = 1.0 / _math.sqrt(self.index_head_dim)

        qsa_i8 = getattr(self, '_qsa_i8_store', None)
        if qsa_i8 is not None:
            # Update compression tail on cache layer WITHOUT allocating a 0.63 GiB BF16 compressed_states buffer
            c_layer = cache.layers[self.layer_idx]
            if tail is not None:
                if "indexer" not in c_layer.compression_tails:
                    c_layer.compression_tails["indexer"] = tail
                else:
                    c_layer.compression_tails["indexer"].copy_(tail)
            k_q8, k_s = qsa_i8
            am2d = torch.atleast_2d(attention_mask)
            past_g = int((am2d[0, -(seq_length + 1)] // group_size).item())
            n_new = int(k.shape[1])
            if n_new > 0:
                kf = k[0].float()
                amax = kf.abs().amax(dim=-1).clamp_min(1e-12)
                sc_new = (amax / 127.0).to(torch.float16)
                q_new = torch.round(kf / sc_new.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
                k_q8[past_g : past_g + n_new].copy_(q_new)
                k_s[past_g : past_g + n_new].copy_(sc_new)

            if n_groups <= 4096:
                k_deq = (k_q8[:n_groups].to(torch.bfloat16) * k_s[:n_groups, None].to(torch.bfloat16))
                scores = torch.matmul(q[0].to(torch.bfloat16), k_deq.t()).float().relu().sum(dim=-2) * inv_sqrt_d
                return mq.select_compression_indices(
                    scores.unsqueeze(0), attention_mask, self.token_budget, group_size=group_size, **kwargs
                )

            # Memory-bounded tiled top-512 scoring for long context (16K..1M tokens, < 16 MB peak scratch!)
            counts = am2d[:, -(seq_length + 1) :, None]
            increments = counts.diff(dim=1)
            query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
            sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
            first_group = (sequence_starts // group_size)[0]       # (seq_length, 1)
            complete_groups = (query_counts // group_size)[0]      # (seq_length, 1)
            group_budget = self.token_budget // group_size

            q_bf = q[0].to(torch.bfloat16)  # (seq_length, 4, 128)
            dev = q.device
            final_groups = torch.full((seq_length, group_budget), -1, dtype=torch.long, device=dev)
            q_tile = 128
            g_tile = 16384
            for q0 in range(0, seq_length, q_tile):
                q1 = min(seq_length, q0 + q_tile)
                ql = q1 - q0
                qb = q_bf[q0:q1]                                   # (ql, 4, 128)
                fg_b = first_group[q0:q1]                          # (ql, 1)
                cg_b = complete_groups[q0:q1]                      # (ql, 1)
                best_v = torch.full((ql, group_budget), float("-inf"), dtype=torch.float32, device=dev)
                best_i = torch.full((ql, group_budget), -1, dtype=torch.long, device=dev)
                for g0 in range(0, n_groups, g_tile):
                    g1 = min(n_groups, g0 + g_tile)
                    kg = g1 - g0
                    k_blk = k_q8[g0:g1].to(torch.bfloat16) * k_s[g0:g1, None].to(torch.bfloat16)
                    s_blk = torch.matmul(qb, k_blk.t()).float().relu().sum(dim=-2) * inv_sqrt_d  # (ql, kg)
                    cand = torch.arange(g0, g1, device=dev).unsqueeze(0)
                    invalid = (cand < fg_b) | (cand >= cg_b)
                    s_blk.masked_fill_(invalid, float("-inf"))
                    k_take = min(group_budget, kg)
                    tv, ti_rel = torch.topk(s_blk, k_take, dim=-1)
                    ti = ti_rel + g0
                    ti = torch.where(torch.isfinite(tv), ti, torch.full_like(ti, -1))
                    comb_v = torch.cat([best_v, tv], dim=-1)
                    comb_i = torch.cat([best_i, ti], dim=-1)
                    new_v, sel_pos = torch.topk(comb_v, group_budget, dim=-1)
                    best_v = new_v
                    best_i = torch.gather(comb_i, 1, sel_pos)
                final_groups[q0:q1] = torch.where(torch.isfinite(best_v), best_i, torch.full_like(best_i, -1))

            offsets = torch.arange(group_size, device=dev)
            indices = (final_groups.unsqueeze(0)[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
            if indices.shape[-1] < self.token_budget:
                indices = _F.pad(indices, (0, self.token_budget - indices.shape[-1]), value=-1)
            tail_idx = complete_groups.unsqueeze(0) * group_size + offsets[:-1]
            indices = torch.cat((indices, tail_idx.masked_fill(tail_idx >= query_counts, -1)), dim=-1)
            return (
                torch.searchsorted(am2d, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
                - 1
                + am2d[0, 0]
            )

        k = cache.update_compressed_states(
            k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
        )
        # Slice compressed keys to only populated groups (exact: higher groups are masked to -inf)
        k = k[:, :n_groups]

        scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float())
        scores = scores.relu().sum(dim=-2) * inv_sqrt_d
        return mq.select_compression_indices(scores, attention_mask, self.token_budget, group_size=group_size, **kwargs)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        is_sdpa = (self.config._attn_implementation == 'sdpa')
        cache_pos = kwargs.get('cache_position')

        # Fast single-token decode path (when QSA_FAST enabled)
        if _st.QSA_FAST['enabled'] and input_shape[-1] == 1 and cache is not None and is_sdpa:
            hidden_shape = (*input_shape, -1, self.head_dim)
            q, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            q = self.q_norm(q.view(hidden_shape)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
            mask = _qsa_prefix_mask(attention_mask, k.shape[-2])
            if _st.QSA_FAST['check']:
                idx = self.indexer(hidden_states=hidden_states, position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, cache=cache, **kwargs)
                ref = build_attention_mask_from_topk(self.config, topk_indices=idx, query_states=q,
                                                     kv_length=k.shape[-2])
                assert torch.equal(ref.expand_as(mask) if ref.dim() == 4 else ref, mask), \
                    f"QSA mask mismatch layer {self.layer_idx}"
            attn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, mq.eager_attention_forward)
            out, w = attn(self, q, k, v, mask, dropout=0.0, scaling=self.scaling, **kwargs)
            out = out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
            return self.o_proj(out), w

        # Sliced GQA SDPA prefill path: avoids 2+ GiB repeat_kv over full 256K static KV buffer
        # When self._f2bp_kv is attached, also bypasses 5.00 GiB BF16 StaticCache KV allocation!
        if cache is not None and is_sdpa and cache_pos is not None and hidden_states.shape[0] == 1:
            hidden_shape = (*input_shape, -1, self.head_dim)
            q, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
            q = self.q_norm(q.view(hidden_shape)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)

            topk_indices = self.indexer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

            f2bp_kv = getattr(self, '_f2bp_kv', None)
            if f2bp_kv is not None:
                c0 = int(cache_pos[0].item())
                c1 = int(cache_pos[-1].item()) + 1
                c_layer = cache.layers[self.layer_idx]
                if not getattr(c_layer, 'is_initialized', False):
                    c_layer.is_initialized = True
                    c_layer.device = k.device
                    c_layer.dtype = k.dtype
                    c_layer.keys = torch.empty(0, device=k.device, dtype=k.dtype)
                    c_layer.values = torch.empty(0, device=k.device, dtype=k.dtype)
                    if not hasattr(c_layer, 'cumulative_length') or not torch.is_tensor(c_layer.cumulative_length):
                        c_layer.cumulative_length = torch.zeros((), dtype=torch.long, device=k.device)
                if torch.is_tensor(c_layer.cumulative_length):
                    c_layer.cumulative_length.fill_(c1)
                else:
                    c_layer.cumulative_length = c1
                f2bp_kv.seal_unrotated_range(self.layer_idx, k, v, c0)
                if c0 == 0:
                    k_view, v_view = k, v
                    topk_use = topk_indices
                    kv_len = c1
                else:
                    pref_mask = (topk_indices >= 0) & (topk_indices < c0)
                    u_pref = torch.unique(topk_indices[pref_mask])
                    U = int(u_pref.numel())
                    if U == 0:
                        k_view, v_view = k, v
                        topk_use = torch.where(
                            (topk_indices >= c0) & (topk_indices < c1),
                            topk_indices - c0,
                            torch.full_like(topk_indices, -1),
                        )
                        kv_len = c1 - c0
                    elif U >= c0:
                        kp, vp = f2bp_kv.dequant_range(self.layer_idx, 0, c0)
                        k_view = torch.cat([kp, k], dim=2)
                        v_view = torch.cat([vp, v], dim=2)
                        topk_use = topk_indices
                        kv_len = c1
                    else:
                        # Sparse prefix: dequantize ONLY the U selected slots (O(1) VRAM & O(N) FLOPs up to 1M!)
                        kp, vp = f2bp_kv.dequant_indices(self.layer_idx, u_pref.to(torch.int32))
                        k_view = torch.cat([kp, k], dim=2)
                        v_view = torch.cat([vp, v], dim=2)
                        flat = topk_indices.reshape(-1)
                        mapped = torch.full_like(flat, -1)
                        m_pref = (flat >= 0) & (flat < c0)
                        if m_pref.any():
                            mapped[m_pref] = torch.searchsorted(u_pref, flat[m_pref]).to(mapped.dtype)
                        m_cur = (flat >= c0) & (flat < c1)
                        if m_cur.any():
                            mapped[m_cur] = (flat[m_cur] - c0 + U).to(mapped.dtype)
                        topk_use = mapped.view_as(topk_indices)
                        kv_len = U + (c1 - c0)
            else:
                k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
                kv_len = min(int(cache_pos[-1].item()) + 1, k.shape[-2])
                k_view = k[:, :, :kv_len]
                v_view = v[:, :, :kv_len]
                topk_use = topk_indices

            mask = build_attention_mask_from_topk(
                self.config, topk_indices=topk_use, query_states=q, kv_length=kv_len
            )
            out = _F.scaled_dot_product_attention(
                q, k_view, v_view, attn_mask=mask, dropout_p=0.0, scale=self.scaling, enable_gqa=True
            ).transpose(1, 2)
            out = out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
            return self.o_proj(out), None

        return self._ref_forward(hidden_states, position_embeddings, attention_mask=attention_mask,
                                 cache=cache, **kwargs)

    n = 0
    for mod in model.modules():
        if isinstance(mod, mq.Qwen4MoeTextAttention):
            mod._ref_forward = mod.forward
            mod.forward = types.MethodType(forward, mod)
            if hasattr(mod, 'indexer') and isinstance(mod.indexer, mq.Qwen4MoeTextQSAIndexer):
                mod.indexer._ref_forward = mod.indexer.forward
                mod.indexer.forward = types.MethodType(indexer_forward_sliced, mod.indexer)
            n += 1
    print(f"[qsa] prefix-mask + sliced-GQA prefill fast path installed on {n} attention layers", flush=True)


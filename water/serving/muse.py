"""Lean Muse-Glimmer fast runner with static KV, sliding-window attention, and CUDA-graphed verify."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.runtime.dflash2 import TREE16_DEPTHS, TREE16_PARENTS, build_tree_ancestor_mask
from water.kv.flash_decode import flash_decode_bf16, flash_decode_k4v2
from water.kv.kv_cache import SlotKVCache, StaticKVCache
from water.codecs.trellis2d import (
    Trellis2DLinear,
    fused_qkv_norm_rope_kv_bf16,
    fused_rmsnorm_bf16,
    fused_sigmoid_mul_bf16,
    fused_silu_mul_bf16,
    load_trellis2d_into_model,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class _LanguageModelWrapper(nn.Module):
    def __init__(self, text_config):
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
        self.language_model = MuseGlimmerTextModel(text_config)


def _pow2_clamp(val: float, lo: int, hi: int) -> int:
    p = lo
    while p < hi and p < val:
        p <<= 1
    return min(hi, max(lo, p))


def _choose_flash_splits(device: torch.device, h_kv: int, l_q: int, q_cta_k4v2: int) -> Tuple[int, int, int]:
    """Derive (bf16_sw_splits, bf16_full_splits, k4v2_total_splits) from live GPU SM count."""
    sm_count = (
        int(torch.cuda.get_device_properties(device).multi_processor_count)
        if device.type == "cuda"
        else 82
    )
    q_groups_bf16 = max(1, h_kv * l_q)
    bf16_sw = _pow2_clamp((2.5 * sm_count) / q_groups_bf16, 4, 32)
    bf16_full = _pow2_clamp((5.0 * sm_count) / q_groups_bf16, 4, 32)
    q_groups_k4v2 = max(1, h_kv * max(1, l_q // max(1, q_cta_k4v2)))
    if q_cta_k4v2 == 16:
        # Exact 1-wave SM fill (num_packed_splits * h_kv == sm_count), capped at 127 for 128-entry reduce SMEM
        num_packed = max(8, min(127, (sm_count + q_groups_k4v2 - 1) // q_groups_k4v2))
        k4v2_total = num_packed + 1
    else:
        k4v2_total = _pow2_clamp((1.2 * sm_count) / q_groups_k4v2 + 1.0, 8, 64)
    return bf16_sw, bf16_full, k4v2_total


def _embed_ids(lm, input_ids: torch.Tensor) -> torch.Tensor:
    emb = lm.embed_tokens
    if emb.weight.device.type == "cpu":
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.detach().cpu()
        raw = F.embedding(ids_cpu, emb.weight).to(device=input_ids.device, non_blocking=False)
        return emb.embed_norm(raw)
    return emb(input_ids)


def _masked_gqa(q, k, v, mask, scale: float, rep: int) -> torch.Tensor:
    """Masked GQA attention with KV heads expanded.

    With `enable_gqa` and a mask only the math backend applies, which stores every attention weight
    (heads x queries x context). Expanded heads can use the memory-efficient backend.
    """
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False, scale=scale)


class MuseTextCausalLM(nn.Module):
    """Text-only Muse-Glimmer wrapper with a lean zero-overhead static-KV forward path."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        tc = config.text_config
        self.model = _LanguageModelWrapper(tc)
        self.lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)
        self.output_multiplier = float(getattr(tc, "output_multiplier", 1.0))
        self.softcap = float(getattr(tc, "final_logit_softcapping", 0.0) or 0.0)
        self.num_heads = int(tc.num_attention_heads)
        self.num_kv_heads = int(tc.num_key_value_heads)
        self.head_dim = int(tc.head_dim)
        self.sliding_window = int(getattr(tc, "sliding_window", 2048))
        self.layer_rope_theta = list(tc.layer_rope_theta)
        self.layer_types = list(tc.layer_types)


    def fuse_layers(self) -> Tuple[int, int]:
        """Vertically fuse [q, k, v, gate] -> qkvg_proj and [gate, up] -> gu_proj per layer."""
        lm = self.model.language_model
        n_qkvg = 0
        n_gu = 0
        for layer in lm.layers:
            attn = layer.self_attn
            qkvg_mods = [attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj]
            if Trellis2DLinear.can_fuse_vertical(qkvg_mods):
                attn.qkvg_proj = Trellis2DLinear.fuse_vertical(qkvg_mods)
                attn.qkvg_splits = [m.N for m in qkvg_mods]
                del attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj
                n_qkvg += 1
            mlp = layer.mlp
            gu_mods = [mlp.gate_proj, mlp.up_proj]
            if Trellis2DLinear.can_fuse_vertical(gu_mods):
                mlp.gu_proj = Trellis2DLinear.fuse_vertical(gu_mods)
                mlp.gu_splits = [m.N for m in gu_mods]
                del mlp.gate_proj, mlp.up_proj
                n_gu += 1
        # Pre-fold (1.0 + weight) for CenteredRMSNorm so fused_rmsnorm_bf16 runs with zero extra arithmetic
        def _prep_norm(mod):
            if hasattr(mod, "weight") and mod.weight is not None and not getattr(mod, "_water_folded", False):
                cls_name = type(mod).__name__
                w = (1.0 + mod.weight.data.float()).to(torch.bfloat16) if "Centered" in cls_name else mod.weight.data.to(torch.bfloat16)
                mod.register_buffer("_fused_w", w.contiguous(), persistent=False)
                mod._fused_eps = float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))
                mod._water_folded = True

        for layer in lm.layers:
            _prep_norm(layer.input_layernorm)
            _prep_norm(layer.post_attention_layernorm)
            _prep_norm(layer.pre_feedforward_layernorm)
            _prep_norm(layer.post_feedforward_layernorm)
        _prep_norm(lm.norm)
        return n_qkvg, n_gu

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        if self.output_multiplier != 1.0:
            logits = logits * self.output_multiplier
        if self.softcap > 0.0:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _sliding_ring_attention(
        self,
        qkvg: torch.Tensor,
        qk_w: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos0: int,
        L: int,
        attn,
        qk_eps: float,
        rep: int,
        B: int,
        do_rope: bool,
    ) -> torch.Tensor:
        """Chunked sliding-window attention over a modulo ring KV buffer (no full-length allocation)."""
        dev = qkvg.device
        cap = cache_k.shape[2]
        chunk = max(1, min(cache_k.shape[2] - self.sliding_window, 512))
        attn_dim = self.num_heads * self.head_dim
        out = torch.empty((B, L, attn_dim), device=dev, dtype=torch.bfloat16)
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            slots = torch.arange(pos0 + s, pos0 + e, device=dev, dtype=torch.long) % cap
            q_c = fused_qkv_norm_rope_kv_bf16(
                qkvg[:, s:e, :], qk_w, cos[:, :, s:e, :], sin[:, :, s:e, :], cache_k, cache_v,
                self.num_heads, self.num_kv_heads, do_rope,
                float(attn.qk_scale_factor), eps=qk_eps, write_idx=slots,
            )
            q_end = pos0 + e
            view_len = min(cap, q_end)
            slot_ids = torch.arange(view_len, device=dev, dtype=torch.long)
            k_stored = (q_end - 1) - torch.remainder((q_end - 1) - slot_ids, cap)
            q_pos = torch.arange(pos0 + s, pos0 + e, device=dev, dtype=torch.long)[:, None]
            mask = (
                (k_stored[None, :] >= 0)
                & (k_stored[None, :] <= q_pos)
                & (k_stored[None, :] > (q_pos - self.sliding_window))
            )
            out_c = _masked_gqa(q_c, cache_k[:, :, :view_len, :], cache_v[:, :, :view_len, :], mask, attn.scaling, rep)
            out[:, s:e, :] = out_c.transpose(1, 2).contiguous().view(B, e - s, attn_dim)
        return out

    def _sliding_attention(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos0: int,
        pos1: int,
        scale: float,
        rep: int,
    ) -> torch.Tensor:
        """Sliding-window causal attention without materializing an L x window mask for long prefills."""
        L = q.shape[2]
        dev = q.device
        if L <= 64:
            sw_start = max(0, pos1 - self.sliding_window)
            k_all = k_cache[:, :, sw_start:pos1, :]
            v_all = v_cache[:, :, sw_start:pos1, :]
            q_pos = torch.arange(pos0, pos1, device=dev, dtype=torch.long)[:, None]
            k_pos = torch.arange(sw_start, pos1, device=dev, dtype=torch.long)[None, :]
            mask_sw = (k_pos <= q_pos) & (k_pos > (q_pos - self.sliding_window))
            return F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=mask_sw, scale=scale, enable_gqa=(rep > 1)
            )
        chunk = 512
        parts: List[torch.Tensor] = []
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            q_part = q[:, :, s:e, :]
            q_start = pos0 + s
            q_end = pos0 + e
            k_start = max(0, q_end - self.sliding_window)
            k_end = q_end
            k_part = k_cache[:, :, k_start:k_end, :]
            v_part = v_cache[:, :, k_start:k_end, :]
            q_pos = torch.arange(q_start, q_end, device=dev, dtype=torch.long)[:, None]
            k_pos = torch.arange(k_start, k_end, device=dev, dtype=torch.long)[None, :]
            mask = (k_pos <= q_pos) & (k_pos > (q_pos - self.sliding_window))
            parts.append(_masked_gqa(q_part, k_part, v_part, mask, scale, rep))
        return torch.cat(parts, dim=2)

    @torch.no_grad()
    def forward_fast(
        self,
        input_ids: torch.Tensor,
        kv: StaticKVCache,
        capture_layer_ids: Optional[List[int]] = None,
        capture_tail: Optional[int] = None,
        pos_override: Optional[torch.Tensor] = None,
        tree_mask: Optional[torch.Tensor] = None,
        commit_quant: bool = False,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Lean forward bypassing Hugging Face cache/mask/wrapper overhead."""
        lm = self.model.language_model
        B, L = input_ids.shape
        pos0 = kv.seq_len
        pos1 = pos0 + L
        dev = input_ids.device
        tree_mode = tree_mask is not None

        h = inputs_embeds if inputs_embeds is not None else _embed_ids(lm, input_ids)
        if pos_override is not None:
            pos_ids = pos_override.to(device=dev, dtype=torch.long).view(1, L)
        else:
            pos_ids = torch.arange(pos0, pos1, device=dev, dtype=torch.long).unsqueeze(0)
        q_pos_abs = pos_ids.reshape(-1)
        cos, sin = lm.rotary_emb(h, pos_ids)
        cos = cos.unsqueeze(1)  # (1, 1, L, D)
        sin = sin.unsqueeze(1)

        # Use native FlashAttention (is_causal=True, attn_mask=None) during prefill when pos0 == 0
        use_flash_full = (pos0 == 0 and L > 1)
        use_flash_sw = (pos0 == 0 and L > 1 and L <= self.sliding_window)
        sw_start = max(0, pos1 - self.sliding_window)
        if L > 1 and not use_flash_full and not tree_mode:
            q_pos = torch.arange(pos0, pos1, device=dev)[:, None]
            k_full = torch.arange(0, pos1, device=dev)[None, :]
            mask_full = k_full <= q_pos
        else:
            mask_full = None
        mask_sw = None

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        captured: Dict[int, torch.Tensor] = {}
        tree_mask_t = tree_mask.to(device=dev, dtype=torch.bool) if tree_mode else None
        full_attn_mask = None
        ring_tree_mask = None
        ring_tree_view_len = 0
        ring_tree_slots = None
        if kv.has_quantized_full and pos0 > 0:
            if tree_mode:
                full_attn_mask = torch.cat(
                    [torch.ones((L, pos0), device=dev, dtype=torch.bool), tree_mask_t], dim=1
                )
            elif L > 1:
                q_pos = torch.arange(pos0, pos0 + L, device=dev, dtype=torch.long)[:, None]
                k_pos = torch.arange(0, pos0 + L, device=dev, dtype=torch.long)[None, :]
                full_attn_mask = k_pos <= q_pos
        if tree_mode and any(kv.is_ring):
            ring_idx = next(i for i in range(len(kv.is_ring)) if kv.is_ring[i])
            cap = kv.cache_len[ring_idx]
            ring_tree_view_len = min(cap, pos1)
            ring_tree_slots = torch.arange(pos0, pos1, device=dev, dtype=torch.long) % cap
            slot_ids = torch.arange(ring_tree_view_len, device=dev, dtype=torch.long)
            k_stored = (pos1 - 1) - torch.remainder((pos1 - 1) - slot_ids, cap)
            qp = q_pos_abs[:, None]
            past = (
                (k_stored[None, :] >= 0)
                & (k_stored[None, :] <= qp)
                & (k_stored[None, :] > (qp - self.sliding_window))
            )
            j = torch.remainder(slot_ids - pos0, cap)
            is_block = j < L
            bidx = j.clamp(max=L - 1)
            block_valid = tree_mask_t[:, bidx]
            ring_tree_mask = torch.where(is_block[None, :], block_valid, past)

        rep = self.num_heads // self.num_kv_heads
        for i, layer in enumerate(lm.layers):
            residual = h
            hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)

            attn = layer.self_attn
            if kv.is_quant[i]:
                if not (hasattr(attn, "qkvg_proj") and B == 1 and self.head_dim == 128):
                    raise RuntimeError("Quantized KV cache requires fused qkvg_proj Muse layers")
                qkvg = attn.qkvg_proj(hn)
                qk_w = getattr(attn.qk_norm, "weight", None)
                qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                k_tmp = torch.empty((1, self.num_kv_heads, L, self.head_dim), device=dev, dtype=kv.dtype)
                v_tmp = torch.empty((1, self.num_kv_heads, L, self.head_dim), device=dev, dtype=kv.dtype)
                q = fused_qkv_norm_rope_kv_bf16(
                    qkvg, qk_w, cos, sin, k_tmp, v_tmp,
                    self.num_heads, self.num_kv_heads,
                    bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                    eps=qk_eps, pos0=0,
                )
                gate_val = qkvg[:, :, -attn.qkvg_splits[-1] :]
                if pos0 == 0:
                    heads_out = F.scaled_dot_product_attention(
                        q, k_tmp, v_tmp, is_causal=(L > 1), scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                    kv.prefill_full_layer(i, k_tmp, v_tmp, L)
                else:
                    k_hist, v_hist = kv.decode_full_layer(i, pos0)
                    k_all = torch.cat([k_hist, k_tmp], dim=2)
                    v_all = torch.cat([v_hist, v_tmp], dim=2)
                    k_hist = v_hist = None
                    heads_out = F.scaled_dot_product_attention(
                        q, k_all, v_all,
                        attn_mask=full_attn_mask,
                        is_causal=False, scale=attn.scaling, enable_gqa=(rep > 1),
                    )
                    k_all = v_all = None
                    if commit_quant:
                        kv.prefill_append_full_layer(i, k_tmp, v_tmp, pos0)
                    else:
                        kv.set_pending_full_layer(i, k_tmp, v_tmp)
                attn_out = heads_out.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
                attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
                h = fused_rmsnorm_bf16(
                    attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps, residual=residual
                )
                qkvg = q = k_tmp = v_tmp = gate_val = heads_out = attn_out = k_hist = v_hist = k_all = v_all = residual = hn = None
            else:
                ring_fused = (
                    kv.is_ring[i]
                    and hasattr(attn, "qkvg_proj")
                    and B == 1
                    and self.head_dim == 128
                    and not (pos0 == 0 and L > 1 and L <= self.sliding_window)
                )
                if ring_fused:
                    qk_w = getattr(attn.qk_norm, "weight", None)
                    qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                    if tree_mode:
                        qkvg = attn.qkvg_proj(hn)
                        q = fused_qkv_norm_rope_kv_bf16(
                            qkvg, qk_w, cos, sin, kv.k[i], kv.v[i],
                            self.num_heads, self.num_kv_heads,
                            bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                            eps=qk_eps, write_idx=ring_tree_slots,
                        )
                        heads = F.scaled_dot_product_attention(
                            q, kv.k[i][:, :, :ring_tree_view_len, :], kv.v[i][:, :, :ring_tree_view_len, :],
                            attn_mask=ring_tree_mask, is_causal=False, scale=attn.scaling, enable_gqa=(rep > 1),
                        )
                        heads_flat = heads.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
                        gate_val = qkvg[:, :, -attn.qkvg_splits[-1] :]
                        attn_out = attn.o_proj(fused_sigmoid_mul_bf16(heads_flat, gate_val))
                        h = fused_rmsnorm_bf16(
                            attn_out, layer.post_attention_layernorm._fused_w,
                            layer.post_attention_layernorm._fused_eps, residual=residual,
                        )
                        qkvg = q = heads = heads_flat = gate_val = attn_out = residual = hn = None
                    else:
                        chunk = max(1, min(kv.ring_chunk, 512))
                        h_next = torch.empty_like(h)
                        for s in range(0, L, chunk):
                            e = min(L, s + chunk)
                            hn_c = fused_rmsnorm_bf16(
                                h[:, s:e, :], layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps
                            )
                            qkvg_c = attn.qkvg_proj(hn_c)
                            attn_heads_c = self._sliding_ring_attention(
                                qkvg_c, qk_w, cos[:, :, s:e, :], sin[:, :, s:e, :], kv.k[i], kv.v[i],
                                pos0 + s, e - s, attn, qk_eps, rep, B, bool(self.layer_rope_theta[i]),
                            )
                            gate_c = qkvg_c[:, :, -attn.qkvg_splits[-1] :]
                            attn_out_c = attn.o_proj(fused_sigmoid_mul_bf16(attn_heads_c, gate_c))
                            h_next[:, s:e, :] = fused_rmsnorm_bf16(
                                attn_out_c, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps,
                                residual=h[:, s:e, :],
                            )
                        h = h_next
                        h_next = hn_c = qkvg_c = attn_heads_c = gate_c = attn_out_c = residual = None
                else:
                    if hasattr(attn, "qkvg_proj") and B == 1 and self.head_dim == 128:
                        qkvg = attn.qkvg_proj(hn)
                        qk_w = getattr(attn.qk_norm, "weight", None)
                        qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                        q = fused_qkv_norm_rope_kv_bf16(
                            qkvg, qk_w, cos, sin, kv.k[i], kv.v[i],
                            self.num_heads, self.num_kv_heads,
                            bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                            eps=qk_eps, pos0=pos0,
                        )
                        gate_raw = qkvg[:, :, -attn.qkvg_splits[-1] :]
                    else:
                        if hasattr(attn, "qkvg_proj"):
                            qkvg = attn.qkvg_proj(hn)
                            q_raw, k_raw, v_raw, gate_raw = qkvg.split(attn.qkvg_splits, dim=-1)
                            q = q_raw.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
                            k = k_raw.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            v = v_raw.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                        else:
                            q = attn.q_proj(hn).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
                            k = attn.k_proj(hn).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            v = attn.v_proj(hn).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            gate_raw = None
                        q = attn.qk_norm(q) * attn.qk_scale_factor
                        k = attn.qk_norm(k)
                        if self.layer_rope_theta[i]:
                            q, k = _apply_rope(q, k, cos, sin)
                        if kv.is_ring[i]:
                            raise RuntimeError("Ring KV cache requires fused qkvg_proj layers")
                        kv.k[i][:, :, pos0:pos1, :] = k
                        kv.v[i][:, :, pos0:pos1, :] = v

                    if self.layer_types[i] == "sliding_attention":
                        if use_flash_sw:
                            k_all = kv.k[i][:, :, sw_start:pos1, :]
                            v_all = kv.v[i][:, :, sw_start:pos1, :]
                            attn_out = F.scaled_dot_product_attention(
                                q, k_all, v_all, is_causal=True, scale=attn.scaling, enable_gqa=(rep > 1)
                            )
                        else:
                            attn_out = self._sliding_attention(
                                q, kv.k[i], kv.v[i], pos0, pos1, attn.scaling, rep
                            )
                    else:
                        k_all = kv.k[i][:, :, :pos1, :]
                        v_all = kv.v[i][:, :, :pos1, :]
                        if use_flash_full:
                            attn_out = F.scaled_dot_product_attention(
                                q, k_all, v_all, is_causal=True, scale=attn.scaling, enable_gqa=(rep > 1)
                            )
                        else:
                            attn_out = (
                                _masked_gqa(q, k_all, v_all, mask_full, attn.scaling, rep)
                                if mask_full is not None
                                else F.scaled_dot_product_attention(
                                    q, k_all, v_all, scale=attn.scaling, enable_gqa=(rep > 1)
                                )
                            )

                    if gate_raw is not None and B == 1 and hasattr(attn.o_proj, "forward_sigmoid_mul_trans_fused") and attn_out.is_contiguous():
                        attn_out = attn.o_proj.forward_sigmoid_mul_trans_fused(attn_out, gate_raw, qkvg.shape[-1])
                    else:
                        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
                        gate_val = gate_raw if gate_raw is not None else attn.gate_proj(hn)
                        attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
                    h = fused_rmsnorm_bf16(
                        attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps, residual=residual
                    )
                    attn_out = qkvg = gate_raw = gate_val = q = k_all = v_all = residual = hn = None

            residual = h
            mlp_chunk = 2048
            if L > mlp_chunk:
                h_next = torch.empty_like(h)
                for s in range(0, L, mlp_chunk):
                    e = min(L, s + mlp_chunk)
                    hc = fused_rmsnorm_bf16(
                        h[:, s:e, :], layer.pre_feedforward_layernorm._fused_w,
                        layer.pre_feedforward_layernorm._fused_eps,
                    )
                    if hasattr(layer.mlp, "gu_proj"):
                        if (e - s) >= 32 and getattr(layer.mlp.gu_proj, "_can_int8_prefill", False):
                            gu_act = layer.mlp.gu_proj(hc, return_silu_mul_prefill=True)
                            out_c = layer.mlp.down_proj(gu_act)
                            gu_act = None
                        else:
                            gu = layer.mlp.gu_proj(hc, return_fp16_prefill=True)
                            out_c = layer.mlp.down_proj.forward_silu_mul_fused(gu) if hasattr(layer.mlp.down_proj, "forward_silu_mul_fused") else layer.mlp.down_proj(fused_silu_mul_bf16(gu))
                            gu = None
                    else:
                        out_c = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hc)) * layer.mlp.up_proj(hc))
                    h_next[:, s:e, :] = fused_rmsnorm_bf16(
                        out_c, layer.post_feedforward_layernorm._fused_w,
                        layer.post_feedforward_layernorm._fused_eps, residual=h[:, s:e, :],
                    )
                h = h_next
                h_next = hc = out_c = None
            else:
                hn = fused_rmsnorm_bf16(
                    h, layer.pre_feedforward_layernorm._fused_w, layer.pre_feedforward_layernorm._fused_eps
                )
                if hasattr(layer.mlp, "gu_proj"):
                    if L >= 32 and getattr(layer.mlp.gu_proj, "_can_int8_prefill", False):
                        gu_act = layer.mlp.gu_proj(hn, return_silu_mul_prefill=True)
                        mlp_out = layer.mlp.down_proj(gu_act)
                        gu_act = None
                    else:
                        gu = layer.mlp.gu_proj(hn, return_fp16_prefill=True)
                        mlp_out = layer.mlp.down_proj.forward_silu_mul_fused(gu) if hasattr(layer.mlp.down_proj, "forward_silu_mul_fused") else layer.mlp.down_proj(fused_silu_mul_bf16(gu))
                        gu = None
                else:
                    mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn))
                h = fused_rmsnorm_bf16(
                    mlp_out, layer.post_feedforward_layernorm._fused_w,
                    layer.post_feedforward_layernorm._fused_eps, residual=residual,
                )
                hn = mlp_out = None
            residual = None

            if i in capture_set:
                captured[i] = (
                    h[:, -capture_tail:, :].contiguous()
                    if capture_tail and h.shape[1] > capture_tail
                    else h
                )

        kv.seq_len = pos1
        return fused_rmsnorm_bf16(h, lm.norm._fused_w, lm.norm._fused_eps), captured

    @torch.no_grad()
    def capture_verify_graph(
        self,
        kv: StaticKVCache,
        capture_layer_ids: Optional[List[int]],
        block_size: int,
        device: torch.device,
    ):
        """Capture ONE bucketless CUDA Graph for all sequence lengths (0..max_seq_len) using Split-K GQA FlashDecode."""
        lm = self.model.language_model
        L = block_size
        cap_ids = list(capture_layer_ids) if capture_layer_ids else []
        cap_set = set(cap_ids)

        self._g_L = L
        q_cta_k4v2 = 8 if L >= 8 else 1
        if L == 16 and kv.has_quantized_full:
            try:
                from water.kv.k4v2_cuda import supports_w16
                if supports_w16():
                    q_cta_k4v2 = 16
            except Exception:
                pass
        bf16_sw_splits, bf16_full_splits, k4v2_total_splits = _choose_flash_splits(
            device, self.num_kv_heads, L, q_cta_k4v2
        )
        self._g_input_ids = torch.zeros((1, L), device=device, dtype=torch.long)
        self._g_pos_ids = torch.arange(0, L, device=device, dtype=torch.long).unsqueeze(0)
        self._g_q_pos_i32 = torch.arange(0, L, device=device, dtype=torch.int32)
        self._g_pos0_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._g_nblk_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._g_sealed_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._g_quant_k: Dict[int, torch.Tensor] = {}
        self._g_quant_v: Dict[int, torch.Tensor] = {}
        for i in range(len(lm.layers)):
            if kv.is_quant[i]:
                self._g_quant_k[i] = torch.zeros((1, self.num_kv_heads, L, self.head_dim), device=device, dtype=kv.dtype)
                self._g_quant_v[i] = torch.zeros((1, self.num_kv_heads, L, self.head_dim), device=device, dtype=kv.dtype)
        self._g_write_idx_full = torch.arange(0, L, device=device, dtype=torch.long)
        self._g_write_idx_ring = torch.arange(0, L, device=device, dtype=torch.long) % max(1, kv.ring_cap)
        self._g_step_mask_u8 = torch.tril(torch.ones((L, L), device=device, dtype=torch.uint8))
        self._g_tree_mask_u8 = build_tree_ancestor_mask(TREE16_PARENTS, device=device).to(torch.uint8) if L == 16 else self._g_step_mask_u8.clone()
        self._g_active_mask_u8 = self._g_step_mask_u8.clone()
        self._g_tree_depths = torch.tensor(TREE16_DEPTHS, device=device, dtype=torch.long) if L == 16 else torch.arange(0, L, device=device, dtype=torch.long)
        self._g_tree_depths_i32 = self._g_tree_depths.to(torch.int32)
        self._g_arange_L = torch.arange(0, L, device=device, dtype=torch.long)
        self._g_arange_L_i32 = torch.arange(0, L, device=device, dtype=torch.int32)
        self._g_host_ids = torch.empty((L,), dtype=torch.long, pin_memory=True)
        self._g_cpu_embed = (lm.embed_tokens.weight.device.type == "cpu")
        if self._g_cpu_embed:
            self._g_embed_buf = torch.empty(
                (1, L, int(lm.embed_tokens.weight.shape[1])),
                device=device,
                dtype=lm.embed_tokens.weight.dtype,
            )
        else:
            self._g_embed_buf = None

        def _body():
            wf = self._g_write_idx_full
            wr = self._g_write_idx_ring
            pos0_t = self._g_pos0_i32
            q_pos_t = self._g_q_pos_i32
            tmask = self._g_active_mask_u8

            h = lm.embed_tokens.embed_norm(self._g_embed_buf) if self._g_cpu_embed else lm.embed_tokens(self._g_input_ids)
            cos, sin = lm.rotary_emb(h, self._g_pos_ids)
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            captured = {}
            for i, layer in enumerate(lm.layers):
                residual = h
                hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)
                attn = layer.self_attn
                is_ring = kv.is_ring[i]
                is_quant = kv.is_quant[i]
                is_sw = (self.layer_types[i] == "sliding_attention")
                if is_quant:
                    qkvg = attn.qkvg_proj(hn)
                    qk_w = getattr(attn.qk_norm, "weight", None)
                    qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                    k_cur = self._g_quant_k[i]
                    v_cur = self._g_quant_v[i]
                    q = fused_qkv_norm_rope_kv_bf16(
                        qkvg, qk_w, cos, sin, k_cur, v_cur,
                        self.num_heads, self.num_kv_heads,
                        bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                        eps=qk_eps, pos0=0,
                    )
                    gate_raw = qkvg[:, :, -attn.qkvg_splits[-1] :]
                    attn_out = flash_decode_k4v2(
                        q, kv.quant_layers[i], k_cur, v_cur,
                        pos0_t, self._g_nblk_i32, self._g_sealed_i32, tmask,
                        scale=float(attn.scaling),
                        total_splits=k4v2_total_splits,
                        q_per_cta=q_cta_k4v2,
                    )
                else:
                    w_idx = wr if is_ring else wf
                    if hasattr(attn, "qkvg_proj") and self.head_dim == 128:
                        qkvg = attn.qkvg_proj(hn)
                        qk_w = getattr(attn.qk_norm, "weight", None)
                        qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                        q = fused_qkv_norm_rope_kv_bf16(
                            qkvg, qk_w, cos, sin, kv.k[i], kv.v[i],
                            self.num_heads, self.num_kv_heads,
                            bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                            eps=qk_eps, write_idx=w_idx,
                        )
                        gate_raw = qkvg[:, :, -attn.qkvg_splits[-1] :]
                    else:
                        if hasattr(attn, "qkvg_proj"):
                            qkvg = attn.qkvg_proj(hn)
                            q_raw, k_raw, v_raw, gate_raw = qkvg.split(attn.qkvg_splits, dim=-1)
                            q = q_raw.view(1, L, self.num_heads, self.head_dim).transpose(1, 2)
                            k = k_raw.view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            v = v_raw.view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                        else:
                            q = attn.q_proj(hn).view(1, L, self.num_heads, self.head_dim).transpose(1, 2)
                            k = attn.k_proj(hn).view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            v = attn.v_proj(hn).view(1, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                            gate_raw = None
                        q = attn.qk_norm(q) * attn.qk_scale_factor
                        k = attn.qk_norm(k)
                        if self.layer_rope_theta[i]:
                            q, k = _apply_rope(q, k, cos, sin)
                        kv.k[i].index_copy_(2, w_idx, k)
                        kv.v[i].index_copy_(2, w_idx, v)

                    attn_out = flash_decode_bf16(
                        q, kv.k[i], kv.v[i],
                        pos0_t, q_pos_t, tmask,
                        scale=float(attn.scaling),
                        sliding_window=self.sliding_window if is_sw else 0,
                        is_ring=is_ring,
                        num_splits=bf16_sw_splits if is_sw else bf16_full_splits,
                    )
                if gate_raw is not None and hasattr(attn.o_proj, "forward_sigmoid_mul_trans_fused") and attn_out.is_contiguous():
                    attn_out = attn.o_proj.forward_sigmoid_mul_trans_fused(attn_out, gate_raw, qkvg.shape[-1])
                else:
                    attn_out = attn_out.transpose(1, 2).contiguous().view(1, L, self.num_heads * self.head_dim)
                    gate_val = gate_raw if gate_raw is not None else attn.gate_proj(hn)
                    attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
                h = fused_rmsnorm_bf16(
                    attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps, residual=residual
                )

                residual = h
                hn = fused_rmsnorm_bf16(h, layer.pre_feedforward_layernorm._fused_w, layer.pre_feedforward_layernorm._fused_eps)
                if hasattr(layer.mlp, "gu_proj"):
                    gu = layer.mlp.gu_proj(hn)
                    mlp_out = layer.mlp.down_proj.forward_silu_mul_fused(gu) if hasattr(layer.mlp.down_proj, "forward_silu_mul_fused") else layer.mlp.down_proj(fused_silu_mul_bf16(gu))
                else:
                    mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn))
                h = fused_rmsnorm_bf16(
                    mlp_out, layer.post_feedforward_layernorm._fused_w, layer.post_feedforward_layernorm._fused_eps, residual=residual
                )

                if i in cap_set:
                    captured[i] = h

            last_h = fused_rmsnorm_bf16(h, lm.norm._fused_w, lm.norm._fused_eps)
            logits = self.project_logits(last_h)[0]
            preds = logits.argmax(dim=-1)
            cat_h = torch.cat([captured[lid] for lid in cap_ids], dim=-1) if cap_ids else last_h
            return preds, cat_h, logits

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = _body()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            preds_out, cat_out, logits_out = _body()
        torch.cuda.synchronize(device)
        self._verify_graph_obj = g
        self._verify_preds_out = preds_out
        self._verify_cat_out = cat_out
        self._verify_logits_out = logits_out
        self._verify_graph = True

    @torch.no_grad()
    def verify_step_graphed(
        self,
        block_ids: List[int],
        kv: StaticKVCache,
    ) -> Tuple[List[int], torch.Tensor]:
        L = self._g_L
        pos0 = kv.seq_len
        self._g_host_ids.copy_(torch.tensor(block_ids, dtype=torch.long))
        if self._g_cpu_embed:
            emb_w = self.model.language_model.embed_tokens.weight
            self._g_embed_buf.copy_(F.embedding(self._g_host_ids.unsqueeze(0), emb_w), non_blocking=True)
        else:
            self._g_input_ids[0].copy_(self._g_host_ids, non_blocking=True)
        self._g_pos0_i32.fill_(pos0)
        torch.add(self._g_arange_L, pos0, out=self._g_pos_ids[0])
        torch.add(self._g_arange_L_i32, pos0, out=self._g_q_pos_i32)
        self._g_write_idx_full.copy_(self._g_pos_ids[0])
        if kv.ring_cap > 0:
            torch.remainder(self._g_pos_ids[0], kv.ring_cap, out=self._g_write_idx_ring)
        self._g_active_mask_u8.copy_(self._g_step_mask_u8)

        if kv.has_quantized_full:
            ql0 = next(iter(kv.quant_layers.values()))
            self._g_nblk_i32.fill_(ql0.n_blocks)
            self._g_sealed_i32.fill_(ql0.sealed_end)
            for li, ql in kv.quant_layers.items():
                ql.pending_k = self._g_quant_k[li]
                ql.pending_v = self._g_quant_v[li]
        self._verify_graph_obj.replay()
        kv.seq_len = pos0 + L
        return [int(x) for x in self._verify_preds_out.tolist()], self._verify_cat_out

    @torch.no_grad()
    def verify_tree_graphed(
        self,
        tree_ids: List[int],
        kv: StaticKVCache,
    ) -> Tuple[List[int], torch.Tensor]:
        """Verify a 16-node TREE16 batch inside the single bucketless Split-K FlashDecode CUDA Graph."""
        L = self._g_L
        assert L == 16 and len(tree_ids) == 16
        pos0 = kv.seq_len
        self._g_host_ids.copy_(torch.tensor(tree_ids, dtype=torch.long))
        if self._g_cpu_embed:
            emb_w = self.model.language_model.embed_tokens.weight
            self._g_embed_buf.copy_(F.embedding(self._g_host_ids.unsqueeze(0), emb_w), non_blocking=True)
        else:
            self._g_input_ids[0].copy_(self._g_host_ids, non_blocking=True)
        self._g_pos0_i32.fill_(pos0)
        torch.add(self._g_tree_depths, pos0, out=self._g_pos_ids[0])
        torch.add(self._g_tree_depths_i32, pos0, out=self._g_q_pos_i32)
        torch.add(self._g_arange_L, pos0, out=self._g_write_idx_full)
        if kv.ring_cap > 0:
            torch.remainder(self._g_write_idx_full, kv.ring_cap, out=self._g_write_idx_ring)
        self._g_active_mask_u8.copy_(self._g_tree_mask_u8)

        if kv.has_quantized_full:
            ql0 = next(iter(kv.quant_layers.values()))
            self._g_nblk_i32.fill_(ql0.n_blocks)
            self._g_sealed_i32.fill_(ql0.sealed_end)
            for li, ql in kv.quant_layers.items():
                ql.pending_k = self._g_quant_k[li]
                ql.pending_v = self._g_quant_v[li]
        self._verify_graph_obj.replay()
        return [int(x) for x in self._verify_preds_out.tolist()], self._verify_cat_out


    @torch.no_grad()
    def forward_slot_prefill(
        self,
        input_ids: torch.Tensor,
        slot: SlotKVCache,
        shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Prefill a private suffix `(1, L)` directly into a `SlotKVCache` using W8A8 INT8 GEMMs."""
        lm = self.model.language_model
        B, L = input_ids.shape
        assert B == 1
        pos0 = slot.seq_len
        pos1 = pos0 + L
        dev = input_ids.device

        h = _embed_ids(lm, input_ids)
        pos_ids = torch.arange(pos0, pos1, device=dev, dtype=torch.long).unsqueeze(0)
        cos, sin = lm.rotary_emb(h, pos_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        rep = self.num_heads // self.num_kv_heads
        for i, layer in enumerate(lm.layers):
            residual = h
            hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)
            attn = layer.self_attn
            qkvg = attn.qkvg_proj(hn)
            qk_w = getattr(attn.qk_norm, "weight", None)
            qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
            k_tmp = torch.empty((1, self.num_kv_heads, L, self.head_dim), device=dev, dtype=slot.dtype)
            v_tmp = torch.empty((1, self.num_kv_heads, L, self.head_dim), device=dev, dtype=slot.dtype)
            q = fused_qkv_norm_rope_kv_bf16(
                qkvg, qk_w, cos, sin, k_tmp, v_tmp,
                self.num_heads, self.num_kv_heads,
                bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                eps=qk_eps, pos0=0,
            )
            gate_val = qkvg[:, :, -attn.qkvg_splits[-1] :]
            slot.write_layer(i, k_tmp, v_tmp, pos0)

            if slot.is_ring[i]:
                k_all, v_all = slot.read_sliding_kv(i, pos1, pos0)
                kv_len = k_all.shape[2]
                if kv_len == L:
                    heads_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, is_causal=(L > 1), scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                else:
                    q_pos = torch.arange(pos0, pos1, device=dev, dtype=torch.long)[:, None]
                    k_start = pos1 - kv_len
                    k_pos = torch.arange(k_start, pos1, device=dev, dtype=torch.long)[None, :]
                    mask = (k_pos <= q_pos) & (k_pos > (q_pos - self.sliding_window))
                    heads_out = _masked_gqa(q, k_all, v_all, mask, attn.scaling, rep)
            else:
                k_all, v_all = slot.read_full_kv(i, pos1, shared_prefix_cache=shared_prefix_cache)
                kv_len = k_all.shape[2]
                if kv_len == L:
                    heads_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, is_causal=(L > 1), scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                else:
                    q_pos = torch.arange(pos0, pos1, device=dev, dtype=torch.long)[:, None]
                    k_pos = torch.arange(0, pos1, device=dev, dtype=torch.long)[None, :]
                    mask = k_pos <= q_pos
                    heads_out = _masked_gqa(q, k_all, v_all, mask, attn.scaling, rep)

            attn_out = heads_out.transpose(1, 2).contiguous().view(1, L, self.num_heads * self.head_dim)
            attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
            h = fused_rmsnorm_bf16(
                attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps,
                residual=residual,
            )
            qkvg = q = k_tmp = v_tmp = k_all = v_all = heads_out = attn_out = gate_val = residual = hn = None

            residual = h
            hn = fused_rmsnorm_bf16(h, layer.pre_feedforward_layernorm._fused_w, layer.pre_feedforward_layernorm._fused_eps)
            if hasattr(layer.mlp, "gu_proj"):
                if L >= 32 and getattr(layer.mlp.gu_proj, "_can_int8_prefill", False):
                    gu_act = layer.mlp.gu_proj(hn, return_silu_mul_prefill=True)
                    mlp_out = layer.mlp.down_proj(gu_act)
                    gu_act = None
                else:
                    gu = layer.mlp.gu_proj(hn, return_fp16_prefill=(L >= 32))
                    mlp_out = (
                        layer.mlp.down_proj.forward_silu_mul_fused(gu)
                        if hasattr(layer.mlp.down_proj, "forward_silu_mul_fused")
                        else layer.mlp.down_proj(fused_silu_mul_bf16(gu))
                    )
                    gu = None
            else:
                mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn))
            h = fused_rmsnorm_bf16(
                mlp_out, layer.post_feedforward_layernorm._fused_w, layer.post_feedforward_layernorm._fused_eps,
                residual=residual,
            )
            hn = mlp_out = residual = None

        slot.seq_len = pos1
        last_h = fused_rmsnorm_bf16(h[:, -1:, :], lm.norm._fused_w, lm.norm._fused_eps)
        return self.project_logits(last_h)[0, 0]

    @torch.no_grad()
    def forward_batched_decode(
        self,
        input_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        slots: List[SlotKVCache],
        slot_lens: List[int],
        shared_prefix_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Amortized multi-request decode pass (`1 <= R <= 16` total rows across `B` active slots).

        All 208 Trellis2D weight GEMMs run ONCE per step in `trellis2d_r*_bf16_n16` (or `n8`),
        amortizing the 14.9 GB HBM weight read across all concurrent requests.
        Returns logits of shape `(R, vocab_size)`.
        """
        lm = self.model.language_model
        B_in, R = input_ids.shape
        assert B_in == 1 and sum(slot_lens) == R
        dev = input_ids.device

        h = _embed_ids(lm, input_ids)
        cos, sin = lm.rotary_emb(h, pos_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        rep = self.num_heads // self.num_kv_heads
        for i, layer in enumerate(lm.layers):
            residual = h
            hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)
            attn = layer.self_attn
            qkvg = attn.qkvg_proj(hn)
            qk_w = getattr(attn.qk_norm, "weight", None)
            qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
            k_tmp = torch.empty((1, self.num_kv_heads, R, self.head_dim), device=dev, dtype=slots[0].dtype)
            v_tmp = torch.empty((1, self.num_kv_heads, R, self.head_dim), device=dev, dtype=slots[0].dtype)
            q = fused_qkv_norm_rope_kv_bf16(
                qkvg, qk_w, cos, sin, k_tmp, v_tmp,
                self.num_heads, self.num_kv_heads,
                bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                eps=qk_eps, pos0=0,
            )
            gate_val = qkvg[:, :, -attn.qkvg_splits[-1] :]

            head_parts: List[torch.Tensor] = []
            off = 0
            for slot, r_i in zip(slots, slot_lens):
                pos0_s = slot.seq_len
                pos1_s = pos0_s + r_i
                qs = q[:, :, off : off + r_i, :]
                ks = k_tmp[:, :, off : off + r_i, :]
                vs = v_tmp[:, :, off : off + r_i, :]
                slot.write_layer(i, ks, vs, pos0_s)

                if slot.is_ring[i]:
                    k_all, v_all = slot.read_sliding_kv(i, pos1_s, pos0_s)
                else:
                    k_all, v_all = slot.read_full_kv(i, pos1_s, shared_prefix_cache=shared_prefix_cache)

                if r_i == 1:
                    out_s = F.scaled_dot_product_attention(
                        qs, k_all, v_all, is_causal=False, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                else:
                    kv_len = k_all.shape[2]
                    q_pos = torch.arange(pos0_s, pos1_s, device=dev, dtype=torch.long)[:, None]
                    k_start = pos1_s - kv_len
                    k_pos = torch.arange(k_start, pos1_s, device=dev, dtype=torch.long)[None, :]
                    if slot.is_ring[i] and self.sliding_window > 0:
                        mask_s = (k_pos <= q_pos) & (k_pos > (q_pos - self.sliding_window))
                    else:
                        mask_s = k_pos <= q_pos
                    out_s = F.scaled_dot_product_attention(
                        qs, k_all, v_all, attn_mask=mask_s, is_causal=False, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                head_parts.append(out_s)
                off += r_i

            heads_out = torch.cat(head_parts, dim=2) if len(head_parts) > 1 else head_parts[0]
            attn_out = heads_out.transpose(1, 2).contiguous().view(1, R, self.num_heads * self.head_dim)
            attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
            h = fused_rmsnorm_bf16(
                attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps,
                residual=residual,
            )

            residual = h
            hn = fused_rmsnorm_bf16(h, layer.pre_feedforward_layernorm._fused_w, layer.pre_feedforward_layernorm._fused_eps)
            if hasattr(layer.mlp, "gu_proj"):
                gu = layer.mlp.gu_proj(hn)
                mlp_out = (
                    layer.mlp.down_proj.forward_silu_mul_fused(gu)
                    if hasattr(layer.mlp.down_proj, "forward_silu_mul_fused")
                    else layer.mlp.down_proj(fused_silu_mul_bf16(gu))
                )
            else:
                mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn))
            h = fused_rmsnorm_bf16(
                mlp_out, layer.post_feedforward_layernorm._fused_w, layer.post_feedforward_layernorm._fused_eps,
                residual=residual,
            )

        for slot, r_i in zip(slots, slot_lens):
            slot.seq_len += r_i
        last_h = fused_rmsnorm_bf16(h, lm.norm._fused_w, lm.norm._fused_eps)
        return self.project_logits(last_h)[0]

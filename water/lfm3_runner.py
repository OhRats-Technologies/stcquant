"""First-party fused CUDA-graphed runner for LFM3-Omni-2B and d1-Omni-2B.

Built on `water.unified_runtime` and `water.lfm3_kernels`:
- Fuses width-7 gated short-conv (B*x, state shift, depthwise conv, C*y) into 1 kernel.
- Fuses QKV split + QK-RMSNorm + FP32 partial/full RoPE + static/ring KV scatter into 1 kernel.
- Uses `flash_decode_bf16` with sliding-window / ring support on sliding layers and full
  attention on full-attention layers.
- Fuses per-head sigmoid `gate_proj` dot product directly with attention output.
- Fuses sandwich `post_*_norm + residual add + next pre-norm` into 1 register-resident kernel.
- Vertically fuses `Q+K+V` (or `K+V`) and `w1+w3` + `forward_silu_mul_fused` on `w2`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.lfm3_kernels import (
    lfm3_attn_gate_dot,
    lfm3_post_norm_add_pre_norm,
    lfm3_qkv_norm_rope_kv,
    lfm3_short_conv_prefill,
    lfm3_short_conv_step,
)
from water.serving.flash_decode import flash_decode_bf16
from water.trellis2d import fused_rmsnorm_bf16, fused_silu_mul_bf16
from water.unified_runtime import (
    allocate_kv_caches,
    clear_fused_attrs,
    drop_fused_originals as _drop_fused_originals,
    fuse_vertical_group,
    precompute_rope_tables,
)


def can_use_lfm3_fast(model: nn.Module, text_cfg) -> bool:
    """Return True if `model` exposes an LFM3 text decoder supported by `Lfm3FastDecoder`."""
    if getattr(text_cfg, "model_type", "") not in ("lfm3", "lfm3_omni", "lfm3_vl"):
        return False
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(model, "lm_head"):
        return False
    lm = inner.language_model if hasattr(inner, "language_model") else inner
    if not all(hasattr(lm, a) for a in ("embed_tokens", "layers", "rotary_emb", "embedding_norm")):
        return False
    lt = list(getattr(text_cfg, "layer_types", ()))
    if not lt or any(t not in ("conv", "full_attention", "sliding_attention") for t in lt):
        return False
    if int(getattr(text_cfg, "conv_L_cache", 0)) != 7:
        return False
    n_h = int(getattr(text_cfg, "num_attention_heads", 0))
    n_kv = int(getattr(text_cfg, "num_key_value_heads", 0))
    hd = int(getattr(text_cfg, "head_dim", 0))
    if n_h <= 0 or n_kv <= 0 or n_h % n_kv != 0 or hd <= 0 or hd > 256:
        return False
    return True


def _resolve_lm(model: nn.Module) -> nn.Module:
    inner = model.model
    return inner.language_model if hasattr(inner, "language_model") else inner


def _compute_lfm3_rope_tables(
    rotary: nn.Module,
    text_cfg,
    max_seq_len: int,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Build FP32 `(max_seq_len, head_dim)` cos/sin tables per attention layer type."""
    cos_map: Dict[str, torch.Tensor] = {}
    sin_map: Dict[str, torch.Tensor] = {}
    head_dim = int(getattr(text_cfg, "head_dim", int(text_cfg.hidden_size) // int(text_cfg.num_attention_heads)))
    rope_params = getattr(text_cfg, "rope_parameters", None) or {}
    for lt in ("full_attention", "sliding_attention"):
        inv_name = f"{lt}_inv_freq"
        if not hasattr(rotary, inv_name):
            continue
        inv_f = getattr(rotary, inv_name)
        if inv_f is None or inv_f.is_meta:
            rp = rope_params.get(lt, {})
            theta = float(rp.get("rope_theta", 10000.0))
            partial = float(rp.get("partial_rotary_factor", 1.0))
            rope_angles = int(partial * head_dim) // 2
            freqs = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
            inv_f = torch.cat([freqs, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)])
        scaling = float(getattr(rotary, f"{lt}_attention_scaling", 1.0))
        c, s = precompute_rope_tables(inv_f, max_seq_len, device, torch.float32, attention_scaling=scaling)
        cos_map[lt] = c
        sin_map[lt] = s
    return cos_map, sin_map


class Lfm3FastDecoder:
    """Zero-overhead vertically-fused static-KV/state single-token decoder for LFM3/d1-Omni-2B."""

    def __init__(
        self,
        hf_model: nn.Module,
        text_cfg,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = hf_model
        self.lm = _resolve_lm(hf_model)
        self.lm_head = hf_model.lm_head
        self.layers = self.lm.layers
        self.tc = text_cfg
        self.device = device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)

        self.hidden_size = int(text_cfg.hidden_size)
        self.n_layers = int(len(self.layers))
        self.n_heads = int(text_cfg.num_attention_heads)
        self.n_kv_heads = int(text_cfg.num_key_value_heads)
        self.head_dim = int(getattr(text_cfg, "head_dim", self.hidden_size // self.n_heads))
        self.eps = float(getattr(text_cfg, "norm_eps", getattr(text_cfg, "rms_norm_eps", 1e-5)))
        self.sliding_window = int(getattr(text_cfg, "sliding_window", 256) or 0)
        self.use_sandwich_norm = bool(getattr(text_cfg, "use_sandwich_norm", True))
        self.layer_types = list(text_cfg.layer_types)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.q_bytes = self.n_heads * self.head_dim * 2
        self.kv_bytes = self.n_kv_heads * self.head_dim * 2

        self.fusion_stats = self._fuse_and_prepare()

        self.cos_tables, self.sin_tables = _compute_lfm3_rope_tables(
            self.lm.rotary_emb, text_cfg, self.max_seq_len, device
        )

        self.k_caches, self.v_caches, self.is_ring = allocate_kv_caches(
            self.layer_types,
            self.n_kv_heads,
            self.head_dim,
            self.max_seq_len,
            self.sliding_window,
            device,
            dtype,
        )

        self.conv_states: List[Optional[torch.Tensor]] = [
            torch.zeros((self.hidden_size, 6), device=device, dtype=dtype) if lt == "conv" else None
            for lt in self.layer_types
        ]

        # Static single-token workspaces (CUDA-Graph safe)
        self.ws_norm = torch.empty((1, 1, self.hidden_size), device=device, dtype=dtype)
        self.ws_conv_y = torch.empty((1, 1, self.hidden_size), device=device, dtype=dtype)
        self.ws_q = torch.empty((1, self.n_heads, 1, self.head_dim), device=device, dtype=dtype)
        self.ws_attn_gated = torch.empty((1, 1, self.n_heads * self.head_dim), device=device, dtype=dtype)
        self._tree_mask_u8 = torch.ones((1, 1), device=device, dtype=torch.uint8)

    def _fuse_and_prepare(self) -> Dict[str, int]:
        n_qkv = n_kv = n_gu = 0
        self.conv_w: List[Optional[torch.Tensor]] = []
        self.conv_b: List[Optional[torch.Tensor]] = []
        self.gate_w: List[Optional[torch.Tensor]] = []

        for li, layer in enumerate(self.layers):
            lt = self.layer_types[li]
            mlp = layer.feed_forward
            if fuse_vertical_group(mlp, ("w1", "w3"), "gu_proj", "gu_splits", delete_originals=False):
                n_gu += 1

            if lt == "conv":
                conv_mod = layer.conv
                self.conv_w.append(conv_mod.conv.weight.data.squeeze(1).to(self.device, dtype=self.dtype).contiguous())
                b = conv_mod.conv.bias
                self.conv_b.append(b.data.to(self.device, dtype=self.dtype).contiguous() if b is not None else None)
                self.gate_w.append(None)
            else:
                attn = layer.self_attn
                if fuse_vertical_group(attn, ("q_proj", "k_proj", "v_proj"), "qkv_proj", "qkv_splits", delete_originals=False):
                    n_qkv += 1
                elif fuse_vertical_group(attn, ("k_proj", "v_proj"), "kv_proj", "kv_splits", delete_originals=False):
                    n_kv += 1
                self.conv_w.append(None)
                self.conv_b.append(None)
                self.gate_w.append(attn.gate_proj.weight.data.to(self.device, dtype=self.dtype).contiguous())

        torch.cuda.empty_cache()
        stats = {"qkv": n_qkv, "kv": n_kv, "gu": n_gu}
        print(f"[lfm3-fast] Vertically fused {n_qkv} QKV, {n_kv} KV, {n_gu} w1+w3 layers", flush=True)
        return stats

    def drop_originals(self) -> bool:
        """Release original unfused sibling projections after graph capture succeeds."""
        dropped = False
        for li, layer in enumerate(self.layers):
            dropped |= _drop_fused_originals(layer.feed_forward, "gu_proj", ("w1", "w3"))
            if self.layer_types[li] != "conv":
                attn = layer.self_attn
                dropped |= _drop_fused_originals(attn, "qkv_proj", ("q_proj", "k_proj", "v_proj"))
                dropped |= _drop_fused_originals(attn, "kv_proj", ("k_proj", "v_proj"))
        if dropped:
            torch.cuda.empty_cache()
        return dropped

    def clear_fused(self) -> None:
        """Remove temporary fused attributes so HF fallback paths remain intact."""
        for li, layer in enumerate(self.layers):
            clear_fused_attrs(layer.feed_forward, ("gu_proj", "gu_splits"))
            if self.layer_types[li] != "conv":
                clear_fused_attrs(layer.self_attn, ("qkv_proj", "qkv_splits", "kv_proj", "kv_splits"))

    def reset_cache(self) -> None:
        for kc, vc in zip(self.k_caches, self.v_caches):
            if kc is not None:
                kc.zero_()
            if vc is not None:
                vc.zero_()
        for st in self.conv_states:
            if st is not None:
                st.zero_()

    @torch.no_grad()
    def step(
        self,
        tok_buf: torch.Tensor,
        pos0_i32: torch.Tensor,
        q_pos_i32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute one CUDA-Graph-capturable decode step at `pos0_i32` `(1,)`."""
        qp_i32 = pos0_i32 if q_pos_i32 is None else q_pos_i32
        h = self.lm.embed_tokens(tok_buf)  # (1, 1, H)
        hn = self.ws_norm

        # Pre-norm for layer 0
        hn.copy_(fused_rmsnorm_bf16(h, self.layers[0].operator_norm.weight, self.eps))

        for li in range(self.n_layers):
            layer = self.layers[li]
            lt = self.layer_types[li]

            if lt == "conv":
                conv_mod = layer.conv
                bcx = conv_mod.in_proj(hn)
                lfm3_short_conv_step(bcx, self.conv_states[li], self.conv_w[li], self.ws_conv_y, self.conv_b[li])
                op_out = conv_mod.out_proj(self.ws_conv_y)
            else:
                attn = layer.self_attn
                if hasattr(attn, "qkv_proj"):
                    qkv = attn.qkv_proj(hn)
                    q_p = qkv.data_ptr()
                    k_p = q_p + self.q_bytes
                    v_p = k_p + self.kv_bytes
                elif hasattr(attn, "kv_proj"):
                    qt = attn.q_proj(hn)
                    kv = attn.kv_proj(hn)
                    q_p = qt.data_ptr()
                    k_p = kv.data_ptr()
                    v_p = k_p + self.kv_bytes
                else:
                    qt = attn.q_proj(hn)
                    kt = attn.k_proj(hn)
                    vt = attn.v_proj(hn)
                    q_p, k_p, v_p = qt.data_ptr(), kt.data_ptr(), vt.data_ptr()

                kc = self.k_caches[li]
                vc = self.v_caches[li]
                lfm3_qkv_norm_rope_kv(
                    q_p, k_p, v_p,
                    attn.q_norm.weight, attn.k_norm.weight,
                    self.cos_tables[lt], self.sin_tables[lt],
                    pos0_i32,
                    self.ws_q, kc, vc,
                    is_ring=self.is_ring[li],
                    eps=self.eps,
                )
                sw = self.sliding_window if lt == "sliding_attention" else 0
                ao = flash_decode_bf16(
                    self.ws_q, kc, vc,
                    pos0_i32, qp_i32, self._tree_mask_u8,
                    self.attn_scale,
                    sliding_window=sw,
                    is_ring=self.is_ring[li],
                    num_splits=8,
                )
                lfm3_attn_gate_dot(ao, hn, self.gate_w[li], self.ws_attn_gated)
                op_out = attn.o_proj(self.ws_attn_gated)

            # Sandwich post-operator norm + residual add + ffn pre-norm (1 kernel)
            if self.use_sandwich_norm:
                lfm3_post_norm_add_pre_norm(
                    h, op_out, layer.post_operator_norm.weight, layer.ffn_norm.weight, hn, self.eps
                )
            else:
                h = h + op_out
                hn.copy_(fused_rmsnorm_bf16(h, layer.ffn_norm.weight, self.eps))

            mlp = layer.feed_forward
            if hasattr(mlp, "gu_proj"):
                gu = mlp.gu_proj(hn)
                if hasattr(mlp.w2, "forward_silu_mul_fused"):
                    ffn_out = mlp.w2.forward_silu_mul_fused(gu)
                else:
                    ffn_out = mlp.w2(fused_silu_mul_bf16(gu))
            else:
                ffn_out = mlp.w2(F.silu(mlp.w1(hn)) * mlp.w3(hn))

            next_norm_w = (
                self.layers[li + 1].operator_norm.weight
                if li + 1 < self.n_layers
                else self.lm.embedding_norm.weight
            )
            if self.use_sandwich_norm:
                lfm3_post_norm_add_pre_norm(
                    h, ffn_out, layer.post_ffn_norm.weight, next_norm_w, hn, self.eps
                )
            else:
                h = h + ffn_out
                hn.copy_(fused_rmsnorm_bf16(h, next_norm_w, self.eps))

        return self.lm_head(hn)

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward pass after vertical fusion (for KLD / Top-1 / PPL eval)."""
        B, T = input_ids.shape
        assert B == 1, f"Lfm3FastDecoder.forward_logits expects B=1, got {B}"
        h = self.lm.embed_tokens(input_ids)
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        n_rep = self.n_heads // self.n_kv_heads

        sliding_mask = None
        if self.sliding_window > 0 and T > self.sliding_window:
            idx = torch.arange(T, device=self.device)
            diff = idx[:, None] - idx[None, :]
            sliding_mask = ((diff >= 0) & (diff < self.sliding_window)).view(1, 1, T, T)

        for li in range(self.n_layers):
            layer = self.layers[li]
            lt = self.layer_types[li]
            hn = fused_rmsnorm_bf16(h, layer.operator_norm.weight, self.eps)

            if lt == "conv":
                bcx = layer.conv.in_proj(hn).view(T, 3 * self.hidden_size)
                y = lfm3_short_conv_prefill(bcx, self.conv_w[li], self.conv_b[li]).view(1, T, self.hidden_size)
                op_out = layer.conv.out_proj(y)
            else:
                attn = layer.self_attn
                if hasattr(attn, "qkv_proj"):
                    q, k, v = attn.qkv_proj(hn).split(attn.qkv_splits, dim=-1)
                elif hasattr(attn, "kv_proj"):
                    q = attn.q_proj(hn)
                    k, v = attn.kv_proj(hn).split(attn.kv_splits, dim=-1)
                else:
                    q, k, v = attn.q_proj(hn), attn.k_proj(hn), attn.v_proj(hn)
                q = fused_rmsnorm_bf16(q.view(1, T, self.n_heads, self.head_dim), attn.q_norm.weight, self.eps).transpose(1, 2)
                k = fused_rmsnorm_bf16(k.view(1, T, self.n_kv_heads, self.head_dim), attn.k_norm.weight, self.eps).transpose(1, 2)
                v = v.view(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

                cos = self.cos_tables[lt].index_select(0, pos).view(1, 1, T, self.head_dim)
                sin = self.sin_tables[lt].index_select(0, pos).view(1, 1, T, self.head_dim)
                half = self.head_dim // 2
                qf, kf = q.float(), k.float()
                q = (qf * cos + torch.cat([-qf[..., half:], qf[..., :half]], dim=-1) * sin).to(self.dtype)
                k = (kf * cos + torch.cat([-kf[..., half:], kf[..., :half]], dim=-1) * sin).to(self.dtype)

                if n_rep > 1:
                    k = k.repeat_interleave(n_rep, dim=1)
                    v = v.repeat_interleave(n_rep, dim=1)
                if lt == "sliding_attention" and sliding_mask is not None:
                    ao = F.scaled_dot_product_attention(q, k, v, attn_mask=sliding_mask, scale=self.attn_scale)
                else:
                    ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
                ao = ao.transpose(1, 2)  # (1, T, H_q, D)
                gate = torch.sigmoid(attn.gate_proj(hn)).unsqueeze(-1)
                op_out = attn.o_proj((ao * gate).reshape(1, T, self.n_heads * self.head_dim))

            if self.use_sandwich_norm:
                op_out = fused_rmsnorm_bf16(op_out, layer.post_operator_norm.weight, self.eps)
            h = h + op_out

            hn2 = fused_rmsnorm_bf16(h, layer.ffn_norm.weight, self.eps)
            mlp = layer.feed_forward
            if hasattr(mlp, "gu_proj"):
                gu = mlp.gu_proj(hn2)
                ffn_out = mlp.w2(fused_silu_mul_bf16(gu))
            else:
                ffn_out = mlp.w2(F.silu(mlp.w1(hn2)) * mlp.w3(hn2))
            if self.use_sandwich_norm:
                ffn_out = fused_rmsnorm_bf16(ffn_out, layer.post_ffn_norm.weight, self.eps)
            h = h + ffn_out

        return self.lm_head(fused_rmsnorm_bf16(h, self.lm.embedding_norm.weight, self.eps))


__all__ = ["Lfm3FastDecoder", "can_use_lfm3_fast"]

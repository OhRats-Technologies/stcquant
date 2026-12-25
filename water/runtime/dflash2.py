"""Exact DFlash-2 block-diffusion drafter and speculative decoding engine.

Supports both:
  - Muse-Glimmer-1.5-30B-assistant (5 layers, block_size=16, grouped dynamic conv, CandidateSelector)
  - RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers, block_size=8, standard sliding-window DFlash-2)

Includes optional CUDA Graph capture for zero-overhead parallel drafting.
"""
from __future__ import annotations

import json
import os
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from water.codecs.trellis2d import (
    fused_grouped_dynamic_conv_bf16,
    fused_qkv_norm2_rope_kv_bf16,
    fused_rmsnorm_bf16,
    fused_silu_mul_bf16,
    fused_top3_bf16,
)



# Optimal 16-node speculative verification tree for DFlash-2 (block_size=16):
#   0: root (anchor, depth 0)
#   1..9: main top-1 spine (depths 1..9)
#   10: 2nd-best at depth 1 (parent 0)
#   11: top-1 at depth 2 under node 10 (parent 10)
#   12: 3rd-best at depth 1 (parent 0)
#   13: 2nd-best at depth 2 under node 1 (parent 1)
#   14: top-1 at depth 3 under node 13 (parent 13)
#   15: 2nd-best at depth 3 under node 2 (parent 2)
TREE16_PARENTS: List[int] = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 10, 0, 1, 13, 2]
TREE16_DEPTHS: List[int]  = [ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1,  2, 1, 2,  3, 3]


def build_tree_ancestor_mask(parents: List[int], device: torch.device) -> torch.Tensor:
    """Return (L, L) bool tensor where mask[i, j] is True iff j is an ancestor of i (or j == i)."""
    L = len(parents)
    m = torch.zeros((L, L), dtype=torch.bool)
    for i in range(L):
        cur = i
        while cur >= 0:
            m[i, cur] = True
            cur = parents[cur]
    return m.to(device)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and x.shape[-1] >= 128 and (x.shape[-1] & 1) == 0:
            return fused_rmsnorm_bf16(x, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(orig_dtype) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 500000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _grouped_dynamic_conv(
    x: torch.Tensor,
    delta_kernel: torch.Tensor,
    base_kernel: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    B, L, D = x.shape
    K = base_kernel.shape[0]
    G = D // group_size
    xg = x.view(B, L, G, group_size)
    bk = base_kernel.view(1, 1, K, G, group_size)
    w = bk + delta_kernel.unsqueeze(-1)
    out = xg * w[:, :, 0]
    for tap in range(1, K):
        if tap < L:
            shifted = F.pad(xg[:, :-tap], (0, 0, 0, 0, tap, 0))
            out = out + shifted * w[:, :, tap]
    return out.reshape(B, L, D)


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.num_groups, bias=False)

    def prepare(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        proj = self.kernel_projection(h).view(*h.shape[:-1], 2, self.kernel_size, self.num_groups)
        return (
            fused_grouped_dynamic_conv_bf16(h, proj[..., 0, :, :], self.base_kernel[0], self.group_size),
            proj[..., 1, :, :],
        )

    def finish(self, h: torch.Tensor, post_dk: torch.Tensor) -> torch.Tensor:
        return fused_grouped_dynamic_conv_bf16(h, post_dk, self.base_kernel[1], self.group_size)


class DFlash2Attention(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg["hidden_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.sliding_window = cfg.get("sliding_window", 2048)

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg["rms_norm_eps"])
        self.k_norm = RMSNorm(self.head_dim, eps=cfg["rms_norm_eps"])

    def project_context_kv(
        self, ctx: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = ctx.shape
        if hasattr(self, "kv_proj"):
            kv = self.kv_proj(ctx)
            k_r, v_r = kv.split(self.kv_splits, dim=-1)
            k = k_r.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_r.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        else:
            k = self.k_proj(ctx).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(ctx).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k = _apply_rope(self.k_norm(k), cos_ctx, sin_ctx)
        return k, v

    def forward(
        self,
        h: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        k_ctx: Optional[torch.Tensor],
        v_ctx: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor] = None,
        flash_args: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    ) -> torch.Tensor:
        B, L, _ = h.shape
        if (
            flash_args is not None
            and k_ctx is not None
            and hasattr(self, "qkv_proj")
            and B == 1
            and self.head_dim == 128
            and h.dtype == torch.bfloat16
        ):
            from water.kv.flash_decode import flash_decode_bf16
            pos0_t, q_pos_t, tmask_u8, blk_base = flash_args
            qkv = self.qkv_proj(h)
            q = fused_qkv_norm2_rope_kv_bf16(
                qkv, self.q_norm.weight, self.k_norm.weight,
                cos_q, sin_q, k_ctx, v_ctx,
                self.num_heads, self.num_kv_heads, blk_base, eps=self.q_norm.eps,
            )
            attn_out = flash_decode_bf16(
                q, k_ctx, v_ctx, pos0_t, q_pos_t, tmask_u8,
                scale=self.head_dim ** -0.5,
                sliding_window=0,
                is_ring=False,
                num_splits=8,
                blk_base=blk_base,
            )
        else:
            if hasattr(self, "qkv_proj"):
                qkv = self.qkv_proj(h)
                q_r, k_r, v_r = qkv.split(self.qkv_splits, dim=-1)
                q = q_r.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
                k = k_r.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = v_r.view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
            else:
                q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(h).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(h).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = _apply_rope(self.q_norm(q), cos_q, sin_q)
            k = _apply_rope(self.k_norm(k), cos_q, sin_q)

            if flash_args is not None and k_ctx is not None:
                from water.kv.flash_decode import flash_decode_bf16
                pos0_t, q_pos_t, tmask_u8, blk_base = flash_args
                k_ctx[:, :, blk_base : blk_base + L, :].copy_(k)
                v_ctx[:, :, blk_base : blk_base + L, :].copy_(v)
                attn_out = flash_decode_bf16(
                    q, k_ctx, v_ctx, pos0_t, q_pos_t, tmask_u8,
                    scale=self.head_dim ** -0.5,
                    sliding_window=0,
                    is_ring=False,
                    num_splits=8,
                    blk_base=blk_base,
                )
            else:
                if k_ctx is not None and k_ctx.shape[2] > 0:
                    if attn_mask is not None and k_ctx.shape[2] == attn_mask.shape[-1]:
                        k_ctx[:, :, -L:, :].copy_(k)
                        v_ctx[:, :, -L:, :].copy_(v)
                        k, v = k_ctx, v_ctx
                    else:
                        k = torch.cat((k_ctx, k), dim=2)
                        v = torch.cat((v_ctx, v), dim=2)

                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.num_heads != self.num_kv_heads)
                )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class DFlash2MLP(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.gate_proj = nn.Linear(h, inter, bias=False)
        self.up_proj = nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "gu_proj"):
            gu = self.gu_proj(x)
            if hasattr(self.down_proj, "forward_silu_mul_fused"):
                return self.down_proj.forward_silu_mul_fused(gu)
            return self.down_proj(fused_silu_mul_bf16(gu))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int):
        super().__init__()
        df = cfg["dflash_config"]
        self.input_layernorm = RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.self_attn = DFlash2Attention(cfg, layer_idx)
        self.mlp = DFlash2MLP(cfg)
        has_conv = "conv_kernel_size" in df
        self.attention_conv = (
            GroupedDynamicCausalConv(
                cfg["hidden_size"],
                kernel_size=df["conv_kernel_size"],
                group_size=df.get("conv_group_size", 16),
            )
            if has_conv else None
        )
        self.mlp_conv = (
            GroupedDynamicCausalConv(
                cfg["hidden_size"],
                kernel_size=df["conv_kernel_size"],
                group_size=df.get("conv_group_size", 16),
            )
            if has_conv else None
        )

    def forward(
        self,
        h: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        k_ctx: Optional[torch.Tensor],
        v_ctx: Optional[torch.Tensor],
        attn_mask: Optional[torch.Tensor] = None,
        flash_args: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = None,
    ) -> torch.Tensor:
        residual = h
        hn = self.input_layernorm(h)
        if self.attention_conv is not None:
            hn, post_attn_dk = self.attention_conv.prepare(hn)
            attn_out = self.self_attn(hn, cos_q, sin_q, k_ctx, v_ctx, attn_mask=attn_mask, flash_args=flash_args)
            attn_out = self.attention_conv.finish(attn_out, post_attn_dk)
        else:
            attn_out = self.self_attn(hn, cos_q, sin_q, k_ctx, v_ctx, attn_mask=attn_mask, flash_args=flash_args)
        h = residual + attn_out

        residual = h
        hn = self.post_attention_layernorm(h)
        if self.mlp_conv is not None:
            hn, post_mlp_dk = self.mlp_conv.prepare(hn)
            mlp_out = self.mlp(hn)
            mlp_out = self.mlp_conv.finish(mlp_out, post_mlp_dk)
        else:
            mlp_out = self.mlp(hn)
        h = residual + mlp_out
        return h


class CandidateSelector(nn.Module):
    """DFlash-2 bilinear predecessor/hidden/candidate Markov path selector."""

    def __init__(self, hidden_size: int, vocab_size: int, rank: int = 256, top_k: int = 16):
        super().__init__()
        self.top_k = top_k
        self.hidden_projection = nn.Linear(hidden_size, rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank))

    @torch.no_grad()
    def select_path_tensor(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_tok_t: torch.Tensor,
    ) -> torch.Tensor:
        L = unary_logits.shape[0]
        top_vals, top_ids = torch.topk(unary_logits[1:].float(), k=self.top_k, dim=-1)
        proj_h = self.hidden_projection(hidden_states[1:]).float()
        succ_all = F.embedding(top_ids, self.successor_codebook).float()  # (L-1, top_k, rank)
        pred = anchor_tok_t.reshape(1)
        out_list = []
        for i in range(L - 1):
            pred_vec = F.embedding(pred, self.predecessor_codebook).float()[0]  # (rank,)
            ctx = pred_vec * proj_h[i]
            scores = top_vals[i] + torch.mv(succ_all[i], ctx)
            best_idx = scores.argmax(dim=0, keepdim=True)
            pred = top_ids[i].gather(0, best_idx)
            out_list.append(pred)
        return torch.cat(out_list, dim=0)

    @torch.no_grad()
    def select_path(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token: int,
    ) -> List[int]:
        pred = torch.tensor(anchor_token, device=unary_logits.device, dtype=torch.long)
        return [int(x) for x in self.select_path_tensor(unary_logits, hidden_states, pred).tolist()]


class DFlash2DraftModel(nn.Module):
    """Unified 5-layer DFlash-2 drafter with static KV cache and CUDA Graph capture."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        df = cfg["dflash_config"]
        self.block_size = int(df["block_size"])
        self.mask_token_id = int(df["mask_token_id"])
        self.target_layer_ids = [int(x) for x in df["target_layer_ids"]]
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.is_causal = False  # DFlash-2 block diffusion attends bidirectionally across the draft block
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])

        in_fc = cfg["hidden_size"] * len(self.target_layer_ids)
        self.fc = nn.Linear(in_fc, cfg["hidden_size"], bias=False)
        self.hidden_norm = RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        self.layers = nn.ModuleList(
            [DFlash2DecoderLayer(cfg, i) for i in range(cfg["num_hidden_layers"])]
        )
        self.norm = RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])
        rope_theta = cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 500000.0))
        self.rotary_emb = RotaryEmbedding(cfg["head_dim"], theta=rope_theta)
        self.candidate_selector = (
            CandidateSelector(
                hidden_size=cfg["hidden_size"],
                vocab_size=cfg["vocab_size"],
                rank=int(df["selector_rank"]),
                top_k=int(df.get("selector_top_k", 16)),
            )
            if "selector_rank" in df else None
        )

        # Static preallocated context KV buffers (lazy allocated on first reset_cache)
        self._k_buf: List[torch.Tensor] = []
        self._v_buf: List[torch.Tensor] = []
        self._ctx_len: int = 0
        self._buf_cap: int = self.sliding_window
        self._graph: Optional[torch.cuda.CUDAGraph] = None

    def fuse_layers(self) -> Tuple[int, int]:
        """Vertically fuse [q, k, v] -> qkv_proj, [k, v] -> kv_proj, and [gate, up] -> gu_proj."""
        from water.codecs.trellis2d import Trellis2DLinear
        n_qkv = 0
        n_gu = 0
        for layer in self.layers:
            attn = layer.self_attn
            qkv_mods = [attn.q_proj, attn.k_proj, attn.v_proj]
            if Trellis2DLinear.can_fuse_vertical(qkv_mods):
                attn.qkv_proj = Trellis2DLinear.fuse_vertical(qkv_mods)
                attn.qkv_splits = [m.N for m in qkv_mods]
                attn.kv_proj = Trellis2DLinear.fuse_vertical([attn.k_proj, attn.v_proj])
                attn.kv_splits = [attn.k_proj.N, attn.v_proj.N]
                del attn.q_proj, attn.k_proj, attn.v_proj
                n_qkv += 1
            mlp = layer.mlp
            gu_mods = [mlp.gate_proj, mlp.up_proj]
            if Trellis2DLinear.can_fuse_vertical(gu_mods):
                mlp.gu_proj = Trellis2DLinear.fuse_vertical(gu_mods)
                mlp.gu_splits = [m.N for m in gu_mods]
                del mlp.gate_proj, mlp.up_proj
                n_gu += 1
        return n_qkv, n_gu

    def _ensure_buffers(self, device: torch.device, dtype: torch.dtype):
        if not self._k_buf:
            tot_cap = self._buf_cap + self.block_size
            self._k_buf = [
                torch.zeros((1, self.num_kv_heads, tot_cap, self.head_dim), device=device, dtype=dtype)
                for _ in range(len(self.layers))
            ]
            self._v_buf = [
                torch.zeros((1, self.num_kv_heads, tot_cap, self.head_dim), device=device, dtype=dtype)
                for _ in range(len(self.layers))
            ]

    def reset_cache(self):
        self._ctx_len = 0

    @torch.no_grad()
    def ingest_target_features(self, target_hidden_concat: torch.Tensor):
        L_new = target_hidden_concat.shape[1]
        if L_new == 0:
            return
        dev = target_hidden_concat.device
        dtype = target_hidden_concat.dtype
        self._ensure_buffers(dev, dtype)

        if getattr(self, "_ingest_graph", None) is not None and L_new <= 8:
            self._g_ing_h[:, :L_new, :].copy_(target_hidden_concat)
            pos_real = torch.arange(self._ctx_len, self._ctx_len + L_new, device=dev, dtype=torch.long)
            self._g_ing_pos[:L_new].copy_(pos_real)
            self._g_ing_slots[:L_new].copy_(pos_real % self._buf_cap)
            if L_new < 8:
                dummy_slot = (self._ctx_len + L_new) % self._buf_cap
                self._g_ing_pos[L_new:].fill_(self._ctx_len + L_new)
                self._g_ing_slots[L_new:].fill_(dummy_slot)
            self._ingest_graph.replay()
            self._ctx_len += L_new
            return

        ctx = self.hidden_norm(self.fc(target_hidden_concat))
        pos = torch.arange(self._ctx_len, self._ctx_len + L_new, device=dev, dtype=torch.long)
        cos, sin = self.rotary_emb(pos, ctx.dtype)

        slots = (pos % self._buf_cap)
        for i, layer in enumerate(self.layers):
            k_new, v_new = layer.self_attn.project_context_kv(ctx, cos, sin)
            self._k_buf[i].index_copy_(2, slots, k_new)
            self._v_buf[i].index_copy_(2, slots, v_new)
        self._ctx_len += L_new

    @torch.no_grad()
    def capture_draft_graph(
        self,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        use_selector: bool = False,
    ):
        """Capture the entire 5-layer parallel draft + lm_head + argmax into ONE CUDAGraph."""
        self._ensure_buffers(device, dtype)
        B_sz = self.block_size
        self._g_tok_ids = torch.full((1, B_sz), self.mask_token_id, device=device, dtype=torch.long)
        self._g_pos_ids = torch.arange(0, B_sz, device=device, dtype=torch.long)
        self._g_arange_B = torch.arange(0, B_sz, device=device, dtype=torch.long)
        self._g_valid_ctx_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._g_q_pos_i32 = torch.arange(0, B_sz, device=device, dtype=torch.int32)
        self._g_blk_mask_u8 = (
            torch.tril(torch.ones((B_sz, B_sz), device=device, dtype=torch.uint8))
            if self.is_causal
            else torch.ones((B_sz, B_sz), device=device, dtype=torch.uint8)
        )
        use_flash_draft = (self.head_dim == 128 and dtype == torch.bfloat16)
        self._g_use_flash = use_flash_draft
        if not use_flash_draft:
            self._g_mask = torch.zeros((1, 1, B_sz, self._buf_cap + B_sz), device=device, dtype=torch.bool)
            self._g_mask[:, :, :, self._buf_cap :] = self._g_blk_mask_u8.bool()
        else:
            self._g_mask = None

        tree_only = (B_sz == 16 and not (use_selector and self.candidate_selector is not None))
        self._g_tree_only = tree_only
        self._g_cpu_embed = bool(getattr(embed_fn, "_is_cpu_embed", False))
        self._g_embed_fn = embed_fn if self._g_cpu_embed else None
        if self._g_cpu_embed:
            emb_dim = int(getattr(embed_fn, "_emb_dim", self.hidden_size))
            self._g_tok_ids_cpu = torch.full((1, B_sz), self.mask_token_id, dtype=torch.long)
            self._g_emb_buf = torch.empty((1, B_sz, emb_dim), device=device, dtype=dtype)
        else:
            self._g_tok_ids_cpu = None
            self._g_emb_buf = None

        def _body():
            h = self._g_emb_buf if self._g_cpu_embed else embed_fn(self._g_tok_ids)
            cos_q, sin_q = self.rotary_emb(self._g_pos_ids, h.dtype)
            fargs = (self._g_valid_ctx_i32, self._g_q_pos_i32, self._g_blk_mask_u8, self._buf_cap) if use_flash_draft else None
            for i, layer in enumerate(self.layers):
                h = layer(h, cos_q, sin_q, self._k_buf[i], self._v_buf[i], attn_mask=self._g_mask, flash_args=fargs)
            h_norm = self.norm(h)
            if tree_only:
                logits_9 = lm_head_fn(h_norm[:, 1:10, :].contiguous())[0]
                top3 = fused_top3_bf16(logits_9)
                sel_out = top3[:, 0]
            else:
                logits = lm_head_fn(h_norm)[0]
                top3 = fused_top3_bf16(logits[1:]) if logits.dtype == torch.bfloat16 else torch.topk(logits[1:], k=3, dim=-1).indices
                sel_out = (
                    self.candidate_selector.select_path_tensor(logits, h_norm[0], self._g_tok_ids[0, 0])
                    if (use_selector and self.candidate_selector is not None)
                    else top3[:, 0]
                )
            return top3, sel_out

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = _body()
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._g_top3, self._g_sel_out = _body()
        torch.cuda.synchronize(device)
        self._graph = g
        self._graph_use_selector = bool(use_selector and self.candidate_selector is not None)

        # Capture B=8 ingest_target_features CUDA Graph (covers 95%+ of speculative steps!)
        fc_in = self.fc.K if hasattr(self.fc, "K") else self.fc.in_features
        self._g_ing_h = torch.zeros((1, 8, fc_in), device=device, dtype=dtype)
        self._g_ing_pos = torch.arange(0, 8, device=device, dtype=torch.long)
        self._g_ing_slots = torch.arange(0, 8, device=device, dtype=torch.long)

        def _ingest_body():
            ctx = self.hidden_norm(self.fc(self._g_ing_h))
            cos_i, sin_i = self.rotary_emb(self._g_ing_pos, ctx.dtype)
            for i, layer in enumerate(self.layers):
                k_new, v_new = layer.self_attn.project_context_kv(ctx, cos_i, sin_i)
                self._k_buf[i].index_copy_(2, self._g_ing_slots, k_new)
                self._v_buf[i].index_copy_(2, self._g_ing_slots, v_new)

        s_ing = torch.cuda.Stream(device=device)
        s_ing.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s_ing):
            for _ in range(3):
                _ingest_body()
        torch.cuda.current_stream(device).wait_stream(s_ing)
        torch.cuda.synchronize(device)

        g_ing = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_ing):
            _ingest_body()
        torch.cuda.synchronize(device)
        self._ingest_graph = g_ing

    @torch.no_grad()
    def draft_block(
        self,
        anchor_token: int,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        use_selector: bool = False,
    ) -> List[int]:
        B_sz = self.block_size
        if (
            self._graph is not None
            and not getattr(self, "_g_tree_only", False)
            and (bool(use_selector) == bool(getattr(self, "_graph_use_selector", False)) or not use_selector)
        ):
            self._g_tok_ids[0, 0] = anchor_token
            if self._g_cpu_embed:
                self._g_tok_ids_cpu[0, 0] = anchor_token
                self._g_emb_buf.copy_(self._g_embed_fn(self._g_tok_ids_cpu), non_blocking=True)
            torch.add(self._g_arange_B, self._ctx_len, out=self._g_pos_ids)
            valid_ctx = min(self._ctx_len, self._buf_cap)
            if self._g_use_flash:
                self._g_valid_ctx_i32.fill_(valid_ctx)
            elif valid_ctx < self._buf_cap:
                self._g_mask[:, :, :, :valid_ctx] = True
                self._g_mask[:, :, :, valid_ctx : self._buf_cap] = False
            else:
                self._g_mask[:, :, :, : self._buf_cap] = True
            self._graph.replay()
            out_t = self._g_sel_out if use_selector else self._g_top3[:, 0]
            return [int(x) for x in out_t.tolist()]

        dev = next(self.parameters()).device
        tok_ids = torch.full((1, B_sz), self.mask_token_id, device=dev, dtype=torch.long)
        tok_ids[0, 0] = anchor_token
        h = embed_fn(tok_ids)
        pos = torch.arange(self._ctx_len, self._ctx_len + B_sz, device=dev, dtype=torch.long)
        cos_q, sin_q = self.rotary_emb(pos, h.dtype)
        valid_ctx = min(self._ctx_len, self._buf_cap)
        attn_mask = None
        if self.is_causal:
            kv_len = (valid_ctx if valid_ctx > 0 else 0) + B_sz
            attn_mask = torch.zeros((1, 1, B_sz, kv_len), device=dev, dtype=torch.bool)
            if valid_ctx > 0:
                attn_mask[:, :, :, :valid_ctx] = True
            attn_mask[:, :, :, kv_len - B_sz :] = torch.tril(
                torch.ones((B_sz, B_sz), device=dev, dtype=torch.bool)
            )
        for i, layer in enumerate(self.layers):
            kc = self._k_buf[i][:, :, :valid_ctx, :] if (self._k_buf and valid_ctx > 0) else None
            vc = self._v_buf[i][:, :, :valid_ctx, :] if (self._k_buf and valid_ctx > 0) else None
            h = layer(h, cos_q, sin_q, kc, vc, attn_mask=attn_mask)
        h_norm = self.norm(h)
        logits = lm_head_fn(h_norm)[0]
        if use_selector and self.candidate_selector is not None:
            return self.candidate_selector.select_path(logits, h_norm[0], anchor_token)
        return [int(x) for x in logits[1:].argmax(dim=-1).tolist()]


    @torch.no_grad()
    def draft_tree(
        self,
        anchor_token: int,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> List[int]:
        """Return 16 token IDs matching TREE16_PARENTS / TREE16_DEPTHS from one parallel draft."""
        assert self.block_size == 16
        if self._graph is not None:
            self._g_tok_ids[0, 0] = anchor_token
            if self._g_cpu_embed:
                self._g_tok_ids_cpu[0, 0] = anchor_token
                self._g_emb_buf.copy_(self._g_embed_fn(self._g_tok_ids_cpu), non_blocking=True)
            torch.add(self._g_arange_B, self._ctx_len, out=self._g_pos_ids)
            valid_ctx = min(self._ctx_len, self._buf_cap)
            if self._g_use_flash:
                self._g_valid_ctx_i32.fill_(valid_ctx)
            elif valid_ctx < self._buf_cap:
                self._g_mask[:, :, :, :valid_ctx] = True
                self._g_mask[:, :, :, valid_ctx : self._buf_cap] = False
            else:
                self._g_mask[:, :, :, : self._buf_cap] = True
            self._graph.replay()
            top3 = self._g_top3[:9].tolist()
        else:
            dev = next(self.parameters()).device
            tok_ids = torch.full((1, 16), self.mask_token_id, device=dev, dtype=torch.long)
            tok_ids[0, 0] = anchor_token
            h = embed_fn(tok_ids)
            pos = torch.arange(self._ctx_len, self._ctx_len + 16, device=dev, dtype=torch.long)
            cos_q, sin_q = self.rotary_emb(pos, h.dtype)
            valid_ctx = min(self._ctx_len, self._buf_cap)
            for i, layer in enumerate(self.layers):
                kc = self._k_buf[i][:, :, :valid_ctx, :] if (self._k_buf and valid_ctx > 0) else None
                vc = self._v_buf[i][:, :, :valid_ctx, :] if (self._v_buf and valid_ctx > 0) else None
                h = layer(h, cos_q, sin_q, kc, vc)
            logits = lm_head_fn(self.norm(h))[0]
            top3 = torch.topk(logits[1:10], k=3, dim=-1).indices.tolist()

        # Map into TREE16 layout:
        # 0: anchor | 1..9: spine top1[0..8] | 10: top3[0][1] | 11: top3[1][0] | 12: top3[0][2]
        # 13: top3[1][1] | 14: top3[2][0] | 15: top3[2][1]
        return [
            anchor_token,
            top3[0][0], top3[1][0], top3[2][0], top3[3][0], top3[4][0],
            top3[5][0], top3[6][0], top3[7][0], top3[8][0],
            top3[0][1], top3[1][0], top3[0][2],
            top3[1][1], top3[2][0],
            top3[2][1],
        ]

    @classmethod
    def from_pretrained_bf16(cls, model_dir: str, device: torch.device) -> "DFlash2DraftModel":
        with open(os.path.join(model_dir, "config.json")) as f:
            cfg = json.load(f)
        model = cls(cfg).to(dtype=torch.bfloat16)
        sf_path = os.path.join(model_dir, "model.safetensors")
        sd = {}
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"DFlash2DraftModel missing keys: {missing}")
        if unexpected:
            raise RuntimeError(f"DFlash2DraftModel unexpected keys: {unexpected}")
        return model.to(device).eval()

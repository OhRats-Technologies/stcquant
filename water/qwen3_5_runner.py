"""Vertically-fused static-cache runner for Qwen3.5 (0.8B/2B/4B/9B): CUDA-graphed decode and chunked prefill.

`step` and `prefill` share one forward body and the same kernels, which take one token or a chunk.
The recurrence is sequential: its kernel walks the tokens with the state held in registers.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from water.qwen3_5_kernels import Qwen35Kernels
from water.serving.flash_decode import flash_decode_bf16
from water.trellis2d import (
    Trellis2DLinear,
    fused_rmsnorm_bf16,
    fused_sigmoid_mul_bf16,
    fused_silu_mul_bf16,
)



def image_positions(ids: Sequence[int], image_token_id: int, grids: Sequence[Tuple[int, int]]) -> torch.Tensor:
    """Rotary positions `(3, len(ids))` for time, height and width.

    Text advances all three together. The slots of an image with `(h, w)` merged patches share one time
    and take the row and column as height and width. The text after it continues from the largest
    position used, so an image advances the sequence by max(h, w) and not by h * w.
    """
    out = torch.empty((3, len(ids)), dtype=torch.long)
    pos = i = 0
    left = list(grids)
    while i < len(ids):
        if ids[i] != image_token_id:
            out[:, i] = pos
            pos, i = pos + 1, i + 1
            continue
        if not left:
            raise ValueError("The prompt has more image slots than the attached images.")
        h, w = left.pop(0)
        n = h * w
        if i + n > len(ids) or any(t != image_token_id for t in ids[i : i + n]):
            raise ValueError(f"The prompt has fewer image slots than the {h}x{w} image needs.")
        cell = torch.arange(n)
        out[:, i : i + n] = pos + torch.stack([torch.zeros_like(cell), cell // w, cell % w])
        pos, i = pos + max(h, w), i + n
    if left:
        raise ValueError(f"{len(left)} attached images have no slots in the prompt.")
    return out


def prefill_chunks(n: int, largest: int) -> Iterator[int]:
    """Split `n` tokens into powers of two, so that few block shapes are ever compiled."""
    size = 1 << (largest.bit_length() - 1)
    while n:
        while size > n:
            size >>= 1
        yield size
        n -= size


def can_use_qwen35_fast(model: nn.Module, text_cfg) -> bool:
    """Return True when the model matches the parameterized Qwen3.5 GDN+GQA kernel geometry."""
    if getattr(text_cfg, "model_type", "") not in ("qwen3_5_text", "qwen3_5"):
        return False
    lin_kh = int(getattr(text_cfg, "linear_num_key_heads", 0))
    lin_vh = int(getattr(text_cfg, "linear_num_value_heads", 0))
    attn_h = int(getattr(text_cfg, "num_attention_heads", 0))
    attn_hkv = int(getattr(text_cfg, "num_key_value_heads", 0))
    rp = getattr(text_cfg, "rope_parameters", None) or {}
    partial = float(rp.get("partial_rotary_factor", 0.25))
    return (
        lin_kh > 0
        and lin_vh > 0
        and lin_vh <= 256
        and (lin_vh % lin_kh == 0)
        and int(getattr(text_cfg, "linear_key_head_dim", 0)) == 128
        and int(getattr(text_cfg, "linear_value_head_dim", 0)) == 128
        and int(getattr(text_cfg, "linear_conv_kernel_dim", 0)) == 4
        and attn_h > 0
        and attn_hkv > 0
        and (attn_h % attn_hkv == 0)
        and int(getattr(text_cfg, "head_dim", 0)) == 256
        and int(256 * partial) == 64
        and hasattr(model, "lm_head")
        and hasattr(model, "model")
        and hasattr(model.model, "language_model")
    )


def _row_stride(t: torch.Tensor) -> int:
    """Elements between two tokens of `t` `(1, n, C)`, which may be a slice of a wider projection."""
    return t.stride(1)


class _Workspace:
    """Intermediate results of `n` tokens, token first."""

    def __init__(self, dec: "Qwen35FastDecoder", n: int) -> None:
        def buf(*shape: int, dtype: torch.dtype = dec.dtype) -> torch.Tensor:
            return torch.empty(shape, device=dec.device, dtype=dtype)

        self.ab = buf(n, 2 * dec.gdn_hv)
        self.gdn_q = buf(n, dec.gdn_kd)
        self.gdn_k = buf(n, dec.gdn_kd)
        self.gdn_v = buf(n, dec.gdn_vd)
        self.gdn_beta = buf(n, dec.gdn_hv)
        self.gdn_g = buf(n, dec.gdn_hv, dtype=torch.float32)
        self.gdn_out = buf(1, n, dec.gdn_vd)
        self.attn_q = buf(n, dec.attn_h, 256)
        self.attn_gate = buf(1, n, dec.attn_qd)


class Qwen35FastDecoder:
    """Vertically-fused static-KV decoder for Qwen3.5."""

    def __init__(
        self,
        hf_model: nn.Module,
        text_cfg,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model = hf_model
        self.lm = hf_model.model.language_model
        self.lm_head = hf_model.lm_head
        self.layers = self.lm.layers
        self.tc = text_cfg
        self.device = device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)
        self.hidden_size = int(text_cfg.hidden_size)
        self.gdn_hk = int(text_cfg.linear_num_key_heads)
        self.gdn_hv = int(text_cfg.linear_num_value_heads)
        self.gdn_kd = self.gdn_hk * 128
        self.gdn_vd = self.gdn_hv * 128
        self.gdn_c = 2 * self.gdn_kd + self.gdn_vd
        self.attn_h = int(text_cfg.num_attention_heads)
        self.attn_hkv = int(text_cfg.num_key_value_heads)
        self.attn_qd = self.attn_h * 256
        self.attn_kvd = self.attn_hkv * 256
        self.eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))
        self.layer_types = list(text_cfg.layer_types)
        self.attn_scale = 1.0 / math.sqrt(256.0)
        self.gdn_q_scale = 1.0 / math.sqrt(128.0)
        self.kernels = Qwen35Kernels(device)

        self.gdn_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.attn_layers = [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]
        self.gdn_idx = {li: gi for gi, li in enumerate(self.gdn_layers)}
        self.attn_idx = {li: ai for ai, li in enumerate(self.attn_layers)}

        self.fusion_stats = self._fuse_and_prefold()

        # One row of rotary angles per cache position. Text uses the position itself; images need
        # `set_positions`, which rewrites the rows in place because the decode graph holds the address.
        rope = text_cfg.rope_parameters
        rot_dim = int(256 * float(rope.get("partial_rotary_factor", 0.25)))
        self.inv_freq = 1.0 / (
            float(rope["rope_theta"]) ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim)
        )
        self.mrope_section = [int(x) for x in rope.get("mrope_section", (11, 11, 10))]
        self.cos_table = torch.empty((self.max_seq_len, rot_dim), device=device, dtype=torch.float32)
        self.sin_table = torch.empty_like(self.cos_table)
        self._text_positions = False
        self.set_positions(None)

        # K and V rows of every attention layer in one tensor, indexed by position in dimension 1.
        hkv, n_attn = self.attn_hkv, len(self.attn_layers)
        self.attention_kv = torch.zeros((2 * n_attn * hkv, self.max_seq_len, 256), device=device, dtype=dtype)
        blocks = [self.attention_kv[i * hkv : (i + 1) * hkv].unsqueeze(0) for i in range(2 * n_attn)]
        self.k_caches, self.v_caches = blocks[0::2], blocks[1::2]

        # Static GDN states for linear-attention layers
        n_gdn = len(self.gdn_layers)
        self.gdn_conv_state = torch.zeros((n_gdn, self.gdn_c, 4), device=device, dtype=dtype)
        self.gdn_rec_state = torch.zeros((n_gdn, self.gdn_hv, 128, 128), device=device, dtype=torch.float32)

        self._step_ws = _Workspace(self, 1)  # fixed addresses for the decode graph
        self._positions = torch.arange(self.max_seq_len, device=device, dtype=torch.int32)
        self._causal_masks: Dict[int, torch.Tensor] = {}
        self.queries_per_block = 1  # prompt tokens that share one pass over the keys

    def _causal_mask(self, n: int) -> torch.Tensor:
        if n not in self._causal_masks:
            self._causal_masks[n] = torch.ones((n, n), device=self.device, dtype=torch.uint8).tril_().contiguous()
        return self._causal_masks[n]

    def set_positions(self, positions: Optional[torch.Tensor]) -> None:
        """Rotary positions `(3, n)` of the first `n` cache rows; later rows continue as text. None is text only."""
        if positions is None and self._text_positions:
            return
        rows = torch.arange(self.max_seq_len, device=self.device).expand(3, -1).clone()
        if positions is not None:
            n = positions.shape[1]
            rows[:, n:] += int(positions.max()) + 1 - n
            rows[:, :n] = positions.to(self.device)
        freqs = rows[0].float().unsqueeze(1) * self.inv_freq
        for axis in (1, 2):  # interleaved as time, height, width, time, ...
            idx = slice(axis, 3 * self.mrope_section[axis], 3)
            freqs[:, idx] = rows[axis].float().unsqueeze(1) * self.inv_freq[idx]
        angles = torch.cat([freqs, freqs], dim=-1)
        torch.cos(angles, out=self.cos_table)
        torch.sin(angles, out=self.sin_table)
        self._text_positions = positions is None

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        """State that cannot be rolled back by position. The attention cache is append-only."""
        return self.gdn_conv_state, self.gdn_rec_state

    def _fuse_and_prefold(self) -> Dict[str, int]:
        dev = self.device
        n_gu, n_qkv, n_qkvz = 0, 0, 0

        def fold_norm_bf16(mod) -> torch.Tensor:
            return (1.0 + mod.weight.data.float()).to(dev, dtype=self.dtype).contiguous()

        def fold_norm_f32(mod) -> torch.Tensor:
            return (1.0 + mod.weight.data.float()).to(dev, dtype=torch.float32).contiguous()

        self.in_norms: List[torch.Tensor] = []
        self.post_norms: List[torch.Tensor] = []
        self.final_norm = fold_norm_bf16(self.lm.norm)

        self.gdn_ab_w: Dict[int, torch.Tensor] = {}
        self.gdn_conv_w: Dict[int, torch.Tensor] = {}
        self.gdn_A_log: Dict[int, torch.Tensor] = {}
        self.gdn_dt_bias: Dict[int, torch.Tensor] = {}
        self.gdn_norm_w: Dict[int, torch.Tensor] = {}
        self.attn_q_norm: Dict[int, torch.Tensor] = {}
        self.attn_k_norm: Dict[int, torch.Tensor] = {}

        for li, layer in enumerate(self.layers):
            self.in_norms.append(fold_norm_bf16(layer.input_layernorm))
            self.post_norms.append(fold_norm_bf16(layer.post_attention_layernorm))

            mlp = layer.mlp
            if hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
                mods = [mlp.gate_proj, mlp.up_proj]
                if Trellis2DLinear.can_fuse_vertical(mods):
                    mlp.gu_proj = Trellis2DLinear.fuse_vertical(mods)
                    del mlp.gate_proj, mlp.up_proj
                    n_gu += 1

            if self.layer_types[li] == "linear_attention":
                gdn = layer.linear_attn
                if hasattr(gdn, "in_proj_qkv") and hasattr(gdn, "in_proj_z"):
                    mods = [gdn.in_proj_qkv, gdn.in_proj_z]
                    if Trellis2DLinear.can_fuse_vertical(mods):
                        gdn.qkvz_proj = Trellis2DLinear.fuse_vertical(mods)
                        del gdn.in_proj_qkv, gdn.in_proj_z
                        n_qkvz += 1
                self.gdn_ab_w[li] = torch.cat(
                    [gdn.in_proj_a.weight.data, gdn.in_proj_b.weight.data], dim=0
                ).to(dev, dtype=self.dtype).contiguous()
                self.gdn_conv_w[li] = gdn.conv1d.weight.data.squeeze(1).to(dev, dtype=self.dtype).contiguous()
                self.gdn_A_log[li] = gdn.A_log.data.to(dev, dtype=torch.float32).contiguous()
                self.gdn_dt_bias[li] = gdn.dt_bias.data.to(dev, dtype=torch.float32).contiguous()
                self.gdn_norm_w[li] = gdn.norm.weight.data.to(dev, dtype=torch.float32).contiguous()
            else:
                attn = layer.self_attn
                if hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
                    mods = [attn.q_proj, attn.k_proj, attn.v_proj]
                    if Trellis2DLinear.can_fuse_vertical(mods):
                        attn.qkv_proj = Trellis2DLinear.fuse_vertical(mods)
                        del attn.q_proj, attn.k_proj, attn.v_proj
                        n_qkv += 1
                self.attn_q_norm[li] = fold_norm_f32(attn.q_norm)
                self.attn_k_norm[li] = fold_norm_f32(attn.k_norm)

        torch.cuda.empty_cache()
        stats = {"gu": n_gu, "qkv": n_qkv, "qkvz": n_qkvz}
        print(
            f"[qwen35-fast] Vertically fused {n_gu} Gate+Up, {n_qkv} attn QKV, {n_qkvz} GDN QKVZ layers",
            flush=True,
        )
        return stats

    def reset_cache(self) -> None:
        self.attention_kv.zero_()
        self.gdn_conv_state.zero_()
        self.gdn_rec_state.zero_()

    @torch.no_grad()
    def step(self, tok_buf: torch.Tensor, pos0_i32: torch.Tensor) -> torch.Tensor:
        """Execute one CUDA-graph-capturable decode step for `tok_buf` `(1, 1)` at `pos0_i32` `(1,)`."""
        return self.lm_head(self._forward(self.lm.embed_tokens(tok_buf), pos0_i32, self._step_ws))

    @torch.no_grad()
    def prefill(
        self,
        embeds: torch.Tensor,
        pos0: int,
        chunk: int,
        on_chunk: Optional[Callable[[int], bool]] = None,
    ) -> Optional[torch.Tensor]:
        """Append `embeds` `(1, T, H)` at `pos0` and return the logits `(1, V)` of the last token.

        `on_chunk(end)` runs after each whole chunk and at the end, with the caches at `end`; False stops
        and returns None. The smaller pieces of the last chunk are skipped, because callers copy the state there.
        """
        total = embeds.shape[1]
        if total == 0:
            raise ValueError("prefill requires at least 1 token")
        if pos0 + total > self.max_seq_len:
            raise ValueError(f"{pos0 + total} tokens exceed the {self.max_seq_len}-token KV capacity")
        done = 0
        h = embeds
        for n in prefill_chunks(total, chunk):
            positions = self._positions[pos0 + done : pos0 + done + n]
            h = self._forward(embeds[:, done : done + n], positions, _Workspace(self, n))
            done += n
            if on_chunk is not None and (2 * n > chunk or done == total) and not on_chunk(pos0 + done):
                return None
        return self.lm_head(h[:, -1:])[0]

    def _forward(self, h: torch.Tensor, positions: torch.Tensor, ws: "_Workspace") -> torch.Tensor:
        """Normalized hidden states of `h` `(1, n, H)` at consecutive `positions` `(n,)` int32 on the GPU."""
        n = h.shape[1]
        for li, layer in enumerate(self.layers):
            hn = fused_rmsnorm_bf16(h, self.in_norms[li], self.eps)
            if self.layer_types[li] == "linear_attention":
                self._gdn(li, layer.linear_attn, hn, ws)
                h = h + layer.linear_attn.out_proj(ws.gdn_out)
            else:
                attn = layer.self_attn
                ai = self.attn_idx[li]
                self._attn_qkv(li, attn, hn, positions, ws)
                # Many tokens already give many blocks, so splitting the keys only helps short chunks.
                ao = flash_decode_bf16(
                    ws.attn_q.transpose(0, 1).unsqueeze(0), self.k_caches[ai], self.v_caches[ai],
                    positions[:1], positions, self._causal_mask(n),
                    self.attn_scale, sliding_window=0, is_ring=False, num_splits=max(1, 16 // n),
                    q_per_cta=min(n, self.queries_per_block),
                )
                ao_flat = ao.transpose(1, 2).reshape(1, n, self.attn_qd)
                h = h + attn.o_proj(fused_sigmoid_mul_bf16(ao_flat, ws.attn_gate))
            h = h + self._mlp(layer.mlp, fused_rmsnorm_bf16(h, self.post_norms[li], self.eps))
        return fused_rmsnorm_bf16(h, self.final_norm, self.eps)

    def _gdn(self, li: int, gdn: nn.Module, hn: torch.Tensor, ws: "_Workspace") -> None:
        """Convolution, gates and recurrence of a chunk into `ws.gdn_out`."""
        if hasattr(gdn, "qkvz_proj"):
            qkvz = gdn.qkvz_proj(hn)
            qkv, z = qkvz[:, :, : self.gdn_c], qkvz[:, :, self.gdn_c :]
        else:
            qkv, z = gdn.in_proj_qkv(hn), gdn.in_proj_z(hn)
        gi, n = self.gdn_idx[li], hn.shape[1]
        ab, q, k, v = (t.data_ptr() for t in (ws.ab, ws.gdn_q, ws.gdn_k, ws.gdn_v))
        beta, g = ws.gdn_beta.data_ptr(), ws.gdn_g.data_ptr()
        self.kernels.gdn_ab_proj(hn.data_ptr(), self.gdn_ab_w[li].data_ptr(), ab, self.hidden_size, 2 * self.gdn_hv, n)
        self.kernels.gdn_conv_gate(
            qkv.data_ptr(), ab, self.gdn_conv_state[gi].data_ptr(), self.gdn_conv_w[li].data_ptr(), q, k, v,
            self.gdn_A_log[li].data_ptr(), self.gdn_dt_bias[li].data_ptr(), beta, g,
            self.gdn_hk, self.gdn_hv, n, _row_stride(qkv),
        )
        self.kernels.gdn_recurrent(
            q, k, v, z.data_ptr(), g, beta, self.gdn_rec_state[gi].data_ptr(), self.gdn_norm_w[li].data_ptr(),
            self.eps, ws.gdn_out.data_ptr(), self.gdn_q_scale, self.gdn_hk, self.gdn_hv, n, _row_stride(z),
        )

    def _attn_qkv(self, li: int, attn: nn.Module, hn: torch.Tensor, positions: torch.Tensor, ws: "_Workspace") -> None:
        """Queries, gates and new cache rows of a chunk."""
        if hasattr(attn, "qkv_proj"):
            qg, k, v = attn.qkv_proj(hn).split([2 * self.attn_qd, self.attn_kvd, self.attn_kvd], dim=-1)
        else:
            qg, k, v = attn.q_proj(hn), attn.k_proj(hn), attn.v_proj(hn)
        ai = self.attn_idx[li]
        self.kernels.attn_qkv_prep(
            qg.data_ptr(), k.data_ptr(), v.data_ptr(), self.attn_q_norm[li].data_ptr(), self.attn_k_norm[li].data_ptr(),
            self.cos_table.data_ptr(), self.sin_table.data_ptr(), positions.data_ptr(),
            ws.attn_q.data_ptr(), ws.attn_gate.data_ptr(), self.k_caches[ai].data_ptr(), self.v_caches[ai].data_ptr(),
            self.eps, self.max_seq_len, self.attn_h, self.attn_hkv, hn.shape[1], _row_stride(qg), _row_stride(k),
        )

    @staticmethod
    def _mlp(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
        gu = mlp.gu_proj(x) if hasattr(mlp, "gu_proj") else torch.cat([mlp.gate_proj(x), mlp.up_proj(x)], dim=-1)
        if hasattr(mlp.down_proj, "forward_silu_mul_fused"):
            return mlp.down_proj.forward_silu_mul_fused(gu)
        return mlp.down_proj(fused_silu_mul_bf16(gu))

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence reference in PyTorch, for KLD/PPL evaluation and parity checks. Serving never uses it."""
        import torch.nn.functional as F
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb,
            causal_conv1d_fn,
            torch_chunk_gated_delta_rule,
        )

        B, T = input_ids.shape
        h = self.lm.embed_tokens(input_ids)
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cos = self.cos_table.index_select(0, pos).to(h.dtype).unsqueeze(0)
        sin = self.sin_table.index_select(0, pos).to(h.dtype).unsqueeze(0)

        for li, layer in enumerate(self.layers):
            res = h
            hn = fused_rmsnorm_bf16(h, self.in_norms[li], self.eps)
            if self.layer_types[li] == "linear_attention":
                gdn = layer.linear_attn
                if hasattr(gdn, "qkvz_proj"):
                    qkvz = gdn.qkvz_proj(hn)
                    qkv = qkvz[:, :, : self.gdn_c]
                    z = qkvz[:, :, self.gdn_c :]
                else:
                    qkv = gdn.in_proj_qkv(hn)
                    z = gdn.in_proj_z(hn)
                b = gdn.in_proj_b(hn)
                a = gdn.in_proj_a(hn)
                qkv = causal_conv1d_fn(
                    qkv.transpose(1, 2), gdn.conv1d.weight.squeeze(1), gdn.conv1d.bias, activation=gdn.activation
                ).transpose(1, 2)
                q, k, v = torch.split(qkv, [self.gdn_kd, self.gdn_kd, self.gdn_vd], dim=-1)
                q = q.reshape(B, T, self.gdn_hk, 128)
                k = k.reshape(B, T, self.gdn_hk, 128)
                v = v.reshape(B, T, self.gdn_hv, 128)
                beta = b.sigmoid()
                g = -self.gdn_A_log[li].exp() * F.softplus(a.float() + self.gdn_dt_bias[li])
                core, _ = torch_chunk_gated_delta_rule(
                    q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True
                )
                core = gdn.norm(core.reshape(-1, 128), z.reshape(-1, 128)).reshape(B, T, self.gdn_vd)
                attn_out = gdn.out_proj(core)
            else:
                attn = layer.self_attn
                if hasattr(attn, "qkv_proj"):
                    qkv = attn.qkv_proj(hn)
                    qg, k, v = torch.split(qkv, [2 * self.attn_qd, self.attn_kvd, self.attn_kvd], dim=-1)
                else:
                    qg, k, v = attn.q_proj(hn), attn.k_proj(hn), attn.v_proj(hn)
                q, gate = torch.chunk(qg.view(B, T, self.attn_h, 512), 2, dim=-1)
                gate = gate.reshape(B, T, self.attn_qd)
                q = attn.q_norm(q).transpose(1, 2)
                k = attn.k_norm(k.view(B, T, self.attn_hkv, 256)).transpose(1, 2)
                v = v.view(B, T, self.attn_hkv, 256).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                ao = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, scale=self.attn_scale, enable_gqa=True
                )
                ao = ao.transpose(1, 2).reshape(B, T, self.attn_qd)
                attn_out = attn.o_proj(fused_sigmoid_mul_bf16(ao, gate))

            h = res + attn_out
            res2 = h
            hn2 = fused_rmsnorm_bf16(h, self.post_norms[li], self.eps)
            mlp = layer.mlp
            if hasattr(mlp, "gu_proj"):
                gu = mlp.gu_proj(hn2)
                mlp_out = mlp.down_proj(fused_silu_mul_bf16(gu))
            else:
                mlp_out = mlp.down_proj(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
            h = res2 + mlp_out

        return self.lm_head(fused_rmsnorm_bf16(h, self.final_norm, self.eps))

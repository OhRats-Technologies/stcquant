"""CUDA-graphed Water Trellis2D (and BF16 reference) inference runner for Qwen3ForCausalLM.

Loads any packed Qwen3 checkpoint (`trellis2d_manifest.json`) directly into GPU VRAM
without materializing BF16 weights, or loads a native BF16 checkpoint for apples-to-apples
decode speed and KLD comparison on the exact same execution path.
"""
from __future__ import annotations

import math
import os
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from water.serving.flash_decode import flash_decode_bf16
from water.trellis2d import Trellis2DLinear, load_trellis2d_into_model


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _apply_rope_single(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: (1, H_q, 1, D), k: (1, H_kv, 1, D), cos/sin: (1, 1, 1, D)
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    c1, c2 = cos[..., :half], cos[..., half:]
    s1, s2 = sin[..., :half], sin[..., half:]
    q_out = torch.cat([q1 * c1 - q2 * s1, q2 * c2 + q1 * s2], dim=-1)
    k_out = torch.cat([k1 * c1 - k2 * s1, k2 * c2 + k1 * s2], dim=-1)
    return q_out, k_out


class Qwen3WaterRunner:
    """Fast static-KV CUDA-graphed runner for Qwen3ForCausalLM (Water Trellis2D or BF16)."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 2048,
    ) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)

        is_water = os.path.isfile(os.path.join(model_dir, "trellis2d_manifest.json"))
        self.is_water = is_water

        if is_water:
            cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
            with torch.device("meta"):
                self.model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, trust_remote_code=True)
            load_trellis2d_into_model(self.model, model_dir, self.device, dtype=dtype)
            if getattr(cfg, "tie_word_embeddings", False):
                self.model.lm_head.weight = self.model.model.embed_tokens.weight
            # Materialize non-persistent rotary_emb buffers that were created on meta device
            if hasattr(self.model.model, "rotary_emb"):
                head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
                rope_params = getattr(cfg, "rope_parameters", None) or {}
                theta = float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))
                inv_f = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=self.device, dtype=torch.float32) / head_dim))
                self.model.model.rotary_emb.register_buffer("inv_freq", inv_f, persistent=False)
                if hasattr(self.model.model.rotary_emb, "original_inv_freq"):
                    self.model.model.rotary_emb.register_buffer("original_inv_freq", inv_f.clone(), persistent=False)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                dtype=dtype,
                device_map=device,
                trust_remote_code=True,
            )
            cfg = self.model.config

        self.model.eval()
        self.cfg = cfg
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.hidden_size // self.n_heads))
        self.rms_eps = float(cfg.rms_norm_eps)
        rope_params = getattr(cfg, "rope_parameters", None) or {}
        self.rope_theta = float(rope_params.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))

        # Precompute static RoPE cos/sin table: (max_seq_len, head_dim)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().to(dtype)
        self.sin_table = emb.sin().to(dtype)

        # Static BF16 KV cache: (L, 1, H_kv, max_seq_len, D)
        self.k_cache = torch.zeros(
            (self.n_layers, 1, self.n_kv_heads, self.max_seq_len, self.head_dim),
            device=self.device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros_like(self.k_cache)

        # Static graph buffers
        self._tok_buf = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self._pos_buf = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._pos0_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._q_pos_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._tree_mask_u8 = torch.ones((1, 1), device=self.device, dtype=torch.uint8)
        self._attn_scale = 1.0 / math.sqrt(self.head_dim)
        self._logits_buf: Optional[torch.Tensor] = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward pass returning logits (B, T, V) for held-out KLD / PPL eval."""
        out = self.model(input_ids=input_ids.to(self.device), use_cache=False)
        return out.logits

    @torch.no_grad()
    def _decode_step_eager(self) -> torch.Tensor:
        """Single-token decode step reading from static buffers (CUDA-graph-safe)."""
        embed = self.model.model.embed_tokens
        layers = self.model.model.layers
        norm_f = self.model.model.norm
        lm_head = self.model.lm_head

        h = embed(self._tok_buf)  # (1, 1, H)
        cos = self.cos_table.index_select(0, self._pos_buf).view(1, 1, 1, self.head_dim)
        sin = self.sin_table.index_select(0, self._pos_buf).view(1, 1, 1, self.head_dim)
        pos_idx = self._pos_buf.view(1, 1, 1, 1).expand(1, self.n_kv_heads, 1, self.head_dim)

        for li in range(self.n_layers):
            layer = layers[li]
            attn = layer.self_attn
            mlp = layer.mlp

            r = _rms_norm(h, layer.input_layernorm.weight, self.rms_eps)
            q = attn.q_proj(r).view(1, 1, self.n_heads, self.head_dim)
            k = attn.k_proj(r).view(1, 1, self.n_kv_heads, self.head_dim)
            v = attn.v_proj(r).view(1, 1, self.n_kv_heads, self.head_dim)

            # Optional QK-norm (Qwen3 has q_norm/k_norm; Llama/MiniCPM5 do not)
            if hasattr(attn, "q_norm") and attn.q_norm is not None:
                q = _rms_norm(q, attn.q_norm.weight, self.rms_eps)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k = _rms_norm(k, attn.k_norm.weight, self.rms_eps)
            q = q.transpose(1, 2)  # (1, H_q, 1, D)
            k = k.transpose(1, 2)  # (1, H_kv, 1, D)
            v = v.transpose(1, 2)  # (1, H_kv, 1, D)

            q, k = _apply_rope_single(q, k, cos, sin)

            # Scatter into static KV cache at _pos_buf
            self.k_cache[li].scatter_(2, pos_idx, k)
            self.v_cache[li].scatter_(2, pos_idx, v)

            # Split-K GQA FlashDecoding over static KV cache (CUDA-Graph safe, reads 0..pos only)
            attn_out = flash_decode_bf16(
                q,
                self.k_cache[li],
                self.v_cache[li],
                self._pos0_i32,
                self._q_pos_i32,
                self._tree_mask_u8,
                self._attn_scale,
                num_splits=8,
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, 1, self.n_heads * self.head_dim)
            h = h + attn.o_proj(attn_out)

            r2 = _rms_norm(h, layer.post_attention_layernorm.weight, self.rms_eps)
            gate = mlp.gate_proj(r2)
            up = mlp.up_proj(r2)
            h = h + mlp.down_proj(F.silu(gate) * up)

        h = _rms_norm(h, norm_f.weight, self.rms_eps)
        return lm_head(h)

    @torch.no_grad()
    def capture_decode_graph(self) -> None:
        """Warm up and capture the full-model single-token decode CUDA Graph."""
        self.k_cache.zero_()
        self.v_cache.zero_()
        self._tok_buf.fill_(1)
        self._pos_buf.fill_(0)
        self._pos0_i32.fill_(0)
        self._q_pos_i32.fill_(0)

        # Warmup on side stream
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._decode_step_eager()
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._logits_buf = self._decode_step_eager()
        torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def decode_step_graphed(self, token_id: int, pos: int) -> torch.Tensor:
        if self._graph is None:
            self.capture_decode_graph()
        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(pos)
        self._pos0_i32.fill_(pos)
        self._q_pos_i32.fill_(0)
        self._graph.replay()
        return self._logits_buf  # type: ignore[return-value]

    @torch.no_grad()
    def benchmark_decode(self, n_steps: int = 128, warmup: int = 16) -> Tuple[float, float]:
        """Return (tok_per_sec, ms_per_tok) for CUDA-graphed single-token decode."""
        if self._graph is None:
            self.capture_decode_graph()
        self.k_cache.zero_()
        self.v_cache.zero_()

        tok = 1
        for i in range(warmup):
            logits = self.decode_step_graphed(tok, i)
            tok = int(logits[0, 0].argmax().item())
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for i in range(warmup, warmup + n_steps):
            self._tok_buf.fill_(tok)
            self._pos_buf.fill_(i)
            self._pos0_i32.fill_(i)
            self._graph.replay()
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        return n_steps / dt, (dt / n_steps) * 1000.0

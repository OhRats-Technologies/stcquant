#!/usr/bin/env python3
"""Unified OpenAI-compatible speculative inference server for Water Trellis2D models.

Supports both:
  - Muse-Glimmer-1.5-30B + DFlash-2 (block_size=16) with lean static-KV fast forward
  - Qwen4-35B-A3B + DFlash-2 (block_size=8, e.g. RadixArk/Qwen4-35B-A3B-Dflash2) or AR

Usage:
  # Benchmark live tokens/sec + acceptance length tau on RTX 3090:
  PYTHONPATH=. .venv-qwen4/bin/python scripts/serve_water.py \
      --model-dir /home/fer/water_muse_out/muse-trellis-9.5g \
      --draft-dir /home/fer/water_muse_out/dflash2-trellis3 \
      --bench --max-new-tokens 128

  # Start OpenAI-compatible HTTP server on port 8000:
  PYTHONPATH=. .venv-qwen4/bin/python scripts/serve_water.py \
      --model-dir /home/fer/water_muse_out/muse-trellis-9.5g \
      --draft-dir /home/fer/water_muse_out/dflash2-trellis3 \
      --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from water.dflash2 import DFlash2DraftModel, RotaryEmbedding, TREE16_DEPTHS, TREE16_PARENTS, build_tree_ancestor_mask
from water.qwen4_runner import Qwen4FastRunner
from water.trellis2d import Trellis2DLinear, fused_qkv_norm_rope_kv_bf16, fused_rmsnorm_bf16, fused_sigmoid_mul_bf16, fused_silu_mul_bf16, load_trellis2d_into_model


class OnDemandNgramEmbedding(nn.Module):
    """Row-wise BF16 n-gram table read on demand from the original sharded checkpoint."""

    def __init__(
        self,
        source_dir: str,
        weight_map: Dict[str, str],
        key_template: str,
        num_embeddings: int,
        embedding_dim: int,
        rows_per_shard: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.source_dir = source_dir
        self.weight_map = weight_map
        self.key_template = key_template
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.rows_per_shard = rows_per_shard
        self.device = device
        self.dtype = dtype
        # Plain meta attribute keeps Qwen4's execution-device check from moving token ids to CPU.
        self.weight = torch.empty((0, embedding_dim), device="meta", dtype=dtype)
        self._fds: Dict[str, int] = {}
        self._shard_meta: Dict[int, Tuple[int, int]] = {}  # shard_idx -> (fd, data_base_offset)
        self._row_bytes = int(embedding_dim) * 2  # BF16 = 2 bytes/elem

    def _get_fd_base(self, shard_idx: int) -> Tuple[int, int]:
        meta = self._shard_meta.get(shard_idx)
        if meta is None:
            import struct
            key = self.key_template.format(shard=shard_idx)
            path = os.path.join(self.source_dir, self.weight_map[key])
            fd = self._fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                self._fds[path] = fd
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hdr_len, 8))
            data_off = 8 + hdr_len + int(hdr[key]["data_offsets"][0])
            meta = (fd, data_off)
            self._shard_meta[shard_idx] = meta
        return meta

    def lookup_ids_cpu(self, ids_flat) -> torch.Tensor:
        """Gather rows for flat global ngram ids on CPU via direct os.pread (bf16 tensor [N, dim])."""
        import numpy as np

        ids = np.asarray(ids_flat, dtype=np.int64).reshape(-1)
        n = int(ids.shape[0])
        rb = self._row_bytes
        buf = bytearray(n * rb)
        mv = memoryview(buf)
        rps = self.rows_per_shard
        for i in range(n):
            gid = int(ids[i])
            sidx = gid // rps
            lrow = gid - sidx * rps
            fd, base = self._get_fd_base(sidx)
            mv[i * rb : (i + 1) * rb] = os.pread(fd, rb, base + lrow * rb)
        return torch.frombuffer(buf, dtype=torch.bfloat16).view(n, self.embedding_dim).clone()

    @torch.no_grad()
    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        shape = ngram_ids.shape
        flat = ngram_ids.reshape(-1)
        ids_cpu = flat.detach().to("cpu")
        out = self.lookup_ids_cpu(ids_cpu.numpy())
        return out.reshape(*shape, self.embedding_dim).to(device=self.device, dtype=self.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class StaticKVCache:
    """Zero-allocation preallocated KV cache for fast Muse-Glimmer decode/verify."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.max_seq_len = max_seq_len
        self.k = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.v = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.seq_len = 0

    def reset(self):
        self.seq_len = 0

    def get_seq_length(self) -> int:
        return self.seq_len

    def crop(self, delta: int):
        if delta < 0:
            self.seq_len = max(0, self.seq_len + delta)
        else:
            self.seq_len = min(self.seq_len, delta)

    def compact_accepted(self, pos0: int, accepted_nodes: List[int]):
        m = len(accepted_nodes)
        if accepted_nodes != list(range(m)):
            src = torch.tensor([pos0 + idx for idx in accepted_nodes], device=self.k[0].device, dtype=torch.long)
            for i in range(len(self.k)):
                self.k[i][:, :, pos0 : pos0 + m, :] = self.k[i].index_select(2, src)
                self.v[i][:, :, pos0 : pos0 + m, :] = self.v[i].index_select(2, src)
        self.seq_len = pos0 + m


class _LanguageModelWrapper(nn.Module):
    def __init__(self, text_config):
        super().__init__()
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
        self.language_model = MuseGlimmerTextModel(text_config)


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

    @torch.no_grad()
    def forward_fast(
        self,
        input_ids: torch.Tensor,
        kv: StaticKVCache,
        capture_layer_ids: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        """Lean forward avoiding Hugging Face DynamicCache/mask/wrapper overhead."""
        lm = self.model.language_model
        B, L = input_ids.shape
        pos0 = kv.seq_len
        pos1 = pos0 + L
        dev = input_ids.device

        h = lm.embed_tokens(input_ids)
        pos_ids = torch.arange(pos0, pos1, device=dev, dtype=torch.long).unsqueeze(0)
        cos, sin = lm.rotary_emb(h, pos_ids)
        cos = cos.unsqueeze(1)  # (1, 1, L, D)
        sin = sin.unsqueeze(1)

        # Use native FlashAttention (is_causal=True, attn_mask=None) during prefill when pos0 == 0
        use_flash_full = (pos0 == 0 and L > 1)
        use_flash_sw = (pos0 == 0 and L > 1 and L <= self.sliding_window)
        sw_start = max(0, pos1 - self.sliding_window)
        if L > 1 and not use_flash_full:
            q_pos = torch.arange(pos0, pos1, device=dev)[:, None]
            k_full = torch.arange(0, pos1, device=dev)[None, :]
            mask_full = k_full <= q_pos
        else:
            mask_full = None
        if L > 1 and not use_flash_sw:
            q_pos = torch.arange(pos0, pos1, device=dev)[:, None]
            k_sw = torch.arange(sw_start, pos1, device=dev)[None, :]
            mask_sw = (k_sw <= q_pos) & (k_sw > (q_pos - self.sliding_window))
        else:
            mask_sw = None

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        captured: Dict[int, torch.Tensor] = {}

        rep = self.num_heads // self.num_kv_heads
        for i, layer in enumerate(lm.layers):
            residual = h
            hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)

            attn = layer.self_attn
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
                kv.k[i][:, :, pos0:pos1, :] = k
                kv.v[i][:, :, pos0:pos1, :] = v

            if self.layer_types[i] == "sliding_attention":
                k_all = kv.k[i][:, :, sw_start:pos1, :]
                v_all = kv.v[i][:, :, sw_start:pos1, :]
                if use_flash_sw:
                    attn_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, is_causal=True, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, attn_mask=mask_sw, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
            else:
                k_all = kv.k[i][:, :, :pos1, :]
                v_all = kv.v[i][:, :, :pos1, :]
                if use_flash_full:
                    attn_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, is_causal=True, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
                else:
                    attn_out = F.scaled_dot_product_attention(
                        q, k_all, v_all, attn_mask=mask_full, scale=attn.scaling, enable_gqa=(rep > 1)
                    )

            attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
            gate_val = gate_raw if gate_raw is not None else attn.gate_proj(hn)
            attn_out = attn.o_proj(fused_sigmoid_mul_bf16(attn_out, gate_val))
            h = fused_rmsnorm_bf16(
                attn_out, layer.post_attention_layernorm._fused_w, layer.post_attention_layernorm._fused_eps, residual=residual
            )

            residual = h
            hn = fused_rmsnorm_bf16(h, layer.pre_feedforward_layernorm._fused_w, layer.pre_feedforward_layernorm._fused_eps)
            if hasattr(layer.mlp, "gu_proj"):
                gu = layer.mlp.gu_proj(hn, return_fp16_prefill=True)
                mlp_out = layer.mlp.down_proj(fused_silu_mul_bf16(gu))
            else:
                mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(hn)) * layer.mlp.up_proj(hn))
            h = fused_rmsnorm_bf16(
                mlp_out, layer.post_feedforward_layernorm._fused_w, layer.post_feedforward_layernorm._fused_eps, residual=residual
            )

            if i in capture_set:
                captured[i] = h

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
        """Capture bucketed CUDA Graphs (e.g. M_SEQ=512 and kv.max_seq_len) for fast SDPA."""
        lm = self.model.language_model
        L = block_size
        cap_ids = list(capture_layer_ids) if capture_layer_ids else []
        cap_set = set(cap_ids)
        rep = self.num_heads // self.num_kv_heads

        self._g_L = L
        self._g_input_ids = torch.zeros((1, L), device=device, dtype=torch.long)
        self._g_pos_ids = torch.arange(0, L, device=device, dtype=torch.long).unsqueeze(0)
        self._g_write_idx = torch.arange(0, L, device=device, dtype=torch.long)

        buckets = sorted(set([b for b in (512, kv.max_seq_len) if b <= kv.max_seq_len]))
        self._verify_buckets: Dict[int, dict] = {}

        for m_seq in buckets:
            mask_full = torch.zeros((1, 1, L, m_seq), device=device, dtype=torch.bool)
            mask_sw = torch.zeros((1, 1, L, m_seq), device=device, dtype=torch.bool)
            tril = torch.tril(torch.ones((L, L), device=device, dtype=torch.bool))
            mask_full[:, :, :, :L] = tril
            mask_sw[:, :, :, :L] = tril
            kv_range = torch.arange(0, m_seq, device=device, dtype=torch.long)[None, :]

            def _body(mf=mask_full, ms=mask_sw, m_lim=m_seq):
                h = lm.embed_tokens(self._g_input_ids)
                cos, sin = lm.rotary_emb(h, self._g_pos_ids)
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
                captured = {}
                for i, layer in enumerate(lm.layers):
                    residual = h
                    hn = fused_rmsnorm_bf16(h, layer.input_layernorm._fused_w, layer.input_layernorm._fused_eps)
                    attn = layer.self_attn
                    if hasattr(attn, "qkvg_proj") and self.head_dim == 128:
                        qkvg = attn.qkvg_proj(hn)
                        qk_w = getattr(attn.qk_norm, "weight", None)
                        qk_eps = float(getattr(attn.qk_norm, "variance_epsilon", getattr(attn.qk_norm, "eps", 1e-6)))
                        q = fused_qkv_norm_rope_kv_bf16(
                            qkvg, qk_w, cos, sin, kv.k[i], kv.v[i],
                            self.num_heads, self.num_kv_heads,
                            bool(self.layer_rope_theta[i]), float(attn.qk_scale_factor),
                            eps=qk_eps, write_idx=self._g_write_idx,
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
                        kv.k[i].index_copy_(2, self._g_write_idx, k)
                        kv.v[i].index_copy_(2, self._g_write_idx, v)
                    amask = ms if self.layer_types[i] == "sliding_attention" else mf
                    attn_out = F.scaled_dot_product_attention(
                        q, kv.k[i][:, :, :m_lim, :], kv.v[i][:, :, :m_lim, :],
                        attn_mask=amask, scale=attn.scaling, enable_gqa=(rep > 1)
                    )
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
                        mlp_out = layer.mlp.down_proj(fused_silu_mul_bf16(gu))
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
                return preds, cat_h

            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = _body()
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                preds_out, cat_out = _body()
            torch.cuda.synchronize(device)
            self._verify_buckets[m_seq] = {
                "graph": g,
                "mask_full": mask_full,
                "mask_sw": mask_sw,
                "kv_range": kv_range,
                "preds": preds_out,
                "cat_h": cat_out,
            }
        self._verify_graph = True

    @torch.no_grad()
    def verify_step_graphed(
        self,
        block_ids: List[int],
        kv: StaticKVCache,
    ) -> Tuple[List[int], torch.Tensor]:
        L = self._g_L
        pos0 = kv.seq_len
        pos1 = pos0 + L
        dev = self._g_input_ids.device

        # Pick smallest bucket >= pos1
        bucket_sz = next(b for b in sorted(self._verify_buckets.keys()) if pos1 <= b)
        bk = self._verify_buckets[bucket_sz]

        self._g_input_ids[0].copy_(torch.tensor(block_ids, device=dev, dtype=torch.long))
        q_pos = torch.arange(pos0, pos1, device=dev, dtype=torch.long)
        self._g_pos_ids[0].copy_(q_pos)
        self._g_write_idx.copy_(q_pos)

        k_pos = bk["kv_range"]
        q_col = q_pos[:, None]
        bk["mask_full"][0, 0].copy_(k_pos <= q_col)
        bk["mask_sw"][0, 0].copy_((k_pos <= q_col) & (k_pos > (q_col - self.sliding_window)))

        bk["graph"].replay()
        kv.seq_len = pos1
        return [int(x) for x in bk["preds"].tolist()], bk["cat_h"]

    @torch.no_grad()
    def verify_tree_graphed(
        self,
        tree_ids: List[int],
        kv: StaticKVCache,
    ) -> Tuple[List[int], torch.Tensor]:
        """Verify a 16-node TREE16 batch inside the exact same B=16 CUDA Graph!"""
        L = self._g_L
        assert L == 16 and len(tree_ids) == 16
        pos0 = kv.seq_len
        pos1 = pos0 + L
        dev = self._g_input_ids.device

        if not hasattr(self, "_g_tree_depths"):
            self._g_tree_depths = torch.tensor(TREE16_DEPTHS, device=dev, dtype=torch.long)
            self._g_tree_mask = build_tree_ancestor_mask(TREE16_PARENTS, device=dev)  # (16, 16)

        bucket_sz = next(b for b in sorted(self._verify_buckets.keys()) if pos1 <= b)
        bk = self._verify_buckets[bucket_sz]

        self._g_input_ids[0].copy_(torch.tensor(tree_ids, device=dev, dtype=torch.long))
        q_pos = pos0 + self._g_tree_depths  # (16,)
        self._g_pos_ids[0].copy_(q_pos)
        self._g_write_idx.copy_(torch.arange(pos0, pos1, device=dev, dtype=torch.long))

        k_pos = bk["kv_range"]  # (1, m_seq)
        q_col = q_pos[:, None]  # (16, 1)
        # Past slots [0, pos0) are visible to all nodes (subject to sliding window)
        past_full = k_pos < pos0
        past_sw = past_full & (k_pos > (q_col - self.sliding_window))
        bk["mask_full"][0, 0].copy_(past_full)
        bk["mask_sw"][0, 0].copy_(past_sw)
        # Tree slots [pos0, pos0+16) use exact ancestor mask
        bk["mask_full"][0, 0, :, pos0:pos1].copy_(self._g_tree_mask)
        bk["mask_sw"][0, 0, :, pos0:pos1].copy_(self._g_tree_mask)

        bk["graph"].replay()
        return [int(x) for x in bk["preds"].tolist()], bk["cat_h"]




class WaterEngine:
    """Unified VRAM-resident Water Trellis2D + DFlash-2 speculative decoding engine."""

    def __init__(
        self,
        model_dir: str,
        draft_dir: Optional[str],
        device: torch.device,
        max_seq_len: int = 2048,
        use_selector: bool = False,
        use_tree: bool = True,
    ):
        self.device = device
        self.dtype = torch.bfloat16
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        self.use_selector = use_selector
        self.use_tree = use_tree
        self._lock = threading.Lock()

        t0 = time.time()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        except (ImportError, OSError):
            compat_dir = os.path.join(model_dir, "tokenizer-compat")
            if not os.path.isdir(compat_dir):
                raise
            self.tokenizer = AutoTokenizer.from_pretrained(compat_dir)
        cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
        self.model_type = getattr(cfg, "model_type", "")

        if self.model_type == "muse_glimmer":
            from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextRotaryEmbedding
            tc = cfg.text_config
            eos = tc.eos_token_id
            self.eos_ids = set(eos if isinstance(eos, list) else [eos, 200001, 200008])
            with torch.device("meta"):
                self.target = MuseTextCausalLM(cfg)
            info_t = load_trellis2d_into_model(self.target, model_dir, device=device, dtype=self.dtype)
            self.target.model.language_model.rotary_emb = MuseGlimmerTextRotaryEmbedding(config=tc).to(device)
            n_qkvg, n_gu = self.target.fuse_layers()
            if n_qkvg or n_gu:
                torch.cuda.empty_cache()
                print(f"[engine] Vertically fused {n_qkvg} QKV+Gate and {n_gu} Gate+Up layers!", flush=True)
            self.target.eval()
            self.kv = StaticKVCache(
                num_layers=tc.num_hidden_layers,
                num_kv_heads=tc.num_key_value_heads,
                head_dim=tc.head_dim,
                max_seq_len=max_seq_len,
                device=device,
                dtype=self.dtype,
            )
            self._is_muse = True
            self.q4_runner = None
        else:
            # Generic CausalLM (e.g., Qwen4-35B-A3B or Qwen3)
            eos = getattr(cfg, "eos_token_id", None)
            self.eos_ids = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
            if self.model_type == "qwen4_moe":
                try:
                    from water.triton_causal_conv1d import install_triton_causal_conv1d
                    install_triton_causal_conv1d()
                except Exception:
                    pass
            with torch.device("meta"):
                self.target = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
            info_t = load_trellis2d_into_model(
                self.target,
                model_dir,
                device=device,
                dtype=self.dtype,
                key_prefix_replace=("model.language_model.", "model.") if self.model_type == "qwen4_moe" else None,
            )
            if self.model_type == "qwen4_moe":
                from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

                tc = cfg.text_config
                eos_set = {int(x) for x in (tc.eos_token_id if isinstance(tc.eos_token_id, list) else [tc.eos_token_id]) if x is not None}
                gen_cfg_path = os.path.join(model_dir, "generation_config.json")
                if os.path.isfile(gen_cfg_path):
                    with open(gen_cfg_path) as gf:
                        geos = json.load(gf).get("eos_token_id")
                    if isinstance(geos, list):
                        eos_set.update(int(x) for x in geos)
                    elif geos is not None:
                        eos_set.add(int(geos))
                tok_eos = getattr(self.tokenizer, "eos_token_id", None)
                if tok_eos is not None:
                    eos_set.add(int(tok_eos))
                self.eos_ids = eos_set

                self.target.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=self.target.config).to(device)

                manifest_path = os.path.join(model_dir, "trellis2d_manifest.json")
                manifest = {}
                if os.path.isfile(manifest_path):
                    with open(manifest_path) as mf:
                        manifest = json.load(mf)
                source_dir = manifest.get("source_model") or model_dir
                index_path = os.path.join(source_dir, "model.safetensors.index.json")
                if not os.path.isfile(index_path):
                    raise RuntimeError(
                        f"Qwen4 PLE ngram table needs source_model shards; missing {index_path}"
                    )
                with open(index_path) as xf:
                    weight_map = json.load(xf)["weight_map"]
                for ple_layer_num in (tc.ple_layer_ids or []):
                    ple_num = int(ple_layer_num)
                    layer_idx = ple_num - 1
                    ple_emb = self.target.model.layers[layer_idx].ple.ple_embedding
                    old_ng = ple_emb.ngram_embedding
                    total_rows = int(old_ng.num_embeddings)
                    emb_dim = int(old_ng.embedding_dim)
                    key_prefix = (
                        f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
                    )
                    shard_keys = [
                        k for k in weight_map
                        if k.startswith(key_prefix) and k.endswith(".weight")
                    ]
                    n_shards = len(shard_keys)
                    if n_shards == 0 or total_rows % n_shards != 0:
                        raise RuntimeError(
                            f"Cannot map Qwen4 ngram table ({total_rows} rows) over {n_shards} source shards"
                        )
                    rows_per_shard = total_rows // n_shards
                    key_template = (
                        f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_{{shard}}.weight"
                    )
                    ple_emb.ngram_embedding = OnDemandNgramEmbedding(
                        source_dir=source_dir,
                        weight_map=weight_map,
                        key_template=key_template,
                        num_embeddings=total_rows,
                        embedding_dim=emb_dim,
                        rows_per_shard=rows_per_shard,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    print(
                        f"[engine] Qwen4 PLE layer {layer_idx}: on-demand ngram rows "
                        f"{total_rows} x {emb_dim} over {n_shards} source shards",
                        flush=True,
                    )
            self.target.eval()
            self.kv = None
            self._is_muse = False
            self.q4_runner = Qwen4FastRunner(self.target, max_seq_len=max_seq_len, block_size=8, device=device) if self.model_type == 'qwen4_moe' else None

        vram_t = torch.cuda.memory_allocated(device) / 1e9
        print(
            f"[engine] Target ({self.model_type}) loaded in {time.time()-t0:.1f}s: "
            f"{info_t['quantized']} Trellis2D linears, {info_t['passthrough']} passthrough | VRAM={vram_t:.2f} GB",
            flush=True,
        )

        self.drafter: Optional[DFlash2DraftModel] = None
        if draft_dir:
            td = time.time()
            with open(os.path.join(draft_dir, "config.json")) as f:
                d_cfg = json.load(f)
            if os.path.isfile(os.path.join(draft_dir, "trellis2d_manifest.json")):
                with torch.device("meta"):
                    self.drafter = DFlash2DraftModel(d_cfg)
                info_d = load_trellis2d_into_model(self.drafter, draft_dir, device=device, dtype=self.dtype)
                rope_theta = d_cfg.get("rope_parameters", {}).get("rope_theta", d_cfg.get("rope_theta", 500000.0))
                self.drafter.rotary_emb = RotaryEmbedding(d_cfg["head_dim"], theta=rope_theta).to(device)
                dn_qkv, dn_gu = self.drafter.fuse_layers()
                if dn_qkv or dn_gu:
                    torch.cuda.empty_cache()
                    print(f"[engine] Vertically fused DFlash-2: {dn_qkv} QKV/KV and {dn_gu} Gate+Up layers!", flush=True)
                if not self.use_selector and self.model_type != "qwen4_moe" and getattr(self.drafter, "candidate_selector", None) is not None:
                    self.drafter.candidate_selector = None
                    torch.cuda.empty_cache()
                self.drafter.eval()
                print(
                    f"[engine] DFlash-2 Trellis2D drafter loaded in {time.time()-td:.1f}s: "
                    f"{info_d['quantized']} Trellis2D linears | total VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
                    flush=True,
                )
            else:
                self.drafter = DFlash2DraftModel.from_pretrained_bf16(draft_dir, device=device)
                print(
                    f"[engine] DFlash-2 BF16 drafter loaded in {time.time()-td:.1f}s | "
                    f"total VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
                    flush=True,
                )

            if self._is_muse:
                tg = time.time()
                self.target.capture_verify_graph(
                    self.kv, self.drafter.target_layer_ids, self.drafter.block_size, device=device
                )
                self.drafter.capture_draft_graph(
                    embed_fn=self._embed_fn(), lm_head_fn=self._lm_head_fn(), device=device, dtype=self.dtype
                )
                print(f"[engine] Captured target + DFlash-2 CUDA Graphs in {time.time()-tg:.2f}s!", flush=True)
            else:
                self._captured: Dict[int, torch.Tensor] = {}
                self._hook_handles = []
                lm_layers = self.target.model.layers
                for lid in self.drafter.target_layer_ids:
                    def _make_hook(layer_id: int):
                        def _hook(_mod, _inp, out):
                            self._captured[layer_id] = out[0] if isinstance(out, tuple) else out
                        return _hook
                    if self.model_type == "qwen4_moe":
                        # Qwen4 DFlash taps the attention-read mixed stream (hidden_size, not hc_count*hidden_size).
                        target_mod = lm_layers[lid].attn_hyper_connection
                    else:
                        target_mod = lm_layers[lid]
                    self._hook_handles.append(target_mod.register_forward_hook(_make_hook(lid)))
                tg = time.time()
                if self.model_type == "qwen4_moe":
                    # Qwen4 DFlash taps the mixed residual output AFTER layers [19,23,27,31,35],
                    # which is the attn_hyper_connection mixed input of layers [20,24,28,32,36].
                    self._q4_capture_ids = [lid + 1 for lid in self.drafter.target_layer_ids]
                    if self.drafter.candidate_selector is not None:
                        self.use_selector = True
                else:
                    self._q4_capture_ids = None
                self.drafter.capture_draft_graph(
                    embed_fn=self._embed_fn(),
                    lm_head_fn=self._lm_head_fn(),
                    device=device,
                    dtype=self.dtype,
                    use_selector=self.use_selector,
                )
                if self.q4_runner is not None:
                    self.q4_runner.capture_verify_graphs(capture_ids=self._q4_capture_ids)
                print(f"[engine] Captured Qwen4 + DFlash-2 CUDA Graphs in {time.time()-tg:.2f}s!", flush=True)

    def _target_step(
        self,
        input_ids: torch.Tensor,
        cache,
        capture_ids: Optional[List[int]],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._is_muse:
            last_h, cap = self.target.forward_fast(input_ids, self.kv, capture_layer_ids=capture_ids)
            logits = self.target.project_logits(last_h)
            cat_h = torch.cat([cap[lid] for lid in capture_ids], dim=-1) if capture_ids else None
            return logits, cat_h
        out = self.target(input_ids=input_ids, cache=cache, use_cache=True)
        cat_h = (
            torch.cat([self._captured[lid] for lid in capture_ids], dim=-1)
            if capture_ids else None
        )
        return out.logits, cat_h

    def _embed_fn(self):
        return self.target.model.language_model.embed_tokens if self._is_muse else self.target.get_input_embeddings()

    def _lm_head_fn(self):
        return self.target.project_logits if self._is_muse else self.target.lm_head

    @torch.no_grad()
    def generate_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Iterator[Tuple[List[int], dict]]:
        with self._lock:
            dev = self.device
            r_prev = 0
            if self._is_muse:
                self.kv.reset()
                cache = self.kv
            elif self.q4_runner is not None:
                self.q4_runner.reset()
                cache = None
            else:
                cache = DynamicCache(config=self.target.config)
            if self.drafter is not None:
                self.drafter.reset_cache()

            capture_ids = self.drafter.target_layer_ids if self.drafter is not None else None
            t_prefill = time.perf_counter()
            if self.q4_runner is not None:
                logits, cat_h = self.q4_runner.prefill(prompt_ids, capture_ids=self._q4_capture_ids or capture_ids)
            else:
                inp = torch.tensor([prompt_ids], device=dev, dtype=torch.long)
                logits, cat_h = self._target_step(inp, cache, capture_ids)
            last_logits = logits[0, -1]
            if temperature > 0.0:
                probs = torch.softmax(last_logits.float() / temperature, dim=-1)
                anchor = int(torch.multinomial(probs, 1).item())
            else:
                anchor = int(last_logits.argmax().item())

            if self.drafter is not None and cat_h is not None:
                self.drafter.ingest_target_features(cat_h)

            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_prefill) * 1000.0

            generated = [anchor]
            stats = {
                "prefill_ms": round(prefill_ms, 2),
                "steps": 0,
                "total_tokens": 1,
                "accepted_drafts": 0,
                "decode_s": 0.0,
            }
            yield [anchor], stats
            if anchor in self.eos_ids or max_new_tokens <= 1:
                return

            t_dec0 = time.perf_counter()
            embed_fn = self._embed_fn()
            lm_head_fn = self._lm_head_fn()

            while len(generated) < max_new_tokens:
                if self.drafter is None:
                    step_inp = torch.tensor([[anchor]], device=dev, dtype=torch.long)
                    logits, _ = self._target_step(step_inp, cache, None)
                    nxt = int(logits[0, 0].argmax().item())
                    generated.append(nxt)
                    anchor = nxt
                    stats["steps"] += 1
                    stats["total_tokens"] = len(generated)
                    stats["decode_s"] = time.perf_counter() - t_dec0
                    yield [nxt], stats
                    if nxt in self.eos_ids:
                        break
                    continue

                can_tree = (
                    self.use_tree
                    and self._is_muse
                    and self.drafter.block_size == 16
                    and hasattr(self.target, "_verify_graph")
                    and (self.kv.seq_len + 16 <= self.kv.max_seq_len)
                )
                if can_tree:
                    pos0 = self.kv.seq_len
                    tree_ids = self.drafter.draft_tree(
                        anchor, embed_fn=embed_fn, lm_head_fn=lm_head_fn
                    )
                    preds, cat_h = self.target.verify_tree_graphed(tree_ids, self.kv)
                    # Build children map once on engine
                    if not hasattr(self, "_tree_children"):
                        ch: Dict[int, List[int]] = {i: [] for i in range(16)}
                        for idx, par in enumerate(TREE16_PARENTS):
                            if par >= 0:
                                ch[par].append(idx)
                        self._tree_children = ch
                    cur = 0
                    accepted_nodes = [0]
                    acc_toks: List[int] = []
                    while True:
                        nxt_pred = preds[cur]
                        matched = None
                        for child in self._tree_children[cur]:
                            if tree_ids[child] == nxt_pred:
                                matched = child
                                break
                        if matched is None:
                            break
                        accepted_nodes.append(matched)
                        acc_toks.append(tree_ids[matched])
                        cur = matched
                    n_acc = len(acc_toks)
                    bonus_tok = preds[cur]
                    new_toks = acc_toks + [bonus_tok]
                    self.kv.compact_accepted(pos0, accepted_nodes)
                    if cat_h is not None:
                        if accepted_nodes == list(range(len(accepted_nodes))):
                            self.drafter.ingest_target_features(cat_h[:, : len(accepted_nodes), :])
                        else:
                            idx_t = torch.tensor(accepted_nodes, device=dev, dtype=torch.long)
                            self.drafter.ingest_target_features(cat_h.index_select(1, idx_t))
                else:
                    draft_toks = self.drafter.draft_block(
                        anchor, embed_fn=embed_fn, lm_head_fn=lm_head_fn, use_selector=self.use_selector
                    )
                    block_ids = [anchor] + draft_toks
                    if self._is_muse and hasattr(self.target, "_verify_graph") and (self.kv.seq_len + len(block_ids) <= self.kv.max_seq_len):
                        preds, cat_h = self.target.verify_step_graphed(block_ids, self.kv)
                    elif self.q4_runner is not None and (self.q4_runner.seq_len + len(block_ids) <= self.q4_runner.max_seq_len):
                        preds, cat_h = self.q4_runner.verify_step_graphed(block_ids, r_prev=r_prev)
                    else:
                        if not self._is_muse and cache is not None:
                            cache.activate_past_recording(recurrent_states_to_keep=len(block_ids))
                        block_t = torch.tensor([block_ids], device=dev, dtype=torch.long)
                        block_logits, cat_h = self._target_step(block_t, cache, capture_ids)
                        preds = block_logits[0].argmax(dim=-1).tolist()

                    n_acc = 0
                    for k in range(len(draft_toks)):
                        if preds[k] == draft_toks[k]:
                            n_acc += 1
                        else:
                            break
                    bonus_tok = preds[n_acc]
                    new_toks = draft_toks[:n_acc] + [bonus_tok]

                    n_reject = len(draft_toks) - n_acc
                    if self.q4_runner is not None:
                        self.q4_runner.commit_accepted(block_ids[: n_acc + 1])
                        r_prev = n_acc + 1
                    elif not self._is_muse:
                        # Also shrinks recorded conv/recurrent/compressed states back to their working size.
                        cache.crop(-n_reject)
                    elif n_reject > 0:
                        cache.crop(-n_reject)
                    if cat_h is not None:
                        self.drafter.ingest_target_features(cat_h[:, : n_acc + 1, :])

                emitted = []
                hit_eos = False
                for tok in new_toks:
                    if len(generated) >= max_new_tokens:
                        break
                    generated.append(tok)
                    emitted.append(tok)
                    if tok in self.eos_ids:
                        hit_eos = True
                        break

                anchor = bonus_tok
                stats["steps"] += 1
                stats["accepted_drafts"] += n_acc
                stats["total_tokens"] = len(generated)
                stats["decode_s"] = time.perf_counter() - t_dec0
                yield emitted, stats
                if hit_eos:
                    break


def run_benchmark(engine: WaterEngine, max_new_tokens: int = 128):
    prompt = "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints."
    messages = [{"role": "user", "content": prompt}]
    try:
        text_in = engine.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        text_in = prompt
    prompt_ids = engine.tokenizer.encode(text_in, add_special_tokens=False)
    print(f"\n[bench] Prompt tokens={len(prompt_ids)}, max_new_tokens={max_new_tokens}", flush=True)

    # Warmup 16 tokens
    for _ in engine.generate_stream(prompt_ids, max_new_tokens=16):
        pass
    torch.cuda.synchronize()

    out_ids: List[int] = []
    last_stats = {}
    t0 = time.perf_counter()
    for toks, st in engine.generate_stream(prompt_ids, max_new_tokens=max_new_tokens):
        out_ids.extend(toks)
        last_stats = st
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    dec_s = max(last_stats.get("decode_s", total_s), 1e-6)
    steps = max(last_stats.get("steps", 1), 1)
    tau = (len(out_ids) - 1) / steps if steps > 0 else 1.0
    tok_s = (len(out_ids) - 1) / dec_s
    step_ms = (dec_s * 1000.0) / steps

    print(f"\n=== LIVE BENCHMARK RESULT (RTX 3090, Water Trellis2D + DFlash-2) ===")
    print(f"  Prefill:        {last_stats.get('prefill_ms', 0):.1f} ms ({len(prompt_ids)} prompt tokens)")
    print(f"  Generated:      {len(out_ids)} tokens in {steps} verify steps ({dec_s:.3f} s)")
    print(f"  Mean accept tau:{tau:.2f} tokens/step (step latency = {step_ms:.2f} ms)")
    print(f"  LIVE SPEED:     {tok_s:.1f} tok/s")
    print(f"  Peak VRAM:      {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("\n--- Generated Output ---")
    print(engine.tokenizer.decode(out_ids, skip_special_tokens=True))


def _split_reasoning(text: str) -> Tuple[str, str]:
    """Split <think>...</think> or Muse to=self reasoning traces into (reasoning_content, content)."""
    if "<think>" in text and "</think>" in text:
        pre, rest = text.split("</think>", 1)
        r = pre.split("<think>", 1)[-1].strip()
        return r, rest.lstrip()
    if text.startswith("thought\n") and "\n\n" in text:
        r, rest = text[len("thought\n"):].split("\n\n", 1)
        return r.strip(), rest.lstrip()
    return "", text


class WaterModelManager:
    """LM Studio-style JIT model manager for single-GPU serving (only keeps last loaded model in VRAM)."""

    def __init__(self, registry: Dict[str, dict], device: torch.device, max_seq_len: int = 2048):
        self.registry = registry
        self.device = device
        self.default_max_seq_len = max_seq_len
        self.active_id: Optional[str] = None
        self.active_engine: Optional[WaterEngine] = None
        import threading
        self._lock = threading.Lock()

    def unload(self):
        if self.active_engine is not None:
            print(f"[water-daemon] Unloading {self.active_id}...", flush=True)
            del self.active_engine
            self.active_engine = None
            self.active_id = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    def get_engine(self, model_id: Optional[str] = None) -> Tuple[str, WaterEngine]:
        with self._lock:
            if not model_id or model_id not in self.registry:
                model_id = self.active_id or next(iter(self.registry.keys()))
            if self.active_id == model_id and self.active_engine is not None:
                return model_id, self.active_engine
            self.unload()
            spec = self.registry[model_id]
            print(f"[water-daemon] JIT loading {model_id} from {spec['model_dir']}...", flush=True)
            eng = WaterEngine(
                spec["model_dir"],
                spec.get("draft_dir"),
                device=self.device,
                max_seq_len=int(spec.get("max_seq_len", self.default_max_seq_len)),
                use_selector=bool(spec.get("use_selector", False)),
                use_tree=bool(spec.get("use_tree", True)),
            )
            self.active_id = model_id
            self.active_engine = eng
            return model_id, eng


def start_daemon(manager: WaterModelManager, host: str, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"[water-daemon] {self.address_string()} - {fmt % args}\n")

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "loaded_model": manager.active_id,
                    "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                })
            elif self.path in ("/v1/models", "/api/v1/models"):
                data = [
                    {
                        "id": mid,
                        "object": "model",
                        "owned_by": "water",
                        "loaded": (mid == manager.active_id),
                    }
                    for mid in manager.registry.keys()
                ]
                self._send_json(200, {"object": "list", "data": data})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/api/v1/unload":
                with manager._lock:
                    manager.unload()
                self._send_json(200, {"status": "unloaded"})
                return

            if self.path == "/api/v1/load":
                mid, _ = manager.get_engine(body.get("model"))
                self._send_json(200, {"status": "loaded", "model": mid})
                return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found"})
                return

            req_model = body.get("model")
            model_id, engine = manager.get_engine(req_model)
            max_tokens = int(body.get("max_tokens", 1024))
            temperature = float(body.get("temperature", 0.0))
            stream = bool(body.get("stream", False))

            if self.path == "/v1/chat/completions":
                messages = body.get("messages", [])
                try:
                    prompt_text = engine.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    prompt_text = "\n".join(m.get("content", "") for m in messages)
            else:
                prompt_text = body.get("prompt", "")

            prompt_ids = engine.tokenizer.encode(prompt_text, add_special_tokens=False)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                prev_text = ""
                acc_ids: List[int] = []
                for new_toks, _st in engine.generate_stream(prompt_ids, max_new_tokens=max_tokens, temperature=temperature):
                    acc_ids.extend(new_toks)
                    cur_text = engine.tokenizer.decode(acc_ids, skip_special_tokens=True)
                    delta = cur_text[len(prev_text):]
                    prev_text = cur_text
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                done_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                out_ids: List[int] = []
                last_st = {}
                for new_toks, st in engine.generate_stream(prompt_ids, max_new_tokens=max_tokens, temperature=temperature):
                    out_ids.extend(new_toks)
                    last_st = st
                raw_text = engine.tokenizer.decode(out_ids, skip_special_tokens=True)
                reasoning, content = _split_reasoning(raw_text)
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(prompt_ids) + len(out_ids),
                    },
                    "water_stats": last_st,
                })

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[water-daemon] Listening on http://{host}:{port}/v1 (models={list(manager.registry.keys())})", flush=True)
    srv.serve_forever()


def start_server(engine: WaterEngine, host: str, port: int, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "water"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            max_tokens = int(body.get("max_tokens", 256))
            temperature = float(body.get("temperature", 0.0))
            stream = bool(body.get("stream", False))

            if self.path == "/v1/chat/completions":
                messages = body.get("messages", [])
                try:
                    prompt_text = engine.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    prompt_text = "\n".join(m.get("content", "") for m in messages)
            else:
                prompt_text = body.get("prompt", "")

            prompt_ids = engine.tokenizer.encode(prompt_text, add_special_tokens=False)
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                prev_text = ""
                acc_ids: List[int] = []
                for new_toks, _st in engine.generate_stream(prompt_ids, max_new_tokens=max_tokens, temperature=temperature):
                    acc_ids.extend(new_toks)
                    cur_text = engine.tokenizer.decode(acc_ids, skip_special_tokens=True)
                    delta = cur_text[len(prev_text):]
                    prev_text = cur_text
                    if delta:
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                done_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            else:
                out_ids: List[int] = []
                last_st = {}
                for new_toks, st in engine.generate_stream(prompt_ids, max_new_tokens=max_tokens, temperature=temperature):
                    out_ids.extend(new_toks)
                    last_st = st
                text = engine.tokenizer.decode(out_ids, skip_special_tokens=True)
                self._send_json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(out_ids),
                        "total_tokens": len(prompt_ids) + len(out_ids),
                    },
                    "water_stats": last_st,
                })

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[server] Listening on http://{host}:{port}/v1/chat/completions (model={model_name})", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--draft-dir", default=None)
    ap.add_argument("--daemon", action="store_true", help="Run LM Studio-style JIT multi-model Water daemon")
    ap.add_argument("--registry", default=None, help="JSON file mapping model_id -> {model_dir, draft_dir, max_seq_len}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-name", default="muse-glimmer-1.5-30b")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--use-selector", action="store_true")
    ap.add_argument("--no-tree", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    if args.daemon or args.registry:
        if args.registry:
            registry = json.load(open(args.registry))
        else:
            # Auto-discover standard local Water checkpoints
            registry = {}
            muse_dir = "/home/fer/water_muse_out/muse-trellis-12g-m4"
            muse_df = "/home/fer/water_muse_out/dflash2-trellis3-m4"
            if os.path.isdir(muse_dir):
                registry["muse-glimmer-1.5-30b"] = {
                    "model_dir": muse_dir,
                    "draft_dir": muse_df if os.path.isdir(muse_df) else None,
                    "max_seq_len": args.max_seq_len,
                }
            q4_dir = "/home/fer/water_qwen4_out/qwen4-trellis-14g-m4"
            q4_df = "/home/fer/water_qwen4_out/dflash2-qwen4-trellis3-m4"
            if os.path.isdir(q4_dir):
                registry["qwen4-35b-a3b"] = {
                    "model_dir": q4_dir,
                    "draft_dir": q4_df if os.path.isdir(q4_df) else None,
                    "max_seq_len": args.max_seq_len,
                }
            if not registry and args.model_dir:
                registry[args.model_name] = {
                    "model_dir": args.model_dir,
                    "draft_dir": args.draft_dir,
                    "max_seq_len": args.max_seq_len,
                }
        mgr = WaterModelManager(registry, device=dev, max_seq_len=args.max_seq_len)
        start_daemon(mgr, args.host, args.port)
        return

    if not args.model_dir:
        ap.error("--model-dir is required unless --daemon or --registry is specified")
    engine = WaterEngine(
        args.model_dir,
        args.draft_dir,
        device=dev,
        max_seq_len=args.max_seq_len,
        use_selector=args.use_selector,
        use_tree=not args.no_tree,
    )
    if args.bench:
        run_benchmark(engine, max_new_tokens=args.max_new_tokens)
    else:
        start_server(engine, args.host, args.port, args.model_name)


if __name__ == "__main__":
    main()

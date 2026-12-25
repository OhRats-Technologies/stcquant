"""Architecture-agnostic Water Trellis2D (and BF16 reference) inference runner.

Delegates checkpoint loading (causal + multimodal, `meta` buffer materialization,
manifest prefix remapping, tied embeddings) to `water.model_loader.load_water_model`
and reuses `water.kv_math`, `water.rd_math`, `water.size_math`, and
`water.serving.flash_decode` with zero duplicated formulas.

Decode backends (selected automatically with clean fallback):
1. `flat_flash_decode_graph`: zero-overhead flat decoder loop with static BF16/ring
   KV cache, `flash_decode_bf16` Split-K GQA Triton kernel, and CUDA Graph capture
   for standard RMSNorm + RoPE + gated-MLP decoder architectures.
2. `static_cache_graph`: generic `transformers.StaticCache` + CUDA Graph capture for
   arbitrary novel architectures (hybrid SSM/GDN, MoE, sliding hybrids, multimodal).
3. `static_cache_compile`: `StaticCache` + `torch.compile` fallback if graph capture fails.
4. `static_cache_eager`: `StaticCache` eager fallback when dynamic control flow prevents
   both graph capture and compilation.
"""

from __future__ import annotations

import inspect
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StaticCache

from water.kv_math import HEADROOM_BYTES, RING_EXTRA, max_context_for_budget, read_model_kv_spec, static_kv_bytes
from water.model_loader import load_water_model
from water.rd_math import predict_decode_tok_s
from water.serving.flash_decode import flash_decode_bf16
from water.size_math import is_speculative_drafter, read_moe_config, scan_model_tensor_specs
from water.trellis2d import Trellis2DLinear

_ACT_FNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "swish": F.silu,
    "gelu": F.gelu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
    "relu": F.relu,
}

_DISALLOWED_LAYER_ATTRS = (
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "linear_attn",
    "ssm",
    "mamba",
    "conv",
    "experts",
    "shared_expert",
    "shared_experts",
    "hyper_connection",
)

_DISALLOWED_ATTN_ATTRS = ("q_gate", "kv_a_proj_with_mqa", "latent_proj", "attn_gate")


PREFILL_CHUNK = 2048  # tokens per prompt chunk, as in WaterEngine and NemoChonkRunner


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
    half = q.shape[-1] // 2
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    c1, c2 = cos[..., :half], cos[..., half:]
    s1, s2 = sin[..., :half], sin[..., half:]
    return (
        torch.cat([q1 * c1 - q2 * s1, q2 * c2 + q1 * s2], dim=-1),
        torch.cat([k1 * c1 - k2 * s1, k2 * c2 + k1 * s2], dim=-1),
    )


def _resolve_decoder_backbone(model: nn.Module) -> Optional[Tuple[nn.Module, nn.Module]]:
    """Return (backbone, lm_head) if the model exposes a standard decoder stack."""
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", None)
    if lm_head is None or inner is None:
        return None
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if all(hasattr(inner, attr) for attr in ("embed_tokens", "layers", "norm")):
        return inner, lm_head
    return None


def _dir_safetensors_bytes(model_dir: str) -> int:
    return sum(
        os.path.getsize(os.path.join(model_dir, name))
        for name in os.listdir(model_dir)
        if name.endswith(".safetensors")
    )


class GenericWaterRunner:
    """Architecture-agnostic static-KV inference runner for Water Trellis2D and BF16 models."""

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int = 2048,
        prefer_flat_flash: bool = True,
        cpu_passthrough_regex: Optional[str] = None,
    ) -> None:
        self.model_dir = model_dir
        self.device = torch.device(device)
        self.dtype = dtype
        self.kv_spec = read_model_kv_spec(model_dir)
        self.n_experts, self.n_experts_per_tok = read_moe_config(model_dir)
        self.is_drafter = is_speculative_drafter(model_dir)
        self.active_weight_bytes = self._estimate_active_weight_bytes()

        self.model, self.cfg, self.text_cfg, self.is_water, self.load_stats = load_water_model(
            model_dir, self.device, dtype=dtype, cpu_passthrough_regex=cpu_passthrough_regex
        )

        native = int(self.kv_spec["max_position_embeddings"])
        if int(max_seq_len) > 0:
            self.max_seq_len = min(int(max_seq_len), native)
        else:
            # No explicit context: the largest one that fits beside the loaded weights.
            torch.cuda.empty_cache()
            free_b, _total_b = torch.cuda.mem_get_info(self.device)
            self.max_seq_len, _ = max_context_for_budget(
                native, int(free_b) - HEADROOM_BYTES,
                self.kv_spec["num_kv_heads"], self.kv_spec["head_dim"],
                self.kv_spec["layer_types"], self.kv_spec["sliding_window"],
            )
            if self.max_seq_len <= 0:
                raise RuntimeError(f"No VRAM left for the KV cache: {free_b / 1024 ** 3:.2f} GiB free after loading the weights")

        self.decode_backend = "uninitialized"
        self.kv_cache_bytes = static_kv_bytes(
            self.max_seq_len,
            self.kv_spec["num_kv_heads"],
            self.kv_spec["head_dim"],
            self.kv_spec["layer_types"],
            self.kv_spec["sliding_window"],
        )
        self._tok_buf = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self._pos_buf = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._pos_buf_2d = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self._pos0_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._q_pos_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._tree_mask_u8 = torch.ones((1, 1), device=self.device, dtype=torch.uint8)
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._logits_buf: Optional[torch.Tensor] = None
        self._compiled_step: Optional[Callable[[], torch.Tensor]] = None
        self._static_cache: Optional[StaticCache] = None
        self._cache_kwarg = (
            "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        )

        self._flat_cfg: Optional[Dict[str, Any]] = None
        self._flat_fused: bool = False
        self._q35_decoder: Any = None
        self._lfm3_decoder: Any = None
        self._k_caches: List[torch.Tensor] = []
        self._v_caches: List[torch.Tensor] = []
        self._cos_table: Optional[torch.Tensor] = None
        self._sin_table: Optional[torch.Tensor] = None
        self._prefer_flat_flash = prefer_flat_flash

    def _estimate_active_weight_bytes(self) -> int:
        total = _dir_safetensors_bytes(self.model_dir)
        if self.n_experts > 1 and self.n_experts_per_tok > 0:
            specs = scan_model_tensor_specs(self.model_dir)
            if any(len(sh) == 3 and "experts" in n for n, sh, _ in specs):
                inactive_frac = max(0.0, 1.0 - float(self.n_experts_per_tok) / float(self.n_experts))
                return int(round(total * (1.0 - 0.75 * inactive_frac)))
        return total

    def _probe_flat_decoder(self) -> Optional[Dict[str, Any]]:
        """Check whether the model matches the standard RMSNorm + RoPE + gated-MLP layout."""
        resolved = _resolve_decoder_backbone(self.model)
        if resolved is None:
            return None
        backbone, lm_head = resolved
        if not hasattr(backbone, "rotary_emb") or not hasattr(backbone.rotary_emb, "inv_freq"):
            return None
        layers = getattr(backbone, "layers", None)
        if not layers or len(layers) != int(self.kv_spec["num_layers"]) or self.n_experts > 1:
            return None
        if any(t not in ("full_attention", "sliding_attention") for t in self.kv_spec["layer_types"]):
            return None

        act_name = str(getattr(self.text_cfg, "hidden_act", "silu")).lower()
        act_fn = _ACT_FNS.get(act_name)
        n_heads = int(getattr(self.text_cfg, "num_attention_heads", 0))
        n_kv_heads = int(self.kv_spec["num_kv_heads"])
        head_dim = int(self.kv_spec["head_dim"])
        if act_fn is None or n_heads <= 0 or n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
            return None
        g = n_heads // n_kv_heads
        if (g & (g - 1)) != 0 or (head_dim & (head_dim - 1)) != 0 or not (16 <= head_dim <= 256):
            return None
        if backbone.rotary_emb.inv_freq.numel() * 2 != head_dim:
            return None

        for layer in layers:
            if any(hasattr(layer, a) for a in _DISALLOWED_LAYER_ATTRS):
                return None
            if not all(hasattr(layer, a) for a in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp")):
                return None
            attn, mlp = layer.self_attn, layer.mlp
            if any(hasattr(attn, a) for a in _DISALLOWED_ATTN_ATTRS):
                return None
            if not all(hasattr(attn, a) for a in ("q_proj", "k_proj", "v_proj", "o_proj")):
                return None
            if not all(hasattr(mlp, a) for a in ("gate_proj", "up_proj", "down_proj")):
                return None

        if not hasattr(backbone.norm, "weight"):
            return None
        attn0 = layers[0].self_attn
        return {
            "backbone": backbone,
            "lm_head": lm_head,
            "n_layers": len(layers),
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "rms_eps": float(getattr(self.text_cfg, "rms_norm_eps", 1e-6)),
            "attn_scale": float(getattr(attn0, "scaling", 1.0 / math.sqrt(head_dim))),
            "act_fn": act_fn,
            "is_silu": act_name in ("silu", "swish"),
            "has_qk_norm": hasattr(attn0, "q_norm") and hasattr(attn0, "k_norm"),
            "sliding_window": int(self.kv_spec["sliding_window"]),
            "layer_types": list(self.kv_spec["layer_types"]),
        }

    def _fuse_flat_layers(self, fc: Dict[str, Any], delete_originals: bool = False) -> Tuple[int, int, int]:
        """Vertically fuse sibling q/k/v (or k/v) and gate/up projections on the flat decoder."""
        bb = fc["backbone"]
        n_qkv = n_kv = n_gu = 0
        for layer in bb.layers:
            attn, mlp = layer.self_attn, layer.mlp
            if not hasattr(attn, "qkv_proj") and all(hasattr(attn, a) for a in ("q_proj", "k_proj", "v_proj")):
                qkv_mods = [attn.q_proj, attn.k_proj, attn.v_proj]
                if Trellis2DLinear.can_fuse_vertical(qkv_mods):
                    attn.qkv_proj = Trellis2DLinear.fuse_vertical(qkv_mods)
                    attn.qkv_splits = [m.N for m in qkv_mods]
                    n_qkv += 1
                    if delete_originals:
                        del attn.q_proj, attn.k_proj, attn.v_proj
                elif not hasattr(attn, "kv_proj") and Trellis2DLinear.can_fuse_vertical([attn.k_proj, attn.v_proj]):
                    attn.kv_proj = Trellis2DLinear.fuse_vertical([attn.k_proj, attn.v_proj])
                    attn.kv_splits = [attn.k_proj.N, attn.v_proj.N]
                    n_kv += 1
                    if delete_originals:
                        del attn.k_proj, attn.v_proj
            if not hasattr(mlp, "gu_proj") and all(hasattr(mlp, a) for a in ("gate_proj", "up_proj")):
                gu_mods = [mlp.gate_proj, mlp.up_proj]
                if Trellis2DLinear.can_fuse_vertical(gu_mods):
                    mlp.gu_proj = Trellis2DLinear.fuse_vertical(gu_mods)
                    mlp.gu_splits = [m.N for m in gu_mods]
                    n_gu += 1
                    if delete_originals:
                        del mlp.gate_proj, mlp.up_proj
        return n_qkv, n_kv, n_gu

    def _drop_fused_originals(self, fc: Dict[str, Any]) -> bool:
        dropped = False
        for layer in fc["backbone"].layers:
            attn, mlp = layer.self_attn, layer.mlp
            if hasattr(attn, "qkv_proj") and hasattr(attn, "q_proj"):
                del attn.q_proj, attn.k_proj, attn.v_proj
                dropped = True
            elif hasattr(attn, "kv_proj") and hasattr(attn, "k_proj"):
                del attn.k_proj, attn.v_proj
                dropped = True
            if hasattr(mlp, "gu_proj") and hasattr(mlp, "gate_proj"):
                del mlp.gate_proj, mlp.up_proj
                dropped = True
        return dropped

    def _clear_fused_projections(self, fc: Dict[str, Any]) -> None:
        for layer in fc["backbone"].layers:
            attn, mlp = layer.self_attn, layer.mlp
            for attr in ("qkv_proj", "qkv_splits", "kv_proj", "kv_splits"):
                if hasattr(attn, attr):
                    delattr(attn, attr)
            for attr in ("gu_proj", "gu_splits"):
                if hasattr(mlp, attr):
                    delattr(mlp, attr)

    def _init_flat_state(self, fc: Dict[str, Any]) -> None:
        if self._cos_table is not None:
            return
        rotary = fc["backbone"].rotary_emb
        inv_freq = rotary.inv_freq.to(device=self.device, dtype=torch.float32)
        attn_scaling = float(getattr(rotary, "attention_scaling", 1.0))
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_table = (emb.cos() * attn_scaling).to(self.dtype)
        self._sin_table = (emb.sin() * attn_scaling).to(self.dtype)

        sw, n_kv, hd = fc["sliding_window"], fc["n_kv_heads"], fc["head_dim"]
        self._k_caches, self._v_caches = [], []
        for lt in fc["layer_types"]:
            is_ring = lt == "sliding_attention" and sw > 0 and self.max_seq_len > sw
            cap = min(self.max_seq_len, sw + RING_EXTRA) if is_ring else self.max_seq_len
            kc = torch.zeros((1, n_kv, cap, hd), device=self.device, dtype=self.dtype)
            self._k_caches.append(kc)
            self._v_caches.append(torch.zeros_like(kc))
        self._fuse_flat_layers(fc, delete_originals=False)
        self._flat_cfg = fc

    def _reset_cache(self) -> None:
        for kc, vc in zip(self._k_caches, self._v_caches):
            kc.zero_()
            vc.zero_()
        if self._q35_decoder is not None:
            self._q35_decoder.reset_cache()
        if self._lfm3_decoder is not None:
            self._lfm3_decoder.reset_cache()
        if self._static_cache is not None:
            self._static_cache.reset()

    @torch.no_grad()
    def _flat_decode_step(self) -> torch.Tensor:
        fc = self._flat_cfg
        assert fc is not None and self._cos_table is not None and self._sin_table is not None
        bb = fc["backbone"]
        hd, n_h, n_kv = fc["head_dim"], fc["n_heads"], fc["n_kv_heads"]
        eps, scale, act_fn = fc["rms_eps"], fc["attn_scale"], fc["act_fn"]
        has_qk_norm, sw, layer_types = fc["has_qk_norm"], fc["sliding_window"], fc["layer_types"]

        h = bb.embed_tokens(self._tok_buf)
        cos = self._cos_table.index_select(0, self._pos_buf).view(1, 1, 1, hd)
        sin = self._sin_table.index_select(0, self._pos_buf).view(1, 1, 1, hd)
        base_pos = self._pos_buf.view(1, 1, 1, 1)

        for li in range(fc["n_layers"]):
            layer = bb.layers[li]
            attn, mlp = layer.self_attn, layer.mlp
            kc, vc = self._k_caches[li], self._v_caches[li]
            cap = kc.shape[2]
            is_ring = layer_types[li] == "sliding_attention" and sw > 0 and cap < self.max_seq_len

            if hasattr(attn, "qkv_proj"):
                if isinstance(attn.qkv_proj, Trellis2DLinear):
                    qkv_out = attn.qkv_proj.forward_from_rmsnorm(h, layer.input_layernorm.weight, eps)
                else:
                    r = _rms_norm(h, layer.input_layernorm.weight, eps)
                    qkv_out = attn.qkv_proj(r)
                q, k, v = qkv_out.split(attn.qkv_splits, dim=-1)
                q = q.view(1, 1, n_h, hd)
                k = k.view(1, 1, n_kv, hd)
                v = v.view(1, 1, n_kv, hd)
            elif hasattr(attn, "kv_proj"):
                r = _rms_norm(h, layer.input_layernorm.weight, eps)
                q = attn.q_proj(r).view(1, 1, n_h, hd)
                k, v = attn.kv_proj(r).split(attn.kv_splits, dim=-1)
                k = k.view(1, 1, n_kv, hd)
                v = v.view(1, 1, n_kv, hd)
            else:
                r = _rms_norm(h, layer.input_layernorm.weight, eps)
                q = attn.q_proj(r).view(1, 1, n_h, hd)
                k = attn.k_proj(r).view(1, 1, n_kv, hd)
                v = attn.v_proj(r).view(1, 1, n_kv, hd)
            if has_qk_norm:
                q = _rms_norm(q, attn.q_norm.weight, eps)
                k = _rms_norm(k, attn.k_norm.weight, eps)

            q, k = _apply_rope_single(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            v = v.transpose(1, 2)
            pos_idx = ((base_pos % cap) if is_ring else base_pos).expand(1, n_kv, 1, hd)
            kc.scatter_(2, pos_idx, k)
            vc.scatter_(2, pos_idx, v)

            attn_out = flash_decode_bf16(
                q,
                kc,
                vc,
                self._pos0_i32,
                self._q_pos_i32,
                self._tree_mask_u8,
                scale,
                sliding_window=sw if layer_types[li] == "sliding_attention" else 0,
                is_ring=is_ring,
                num_splits=8,
            )
            o_in = attn_out.transpose(1, 2).reshape(1, 1, n_h * hd)
            if isinstance(attn.o_proj, Trellis2DLinear):
                h = attn.o_proj(o_in, residual=h)
            else:
                h = h + attn.o_proj(o_in)
            if hasattr(mlp, "gu_proj"):
                if isinstance(mlp.gu_proj, Trellis2DLinear):
                    gu = mlp.gu_proj.forward_from_rmsnorm(h, layer.post_attention_layernorm.weight, eps)
                else:
                    r2 = _rms_norm(h, layer.post_attention_layernorm.weight, eps)
                    gu = mlp.gu_proj(r2)
                if fc["is_silu"] and hasattr(mlp.down_proj, "forward_silu_mul_fused"):
                    h = mlp.down_proj.forward_silu_mul_fused(gu, residual=h)
                else:
                    g_out, u_out = gu.split(mlp.gu_splits, dim=-1)
                    d_in = act_fn(g_out) * u_out
                    h = mlp.down_proj(d_in, residual=h) if isinstance(mlp.down_proj, Trellis2DLinear) else (h + mlp.down_proj(d_in))
            else:
                r2 = _rms_norm(h, layer.post_attention_layernorm.weight, eps)
                d_in = act_fn(mlp.gate_proj(r2)) * mlp.up_proj(r2)
                h = mlp.down_proj(d_in, residual=h) if isinstance(mlp.down_proj, Trellis2DLinear) else (h + mlp.down_proj(d_in))

        return fc["lm_head"](_rms_norm(h, bb.norm.weight, eps))

    def _init_static_cache(self) -> StaticCache:
        if self._static_cache is None:
            cache = StaticCache(config=self.cfg, max_cache_len=self.max_seq_len)
            try:
                cache.early_initialization(
                    batch_size=1,
                    num_heads=int(self.kv_spec["num_kv_heads"]),
                    head_dim=int(self.kv_spec["head_dim"]),
                    dtype=self.dtype,
                    device=self.device,
                )
            except Exception:
                pass
            self._static_cache = cache
        return self._static_cache

    @torch.no_grad()
    def _static_cache_step(self) -> torch.Tensor:
        cache = self._init_static_cache()
        kwargs: Dict[str, Any] = {
            "input_ids": self._tok_buf,
            "position_ids": self._pos_buf_2d,
            "cache_position": self._pos_buf,
            "use_cache": True,
            self._cache_kwarg: cache,
        }
        return self.model(**kwargs).logits

    @torch.no_grad()
    def _flat_prefill_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        fc = self._flat_cfg
        assert fc is not None and self._cos_table is not None and self._sin_table is not None
        bb = fc["backbone"]
        hd, n_h, n_kv = fc["head_dim"], fc["n_heads"], fc["n_kv_heads"]
        eps, scale, act_fn = fc["rms_eps"], fc["attn_scale"], fc["act_fn"]
        has_qk_norm, sw, layer_types = fc["has_qk_norm"], fc["sliding_window"], fc["layer_types"]
        B, T = input_ids.shape
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cos = self._cos_table.index_select(0, pos).view(1, 1, T, hd)
        sin = self._sin_table.index_select(0, pos).view(1, 1, T, hd)
        h = bb.embed_tokens(input_ids)
        n_rep = n_h // n_kv

        sliding_mask = None
        if sw > 0 and T > sw and any(lt == "sliding_attention" for lt in layer_types):
            idx = torch.arange(T, device=self.device)
            diff = idx[:, None] - idx[None, :]
            allow = (diff >= 0) & (diff < sw)
            sliding_mask = allow.view(1, 1, T, T)

        for li in range(fc["n_layers"]):
            layer = bb.layers[li]
            attn, mlp = layer.self_attn, layer.mlp
            r = _rms_norm(h, layer.input_layernorm.weight, eps)
            if hasattr(attn, "qkv_proj"):
                q, k, v = attn.qkv_proj(r).split(attn.qkv_splits, dim=-1)
            elif hasattr(attn, "kv_proj"):
                q = attn.q_proj(r)
                k, v = attn.kv_proj(r).split(attn.kv_splits, dim=-1)
            else:
                q, k, v = attn.q_proj(r), attn.k_proj(r), attn.v_proj(r)
            q = q.view(B, T, n_h, hd)
            k = k.view(B, T, n_kv, hd)
            v = v.view(B, T, n_kv, hd)
            if has_qk_norm:
                q = _rms_norm(q, attn.q_norm.weight, eps)
                k = _rms_norm(k, attn.k_norm.weight, eps)
            q, k = _apply_rope_single(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            v = v.transpose(1, 2)
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
            if layer_types[li] == "sliding_attention" and sliding_mask is not None:
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sliding_mask, scale=scale)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
            h = h + attn.o_proj(attn_out.transpose(1, 2).reshape(B, T, n_h * hd))
            r2 = _rms_norm(h, layer.post_attention_layernorm.weight, eps)
            if hasattr(mlp, "gu_proj"):
                gu = mlp.gu_proj(r2)
                if fc["is_silu"] and hasattr(mlp.down_proj, "forward_silu_mul_fused"):
                    h = h + mlp.down_proj.forward_silu_mul_fused(gu)
                else:
                    g_out, u_out = gu.split(mlp.gu_splits, dim=-1)
                    h = h + mlp.down_proj(act_fn(g_out) * u_out)
            else:
                h = h + mlp.down_proj(act_fn(mlp.gate_proj(r2)) * mlp.up_proj(r2))

        return fc["lm_head"](_rms_norm(h, bb.norm.weight, eps))

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward pass returning logits (B, T, V) for KLD / Top-1 / PPL eval."""
        ids = input_ids.to(self.device)
        if self._q35_decoder is not None and ids.shape[1] <= self.max_seq_len:
            return self._q35_decoder.forward_logits(ids)
        if self._lfm3_decoder is not None and ids.shape[1] <= self.max_seq_len:
            return self._lfm3_decoder.forward_logits(ids)
        if self._flat_fused and self._flat_cfg is not None and ids.shape[1] <= self.max_seq_len:
            return self._flat_prefill_logits(ids)
        out = self.model(input_ids=ids, use_cache=False)
        return out.logits if hasattr(out, "logits") else out[0]

    @torch.no_grad()
    def _try_capture_graph(self, step_fn: Callable[[], torch.Tensor]) -> bool:
        self._reset_cache()
        self._tok_buf.fill_(1)
        self._pos_buf.fill_(0)
        self._pos_buf_2d.fill_(0)
        self._pos0_i32.fill_(0)
        self._q_pos_i32.fill_(0)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = step_fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self._reset_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._logits_buf = step_fn()
        torch.cuda.synchronize(self.device)
        self._graph = graph
        self._reset_cache()
        return True

    @torch.no_grad()
    def capture_decode_graph(self) -> str:
        """Prepare the fastest supported static-KV single-token decode backend."""
        if self._prefer_flat_flash:
            fc = self._probe_flat_decoder()
            if fc is not None:
                try:
                    self._init_flat_state(fc)
                    if self._try_capture_graph(self._flat_decode_step):
                        if self._drop_fused_originals(fc):
                            self._flat_fused = True
                            torch.cuda.empty_cache()
                        self.decode_backend = "flat_flash_decode_graph"
                        return self.decode_backend
                except Exception:
                    self._clear_fused_projections(fc)
                    self._flat_fused = False
                    self._graph = None
                    self._flat_cfg = None
                    self._k_caches.clear()
                    self._v_caches.clear()
                    self._cos_table = None
                    self._sin_table = None

            from water.qwen3_5_runner import Qwen35FastDecoder, can_use_qwen35_fast
            if can_use_qwen35_fast(self.model, self.text_cfg):
                # No fallback: a failure here is an error to fix, not a reason to run PyTorch's layers.
                dec = Qwen35FastDecoder(
                    self.model,
                    self.text_cfg,
                    max_seq_len=self.max_seq_len,
                    device=self.device,
                    dtype=self.dtype,
                )
                self._q35_decoder = dec
                self._try_capture_graph(lambda: dec.step(self._tok_buf, self._pos0_i32))
                self.decode_backend = "qwen35_fused_flash_decode_graph"
                return self.decode_backend

            try:
                from water.lfm3_runner import Lfm3FastDecoder, can_use_lfm3_fast
                if can_use_lfm3_fast(self.model, self.text_cfg):
                    dec = Lfm3FastDecoder(
                        self.model,
                        self.text_cfg,
                        max_seq_len=self.max_seq_len,
                        device=self.device,
                        dtype=self.dtype,
                    )
                    self._lfm3_decoder = dec
                    if self._try_capture_graph(lambda: dec.step(self._tok_buf, self._pos0_i32, self._q_pos_i32)):
                        dec.drop_originals()
                        self.decode_backend = "lfm3_fused_flash_decode_graph"
                        return self.decode_backend
            except Exception as exc:
                print(f"[generic_runner] lfm3_fast fallback to static_cache_graph: {exc}", flush=True)
                if self._lfm3_decoder is not None:
                    self._lfm3_decoder.clear_fused()
                self._lfm3_decoder = None
                self._graph = None

        try:
            if self._try_capture_graph(self._static_cache_step):
                self.decode_backend = "static_cache_graph"
                return self.decode_backend
        except Exception:
            self._graph = None

        try:
            self._reset_cache()
            compiled = torch.compile(self._static_cache_step, mode="reduce-overhead")
            self._tok_buf.fill_(1)
            self._pos_buf.fill_(0)
            self._pos_buf_2d.fill_(0)
            _ = compiled()
            torch.cuda.synchronize(self.device)
            self._compiled_step = compiled
            self._reset_cache()
            self.decode_backend = "static_cache_compile"
            return self.decode_backend
        except Exception:
            self._compiled_step = None

        self._reset_cache()
        self.decode_backend = "static_cache_eager"
        return self.decode_backend

    @property
    def recurrent_decoder(self) -> Any:
        """The decoder that prefills in chunks and resumes from saved states (`PrefixSession`), or None."""
        return self._q35_decoder

    @property
    def attention_kv(self) -> torch.Tensor:
        return self.recurrent_decoder.attention_kv

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        return self.recurrent_decoder.recurrent_state()

    def reset_state(self) -> None:
        self._reset_cache()

    @torch.no_grad()
    def embed_tokens(self, ids: List[int]) -> torch.Tensor:
        """Token embeddings `(1, len(ids), H)`."""
        return self.model.get_input_embeddings()(torch.tensor([ids], device=self.device))

    def prefill(
        self,
        ids: List[int],
        pos0: int = 0,
        chunk_size: int = PREFILL_CHUNK,
        on_chunk: Optional[Callable[[int], bool]] = None,
    ) -> Optional[torch.Tensor]:
        """Logits `(1, V)` after `ids`, or None when `on_chunk(end)` stopped it."""
        return self.recurrent_decoder.prefill(self.embed_tokens(ids), pos0, chunk_size, on_chunk)

    @torch.no_grad()
    def decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        """Run one decode step at absolute position `pos` on the active backend."""
        if self.decode_backend == "uninitialized":
            self.capture_decode_graph()
        self._tok_buf.fill_(token_id)
        self._pos_buf.fill_(pos)
        self._pos_buf_2d.fill_(pos)
        self._pos0_i32.fill_(pos)
        self._q_pos_i32.fill_(pos if self._lfm3_decoder is not None else 0)
        if self._graph is not None:
            self._graph.replay()
            return self._logits_buf  # type: ignore[return-value]
        if self._compiled_step is not None:
            return self._compiled_step()
        return self._static_cache_step()

    @torch.no_grad()
    def benchmark_decode(self, n_steps: int = 128, warmup: int = 16) -> Tuple[float, float]:
        """Return (tok_per_sec, ms_per_tok) for static-KV single-token decode."""
        if self.decode_backend == "uninitialized":
            self.capture_decode_graph()
        self._reset_cache()

        tok = 1
        for i in range(warmup):
            logits = self.decode_step(tok, i)
            tok = int(logits[0, -1].argmax().item())
        torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        for i in range(warmup, warmup + n_steps):
            self._tok_buf.fill_(tok)
            self._pos_buf.fill_(i)
            self._pos_buf_2d.fill_(i)
            self._pos0_i32.fill_(i)
            if self._lfm3_decoder is not None:
                self._q_pos_i32.fill_(i)
            if self._graph is not None:
                self._graph.replay()
            elif self._compiled_step is not None:
                _ = self._compiled_step()
            else:
                _ = self._static_cache_step()
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        return n_steps / dt, (dt / n_steps) * 1000.0

    @torch.no_grad()
    def check_single_step_parity(self, token_id: int = 1) -> Dict[str, float]:
        """Compare single-token decode logits against full `forward_logits` at pos=0."""
        ref = self.forward_logits(torch.tensor([[token_id]], dtype=torch.long))[0, 0].float()
        self._reset_cache()
        got = self.decode_step(token_id, 0)[0, -1].float()
        diff = (ref - got).abs()
        return {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "cosine_sim": float(F.cosine_similarity(ref.unsqueeze(0), got.unsqueeze(0)).item()),
            "top1_match": float(ref.argmax().item() == got.argmax().item()),
        }

    def describe(self, hbm_gb_s: float = 936.0) -> Dict[str, Any]:
        """Return runner metadata, exact KV bytes, and roofline tok/s prediction."""
        return {
            "model_dir": self.model_dir,
            "model_type": self.kv_spec["model_type"],
            "is_water": self.is_water,
            "is_drafter": self.is_drafter,
            "decode_backend": self.decode_backend,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.kv_spec["num_layers"],
            "kv_cache_bytes": self.kv_cache_bytes,
            "active_weight_bytes": self.active_weight_bytes,
            "roofline_tok_s": round(
                predict_decode_tok_s(self.active_weight_bytes, self.kv_spec["num_layers"], hbm_gb_s), 1
            ),
            "load_stats": self.load_stats,
        }


__all__ = ["GenericWaterRunner", "load_water_model"]

"""Vertically-fused, CUDA-graphed single-token decode runner for Qwen3.5 (0.8B/2B/4B/9B)."""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from water.serving.flash_decode import flash_decode_bf16
from water.trellis2d import (
    Trellis2DLinear,
    fused_rmsnorm_bf16,
    fused_sigmoid_mul_bf16,
    fused_silu_mul_bf16,
)

_Q35_LIB: Optional[ctypes.CDLL] = None


def _find_nvcc() -> str:
    for cand in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc", "nvcc"):
        if os.path.isfile(cand) or cand == "nvcc":
            return cand
    return "nvcc"


def get_qwen35_lib() -> ctypes.CDLL:
    global _Q35_LIB
    if _Q35_LIB is not None:
        return _Q35_LIB
    cu_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "kernels",
        "qwen3_5_fast.cu",
    )
    with open(cu_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:10]
    so_path = f"/tmp/libwater_qwen35_fast_{sha}.so"
    if not os.path.isfile(so_path):
        nvcc = _find_nvcc()
        maj, min_ = torch.cuda.get_device_capability()
        arch = f"sm_{maj}{min_}"
        tmp_so = f"{so_path}.{os.getpid()}.tmp"
        subprocess.run(
            [nvcc, "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", cu_path, "-o", tmp_so],
            check=True,
        )
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(so_path)
    u64, i32, f32, vp = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p

    lib.launch_qwen35_gdn_ab_proj.argtypes = [u64, u64, u64, i32, i32, vp]
    lib.launch_qwen35_gdn_conv_gate.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, vp,
    ]
    lib.launch_qwen35_gdn_recurrent_silu_norm.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, f32, u64, f32, i32, i32, vp,
    ]
    lib.launch_qwen35_attn_qkv_prep.argtypes = [
        u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, f32, i32, i32, i32, vp,
    ]
    _Q35_LIB = lib
    return lib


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


class Qwen35FastDecoder:
    """Zero-overhead vertically-fused static-KV single-token decoder for Qwen3.5."""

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
        try:
            self.lib: Optional[ctypes.CDLL] = get_qwen35_lib()
        except Exception as exc:
            print(f"[qwen35-fast] nvcc unavailable ({exc}); using PyTorch CUDA-graph step fallback", flush=True)
            self.lib = None

        self.gdn_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.attn_layers = [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]
        self.gdn_idx = {li: gi for gi, li in enumerate(self.gdn_layers)}
        self.attn_idx = {li: ai for ai, li in enumerate(self.attn_layers)}

        self.fusion_stats = self._fuse_and_prefold()

        # Precompute 1D partial RoPE cos/sin table: (max_seq_len, 64) float32
        rope_theta = float(text_cfg.rope_parameters["rope_theta"])
        partial = float(text_cfg.rope_parameters.get("partial_rotary_factor", 0.25))
        rot_dim = int(256 * partial)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim))
        pos = torch.arange(self.max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_table = emb.cos().contiguous()
        self.sin_table = emb.sin().contiguous()

        # Static KV caches for full-attention layers
        self.k_caches = [
            torch.zeros((1, self.attn_hkv, self.max_seq_len, 256), device=device, dtype=dtype)
            for _ in self.attn_layers
        ]
        self.v_caches = [
            torch.zeros((1, self.attn_hkv, self.max_seq_len, 256), device=device, dtype=dtype)
            for _ in self.attn_layers
        ]

        # Static GDN states for linear-attention layers
        n_gdn = len(self.gdn_layers)
        self.gdn_conv_state = torch.zeros((n_gdn, self.gdn_c, 4), device=device, dtype=dtype)
        self.gdn_rec_state = torch.zeros((n_gdn, self.gdn_hv, 128, 128), device=device, dtype=torch.float32)

        # Static single-token workspaces (CUDA-graph safe)
        self.ws_ab = torch.empty((1, 2 * self.gdn_hv), device=device, dtype=dtype)
        self.ws_gdn_q = torch.empty((1, self.gdn_kd), device=device, dtype=dtype)
        self.ws_gdn_k = torch.empty((1, self.gdn_kd), device=device, dtype=dtype)
        self.ws_gdn_v = torch.empty((1, self.gdn_vd), device=device, dtype=dtype)
        self.ws_gdn_b = torch.empty((1, self.gdn_hv), device=device, dtype=dtype)
        self.ws_gdn_g = torch.empty((1, self.gdn_hv), device=device, dtype=torch.float32)
        self.ws_gdn_o = torch.empty((1, self.gdn_vd), device=device, dtype=dtype)

        self.ws_attn_q = torch.empty((1, self.attn_h, 1, 256), device=device, dtype=dtype)
        self.ws_attn_gate = torch.empty((1, 1, self.attn_qd), device=device, dtype=dtype)
        self._q_pos_i32 = torch.zeros((1,), device=device, dtype=torch.int32)
        self._tree_mask_u8 = torch.ones((1, 1), device=device, dtype=torch.uint8)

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
        for kc, vc in zip(self.k_caches, self.v_caches):
            kc.zero_()
            vc.zero_()
        self.gdn_conv_state.zero_()
        self.gdn_rec_state.zero_()

    @torch.no_grad()
    def step(self, tok_buf: torch.Tensor, pos0_i32: torch.Tensor) -> torch.Tensor:
        """Execute one CUDA-graph-capturable decode step for `tok_buf` `(1, 1)` at `pos0_i32` `(1,)`."""
        stream = torch.cuda.current_stream(self.device).cuda_stream
        h = self.lm.embed_tokens(tok_buf)
        lib = self.lib

        for li, layer in enumerate(self.layers):
            res = h
            hn = fused_rmsnorm_bf16(h, self.in_norms[li], self.eps)

            if self.layer_types[li] == "linear_attention":
                gdn = layer.linear_attn
                gi = self.gdn_idx[li]
                if hasattr(gdn, "qkvz_proj"):
                    qkvz = gdn.qkvz_proj(hn)
                    qkv = qkvz[:, :, : self.gdn_c]
                    z = qkvz[:, :, self.gdn_c :]
                else:
                    qkv = gdn.in_proj_qkv(hn)
                    z = gdn.in_proj_z(hn)

                if lib is not None:
                    lib.launch_qwen35_gdn_ab_proj(
                        hn.data_ptr(), self.gdn_ab_w[li].data_ptr(), self.ws_ab.data_ptr(),
                        self.hidden_size, 2 * self.gdn_hv, stream,
                    )
                    lib.launch_qwen35_gdn_conv_gate(
                        qkv.data_ptr(), self.ws_ab.data_ptr(),
                        self.gdn_conv_state[gi].data_ptr(), self.gdn_conv_w[li].data_ptr(),
                        self.ws_gdn_q.data_ptr(), self.ws_gdn_k.data_ptr(), self.ws_gdn_v.data_ptr(),
                        self.gdn_A_log[li].data_ptr(), self.gdn_dt_bias[li].data_ptr(),
                        self.ws_gdn_b.data_ptr(), self.ws_gdn_g.data_ptr(),
                        self.gdn_hk, self.gdn_hv, stream,
                    )
                    lib.launch_qwen35_gdn_recurrent_silu_norm(
                        self.ws_gdn_q.data_ptr(), self.ws_gdn_k.data_ptr(),
                        self.ws_gdn_v.data_ptr(), z.data_ptr(),
                        self.ws_gdn_g.data_ptr(), self.ws_gdn_b.data_ptr(),
                        self.gdn_rec_state[gi].data_ptr(), self.gdn_norm_w[li].data_ptr(),
                        self.eps, self.ws_gdn_o.data_ptr(), self.gdn_q_scale,
                        self.gdn_hk, self.gdn_hv, stream,
                    )
                    attn_out = gdn.out_proj(self.ws_gdn_o.view(1, 1, self.gdn_vd))
                else:
                    import torch.nn.functional as F

                    ab = F.linear(hn.view(1, self.hidden_size), self.gdn_ab_w[li])
                    a_val = ab[:, : self.gdn_hv].float()
                    b_val = torch.sigmoid(ab[:, self.gdn_hv :].float())
                    g_val = -self.gdn_A_log[li].exp() * F.softplus(a_val + self.gdn_dt_bias[li])

                    cs = self.gdn_conv_state[gi]
                    cs[:, :3].copy_(cs[:, 1:].clone())
                    cs[:, 3].copy_(qkv.view(self.gdn_c))
                    conv_out = F.silu((cs.float() * self.gdn_conv_w[li].float()).sum(dim=-1))

                    q_vec, k_vec, v_vec = torch.split(conv_out, [self.gdn_kd, self.gdn_kd, self.gdn_vd], dim=0)
                    q_h = F.normalize(q_vec.view(self.gdn_hk, 128), p=2, dim=-1, eps=1e-6) * self.gdn_q_scale
                    k_h = F.normalize(k_vec.view(self.gdn_hk, 128), p=2, dim=-1, eps=1e-6)
                    if self.gdn_hv != self.gdn_hk:
                        rep = self.gdn_hv // self.gdn_hk
                        q_h = q_h.repeat_interleave(rep, dim=0)
                        k_h = k_h.repeat_interleave(rep, dim=0)
                    v_h = v_vec.view(self.gdn_hv, 128)

                    rec = self.gdn_rec_state[gi]
                    rec.mul_(g_val.view(self.gdn_hv, 1, 1).exp())
                    kv_mem = torch.einsum("hij,hi->hj", rec, k_h)
                    delta = (v_h - kv_mem) * b_val.view(self.gdn_hv, 1)
                    rec.add_(torch.einsum("hi,hj->hij", k_h, delta))
                    o_h = torch.einsum("hij,hi->hj", rec, q_h)
                    rms = torch.rsqrt(o_h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                    o_h = (o_h * rms * self.gdn_norm_w[li].view(1, 128)) * F.silu(z.view(self.gdn_hv, 128).float())
                    attn_out = gdn.out_proj(o_h.to(self.dtype).view(1, 1, self.gdn_vd))
            else:
                attn = layer.self_attn
                ai = self.attn_idx[li]
                if hasattr(attn, "qkv_proj"):
                    qkv = attn.qkv_proj(hn)
                    qg_p = qkv.data_ptr()
                    k_p = qg_p + (2 * self.attn_qd) * 2
                    v_p = k_p + self.attn_kvd * 2
                else:
                    qg = attn.q_proj(hn)
                    k_t = attn.k_proj(hn)
                    v_t = attn.v_proj(hn)
                    qg_p, k_p, v_p = qg.data_ptr(), k_t.data_ptr(), v_t.data_ptr()

                kc = self.k_caches[ai]
                vc = self.v_caches[ai]
                if lib is not None:
                    lib.launch_qwen35_attn_qkv_prep(
                        qg_p, k_p, v_p,
                        self.attn_q_norm[li].data_ptr(), self.attn_k_norm[li].data_ptr(),
                        self.cos_table.data_ptr(), self.sin_table.data_ptr(),
                        pos0_i32.data_ptr(),
                        self.ws_attn_q.data_ptr(), self.ws_attn_gate.data_ptr(),
                        kc.data_ptr(), vc.data_ptr(),
                        self.eps, self.max_seq_len, self.attn_h, self.attn_hkv, stream,
                    )
                    ao = flash_decode_bf16(
                        self.ws_attn_q, kc, vc,
                        pos0_i32, self._q_pos_i32, self._tree_mask_u8,
                        self.attn_scale, sliding_window=0, is_ring=False, num_splits=16,
                    )
                    ao_flat = ao.transpose(1, 2).reshape(1, 1, self.attn_qd)
                    attn_out = attn.o_proj(fused_sigmoid_mul_bf16(ao_flat, self.ws_attn_gate))
                else:
                    if hasattr(attn, "qkv_proj"):
                        qg_t, k_t, v_t = torch.split(qkv, [2 * self.attn_qd, self.attn_kvd, self.attn_kvd], dim=-1)
                    else:
                        qg_t = qg
                    q_r, gate_t = torch.chunk(qg_t.view(1, 1, self.attn_h, 512), 2, dim=-1)
                    gate_t = gate_t.reshape(1, 1, self.attn_qd)
                    q_f = q_r.float()
                    q_f = q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.attn_q_norm[li].view(1, 1, 1, 256)
                    k_f = k_t.view(1, 1, self.attn_hkv, 256).float()
                    k_f = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.attn_k_norm[li].view(1, 1, 1, 256)

                    p_idx = pos0_i32.long()
                    cos_p = self.cos_table.index_select(0, p_idx).view(1, 1, 1, 64)
                    sin_p = self.sin_table.index_select(0, p_idx).view(1, 1, 1, 64)

                    def _rot64(t_in: torch.Tensor) -> torch.Tensor:
                        rot = t_in[..., :64]
                        r1, r2 = rot[..., :32], rot[..., 32:]
                        rot_out = torch.cat([r1 * cos_p[..., :32] - r2 * sin_p[..., :32], r2 * cos_p[..., 32:] + r1 * sin_p[..., 32:]], dim=-1)
                        return torch.cat([rot_out, t_in[..., 64:]], dim=-1)

                    q_out = _rot64(q_f).to(self.dtype).transpose(1, 2)  # (1, H, 1, 256)
                    k_out = _rot64(k_f).to(self.dtype).transpose(1, 2)  # (1, Hkv, 1, 256)
                    v_out = v_t.view(1, 1, self.attn_hkv, 256).transpose(1, 2)
                    kc.index_copy_(2, p_idx, k_out)
                    vc.index_copy_(2, p_idx, v_out)
                    ao = flash_decode_bf16(
                        q_out, kc, vc,
                        pos0_i32, self._q_pos_i32, self._tree_mask_u8,
                        self.attn_scale, sliding_window=0, is_ring=False, num_splits=16,
                    )
                    ao_flat = ao.transpose(1, 2).reshape(1, 1, self.attn_qd)
                    attn_out = attn.o_proj(fused_sigmoid_mul_bf16(ao_flat, gate_t))

            h = res + attn_out
            res2 = h
            hn2 = fused_rmsnorm_bf16(h, self.post_norms[li], self.eps)
            mlp = layer.mlp
            if hasattr(mlp, "gu_proj"):
                gu = mlp.gu_proj(hn2)
                if hasattr(mlp.down_proj, "forward_silu_mul_fused"):
                    mlp_out = mlp.down_proj.forward_silu_mul_fused(gu)
                else:
                    mlp_out = mlp.down_proj(fused_silu_mul_bf16(gu))
            else:
                mlp_out = mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))
            h = res2 + mlp_out

        last_h = fused_rmsnorm_bf16(h, self.final_norm, self.eps)
        return self.lm_head(last_h)

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Full-sequence forward pass after vertical fusion (for KLD/PPL eval after graph capture)."""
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

    @torch.no_grad()
    def prefill_embeds(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Batched prefill from embeddings `(1, T, H)` populating KV and GDN decode caches.

        Returns the last-token logits `(1, 1, V)` so subsequent tokens can run directly
        on the CUDA-graphed single-token `step()`.
        """
        import torch.nn.functional as F
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb,
            causal_conv1d_fn,
            torch_chunk_gated_delta_rule,
        )

        B, T, _ = inputs_embeds.shape
        if B != 1:
            raise ValueError(f"Qwen35FastDecoder.prefill_embeds requires batch size 1, got {B}")
        if T <= 0 or T > self.max_seq_len:
            raise ValueError(f"Prefill length {T} out of bounds [1, {self.max_seq_len}]")

        self.reset_cache()
        h = inputs_embeds.to(device=self.device, dtype=self.dtype)
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cos = self.cos_table.index_select(0, pos).to(h.dtype).unsqueeze(0)
        sin = self.sin_table.index_select(0, pos).to(h.dtype).unsqueeze(0)

        for li, layer in enumerate(self.layers):
            res = h
            hn = fused_rmsnorm_bf16(h, self.in_norms[li], self.eps)
            if self.layer_types[li] == "linear_attention":
                gdn = layer.linear_attn
                gi = self.gdn_idx[li]
                if hasattr(gdn, "qkvz_proj"):
                    qkvz = gdn.qkvz_proj(hn)
                    qkv = qkvz[:, :, : self.gdn_c]
                    z = qkvz[:, :, self.gdn_c :]
                else:
                    qkv = gdn.in_proj_qkv(hn)
                    z = gdn.in_proj_z(hn)
                b = gdn.in_proj_b(hn)
                a = gdn.in_proj_a(hn)

                qkv_ct = qkv[0].transpose(0, 1).contiguous()
                if T >= 4:
                    self.gdn_conv_state[gi].copy_(qkv_ct[:, -4:])
                else:
                    self.gdn_conv_state[gi].zero_()
                    self.gdn_conv_state[gi][:, 4 - T :].copy_(qkv_ct)

                qkv = causal_conv1d_fn(
                    qkv.transpose(1, 2),
                    gdn.conv1d.weight.squeeze(1),
                    gdn.conv1d.bias,
                    activation=gdn.activation,
                ).transpose(1, 2)
                q, k, v = torch.split(qkv, [self.gdn_kd, self.gdn_kd, self.gdn_vd], dim=-1)
                q = q.reshape(B, T, self.gdn_hk, 128)
                k = k.reshape(B, T, self.gdn_hk, 128)
                v = v.reshape(B, T, self.gdn_hv, 128)
                beta = b.sigmoid()
                g = -self.gdn_A_log[li].exp() * F.softplus(a.float() + self.gdn_dt_bias[li])
                core, last_state = torch_chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=g,
                    beta=beta,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                if last_state is not None:
                    self.gdn_rec_state[gi].copy_(last_state[0].to(dtype=torch.float32))
                core = gdn.norm(core.reshape(-1, 128), z.reshape(-1, 128)).reshape(B, T, self.gdn_vd)
                attn_out = gdn.out_proj(core)
            else:
                attn = layer.self_attn
                ai = self.attn_idx[li]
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
                self.k_caches[ai][:, :, :T, :].copy_(k)
                self.v_caches[ai][:, :, :T, :].copy_(v)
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

        last_h = fused_rmsnorm_bf16(h[:, -1:, :], self.final_norm, self.eps)
        return self.lm_head(last_h)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Batched prefill from token IDs `(1, T)` populating KV and GDN decode caches."""
        h = self.lm.embed_tokens(input_ids.to(self.device))
        return self.prefill_embeds(h)

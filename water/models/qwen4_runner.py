"""Pure CUDA C++ + CUDA-Graphed Fast Runner for Qwen4-35B-A3B (Trellis2D + Deferred-Commit GDN/PLE)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.models.qwen4_kernels import Qwen4Kernels
from water.codecs.trellis2d import Trellis2DLinear, Trellis2DMoEExperts, fused_silu_mul_bf16


class Qwen4FastRunner:
    """Zero-HF-overhead, vertically-fused, ping-pong CUDA-graphed runner for Qwen4MoeForCausalLM."""

    def __init__(
        self,
        hf_model: nn.Module,
        max_seq_len: int = 2048,
        block_size: int = 8,
        device: torch.device = torch.device("cuda"),
    ):
        self.model = hf_model
        self.lm = hf_model.model
        self.layers = self.lm.layers
        self.cfg = hf_model.config
        self.tc = getattr(self.cfg, "text_config", self.cfg)
        self.device = device
        self.dtype = torch.bfloat16
        self.max_seq_len = int(max_seq_len)
        self.block_size = int(block_size)
        self.eps = float(getattr(self.tc, "rms_norm_eps", 1e-6))
        self.num_layers = len(self.layers)
        self.layer_types = list(self.tc.layer_types)
        self.lib = Qwen4Kernels(torch.device(device))

        self.gdn_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.attn_layers = [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]
        self.gdn_idx = {li: gi for gi, li in enumerate(self.gdn_layers)}
        self.attn_idx = {li: ai for ai, li in enumerate(self.attn_layers)}
        self.ple_layers = [i for i, layer in enumerate(self.layers) if getattr(layer, "ple", None) is not None]

        # 1. Pre-fold weights and vertically fuse sibling Trellis2D linears
        self._fuse_and_prefold()

        # 2. Precompute RoPE cos/sin tables (max_seq_len, 64) float32
        pos = torch.arange(self.max_seq_len, device=device, dtype=torch.long)
        pos3 = pos.view(1, 1, -1).expand(3, 1, -1)
        dummy = torch.empty((1, 1, 2048), device=device, dtype=self.dtype)
        cos_t, sin_t = self.lm.rotary_emb(dummy, pos3)
        self.cos_table = cos_t[0].float().contiguous()  # (max_seq_len, 64)
        self.sin_table = sin_t[0].float().contiguous()  # (max_seq_len, 64)

        # 3. Allocate static KV caches for the 10 full-attention layers
        n_attn = len(self.attn_layers)
        self.k_caches = [
            torch.zeros((2, self.max_seq_len, 256), device=device, dtype=self.dtype)
            for _ in range(n_attn)
        ]
        self.v_caches = [
            torch.zeros((2, self.max_seq_len, 256), device=device, dtype=self.dtype)
            for _ in range(n_attn)
        ]

        # 4. Allocate static deferred-commit states for the 30 GDN layers + ping-pong buffers (0/1)
        n_gdn = len(self.gdn_layers)
        B = self.block_size
        self.gdn_conv_state = torch.zeros((n_gdn, 8192, 4), device=device, dtype=self.dtype)
        self.gdn_conv_prev = torch.zeros((n_gdn, B, 8192), device=device, dtype=self.dtype)
        self.gdn_rec_state = torch.zeros((n_gdn, 32, 128, 128), device=device, dtype=torch.float32)
        self.gdn_K_buf = [torch.zeros((n_gdn, B, 2048), device=device, dtype=self.dtype) for _ in range(2)]
        self.gdn_V_buf = [torch.zeros((n_gdn, B, 4096), device=device, dtype=self.dtype) for _ in range(2)]
        self.gdn_G_buf = [torch.zeros((n_gdn, B, 32), device=device, dtype=torch.float32) for _ in range(2)]
        self.gdn_B_buf = [torch.zeros((n_gdn, B, 32), device=device, dtype=self.dtype) for _ in range(2)]

        # 5. Allocate static PLE conv states + token context ring
        self.ple_conv_state: Dict[int, torch.Tensor] = {}
        self.ple_conv_prev: Dict[int, torch.Tensor] = {}
        self.ple_ctx: Dict[int, List[int]] = {}
        for li in self.ple_layers:
            self.ple_conv_state[li] = torch.zeros((8192, 9), device=device, dtype=self.dtype)
            self.ple_conv_prev[li] = torch.zeros((B, 8192), device=device, dtype=self.dtype)
            self.ple_ctx[li] = []

        # 6. Preallocate static workspaces for verify/decode (T <= block_size)
        self.ws_streams = torch.empty((B, 8192), device=device, dtype=self.dtype)
        self.ws_normed = torch.empty((B, 8192), device=device, dtype=self.dtype)
        self.ws_mixed = torch.empty((B, 2048), device=device, dtype=self.dtype)
        self.ws_gdn_q = torch.empty((B, 2048), device=device, dtype=self.dtype)
        self.ws_gdn_o = torch.empty((B, 4096), device=device, dtype=self.dtype)
        self.ws_attn_q = torch.empty((16, B, 256), device=device, dtype=self.dtype)
        self.ws_attn_gate = torch.empty((B, 4096), device=device, dtype=self.dtype)
        self.ws_attn_flat = torch.empty((B, 4096), device=device, dtype=self.dtype)
        self.ws_moe_out = torch.empty((B, 2048), device=device, dtype=self.dtype)
        self.ws_inj = torch.empty((B, 4), device=device, dtype=self.dtype)
        self.ws_ab = torch.empty((B, 64), device=device, dtype=self.dtype)
        self.ws_r_idx = torch.empty((B, 8), device=device, dtype=torch.int32)
        self.ws_r_w = torch.empty((B, 8), device=device, dtype=self.dtype)
        self.ws_hc_m = torch.empty((B, 256), device=device, dtype=self.dtype)
        self.ws_hc_sk = 8
        self.ws_hc_scratch = torch.empty((self.ws_hc_sk, 272, 8), device=device, dtype=torch.float32)
        self.ws_hc_counters = torch.zeros((17,), device=device, dtype=torch.int32)

        # Device scalars for CUDA graphs
        self._g_past = torch.zeros(1, device=device, dtype=torch.int32)
        self._g_r_prev = torch.zeros(1, device=device, dtype=torch.int32)
        self._g_ids = torch.zeros((B,), device=device, dtype=torch.long)
        self._g_ple_embs = {li: torch.zeros((B, 2048), device=device, dtype=self.dtype) for li in self.ple_layers}
        self._tril_B = torch.tril(torch.ones((B, B), device=device, dtype=torch.bool))
        self._ple_meta = {}
        for li in self.ple_layers:
            pe = self.layers[li].ple.ple_embedding
            self._ple_meta[li] = (
                pe.context_len, int(pe.eos_token_id), int(pe.ngram_size), int(pe.heads_per_ngram),
                [int(x) for x in pe.layer_multipliers.cpu().tolist()],
                [int(x) for x in pe.ngram_heads_vocab_sizes.cpu().tolist()],
                [int(x) for x in pe.ngram_heads_offsets.cpu().tolist()],
                pe.ngram_embedding,
            )

        # State tracking
        self.seq_len = 0
        self._phase = 0
        self._verify_graphs: Dict[int, dict] = {}
        self._capture_ids: List[int] = []
        self._g_cap_buf: Optional[torch.Tensor] = None

    def _fuse_and_prefold(self) -> None:
        dev = self.device

        def fold_norm(norm_mod) -> torch.Tensor:
            return (1.0 + norm_mod.weight.data.float()).to(dev).contiguous()

        def quant_row_i8(w_bf16: torch.Tensor, mult: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
            wf = w_bf16.float() * mult
            sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
            q = torch.clamp(torch.round(wf / sc.unsqueeze(-1)), -127, 127).to(torch.int8).contiguous()
            return q.to(dev), sc.to(dev, dtype=torch.float32).contiguous()

        self.attn_hc_norm = []
        self.attn_hc_down = []
        self.attn_hc_down_s = []
        self.attn_hc_up = []
        self.attn_hc_up_s = []
        self.attn_hc_inj = []
        self.mlp_hc_norm = []
        self.mlp_hc_down = []
        self.mlp_hc_down_s = []
        self.mlp_hc_up = []
        self.mlp_hc_up_s = []
        self.mlp_hc_inj = []

        self.gdn_ab_w: Dict[int, torch.Tensor] = {}
        self.gdn_conv_w: Dict[int, torch.Tensor] = {}
        self.gdn_A_log: Dict[int, torch.Tensor] = {}
        self.gdn_dt_bias: Dict[int, torch.Tensor] = {}
        self.gdn_norm_w: Dict[int, torch.Tensor] = {}
        self.attn_q_norm: Dict[int, torch.Tensor] = {}
        self.attn_k_norm: Dict[int, torch.Tensor] = {}
        self.ple_norm_k: Dict[int, torch.Tensor] = {}
        self.ple_norm_q: Dict[int, torch.Tensor] = {}
        self.ple_norm_c: Dict[int, torch.Tensor] = {}
        self.ple_conv_w: Dict[int, torch.Tensor] = {}

        n_qkv, n_qkvz, n_sgu = 0, 0, 0
        for li, layer in enumerate(self.layers):
            ahc = layer.attn_hyper_connection
            self.attn_hc_norm.append(fold_norm(ahc.hc_norm))
            q, sc = quant_row_i8(ahc.input_mix_weight_down.weight.data, 0.25)
            self.attn_hc_down.append(q); self.attn_hc_down_s.append(sc)
            q, sc = quant_row_i8(ahc.input_mix_weight_up.weight.data, 1.0)
            self.attn_hc_up.append(q); self.attn_hc_up_s.append(sc)
            self.attn_hc_inj.append(ahc.block_inject_weight.weight.data.to(self.dtype).contiguous())
            ahc.input_mix_weight_down.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)
            ahc.input_mix_weight_up.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)

            mhc = layer.mlp_hyper_connection
            self.mlp_hc_norm.append(fold_norm(mhc.hc_norm))
            q, sc = quant_row_i8(mhc.input_mix_weight_down.weight.data, 0.25)
            self.mlp_hc_down.append(q); self.mlp_hc_down_s.append(sc)
            q, sc = quant_row_i8(mhc.input_mix_weight_up.weight.data, 1.0)
            self.mlp_hc_up.append(q); self.mlp_hc_up_s.append(sc)
            self.mlp_hc_inj.append(mhc.block_inject_weight.weight.data.to(self.dtype).contiguous())
            mhc.input_mix_weight_down.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)
            mhc.input_mix_weight_up.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)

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
                self.attn_q_norm[li] = fold_norm(attn.q_norm)
                self.attn_k_norm[li] = fold_norm(attn.k_norm)

            sh = layer.mlp.shared_expert
            if hasattr(sh, "gate_proj") and hasattr(sh, "up_proj"):
                mods = [sh.gate_proj, sh.up_proj]
                if Trellis2DLinear.can_fuse_vertical(mods):
                    sh.gu_proj = Trellis2DLinear.fuse_vertical(mods)
                    del sh.gate_proj, sh.up_proj
                    n_sgu += 1

            if li in self.ple_layers:
                ple = layer.ple
                self.ple_norm_k[li] = fold_norm(ple.norm_key)
                self.ple_norm_q[li] = fold_norm(ple.norm_query)
                self.ple_norm_c[li] = fold_norm(ple.norm_conv)
                self.ple_conv_w[li] = ple.conv1d.weight.data.squeeze(1).to(dev, dtype=self.dtype).contiguous()

        mix = self.lm.hyper_connection_mixer
        self.mixer_norm = fold_norm(mix.hc_norm)
        self.mixer_down, self.mixer_down_s = quant_row_i8(mix.input_mix_weight_down.weight.data, 0.25)
        self.mixer_up, self.mixer_up_s = quant_row_i8(mix.input_mix_weight_up.weight.data, 1.0)
        mix.input_mix_weight_down.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)
        mix.input_mix_weight_up.weight = nn.Parameter(torch.empty(0, device=dev), requires_grad=False)

        torch.cuda.empty_cache()
        print(
            f"[qwen4-fast] Vertically fused {n_qkv} attn QKV, {n_qkvz} GDN QKVZ, {n_sgu} shared-expert GU layers!",
            flush=True,
        )

    def reset(self) -> None:
        self.seq_len = 0
        self._phase = 0
        self._g_past.zero_()
        self._g_r_prev.zero_()
        self.gdn_conv_state.zero_()
        self.gdn_conv_prev.zero_()
        self.gdn_rec_state.zero_()
        for li in self.ple_layers:
            self.ple_conv_state[li].zero_()
            self.ple_conv_prev[li].zero_()
            self.ple_ctx[li] = []

    @torch.no_grad()
    def _compute_ple_emb(self, li: int, tokens: List[int]) -> torch.Tensor:
        """Zero-overhead pure-Python n-gram hash + OnDemandNgramEmbedding gather -> (T, 2048) BF16 on GPU."""
        ctx_len, eos, ngram_size, hpn, mult, vsizes, voffs, ng_mod = self._ple_meta[li]
        prev = self.ple_ctx[li]
        if len(prev) < ctx_len:
            prev = [eos] * (ctx_len - len(prev)) + prev
        else:
            prev = prev[-ctx_len:]
        hist = prev + list(tokens)
        L = len(hist)
        T = len(tokens)
        # Segment start after each EOS (matches _shift_right_ignore_eos bit-for-bit)
        seg_start = [0] * L
        last_eos = -1
        for i in range(L):
            seg_start[i] = last_eos + 1
            if hist[i] == eos:
                last_eos = i
        out_ids = []
        m0 = mult[0]
        for i in range(L - T, L):
            pos_in_seg = i - seg_start[i]
            t0 = hist[i]
            # Signed 64-bit wrap matches torch.long arithmetic
            base_m = t0 * m0
            for ng in range(2, ngram_size + 1):
                s0 = (ng - 2) * hpn
                mixed = base_m
                for sh in range(1, ng):
                    tok_sh = hist[i - sh] if (pos_in_seg >= sh and i >= sh) else eos
                    mixed ^= (tok_sh * mult[sh])
                for h in range(hpn):
                    out_ids.append((mixed % vsizes[s0 + h]) + voffs[s0 + h])
        if hasattr(ng_mod, "lookup_ids_cpu"):
            rows = ng_mod.lookup_ids_cpu(out_ids)
            return rows.view(T, -1).to(device=self.device, dtype=self.dtype, non_blocking=True)
        return ng_mod(torch.tensor(out_ids, device=self.device, dtype=torch.long)).view(T, -1).to(self.dtype)

    def _advance_ple_ctx(self, tokens: List[int]) -> None:
        for li in self.ple_layers:
            ple_emb = self.layers[li].ple.ple_embedding
            ctx_len = ple_emb.context_len
            eos = ple_emb.eos_token_id
            prev = self.ple_ctx[li]
            if not prev and len(tokens) < ctx_len:
                prev = [eos] * (ctx_len - len(tokens))
            seq = prev + list(tokens)
            self.ple_ctx[li] = seq[-ctx_len:]

    def _hc_mix(
        self,
        norm_w: torch.Tensor,
        down_q: torch.Tensor,
        down_s: torch.Tensor,
        up_q: torch.Tensor,
        up_s: torch.Tensor,
        inj_w: Optional[torch.Tensor],
        streams: torch.Tensor,
        normed_buf: torch.Tensor,
        mixed_out: torch.Tensor,
        inj_out: Optional[torch.Tensor],
        T: int,
        stream: int,
    ) -> None:
        self.lib.launch_qwen4_hc_norm(streams.data_ptr(), norm_w.data_ptr(), normed_buf.data_ptr(), self.eps, T, stream)
        if T <= 8:
            m_buf = self.ws_hc_m[:T]
            self.lib.launch_qwen4_hc_prep_i8tc(
                normed_buf.data_ptr(), down_q.data_ptr(), down_s.data_ptr(),
                inj_w.data_ptr() if inj_w is not None else 0,
                m_buf.data_ptr(),
                inj_out.data_ptr() if (inj_w is not None and inj_out is not None) else 0,
                self.ws_hc_scratch.data_ptr(), self.ws_hc_counters.data_ptr(),
                T, self.ws_hc_sk, stream,
            )
            self.lib.launch_qwen4_hc_up_mixed_i8tc(
                m_buf.data_ptr(), up_q.data_ptr(), up_s.data_ptr(), normed_buf.data_ptr(), mixed_out.data_ptr(), T, stream
            )
        else:
            dw = (down_q.float() * down_s.unsqueeze(-1)).to(self.dtype)
            uw = (up_q.float() * up_s.unsqueeze(-1)).to(self.dtype)
            down = F.silu(F.linear(normed_buf, dw))
            up = F.linear(down, uw)
            self.lib.launch_qwen4_hc_mix(up.data_ptr(), normed_buf.data_ptr(), mixed_out.data_ptr(), T, stream)
            if inj_w is not None and inj_out is not None:
                self.lib.launch_qwen4_hc_inj_proj(normed_buf.data_ptr(), inj_w.data_ptr(), inj_out.data_ptr(), T, stream)

    def _run_ple(
        self,
        li: int,
        ple_emb: torch.Tensor,
        streams: torch.Tensor,
        T: int,
        commit_now: int,
        r_prev_ptr: int,
        stream: int,
    ) -> None:
        ple = self.layers[li].ple
        k_raw = ple.key_proj(ple_emb)     # (T, 8192)
        val = ple.value_proj(ple_emb)     # (T, 2048)
        k_norm = torch.empty_like(k_raw)
        q_norm = torch.empty_like(streams)
        self.lib.launch_qwen4_hc_norm(k_raw.data_ptr(), self.ple_norm_k[li].data_ptr(), k_norm.data_ptr(), self.eps, T, stream)
        self.lib.launch_qwen4_hc_norm(streams.data_ptr(), self.ple_norm_q[li].data_ptr(), q_norm.data_ptr(), self.eps, T, stream)
        k4 = k_norm.view(T, 4, 2048)
        q4 = q_norm.view(T, 4, 2048)
        gate = (k4 * q4).sum(dim=-1, keepdim=True) * (2048.0 ** -0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(T, 8192)
        gv_norm = torch.empty_like(gv)
        self.lib.launch_qwen4_hc_norm(gv.data_ptr(), self.ple_norm_c[li].data_ptr(), gv_norm.data_ptr(), self.eps, T, stream)
        self.lib.launch_qwen4_ple_conv_deferred(
            gv_norm.data_ptr(), gv.data_ptr(), streams.data_ptr(),
            self.ple_conv_state[li].data_ptr(),
            0 if commit_now else self.ple_conv_prev[li].data_ptr(),
            r_prev_ptr, self.ple_conv_w[li].data_ptr(),
            T, commit_now, stream,
        )

    def _forward_body(
        self,
        ids_t: torch.Tensor,
        ple_embs: Dict[int, torch.Tensor],
        T: int,
        kv_len_or_bucket: int,
        attn_mask: Optional[torch.Tensor],
        is_causal: bool,
        past_ptr: int,
        r_prev_ptr: int,
        phase: int,
        commit_now: int,
        capture_ids: List[int],
        cap_out: Optional[torch.Tensor],
        lm_last_only: bool,
        debug_layers: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        emb = F.embedding(ids_t, self.lm.embed_tokens.weight)  # (T, 2048)

        if T <= self.block_size and not commit_now:
            streams = self.ws_streams[:T]
            normed = self.ws_normed[:T]
            mixed_ws = self.ws_mixed[:T]
            gdn_q = self.ws_gdn_q[:T]
            gdn_o = self.ws_gdn_o[:T]
            attn_q = self.ws_attn_q[:, :T, :]
            attn_gate = self.ws_attn_gate[:T]
            attn_flat = self.ws_attn_flat[:T]
            moe_out = self.ws_moe_out[:T]
            inj_ws = self.ws_inj[:T]
            ab_ws = self.ws_ab[:T]
            r_idx_ws = self.ws_r_idx[:T]
            r_w_ws = self.ws_r_w[:T]
            q_stride = self.block_size
        else:
            streams = torch.empty((T, 8192), device=self.device, dtype=self.dtype)
            normed = torch.empty((T, 8192), device=self.device, dtype=self.dtype)
            mixed_ws = torch.empty((T, 2048), device=self.device, dtype=self.dtype)
            gdn_q = torch.empty((T, 2048), device=self.device, dtype=self.dtype)
            gdn_o = torch.empty((T, 4096), device=self.device, dtype=self.dtype)
            attn_q = torch.empty((16, T, 256), device=self.device, dtype=self.dtype)
            attn_gate = torch.empty((T, 4096), device=self.device, dtype=self.dtype)
            attn_flat = torch.empty((T, 4096), device=self.device, dtype=self.dtype)
            moe_out = torch.empty((T, 2048), device=self.device, dtype=self.dtype)
            inj_ws = torch.empty((T, 4), device=self.device, dtype=self.dtype)
            ab_ws = torch.empty((T, 64), device=self.device, dtype=self.dtype)
            r_idx_ws = torch.empty((T, 8), device=self.device, dtype=torch.int32)
            r_w_ws = torch.empty((T, 8), device=self.device, dtype=self.dtype)
            q_stride = T

        streams.copy_(emb.repeat(1, 4))
        cap_map = {int(lid): i for i, lid in enumerate(capture_ids)}
        cur_p = phase
        prev_p = 1 - phase
        q_scale = 128.0 ** -0.5

        for li, layer in enumerate(self.layers):
            if li in ple_embs:
                self._run_ple(li, ple_embs[li], streams, T, commit_now, r_prev_ptr, stream)

            mixed = cap_out[cap_map[li], :T] if (cap_out is not None and li in cap_map) else mixed_ws
            self._hc_mix(
                self.attn_hc_norm[li], self.attn_hc_down[li], self.attn_hc_down_s[li], self.attn_hc_up[li], self.attn_hc_up_s[li], self.attn_hc_inj[li],
                streams, normed, mixed, inj_ws, T, stream,
            )
            inj_a = inj_ws

            if self.layer_types[li] == "linear_attention":
                gi = self.gdn_idx[li]
                gdn = layer.linear_attn
                if hasattr(gdn, "qkvz_proj"):
                    qkvz = gdn.qkvz_proj(mixed)
                    qkv = qkvz[:, :8192].contiguous()
                    z = qkvz[:, 8192:].contiguous()
                else:
                    qkv = gdn.in_proj_qkv(mixed)
                    z = gdn.in_proj_z(mixed)
                self.lib.launch_qwen4_gdn_ab_proj(mixed.data_ptr(), self.gdn_ab_w[li].data_ptr(), ab_ws.data_ptr(), T, stream)
                ab = ab_ws

                if commit_now:
                    K_cur = torch.empty((T, 2048), device=self.device, dtype=self.dtype)
                    V_cur = torch.empty((T, 4096), device=self.device, dtype=self.dtype)
                    B_cur = torch.empty((T, 32), device=self.device, dtype=self.dtype)
                    G_cur = torch.empty((T, 32), device=self.device, dtype=torch.float32)
                    k_prev_p = v_prev_p = g_prev_p = b_prev_p = 0
                else:
                    K_cur = self.gdn_K_buf[cur_p][gi]
                    V_cur = self.gdn_V_buf[cur_p][gi]
                    B_cur = self.gdn_B_buf[cur_p][gi]
                    G_cur = self.gdn_G_buf[cur_p][gi]
                    k_prev_p = self.gdn_K_buf[prev_p][gi].data_ptr()
                    v_prev_p = self.gdn_V_buf[prev_p][gi].data_ptr()
                    g_prev_p = self.gdn_G_buf[prev_p][gi].data_ptr()
                    b_prev_p = self.gdn_B_buf[prev_p][gi].data_ptr()

                self.lib.launch_qwen4_gdn_conv_gate_deferred(
                    qkv.data_ptr(), ab.data_ptr(),
                    self.gdn_conv_state[gi].data_ptr(),
                    0 if commit_now else self.gdn_conv_prev[gi].data_ptr(),
                    r_prev_ptr, self.gdn_conv_w[li].data_ptr(),
                    gdn_q.data_ptr(), K_cur.data_ptr(), V_cur.data_ptr(),
                    self.gdn_A_log[li].data_ptr(), self.gdn_dt_bias[li].data_ptr(),
                    B_cur.data_ptr(), G_cur.data_ptr(),
                    T, commit_now, stream,
                )
                self.lib.launch_qwen4_gdn_recurrent_deferred_fusednorm(
                    gdn_q.data_ptr(), K_cur.data_ptr(), V_cur.data_ptr(), z.data_ptr(),
                    G_cur.data_ptr(), B_cur.data_ptr(),
                    k_prev_p, v_prev_p, g_prev_p, b_prev_p,
                    r_prev_ptr, self.gdn_rec_state[gi].data_ptr(),
                    self.gdn_norm_w[li].data_ptr(), self.eps,
                    gdn_o.data_ptr(), q_scale, T, commit_now, stream,
                )
                block_out = gdn.out_proj(gdn_o)
            else:
                ai = self.attn_idx[li]
                attn = layer.self_attn
                if hasattr(attn, "qkv_proj"):
                    qkv_raw = attn.qkv_proj(mixed)
                else:
                    qkv_raw = torch.cat([attn.q_proj(mixed), attn.k_proj(mixed), attn.v_proj(mixed)], dim=-1).contiguous()
                self.lib.launch_qwen4_attn_qkv_prep(
                    qkv_raw.data_ptr(),
                    self.attn_q_norm[li].data_ptr(), self.attn_k_norm[li].data_ptr(),
                    self.cos_table.data_ptr(), self.sin_table.data_ptr(), past_ptr,
                    attn_q.data_ptr(), attn_gate.data_ptr(),
                    self.k_caches[ai].data_ptr(), self.v_caches[ai].data_ptr(),
                    self.eps, T, q_stride, self.max_seq_len, stream,
                )
                q_sdpa = attn_q[:, :T, :].unsqueeze(0)
                k_sdpa = self.k_caches[ai][:, :kv_len_or_bucket, :].unsqueeze(0)
                v_sdpa = self.v_caches[ai][:, :kv_len_or_bucket, :].unsqueeze(0)
                sdpa_out = F.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa,
                    attn_mask=attn_mask, is_causal=is_causal,
                    scale=attn.scaling, enable_gqa=True,
                )
                self.lib.launch_qwen4_attn_gate_out(
                    sdpa_out[0].contiguous().data_ptr(), attn_gate.data_ptr(), attn_flat.data_ptr(), T, stream
                )
                block_out = attn.o_proj(attn_flat)

            if T <= 8:
                self.lib.launch_qwen4_hc_inject_preact(streams.data_ptr(), block_out.data_ptr(), inj_a.data_ptr(), T, stream)
            else:
                self.lib.launch_qwen4_hc_inject(streams.data_ptr(), block_out.data_ptr(), inj_a.data_ptr(), T, stream)

            # MLP hyper-connection + MoE + shared expert
            self._hc_mix(
                self.mlp_hc_norm[li], self.mlp_hc_down[li], self.mlp_hc_down_s[li], self.mlp_hc_up[li], self.mlp_hc_up_s[li], self.mlp_hc_inj[li],
                streams, normed, mixed_ws, inj_ws, T, stream,
            )
            inj_m = inj_ws

            mlp = layer.mlp
            sh = mlp.shared_expert
            if hasattr(sh, "gu_proj"):
                gu = sh.gu_proj(mixed_ws)
                sh_act = fused_silu_mul_bf16(gu)
            else:
                sh_act = F.silu(sh.gate_proj(mixed_ws)) * sh.up_proj(mixed_ws)
            sh_out = sh.down_proj(sh_act)
            sg = F.linear(mixed_ws, mlp.shared_expert_gate.weight)

            if isinstance(mlp.experts, Trellis2DMoEExperts):
                r_logits = F.linear(mixed_ws, mlp.gate.weight)
                self.lib.launch_qwen4_router_top8(
                    r_logits.data_ptr(), r_idx_ws.data_ptr(), r_w_ws.data_ptr(),
                    int(bool(mlp.gate.norm_topk_prob)), T, stream,
                )
                dn_raw = mlp.experts.forward_raw(mixed_ws, r_idx_ws)
                self.lib.launch_qwen4_moe_accum_shared(
                    dn_raw.data_ptr(), r_w_ws.data_ptr(),
                    sg.contiguous().data_ptr(), sh_out.contiguous().data_ptr(),
                    moe_out.data_ptr(), T, stream,
                )
                mlp_out = moe_out
            else:
                mlp_out = mlp.experts(mixed_ws, r_idx, r_w) + torch.sigmoid(sg) * sh_out

            if T <= 8:
                self.lib.launch_qwen4_hc_inject_preact(streams.data_ptr(), mlp_out.data_ptr(), inj_m.data_ptr(), T, stream)
            else:
                self.lib.launch_qwen4_hc_inject(streams.data_ptr(), mlp_out.data_ptr(), inj_m.data_ptr(), T, stream)

            if debug_layers is not None:
                debug_layers[li] = streams.clone()

        # Final mixer -> (T, 2048)
        self._hc_mix(self.mixer_norm, self.mixer_down, self.mixer_down_s, self.mixer_up, self.mixer_up_s, None, streams, normed, mixed_ws, None, T, stream)
        if lm_last_only:
            return self.model.lm_head(mixed_ws[-1:].contiguous()).unsqueeze(0)
        return self.model.lm_head(mixed_ws).unsqueeze(0)

    @torch.no_grad()
    def prefill(
        self,
        prompt_ids: List[int],
        capture_ids: Optional[List[int]] = None,
        debug_layers: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T = len(prompt_ids)
        past = self.seq_len
        self._g_past.fill_(past)
        self._g_r_prev.zero_()
        ids_t = torch.tensor(prompt_ids, device=self.device, dtype=torch.long)
        ple_embs = {li: self._compute_ple_emb(li, prompt_ids) for li in self.ple_layers}
        cids = list(capture_ids) if capture_ids else []
        cap_out = torch.empty((len(cids), T, 2048), device=self.device, dtype=self.dtype) if cids else None

        kv_len = past + T
        if T == 1:
            mask, is_causal = None, False
        elif past == 0:
            mask, is_causal = None, True
        else:
            mask = torch.ones((1, 1, T, kv_len), device=self.device, dtype=torch.bool)
            mask[:, :, :, past:] = torch.tril(torch.ones((T, T), device=self.device, dtype=torch.bool))
            is_causal = False

        logits = self._forward_body(
            ids_t, ple_embs, T, kv_len, mask, is_causal,
            self._g_past.data_ptr(), 0, 0, 1, cids, cap_out, lm_last_only=True, debug_layers=debug_layers,
        )
        self._advance_ple_ctx(prompt_ids)
        self.seq_len = past + T
        cat_h = torch.cat([cap_out[i] for i in range(len(cids))], dim=-1).unsqueeze(0) if cap_out is not None else None
        return logits, cat_h

    @torch.no_grad()
    def capture_verify_graphs(self, capture_ids: List[int]) -> None:
        """Capture ping-pong (phase 0 & 1) CUDA graphs per bucket for B = block_size."""
        self._capture_ids = list(capture_ids)
        B = self.block_size
        ncap = len(self._capture_ids)
        self._g_cap_buf = torch.empty((ncap, B, 2048), device=self.device, dtype=self.dtype) if ncap else None

        buckets = sorted(set([b for b in (512, self.max_seq_len) if b <= self.max_seq_len]))
        self._verify_graphs = {}

        # Snapshot clean state before warmup/capture
        self.reset()
        self._g_ids.fill_(100)
        self._g_past.fill_(16)
        self._g_r_prev.fill_(0)
        for li in self.ple_layers:
            self._g_ple_embs[li].zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))

        for m_seq in buckets:
            g_mask = torch.zeros((1, 1, B, m_seq), device=self.device, dtype=torch.bool)
            g_mask[:, :, :, :16] = True
            g_mask[:, :, :, 16 : 16 + B] = torch.tril(torch.ones((B, B), device=self.device, dtype=torch.bool))
            graphs = []
            preds_list = []
            cat_list = []
            for phase in (0, 1):
                def _body(ph=phase):
                    logits = self._forward_body(
                        self._g_ids, self._g_ple_embs, B, m_seq, g_mask, False,
                        self._g_past.data_ptr(), self._g_r_prev.data_ptr(), ph, 0,
                        self._capture_ids, self._g_cap_buf, lm_last_only=False,
                    )
                    preds = logits[0].argmax(dim=-1)
                    cat_h = (
                        torch.cat([self._g_cap_buf[i] for i in range(ncap)], dim=-1).unsqueeze(0)
                        if self._g_cap_buf is not None else None
                    )
                    return preds, cat_h

                with torch.cuda.stream(s):
                    for _ in range(2):
                        _ = _body()
                torch.cuda.current_stream(self.device).wait_stream(s)
                torch.cuda.synchronize(self.device)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    g_preds, g_cat = _body()
                graphs.append(g)
                preds_list.append(g_preds)
                cat_list.append(g_cat)

            self._verify_graphs[m_seq] = {
                "graphs": graphs,
                "mask": g_mask,
                "preds": preds_list,
                "cat_h": cat_list,
            }

        self.reset()

    @torch.no_grad()
    def verify_step_graphed(
        self,
        block_ids: List[int],
        r_prev: int,
    ) -> Tuple[List[int], Optional[torch.Tensor]]:
        B = self.block_size
        assert len(block_ids) == B
        past = self.seq_len
        pos1 = past + B
        bucket_sz = next(b for b in sorted(self._verify_graphs.keys()) if pos1 <= b)
        bk = self._verify_graphs[bucket_sz]

        # 1. CPU PLE n-gram gather for the 8 candidate tokens -> copy into static GPU buf
        for li in self.ple_layers:
            self._g_ple_embs[li].copy_(self._compute_ple_emb(li, block_ids))

        # 2. Update static inputs + causal mask
        self._g_ids.copy_(torch.tensor(block_ids, device=self.device, dtype=torch.long))
        self._g_past.fill_(past)
        self._g_r_prev.fill_(int(r_prev))

        gm = bk["mask"]
        gm.zero_()
        if past > 0:
            gm[:, :, :, :past] = True
        gm[:, :, :, past:pos1] = self._tril_B

        # 3. Replay active ping-pong graph and flip phase
        ph = self._phase
        bk["graphs"][ph].replay()
        self._phase = 1 - ph
        return bk["preds"][ph].tolist(), bk["cat_h"][ph]

    def commit_accepted(self, accepted_tokens: List[int]) -> None:
        """Advance logical seq_len and PLE token context by the accepted prefix (GDN/PLE states commit lazily on next verify)."""
        self._advance_ple_ctx(accepted_tokens)
        self.seq_len += len(accepted_tokens)

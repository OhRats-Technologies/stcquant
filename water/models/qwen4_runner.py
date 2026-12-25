"""Pure CUDA C++ + CUDA-Graphed Fast Runner for Qwen4-35B-A3B (Trellis2D + Deferred-Commit GDN/PLE)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from water.kv.flash_decode import attention_lengths, causal_attention
from water.models.qwen4_kernels import Qwen4Kernels
from water.runtime.decode_graph import CUDAGraphRunner
from water.runtime.decoder_kernels import DecoderKernels
from water.runtime.decoder_layout import UnsupportedArchitecture
from water.codecs.trellis2d import Trellis2DLinear, Trellis2DMoEExperts, fused_silu_mul_bf16

PREFILL_CHUNK = 2048  # tokens of one prompt step, which bounds the memory of a long prompt

class Qwen4FastRunner:
    """Fused kernels and caches of Qwen4MoeForCausalLM.

    Without a drafter it serves through `PrefixSession`: `prefill`, `decode_step`, `attention_kv` and
    `recurrent_state`. With one, `verify_step_graphed` checks a block and commits the accepted part of the
    recurrent state at the start of the next block.
    """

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
        self.shared = DecoderKernels(torch.device(device), 256, 128, 4, "silu")  # only its gated delta kernels are used

        self.gdn_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.attn_layers = [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]
        self.gdn_idx = {li: gi for gi, li in enumerate(self.gdn_layers)}
        self.attn_idx = {li: ai for ai, li in enumerate(self.attn_layers)}
        self.ple_layers = [i for i, layer in enumerate(self.layers) if getattr(layer, "ple", None) is not None]

        for i, layer in enumerate(self.layers):
            if not isinstance(layer.mlp.experts, Trellis2DMoEExperts):
                raise UnsupportedArchitecture(f"layer {i}: the Qwen4 kernels read packed experts, not {type(layer.mlp.experts).__name__}")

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
        # Positions are dimension 1. Layer i owns rows 4i to 4i + 3: two key heads, then two value heads.
        self.attention_kv = torch.zeros((4 * n_attn, self.max_seq_len, 256), device=device, dtype=self.dtype)
        self.k_caches = [self.attention_kv[4 * i : 4 * i + 2] for i in range(n_attn)]
        self.v_caches = [self.attention_kv[4 * i + 2 : 4 * i + 4] for i in range(n_attn)]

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

        # 5. PLE conv states, and the tokens before the next one that its n-grams reach (CPU)
        self.ple_conv_state: Dict[int, torch.Tensor] = {}
        self.ple_conv_prev: Dict[int, torch.Tensor] = {}
        self.ple_ctx: Dict[int, torch.Tensor] = {}
        for li in self.ple_layers:
            self.ple_conv_state[li] = torch.zeros((8192, 9), device=device, dtype=self.dtype)
            self.ple_conv_prev[li] = torch.zeros((B, 8192), device=device, dtype=self.dtype)
            pe = self.layers[li].ple.ple_embedding
            self.ple_ctx[li] = torch.full((int(pe.context_len),), int(pe.eos_token_id), dtype=torch.long)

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
        self._offsets = torch.arange(PREFILL_CHUNK, device=device, dtype=torch.int32)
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

        # Up to this many tokens the model's sparse attention selects every key, so dense attention is the same.
        sparse_from = int(getattr(self.tc, "indexer_budget", 0) or 0)
        if 0 < sparse_from < self.max_seq_len:
            print(f"[qwen4] attention is dense; past {sparse_from} tokens the model was trained with sparse attention, "
                  "which is not implemented, so its answers there can differ from the original", flush=True)

        # State tracking
        self.seq_len = 0
        self._phase = 0
        self._verify_graphs: List[Tuple[torch.cuda.CUDAGraph, torch.Tensor, Optional[torch.Tensor], torch.Tensor]] = []
        self._decode_graph = CUDAGraphRunner(device)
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
            self.ple_ctx[li].fill_(int(self.layers[li].ple.ple_embedding.eos_token_id))

    @torch.no_grad()
    def _compute_ple_emb(self, li: int, tokens: List[int]) -> torch.Tensor:
        """Zero-overhead pure-Python n-gram hash + OnDemandNgramEmbedding gather -> (T, 2048) BF16 on GPU."""
        ctx_len, eos, ngram_size, hpn, mult, vsizes, voffs, ng_mod = self._ple_meta[li]
        hist = self.ple_ctx[li].tolist() + list(tokens)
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

    def _advance_ple_ctx(self, tokens: Sequence[int]) -> None:
        for ctx in self.ple_ctx.values():
            ctx.copy_(torch.cat([ctx, torch.tensor(tokens, dtype=torch.long)])[-len(ctx) :])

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
        r_prev_ptr: int,
        phase: int,
        commit_now: int,
        capture_ids: List[int],
        cap_out: Optional[torch.Tensor],
        lm_last_only: bool,
        debug_layers: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """`T` tokens at position `_g_past`. `commit_now` updates the recurrent state in place."""
        stream = torch.cuda.current_stream(self.device).cuda_stream
        past_ptr = self._g_past.data_ptr()
        positions = self._offsets[:T] + self._g_past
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
                    qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
                    if not (commit_now and T > 1):  # the kernels of the shared decoder read rows apart, these do not
                        qkv, z = qkv.contiguous(), z.contiguous()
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

                if commit_now and T > 1:
                    prep = torch.empty((T, 16, 4), device=self.device, dtype=torch.float32)
                    q_p, k_p, v_p, b_p, g_p = (t.data_ptr() for t in (gdn_q, K_cur, V_cur, B_cur, G_cur))
                    self.shared.gdn_conv_gate(
                        qkv.data_ptr(), ab.data_ptr(), self.gdn_conv_state[gi].data_ptr(), self.gdn_conv_w[li].data_ptr(), q_p, k_p, v_p,
                        self.gdn_A_log[li].data_ptr(), self.gdn_dt_bias[li].data_ptr(), b_p, g_p, 16, 32, T, qkv.stride(0),
                    )
                    self.shared.gdn_prompt(
                        q_p, k_p, v_p, z.data_ptr(), g_p, b_p, self.gdn_rec_state[gi].data_ptr(), self.gdn_norm_w[li].data_ptr(),
                        self.eps, gdn_o.data_ptr(), q_scale, 16, 32, T, z.stride(0), prep.data_ptr(), sigmoid_gate=True,
                    )
                else:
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
                heads = causal_attention(
                    attn_q[:, :T, :].unsqueeze(0), self.k_caches[ai].unsqueeze(0), self.v_caches[ai].unsqueeze(0), positions, attn.scaling
                )
                self.lib.launch_qwen4_attn_gate_out(
                    heads.data_ptr(), attn_gate.data_ptr(), attn_flat.data_ptr(), T, stream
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

    # -- the interface of PrefixSession ---------------------------------------------------------
    @property
    def decode_backend(self) -> str:
        return "cuda_graph" if self._decode_graph.is_captured else "uncaptured"

    def reset_state(self) -> None:
        self.reset()

    def recurrent_state(self) -> Tuple[torch.Tensor, ...]:
        return (self.gdn_conv_state, self.gdn_rec_state, *self.ple_conv_state.values(), *self.ple_ctx.values())

    def _prompt(self, ids: Sequence[int], pos0: int, cap_out: Optional[torch.Tensor], debug_layers=None) -> torch.Tensor:
        """One chunk of a prompt; returns the logits `(1, 1, V)` of its last token."""
        n = len(ids)
        self._g_past.fill_(pos0)
        ids_t = torch.tensor(ids, device=self.device, dtype=torch.long)
        ple_embs = {li: self._compute_ple_emb(li, ids) for li in self.ple_layers}
        logits = self._forward_body(
            ids_t, ple_embs, n, 0, 0, 1, self._capture_ids if cap_out is not None else [], cap_out, lm_last_only=True, debug_layers=debug_layers
        )
        self._advance_ple_ctx(ids)
        self.seq_len = pos0 + n
        return logits

    @torch.no_grad()
    def prefill(
        self,
        token_ids: Sequence[int],
        pos0: int = 0,
        on_chunk: Optional[Callable[[int], bool]] = None,
        debug_layers: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        """Append the tokens at `pos0` and return the logits of the last. `on_chunk(end)` returning False stops."""
        self._check_room(pos0 + len(token_ids))
        logits = None
        for s in range(0, len(token_ids), PREFILL_CHUNK):
            chunk = token_ids[s : s + PREFILL_CHUNK]
            logits = self._prompt(chunk, pos0 + s, None, debug_layers)
            if on_chunk is not None and not on_chunk(pos0 + s + len(chunk)):
                return None
        return logits

    @torch.no_grad()
    def prefill_captured(self, token_ids: Sequence[int], capture_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """A whole prompt from empty caches: its last logits, and the features `(1, T, layers * H)` a drafter reads."""
        self._check_room(len(token_ids))
        self._capture_ids = list(capture_ids)
        logits, parts = None, []
        for s in range(0, len(token_ids), PREFILL_CHUNK):
            chunk = token_ids[s : s + PREFILL_CHUNK]
            cap_out = torch.empty((len(capture_ids), len(chunk), 2048), device=self.device, dtype=self.dtype)
            logits = self._prompt(chunk, s, cap_out)
            parts.append(torch.cat(list(cap_out), dim=-1))
        return logits, torch.cat(parts).unsqueeze(0)

    def _check_room(self, end: int) -> None:
        if end > self.max_seq_len:
            raise ValueError(f"{end} tokens exceed the {self.max_seq_len}-token KV capacity")

    def warm_up(self) -> None:
        """Compile every attention kernel a prompt can need. Clears the caches."""
        for n in attention_lengths(16, *self.k_caches[0].shape[::2], min(PREFILL_CHUNK, self.max_seq_len)):
            self.prefill([0] * n)
        self.reset()

    @torch.no_grad()
    def capture_decode_graph(self) -> str:
        """Capture the one-token step, which commits the recurrent state at once."""
        if not self._decode_graph.is_captured:
            buffers = self._decode_graph.buffers
            embs = {li: emb[:1] for li, emb in self._g_ple_embs.items()}

            def step() -> torch.Tensor:
                self._g_past.copy_(buffers.pos0_i32)
                return self._forward_body(buffers.tok_buf[0], embs, 1, 0, 0, 1, [], None, lm_last_only=True)

            self._decode_graph.capture(step, self.reset)
            self.warm_up()
        return self.decode_backend

    @torch.no_grad()
    def decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        """Append one token at `pos`. The logits stay valid until the next step."""
        self._check_room(pos + 1)
        for li in self.ple_layers:
            self._g_ple_embs[li][:1].copy_(self._compute_ple_emb(li, [token_id]))
        logits = self._decode_graph.replay(token_id, pos)
        self._advance_ple_ctx([token_id])
        self.seq_len = pos + 1
        return logits

    # -- blocks of a drafter --------------------------------------------------------------------
    @torch.no_grad()
    def capture_verify_graphs(self, capture_ids: List[int]) -> None:
        """Capture the check of a block of `block_size` tokens, once for each half of the state buffers."""
        self._capture_ids = list(capture_ids)
        B = self.block_size
        self._g_cap_buf = torch.empty((len(capture_ids), B, 2048), device=self.device, dtype=self.dtype) if capture_ids else None
        self._verify_graphs = []
        self.reset()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        for phase in (0, 1):
            def _body(ph=phase):
                logits = self._forward_body(
                    self._g_ids, self._g_ple_embs, B, self._g_r_prev.data_ptr(), ph, 0, self._capture_ids, self._g_cap_buf, lm_last_only=False
                )
                cat_h = torch.cat(list(self._g_cap_buf), dim=-1).unsqueeze(0) if self._g_cap_buf is not None else None
                return logits[0].argmax(dim=-1), cat_h, logits[0]

            with torch.cuda.stream(s):
                for _ in range(2):
                    _body()
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outputs = _body()
            self._verify_graphs.append((g, *outputs))
        self.warm_up()

    @torch.no_grad()
    def verify_step_graphed(self, block_ids: List[int], r_prev: int) -> Tuple[List[int], Optional[torch.Tensor], torch.Tensor]:
        """Run a block after the `r_prev` accepted tokens of the last one: predictions, drafter features and logits."""
        assert len(block_ids) == self.block_size
        for li in self.ple_layers:
            self._g_ple_embs[li].copy_(self._compute_ple_emb(li, block_ids))
        self._g_ids.copy_(torch.tensor(block_ids, device=self.device, dtype=torch.long))
        self._g_past.fill_(self.seq_len)
        self._g_r_prev.fill_(int(r_prev))
        graph, preds, cat_h, logits = self._verify_graphs[self._phase]
        self._phase = 1 - self._phase
        graph.replay()
        return preds.tolist(), cat_h, logits

    def commit_accepted(self, accepted_tokens: List[int]) -> None:
        """Advance by the accepted tokens. The recurrent states follow at the start of the next block."""
        self._advance_ple_ctx(accepted_tokens)
        self.seq_len += len(accepted_tokens)

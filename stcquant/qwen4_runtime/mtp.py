"""End-to-end exact MTP self-speculative decoder for Qwen4-35B-A3B on RTX 3090.

Combines all verified exact execution morphisms:
  - Pillar 1: cell-probed MTP draft head (LMHEAD_CELLS=4096:P:128, ~0.41 ms/draft)
    sharing the permuted int8 lm_head weights with zero extra VRAM.
  - Pillar 2: exact BF16 tensor-core multi-token dense GEMM (patches/dense_int8_tc_gemm.cu).
  - Flat multi-token hyper-connections (patches/hyper_tc_multi.cu, grid split-K SK=16).
  - Deferred-commit register-resident GDN verify (patches/gdn_verify_multi.cu, zero 63 MB
    snapshot copies, exact by STCQuant.ParetoWall.delta_deferred_commit_exact).
  - Causal multi-query split-KV attention verify (patches/attn_verify_multi.cu, zero mask
    tensors, exact by STCQuant.ParetoWall.causal_split_attention_exact).
  - Flat shared-expert TC + multi-token inject-norm + fixed fuse2_moe_epilogue
    (patches/shared_tc_multi.cu, patches/fuse2_moe_epilogue.cu).
  - Exact greedy verification (STCQuant.MTPSpec.greedy_exact_any_draft) and parameter-free
    Dinkelbach adaptive depth stopping (STCQuant.ParetoWall.pareto_depth_exact).
"""
import copy
import ctypes
import glob
import json
import os
import struct
import time
import types

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from stcquant.triton_kernels import stc2_repack_gpu
from . import state as _st
from .state import _build_lib
from .experts import (bitplane_linear, expert_linear, expert_linear_silu, make_experts_forward,
                      make_f2bp_experts_forward, repack_stack_u)
from .patches_core import patch_hyper, patch_moe, patch_norms, patch_router
from .patches_dense import build_lmhead_cells, dense_int8_gemv, quant_rows_int8
from .session import _make_static_cache


def _load_multi_libs():
    """Compile (if needed) and load all multi-token verify CUDA libraries."""
    libs = {}

    tc = _build_lib('dense_int8_tc_gemm')
    tc.launch_dense_int8_bf16mma.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    libs['tc'] = tc

    tc6 = _build_lib('dense_int6r_s8mma')
    tc6.launch_pack_w_int6r.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    tc6.launch_rht128_quant_x_s8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    tc6.launch_dense_int6r_s8mma.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    tc6.launch_dequant_w_int6r.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    libs['tc6'] = tc6

    htc = _build_lib('hyper_tc_multi')
    htc.launch_hyper_tc_norm_multi.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    htc.launch_hyper_tc_prep_splitk.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
    )
    htc.launch_hyper_tc_up_mixed_multi.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    )
    libs['htc'] = htc

    gdn = _build_lib('gdn_verify_multi')
    gdn.launch_gdn_conv_gate_deferred.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    gdn.launch_gdn_recurrent_deferred_bv32.argtypes = (
        [ctypes.c_void_p] * 12 + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    )
    libs['gdn'] = gdn

    av = _build_lib('attn_verify_multi')
    av.launch_attn_pre_multi.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
        + [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 4
        + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    )
    av.launch_attn_verify_multi.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    )
    av.launch_attn_verify_t1_windowed.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    )
    av.launch_attn_pre_ring.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_float] * 2
        + [ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 4
        + [ctypes.c_int] * 9 + [ctypes.c_void_p]
    )
    av.launch_attn_verify_t1_ring.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    av.attn_verify_chunk.restype = ctypes.c_int
    av.attn_verify_num_splits.argtypes = [ctypes.c_int]
    av.attn_verify_num_splits.restype = ctypes.c_int
    libs['av'] = av

    stc = _build_lib('shared_tc_multi')
    stc.launch_shared_expert_tc_multi.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    stc.launch_hc_inject_norm_multi.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 2
        + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    )
    libs['stc'] = stc

    cp = _build_lib('lmhead_cell_probe')
    cp.launch_lmhead_cell_probe.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    cp.launch_lmhead_cell_select.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    cp.launch_lmhead_probe_compact.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    cp.launch_lmhead_probe_global_max.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_void_p]
    cp.launch_lmhead_probe_sum.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    cp.launch_lmhead_probe_finalize.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_void_p]
    libs['cp'] = cp
    return libs


class MTPBlock(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_hyper_connection = mq.Qwen4MoeTextGatedResidual(cfg)
        self.mlp_hyper_connection = mq.Qwen4MoeTextGatedResidual(cfg)
        self.self_attn = mq.Qwen4MoeTextAttention(cfg, 0)
        self.mlp = mq.Qwen4MoeTextSparseMoeBlock(cfg)


class MTPModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.pre_fc_norm_hidden = mq.Qwen4MoeTextRMSNorm(cfg.hc_count * cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_embedding = mq.Qwen4MoeTextRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.fc_hidden = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.fc_embedding = torch.nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.layers = torch.nn.ModuleList([MTPBlock(cfg)])
        self.hyper_connection_mixer = mq.Qwen4MoeTextGatedResidual(cfg, use_combine=False)


def _packed_triple(base, get_tensor, device):
    shape = tuple(int(x) for x in get_tensor(base + '.shape').tolist())
    E, R, C = shape if len(shape) == 3 else (1, shape[0], shape[1])
    kb = C // 128
    rows = E * R
    words = get_tensor(base + '.stc2_m').to(device).t().contiguous().view(rows * kb, 8)
    scales = get_tensor(base + '.stc2_scale').to(device).view(-1)
    s0 = get_tensor(base + '.stc2_s0').to(device).view(-1)
    A, B, H = stc2_repack_gpu(words, scales, s0, rows, kb)
    A = A.view(kb, 4, E, R).permute(2, 0, 1, 3).contiguous()
    B = B.view(kb, 4, E, R).permute(2, 0, 1, 3).contiguous()
    H = H.view(kb, E, R).permute(1, 0, 2).contiguous()
    return (A, B, H), (R, C), E


@torch.no_grad()
def load_mtp_drafter(model, model_dir, device):
    """Load the checkpoint's mtp.* weights into an MTPModel and quantize its decode linears to int8."""
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    cand_dirs = [
        os.path.join(model_dir, 'f2bp-2.01'),
        os.path.join(model_dir, 'stc2-2.19'),
        os.environ.get('MTP_CKPT_DIR', ''),
        '/models/Qwen4-35B-A3B-STCQuant/stc2-2.19',
    ]
    index = {}
    for ckpt_dir in cand_dirs:
        if not ckpt_dir or not os.path.isdir(ckpt_dir):
            continue
        for fp in sorted(glob.glob(os.path.join(ckpt_dir, '*.safetensors'))):
            with open(fp, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for k in hdr:
                if k.startswith('mtp.'):
                    index[k] = fp
        if index:
            print(f"[mtp] found {len(index)} mtp.* tensors in {ckpt_dir}", flush=True)
            break
    handles = {}

    def get_tensor(k):
        fp = index[k]
        if fp not in handles:
            handles[fp] = safe_open(fp, framework='pt', device='cpu')
        return handles[fp].get_tensor(k)

    cfg = lm.config
    cfg_dict = copy.deepcopy(cfg.to_dict())
    cfg_dict['layer_types'] = ['indexed_attention']
    cfg_dict['ple_layer_ids'] = []
    cfg_dict['num_hidden_layers'] = 1
    cfg_mtp = Qwen4MoeTextConfig(**cfg_dict)

    with torch.device('meta'):
        mtp = MTPModel(cfg_mtp)
    for k in index:
        if '.mlp.experts.' in k:
            continue
        parts = k[len('mtp.'):].split('.')
        par = mtp
        for p in parts[:-1]:
            par = par[int(p)] if p.isdigit() else getattr(par, p)
        t = get_tensor(k).to(device)
        if isinstance(getattr(par, parts[-1], None), torch.nn.Parameter):
            setattr(par, parts[-1], torch.nn.Parameter(t, requires_grad=False))
        else:
            setattr(par, parts[-1], t)

    ex = mtp.layers[0].mlp.experts
    gu_base = 'mtp.layers.0.mlp.experts.gate_up_proj'
    dn_base = 'mtp.layers.0.mlp.experts.down_proj'
    if (gu_base + '.f2bp_a') in index:
        gu_sh = tuple(int(x) for x in get_tensor(gu_base + '.shape').tolist())
        dn_sh = tuple(int(x) for x in get_tensor(dn_base + '.shape').tolist())
        gu_shape = (gu_sh[1], gu_sh[2])
        dn_shape = (dn_sh[1], dn_sh[2])
        ex.gate_up_stack = (
            get_tensor(gu_base + '.f2bp_a').to(device).contiguous(),
            get_tensor(gu_base + '.f2bp_c').to(device).contiguous(),
            get_tensor(gu_base + '.f2bp_scale').to(device).contiguous(),
        )
        ex.down_stack = (
            get_tensor(dn_base + '.f2bp_a').to(device).contiguous(),
            get_tensor(dn_base + '.f2bp_c').to(device).contiguous(),
            get_tensor(dn_base + '.f2bp_scale').to(device).contiguous(),
        )
        fwd, fwd_raw = make_f2bp_experts_forward(gu_shape, dn_shape)
    else:
        triple_gu, gu_shape, _ = _packed_triple(gu_base, get_tensor, device)
        triple_dn, dn_shape, _ = _packed_triple(dn_base, get_tensor, device)
        ex.gate_up_stack = triple_gu
        ex.down_stack = triple_dn
        repack_stack_u(ex.gate_up_stack, gu_shape)
        repack_stack_u(ex.down_stack, dn_shape)
        fwd, fwd_raw = make_experts_forward(gu_shape, dn_shape)
    ex.forward = types.MethodType(fwd, ex)
    ex.forward_raw = types.MethodType(fwd_raw, ex)
    ex.gate_up_proj = torch.nn.Parameter(torch.empty(0, device=device))
    ex.down_proj = torch.nn.Parameter(torch.empty(0, device=device))
    for h in handles.values():
        h.__exit__(None, None, None)

    mtp.eval()
    # Patch MTP's single decoder layer with fast decode kernels
    patch_norms(mtp)
    patch_router(mtp)
    patch_hyper(mtp)
    patch_moe(mtp)
    # Quantize MTP linear weights to per-row int8 for fast draft
    from .patches_dense import patch_dense_int8
    patch_dense_int8(mtp)
    mtp.fc_hidden._q8, mtp.fc_hidden._s8 = quant_rows_int8(mtp.fc_hidden.weight.data)
    mtp.fc_embedding._q8, mtp.fc_embedding._s8 = quant_rows_int8(mtp.fc_embedding.weight.data)
    # Quantize MTP's final hyper_connection_mixer down/up
    mx = mtp.hyper_connection_mixer
    mx._qd, mx._sd = quant_rows_int8(mx.input_mix_weight_down.weight.data)
    mx._qu, mx._su = quant_rows_int8(mx.input_mix_weight_up.weight.data)
    torch.cuda.empty_cache()
    print("[mtp] loaded and patched MTP drafter", flush=True)
    return mtp, cfg_mtp


def _extract_hyper_q8(hc_mod):
    """Extract per-row int8 weights/scales from a patched Qwen4MoeTextGatedResidual."""
    if not hasattr(hc_mod, '_qd_mt'):
        hc_mod._qd_mt, hc_mod._sd_mt = quant_rows_int8(hc_mod.input_mix_weight_down.weight.data)
        hc_mod._qu_mt, hc_mod._su_mt = quant_rows_int8(hc_mod.input_mix_weight_up.weight.data)
        if hc_mod.block_inject_weight is not None:
            hc_mod._qi_mt, hc_mod._si_mt = quant_rows_int8(hc_mod.block_inject_weight.weight.data)
        else:
            hc_mod._qi_mt = hc_mod._si_mt = None
    return hc_mod._qd_mt, hc_mod._sd_mt, hc_mod._qu_mt, hc_mod._su_mt, hc_mod._qi_mt, hc_mod._si_mt


class MTPSpeculativeSession:
    """CUDA-graph accelerated exact MTP speculative decoding session for Qwen4-35B-A3B.

    Supports both fixed depth k in {1..4} and exact parameter-free Dinkelbach adaptive stopping
    (STCQuant.ParetoWall.pareto_depth_exact). Target verification always scores the exact full
    int8 lm_head; MTP drafting uses cell-probed lm_head (K=4096, cap=128, P=384) sharing the
    same permuted weight buffer with zero extra VRAM.
    """

    def __init__(self, model, mtp, cfg_mtp, device, max_len=1024, max_k=7,
                 draft_cells_P=384, draft_use_cells=True, free_dup_lm_head=False,
                 use_f2bp_kv=False, use_int6r_dense=True):
        self.model = model
        self.lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
        self.mtp = mtp
        self.cfg_mtp = cfg_mtp
        self.device = device
        self.max_len = max_len
        self.max_k = max_k
        self.max_T = max_k + 1
        self.draft_P = draft_cells_P
        self.draft_use_cells = draft_use_cells
        self.libs = _load_multi_libs()
        self.cfg = self.lm.config
        self.Hd = int(self.cfg.hidden_size)
        self.G = int(self.cfg.hc_count)
        self.H = self.G * self.Hd
        self.R = int(self.cfg.hc_lowrank)
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.ple_li = (self.cfg.ple_layer_ids[0] - 1) if self.cfg.ple_layer_ids else -1

        # Prepare permuted int8 lm_head shared between full-head verify and cell-probed draft
        head = self.model.lm_head
        self.draft_cap = 128
        if not hasattr(head, '_perm_shared'):
            perm, off, cent = build_lmhead_cells(head.weight.data, 4096, self.draft_cap)
            pl = perm.long()
            head._q8_perm = head._q8[pl].contiguous()
            head._s8_perm = head._s8[pl].contiguous()
            head._perm_shared = perm.contiguous()
            head._off_shared = off.contiguous()
            head._cq_shared, head._cs_shared = quant_rows_int8(cent.to(torch.bfloat16))
        self.lm_q8p = head._q8_perm
        self.lm_s8p = head._s8_perm
        self.lm_perm = head._perm_shared
        self.lm_off = head._off_shared
        self.lm_cq = head._cq_shared
        self.lm_cs = head._cs_shared
        self.V = int(self.lm_perm.numel())

        self.use_int6r_dense = bool(use_int6r_dense)
        if self.use_int6r_dense:
            tc6 = self.libs['tc6']
            cs_init = torch.cuda.current_stream().cuda_stream

            def _pack_w6(w_bf16):
                N_w, K_w = int(w_bf16.shape[0]), int(w_bf16.shape[1])
                G_w = K_w >> 7
                lo4 = torch.empty((N_w, G_w, 4, 4), dtype=torch.uint32, device=device)
                hi2 = torch.empty((N_w, G_w, 4, 2), dtype=torch.uint32, device=device)
                ws = torch.empty((N_w, G_w), dtype=torch.float16, device=device)
                # Pack in chunks of 32768 rows to keep temporary memory tiny
                for r0 in range(0, N_w, 32768):
                    r1 = min(N_w, r0 + 32768)
                    wc = w_bf16[r0:r1].to(torch.bfloat16).contiguous()
                    tc6.launch_pack_w_int6r(
                        wc.data_ptr(), lo4[r0:r1].data_ptr(), hi2[r0:r1].data_ptr(), ws[r0:r1].data_ptr(),
                        r1 - r0, K_w, cs_init)
                return lo4, hi2, ws

            if not hasattr(head, '_lm_int6r'):
                if head.weight.numel() > 0:
                    V_w, K_w = int(head.weight.shape[0]), int(head.weight.shape[1])
                    G_w = K_w >> 7
                    lo4 = torch.empty((V_w, G_w, 4, 4), dtype=torch.uint32, device=device)
                    hi2 = torch.empty((V_w, G_w, 4, 2), dtype=torch.uint32, device=device)
                    ws = torch.empty((V_w, G_w), dtype=torch.float16, device=device)
                    pl_all = self.lm_perm.long()
                    for r0 in range(0, V_w, 16384):
                        r1 = min(V_w, r0 + 16384)
                        wc = head.weight.data[pl_all[r0:r1]].to(torch.bfloat16).contiguous()
                        tc6.launch_pack_w_int6r(
                            wc.data_ptr(), lo4[r0:r1].data_ptr(), hi2[r0:r1].data_ptr(), ws[r0:r1].data_ptr(),
                            r1 - r0, K_w, cs_init)
                    head._lm_int6r = (lo4, hi2, ws)
                else:
                    V_w, K_w = int(self.lm_q8p.shape[0]), int(self.lm_q8p.shape[1])
                    G_w = K_w >> 7
                    lo4 = torch.empty((V_w, G_w, 4, 4), dtype=torch.uint32, device=device)
                    hi2 = torch.empty((V_w, G_w, 4, 2), dtype=torch.uint32, device=device)
                    ws = torch.empty((V_w, G_w), dtype=torch.float16, device=device)
                    for r0 in range(0, V_w, 16384):
                        r1 = min(V_w, r0 + 16384)
                        wc = (self.lm_q8p[r0:r1].float() * self.lm_s8p[r0:r1, None]).to(torch.bfloat16).contiguous()
                        tc6.launch_pack_w_int6r(
                            wc.data_ptr(), lo4[r0:r1].data_ptr(), hi2[r0:r1].data_ptr(), ws[r0:r1].data_ptr(),
                            r1 - r0, K_w, cs_init)
                    head._lm_int6r = (lo4, hi2, ws)
            self.lm_int6r = head._lm_int6r

            for layer in self.lm.layers:
                if layer.layer_type == 'linear_attention':
                    la = layer.linear_attn
                    if not hasattr(la, '_gdn_int6r') and not hasattr(la, '_gdn_f2bp2'):
                        parts = [la.in_proj_qkv.weight.data, la.in_proj_z.weight.data,
                                 la.in_proj_b.weight.data, la.in_proj_a.weight.data]
                        la._gdn_int6r = _pack_w6(torch.cat(parts, dim=0))
                    if not hasattr(la.out_proj, '_int6r') and not hasattr(la.out_proj, '_f2bp2_stack'):
                        la.out_proj._int6r = _pack_w6(la.out_proj.weight.data)
                else:
                    sa = layer.self_attn
                    if not hasattr(sa, '_qkv_int6r') and not hasattr(sa, '_qkv_f2bp2'):
                        parts = [sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data]
                        sa._qkv_int6r = _pack_w6(torch.cat(parts, dim=0))
                    if not hasattr(sa.o_proj, '_int6r') and not hasattr(sa.o_proj, '_f2bp2_stack'):
                        sa.o_proj._int6r = _pack_w6(sa.o_proj.weight.data)
            torch.cuda.synchronize()
            # Free ALL duplicate BF16 & dead unstacked INT8 weights in server/low-VRAM mode (~4.6 GiB saved!)
            if free_dup_lm_head:
                def _make_int6r_fwd(lo4_v, hi2_v, ws_v, N_v, K_v, bias_v, tc6_ref=tc6):
                    def _fwd(x):
                        w_tmp = torch.empty((N_v, K_v), dtype=torch.bfloat16, device=x.device)
                        tc6_ref.launch_dequant_w_int6r(
                            lo4_v.data_ptr(), hi2_v.data_ptr(), ws_v.data_ptr(),
                            w_tmp.data_ptr(), N_v, K_v, torch.cuda.current_stream().cuda_stream)
                        return F.linear(x, w_tmp, bias_v)
                    return _fwd

                def _make_int8_fwd(q8_v, s8_v, bias_v):
                    def _fwd(x):
                        w_tmp = q8_v.to(torch.bfloat16) * s8_v.unsqueeze(1).to(torch.bfloat16)
                        return F.linear(x, w_tmp, bias_v)
                    return _fwd

                def _free_linear(lin, fwd_fn):
                    lin.forward = fwd_fn
                    if hasattr(lin, '_q8'):
                        del lin._q8
                    if hasattr(lin, '_s8'):
                        del lin._s8
                    lin.weight = torch.nn.Parameter(
                        torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)

                for layer in self.lm.layers:
                    # A. Attention / GDN dense projections (backed by single RHT-128 6-bit copy)
                    if layer.layer_type == 'linear_attention':
                        la = layer.linear_attn
                        if hasattr(la, '_gdn_int6r'):
                            if hasattr(la, '_gdn_q'):
                                del la._gdn_q, la._gdn_s
                            lo4, hi2, ws = la._gdn_int6r
                            K_w = lo4.shape[1] * 128
                            r0 = 0
                            for part in (la.in_proj_qkv, la.in_proj_z, la.in_proj_b, la.in_proj_a):
                                N_p = int(part.weight.shape[0])
                                _free_linear(part, _make_int6r_fwd(
                                    lo4[r0:r0 + N_p], hi2[r0:r0 + N_p], ws[r0:r0 + N_p], N_p, K_w, part.bias))
                                r0 += N_p
                        if hasattr(la.out_proj, '_int6r'):
                            lo4, hi2, ws = la.out_proj._int6r
                            N_p, K_w = int(lo4.shape[0]), lo4.shape[1] * 128
                            _free_linear(la.out_proj, _make_int6r_fwd(lo4, hi2, ws, N_p, K_w, la.out_proj.bias))
                    else:
                        sa = layer.self_attn
                        if hasattr(sa, '_qkv_int6r'):
                            if hasattr(sa, '_qkv_q'):
                                del sa._qkv_q, sa._qkv_s
                            lo4, hi2, ws = sa._qkv_int6r
                            K_w = lo4.shape[1] * 128
                            r0 = 0
                            for part in (sa.q_proj, sa.k_proj, sa.v_proj):
                                N_p = int(part.weight.shape[0])
                                _free_linear(part, _make_int6r_fwd(
                                    lo4[r0:r0 + N_p], hi2[r0:r0 + N_p], ws[r0:r0 + N_p], N_p, K_w, part.bias))
                                r0 += N_p
                        if hasattr(sa.o_proj, '_int6r'):
                            lo4, hi2, ws = sa.o_proj._int6r
                            N_p, K_w = int(lo4.shape[0]), lo4.shape[1] * 128
                            _free_linear(sa.o_proj, _make_int6r_fwd(lo4, hi2, ws, N_p, K_w, sa.o_proj.bias))

                    # B. Shared expert (backed by single INT8 _se_qgu_mt + down_proj._q8)
                    mlp = layer.mlp
                    se = mlp.shared_expert
                    if hasattr(mlp, '_se_qgu_mt') and not hasattr(se.down_proj, '_f2bp2_stack'):
                        qgu, sgu = mlp._se_qgu_mt, mlp._se_sgu_mt
                        NI = int(se.gate_proj.weight.shape[0])
                        _free_linear(se.gate_proj, _make_int8_fwd(qgu[:NI], sgu[:NI], se.gate_proj.bias))
                        _free_linear(se.up_proj, _make_int8_fwd(qgu[NI:], sgu[NI:], se.up_proj.bias))
                        if hasattr(se.down_proj, '_q8'):
                            qd_se, sd_se = se.down_proj._q8, se.down_proj._s8
                            se.down_proj.forward = _make_int8_fwd(qd_se, sd_se, se.down_proj.bias)
                            se.down_proj.weight = torch.nn.Parameter(
                                torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)

                # C. Hyper-connections (80 layer modules + final mixer, backed by single INT8 _qd_mt/_qu_mt/_qi_mt)
                hc_mods = []
                for layer in self.lm.layers:
                    hc_mods.append(layer.attn_hyper_connection)
                    hc_mods.append(layer.mlp_hyper_connection)
                hc_mods.append(self.lm.hyper_connection_mixer)
                for hc in hc_mods:
                    qd, sd, qu, su, qi, si = _extract_hyper_q8(hc)
                    _free_linear(hc.input_mix_weight_down, _make_int8_fwd(qd, sd, hc.input_mix_weight_down.bias))
                    _free_linear(hc.input_mix_weight_up, _make_int8_fwd(qu, su, hc.input_mix_weight_up.bias))
                    if qi is not None and hc.block_inject_weight is not None:
                        _free_linear(hc.block_inject_weight, _make_int8_fwd(qi, si, hc.block_inject_weight.bias))

                import gc
                gc.collect()
                torch.cuda.empty_cache()

        if free_dup_lm_head and hasattr(head, '_q8'):
            # Route prefill lm_head (logits_to_keep=1) through _q8_perm and free BF16 weight + unpermuted _q8 (~1.53 GiB)
            V, K = int(self.lm_q8p.shape[0]), int(self.lm_q8p.shape[1])
            inv_perm = torch.empty(V, dtype=torch.long, device=device)
            inv_perm[self.lm_perm.long()] = torch.arange(V, dtype=torch.long, device=device)
            head._inv_perm = inv_perm

            def _perm_head_fwd(x, q8p=self.lm_q8p, s8p=self.lm_s8p, invp=inv_perm, K=K, V=V):
                x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
                if x2.shape[0] == 1:
                    yp = dense_int8_gemv(q8p, s8p, x2[0])
                    return yp.index_select(0, invp).view(*x.shape[:-1], V)
                outs = [dense_int8_gemv(q8p, s8p, x2[i]).index_select(0, invp) for i in range(x2.shape[0])]
                return torch.stack(outs, dim=0).view(*x.shape[:-1], V)

            head.forward = _perm_head_fwd
            del head._q8
            del head._s8
            head.weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)
            torch.cuda.empty_cache()

        # Ensure every layer's hyper-connection has accessible int8 weights
        # Reuse existing closure-bound tensors if possible, else quantize cleanly
        for layer in self.lm.layers:
            _extract_hyper_q8(layer.attn_hyper_connection)
            _extract_hyper_q8(layer.mlp_hyper_connection)
        _extract_hyper_q8(self.lm.hyper_connection_mixer)

        # Persistent multi-token verify buffers (shared across T = 1..max_T graphs)
        Tmax = self.max_T
        n_rb = (self.R + self.G + 15) // 16
        self.hc_sk = 16
        self.hc_scratch = torch.empty((self.hc_sk, n_rb * 16, 8), dtype=torch.float32, device=device)
        self.hc_counters = torch.zeros(n_rb, dtype=torch.int32, device=device)

        # Shared intermediate verify scratch buffers (reused across layers)
        self.v_ids = torch.zeros((1, Tmax), dtype=torch.long, device=device)
        self._v_ids_host = torch.zeros((1, Tmax), dtype=torch.long, pin_memory=True)
        self.v_pos = torch.zeros((1,), dtype=torch.int64, device=device)
        self.v_rope_delta = torch.zeros((1,), dtype=torch.int64, device=device)
        self.v_r_prev = torch.zeros((1,), dtype=torch.int32, device=device)
        self.v_stream_a = torch.empty((Tmax, self.H), dtype=torch.bfloat16, device=device)
        self.v_stream_b = torch.empty((Tmax, self.H), dtype=torch.bfloat16, device=device)
        self.v_hn = torch.empty((Tmax, self.H), dtype=torch.bfloat16, device=device)
        self.v_m = torch.empty((Tmax, self.R), dtype=torch.bfloat16, device=device)
        self.v_inj_attn = torch.empty((Tmax, self.G), dtype=torch.bfloat16, device=device)
        self.v_inj_mlp = torch.empty((Tmax, self.G), dtype=torch.bfloat16, device=device)
        self.v_mixed = torch.empty((Tmax, self.Hd), dtype=torch.bfloat16, device=device)
        self.v_hs = torch.empty((Tmax, self.Hd), dtype=torch.bfloat16, device=device)

        # GDN verify per-layer persistent deferred-commit slabs (30 layers)
        gdn_layers = [l for l in self.lm.layers if l.layer_type == 'linear_attention']
        self.n_gdn = len(gdn_layers)
        g0 = gdn_layers[0].linear_attn
        self.gdn_kd = int(g0.key_dim)
        self.gdn_vd = int(g0.value_dim)
        self.gdn_hk = int(g0.num_k_heads)
        self.gdn_hv = int(g0.num_v_heads)
        self.gdn_C = 2 * self.gdn_kd + self.gdn_vd
        self.gdn_ystride = self.gdn_C + self.gdn_vd + 2 * self.gdn_hv

        self.gdn_y = torch.empty((Tmax, self.gdn_ystride), dtype=torch.bfloat16, device=device)
        self.gdn_q = torch.empty((Tmax, self.gdn_kd), dtype=torch.bfloat16, device=device)
        self.gdn_z = torch.empty((Tmax, self.gdn_vd), dtype=torch.bfloat16, device=device)
        self.gdn_o = torch.empty((Tmax, self.gdn_vd), dtype=torch.bfloat16, device=device)
        self.gdn_on = torch.empty((Tmax, self.gdn_vd), dtype=torch.bfloat16, device=device)
        # Per-layer conv prev_x (30 x Tmax x 8192 bf16 = ~2.4 MB)
        self.gdn_prev_x = torch.zeros((self.n_gdn, Tmax, self.gdn_C), dtype=torch.bfloat16, device=device)
        # Contiguous cur/prev slabs for deferred-commit K, V, G, B across all 30 layers (~1.8 MB each)
        self.gdn_K_cur = torch.zeros((self.n_gdn, Tmax, self.gdn_kd), dtype=torch.bfloat16, device=device)
        self.gdn_V_cur = torch.zeros((self.n_gdn, Tmax, self.gdn_vd), dtype=torch.bfloat16, device=device)
        self.gdn_G_cur = torch.zeros((self.n_gdn, Tmax, self.gdn_hv), dtype=torch.float32, device=device)
        self.gdn_B_cur = torch.zeros((self.n_gdn, Tmax, self.gdn_hv), dtype=torch.bfloat16, device=device)
        self.gdn_K_prev = torch.zeros_like(self.gdn_K_cur)
        self.gdn_V_prev = torch.zeros_like(self.gdn_V_cur)
        self.gdn_G_prev = torch.zeros_like(self.gdn_G_cur)
        self.gdn_B_prev = torch.zeros_like(self.gdn_B_cur)

        # Full-attention verify scratch
        a0 = [l for l in self.lm.layers if l.layer_type != 'linear_attention'][0].self_attn
        self.att_hq = int(a0._hq)
        self.att_hkv = int(a0._hkv)
        self.att_D = int(a0.head_dim)
        self.att_qkv_stride = (self.att_hq * 2 + 2 * self.att_hkv) * self.att_D
        self.use_f2bp_kv = bool(use_f2bp_kv)
        self.attn_layer_ids = [i for i, l in enumerate(self.lm.layers) if hasattr(l, 'self_attn')]
        self.attn_layer_map = {li: ai for ai, li in enumerate(self.attn_layer_ids)}
        self.att_chunk = self.libs['av'].attn_verify_chunk()
        if self.use_f2bp_kv:
            from .f2bp_kv import F2BPKVCache
            self.f2bp_kv = F2BPKVCache(self.attn_layer_ids, max_len, self.att_hkv, device)
            self.qf_lib = self.f2bp_kv.lib
            for li in self.attn_layer_ids:
                self.lm.layers[li].self_attn._f2bp_kv = self.f2bp_kv
            nc = max(self.libs['av'].attn_verify_num_splits(max_len), self.qf_lib.qsa_f2bp_num_splits())
            self.qsa_max_groups = (max_len + 3) // 4 + 4
            self.qsa_qk_buf = torch.empty((Tmax, 640), dtype=torch.bfloat16, device=device)
            self.qsa_q_buf = torch.empty((Tmax, 4, 128), dtype=torch.bfloat16, device=device)
            self.qsa_scores = torch.empty((self.qsa_max_groups,), dtype=torch.float32, device=device)
            self.qsa_top_g = torch.empty((512,), dtype=torch.int32, device=device)
            self.qsa_k_raw = torch.empty((len(self.attn_layer_ids), Tmax, 128), dtype=torch.bfloat16, device=device)
            self.qsa_k_comp_q8 = [
                torch.zeros((self.qsa_max_groups, 128), dtype=torch.int8, device=device)
                for _ in self.attn_layer_ids
            ]
            self.qsa_k_comp_s = [
                torch.zeros((self.qsa_max_groups,), dtype=torch.float16, device=device)
                for _ in self.attn_layer_ids
            ]
            for ai, li in enumerate(self.attn_layer_ids):
                self.lm.layers[li].self_attn.indexer._qsa_i8_store = (
                    self.qsa_k_comp_q8[ai], self.qsa_k_comp_s[ai]
                )
            self.qsa_tail_k = torch.zeros((len(self.attn_layer_ids), 4, 128), dtype=torch.bfloat16, device=device)
            self.qsa_tail_cos = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
            self.qsa_tail_sin = torch.zeros((4, 64), dtype=torch.bfloat16, device=device)
            self.qsa_tail_len = 0
        else:
            self.f2bp_kv = None
            self.qf_lib = None
            for li in self.attn_layer_ids:
                self.lm.layers[li].self_attn._f2bp_kv = None
                if hasattr(self.lm.layers[li].self_attn, 'indexer'):
                    self.lm.layers[li].self_attn.indexer._qsa_i8_store = None
            nc = self.libs['av'].attn_verify_num_splits(max_len)
        self.att_y = torch.empty((Tmax, self.att_qkv_stride), dtype=torch.bfloat16, device=device)
        self.att_q = torch.empty((Tmax, self.att_hq, self.att_D), dtype=torch.bfloat16, device=device)
        self.att_Om = torch.empty((Tmax, nc, self.att_hq, self.att_D), dtype=torch.float32, device=device)
        self.att_Mx = torch.empty((Tmax, nc, self.att_hq), dtype=torch.float32, device=device)
        self.att_Lx = torch.empty((Tmax, nc, self.att_hq), dtype=torch.float32, device=device)
        self.att_out = torch.empty((Tmax, self.att_hq * self.att_D), dtype=torch.bfloat16, device=device)
        max_k_g = max(self.Hd, self.gdn_vd, self.att_hq * self.att_D) >> 7
        self.x6_q8 = torch.empty((Tmax, max_k_g, 4, 8), dtype=torch.uint32, device=device)
        self.x6_s = torch.empty((Tmax, max_k_g), dtype=torch.float32, device=device)

        # MoE verify scratch
        self.moe_router_logits = torch.empty((Tmax, 256), dtype=torch.bfloat16, device=device)
        self.moe_w = torch.empty((Tmax, 8), dtype=torch.bfloat16, device=device)
        self.moe_idx = torch.empty((Tmax, 8), dtype=torch.int64, device=device)
        self.moe_sh_P = torch.empty((Tmax, 512), dtype=torch.bfloat16, device=device)
        self.moe_sh_gu = torch.empty((Tmax, 1024), dtype=torch.bfloat16, device=device)
        self.moe_sh_gate = torch.empty((Tmax,), dtype=torch.bfloat16, device=device)
        self.moe_sh_y = torch.empty((Tmax, self.Hd), dtype=torch.bfloat16, device=device)
        self.moe_stream = torch.cuda.Stream(device=device)
        self.moe_ev_fork = [torch.cuda.Event() for _ in range(self.n_layers)]
        self.moe_ev_join = [torch.cuda.Event() for _ in range(self.n_layers)]

        # Precompute full rotary cos/sin table up to max_len in 64K chunks (low VRAM peak at 1M!)
        dummy_h = torch.empty((1, 1, 1), dtype=torch.bfloat16, device=device)
        p0 = torch.arange(min(max_len, 65536), device=device).view(1, 1, -1).expand(3, 1, -1)
        c0, s0 = self.lm.rotary_emb(dummy_h, p0)
        self.rot_dim = int(c0.shape[-1])
        self.cos_table = torch.empty((max_len, self.rot_dim), dtype=torch.bfloat16, device=device)
        self.sin_table = torch.empty((max_len, self.rot_dim), dtype=torch.bfloat16, device=device)
        self.cos_table[:c0.shape[1]].copy_(c0[0])
        self.sin_table[:s0.shape[1]].copy_(s0[0])
        del p0, c0, s0
        for r0 in range(65536, max_len, 65536):
            r1 = min(max_len, r0 + 65536)
            pc = torch.arange(r0, r1, device=device).view(1, 1, -1).expand(3, 1, -1)
            cc, sc = self.lm.rotary_emb(dummy_h, pc)
            self.cos_table[r0:r1].copy_(cc[0])
            self.sin_table[r0:r1].copy_(sc[0])
            del pc, cc, sc
        del dummy_h

        # Final mixer & verify logits buffers
        self.v_final_h = torch.empty((Tmax, self.Hd), dtype=torch.bfloat16, device=device)
        self.v_logits_perm = torch.empty((Tmax, self.V), dtype=torch.bfloat16, device=device)
        self.v_pred_toks = torch.empty((Tmax,), dtype=torch.long, device=device)
        self.v_S_tap = torch.empty((Tmax, self.H), dtype=torch.bfloat16, device=device)
        self.cur_S_buf = torch.empty((1, self.H), dtype=torch.bfloat16, device=device)

        # PLE rollback buffers (layer 1 only: ~64 KB conv1 + 16 B conv2)
        if self.ple_li >= 0:
            ple_mod = self.lm.layers[self.ple_li].ple
            self.ple_sc_len = int(ple_mod.short_conv_state_len)
            self.ple_conv1_snap = torch.empty((1, self.H, self.ple_sc_len), dtype=torch.bfloat16, device=device)
            self.ple_conv2_snap = torch.empty((1, 2), dtype=torch.long, device=device)
            self.ple_gvn_save = torch.empty((1, self.H, Tmax), dtype=torch.bfloat16, device=device)
        else:
            self.ple_sc_len = 0

        # MTP draft state & O(1) sink+ring KV cache (128 sink + 4096 ring = 4224 slots = 8.65 MiB at 1M!)
        self.mtp_sink = 128
        self.mtp_ring = 4096
        self.mtp_ring_mask = self.mtp_ring - 1
        self.mtp_recent = 2048
        self.mtp_cap = self.mtp_sink + self.mtp_ring
        self.mtp_K = torch.zeros((self.att_hkv, self.mtp_cap, self.att_D), dtype=torch.bfloat16, device=device)
        self.mtp_V = torch.zeros((self.att_hkv, self.mtp_cap, self.att_D), dtype=torch.bfloat16, device=device)
        self.mtp_in_S = torch.empty((1, self.H), dtype=torch.bfloat16, device=device)
        self.mtp_in_tok = torch.zeros((1,), dtype=torch.long, device=device)
        self.mtp_pos = torch.zeros((1,), dtype=torch.int64, device=device)
        self.mtp_out_S = torch.empty((1, self.H), dtype=torch.bfloat16, device=device)
        self.mtp_out_tok = torch.zeros((1,), dtype=torch.long, device=device)
        self.mtp_out_pmax = torch.zeros((1,), dtype=torch.float32, device=device)
        self.mtp_tok_hist = torch.zeros((max_k,), dtype=torch.long, device=device)
        self.mtp_pmax_hist = torch.zeros((max_k,), dtype=torch.float32, device=device)
        self.mtp_step = torch.zeros((1,), dtype=torch.long, device=device)
        self.mtp_stat = torch.zeros((2,), dtype=torch.float32, device=device)
        self.mtp_logits_buf = torch.full((self.V,), float('-inf'), dtype=torch.bfloat16, device=device)
        self.mtp_cell_scores = torch.empty((self.lm_cq.shape[0],), dtype=torch.bfloat16, device=device)
        self.mtp_sel = torch.empty((draft_cells_P,), dtype=torch.long, device=device)
        self.mtp_logits_compact = torch.empty((draft_cells_P * self.draft_cap,), dtype=torch.bfloat16, device=device)
        self.mtp_probe_max = torch.empty((draft_cells_P,), dtype=torch.float32, device=device)
        self.mtp_probe_tok = torch.empty((draft_cells_P,), dtype=torch.int32, device=device)
        self.mtp_probe_sum = torch.empty((draft_cells_P,), dtype=torch.float32, device=device)
        self.mtp_probe_gmax = torch.empty((1,), dtype=torch.float32, device=device)
        mtp_nc = self.libs['av'].attn_verify_num_splits(self.mtp_cap)
        self.mtp_Om = torch.empty((1, mtp_nc, self.att_hq, self.att_D), dtype=torch.float32, device=device)
        self.mtp_Mx = torch.empty((1, mtp_nc, self.att_hq), dtype=torch.float32, device=device)
        self.mtp_Lx = torch.empty((1, mtp_nc, self.att_hq), dtype=torch.float32, device=device)

        self.mtp_w_h = (1.0 + mtp.pre_fc_norm_hidden.weight.float()).view(self.G, self.Hd)
        self.mtp_w_e = (1.0 + mtp.pre_fc_norm_embedding.weight.float())
        self.mtp_eps = float(cfg_mtp.rms_norm_eps)

        self.cache = None
        self.verify_graphs = {}
        self.draft_graph = None
        self.t_draft_ms = None
        self.t_verify_ms = {}
        self._cached_ids = []
        self._prefix_ckpts = {}  # pos -> cpu recurrent state snapshot

    def _run_ple_verify(self, h_in, ids_t, T):
        """Run layer-1 PLE on (1, T, H), snapshotting conv1/conv2 and capturing gvn for exact commit."""
        ple = self.lm.layers[self.ple_li].ple
        c_layer = self.cache.layers[self.ple_li]
        c1 = c_layer.conv_states[1]
        c2 = c_layer.conv_states[2]
        self.ple_conv1_snap.copy_(c1)
        self.ple_conv2_snap.copy_(c2)

        # Inline Qwen4MoeTextPLELayer.forward so we capture gated_value_normed
        embeddings = ple.ple_embedding(ids_t, self.cache)
        key_normed = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        value = ple.value_proj(embeddings)
        query_normed = ple.norm_query(h_in).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (ple.hidden_size ** 0.5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gvn = ple.norm_conv(gated_value.flatten(-2))
        self.ple_gvn_save[:, :, :T].copy_(gvn.transpose(1, 2))
        gv_flat = gated_value.flatten(-2)
        out = gv_flat + ple._short_conv(gvn, self.cache)
        return (h_in + out.to(h_in.dtype)).squeeze(0)

    def _commit_ple_state(self, r_acc):
        """Restore layer-1 PLE conv1/conv2 from snapshot and advance strictly by r_acc accepted tokens."""
        if self.ple_li < 0:
            return
        c_layer = self.cache.layers[self.ple_li]
        c1 = c_layer.conv_states[1]
        c2 = c_layer.conv_states[2]
        sc = self.ple_sc_len
        if r_acc >= sc:
            c1.copy_(self.ple_gvn_save[:, :, r_acc - sc:r_acc])
        else:
            c1[:, :, :sc - r_acc].copy_(self.ple_conv1_snap[:, :, r_acc:])
            c1[:, :, sc - r_acc:].copy_(self.ple_gvn_save[:, :, :r_acc])
        if r_acc >= 2:
            c2.copy_(self.v_ids[:, r_acc - 2:r_acc])
        else:
            c2[:, 0:1].copy_(self.ple_conv2_snap[:, 1:2])
            c2[:, 1:2].copy_(self.v_ids[:, 0:1])

    def _verify_body(self, T):
        """Full 40-layer multi-token verify forward for T tokens (1 <= T <= max_T), CUDA-graph safe."""
        st = torch.cuda.current_stream()
        cs = st.cuda_stream
        ms = self.moe_stream.cuda_stream
        libs = self.libs
        tc, tc6, htc, gdn, av, stc = libs['tc'], libs['tc6'], libs['htc'], libs['gdn'], libs['av'], libs['stc']

        ids_t = self.v_ids[:, :T]
        emb = self.lm.embed_tokens(ids_t)  # (1, T, Hd)
        cur_s = self.v_stream_a[:T]
        cur_s.copy_(emb[0].repeat(1, self.G))

        # Slice rotary cos/sin from precomputed table at pos .. pos + T - 1
        p_idx = self.v_pos + self.v_rope_delta + torch.arange(T, device=self.device, dtype=torch.int64)
        cos_t = self.cos_table.index_select(0, p_idx)  # (T, rot_dim)
        sin_t = self.sin_table.index_select(0, p_idx)

        gdn_i = 0
        for li, layer in enumerate(self.lm.layers):
            if li == self.ple_li:
                cur_s.copy_(self._run_ple_verify(cur_s.unsqueeze(0), ids_t, T))

            # --- 1. Attention hyper-connection ---
            ahc = layer.attn_hyper_connection
            qd, sd, qu, su, qi, si = _extract_hyper_q8(ahc)
            nw = ahc.hc_norm.weight
            htc.launch_hyper_tc_norm_multi(
                cur_s.data_ptr(), nw.data_ptr(), int(nw.dtype == torch.float32),
                float(ahc.hc_norm.eps), self.v_hn.data_ptr(), self.Hd, self.G, T, cs)
            htc.launch_hyper_tc_prep_splitk(
                self.v_hn.data_ptr(), qd.data_ptr(), sd.data_ptr(), qi.data_ptr(), si.data_ptr(),
                self.v_m.data_ptr(), self.v_inj_attn.data_ptr(),
                self.hc_scratch.data_ptr(), self.hc_counters.data_ptr(),
                self.H, self.R, self.G, T, self.hc_sk, 1.0 / self.G, cs)
            htc.launch_hyper_tc_up_mixed_multi(
                self.v_m.data_ptr(), qu.data_ptr(), su.data_ptr(), self.v_hn.data_ptr(),
                self.v_mixed.data_ptr(), self.R, self.Hd, self.G, T, 1.0 / self.G, cs)

            # --- 2. GDN or Full Attention ---
            if layer.layer_type == 'linear_attention':
                la = layer.linear_attn
                c_layer = self.cache.layers[li]
                conv_state = c_layer.conv_states[0]
                rec_state = c_layer.recurrent_states[0]
                cum_lin = c_layer.cumulative_length_linear

                if hasattr(la, '_gdn_f2bp2'):
                    from stcquant import f2bp_bitplane as _fb
                    if T >= 2:
                        _fb.dense2_bf16mma_multi(
                            self.v_mixed[:T], la._gdn_f2bp2, la._gdn_f2bp2_shape,
                            self.gdn_y, T, splitk=2, stream=st, scratch_id=0)
                    else:
                        _fb.dense2_multi_bf16(
                            self.v_mixed[:T], la._gdn_f2bp2, la._gdn_f2bp2_shape,
                            self.gdn_y, T, stream=st, scratch_id=0)
                elif self.use_int6r_dense and hasattr(la, '_gdn_int6r'):
                    lo4, hi2, ws = la._gdn_int6r
                    tc6.launch_rht128_quant_x_s8(
                        self.v_mixed.data_ptr(), self.x6_q8.data_ptr(), self.x6_s.data_ptr(), T, self.Hd, cs)
                    tc6.launch_dense_int6r_s8mma(
                        lo4.data_ptr(), hi2.data_ptr(), ws.data_ptr(),
                        self.x6_q8.data_ptr(), self.x6_s.data_ptr(),
                        self.gdn_y.data_ptr(), self.Hd, self.gdn_ystride, T, 4, cs)
                else:
                    tc.launch_dense_int8_bf16mma(
                        la._gdn_q.data_ptr(), la._gdn_s.data_ptr(), self.v_mixed.data_ptr(),
                        self.gdn_y.data_ptr(), self.Hd, self.gdn_ystride, T, 4, cs)
                gdn.launch_gdn_conv_gate_deferred(
                    self.gdn_y.data_ptr(), conv_state.data_ptr(),
                    self.gdn_prev_x[gdn_i].data_ptr(), self.v_r_prev.data_ptr(),
                    la._conv_w.data_ptr(), self.gdn_q.data_ptr(),
                    self.gdn_K_cur[gdn_i].data_ptr(), self.gdn_V_cur[gdn_i].data_ptr(),
                    self.gdn_z.data_ptr(), la.A_log.data_ptr(), la.dt_bias.data_ptr(),
                    self.gdn_B_cur[gdn_i].data_ptr(), self.gdn_G_cur[gdn_i].data_ptr(),
                    cum_lin.data_ptr(), self.gdn_kd, self.gdn_vd, self.gdn_hv, T, cs)
                gdn.launch_gdn_recurrent_deferred_bv32(
                    self.gdn_q.data_ptr(), self.gdn_K_cur[gdn_i].data_ptr(),
                    self.gdn_V_cur[gdn_i].data_ptr(), self.gdn_G_cur[gdn_i].data_ptr(),
                    self.gdn_B_cur[gdn_i].data_ptr(), self.gdn_K_prev[gdn_i].data_ptr(),
                    self.gdn_V_prev[gdn_i].data_ptr(), self.gdn_G_prev[gdn_i].data_ptr(),
                    self.gdn_B_prev[gdn_i].data_ptr(), self.v_r_prev.data_ptr(),
                    rec_state.data_ptr(), self.gdn_o.data_ptr(),
                    self.gdn_hk, self.gdn_hv, float(la.head_k_dim ** -0.5), T, 0, cs)
                nw_g = la.norm.weight
                silu_g = int(getattr(la.norm, 'activation', 'silu') in ('silu', 'swish'))
                _st.LIBR.launch_qwen_rmsnorm_gated(
                    self.gdn_o.data_ptr(), self.gdn_z.data_ptr(), nw_g.data_ptr(),
                    self.gdn_on.data_ptr(), T * self.gdn_hv, int(la.head_v_dim), silu_g,
                    int(nw_g.dtype == torch.float32), float(la.norm.variance_epsilon), cs)
                if hasattr(la.out_proj, '_f2bp2_stack'):
                    from stcquant import f2bp_bitplane as _fb
                    if T >= 2:
                        _fb.dense2_bf16mma_multi(
                            self.gdn_on[:T], la.out_proj._f2bp2_stack, la.out_proj._f2bp2_shape,
                            self.v_hs, T, splitk=4, stream=st, scratch_id=0)
                    else:
                        _fb.dense2_multi_bf16(
                            self.gdn_on[:T], la.out_proj._f2bp2_stack, la.out_proj._f2bp2_shape,
                            self.v_hs, T, stream=st, scratch_id=0)
                elif self.use_int6r_dense and hasattr(la.out_proj, '_int6r'):
                    lo4, hi2, ws = la.out_proj._int6r
                    tc6.launch_rht128_quant_x_s8(
                        self.gdn_on.data_ptr(), self.x6_q8.data_ptr(), self.x6_s.data_ptr(), T, self.gdn_vd, cs)
                    tc6.launch_dense_int6r_s8mma(
                        lo4.data_ptr(), hi2.data_ptr(), ws.data_ptr(),
                        self.x6_q8.data_ptr(), self.x6_s.data_ptr(),
                        self.v_hs.data_ptr(), self.gdn_vd, self.Hd, T, 4, cs)
                else:
                    tc.launch_dense_int8_bf16mma(
                        la.out_proj._q8.data_ptr(), la.out_proj._s8.data_ptr(),
                        self.gdn_on.data_ptr(), self.v_hs.data_ptr(),
                        self.gdn_vd, self.Hd, T, 4, cs)
                gdn_i += 1
            else:
                sa = layer.self_attn
                c_layer = self.cache.layers[li]
                if hasattr(sa, '_qkv_f2bp2'):
                    from stcquant import f2bp_bitplane as _fb
                    if T >= 2:
                        _fb.dense2_bf16mma_multi(
                            self.v_mixed[:T], sa._qkv_f2bp2, sa._qkv_f2bp2_shape,
                            self.att_y, T, splitk=2, stream=st, scratch_id=0)
                    else:
                        _fb.dense2_multi_bf16(
                            self.v_mixed[:T], sa._qkv_f2bp2, sa._qkv_f2bp2_shape,
                            self.att_y, T, stream=st, scratch_id=0)
                elif self.use_int6r_dense and hasattr(sa, '_qkv_int6r'):
                    lo4, hi2, ws = sa._qkv_int6r
                    tc6.launch_rht128_quant_x_s8(
                        self.v_mixed.data_ptr(), self.x6_q8.data_ptr(), self.x6_s.data_ptr(), T, self.Hd, cs)
                    tc6.launch_dense_int6r_s8mma(
                        lo4.data_ptr(), hi2.data_ptr(), ws.data_ptr(),
                        self.x6_q8.data_ptr(), self.x6_s.data_ptr(),
                        self.att_y.data_ptr(), self.Hd, self.att_qkv_stride, T, 2, cs)
                else:
                    tc.launch_dense_int8_bf16mma(
                        sa._qkv_q.data_ptr(), sa._qkv_s.data_ptr(), self.v_mixed.data_ptr(),
                        self.att_y.data_ptr(), self.Hd, self.att_qkv_stride, T, 2, cs)
                if self.use_f2bp_kv:
                    ai = self.attn_layer_map[li]
                    fkv = self.f2bp_kv.layers[li]
                    idx_mod = sa.indexer
                    torch.matmul(self.v_mixed[:T], idx_mod.index_qk_proj.weight.t(), out=self.qsa_qk_buf[:T])
                    self.qf_lib.launch_f2bp_kv_pre_hot(
                        self.att_y.data_ptr(), sa.q_norm.weight.data_ptr(), sa.k_norm.weight.data_ptr(),
                        int(sa.q_norm.weight.dtype == torch.float32),
                        int(sa.k_norm.weight.dtype == torch.float32),
                        float(sa.q_norm.eps), float(sa.k_norm.eps),
                        cos_t.data_ptr(), sin_t.data_ptr(), self.rot_dim,
                        fkv["HOT_K"].data_ptr(), fkv["HOT_V"].data_ptr(),
                        self.v_pos.data_ptr(), self.att_q.data_ptr(),
                        self.att_hq, self.att_hkv, self.rot_dim, T, cs)
                    self.qf_lib.launch_qsa_prep_and_topk_i8(
                        self.qsa_qk_buf.data_ptr(), idx_mod.q_layernorm.weight.data_ptr(),
                        int(idx_mod.q_layernorm.weight.dtype == torch.float32), float(idx_mod.q_layernorm.eps),
                        cos_t.data_ptr(), sin_t.data_ptr(), self.rot_dim,
                        self.qsa_q_buf.data_ptr(), self.qsa_k_raw[ai].data_ptr(),
                        self.qsa_k_comp_q8[ai].data_ptr(), self.qsa_k_comp_s[ai].data_ptr(),
                        self.v_pos.data_ptr(), self.qsa_scores.data_ptr(), self.qsa_top_g.data_ptr(),
                        self.qsa_max_groups, self.rot_dim, T, cs)
                    self.qf_lib.launch_qsa_f2bp_attn_verify(
                        self.att_q.data_ptr(),
                        fkv["KA0"].data_ptr(), fkv["KC0"].data_ptr(), fkv["KS0"].data_ptr(),
                        fkv["KA1"].data_ptr(), fkv["KC1"].data_ptr(), fkv["KS1"].data_ptr(),
                        fkv["VA0"].data_ptr(), fkv["VC0"].data_ptr(), fkv["VS0"].data_ptr(),
                        fkv["VA1"].data_ptr(), fkv["VC1"].data_ptr(), fkv["VS1"].data_ptr(),
                        fkv["HOT_K"].data_ptr(), fkv["HOT_V"].data_ptr(),
                        self.qsa_top_g.data_ptr(), self.v_pos.data_ptr(), self.f2bp_kv.sealed_len.data_ptr(),
                        self.att_Om.data_ptr(), self.att_Mx.data_ptr(), self.att_Lx.data_ptr(),
                        self.att_y.data_ptr() + self.att_D * 2, 2 * self.att_D, self.att_qkv_stride,
                        self.att_out.data_ptr(), self.att_hkv, self.max_len, T, float(sa.scaling), cs)
                else:
                    kc, vc = c_layer.keys, c_layer.values
                    av.launch_attn_pre_multi(
                        self.att_y.data_ptr(), sa.q_norm.weight.data_ptr(), sa.k_norm.weight.data_ptr(),
                        int(sa.q_norm.weight.dtype == torch.float32),
                        int(sa.k_norm.weight.dtype == torch.float32),
                        float(sa.q_norm.eps), float(sa.k_norm.eps),
                        cos_t.data_ptr(), sin_t.data_ptr(), self.rot_dim,
                        kc.data_ptr(), vc.data_ptr(), self.v_pos.data_ptr(), self.att_q.data_ptr(),
                        self.att_hq, self.att_hkv, self.max_len, self.att_D, self.rot_dim, T, 0, cs)
                    av.launch_attn_verify_multi(
                        self.att_q.data_ptr(), kc.data_ptr(), vc.data_ptr(), self.v_pos.data_ptr(),
                        self.att_Om.data_ptr(), self.att_Mx.data_ptr(), self.att_Lx.data_ptr(),
                        self.att_y.data_ptr() + self.att_D * 2, 2 * self.att_D, self.att_qkv_stride,
                        self.att_out.data_ptr(), self.att_hkv, self.max_len, T, float(sa.scaling), cs)
                if hasattr(sa.o_proj, '_f2bp2_stack'):
                    from stcquant import f2bp_bitplane as _fb
                    if T >= 2:
                        _fb.dense2_bf16mma_multi(
                            self.att_out[:T], sa.o_proj._f2bp2_stack, sa.o_proj._f2bp2_shape,
                            self.v_hs, T, splitk=4, stream=st, scratch_id=0)
                    else:
                        _fb.dense2_multi_bf16(
                            self.att_out[:T], sa.o_proj._f2bp2_stack, sa.o_proj._f2bp2_shape,
                            self.v_hs, T, stream=st, scratch_id=0)
                elif self.use_int6r_dense and hasattr(sa.o_proj, '_int6r'):
                    lo4, hi2, ws = sa.o_proj._int6r
                    k_o = self.att_hq * self.att_D
                    tc6.launch_rht128_quant_x_s8(
                        self.att_out.data_ptr(), self.x6_q8.data_ptr(), self.x6_s.data_ptr(), T, k_o, cs)
                    tc6.launch_dense_int6r_s8mma(
                        lo4.data_ptr(), hi2.data_ptr(), ws.data_ptr(),
                        self.x6_q8.data_ptr(), self.x6_s.data_ptr(),
                        self.v_hs.data_ptr(), k_o, self.Hd, T, 4, cs)
                else:
                    tc.launch_dense_int8_bf16mma(
                        sa.o_proj._q8.data_ptr(), sa.o_proj._s8.data_ptr(),
                        self.att_out.data_ptr(), self.v_hs.data_ptr(),
                        self.att_hq * self.att_D, self.Hd, T, 4, cs)

            # --- 3. Fused post-attn hc_inject + mlp hc_norm ---
            mhc = layer.mlp_hyper_connection
            nw_m = mhc.hc_norm.weight
            next_s = self.v_stream_b[:T]
            stc.launch_hc_inject_norm_multi(
                cur_s.data_ptr(), self.v_hs.data_ptr(), self.v_inj_attn.data_ptr(),
                nw_m.data_ptr(), int(nw_m.dtype == torch.float32), float(mhc.hc_norm.eps),
                next_s.data_ptr(), self.v_hn.data_ptr(), self.Hd, self.G, T, cs)

            # --- 4. MLP hyper-connection (pre-normed) ---
            qd2, sd2, qu2, su2, qi2, si2 = _extract_hyper_q8(mhc)
            htc.launch_hyper_tc_prep_splitk(
                self.v_hn.data_ptr(), qd2.data_ptr(), sd2.data_ptr(), qi2.data_ptr(), si2.data_ptr(),
                self.v_m.data_ptr(), self.v_inj_mlp.data_ptr(),
                self.hc_scratch.data_ptr(), self.hc_counters.data_ptr(),
                self.H, self.R, self.G, T, self.hc_sk, 1.0 / self.G, cs)
            htc.launch_hyper_tc_up_mixed_multi(
                self.v_m.data_ptr(), qu2.data_ptr(), su2.data_ptr(), self.v_hn.data_ptr(),
                self.v_mixed.data_ptr(), self.R, self.Hd, self.G, T, 1.0 / self.G, cs)

            # --- 5. MoE block (2-stream fork/join: shared_expert || router + routed bitplane) ---
            mlp = layer.mlp
            se = mlp.shared_expert
            if hasattr(se.down_proj, '_f2bp2_stack'):
                from stcquant import f2bp_bitplane as _fb
                if not hasattr(mlp, '_se_f2bp2_gu'):
                    mlp._se_f2bp2_gu, mlp._se_f2bp2_gu_shape = _fb.stack_f2bp2([se.gate_proj, se.up_proj])
                # Single fused RHT + gate dot for BOTH shared & routed experts!
                if T >= 2:
                    xrot_m, XP_m, XS_m, Xsc_m = _fb.rht_dual_gate_multi(
                        self.v_mixed[:T], mlp.shared_expert_gate.weight, self.moe_sh_gate[:T],
                        T, self.Hd, stream=st, scratch_id=0)
                    self.moe_ev_fork[li].record(st)
                    self.moe_stream.wait_event(self.moe_ev_fork[li])
                    _fb.dense2_bf16mma_from_xrot(
                        xrot_m, mlp._se_f2bp2_gu, mlp._se_f2bp2_gu_shape,
                        self.moe_sh_gu, T, splitk=4, stream=self.moe_stream)
                    _fb.dense2_silu_bf16mma_multi(
                        self.moe_sh_gu[:T], se.down_proj._f2bp2_stack, se.down_proj._f2bp2_shape,
                        self.moe_sh_y, T, splitk=1, stream=self.moe_stream, scratch_id=1)
                    self.moe_ev_join[li].record(self.moe_stream)
                else:
                    XP_m, XS_m, Xsc_m = _fb.rht_quant_bf16_gate_multi(
                        self.v_mixed[:T], mlp.shared_expert_gate.weight, self.moe_sh_gate[:T],
                        T, self.Hd, stream=st, scratch_id=0)
                    self.moe_ev_fork[li].record(st)
                    self.moe_stream.wait_event(self.moe_ev_fork[li])
                    _fb.dense2_multi_from_planes(
                        XP_m, XS_m, Xsc_m, mlp._se_f2bp2_gu, mlp._se_f2bp2_gu_shape,
                        self.moe_sh_gu, T, stream=self.moe_stream)
                    _fb.dense2_silu_multi_bf16(
                        self.moe_sh_gu[:T], se.down_proj._f2bp2_stack, se.down_proj._f2bp2_shape,
                        self.moe_sh_y, T, stream=self.moe_stream, scratch_id=1)
                    self.moe_ev_join[li].record(self.moe_stream)

                _st.LIBROUT.launch_qwen_router_top8(
                    self.v_mixed.data_ptr(), mlp.gate.weight.data_ptr(),
                    self.moe_router_logits.data_ptr(), self.moe_w.data_ptr(),
                    self.moe_idx.data_ptr(), T, self.Hd, 256, int(mlp.gate.norm_topk_prob), cs)
                Y_routed = mlp.experts.forward_raw.from_planes(
                    mlp.experts, XP_m, XS_m, Xsc_m, self.moe_idx[:T], self.moe_w[:T])
                st.wait_event(self.moe_ev_join[li])
            else:
                if not hasattr(mlp, '_se_qgu_mt'):
                    mlp._se_qgu_mt = torch.cat([se.gate_proj._q8, se.up_proj._q8]).contiguous()
                    mlp._se_sgu_mt = torch.cat([se.gate_proj._s8, se.up_proj._s8]).contiguous()

                self.moe_ev_fork[li].record(st)
                self.moe_stream.wait_event(self.moe_ev_fork[li])
                stc.launch_shared_expert_tc_multi(
                    mlp._se_qgu_mt.data_ptr(), mlp._se_sgu_mt.data_ptr(),
                    mlp.shared_expert_gate.weight.data_ptr(),
                    se.down_proj._q8.data_ptr(), se.down_proj._s8.data_ptr(),
                    self.v_mixed.data_ptr(), self.moe_sh_P.data_ptr(),
                    self.moe_sh_gate.data_ptr(), self.moe_sh_y.data_ptr(),
                    self.Hd, 512, self.Hd, T, ms)
                self.moe_ev_join[li].record(self.moe_stream)

                _st.LIBROUT.launch_qwen_router_top8(
                    self.v_mixed.data_ptr(), mlp.gate.weight.data_ptr(),
                    self.moe_router_logits.data_ptr(), self.moe_w.data_ptr(),
                    self.moe_idx.data_ptr(), T, self.Hd, 256, int(mlp.gate.norm_topk_prob), cs)
                Y_routed = mlp.experts.forward_raw(self.v_mixed[:T], self.moe_idx[:T], self.moe_w[:T])
                st.wait_event(self.moe_ev_join[li])

            # Fused MoE epilogue (handles T >= 1 bit-identically)
            _st.LIBME.launch_fuse2_moe_epilogue(
                Y_routed.data_ptr(), self.moe_w.data_ptr(), self.moe_sh_gate.data_ptr(),
                self.moe_sh_y.data_ptr(), next_s.data_ptr(), self.v_inj_mlp.data_ptr(),
                cur_s.data_ptr(), T, 8, self.Hd, self.G, cs)

        # Save trunk pre-mixer streams for MTP drafter
        self.v_S_tap[:T].copy_(cur_s)

        # Copy GDN cur slabs -> prev slabs (1.8 MB total -> ~2 us) for next cycle's deferred commit
        self.gdn_K_prev.copy_(self.gdn_K_cur)
        self.gdn_V_prev.copy_(self.gdn_V_cur)
        self.gdn_G_prev.copy_(self.gdn_G_cur)
        self.gdn_B_prev.copy_(self.gdn_B_cur)

        # Final mixer (1 call) + exact full int8 permuted lm_head via BF16 TC
        mx = self.lm.hyper_connection_mixer
        qd_f, sd_f, qu_f, su_f, _, _ = _extract_hyper_q8(mx)
        nw_f = mx.hc_norm.weight
        htc.launch_hyper_tc_norm_multi(
            cur_s.data_ptr(), nw_f.data_ptr(), int(nw_f.dtype == torch.float32),
            float(mx.hc_norm.eps), self.v_hn.data_ptr(), self.Hd, self.G, T, cs)
        # Final mixer has no inject (G_inj = 0 -> pass qd_f as dummy WI with G=0? Use R rows only!)
        htc.launch_hyper_tc_prep_splitk(
            self.v_hn.data_ptr(), qd_f.data_ptr(), sd_f.data_ptr(), qd_f.data_ptr(), sd_f.data_ptr(),
            self.v_m.data_ptr(), self.v_inj_attn.data_ptr(),
            self.hc_scratch.data_ptr(), self.hc_counters.data_ptr(),
            self.H, self.R, 0, T, self.hc_sk, 1.0 / self.G, cs)
        htc.launch_hyper_tc_up_mixed_multi(
            self.v_m.data_ptr(), qu_f.data_ptr(), su_f.data_ptr(), self.v_hn.data_ptr(),
            self.v_final_h.data_ptr(), self.R, self.Hd, self.G, T, 1.0 / self.G, cs)

        if self.use_int6r_dense and hasattr(self, 'lm_int6r'):
            lo4, hi2, ws = self.lm_int6r
            tc6.launch_rht128_quant_x_s8(
                self.v_final_h.data_ptr(), self.x6_q8.data_ptr(), self.x6_s.data_ptr(), T, self.Hd, cs)
            tc6.launch_dense_int6r_s8mma(
                lo4.data_ptr(), hi2.data_ptr(), ws.data_ptr(),
                self.x6_q8.data_ptr(), self.x6_s.data_ptr(),
                self.v_logits_perm.data_ptr(), self.Hd, self.V, T, 4, cs)
        else:
            tc.launch_dense_int8_bf16mma(
                self.lm_q8p.data_ptr(), self.lm_s8p.data_ptr(), self.v_final_h.data_ptr(),
                self.v_logits_perm.data_ptr(), self.Hd, self.V, T, 4, cs)
        perm_arg = self.v_logits_perm[:T].argmax(dim=-1)
        self.v_pred_toks[:T].copy_(self.lm_perm.index_select(0, perm_arg).long())

    def _draft_step_body(self):
        """Single MTP draft step (CUDA-graph captured): reads mtp_in_S, mtp_in_tok, mtp_pos;
        writes mtp_out_S, mtp_out_tok, mtp_out_pmax and updates mtp_K/mtp_V at mtp_pos."""
        cs = torch.cuda.current_stream().cuda_stream
        libs = self.libs
        av, cp = libs['av'], libs['cp']

        # 1. Combine pre-mixer streams + token embedding (grouped RMSNorm per stream)
        Sf = self.mtp_in_S.float().view(self.G, self.Hd)
        Sn = (Sf * torch.rsqrt(Sf.pow(2).mean(dim=-1, keepdim=True) + self.mtp_eps) * self.mtp_w_h).to(torch.bfloat16)
        # fc_hidden on 4 streams via dense_int8_bf16mma (T=4!)
        h_proj = torch.empty((self.G, self.Hd), dtype=torch.bfloat16, device=self.device)
        libs['tc'].launch_dense_int8_bf16mma(
            self.mtp.fc_hidden._q8.data_ptr(), self.mtp.fc_hidden._s8.data_ptr(),
            Sn.data_ptr(), h_proj.data_ptr(), self.Hd, self.Hd, self.G, 4, cs)
        emb = self.lm.embed_tokens(self.mtp_in_tok)[0].float()
        en = (emb * torch.rsqrt(emb.pow(2).mean() + self.mtp_eps) * self.mtp_w_e).to(torch.bfloat16)
        e_proj = dense_int8_gemv(self.mtp.fc_embedding._q8, self.mtp.fc_embedding._s8, en)
        x = (h_proj.float() + e_proj.float().unsqueeze(0)).to(torch.bfloat16).view(1, 1, self.H)

        # 2. MTP single decoder layer (attention + MoE)
        blk = self.mtp.layers[0]
        mixed, hyper_in, w_att = blk.attn_hyper_connection(x)
        sa = blk.self_attn
        y_qkv = dense_int8_gemv(sa._qkv_q, sa._qkv_s, mixed.reshape(-1))
        mtp_rpos = self.mtp_pos + self.v_rope_delta
        cos_t = self.cos_table.index_select(0, mtp_rpos)
        sin_t = self.sin_table.index_select(0, mtp_rpos)
        q_out = torch.empty((1, self.att_hq, self.att_D), dtype=torch.bfloat16, device=self.device)
        av.launch_attn_pre_ring(
            y_qkv.data_ptr(), sa.q_norm.weight.data_ptr(), sa.k_norm.weight.data_ptr(),
            int(sa.q_norm.weight.dtype == torch.float32),
            int(sa.k_norm.weight.dtype == torch.float32),
            float(sa.q_norm.eps), float(sa.k_norm.eps),
            cos_t.data_ptr(), sin_t.data_ptr(), self.rot_dim,
            self.mtp_K.data_ptr(), self.mtp_V.data_ptr(), self.mtp_pos.data_ptr(), q_out.data_ptr(),
            self.att_hq, self.att_hkv, self.mtp_cap, self.att_D, self.rot_dim, 1, 0,
            self.mtp_sink, self.mtp_ring_mask, cs)
        att_o = torch.empty((1, self.att_hq * self.att_D), dtype=torch.bfloat16, device=self.device)
        av.launch_attn_verify_t1_ring(
            q_out.data_ptr(), self.mtp_K.data_ptr(), self.mtp_V.data_ptr(), self.mtp_pos.data_ptr(),
            self.mtp_Om.data_ptr(), self.mtp_Mx.data_ptr(), self.mtp_Lx.data_ptr(),
            y_qkv.data_ptr() + self.att_D * 2, 2 * self.att_D, self.att_qkv_stride,
            att_o.data_ptr(), self.att_hkv, self.mtp_cap, float(sa.scaling),
            self.mtp_sink, self.mtp_recent, self.mtp_sink, self.mtp_ring_mask, cs)
        att_hs = dense_int8_gemv(sa.o_proj._q8, sa.o_proj._s8, att_o.reshape(-1))

        # Inject + MLP hyper + MoE epilogue
        x_post = torch.empty_like(x)
        _st.LIBH.launch_hc_inject(hyper_in.data_ptr(), att_hs.data_ptr(), w_att.data_ptr(),
                                  x_post.data_ptr(), self.Hd, self.G, cs)
        mixed2, hyper_in2, w_mlp = blk.mlp_hyper_connection(x_post)
        out_streams = blk.mlp._epilogue(mixed2, hyper_in2, w_mlp)
        self.mtp_out_S.copy_(out_streams.view(1, self.H))

        # 3. MTP final mixer -> collapsed (Hd,)
        mx = self.mtp.hyper_connection_mixer
        collapsed = mx(out_streams).reshape(-1).contiguous()

        # 4. Cell-probed lm_head (0.081 ms, 5.5% rows read) -> draft token + local_pmax
        if self.draft_use_cells:
            c_sc = dense_int8_gemv(self.lm_cq, self.lm_cs, collapsed)
            cp.launch_lmhead_cell_select(
                c_sc.data_ptr(), self.mtp_sel.data_ptr(), c_sc.numel(), self.draft_P, cs)
            cp.launch_lmhead_probe_compact(
                self.lm_q8p.data_ptr(), self.lm_s8p.data_ptr(), collapsed.data_ptr(),
                self.mtp_sel.data_ptr(), self.lm_off.data_ptr(), self.lm_perm.data_ptr(),
                self.mtp_logits_compact.data_ptr(), self.mtp_probe_max.data_ptr(),
                self.mtp_probe_tok.data_ptr(), self.Hd, self.draft_P, self.draft_cap, cs)
            cp.launch_lmhead_probe_global_max(
                self.mtp_probe_max.data_ptr(), self.mtp_probe_tok.data_ptr(),
                self.mtp_probe_gmax.data_ptr(), self.mtp_out_tok.data_ptr(), self.draft_P, cs)
            cp.launch_lmhead_probe_sum(
                self.mtp_logits_compact.data_ptr(), self.mtp_sel.data_ptr(),
                self.lm_off.data_ptr(), self.mtp_probe_gmax.data_ptr(),
                self.mtp_probe_sum.data_ptr(), self.draft_P, self.draft_cap, cs)
            cp.launch_lmhead_probe_finalize(
                self.mtp_probe_sum.data_ptr(), self.mtp_out_pmax.data_ptr(), self.draft_P, cs)
        else:
            lg_p = dense_int8_gemv(self.lm_q8p, self.lm_s8p, collapsed).float()
            tmax = lg_p.max(dim=0)
            lse = torch.logsumexp(lg_p, dim=0)
            self.mtp_out_tok.copy_(self.lm_perm.index_select(0, tmax.indices.view(1)).long())
            self.mtp_out_pmax[0] = torch.exp(tmax.values - lse)

        # Self-feed the draft state and advance the position inside the captured
        # graph so runs of drafts need no host round trip between replays.
        idx = self.mtp_step.remainder(self.max_k)
        self.mtp_tok_hist.index_copy_(0, idx, self.mtp_out_tok)
        self.mtp_pmax_hist.index_copy_(0, idx, self.mtp_out_pmax)
        self.mtp_stat[0:1].copy_(self.mtp_out_tok)
        self.mtp_stat[1:2].copy_(self.mtp_out_pmax)
        self.mtp_step.add_(1)
        self.mtp_pos.add_(1)
        self.mtp_in_S.copy_(self.mtp_out_S)
        self.mtp_in_tok.copy_(self.mtp_out_tok)

    def _bind_qsa_cache_buffers(self):
        # Indexers write directly into INT8 (qsa_k_comp_q8, qsa_k_comp_s) via _qsa_i8_store;
        # no BF16 compressed_states["indexer"] buffer is allocated.
        return

    def _sync_qsa_tail_from_cache(self, P: int):
        if not self.use_f2bp_kv:
            return
        self.f2bp_kv.sealed_len.fill_(P)
        rem = P % 4
        self.qsa_tail_len = rem
        if rem > 0:
            for ai, li in enumerate(self.attn_layer_ids):
                tail = self.cache.layers[li].compression_tails.get("indexer")
                if tail is not None:
                    self.qsa_tail_k[ai, :rem].copy_(tail[0, :rem, :128])
                    if ai == 0:
                        self.qsa_tail_cos[:rem].copy_(tail[0, :rem, 128 : 128 + self.rot_dim])
                        self.qsa_tail_sin[:rem].copy_(tail[0, :rem, 128 + self.rot_dim : 128 + 2 * self.rot_dim])

    @torch.no_grad()
    def _commit_qsa_and_seal(self, pos: int, r_acc: int):
        """Commit accepted QSA indexer keys into K_comp (every 4 tokens) and seal F2BP-KV hot ring (every 512 tokens)."""
        if not self.use_f2bp_kv:
            return
        for step in range(r_acc):
            p_cur = pos + step
            slot = self.qsa_tail_len
            self.qsa_tail_k[:, slot].copy_(self.qsa_k_raw[:, step])
            rpos = max(0, min(self.max_len - 1, p_cur + int(self.v_rope_delta.item())))
            self.qsa_tail_cos[slot].copy_(self.cos_table[rpos])
            self.qsa_tail_sin[slot].copy_(self.sin_table[rpos])
            self.qsa_tail_len += 1
            if self.qsa_tail_len == 4:
                g_idx = p_cur // 4
                cos0 = self.qsa_tail_cos[0:1]  # (1, 64)
                sin0 = self.qsa_tail_sin[0:1]
                for ai, li in enumerate(self.attn_layer_ids):
                    idx_mod = self.lm.layers[li].self_attn.indexer
                    km = self.qsa_tail_k[ai].float().mean(dim=0, keepdim=True).to(torch.bfloat16)  # (1, 128)
                    kn = idx_mod.k_layernorm(km).unsqueeze(1)  # (1, 1, 128)
                    kr = mq.apply_rotary_pos_emb(kn, cos=cos0, sin=sin0, unsqueeze_dim=1)[0, 0].float()
                    amax = kr.abs().amax().clamp_min(1e-12)
                    sc = (amax / 127.0).to(torch.float16)
                    q8 = torch.round(kr / sc.float()).clamp(-127, 127).to(torch.int8)
                    self.qsa_k_comp_q8[ai][g_idx].copy_(q8)
                    self.qsa_k_comp_s[ai][g_idx].copy_(sc)
                self.qsa_tail_len = 0
        new_pos = pos + r_acc
        sealed = int(self.f2bp_kv.sealed_len.item())
        if new_pos - sealed >= 512:
            self.f2bp_kv.seal_hot_range(sealed, sealed + 512)

    def _reset_cache_inplace(self):
        """Zero all mutable state tensors inside self.cache in-place so captured CUDA graphs stay valid."""
        from .session import _cache_tensors
        if hasattr(self.cache, 'reset'):
            self.cache.reset()
        for t in _cache_tensors(self.cache):
            t.zero_()
        if self.use_f2bp_kv:
            self.f2bp_kv.reset()
            self.qsa_tail_len = 0
        self.mtp_K.zero_()
        self.mtp_V.zero_()
        self._cached_ids = []
        self._prefix_ckpts = {}

    def _snapshot_recurrent(self, S_prev: torch.Tensor):
        """Snapshot only small recurrent / metadata tensors to CPU (~60 MB; KV arrays stay in-place on GPU)."""
        layers_snap = []
        for lyr in self.cache.layers:
            if hasattr(lyr, 'recurrent_states'):
                # LinearAttentionLayer (GDN + PLE)
                conv_s = {k: v.detach().cpu().clone() for k, v in lyr.conv_states.items() if v is not None}
                rec_s = {k: v.detach().cpu().clone() for k, v in lyr.recurrent_states.items() if v is not None}
                cl = lyr.cumulative_length_linear.detach().cpu().clone() if torch.is_tensor(lyr.cumulative_length_linear) else lyr.cumulative_length_linear
                layers_snap.append(('lin', conv_s, rec_s, cl, dict(lyr.has_previous_state)))
            else:
                # StaticCompressedLayer (Attention)
                cl = lyr.cumulative_length.detach().cpu().clone() if torch.is_tensor(lyr.cumulative_length) else lyr.cumulative_length
                tails = {k: v.detach().cpu().clone() for k, v in getattr(lyr, 'compression_tails', {}).items() if v is not None}
                layers_snap.append(('attn', cl, tails))
        return {
            'layers': layers_snap,
            'S_prev': S_prev.detach().cpu().clone(),
            'sealed_len': int(self.f2bp_kv.sealed_len.item()) if self.use_f2bp_kv else 0,
            'mtp_K': self.mtp_K.detach().cpu().clone(),
            'mtp_V': self.mtp_V.detach().cpu().clone(),
        }

    def _restore_recurrent(self, snap):
        """Restore small recurrent / metadata tensors in-place from CPU snapshot (~3 ms)."""
        for lyr, item in zip(self.cache.layers, snap['layers']):
            if item[0] == 'lin':
                _, conv_s, rec_s, cl, hps = item
                for k, v in conv_s.items():
                    if lyr.conv_states.get(k) is not None: lyr.conv_states[k].copy_(v, non_blocking=True)
                for k, v in rec_s.items():
                    if lyr.recurrent_states.get(k) is not None: lyr.recurrent_states[k].copy_(v, non_blocking=True)
                if torch.is_tensor(lyr.cumulative_length_linear):
                    lyr.cumulative_length_linear.copy_(cl, non_blocking=True)
                else:
                    lyr.cumulative_length_linear = cl
                lyr.has_previous_state.clear()
                lyr.has_previous_state.update(hps)
            else:
                _, cl, tails = item
                if torch.is_tensor(lyr.cumulative_length):
                    lyr.cumulative_length.copy_(cl, non_blocking=True)
                else:
                    lyr.cumulative_length = cl
                for k, v in tails.items():
                    if lyr.compression_tails.get(k) is not None:
                        lyr.compression_tails[k].copy_(v, non_blocking=True)
                if hasattr(lyr, 'compression_history'):
                    lyr.compression_history.clear()
        if self.use_f2bp_kv and 'sealed_len' in snap:
            self.f2bp_kv.sealed_len.fill_(snap['sealed_len'])
        if 'mtp_K' in snap:
            self.mtp_K.copy_(snap['mtp_K'], non_blocking=True)
            self.mtp_V.copy_(snap['mtp_V'], non_blocking=True)
        torch.cuda.synchronize()
        return snap['S_prev'].to(self.device)

    @torch.no_grad()
    def prefill_and_capture(self, prompt_ids=None, image_inputs=None, prefill_chunk=512,
                            skip_restore=False, prefix_hint=None):
        """Prefill trunk + MTP on text prompt_ids or multimodal image_inputs with exact
        multi-turn KV + GDN prefix caching. Captures CUDA graphs once on first call."""
        if image_inputs is not None:
            inputs = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in image_inputs.items()}
            ids = inputs['input_ids'][0].to(self.device, dtype=torch.long)
            ids_list = ids.tolist()
        else:
            assert prompt_ids is not None, "Either prompt_ids or image_inputs must be provided"
            ids = prompt_ids.to(self.device, dtype=torch.long)
            ids_list = prompt_ids.tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
            inputs = {'input_ids': ids.unsqueeze(0)}
        P = int(ids.numel())
        assert P + 16 <= self.max_len, f"Prompt {P} too long for max_len={self.max_len}"
        if hasattr(self.model.model, 'rope_deltas'):
            self.model.model.rope_deltas = None

        need_capture = (self.cache is None or self.draft_graph is None or len(self.verify_graphs) < self.max_T)
        start_pos = 0
        S_prev_ckpt = None

        if self.cache is None:
            self.cache = _make_static_cache(self.model, self.device, self.max_len)
            self._bind_qsa_cache_buffers()
        elif image_inputs is None and not need_capture and self._prefix_ckpts and self._cached_ids:
            # Find longest common prefix with cached KV slots
            lcp = 0
            lim = min(len(self._cached_ids), P - 1)
            for a, b in zip(self._cached_ids[:lim], ids_list[:lim]):
                if a != b:
                    break
                lcp += 1
            valid_ckpts = [pos for pos in self._prefix_ckpts.keys() if 0 < pos <= lcp]
            if valid_ckpts:
                start_pos = max(valid_ckpts)
                S_prev_ckpt = self._restore_recurrent(self._prefix_ckpts[start_pos])
                # Prune any checkpoints strictly beyond lcp (stale branch)
                self._prefix_ckpts = {k: v for k, v in self._prefix_ckpts.items() if k <= lcp}
            else:
                self._reset_cache_inplace()
        else:
            self._reset_cache_inplace()

        # Capture pre-mixer streams S, multimodal inputs_embeds, and exact M-RoPE cos/sin
        cap = {}

        def _tap_S(mod, inp):
            cap['S'] = inp[0].detach()

        def _tap_emb(mod, args, kwargs):
            ie = kwargs.get('inputs_embeds')
            if ie is not None:
                cap['emb'] = ie.detach()

        def _tap_rot(mod, inp, out):
            cap['cos'] = out[0].detach()
            cap['sin'] = out[1].detach()

        hk_S = self.lm.hyper_connection_mixer.register_forward_pre_hook(_tap_S)
        hk_e = self.lm.register_forward_pre_hook(_tap_emb, with_kwargs=True)
        hk_r = self.lm.rotary_emb.register_forward_hook(_tap_rot)
        _st.QSA_FAST['enabled'] = False
        S_last = None
        first_tok = 0
        self.last_prefix_hit = start_pos

        # Build chunk boundaries so we hit exact checkpoint positions (prefix_hint and P - 16)
        ckpt_targets = set()
        if image_inputs is None and not skip_restore:
            if prefix_hint is not None and start_pos < prefix_hint < P:
                ckpt_targets.add(int(prefix_hint))
            if P > 64 and start_pos < P - 16:
                ckpt_targets.add(P - 16)

        try:
            if image_inputs is None and (P - start_pos > prefill_chunk or start_pos > 0 or ckpt_targets):
                # Update MTP KV slot (start_pos - 1) if resuming from a checkpoint
                if start_pos > 0 and S_prev_ckpt is not None:
                    next_e0 = self.lm.embed_tokens(ids[start_pos : start_pos + 1])
                    self._prefill_mtp_kv(
                        S_prev_ckpt, next_e0,
                        self.cos_table[start_pos - 1 : start_pos],
                        self.sin_table[start_pos - 1 : start_pos],
                        offset=start_pos - 1,
                    )
                c0 = start_pos
                while c0 < P:
                    c1 = min(P, c0 + prefill_chunk)
                    # Stop at any checkpoint boundary inside (c0, c1)
                    for ct in sorted(ckpt_targets):
                        if c0 < ct < c1:
                            c1 = ct
                            break
                    cap.clear()
                    c_ids = ids[c0:c1]
                    out = self.model(
                        input_ids=c_ids.unsqueeze(0),
                        cache=self.cache,
                        cache_position=torch.arange(c0, c1, device=self.device),
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    S_chunk = cap['S'][0]  # (c1 - c0, H)
                    mtp_end = min(c1, P - 1)
                    if mtp_end > c0:
                        n_mtp = mtp_end - c0
                        next_emb = self.lm.embed_tokens(ids[c0 + 1 : mtp_end + 1])
                        self._prefill_mtp_kv(
                            S_chunk[:n_mtp], next_emb,
                            self.cos_table[c0:mtp_end], self.sin_table[c0:mtp_end],
                            offset=c0,
                        )
                    if c1 in ckpt_targets:
                        if self.use_f2bp_kv: self.f2bp_kv.sealed_len.fill_(c1)
                        self._prefix_ckpts[c1] = self._snapshot_recurrent(S_chunk[-1:])
                    if c1 == P:
                        S_last = S_chunk[-1:].clone()
                        first_tok = int(out.logits[0, -1].argmax().item())
                    del S_chunk, out
                    c0 = c1
            else:
                out = self.model(**inputs, cache=self.cache,
                                 cache_position=torch.arange(P, device=self.device),
                                 use_cache=True, logits_to_keep=1)
                S_all = cap['S'][0]  # (P, 8192) bf16
                emb_all = cap['emb'][0] if 'emb' in cap else self.lm.embed_tokens(ids)
                cos_all = cap['cos'][0] if 'cos' in cap else self.cos_table[:P]
                sin_all = cap['sin'][0] if 'sin' in cap else self.sin_table[:P]
                first_tok = int(out.logits[0, -1].argmax().item())
                S_last = S_all[P - 1:P].clone()
                if P >= 2:
                    self._prefill_mtp_kv(S_all[:P - 1], emb_all[1:P], cos_all[:P - 1], sin_all[:P - 1], offset=0)
                del S_all, emb_all, out
        finally:
            hk_S.remove()
            hk_e.remove()
            hk_r.remove()
            _st.QSA_FAST['enabled'] = True

        # Record M-RoPE position delta (0 for text-only, <=0 for image/video prompts)
        rd = getattr(self.model.model, 'rope_deltas', None)
        delta_val = int(rd.reshape(-1)[0].item()) if rd is not None else 0
        self.v_rope_delta.fill_(delta_val)
        self._sync_qsa_tail_from_cache(P)

        if not need_capture:
            if image_inputs is None and not skip_restore:
                self._cached_ids = ids_list
                self._prefix_ckpts[P] = self._snapshot_recurrent(S_last)
                # Keep at most 6 checkpoints (smallest/system + 5 largest)
                if len(self._prefix_ckpts) > 6:
                    keys = sorted(self._prefix_ckpts.keys())
                    keep = {keys[0]} | set(keys[-5:])
                    self._prefix_ckpts = {k: self._prefix_ckpts[k] for k in keep}
            self.v_r_prev.fill_(0)
            return first_tok, S_last, P

        # First-time graph capture (if skip_restore=True at boot warmup, avoid 5.5 GiB KV clone!)
        from .session import _cache_tensors
        saved = None if skip_restore else [(t, t.clone()) for t in _cache_tensors(self.cache)]
        saved_mtp = None if skip_restore else (self.mtp_K.clone(), self.mtp_V.clone())
        try:
            self.v_ids.fill_(first_tok)
            self.v_pos.fill_(P)
            self.v_r_prev.fill_(0)
            self.mtp_in_S.copy_(S_last)
            self.mtp_in_tok.fill_(first_tok)
            self.mtp_pos.fill_(P - 1)

            # Capture MTP draft graph
            self.mtp_step.zero_()
            for _ in range(3):
                self._draft_step_body()
            torch.cuda.synchronize()
            self.draft_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.draft_graph):
                self._draft_step_body()
            torch.cuda.synchronize()

            # Capture target verify graphs for T = 1..max_T
            self.verify_graphs = {}
            for T in range(1, self.max_T + 1):
                for _ in range(2):
                    self._verify_body(T)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._verify_body(T)
                torch.cuda.synchronize()
                self.verify_graphs[T] = g

            # Time draft and verify graphs cleanly (for exact Dinkelbach cost table!)
            def _reset_draft():
                self.mtp_pos.fill_(P - 1)
                self.mtp_step.zero_()
            self.t_draft_ms = self._time_graph(self.draft_graph, reps=15, reset=_reset_draft)
            self.t_verify_ms = {T: self._time_graph(self.verify_graphs[T], reps=8)
                                for T in range(1, self.max_T + 1)}
        finally:
            torch.cuda.synchronize()
            if skip_restore:
                self._reset_cache_inplace()
            else:
                for t, c in saved:
                    t.copy_(c)
                self.mtp_K.copy_(saved_mtp[0])
                self.mtp_V.copy_(saved_mtp[1])
                del saved, saved_mtp
            self.v_r_prev.fill_(0)
            torch.cuda.synchronize()

        return first_tok, S_last, P

    def _time_graph(self, graph, reps=6, trials=5, reset=None):
        ms = []
        for _ in range(trials):
            if reset is not None:
                reset()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(reps):
                graph.replay()
            e.record()
            torch.cuda.synchronize()
            ms.append(s.elapsed_time(e) / reps)
        ms.sort()
        return ms[len(ms) // 2]

    @torch.no_grad()
    def _prefill_mtp_kv(self, S_ctx, next_embeds, cos_ctx=None, sin_ctx=None, offset=0):
        """Populate mtp_K, mtp_V for slots offset..offset+T_ctx-1 in small chunks."""
        T_total = int(S_ctx.shape[0])
        blk = self.mtp.layers[0]
        sa = blk.self_attn
        step = 1024
        for i0 in range(0, T_total, step):
            i1 = min(T_total, i0 + step)
            T_ctx = i1 - i0
            Sf = S_ctx[i0:i1].float().view(T_ctx, self.G, self.Hd)
            Sn = (Sf * torch.rsqrt(Sf.pow(2).mean(dim=-1, keepdim=True) + self.mtp_eps) * self.mtp_w_h).to(torch.bfloat16)
            h = F.linear(Sn, self.mtp.fc_hidden.weight)
            emb = next_embeds[i0:i1].float()
            en = (emb * torch.rsqrt(emb.pow(2).mean(dim=-1, keepdim=True) + self.mtp_eps) * self.mtp_w_e).to(torch.bfloat16)
            e = F.linear(en, self.mtp.fc_embedding.weight)
            x = (h.float() + e.float().unsqueeze(1)).to(torch.bfloat16).view(1, T_ctx, self.H)
            mixed, _, _ = blk.attn_hyper_connection(x)
            k = sa.k_norm(sa.k_proj(mixed).view(1, T_ctx, self.att_hkv, self.att_D)).transpose(1, 2)
            v = sa.v_proj(mixed).view(1, T_ctx, self.att_hkv, self.att_D).transpose(1, 2)
            cos = (self.cos_table[offset + i0 : offset + i1] if cos_ctx is None else cos_ctx[i0:i1]).unsqueeze(0)
            sin = (self.sin_table[offset + i0 : offset + i1] if sin_ctx is None else sin_ctx[i0:i1]).unsqueeze(0)
            _, k_rot = mq.apply_rotary_pos_emb(k, k, cos, sin)
            p_vec = torch.arange(offset + i0, offset + i1, device=self.device, dtype=torch.long)
            phys = torch.where(
                p_vec < self.mtp_sink,
                p_vec,
                self.mtp_sink + ((p_vec - self.mtp_sink) & self.mtp_ring_mask),
            )
            self.mtp_K.index_copy_(1, phys, k_rot[0])
            self.mtp_V.index_copy_(1, phys, v[0])

    @torch.no_grad()
    def generate(self, prompt_ids=None, max_new=128, eos_ids=(), policy='dinkelbach', fixed_k=3,
                 image_inputs=None, on_tokens=None, prefix_hint=None):
        """Run exact speculative decoding after prefill_and_capture (text or multimodal vision).

        policy:
          - 'dinkelbach': exact parameter-free Dinkelbach stopping (ParetoWall.pareto_depth_exact)
                          using live measured (t_draft_ms, t_verify_ms) and online throughput lambda.
          - 'fixed': always draft `fixed_k` tokens.
        """
        first_tok, S_last, pos = self.prefill_and_capture(prompt_ids, image_inputs=image_inputs, prefix_hint=prefix_hint)
        prompt_len = pos
        gen = [first_tok]
        if on_tokens is not None:
            on_tokens([first_tok])
        if first_tok in eos_ids or max_new <= 1:
            return gen, {}

        # Marginal verify + draft step cost dc[j] = t_draft + max(0, t_verify[j+2] - t_verify[j+1])
        # (monotonized via isotonic running max so ParetoWall.marginal_net_gain_antitone holds).
        raw_dc = [self.t_draft_ms + max(0.0, self.t_verify_ms[j + 2] - self.t_verify_ms[j + 1])
                  for j in range(self.max_k)]
        dc = []
        mx_dc = 0.0
        for v in raw_dc:
            mx_dc = max(mx_dc, v)
            dc.append(mx_dc)
        # Continuous Dinkelbach shadow price lam (tok/ms) and online cell-probe calibration alpha <= 1
        # (STCQuant.ParetoWall: pareto_depth_exact, depth_unprofitable_of_cost, local_pmax_ge_global_pmax).
        lam = 1.0 / self.t_verify_ms[1]
        obs_cond_acc = 0.0
        obs_cond_psum = 0.0
        alpha = 1.0

        cur_tok = first_tok
        cur_S = S_last  # (1, H)
        r_prev = 0
        total_cycles = 0
        total_drafted = 0
        total_accepted = 0
        depth_hist = [0] * (self.max_k + 1)

        torch.cuda.synchronize()
        t_start = time.perf_counter()

        while len(gen) < max_new:
            rem = max_new - len(gen)
            k_cap = min(self.max_k, rem)

            # 1. Draft k tokens using CUDA-graphed MTP + cell-probed head
            draft_toks = []
            draft_pms = []
            self.mtp_in_S.copy_(cur_S)
            self.mtp_in_tok[0] = cur_tok
            self.mtp_pos[0] = pos - 1
            self.mtp_step.zero_()
            if policy == 'fixed':
                k_target = min(fixed_k, k_cap)
                for _ in range(k_target):
                    self.draft_graph.replay()
                draft_toks = [int(x) for x in self.mtp_tok_hist[:k_target].tolist()]
            else:
                # Continuous dual stopping: keep drafting step d iff calibrated prefix survival
                # cum_p >= lam * dc[d] (zero tuned threshold constants).
                cum_p = 1.0
                for d in range(k_cap):
                    # Exact ceiling check (depth_unprofitable_of_cost): skip if even p=1 cannot pay off
                    if cum_p < lam * dc[d]:
                        break
                    self.draft_graph.replay()
                    stat = self.mtp_stat.tolist()
                    dt = int(stat[0])
                    pm = float(stat[1])
                    draft_toks.append(dt)
                    draft_pms.append(pm)
                    cum_p *= min(1.0, alpha * pm)
                    if d + 1 < k_cap:
                        if cum_p < lam * dc[d + 1]:
                            break

            k = len(draft_toks)
            T = k + 1
            depth_hist[k] += 1
            total_drafted += k

            # 2. Target Verify T = k + 1 tokens in ONE CUDA-graph replay (exact full int8 lm_head!)
            self._v_ids_host[0, 0] = cur_tok
            for i, dt in enumerate(draft_toks):
                self._v_ids_host[0, i + 1] = dt
            self.v_ids.copy_(self._v_ids_host, non_blocking=True)
            self.v_pos[0] = pos
            self.v_r_prev[0] = r_prev
            self.verify_graphs[T].replay()

            preds = self.v_pred_toks[:T].tolist()
            # Greedy exact verification: accept longest prefix matching draft_toks
            acc = 0
            while acc < k and draft_toks[acc] == preds[acc]:
                acc += 1
            r_acc = acc + 1
            total_accepted += acc
            total_cycles += 1

            # Update online conditional calibration ratio alpha <= 1 on evaluated prefix positions
            if draft_pms:
                n_eval = min(k, acc + 1)
                obs_cond_acc += float(acc)
                obs_cond_psum += sum(draft_pms[:n_eval])
                alpha = min(1.0, (obs_cond_acc + 1.0) / (obs_cond_psum + 1.0))

            # Commit PLE layer-1 tiny conv state + QSA K_comp groups + F2BP-KV hot ring seal
            self._commit_ple_state(r_acc)
            self._commit_qsa_and_seal(pos, r_acc)

            # Emit accepted drafts + bonus/corrected target token
            emitted = draft_toks[:acc] + [preds[acc]]
            stop = False
            step_out = []
            for tok_out in emitted:
                gen.append(tok_out)
                step_out.append(tok_out)
                if tok_out in eos_ids or len(gen) >= max_new:
                    stop = True
                    break
            if on_tokens is not None and step_out:
                on_tokens(step_out)

            # Advance state for next cycle
            pos += r_acc
            r_prev = r_acc
            cur_tok = preds[acc]
            self.cur_S_buf.copy_(self.v_S_tap[acc:acc + 1])
            cur_S = self.cur_S_buf

            # Online Dinkelbach rate update: lam = E_obs / C_obs
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms > 0.0 and len(gen) > 1:
                lam = (len(gen) - 1) / elapsed_ms

            if stop:
                break

        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t_start
        n_dec = len(gen) - 1
        # Record prefix cache stats & keep cached_ids aligned
        stats = {
            'prefix_hit_tokens': getattr(self, 'last_prefix_hit', 0),
            'prompt_tokens': prompt_len,
            'rope_delta': int(self.v_rope_delta.item()),
            'policy': policy,
            'fixed_k': fixed_k if policy == 'fixed' else None,
            'draft_use_cells': self.draft_use_cells,
            'draft_P': self.draft_P if self.draft_use_cells else None,
            'decoded_tokens': n_dec,
            'elapsed_s': round(elapsed_s, 4),
            'ms_per_token': round(elapsed_s * 1000.0 / max(1, n_dec), 4),
            'tok_s': round(n_dec / max(1e-9, elapsed_s), 2),
            'cycles': total_cycles,
            'tokens_per_cycle': round(n_dec / max(1, total_cycles), 4),
            'mean_draft_depth': round(total_drafted / max(1, total_cycles), 4),
            'acceptance_rate': round(total_accepted / max(1, total_drafted), 4),
            'depth_hist': depth_hist,
            'final_dinkelbach_lam': round(lam, 4),
            'final_cal_alpha': round(alpha, 4),
            't_draft_ms': round(self.t_draft_ms, 4),
            't_verify_ms': {str(k): round(v, 4) for k, v in self.t_verify_ms.items()},
        }
        return gen, stats

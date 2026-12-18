"""Dense int8 decode patches: GEMV, cell-probed lm_head, int8 hyper, shared expert, GDN, and attention."""
import ctypes
import os
import subprocess
import types

import torch

from . import state as _st
from .state import _build_lib, _nvcc_bin
from .experts import _is_silu
from .patches_core import _qsa_prefix_mask

def quant_rows_int8(w, chunk=16384):
    """Per-row symmetric int8: q = round(w / s), s = absmax(row) / 127 in fp32."""
    N, K = w.shape
    q = torch.empty((N, K), dtype=torch.int8, device=w.device)
    s = torch.empty(N, dtype=torch.float32, device=w.device)
    for r0 in range(0, N, chunk):
        wf = w[r0:r0 + chunk].float()
        sc = wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        q[r0:r0 + chunk] = torch.round(wf / sc[:, None]).clamp(-127, 127).to(torch.int8)
        s[r0:r0 + chunk] = sc
    return q, s


def dense_int8_gemv(q, s, x):
    """bf16 (N,) = s * (q @ x) for one contiguous bf16 activation row x (K,)."""
    N, K = q.shape
    y = torch.empty((N,), dtype=torch.bfloat16, device=x.device)
    _st.LIBD.launch_dense_int8_gemv(q.data_ptr(), s.data_ptr(), x.data_ptr(), y.data_ptr(), K, N,
                                torch.cuda.current_stream().cuda_stream)
    return y


def _stack_int8(mods):
    """Concatenate the per-row int8 copies of linears sharing an input; each module's copy
    becomes a view of the stack, so memory is unchanged. Exact: rows are computed
    independently (STCQuant.DecodeFusion `stacked_gemv`)."""
    q = torch.cat([m._q8 for m in mods])
    s = torch.cat([m._s8 for m in mods])
    r = 0
    for m in mods:
        n = m._q8.shape[0]
        m._q8, m._s8 = q[r:r + n], s[r:r + n]
        r += n
    return q, s


def _spherical_kmeans(xn, K, iters, seed):
    g = torch.Generator(device=xn.device).manual_seed(seed)
    c = xn[torch.randperm(xn.shape[0], generator=g, device=xn.device)[:K]].clone()
    for _ in range(iters + 1):
        a = torch.cat([(xn[i:i + 32768] @ c.T).argmax(1) for i in range(0, xn.shape[0], 32768)])
        if _ == iters:
            return a
        sums = torch.zeros_like(c).index_add_(0, a, xn)
        n = torch.bincount(a, minlength=K)
        c = torch.where((n == 0)[:, None], c, torch.nn.functional.normalize(sums, dim=1))


def build_lmhead_cells(w, K, cap, iters=12, seed=0):
    """Spherical k-means cells over the lm_head rows. A cell above `cap` rows is
    re-clustered into sub-cells of about V/K rows (its own spherical k-means), so rows in
    oversized cells get centroids of their own. Sub-cells still above `cap` (near-duplicate
    rows) are cut into pieces of `cap` rows for kernel load balance. Returns the row
    permutation (cells contiguous), cell offsets and routing centroids (cell means of the
    raw rows). Cached under ~/.cache/stcquant."""
    path = os.path.expanduser(f'~/.cache/stcquant/lmhead_cells2_K{K}_cap{cap}_it{iters}_s{seed}.pt')
    V = w.shape[0]
    if os.path.exists(path):
        d = torch.load(path, map_location=w.device)
        if d['V'] == V:
            return d['perm'], d['off'], d['cent']
    xn = torch.nn.functional.normalize(w.float(), dim=1)
    a = _spherical_kmeans(xn, K, iters, seed)
    target = -(-V // K)
    order = []
    for k in range(K):
        rows = torch.nonzero(a == k).flatten()
        if rows.numel() == 0:
            continue
        if rows.numel() <= cap:
            order.append(rows)
            continue
        m = -(-rows.numel() // target)
        b = _spherical_kmeans(xn[rows], m, 2 * iters, seed + 1 + k)
        for j in range(m):
            sub = rows[b == j]
            for i in range(0, sub.numel(), cap):
                order.append(sub[i:i + cap])
    del xn
    sizes = [o.numel() for o in order]
    perm = torch.cat(order).to(torch.int32)
    off = torch.zeros(len(sizes) + 1, dtype=torch.int32, device=w.device)
    off[1:] = torch.tensor(sizes, device=w.device).cumsum(0)
    cent = torch.stack([w[o].float().mean(0) for o in order])
    torch.save({'V': V, 'perm': perm, 'off': off, 'cent': cent}, path)
    return perm, off, cent


def patch_lmhead_cells(model):
    """Greedy-decode lm_head that scores only the top-P Voronoi cells (lossy, no
    certificate; unprobed logits are -inf, so only the argmax is meaningful). Probed logits
    are bit-identical to the full int8 head. Requires LMHEAD_CELLS="K:P:CAP" with no
    default: K cells, P probed per token, CAP maximum rows per cell."""
    K, P, cap = (int(v) for v in _st.LMHEAD_CELLS.split(':'))
    mod = model.lm_head
    w = mod.weight.data
    V, D = w.shape
    perm, off, cent = build_lmhead_cells(w, K, cap)
    lib = _build_lib('lmhead_cell_probe')
    lib.launch_lmhead_cell_probe.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    pl = perm.long()
    mod._q8 = mod._q8[pl].contiguous()          # permuted copy replaces the original
    mod._s8 = mod._s8[pl].contiguous()
    mod._perm, mod._off = perm.contiguous(), off.contiguous()
    mod._cq, mod._cs = quant_rows_int8(cent.to(torch.bfloat16))
    mod._lib = lib
    ncell = off.numel() - 1
    if P > ncell:
        raise ValueError(f'LMHEAD_CELLS probes {P} of {ncell} cells')
    torch.cuda.empty_cache()

    def fwd(x, mod=mod, V=V, D=D, P=P):
        if x.numel() != D or x.dtype != torch.bfloat16:
            return torch.nn.functional.linear(x, mod.weight)
        x = x.contiguous()
        scores = dense_int8_gemv(mod._cq, mod._cs, x)
        sel = torch.topk(scores, P, sorted=False).indices
        y = torch.full((V,), float('-inf'), dtype=torch.bfloat16, device=x.device)
        mod._lib.launch_lmhead_cell_probe(mod._q8.data_ptr(), mod._s8.data_ptr(), x.data_ptr(),
                                          sel.data_ptr(), mod._off.data_ptr(), mod._perm.data_ptr(),
                                          y.data_ptr(), D, P, torch.cuda.current_stream().cuda_stream)
        return y.view(*x.shape[:-1], V)
    mod.forward = fwd
    rows = (off[1:] - off[:-1]).float()
    print(f"[load] lm_head cells: {ncell} cells (K={K}, cap={cap}), probe {P}; "
          f"rows per cell mean {rows.mean().item():.0f} max {int(rows.max().item())}", flush=True)


def patch_hyper_int8(model):
    """Per-row int8 hyper-connection weights for decode (down, up, inject), replacing the
    bf16 prep and up kernels of patch_hyper; prefill keeps bf16. Lossy: gated by
    benchmarks/results/dense_int8_oracle_qwen4_g0_hyper.json and _dense_hyper.json."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
    _st.LIBHS = _build_lib('Scout_hyper_proto')
    _st.LIBF3 = _build_lib('fuse3_kernels')
    _st.LIBF3.launch_fuse3_hc_inject_norm.argtypes = (
        [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 3
        + [ctypes.c_int] * 2 + [ctypes.c_void_p])
    _st.LIBHS.launch_Scout_hc_norm.argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
                                           + [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p])
    _st.LIBHS.launch_Scout_hc_prep_rows.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
                                                + [ctypes.c_float, ctypes.c_void_p])
    _st.LIBHS.launch_Scout_hc_up_mixed.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
                                               + [ctypes.c_float, ctypes.c_void_p])
    _st.LIBHTC = _build_lib('hyper_tc_multi')
    _st.LIBHTC.launch_hyper_tc_norm_multi.argtypes = (
        [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
        + [ctypes.c_int] * 3 + [ctypes.c_void_p])
    _st.LIBHTC.launch_hyper_tc_prep_splitk.argtypes = (
        [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p])
    _st.LIBHTC.launch_hyper_tc_up_mixed_multi.argtypes = (
        [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p])
    htc_sk = 16
    htc_scratch = None
    htc_counters = None
    n = nbytes = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextGatedResidual) or mod.block_inject_weight is None:
            continue
        G, Hd = int(mod.hc_count), int(mod.hidden_size)
        H = G * Hd
        R = int(mod.input_mix_weight_down.weight.shape[0])
        if H % 64 or R % 16:
            continue
        qd, sd = quant_rows_int8(mod.input_mix_weight_down.weight.data)
        qu, su = quant_rows_int8(mod.input_mix_weight_up.weight.data)
        qi, si = quant_rows_int8(mod.block_inject_weight.weight.data)
        mod._qd_mt, mod._sd_mt = qd, sd
        mod._qu_mt, mod._su_mt = qu, su
        mod._qi_mt, mod._si_mt = qi, si
        dev = qd.device
        buf_m = torch.empty(R, dtype=torch.bfloat16, device=dev)
        buf_iw = torch.empty(H, dtype=torch.bfloat16, device=dev)
        buf_inj = torch.empty(G, dtype=torch.bfloat16, device=dev)
        buf_rs = torch.empty(8, dtype=torch.float32, device=dev)
        buf_hn = torch.empty(H, dtype=torch.bfloat16, device=dev)
        n_rb = (R + G + 15) // 16
        if htc_scratch is None or htc_counters.numel() < n_rb:
            htc_scratch = torch.empty((htc_sk, n_rb * 16, 8), dtype=torch.float32, device=dev)
            htc_counters = torch.zeros(n_rb, dtype=torch.int32, device=dev)
        prev = getattr(mod, '_orig_hc_forward', mod.forward)

        def fwd(x, mod=mod, prev=prev, H=H, Hd=Hd, G=G, R=R, qd=qd, sd=sd, qu=qu, su=su, qi=qi,
                si=si, buf_m=buf_m, buf_iw=buf_iw, buf_inj=buf_inj, buf_rs=buf_rs, buf_hn=buf_hn,
                htc_scratch=htc_scratch, htc_counters=htc_counters, htc_sk=htc_sk):
            if x.numel() != H or x.dtype != torch.bfloat16:
                return prev(x)
            stream = torch.cuda.current_stream().cuda_stream
            xc = x.contiguous()
            nw = mod.hc_norm.weight
            wf32 = int(nw.dtype == torch.float32)
            if _st.FUSE['hyper_tc'] and _st.LIBHTC is not None and mod.hc_norm.group_size == Hd and G <= 4:
                _st.LIBHTC.launch_hyper_tc_norm_multi(
                    xc.data_ptr(), nw.data_ptr(), wf32, float(mod.hc_norm.eps),
                    buf_hn.data_ptr(), Hd, G, 1, stream)
                _st.LIBHTC.launch_hyper_tc_prep_splitk(
                    buf_hn.data_ptr(), qd.data_ptr(), sd.data_ptr(), qi.data_ptr(), si.data_ptr(),
                    buf_m.data_ptr(), buf_inj.data_ptr(), htc_scratch.data_ptr(),
                    htc_counters.data_ptr(), H, R, G, 1, htc_sk, 1.0 / G, stream)
                mixed = torch.empty((1, 1, Hd), dtype=torch.bfloat16, device=x.device)
                _st.LIBHTC.launch_hyper_tc_up_mixed_multi(
                    buf_m.data_ptr(), qu.data_ptr(), su.data_ptr(), buf_hn.data_ptr(),
                    mixed.data_ptr(), R, Hd, G, 1, 1.0 / G, stream)
                return mixed, x, buf_inj.view(1, 1, G)
            if _st.FUSE['hyper_split'] and _st.LIBHS is not None and mod.hc_norm.group_size == Hd and G <= 8:
                # Group norm once (HN), int8 row prep from HN, fused up and mix
                # (patches/Scout_hyper_proto.cu); bit-identical to the q8n path below.
                _st.LIBHS.launch_Scout_hc_norm(xc.data_ptr(), nw.data_ptr(), wf32, float(mod.hc_norm.eps),
                                           buf_hn.data_ptr(), buf_rs.data_ptr(), Hd, G, stream)
                _st.LIBHS.launch_Scout_hc_prep_rows(buf_hn.data_ptr(), qd.data_ptr(), sd.data_ptr(),
                                                qi.data_ptr(), si.data_ptr(), buf_m.data_ptr(),
                                                buf_inj.data_ptr(), H, R, G, 1.0 / G, stream)
                mixed = torch.empty((1, 1, Hd), dtype=torch.bfloat16, device=x.device)
                _st.LIBHS.launch_Scout_hc_up_mixed(buf_m.data_ptr(), qu.data_ptr(), su.data_ptr(),
                                               buf_hn.data_ptr(), mixed.data_ptr(), R, Hd, G, 1.0 / G,
                                               stream)
                return mixed, x, buf_inj.view(1, 1, G)
            if _st.HC_NORM_FUSED and mod.hc_norm.group_size == Hd and G <= 8:
                _st.LIBH.launch_hc_prep_q8n(xc.data_ptr(), nw.data_ptr(), wf32, float(mod.hc_norm.eps),
                                        buf_rs.data_ptr(), qd.data_ptr(), sd.data_ptr(), qi.data_ptr(),
                                        si.data_ptr(), buf_m.data_ptr(), buf_inj.data_ptr(), H, R, G,
                                        1.0 / G, stream)
            else:
                hn = mod.hc_norm(x)
                _st.LIBH.launch_hc_prep_q8(hn.data_ptr(), qd.data_ptr(), sd.data_ptr(), qi.data_ptr(),
                                       si.data_ptr(), buf_m.data_ptr(), buf_inj.data_ptr(), H, R, G,
                                       1.0 / G, stream)
            _st.LIBH.launch_hc_up_q8(buf_m.data_ptr(), qu.data_ptr(), su.data_ptr(), buf_iw.data_ptr(),
                                 R, H, stream)
            mixed = torch.empty((1, 1, Hd), dtype=torch.bfloat16, device=x.device)
            if _st.HC_NORM_FUSED and mod.hc_norm.group_size == Hd and G <= 8:
                _st.LIBH.launch_hc_mixed_n(buf_iw.data_ptr(), xc.data_ptr(), nw.data_ptr(), wf32,
                                       buf_rs.data_ptr(), mixed.data_ptr(), Hd, G, 1.0 / G, stream)
            else:
                _st.LIBH.launch_hc_mixed(buf_iw.data_ptr(), hn.data_ptr(), mixed.data_ptr(), Hd, G,
                                     1.0 / G, stream)
            return mixed, x, buf_inj.view(1, 1, G)

        def fwd_prenorm(x, mod=mod, H=H, Hd=Hd, G=G, R=R, qd=qd, sd=sd, qu=qu, su=su, qi=qi,
                        si=si, buf_m=buf_m, buf_inj=buf_inj, buf_hn=buf_hn,
                        htc_scratch=htc_scratch, htc_counters=htc_counters, htc_sk=htc_sk):
            stream = torch.cuda.current_stream().cuda_stream
            mixed = torch.empty((1, 1, Hd), dtype=torch.bfloat16, device=x.device)
            if _st.FUSE['hyper_tc'] and _st.LIBHTC is not None and G <= 4:
                _st.LIBHTC.launch_hyper_tc_prep_splitk(
                    buf_hn.data_ptr(), qd.data_ptr(), sd.data_ptr(), qi.data_ptr(), si.data_ptr(),
                    buf_m.data_ptr(), buf_inj.data_ptr(), htc_scratch.data_ptr(),
                    htc_counters.data_ptr(), H, R, G, 1, htc_sk, 1.0 / G, stream)
                _st.LIBHTC.launch_hyper_tc_up_mixed_multi(
                    buf_m.data_ptr(), qu.data_ptr(), su.data_ptr(), buf_hn.data_ptr(),
                    mixed.data_ptr(), R, Hd, G, 1, 1.0 / G, stream)
                return mixed, x, buf_inj.view(1, 1, G)
            _st.LIBHS.launch_Scout_hc_prep_rows(buf_hn.data_ptr(), qd.data_ptr(), sd.data_ptr(),
                                            qi.data_ptr(), si.data_ptr(), buf_m.data_ptr(),
                                            buf_inj.data_ptr(), H, R, G, 1.0 / G, stream)
            _st.LIBHS.launch_Scout_hc_up_mixed(buf_m.data_ptr(), qu.data_ptr(), su.data_ptr(),
                                           buf_hn.data_ptr(), mixed.data_ptr(), R, Hd, G, 1.0 / G,
                                           stream)
            return mixed, x, buf_inj.view(1, 1, G)

        mod.forward = fwd
        mod._fwd_prenorm = fwd_prenorm
        mod._prenorm_meta = (buf_hn, buf_rs, Hd, G)
        n += 1
        nbytes += qd.numel() + qu.numel() + qi.numel() + 4 * (sd.numel() + su.numel() + si.numel())
    torch.cuda.empty_cache()
    print(f"[load] int8 hyper-connection decode: {n} modules, {nbytes / 1e9:.2f} GB extra", flush=True)


def patch_shared_expert(model):
    """Shared expert plus its gate in two launches for single-token decode
    (patches/qwen_shared_expert.cu): stacked int8 gate/up GEMV with the bf16 gate row, then
    the down GEMV with silu(gate) * up formed in its prologue. Requires patch_dense_int8."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock
    src = os.path.normpath(os.path.join(_st.REPO_ROOT,
                                        'patches', 'qwen_shared_expert.cu'))
    so = os.path.expanduser('~/.cache/stcquant/libqwen_shared_expert.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([_nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    _st.LIBS = ctypes.CDLL(so)
    _st.LIBS.launch_shared_expert.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    n = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextSparseMoeBlock):
            continue
        se = mod.shared_expert
        parts = [se.gate_proj, se.up_proj]
        wg = mod.shared_expert_gate.weight
        if (all(hasattr(p, '_f2bp2_stack') for p in parts + [se.down_proj]) and _is_silu(se.act_fn)
                and wg.dtype == torch.bfloat16 and wg.shape[0] == 1 and mod.shared_expert_gate.bias is None):
            from stcquant import f2bp_bitplane as _fb
            st_gu, shp_gu = _fb.stack_f2bp2(parts)
            st_dn, shp_dn = se.down_proj._f2bp2_stack, se.down_proj._f2bp2_shape
            NI, K = shp_gu[0] // 2, shp_gu[1]
            H = shp_dn[0]
            dev = st_gu[0].device
            buf_gu = torch.empty(2 * NI, dtype=torch.bfloat16, device=dev)
            buf_gate = torch.empty((1, 1), dtype=torch.bfloat16, device=dev)
            buf_y = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
            def fused_f2bp(hs, stream=None, st_gu=st_gu, shp_gu=shp_gu, st_dn=st_dn, shp_dn=shp_dn,
                           wg=wg, K=K, buf_gu=buf_gu, buf_gate=buf_gate, buf_y=buf_y, _fb=_fb):
                x = hs.reshape(-1).contiguous()
                _fb.dense2_gemv_t1_with_gate(x, wg, st_gu, shp_gu, out=buf_gu, gate_out=buf_gate, stream=stream)
                _fb.dense2_silu_gemv_t1(buf_gu, st_dn, shp_dn, out=buf_y.view(-1), stream=stream)
                return buf_y, buf_gate
            mod._shared_fused = fused_f2bp
            n += 1
            continue
        if not (all(hasattr(p, '_q8') for p in parts + [se.down_proj]) and _is_silu(se.act_fn)
                and wg.dtype == torch.bfloat16 and wg.shape[0] == 1 and mod.shared_expert_gate.bias is None):
            continue
        qgu, sgu = _stack_int8(parts)
        mod._se_qgu_mt, mod._se_sgu_mt = qgu, sgu
        NI, K = se.gate_proj._q8.shape
        H = se.down_proj._q8.shape[0]
        if K % 256 or NI % 16:
            continue

        dev = qgu.device
        buf_gu = torch.empty(2 * NI, dtype=torch.bfloat16, device=dev)
        buf_gate = torch.empty((1, 1), dtype=torch.bfloat16, device=dev)
        buf_y = torch.empty((1, H), dtype=torch.bfloat16, device=dev)

        def fused(hs, stream=None, se=se, qgu=qgu, sgu=sgu, wg=wg, NI=NI, K=K, H=H,
                  buf_gu=buf_gu, buf_gate=buf_gate, buf_y=buf_y):
            x = hs.reshape(-1).contiguous()
            st = (stream if stream is not None else torch.cuda.current_stream()).cuda_stream
            _st.LIBS.launch_shared_expert(qgu.data_ptr(), sgu.data_ptr(), wg.data_ptr(),
                                      se.down_proj._q8.data_ptr(), se.down_proj._s8.data_ptr(),
                                      x.data_ptr(), buf_gu.data_ptr(), buf_gate.data_ptr(),
                                      buf_y.data_ptr(), K, NI, H, st)
            return buf_y, buf_gate
        mod._shared_fused = fused
        n += 1
    print(f"[load] fused shared expert decode: {n} layers", flush=True)


def patch_gdn(model):
    """Single-token decode of the gated DeltaNet layers in five launches: one stacked int8
    in-projection GEMV, one conv + gate kernel (patches/qwen_gdn_decode.cu), the fla
    recurrent kernel updating the cached state in place, the gated norm and out_proj.
    Requires patch_dense_int8. In place is valid because each program owns a disjoint
    value tile of the state (STCQuant.DecodeFusion `delta_column`)."""
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet
    src = os.path.normpath(os.path.join(_st.REPO_ROOT,
                                        'patches', 'qwen_gdn_decode.cu'))
    so = os.path.expanduser('~/.cache/stcquant/libqwen_gdn_decode.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([_nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    _st.LIBG = ctypes.CDLL(so)
    _st.LIBG.launch_gdn_conv_gate.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    _st.LIBG.launch_gdn_conv_gate_cnt.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        li = self.layer_idx
        if not (cache is not None and hidden_states.numel() == self.hidden_size
                and hidden_states.dtype == torch.bfloat16 and not cache.is_recording_past(li)
                and cache.layers[li].is_recurrent_states_initialized[0]
                and cache.layers[li].is_conv_states_initialized[0]):
            return self._ref_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        conv_state = cache.get_conv_state(li, state_idx=0)
        state = cache.layers[li].recurrent_states[0]
        layer_cache = cache.layers[li]
        cum_lin = getattr(layer_cache, 'cumulative_length_linear', None)
        fold_cnt = (_st.FUSE['gdn_count'] and cum_lin is not None and cum_lin.is_cuda
                    and cum_lin.dtype == torch.int64 and cum_lin.numel() == 1)
        if not fold_cnt:
            cache.increase_count(li, 0)
        if hasattr(self, '_gdn_f2bp2'):
            from stcquant import f2bp_bitplane as _fb
            y = _fb.dense2_gemv_t1(hidden_states.reshape(-1).contiguous(), self._gdn_f2bp2, self._gdn_f2bp2_shape)
        else:
            y = dense_int8_gemv(self._gdn_q, self._gdn_s, hidden_states.reshape(-1).contiguous())
        kd, vd, hv = self.key_dim, self.value_dim, self.num_v_heads
        C = 2 * kd + vd
        mixed = torch.empty((C,), dtype=torch.bfloat16, device=y.device)
        beta = torch.empty((1, 1, hv), dtype=torch.bfloat16, device=y.device)
        g = torch.empty((1, 1, hv), dtype=torch.float32, device=y.device)
        z = y[C:C + vd]
        if fold_cnt:
            _st.LIBG.launch_gdn_conv_gate_cnt(y.data_ptr(), conv_state.data_ptr(), self._conv_w.data_ptr(),
                                          mixed.data_ptr(), y[C + vd:].data_ptr(),
                                          y[C + vd + hv:].data_ptr(), self.A_log.data_ptr(),
                                          self.dt_bias.data_ptr(), beta.data_ptr(), g.data_ptr(),
                                          cum_lin.data_ptr(), C, hv,
                                          torch.cuda.current_stream().cuda_stream)
        else:
            _st.LIBG.launch_gdn_conv_gate(y.data_ptr(), conv_state.data_ptr(), self._conv_w.data_ptr(),
                                      mixed.data_ptr(), y[C + vd:].data_ptr(),
                                      y[C + vd + hv:].data_ptr(), self.A_log.data_ptr(),
                                      self.dt_bias.data_ptr(), beta.data_ptr(), g.data_ptr(), C, hv,
                                      torch.cuda.current_stream().cuda_stream)
        q = mixed[:kd].view(1, 1, self.num_k_heads, self.head_k_dim)
        k = mixed[kd:2 * kd].view(1, 1, self.num_k_heads, self.head_k_dim)
        v = mixed[2 * kd:].view(1, 1, hv, self.head_v_dim)
        o, _ = fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g=g, beta=beta, scale=self.head_k_dim ** -0.5, initial_state=state,
            inplace_final_state=True, use_qk_l2norm_in_kernel=True)
        o = self.norm(o.reshape(-1, self.head_v_dim), z.view(-1, self.head_v_dim))
        return self.out_proj(o.reshape(1, 1, vd))

    n = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen4MoeTextGatedDeltaNet):
            continue
        parts = [mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a]
        if mod.conv1d.kernel_size[0] != 4 or mod.conv1d.bias is not None or mod.activation != 'silu':
            continue
        if all(hasattr(p, '_f2bp2_stack') for p in parts):
            from stcquant import f2bp_bitplane as _fb
            mod._gdn_f2bp2, mod._gdn_f2bp2_shape = _fb.stack_f2bp2(parts)
        elif all(hasattr(p, '_q8') for p in parts):
            mod._gdn_q, mod._gdn_s = _stack_int8(parts)
        else:
            continue
        mod._conv_w = mod.conv1d.weight.detach().reshape(-1, 4).contiguous()
        mod._ref_forward = mod.forward
        mod.forward = types.MethodType(forward, mod)
        n += 1
    print(f"[load] fused gated DeltaNet decode: {n} layers", flush=True)


def _step_mask(attention_mask, kv_len):
    """Prefix mask as a flat bool row, computed once per decode step: every attention layer
    receives the same attention_mask object."""
    key = (id(attention_mask), kv_len)
    if _st._MASK_MEMO['key'] != key or _st._MASK_MEMO.get('ref') is not attention_mask:
        _st._MASK_MEMO.update(key=key, ref=attention_mask,
                          mask=_qsa_prefix_mask(attention_mask, kv_len).reshape(-1).contiguous())
    return _st._MASK_MEMO['mask']


def patch_attn_decode(model):
    """Single-token decode of the full-attention layers: one stacked int8 q/k/v GEMV, the
    reference norms, RoPE and cache update, then split-KV attention with the output gate
    fused (patches/qwen_attn_decode.cu). Valid only on the exact QSA prefix-mask path
    (QSA_FAST enabled); anything else uses the previous forward."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    src = os.path.normpath(os.path.join(_st.REPO_ROOT,
                                        'patches', 'qwen_attn_decode.cu'))
    so = os.path.expanduser('~/.cache/stcquant/libqwen_attn_decode.so')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([_nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    _st.LIBA = ctypes.CDLL(so)
    _st.LIBA.launch_attn_decode.argtypes = ([ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
                                        + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p])
    chunk = _st.LIBA.attn_decode_chunk()
    _st.LIBAP = _build_lib('fuse2_attn_pre')
    _st.LIBAP.launch_fuse2_attn_pre.argtypes = ([ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
                                            + [ctypes.c_float] * 2 + [ctypes.c_void_p] * 6
                                            + [ctypes.c_int] * 5 + [ctypes.c_void_p])
    _st.LIBAV = _build_lib('attn_verify_multi')
    _st.LIBAV.launch_attn_verify_t1_maskless.argtypes = (
        [ctypes.c_void_p] * 8 + [ctypes.c_int, ctypes.c_void_p]
        + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p])

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        if not (_st.QSA_FAST['enabled'] and not _st.QSA_FAST['check'] and hidden_states.numel() == self._hid
                and cache is not None and self.config._attn_implementation == 'sdpa'
                and attention_mask is not None and hidden_states.dtype == torch.bfloat16):
            return self._prev_forward(hidden_states, position_embeddings, attention_mask=attention_mask,
                                      cache=cache, **kwargs)
        D, HQ, HKV = self.head_dim, self._hq, self._hkv
        if hasattr(self, '_qkv_f2bp2'):
            from stcquant import f2bp_bitplane as _fb
            y = _fb.dense2_gemv_t1(hidden_states.reshape(-1).contiguous(), self._qkv_f2bp2, self._qkv_f2bp2_shape)
        else:
            y = dense_int8_gemv(self._qkv_q, self._qkv_s, hidden_states.reshape(-1).contiguous())
        qg = y[:HQ * 2 * D].view(1, 1, HQ, 2 * D)
        cos, sin = position_embeddings
        layer = cache.layers[self.layer_idx] if hasattr(cache, 'layers') else None
        if (_st.FUSE['attn_pre'] and _st.LIBAP is not None and layer is not None
                and getattr(layer, 'is_initialized', False) and cos.numel() == cos.shape[-1] <= D
                and layer.cumulative_length.dtype == torch.int64):
            # q/k norm, RoPE, q copy and static KV write at cumulative_length, one launch
            # (patches/fuse2_attn_pre.cu); bit-identical to the branch below.
            k, v = layer.keys, layer.values
            q = torch.empty((1, HQ, 1, D), dtype=torch.bfloat16, device=y.device)
            _st.LIBAP.launch_fuse2_attn_pre(
                y.data_ptr(), self.q_norm.weight.data_ptr(), self.k_norm.weight.data_ptr(),
                int(self.q_norm.weight.dtype == torch.float32),
                int(self.k_norm.weight.dtype == torch.float32),
                float(self.q_norm.eps), float(self.k_norm.eps),
                cos.data_ptr(), sin.data_ptr(), k.data_ptr(), v.data_ptr(),
                layer.cumulative_length.data_ptr(), q.data_ptr(), HQ, HKV, k.shape[-2], D,
                cos.shape[-1], torch.cuda.current_stream().cuda_stream)
        else:
            q = self.q_norm(qg[..., :D]).transpose(1, 2)
            k = self.k_norm(y[HQ * 2 * D:(HQ * 2 + HKV) * D].view(1, 1, HKV, D)).transpose(1, 2)
            v = y[(HQ * 2 + HKV) * D:].view(1, 1, HKV, D).transpose(1, 2)
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        Lmax = k.shape[-2]
        if not (k.is_contiguous() and v.is_contiguous() and HQ == 8 * HKV and D == 256):
            raise RuntimeError('attention decode kernel: unexpected cache layout')
        q = q.contiguous()
        nc = (Lmax + chunk - 1) // chunk
        Om = torch.empty((nc, HQ, D), dtype=torch.float32, device=y.device)
        Mx = torch.empty((nc, HQ), dtype=torch.float32, device=y.device)
        Lx = torch.empty((nc, HQ), dtype=torch.float32, device=y.device)
        out = torch.empty((1, 1, HQ * D), dtype=torch.bfloat16, device=y.device)
        if (_st.FUSE['attn_maskless'] and _st.LIBAV is not None and layer is not None
                and getattr(layer, 'is_initialized', False)
                and layer.cumulative_length.dtype == torch.int64):
            _st.LIBAV.launch_attn_verify_t1_maskless(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), layer.cumulative_length.data_ptr(),
                Om.data_ptr(), Mx.data_ptr(), Lx.data_ptr(), qg[..., D:].data_ptr(),
                2 * D, out.data_ptr(), HKV, Lmax, float(self.scaling),
                torch.cuda.current_stream().cuda_stream)
        else:
            mask = _step_mask(attention_mask, Lmax)
            _st.LIBA.launch_attn_decode(q.data_ptr(), k.data_ptr(), v.data_ptr(), mask.data_ptr(),
                                    Om.data_ptr(), Mx.data_ptr(), Lx.data_ptr(), qg[..., D:].data_ptr(),
                                    2 * D, out.data_ptr(), HKV, Lmax, float(self.scaling),
                                    torch.cuda.current_stream().cuda_stream)
        return self.o_proj(out), None

    n = 0
    for mod in model.modules():
        if not isinstance(mod, mq.Qwen4MoeTextAttention):
            continue
        parts = [mod.q_proj, mod.k_proj, mod.v_proj]
        if all(hasattr(p, '_f2bp2_stack') for p in parts):
            from stcquant import f2bp_bitplane as _fb
            mod._qkv_f2bp2, mod._qkv_f2bp2_shape = _fb.stack_f2bp2(parts)
        elif all(hasattr(p, '_q8') for p in parts):
            mod._qkv_q, mod._qkv_s = _stack_int8(parts)
        else:
            continue
        mod._hid = mod.q_proj.in_features
        mod._hq = mod.config.num_attention_heads
        mod._hkv = mod.config.num_key_value_heads
        mod._prev_forward = mod.forward
        mod.forward = types.MethodType(forward, mod)
        n += 1
    print(f"[load] fused attention decode: {n} layers", flush=True)


def patch_dense_int8(model):
    """Per-row int8 copies of the dense decode linears; single-row calls use the int8 GEMV,
    everything else (prefill, vision) keeps the bf16 weights. Lossy: gated by
    benchmarks/bench_dense_int8_oracle.py."""
    cache_dir = os.path.expanduser('~/.cache/stcquant')
    os.makedirs(cache_dir, exist_ok=True)
    so = os.path.join(cache_dir, 'libdense_int8_gemv.so')
    src = os.path.normpath(os.path.join(_st.REPO_ROOT,
                                        'patches', 'dense_int8_gemv.cu'))
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([_nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', src, '-o', so], check=True)
    _st.LIBD = ctypes.CDLL(so)
    _st.LIBD.launch_dense_int8_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    n = nbytes = 0
    for name, mod in model.named_modules():
        if not (isinstance(mod, torch.nn.Linear) and _st.DENSE_INT8.search(name) and 'visual' not in name) or hasattr(mod, '_f2bp2_stack'):
            continue
        w = mod.weight.data
        N, K = w.shape
        if K % 16 or mod.bias is not None:
            continue
        s = torch.empty(N, dtype=torch.float32, device=w.device)
        q = torch.empty((N, K), dtype=torch.int8, device=w.device)
        for r0 in range(0, N, 16384):  # chunked to bound the fp32 temporary
            wf = w[r0:r0 + 16384].float()
            sc = wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
            q[r0:r0 + 16384] = torch.round(wf / sc[:, None]).clamp(-127, 127).to(torch.int8)
            s[r0:r0 + 16384] = sc
        orig = mod.forward
        mod._q8, mod._s8 = q, s

        def fwd(x, mod=mod, N=N, K=K, orig=orig):
            if x.numel() != K or x.dtype != torch.bfloat16:
                return orig(x)
            return dense_int8_gemv(mod._q8, mod._s8, x.contiguous()).view(*x.shape[:-1], N)
        mod.forward = fwd
        n += 1
        nbytes += q.numel() + 4 * N
    torch.cuda.empty_cache()
    print(f"[load] dense int8 decode GEMV: {n} linears, {nbytes / 1e9:.2f} GB extra", flush=True)
    patch_gdn(model)
    patch_attn_decode(model)
    patch_hyper_int8(model)
    patch_shared_expert(model)
    if _st.LMHEAD_CELLS:
        patch_lmhead_cells(model)
    _st.LIBME = _build_lib('fuse2_moe_epilogue')
    _st.LIBME.launch_fuse2_moe_epilogue.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    _st.LIBEQ = _build_lib('fuse2_expert_quant')
    _st.LIBEQ.launch_fuse2_expert_gateup_quant.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    _st.LIBEQ.launch_fuse2_expert_silu_quant.argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int] + [ctypes.c_void_p] * 5
                                                     + [ctypes.c_int] * 2 + [ctypes.c_void_p])


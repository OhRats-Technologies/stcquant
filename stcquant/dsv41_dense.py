"""1-byte dense runtime helpers for DeepSeek-V4.1-Flash-1214.

Native FP8 E4M3 block-scaled GEMV/GEMM (T=1..8) plus per-row int8 lm_head and
attention output projection helpers. Kernels are compiled from patches/*.cu
into ~/.cache/dsv41_runtime.
"""
import ctypes
import os
import subprocess

import torch

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CACHE_DIR = os.path.expanduser('~/.cache/dsv41_runtime')


def nvcc_bin():
    for cand in ('/opt/cuda/bin/nvcc', '/usr/local/cuda/bin/nvcc', 'nvcc'):
        if cand == 'nvcc' or os.path.exists(cand):
            return cand
    return 'nvcc'


def build_lib(src_name, so_name, extra_args=()):
    src = os.path.join(REPO_ROOT, 'patches', src_name)
    os.makedirs(CACHE_DIR, exist_ok=True)
    so = os.path.join(CACHE_DIR, so_name)
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run([nvcc_bin(), '-O3', '-shared', '-Xcompiler', '-fPIC',
                        '-gencode', 'arch=compute_86,code=sm_86', *extra_args,
                        src, '-o', so], check=True)
    return ctypes.CDLL(so)


_LIB_FP8 = None
_LIB_FP8_TC = None
USE_FP8_TC = os.environ.get('DSV_FP8_TC', '1') == '1'


def fp8_lib():
    global _LIB_FP8
    if _LIB_FP8 is None:
        lib = build_lib('dsv41_dense_fp8_gemm.cu', 'libdsv41_dense_fp8.so')
        lib.launch_dsv41_fp8_gemm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        _LIB_FP8 = lib
    return _LIB_FP8


def fp8_tc_lib():
    global _LIB_FP8_TC
    if _LIB_FP8_TC is None:
        lib = build_lib('dsv41_fp8_tc_gemm.cu', 'libdsv41_fp8_tc.so')
        lib.launch_dsv41_fp8_tc_gemm.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.launch_dsv41_fp8_tc_grouped_wo_a.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        _LIB_FP8_TC = lib
    return _LIB_FP8_TC


def fp8_linear(x, weight, scale):
    """y = x @ weight.T with FP8 E4M3 weights and 32x32 float32 block scales."""
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f'expected float8_e4m3fn weight, got {weight.dtype}')
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    shape = x.shape
    K = weight.shape[1]
    N = weight.shape[0]
    if shape[-1] != K:
        raise ValueError(f'K mismatch: x {shape[-1]} vs weight {K}')
    xc = x.contiguous().view(-1, K)
    T = xc.shape[0]
    out = torch.empty((T, N), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out.view(*shape[:-1], N)
    stream = torch.cuda.current_stream().cuda_stream
    if USE_FP8_TC and (K % 64 == 0) and (N % 16 == 0):
        lib = fp8_tc_lib()
        for t0 in range(0, T, 8):
            t1 = min(T, t0 + 8)
            lib.launch_dsv41_fp8_tc_gemm(weight.data_ptr(), scale.data_ptr(),
                                         xc[t0:t1].data_ptr(), out[t0:t1].data_ptr(),
                                         K, N, t1 - t0, stream)
    else:
        lib = fp8_lib()
        for t0 in range(0, T, 8):
            t1 = min(T, t0 + 8)
            lib.launch_dsv41_fp8_gemm(weight.data_ptr(), scale.data_ptr(),
                                      xc[t0:t1].data_ptr(), out[t0:t1].data_ptr(),
                                      K, N, t1 - t0, stream)
    return out.view(*shape[:-1], N)


def fp8_grouped_wo_a(o, weight, scale, n_groups, o_lora_rank):
    """Attention grouped output projection: weight [G*R, D], o [..., G, D] -> [..., G*R]."""
    shape = o.shape
    lead = shape[:-2]
    G = n_groups
    R = o_lora_rank
    D = weight.shape[1]
    T = 1
    for v in lead:
        T *= v
    o_flat = o.contiguous().view(T, G, D)
    if o_flat.dtype != torch.bfloat16:
        o_flat = o_flat.to(torch.bfloat16)
    if USE_FP8_TC and (D % 64 == 0) and (R % 64 == 0) and T > 0:
        lib = fp8_tc_lib()
        stream = torch.cuda.current_stream().cuda_stream
        out = torch.empty((T, G * R), dtype=torch.bfloat16, device=o.device)
        for t0 in range(0, T, 8):
            t1 = min(T, t0 + 8)
            lib.launch_dsv41_fp8_tc_grouped_wo_a(weight.data_ptr(), scale.data_ptr(),
                                                 o_flat[t0:t1].data_ptr(), out[t0:t1].data_ptr(),
                                                 G, R, D, t1 - t0, stream)
        return out.view(*lead, G * R)
    outs = []
    for g in range(G):
        wg = weight[g * R:(g + 1) * R]
        sg = scale[(g * R) // 32:((g + 1) * R) // 32]
        outs.append(fp8_linear(o_flat[:, g, :], wg, sg))
    y = torch.stack(outs, dim=1).reshape(*lead, G * R)
    return y


_LIB_I8_GEMV = None
_LIB_I8_TC = None


def _int8_libs():
    global _LIB_I8_GEMV, _LIB_I8_TC
    if _LIB_I8_GEMV is None:
        g = build_lib('dense_int8_gemv.cu', 'libdense_int8_gemv.so')
        g.launch_dense_int8_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        _LIB_I8_GEMV = g
        t = build_lib('dense_int8_tc_gemm.cu', 'libdense_int8_tc_gemm.so')
        t.launch_dense_int8_bf16mma.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        _LIB_I8_TC = t
    return _LIB_I8_GEMV, _LIB_I8_TC


def quant_rows_int8(w, chunk=4096):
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


def int8_linear(x, q, s, splitk=0):
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    shape = x.shape
    K = q.shape[1]
    N = q.shape[0]
    xc = x.contiguous().view(-1, K)
    T = xc.shape[0]
    out = torch.empty((T, N), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out.view(*shape[:-1], N)
    gl, tc = _int8_libs()
    stream = torch.cuda.current_stream().cuda_stream
    if T <= 8:
        tc.launch_dense_int8_bf16mma(q.data_ptr(), s.data_ptr(), xc.data_ptr(),
                                     out.data_ptr(), K, N, T, splitk, stream)
    else:
        for t0 in range(0, T, 8):
            t1 = min(T, t0 + 8)
            tc.launch_dense_int8_bf16mma(q.data_ptr(), s.data_ptr(), xc[t0:t1].data_ptr(),
                                         out[t0:t1].data_ptr(), K, N, t1 - t0, splitk, stream)
    return out.view(*shape[:-1], N)


def int8_linear_t1(x, q, s):
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    if x.numel() != q.shape[1]:
        return int8_linear(x, q, s, splitk=0)
    N = q.shape[0]
    xc = x.contiguous().view(-1)
    out = torch.empty((N,), dtype=torch.bfloat16, device=x.device)
    gl, _ = _int8_libs()
    gl.launch_dense_int8_gemv(q.data_ptr(), s.data_ptr(), xc.data_ptr(), out.data_ptr(),
                              xc.numel(), N, torch.cuda.current_stream().cuda_stream)
    return out.view(*x.shape[:-1], N)



def chunked_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=64):
    """Memory-bounded exact equivalent of the reference sparse_attn shim.

    Chunks the query dimension so prefill does not materialize a full
    [B, M, topk, D] float32 gather buffer.
    """
    b, m, h, d = q.shape
    topk = topk_idxs.shape[-1]
    out = torch.empty_like(q)
    if m == 0:
        return out
    kvf = kv.float()
    sink = attn_sink.float().view(1, 1, h, 1)
    for m0 in range(0, m, chunk):
        m1 = min(m, m0 + chunk)
        cm = m1 - m0
        idx = topk_idxs[:, m0:m1]
        valid = idx != -1
        safe = idx.clamp_min(0).long()
        sel = kvf.unsqueeze(1).expand(b, cm, -1, -1).gather(
            2, safe.unsqueeze(-1).expand(-1, -1, -1, d))
        scores = torch.einsum("bmhd,bmkd->bmhk", q[:, m0:m1].float(), sel) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
        logits = torch.cat([scores, sink.expand(b, cm, h, 1)], dim=-1)
        probs = torch.softmax(logits, dim=-1)[..., :-1]
        out[:, m0:m1] = torch.einsum("bmhk,bmkd->bmhd", probs, sel).to(q.dtype)
    return out

def patch_attention_fp8(ds_model):
    """Replace Attention.forward with the FP8-wo_a exact equivalent."""
    apply_rotary_emb = ds_model.apply_rotary_emb
    ds_model.sparse_attn = fused_sparse_attn
    sparse_attn = fused_sparse_attn

    def forward(self, x, start_pos):
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos + seqlen]
        rd = self.rope_head_dim
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        o = fp8_grouped_wo_a(o, self.wo_a.weight, self.wo_a.scale,
                             self.n_local_groups, self.o_lora_rank)
        x = self.wo_b(o.flatten(2))
        return x
    ds_model.Attention.forward = forward


def patch_dspark_attention_fp8(ds_model):
    """FP8 wo_a variant of DSparkAttention.forward for the draft stages."""
    apply_rotary_emb = ds_model.apply_rotary_emb
    ds_model.sparse_attn = fused_sparse_attn
    sparse_attn = fused_sparse_attn
    get_dspark_topk_idxs = ds_model.get_dspark_topk_idxs

    def forward(self, x, start_pos, main_x):
        assert self.compress_ratio == 0
        bsz, seqlen, _ = main_x.size()
        win = self.window_size
        rd = self.rope_head_dim
        main_freqs_cis = self.freqs_cis[start_pos:start_pos + seqlen]
        main_kv = self.kv_norm(self.wkv(main_x))
        apply_rotary_emb(main_kv[..., -rd:], main_freqs_cis)
        if start_pos == 0:
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = main_kv
            else:
                cutoff = seqlen % win
                self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = (
                    main_kv[:, -win:].split([win - cutoff, cutoff], dim=1))
            return x
        bsz, block_size, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos + seqlen:start_pos + seqlen + block_size]
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        kv = self.kv_norm(self.wkv(x))
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        topk_idxs = get_dspark_topk_idxs(win, bsz, block_size, start_pos)
        self.window_kv_cache[:bsz, start_pos % win] = main_kv.squeeze(1)
        kv = torch.cat([self.window_kv_cache[:bsz], kv], dim=1)
        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)
        o = o.view(bsz, block_size, self.n_local_groups, -1)
        o = fp8_grouped_wo_a(o, self.wo_a.weight, self.wo_a.scale,
                             self.n_local_groups, self.o_lora_rank)
        x = self.wo_b(o.flatten(2))
        return x
    ds_model.DSparkAttention.forward = forward


_LIB_HC = None
_LIB_SA = None


def hc_lib():
    global _LIB_HC
    if _LIB_HC is None:
        lib = build_lib('dsv41_hc_fused.cu', 'libdsv41_hc_fused.so')
        lib.launch_dsv41_hc_pre_all.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 9
            + [ctypes.c_int] * 3 + [ctypes.c_float] * 2 + [ctypes.c_void_p])
        lib.launch_dsv41_hc_post.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        _LIB_HC = lib
    return _LIB_HC


def sa_lib():
    global _LIB_SA
    if _LIB_SA is None:
        lib = build_lib('dsv41_sparse_attn.cu', 'libdsv41_sparse_attn.so')
        lib.launch_dsv41_sparse_attn.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p])
        _LIB_SA = lib
    return _LIB_SA


def fused_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Exact fused CUDA sparse_attn for B=1, H=64, D=512 (falls back to chunked_sparse_attn otherwise)."""
    b, m, h, d = q.shape
    k = topk_idxs.shape[-1]
    if b != 1 or d != 512 or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or m == 0:
        return chunked_sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)
    qc = q.contiguous()
    kvc = kv.contiguous()
    sc = attn_sink.float().contiguous()
    ic = topk_idxs.to(torch.int32).contiguous()
    out = torch.empty_like(qc)
    sa_lib().launch_dsv41_sparse_attn(
        qc.data_ptr(), kvc.data_ptr(), sc.data_ptr(), ic.data_ptr(),
        out.data_ptr(), m, h, k, float(softmax_scale),
        torch.cuda.current_stream().cuda_stream)
    return out


def patch_block_hc_fused(ds_model):
    """Fuse Block hyper-connections + Sinkhorn-20 + RMSNorm + post-mix (eliminates ~4,000 launches/tok)."""
    lib = hc_lib()
    orig_fwd = ds_model.Block.forward

    def forward(self, x, start_pos, pre_mix, image_mask, *attn_args):
        if x.shape[0] != 1 or self.hc_mult != 4 or x.dtype != torch.bfloat16:
            return orig_fwd(self, x, start_pos, pre_mix, image_mask, *attn_args)
        T = x.shape[1]
        D = x.shape[3]
        dev = x.device
        stream = torch.cuda.current_stream().cuda_stream

        rs_b = torch.empty(T, dtype=torch.float32, device=dev)
        mx_b = torch.empty((T, 24), dtype=torch.float32, device=dev)
        y_norm = torch.empty((1, T, D), dtype=torch.bfloat16, device=dev)
        attn_pre = torch.empty((1, T, 4), dtype=torch.float32, device=dev)
        attn_post = torch.empty((1, T, 4), dtype=torch.float32, device=dev)
        attn_comb = torch.empty((1, T, 4, 4), dtype=torch.float32, device=dev)
        h_mid = torch.empty((1, T, 4, D), dtype=torch.bfloat16, device=dev)

        xc = x.contiguous()
        pmc = pre_mix.float().contiguous()
        anw = self.attn_norm.weight
        lib.launch_dsv41_hc_pre_all(
            xc.data_ptr(), pmc.data_ptr(), anw.data_ptr(), int(anw.dtype == torch.float32),
            self.hc_attn_fn.data_ptr(), self.hc_attn_scale.data_ptr(), self.hc_attn_base.data_ptr(),
            rs_b.data_ptr(), mx_b.data_ptr(), y_norm.data_ptr(),
            attn_pre.data_ptr(), attn_post.data_ptr(), attn_comb.data_ptr(),
            D, T, int(self.hc_sinkhorn_iters), float(self.norm_eps), float(self.hc_eps), stream)

        attn_out = self.attn(y_norm, start_pos, *attn_args).contiguous()
        lib.launch_dsv41_hc_post(
            attn_out.data_ptr(), xc.data_ptr(), attn_post.data_ptr(), attn_comb.data_ptr(),
            h_mid.data_ptr(), D, T, stream)

        ffn_pre = torch.empty((1, T, 4), dtype=torch.float32, device=dev)
        ffn_post = torch.empty((1, T, 4), dtype=torch.float32, device=dev)
        ffn_comb = torch.empty((1, T, 4, 4), dtype=torch.float32, device=dev)
        h_out = torch.empty((1, T, 4, D), dtype=torch.bfloat16, device=dev)

        fnw = self.ffn_norm.weight
        lib.launch_dsv41_hc_pre_all(
            h_mid.data_ptr(), attn_pre.data_ptr(), fnw.data_ptr(), int(fnw.dtype == torch.float32),
            self.hc_ffn_fn.data_ptr(), self.hc_ffn_scale.data_ptr(), self.hc_ffn_base.data_ptr(),
            rs_b.data_ptr(), mx_b.data_ptr(), y_norm.data_ptr(),
            ffn_pre.data_ptr(), ffn_post.data_ptr(), ffn_comb.data_ptr(),
            D, T, int(self.hc_sinkhorn_iters), float(self.norm_eps), float(self.hc_eps), stream)

        ffn_out = self.ffn(y_norm, image_mask).contiguous()
        lib.launch_dsv41_hc_post(
            ffn_out.data_ptr(), h_mid.data_ptr(), ffn_post.data_ptr(), ffn_comb.data_ptr(),
            h_out.data_ptr(), D, T, stream)

        return h_out, ffn_pre

    ds_model.Block.forward = forward

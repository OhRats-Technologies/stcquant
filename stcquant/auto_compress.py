"""
Zero-Dataset Riemannian Auto-Compression & Live STC2-Walsh CUDA Execution
=========================================================================
Implements the formally verified Energy-Flow & Hardware-Math Morphisms
(`STCQuant/EnergyFlowMorphisms.lean`):
  1. Zero-storage composite butterfly mixer `Q_butterfly` (`composite_butterfly_orthogonal`),
     applied per-linear on activations inside `auto_compress_causal_lm`.
  2. Standalone utility `absorb_residual_q_butterfly`: offline RMSNorm + permanent
     residual-stream `Q_butterfly` absorption (`rmsnorm_orthogonal_commute`), eliminating
     6/7 online rotations per Transformer layer. Not used by `auto_compress_causal_lm`,
     which keeps the standard residual basis and rotates each linear's input online.
     Final-norm scale is absorbed into `lm_head` (untying tied weights when required).
  3. Standalone utility `solve_global_kl_waterfilling`: closed-form KKT rates
     (`global_kl_frontier_attains`). The shipped STC2 packer uses a uniform fixed rate
     (36 B / 128 weights) for every linear; continuous per-tensor rates require a
     variable-rate codebook and are not wired into `ldlq_pack_stc2_walsh`.
  4. Drop-in `STC2WalshLinear` PyTorch module backed by our compiled zero-multiply
     4-plane Walsh-LUT CUDA GEMV kernel (`patches/stc2_walsh_gemv.cu`, repo
     `_build_hom8_tables` convention: tau = Gray bits, next state = comb low byte).
  5. Zero-dataset `auto_compress_causal_lm` using self-sampled rollouts from `p_theta`.
     Hessians are captured with BF16 sequential propagation (non-sequential calibration);
     embeddings are left uncompressed.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .conformal import apply_inverse_transform, apply_transform, make_rht_signs
from .fused_attention import STCQuantTurboCodec

_WALSH_LIB: ctypes.CDLL | None = None
_WALSH_INITIALIZED: bool = False


def _get_walsh_cuda_lib(device: torch.device) -> ctypes.CDLL:
    """Compile (once) and load `patches/stc2_walsh_gemv.cu` for native CUDA STC2-Walsh GEMV."""
    global _WALSH_LIB, _WALSH_INITIALIZED
    if _WALSH_LIB is None:
        repo_root = Path(__file__).resolve().parent.parent
        cu_path = repo_root / "patches" / "stc2_walsh_gemv.cu"
        so_path = repo_root / "patches" / "libstc2_walsh_gemv.so"
        if not so_path.exists() or so_path.stat().st_mtime < cu_path.stat().st_mtime:
            cap = torch.cuda.get_device_capability(device)
            arch = f"sm_{cap[0]}{cap[1]}"
            cmd = [
                "nvcc", "-O3", f"-arch={arch}", "--shared",
                "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path),
            ]
            subprocess.run(cmd, check=True)
        lib = ctypes.CDLL(str(so_path))
        lib.stc2_init_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.launch_stc2_walsh_lut.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.launch_stc2_walsh_lut_rht.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.launch_stc2_walsh_lut_batched.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        _WALSH_LIB = lib
    if not _WALSH_INITIALIZED:
        codec = STCQuantTurboCodec(D=128, device=device)
        h_s8 = codec.hom_s8_t.cpu().numpy().astype(np.uint16)
        h_t8 = codec.hom_t8_t.cpu().numpy().astype(np.uint16)
        h_mags = np.array(codec.mags, dtype=np.float32)
        _WALSH_LIB.stc2_init_tables(h_s8.ctypes.data, h_t8.ctypes.data, h_mags.ctypes.data)
        _WALSH_INITIALIZED = True
    return _WALSH_LIB


def _decode_stc2_block_vectorized(
    codec: STCQuantTurboCodec,
    M_u32: torch.Tensor,
    scales: torch.Tensor,
    s0: torch.Tensor,
) -> torch.Tensor:
    """Vectorized equivalent of `codec.decode_to_float` for one 128-block.

    `M_u32`: `(8, N)` uint32 packed magnitude words. `scales`: `(N,)` fp16.
    `s0`: `(N,)` uint8 closing trellis state. Returns `(N, 128)` float32.
    Reconstructs the 8-step sign masks with the proved K=8 F2-superposition
    tables (`hom_s8_t` / `hom_t8_t`, Gray tau bits), 16 vector chunks per block
    instead of 128 scalar Python steps.
    """
    N = scales.shape[0]
    words = M_u32.to(torch.int64)
    out = torch.empty((N, codec.D), dtype=torch.float32, device=M_u32.device)
    s = s0.to(torch.int64)
    sc = scales.float().unsqueeze(1)
    jj = torch.arange(8, device=M_u32.device)
    for wi in range(codec.D // 16):
        word = words[wi]
        for half in range(2):
            h16 = (word >> (16 * half)) & 0xFFFF
            gray = (h16 ^ (h16 >> 1)) & 0x5555
            t = (gray | (gray >> 1)) & 0x3333
            t = (t | (t >> 2)) & 0x0F0F
            tau8 = (t | (t >> 4)) & 0x00FF
            comb = codec.hom_s8_t[s] ^ codec.hom_t8_t[tau8]
            s = comb & 255
            ym = (comb >> 8).to(torch.int64)
            m2 = (h16.unsqueeze(1) >> (2 * jj).unsqueeze(0)) & 3
            mag = codec.mags_t[m2]
            neg = (m2 & 1) ^ ((ym.unsqueeze(1) >> jj.unsqueeze(0)) & 1)
            vals = torch.where(neg != 0, -mag, mag) * sc
            out[:, wi * 16 + half * 8 : wi * 16 + half * 8 + 8] = vals
    return out


_BUTTERFLY_SIGNS_CACHE: dict = {}


def _butterfly_signs(block_b: int, seed: int, device: torch.device):
    """Cached deterministic RHT sign pairs for `apply_q_butterfly`.

    Sign generation uses a seeded CUDA RNG; regenerating it on every call
    (per linear, per token) costs milliseconds of CPU per transform and
    dominated decode step time. Values are identical to fresh generation.
    """
    key = (block_b, seed, str(device))
    hit = _BUTTERFLY_SIGNS_CACHE.get(key)
    if hit is None:
        hit = (
            make_rht_signs(block_b, seed=seed, device=device),
            make_rht_signs(block_b, seed=seed + 1000, device=device),
        )
        _BUTTERFLY_SIGNS_CACHE[key] = hit
    return hit


@torch.no_grad()
def apply_q_butterfly(
    M: torch.Tensor,
    block_b: int = 512,
    seed: int = 2026,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """
    Zero-storage O(n log B) strictly orthogonal composite butterfly mixer on the last dim
    of `M` (`n = r * B`): `Q_butterfly = (I_r x H_B^(2)) @ Pi_stride @ (I_r x H_B^(2))`.
    """
    *lead, n = M.shape
    if n % block_b != 0:
        raise ValueError(f"Last dim {n} must be divisible by block_b={block_b}.")
    r = n // block_b
    s1, s2 = _butterfly_signs(block_b, seed, M.device)
    X = M.float().reshape(-1, n)
    if not inverse:
        X = apply_transform(X.reshape(-1, block_b), s1).reshape(-1, r, block_b)
        X = X.transpose(1, 2).contiguous().reshape(-1, block_b)
        X = apply_transform(X, s2).reshape(*lead, n)
    else:
        X = apply_inverse_transform(X.reshape(-1, block_b), s2).reshape(-1, block_b, r)
        X = X.transpose(1, 2).contiguous().reshape(-1, block_b)
        X = apply_inverse_transform(X, s1).reshape(*lead, n)
    return X.to(M.dtype)


@torch.no_grad()
def absorb_residual_q_butterfly(model: nn.Module, seed: int = 2026, block_b: int = 512) -> None:
    """
    Offline zero-loss absorption of RMSNorm scales and permanent residual-stream
    `Q_butterfly` rotation across all Transformer layers (`rmsnorm_orthogonal_commute`).
    Eliminates online input rotations on `q_proj`, `k_proj`, `v_proj`, `gate_proj`,
    `up_proj`, and output rotation on `o_proj`/`down_proj` (and `embed_tokens`/`lm_head`).
    """
    # Snapshot tied lm_head weight before rotating embed_tokens in place.
    emb = model.model.embed_tokens.weight
    tied_snapshot = None
    if hasattr(model, "lm_head") and model.lm_head.weight.data_ptr() == emb.data_ptr():
        tied_snapshot = emb.data.float().clone()

    # Rotate embed_tokens: residual stream starts in the Q_butterfly basis.
    emb.data.copy_(apply_q_butterfly(emb.data.float(), block_b=block_b, seed=seed, inverse=False).to(emb.dtype))

    # Final norm + lm_head: logits must satisfy
    #   W_lm' (Q x / rms) = W_lm diag(gamma_f) (x / rms),  i.e. W_lm' = W_lm diag(gamma_f) Q^T,
    # with final-norm gamma set to 1. When embed/lm_head are tied this differs from the
    # embed rotation (E Q^T vs E diag(gamma_f) Q^T), so lm_head is untied (one-time clone).
    gamma_f = model.model.norm.weight.data.float().clone()
    if hasattr(model, "lm_head"):
        lm = model.lm_head
        w_lm_src = tied_snapshot if tied_snapshot is not None else lm.weight.data.float()
        w_lm = w_lm_src * gamma_f.unsqueeze(0)
        w_lm_rot = apply_q_butterfly(w_lm, block_b=block_b, seed=seed, inverse=False).to(lm.weight.dtype)
        if tied_snapshot is not None:
            lm.weight = nn.Parameter(w_lm_rot, requires_grad=False)
        else:
            lm.weight.data.copy_(w_lm_rot)
    model.model.norm.weight.data.fill_(1.0)
    for layer in model.model.layers:
        # 1. Absorb input_layernorm gamma into q/k/v_proj
        g_attn = layer.input_layernorm.weight.data.float().clone()
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            w = proj.weight.data.float() * g_attn.unsqueeze(0)
            proj.weight.data.copy_(apply_q_butterfly(w, block_b=block_b, seed=seed, inverse=False).to(proj.weight.dtype))
        layer.input_layernorm.weight.data.fill_(1.0)

        # 2. Absorb post_attention_layernorm gamma into gate/up_proj
        g_mlp = layer.post_attention_layernorm.weight.data.float().clone()
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            w = proj.weight.data.float() * g_mlp.unsqueeze(0)
            proj.weight.data.copy_(apply_q_butterfly(w, block_b=block_b, seed=seed, inverse=False).to(proj.weight.dtype))
        layer.post_attention_layernorm.weight.data.fill_(1.0)

        # 3. Left-rotate o_proj and down_proj outputs into the permanent residual basis
        for proj in (layer.self_attn.o_proj, layer.mlp.down_proj):
            w = proj.weight.data.float()
            w_rot = apply_q_butterfly(w.T, block_b=block_b, seed=seed, inverse=False).T
            proj.weight.data.copy_(w_rot.to(proj.weight.dtype))


def solve_global_kl_waterfilling(
    param_counts: dict,
    sensitivities: dict,
    target_avg_rate: float,
    *,
    shrink_p: float = 0.5,
    r_min: float = 1.35,
    r_max: float = 3.75,
) -> dict:
    """
    Closed-form parameter-weighted KKT reverse water-filling (`global_kl_frontier_attains`).
    """
    keys = list(param_counts.keys())
    counts = np.array([param_counts[k] for k in keys], dtype=np.float64)
    scores = np.array([max(float(sensitivities[k]), 1e-18) for k in keys], dtype=np.float64)
    w_frac = counts / counts.sum()
    log_s = np.log2(scores)
    mean_log_s = float(np.sum(w_frac * log_s))
    rates = target_avg_rate + 0.5 * shrink_p * (log_s - mean_log_s)
    for _ in range(12):
        rates = np.clip(rates, r_min, r_max)
        active = (rates > r_min) & (rates < r_max)
        if active.any():
            diff = (target_avg_rate - float(np.sum(w_frac * rates))) / float(np.sum(w_frac[active]))
            rates[active] += diff
    return {k: float(r) for k, r in zip(keys, rates)}


class STC2WalshLinear(nn.Module):
    """
    Drop-in replacement for `nn.Linear` storing weights in coalesced 2.25-bpw `STC2-ALU`
    format (`W_u32 (K_blk128, 8, M)` + `HDR_u32 (K_blk128, M)` = 36 bytes / 128 weights,
    7.1x smaller than BF16) and executing batch=1 decode via the zero-multiply 4-plane
    Walsh-LUT CUDA GEMV kernel (`patches/stc2_walsh_gemv.cu`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        W_u32: torch.Tensor,
        HDR_u32: torch.Tensor,
        *,
        rht128_seed: int = 500,
        input_butterfly_seed: int | None = None,
        input_butterfly_block: int = 512,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_blk128 = in_features // 128
        self.rht128_seed = rht128_seed
        self.input_butterfly_seed = input_butterfly_seed
        self.input_butterfly_block = input_butterfly_block
        self.register_buffer("W_u32", W_u32.contiguous())
        self.register_buffer("HDR_u32", HDR_u32.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        # Choose optimal split_k for RTX 3090 (82 SMs)
        m_blocks = (out_features + 127) // 128
        if m_blocks <= 16:
            self.split_k = min(10, self.k_blk128)
        elif m_blocks <= 32:
            self.split_k = min(8, self.k_blk128)
        else:
            self.split_k = min(2, self.k_blk128)
        self._rht_signs: tuple[torch.Tensor, ...] | None = None
        self._codec: STCQuantTurboCodec | None = None

    def _get_rht_signs(self, device: torch.device):
        if self._rht_signs is None or self._rht_signs[0].device != device:
            self._rht_signs = make_rht_signs(128, seed=self.rht128_seed, device=device)
        return self._rht_signs

    def _dequantize_weight(self) -> torch.Tensor:
        """Reconstruct FP16/BF16 weight matrix (M, K) for prefill (batch/seq > 1)."""
        device = self.W_u32.device
        if self._codec is None or self._codec.device != device:
            self._codec = STCQuantTurboCodec(D=128, device=device)
        M = self.out_features
        K_blk = self.k_blk128
        W_out = torch.empty((M, K_blk, 128), dtype=torch.float32, device=device)
        for b in range(K_blk):
            hdr = self.HDR_u32[b].to(torch.int64)
            sc = (hdr & 0xFFFF).to(torch.uint16).view(torch.float16)
            s0 = ((hdr >> 16) & 255).to(torch.uint8)
            W_out[:, b, :] = _decode_stc2_block_vectorized(self._codec, self.W_u32[b], sc, s0)
        return W_out.reshape(M, self.in_features)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, self.in_features)
        # Apply optional input Q_butterfly (ONLY needed on layers outside the absorbed residual basis!)
        if self.input_butterfly_seed is not None:
            x2d = apply_q_butterfly(
                x2d.float(), block_b=self.input_butterfly_block, seed=self.input_butterfly_seed, inverse=False
            )
        signs = self._get_rht_signs(x.device)
        if x2d.shape[0] == 1 and x.is_cuda:
            # In-kernel block-128 RHT staging (no separate transform launch):
            # kernel applies H S2 H S1 to the raw activation block while
            # building its Walsh LUT (`orthogonal_dot_invariance`).
            lib = _get_walsh_cuda_lib(x.device)
            x_f16 = x2d[0].to(torch.float16).contiguous()
            y_f32 = torch.empty(self.out_features, dtype=torch.float32, device=x.device)
            lib.launch_stc2_walsh_lut_rht(
                self.W_u32.data_ptr(), self.HDR_u32.data_ptr(),
                x_f16.data_ptr(), signs[0].data_ptr(), signs[1].data_ptr(),
                y_f32.data_ptr(),
                self.out_features, self.k_blk128, self.split_k,
            )
            out = y_f32.unsqueeze(0)
        else:
            # Absorbed block-128 RHT on activation x (eliminates weight-side inverse RHT!)
            x_rot = apply_transform(x2d.float().reshape(-1, 128), signs).reshape(-1, self.in_features)
            if x.is_cuda:
                # Row-batched Walsh GEMM: packed weights streamed once per
                # 8-row tile, never materialized in HBM (prefill path).
                lib = _get_walsh_cuda_lib(x.device)
                S_rows = x_rot.shape[0]
                x_f16 = x_rot.to(torch.float16).contiguous()
                y_f32 = torch.empty((S_rows, self.out_features), dtype=torch.float32, device=x.device)
                split_eff = 1 if S_rows >= 8 else self.split_k
                lib.launch_stc2_walsh_lut_batched(
                    self.W_u32.data_ptr(), self.HDR_u32.data_ptr(),
                    x_f16.data_ptr(), y_f32.data_ptr(),
                    self.out_features, self.k_blk128, split_eff, S_rows,
                )
                out = y_f32
            else:
                W_f = self._dequantize_weight()
                out = x_rot @ W_f.T

        if self.bias is not None:
            out = out + self.bias.float()
        return out.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


@torch.no_grad()
def ldlq_pack_stc2_walsh(
    W: torch.Tensor,
    C: torch.Tensor,
    *,
    codec: STCQuantTurboCodec,
    rht128_seed: int = 500,
    input_butterfly_seed: int | None = None,
    input_butterfly_block: int = 512,
    antipodal: bool = True,
    bias: torch.Tensor | None = None,
) -> STC2WalshLinear:
    """
    Quantize a single linear weight matrix `W` (already in the rotated basis of `C`) using
    block-128 Cholesky/LDLQ error feedback + antipodal `STC2-ALU` encoding, returning a live
    `STC2WalshLinear` module backed by our zero-multiply 4-plane Walsh-LUT CUDA GEMV kernel.
    """
    m, n = W.shape
    device = W.device
    nb = n // 128
    signs128 = make_rht_signs(128, seed=rht128_seed, device=device)

    W_f = W.float()
    Wh = torch.zeros_like(W_f)
    W_u32 = torch.empty((nb, 8, m), dtype=torch.uint32, device=device)
    HDR_u32 = torch.empty((nb, m), dtype=torch.uint32, device=device)

    for b in range(nb - 1, -1, -1):
        s, e = b * 128, (b + 1) * 128
        tgt = W_f[:, s:e].clone()
        if e < n:
            err_a = W_f[:, e:] - Wh[:, e:]
            rhs = (err_a @ C[e:, s:e]).T
            tgt = tgt + torch.linalg.solve_triangular(C[s:e, s:e].T, rhs, upper=True).T
        # Forward block-128 RHT -> encode directly into packed STC2-ALU format!
        y_rot = apply_transform(tgt, signs128)
        M_T, sc_f16, s0_u8 = codec.encode_rotated(y_rot, antipodal=antipodal)
        W_u32[b] = M_T.view(torch.uint32)
        sc_u16 = sc_f16.view(torch.uint16).to(torch.int64)
        HDR_u32[b] = (sc_u16 | (s0_u8.to(torch.int64) << 16)).to(torch.uint32)
        # Reconstruct in original (post-Q_butterfly) basis for exact LDLQ feedback to earlier blocks
        y_hat = _decode_stc2_block_vectorized(codec, M_T.view(torch.uint32), sc_f16, s0_u8)
        Wh[:, s:e] = apply_inverse_transform(y_hat, signs128)

    return STC2WalshLinear(
        in_features=n,
        out_features=m,
        W_u32=W_u32,
        HDR_u32=HDR_u32,
        rht128_seed=rht128_seed,
        input_butterfly_seed=input_butterfly_seed,
        input_butterfly_block=input_butterfly_block,
        bias=bias,
    )


@torch.no_grad()
def auto_compress_causal_lm(
    model: nn.Module,
    tokenizer,
    *,
    n_self_seqs: int = 16,
    seq_len: int = 256,
    antipodal: bool = True,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> dict:
    """
    Zero-Dataset Riemannian Auto-Compression for any HuggingFace CausalLM (Qwen3 / Llama-3 style).
    1. Self-samples `n_self_seqs * seq_len` tokens directly from `p_theta` (ZERO external data!).
    2. Captures layer-by-layer self-induced Hessians `H_self` across all 4 projection groups.
    3. Replaces ALL `7 * n_layers` linear layers in-place with live `STC2WalshLinear` modules
       (`2.25` aligned bpw, zero-multiply 4-plane Walsh-LUT CUDA GEMV).
    Returns a summary dict with compression stats and timings.
    """
    import time
    t0 = time.time()
    dev = torch.device(device)
    model.eval()
    n_layers = len(model.model.layers)

    # 1. Self-sample directly from p_theta (ZERO external dataset!)
    t_gen = time.time()
    torch.manual_seed(42)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    start_ids = torch.full((n_self_seqs, 1), bos_id, dtype=torch.long, device=dev)
    cal_ids = model.generate(
        start_ids,
        max_new_tokens=seq_len - 1,
        min_new_tokens=seq_len - 1,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_s = time.time() - t_gen
    if verbose:
        print(f"[AutoCompress] Self-sampled {cal_ids.numel()} tokens from p_theta in {gen_s:.1f}s (zero external data).")

    # Capture layer-0 inputs
    cal_h = []
    pos_emb_store = []

    def grab_in(mod, args, kwargs):
        cal_h.append(args[0].detach().cpu())
        if "position_embeddings" in kwargs:
            pos_emb_store.append((kwargs["position_embeddings"][0].detach().cpu(), kwargs["position_embeddings"][1].detach().cpu()))

    h0 = model.model.layers[0].register_forward_pre_hook(grab_in, with_kwargs=True)
    bs = 4
    for r in range(0, n_self_seqs, bs):
        _ = model(cal_ids[r : r + bs])
    h0.remove()
    torch.cuda.empty_cache()

    codec = STCQuantTurboCodec(D=128, device=dev)
    total_orig_bytes = 0
    total_packed_bytes = 0

    for li in range(n_layers):
        layer = model.model.layers[li]
        d_hidden = layer.self_attn.q_proj.in_features
        d_o = layer.self_attn.o_proj.in_features
        d_down = layer.mlp.down_proj.in_features

        H_map = {
            "attn_in": torch.zeros(d_hidden, d_hidden, device=dev, dtype=torch.float64),
            "o_in": torch.zeros(d_o, d_o, device=dev, dtype=torch.float64),
            "mlp_in": torch.zeros(d_hidden, d_hidden, device=dev, dtype=torch.float64),
            "down_in": torch.zeros(d_down, d_down, device=dev, dtype=torch.float64),
        }
        l_hooks = []

        def mk_h(key):
            def fn(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
                H_map[key] += x.T @ x
            return fn

        l_hooks.append(layer.self_attn.q_proj.register_forward_hook(mk_h("attn_in")))
        l_hooks.append(layer.self_attn.o_proj.register_forward_hook(mk_h("o_in")))
        l_hooks.append(layer.mlp.gate_proj.register_forward_hook(mk_h("mlp_in")))
        l_hooks.append(layer.mlp.down_proj.register_forward_hook(mk_h("down_in")))

        next_cal_h = []
        for r in range(len(cal_h)):
            hs = cal_h[r].to(dev)
            pe = (pos_emb_store[r][0].to(dev), pos_emb_store[r][1].to(dev))
            out_l = layer(hs, position_embeddings=pe)
            next_cal_h.append((out_l[0] if isinstance(out_l, tuple) else out_l).detach().cpu())
        for h in l_hooks:
            h.remove()
        cal_h = next_cal_h

        groups = [
            ("attn_in", d_hidden, 0.02, [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj")]),
            ("o_in",    d_o,      0.02, [("self_attn", "o_proj")]),
            ("mlp_in",  d_hidden, 0.02, [("mlp", "gate_proj"), ("mlp", "up_proj")]),
            ("down_in", d_down,   0.05, [("mlp", "down_proj")]),
        ]
        for gkey, dim_n, damp, projs in groups:
            H = (H_map[gkey] / cal_ids.numel()).float()
            seed_q = 777 + li * 10 + (dim_n % 97)
            block_b = 512 if (dim_n % 512 == 0) else 128
            HQ = apply_q_butterfly(H, block_b=block_b, seed=seed_q, inverse=False)
            H_rot = apply_q_butterfly(HQ.T, block_b=block_b, seed=seed_q, inverse=False).T
            H_rot = 0.5 * (H_rot + H_rot.T)
            diag_mean = H_rot.diag().mean().clamp(min=1e-8)
            C = torch.linalg.cholesky(H_rot + (damp * diag_mean) * torch.eye(dim_n, device=dev))
            del H, HQ, H_rot

            for sub, pname in projs:
                parent = getattr(layer, sub)
                orig_lin: nn.Linear = getattr(parent, pname)
                W = orig_lin.weight.detach().float().to(dev)
                bias = orig_lin.bias.detach().clone().to(dev) if orig_lin.bias is not None else None
                total_orig_bytes += orig_lin.weight.numel() * orig_lin.weight.element_size()

                W_rot = apply_q_butterfly(W, block_b=block_b, seed=seed_q, inverse=False)
                stc_mod = ldlq_pack_stc2_walsh(
                    W_rot, C,
                    codec=codec,
                    rht128_seed=500 + li,
                    input_butterfly_seed=seed_q,
                    input_butterfly_block=block_b,
                    antipodal=antipodal,
                    bias=bias,
                )
                total_packed_bytes += stc_mod.W_u32.numel() * 4 + stc_mod.HDR_u32.numel() * 4
                setattr(parent, pname, stc_mod)
                del W, W_rot, orig_lin
            del C
        del H_map
        torch.cuda.empty_cache()

    wall_s = time.time() - t0
    stats = {
        "n_layers": n_layers,
        "orig_linear_gb": total_orig_bytes / 1e9,
        "packed_linear_gb": total_packed_bytes / 1e9,
        "compression_ratio": total_orig_bytes / max(total_packed_bytes, 1),
        "wall_s": wall_s,
    }
    if verbose:
        print(
            f"[AutoCompress] Done in {wall_s:.1f}s! Linear weights: "
            f"{stats['orig_linear_gb']:.3f} GB -> {stats['packed_linear_gb']:.3f} GB "
            f"({stats['compression_ratio']:.2f}x smaller, live STC2-Walsh CUDA active)."
        )
    return stats

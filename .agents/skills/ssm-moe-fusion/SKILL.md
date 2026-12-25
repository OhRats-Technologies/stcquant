---
name: ssm-moe-fusion
description: Optimize hybrid MoE + linear-attention (GatedDeltaNet/SSM) + Hyper-Connection + PLE/Engram architectures (such as Qwen4-35B-A3B) with fused CUDA/Triton kernels and zero-copy state management.
---

# Hybrid SSM, MoE, Hyper-Connection, and PLE Optimization

## 1. 3D MoE Experts (`Trellis2DMoEExperts`)

- **Shared input-side RHT per layer:** All `E = 256` experts in a layer share one input-side RHT (`s1_k`, `s2_k`), so `rht_pre_gemm_bf16` runs **once** on `(B, K)` instead of `B * top_k` times.
- **Zero Python loops, zero `atomicAdd`:** Launch one fused kernel (`trellis2d_moe_r3_bf16`) with grid `(B * top_k * n_m_blks)` where each CTA computes 128 output rows for one `(token, expert)` pair directly to BF16. Achieves 550 GB/s (`0.137 ms/layer`, `5.49 ms` across 40 Qwen4 layers at `B = 8`).
- **Preallocate MoE scratch:** Never allocate `xp_gu`, `gu_out`, `xp_dn`, `dn_out`, or `t_ids` inside `Trellis2DMoEExperts.forward`; pass or reuse static buffers so the entire MoE block is 100% CUDA-Graph-safe.
- **Shared expert fusion:** Vertically fuse `shared_expert.gate_proj` + `shared_expert.up_proj` into one `Trellis2DLinear` and fuse `sigmoid(shared_expert_gate(x)) * shared_out + routed_out` into the MoE reduction epilogue.

## 2. GatedDeltaNet (GDN / Linear Attention)

- **State layout & rollback:** Keep `gdn_conv_state (n_gdn, 4, 8192)` and `gdn_rec_state (n_gdn, H, D_k, D_v)` contiguous on GPU. During speculative verify (`T = block_size`), write per-token recurrent snapshots into static `gdn_rec_hist (n_gdn, maxT, H, D_k, D_v)` and commit `gdn_rec_state.copy_(hist[:, kept - 1])` after acceptance.
- **Fuse `in_proj_qkv` + `in_proj_z`:** Both read the same 2048-wide `mixed` tensor; vertically fusing them halves `rht_pre_gemm_bf16` calls across 30 GDN layers.
- **Avoid `fla` approximate softplus drift:** Compute `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)` in FP32 with exact `log1p(exp(x))` (clamped for stability) inside the fused GDN kernel, mirroring the reference's exact rounding points.
- **Conv state commit safety:** Never mutate `conv_state` in-place during a speculative verify step; write new inputs to `xbuf[:, :T, :]` and run a dedicated `conv_state_restore(state, xbuf, kept)` only on commit. Verify `conv_state_restore` has no read-after-write hazard when `kept < state_len` (load all `S` new values into registers before storing back to `state[0..S-1]`).

## 3. Hyper-Connections (HC) and Pre-Folding

- **Pre-fold at load time:**
  - Fold centered RMSNorm `(1 + weight)` into a single weight vector.
  - Fold `0.25` (or `1 / hc_count`) scaling into `input_mix_weight_down`.
  - Fuse `in_proj_a` + `in_proj_b` into a single small BF16 linear.
- **Zero extra copies:** Write `grouped_rmsnorm_centered` directly into `ws_normed[:T]` via an `out=` parameter instead of returning a newly allocated tensor and calling `.copy_()`.

## 4. PLE / Engram Tables and QSA Indexers

- **CPU-resident lazy n-gram gather (`OnDemandNgramEmbedding`):** A 40+ GB n-gram table (160M x 128 BF16) stays on disk/page-cache; gather only the `T * heads_per_ngram` rows needed per step on CPU and transfer the tiny `(T, 1024)` BF16 slice to GPU before graph replay. Cache opened `safe_open` handles or mmap descriptors once at init.
- **QSA sparse indexer bypass:** When `kv_len <= indexer_budget` (e.g., 2048), all compressed groups fit inside the budget, so full causal SDPA is mathematically identical to indexed attention. Past the budget it is not: Water still runs dense attention there and says so at load. Below it, skip the 10 QSA indexers completely (saves 17.1 ms/step in HF and eliminates 10 extra projections in the fast path).

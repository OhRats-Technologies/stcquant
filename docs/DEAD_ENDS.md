# Dead Ends (Master Index)

> "I haven't failed. I've just found 10,000 ways that won't work."

Entries 1 to 72 were recorded while the repository held the earlier project. Code,
results and Lean paths named in them (`stcquant/`, `STCQuant/`, `patches/`,
`benchmarks/*.py`, most `benchmarks/results/*.json`) are at git tag `stcquant-archive`.
The superseded weight codecs (spherical trellis, STC2, F2BP bit-plane weights) and
`p_self` routing allocation are recorded here and in that tag, not in the current tree.

Falsified assumptions and rejected directions, organized into thematic files under
`docs/dead_ends/` so the archive stays extensible without growing into a single multi-thousand-line file.
Read the relevant category before launching any sweep or kernel prototype.

## Category Files

| Category | Entries | File |
|---|---:|---|
| KV Cache, Rotations, and Spectral Transforms | 13 | [docs/dead_ends/kv_and_transforms.md](dead_ends/kv_and_transforms.md) |
| Trellis Encoders, Codebooks, and Bit-Plane Representations | 32 | [docs/dead_ends/trellis_and_codebooks.md](dead_ends/trellis_and_codebooks.md) |
| Rate Allocation Surrogates and Dense Weight Codes | 17 | [docs/dead_ends/rate_allocation_and_dense.md](dead_ends/rate_allocation_and_dense.md) |
| Decode Kernels, Speculative Branching, and lm_head Acceleration | 27 | [docs/dead_ends/decode_kernels_and_lmhead.md](dead_ends/decode_kernels_and_lmhead.md) |

## How to Add a New Entry

1. Pick the next sequential number (`49`, `50`, ...) from the index below.
2. Append the full entry (assumption, exact measurement/theorem, raw JSON path, verdict)
   to the matching file in `docs/dead_ends/`.
3. Add one index row to the table below. Keep this file an index only.

## All Entries (1 to 56)

| # | Topic | Category |
|---:|---|---|
| 1 | [Nonlinear Radial Companding in Dimension $m \ge 2$](dead_ends/kv_and_transforms.md#1-nonlinear-radial-companding-in-dimension-m-ge-2) | `kv_and_transforms` |
| 2 | [Single-Stage RHT on 1-Sparse Outlier Layers](dead_ends/kv_and_transforms.md#2-single-stage-rht-on-1-sparse-outlier-layers) | `kv_and_transforms` |
| 3 | [Static Metric-Whitened Fixed-Radix $E_8$ Keys (`metric-transform-coding`)](dead_ends/kv_and_transforms.md#3-static-metric-whitened-fixed-radix-e8-keys-metric-transform-coding) | `kv_and_transforms` |
| 4 | [Static 2-Band KLT (`64 + 64`) with Separate Per-Band Scales](dead_ends/kv_and_transforms.md#4-static-2-band-klt-64-64-with-separate-per-band-scales) | `kv_and_transforms` |
| 5 | [Schur-Horn Block-8 KLT + Rank-WF $E_8$ + $s_{\text{ip}}$ on Unbiased Inner-Product Search](dead_ends/kv_and_transforms.md#5-schur-horn-block-8-klt-rank-wf-e8-stextip-on-unbiased-inner-product-search) | `kv_and_transforms` |
| 6 | [Un-Regularized Per-Head Single-Pass Fisher Allocation (`2 * L * H_kv`)](dead_ends/kv_and_transforms.md#6-un-regularized-per-head-single-pass-fisher-allocation-2-l-hkv) | `kv_and_transforms` |
| 7 | [Box-Bounded Uniform Rank-WF TCQ and High-Rate ($R \ge 4$) Scalar-Level TCQ](dead_ends/kv_and_transforms.md#7-box-bounded-uniform-rank-wf-tcq-and-high-rate-r-ge-4-scalar-level-tcq) | `kv_and_transforms` |
| 8 | [KLT Dimension Rotation for Block-Scalar Quantizers](dead_ends/kv_and_transforms.md#8-klt-dimension-rotation-for-block-scalar-quantizers) | `kv_and_transforms` |
| 9 | [Exact Top-$k$ Indexer Preservation by Per-Row Q8 at Scale](dead_ends/kv_and_transforms.md#9-exact-top-k-indexer-preservation-by-per-row-q8-at-scale) | `kv_and_transforms` |
| 10 | [Token-Haar on Values](dead_ends/kv_and_transforms.md#10-token-haar-on-values) | `kv_and_transforms` |
| 11 | [Unshrunk Fisher Allocation ($p=1$) on Noisy Single-Pass $\hat\gamma$](dead_ends/kv_and_transforms.md#11-unshrunk-fisher-allocation-p1-on-noisy-single-pass-hatgamma) | `kv_and_transforms` |
| 12 | [Searched Trellis Transversals (Random Permutation / Bitshift / Alternative Taps / Time-Varying Parity)](dead_ends/trellis_and_codebooks.md#12-searched-trellis-transversals-random-permutation-bitshift-alternative-taps-time-varying-parity) | `trellis_and_codebooks` |
| 13 | [Iterative WAVA Tail-Biting Encoder (Approximate Closed-Loop Search)](dead_ends/trellis_and_codebooks.md#13-iterative-wava-tail-biting-encoder-approximate-closed-loop-search) | `trellis_and_codebooks` |
| 14 | [Two-Tier Sparse-to-Sphere on Mid/Deep KV Caches and Dense Embeddings](dead_ends/kv_and_transforms.md#14-two-tier-sparse-to-sphere-on-middeep-kv-caches-and-dense-embeddings) | `kv_and_transforms` |
| 15 | [Cholesky-Schur Block Water-Filling in LDLQ (`WF-LDLQ-STC`) at Finite Calibration $T$](dead_ends/trellis_and_codebooks.md#15-cholesky-schur-block-water-filling-in-ldlq-wf-ldlq-stc-at-finite-calibration-t) | `trellis_and_codebooks` |
| 16 | [Diagonal-Only Input Energy-Flow Scaling (`Diag + STCQuant`) on MLP Weights](dead_ends/trellis_and_codebooks.md#16-diagonal-only-input-energy-flow-scaling-diag-stcquant-on-mlp-weights) | `trellis_and_codebooks` |
| 17 | [Gate-Only Pre-Multiply Sparse Skip (`/SiLU(W_gate x)/` Before `up_proj`)](dead_ends/decode_kernels_and_lmhead.md#17-gate-only-pre-multiply-sparse-skip-siluwgate-x-before-upproj) | `decode_kernels_and_lmhead` |
| 18 | [Norm-only correction of the pure STC2 GGUF](dead_ends/trellis_and_codebooks.md#18-norm-only-correction-of-the-pure-stc2-gguf) | `trellis_and_codebooks` |
| 19 | [Direct block LDLQ without the tensor-wide mixer in GGUF](dead_ends/trellis_and_codebooks.md#19-direct-block-ldlq-without-the-tensor-wide-mixer-in-gguf) | `trellis_and_codebooks` |
| 20 | [Discarding the projection residual after every optimizer step](dead_ends/trellis_and_codebooks.md#20-discarding-the-projection-residual-after-every-optimizer-step) | `trellis_and_codebooks` |
| 21 | [Recalibrating the pruning rule does not make every smaller successor better](dead_ends/trellis_and_codebooks.md#21-recalibrating-the-pruning-rule-does-not-make-every-smaller-successor-better) | `trellis_and_codebooks` |
| 22 | [Zero radial gap tolerance does not certify the final alignment](dead_ends/trellis_and_codebooks.md#22-zero-radial-gap-tolerance-does-not-certify-the-final-alignment) | `trellis_and_codebooks` |
| 23 | [STC codebooks against the EXL3 (QTIP) trellis at matched total bits](dead_ends/trellis_and_codebooks.md#23-stc-codebooks-against-the-exl3-qtip-trellis-at-matched-total-bits) | `trellis_and_codebooks` |
| 24 | [Scalar Lipschitz gains as forward-only allocation weights](dead_ends/rate_allocation_and_dense.md#24-scalar-lipschitz-gains-as-forward-only-allocation-weights) | `rate_allocation_and_dense` |
| 25 | [The Kronecker proxy `tr(G dW S dW^T)` as the error after water-filling](dead_ends/rate_allocation_and_dense.md#25-the-kronecker-proxy-trg-dw-s-dwt-as-the-error-after-water-filling) | `rate_allocation_and_dense` |
| 26 | [Exact sample-space (Schur Gram) allocation weights](dead_ends/rate_allocation_and_dense.md#26-exact-sample-space-schur-gram-allocation-weights) | `rate_allocation_and_dense` |
| 27 | [Per-column rate allocation on top of uniform-rate LDLQ](dead_ends/rate_allocation_and_dense.md#27-per-column-rate-allocation-on-top-of-uniform-rate-ldlq) | `rate_allocation_and_dense` |
| 28 | [More rANS streams as the fix for packed-GEMV speed](dead_ends/trellis_and_codebooks.md#28-more-rans-streams-as-the-fix-for-packed-gemv-speed) | `trellis_and_codebooks` |
| 29 | [Feedforward nu=4 trellis (CPU kernel code) as a free replacement for the STC2 feedback code](dead_ends/trellis_and_codebooks.md#29-feedforward-nu4-trellis-cpu-kernel-code-as-a-free-replacement-for-the-stc2-feedback-code) | `trellis_and_codebooks` |
| 30 | [SiLU inside the bit-plane domain as a low-degree AND-expansion](dead_ends/trellis_and_codebooks.md#30-silu-inside-the-bit-plane-domain-as-a-low-degree-and-expansion) | `trellis_and_codebooks` |
| 31 | [Uniform-rate STC2 (2.25 bits) for the Qwen4 dense linears](dead_ends/rate_allocation_and_dense.md#31-uniform-rate-stc2-225-bits-for-the-qwen4-dense-linears) | `rate_allocation_and_dense` |
| 32 | [Certified two-stage lm_head (STC2 screen, int8 rescore) with norm bounds](dead_ends/decode_kernels_and_lmhead.md#32-certified-two-stage-lmhead-stc2-screen-int8-rescore-with-norm-bounds) | `decode_kernels_and_lmhead` |
| 33 | [Reading lm_head outlier channels first to start plane elimination earlier](dead_ends/decode_kernels_and_lmhead.md#33-reading-lmhead-outlier-channels-first-to-start-plane-elimination-earlier) | `decode_kernels_and_lmhead` |
| 34 | [Rescheduling the dense int8 decode GEMV for bandwidth](dead_ends/decode_kernels_and_lmhead.md#34-rescheduling-the-dense-int8-decode-gemv-for-bandwidth) | `decode_kernels_and_lmhead` |
| 35 | [Uniform int4 for the dense decode weights](dead_ends/rate_allocation_and_dense.md#35-uniform-int4-for-the-dense-decode-weights) | `rate_allocation_and_dense` |
| 36 | [Free channel permutation plus sequency-ordered Walsh water-filling for Qwen4 weights](dead_ends/trellis_and_codebooks.md#36-free-channel-permutation-plus-sequency-ordered-walsh-water-filling-for-qwen4-weights) | `trellis_and_codebooks` |
| 37 | [Per-block Hadamard seed selection for uniform dense int4](dead_ends/rate_allocation_and_dense.md#37-per-block-hadamard-seed-selection-for-uniform-dense-int4) | `rate_allocation_and_dense` |
| 38 | [Additive four-level STC2 magnitude tables for five-plane bit-plane GEMV](dead_ends/trellis_and_codebooks.md#38-additive-four-level-stc2-magnitude-tables-for-five-plane-bit-plane-gemv) | `trellis_and_codebooks` |
| 39 | [Uniform per-row symmetric 5-bit and 6-bit for the dense decode weights](dead_ends/rate_allocation_and_dense.md#39-uniform-per-row-symmetric-5-bit-and-6-bit-for-the-dense-decode-weights) | `rate_allocation_and_dense` |
| 40 | [Gated RMSNorm folded into the GDN out_proj int8 GEMV prologue](dead_ends/decode_kernels_and_lmhead.md#40-gated-rmsnorm-folded-into-the-gdn-outproj-int8-gemv-prologue) | `decode_kernels_and_lmhead` |
| 41 | [Hierarchical (tree) lm_head with certified bounds, and cheaper draft heads](dead_ends/decode_kernels_and_lmhead.md#41-hierarchical-tree-lmhead-with-certified-bounds-and-cheaper-draft-heads) | `decode_kernels_and_lmhead` |
| 42 | [lm_head cells: cutting oversized k-means cells without re-clustering](dead_ends/decode_kernels_and_lmhead.md#42-lmhead-cells-cutting-oversized-k-means-cells-without-re-clustering) | `decode_kernels_and_lmhead` |
| 43 | [Two-branch mid-confidence tree verification over linear adaptive MTP depth](dead_ends/decode_kernels_and_lmhead.md#43-two-branch-mid-confidence-tree-verification-over-linear-adaptive-mtp-depth) | `decode_kernels_and_lmhead` |
| 44 | [Pillar 3 rejected exact intra-layer kernels (4-block MoE epilogue+norm, 82-block prep, transposed WU, 32/64-block router)](dead_ends/decode_kernels_and_lmhead.md#44-pillar-3-rejected-exact-intra-layer-kernels-4-block-moe-epiloguenorm-82-block-prep-transposed-wu-3264-block-router) | `decode_kernels_and_lmhead` |
| 45 | [Uniform rotated int4 (RHT-128, RTN) on hyper-connection weights (`WD`, `WU`)](dead_ends/rate_allocation_and_dense.md#45-uniform-rotated-int4-rht-128-rtn-on-hyper-connection-weights-wd-wu) | `rate_allocation_and_dense` |
| 46 | [Unique-expert CTA grouping for multi-token routed bit-plane GEMV (`patches/stc2_bitplane_grouped.cu`)](dead_ends/decode_kernels_and_lmhead.md#46-unique-expert-cta-grouping-for-multi-token-routed-bit-plane-gemv-patchesstc2_bitplane_groupedcu) | `decode_kernels_and_lmhead` |
| 47 | [`hyper_tc_multi` (`SK=16`) and maskless `attn_verify_multi` in single-token `T=1` decode](dead_ends/decode_kernels_and_lmhead.md#47-hyper_tc_multi-sk16-and-maskless-attn_verify_multi-in-single-token-t1-decode) | `decode_kernels_and_lmhead` |
| 48 | [Calibrated 5.125-bit `GPTQ+RHT int5` and 3-level `mixalloc_4_6_8` on Qwen4 dense projections](dead_ends/rate_allocation_and_dense.md#48-calibrated-5125-bit-gptqrht-int5-and-3-level-mixalloc_4_6_8-on-qwen4-dense-projections-vs-data-free-int6rot_rtn-and-int8) | `rate_allocation_and_dense` |
| 49 | [DSpark block-5 speculative decode on disk-streamed DeepSeek-V4.1 `stc2-2.19` (SATA SSD host)](dead_ends/decode_kernels_and_lmhead.md#49-dspark-block-5-speculative-decode-on-disk-streamed-deepseek-v41-stc2-219-sata-ssd-host) | `decode_kernels_and_lmhead` |
| 50 | [DeepSeek-V4.1 `stc-1.0` (0.8 bpe Gibbs-rANS routed experts, 2.5 bpe dense) as the fast full-expert tier](dead_ends/rate_allocation_and_dense.md#50-deepseek-v41-stc-10-08-bpe-gibbs-rans-routed-experts-25-bpe-dense-as-the-fast-full-expert-tier) | `rate_allocation_and_dense` |
| 51 | [Static resident-set expert pruning and cold-tail skipping on DeepSeek-V4.1 `stc2-2.19`](dead_ends/rate_allocation_and_dense.md#51-static-resident-set-expert-pruning-and-cold-tail-skipping-on-deepseek-v41-stc2-219) | `rate_allocation_and_dense` |
| 52 | [Per-block norm-based variable-rate allocation and shared rotation on RHT-128 STC2 weights](dead_ends/rate_allocation_and_dense.md#52-per-block-norm-based-variable-rate-allocation-and-shared-rotation-on-rht-128-stc2-weights) | `rate_allocation_and_dense` |
| 53 | [Cross-expert gauge-aligned centroid / SVD quotient coding on Qwen4 and DeepSeek-V4.1](dead_ends/trellis_and_codebooks.md#53-cross-expert-gauge-aligned-centroid--svd-quotient-coding-on-qwen4-and-deepseek-v41) | `trellis_and_codebooks` |
| 54 | [Bare fixed-rate $D_4$ and $E_8$ spherical-shell lattice quantization at $R \le 2.5$ bpw](dead_ends/trellis_and_codebooks.md#54-bare-fixed-rate-d4-and-e8-spherical-shell-lattice-quantization-at-r-le-25-bpw) | `trellis_and_codebooks` |
| 55 | [Per-survivor reduced-state Viterbi (RSSE) as the cheap offline encoder for long-window F2BP](dead_ends/trellis_and_codebooks.md#55-per-survivor-reduced-state-viterbi-rsse-as-the-cheap-offline-encoder-for-long-window-f2bp) | `trellis_and_codebooks` |
| 56 | [Old-tap fine-plane masks to tighten FutureBound](dead_ends/trellis_and_codebooks.md#56-old-tap-fine-plane-masks-to-tighten-futurebound) | `trellis_and_codebooks` |
| 57 | [Direct multi-bit uncoded-coset (R=3,4) and sign-antipodal F2BP codecs over minimal-stage F2BP-{1,2}](dead_ends/trellis_and_codebooks.md#57-direct-multi-bit-uncoded-coset-r34-and-sign-antipodal-f2bp-codecs-over-minimal-stage-f2bp-12) | `trellis_and_codebooks` |
| 58 | [Weight-only MoE routing proxies (`p_iso`, router/expert weight norms) for intra-layer expert rate allocation](dead_ends/rate_allocation_and_dense.md#58-weight-only-moe-routing-proxies-p_iso-routerexpert-weight-norms-for-intra-layer-expert-rate-allocation) | `rate_allocation_and_dense` |
| 59 | [High-rate promotion, spherical trellis R6/R7, and p_self routing allocation above 38 GB on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#59-high-rate-promotion-spherical-trellis-r6r7-and-p_self-routing-allocation-above-38-gb-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 60 | [Expert-selective lossless allocation instead of an exact prefix above 38 GB on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#60-expert-selective-lossless-allocation-instead-of-an-exact-prefix-above-38-gb-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 61 | [Intermediate hybrid lossless-prefix schedules at 55 to 61.4 GB on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#61-intermediate-hybrid-lossless-prefix-schedules-at-55-to-614-gb-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 62 | [Mid-size sub-lossless Engram rows, seed selection, and depth-graded tail rates on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#62-mid-size-sub-lossless-engram-rows-seed-selection-and-depth-graded-tail-rates-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 63 | [Router-metric eigenbasis split quantization of Engram rows on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#63-router-metric-eigenbasis-split-quantization-of-engram-rows-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 64 | [Shorter-context evaluation as a fix for the local BF16 routing-divergence floor on Qwen4-35B-A3B](dead_ends/trellis_and_codebooks.md#64-shorter-context-evaluation-as-a-fix-for-the-local-bf16-routing-divergence-floor-on-qwen4-35b-a3b) | `trellis_and_codebooks` |
| 65 | [Oversized exact prefix (`K >= 10..12`) starving the lossy tail at the 51 to 52 GB Q6 tier](dead_ends/trellis_and_codebooks.md#65-oversized-exact-prefix-k--1012-starving-the-lossy-tail-at-the-51-to-52-gb-q6-tier) | `trellis_and_codebooks` |
| 66 | [Weight-space low-rank factorization (`W = U V`) on Qwen4 dense and hyper-connection weights](dead_ends/rate_allocation_and_dense.md#66-weight-space-low-rank-factorization-w--u-v-on-qwen4-dense-and-hyper-connection-weights) | `rate_allocation_and_dense` |
| 67 | [Unique-expert CTA grouping on F2BP routed experts at `T = 8`](dead_ends/decode_kernels_and_lmhead.md#67-unique-expert-cta-grouping-on-f2bp-routed-experts-at-t--8) | `decode_kernels_and_lmhead` |
| 68 | [Scalar `__popc` and register XOR-sign-flip decoding for F2BP-KV attention](dead_ends/decode_kernels_and_lmhead.md#68-scalar-__popc-and-register-xor-sign-flip-decoding-for-f2bp-kv-attention) | `decode_kernels_and_lmhead` |
| 69 | [Sweep-picked soft-boundary routing scale `rb_0.03` as an optimum and as a Top-1 lever on Solver-34G](dead_ends/trellis_and_codebooks.md#69-sweep-picked-soft-boundary-routing-scale-rb_003-as-an-optimum-and-as-a-top-1-lever-on-solver-34g) | `trellis_and_codebooks` |
| 70 | [Linear error-energy recursion (`rho = 1`, isotropic transfer) as the online noise scale for calibrated routing](dead_ends/trellis_and_codebooks.md#70-linear-error-energy-recursion-rho--1-isotropic-transfer-as-the-online-noise-scale-for-calibrated-routing) | `trellis_and_codebooks` |
| 71 | [Two or three fixed table passes for empirical-table ECTCQ, and hand-paired (delta, lam) rate tables](dead_ends/trellis_and_codebooks.md#71-two-or-three-fixed-table-passes-for-empirical-table-ectcq-and-hand-paired-delta-lam-rate-tables) | `trellis_and_codebooks` |
| 72 | [Second-order Fisher sensitivities (isotropic noise probes) as allocation weights for top-k MoE](dead_ends/rate_allocation_and_dense.md#72-second-order-fisher-sensitivities-isotropic-noise-probes-as-allocation-weights-for-top-k-moe) | `rate_allocation_and_dense` |
| 73 | [Sequential warp-rANS decode for speculative verification on RTX 3090](dead_ends/decode_kernels_and_lmhead.md#73-sequential-warp-rans-decode-for-speculative-verification-on-rtx-3090) | `decode_kernels_and_lmhead` |
| 74 | [Scalar uniform quantization after K-FAC, two-sided RHT, and Fisher allocation on Muse-Glimmer-1.5-30B](dead_ends/rate_allocation_and_dense.md#74-scalar-uniform-quantization-after-k-fac-two-sided-rht-and-fisher-allocation-on-muse-glimmer-15-30b) | `rate_allocation_and_dense` |
| 75 | [Per-weight IMUL-hash bitshift trellis and 6-plane GF(2) FP16-reconstructed bit-plane trellis on RTX 3090](dead_ends/trellis_and_codebooks.md#75-per-weight-imul-hash-bitshift-trellis-and-6-plane-gf2-fp16-reconstructed-bit-plane-trellis-on-rtx-3090) | `trellis_and_codebooks` |
| 76 | [Scalar 128-thread GQA attention kernel (`gqa_attn_b16_bf16`) vs bucketed PyTorch SDPA (`M_SEQ = 512, 2048`)](dead_ends/decode_kernels_and_lmhead.md#76-scalar-128-thread-gqa-attention-kernel-gqa_attn_b16_bf16-vs-bucketed-pytorch-sdpa-m_seq--512-2048) | `decode_kernels_and_lmhead` |
| 77 | [Two-stage residual 2.0+2.0 bpw Trellis2D vs single-stage byte-aligned 4.0 bpw (`S=4, Br=256`)](dead_ends/trellis_and_codebooks.md#77-two-stage-residual-2020-bpw-trellis2d-vs-single-stage-byte-aligned-40-bpw-s4-br256) | `trellis_and_codebooks` |
| 78 | [DFlash-2 `CandidateSelector` over softcapped logits and 1D chain tail slots (`pos 10..15`)](dead_ends/decode_kernels_and_lmhead.md#78-dflash-2-candidateselector-over-softcapped-logits-and-1d-chain-tail-slots-pos-1015) | `decode_kernels_and_lmhead` |
| 79 | [Quantizing the DFlash-2 drafter to 2.0 bpw (`0.88 GB`) vs 3.0 bpw (`1.21 GB`)](dead_ends/decode_kernels_and_lmhead.md#79-quantizing-the-dflash-2-drafter-to-20-bpw-088-gb-vs-30-bpw-121-gb) | `decode_kernels_and_lmhead` |
| 80 | [Fusing `silu*mul` and `sigmoid*mul` into `perm_k`-scattered `rht_pre_gemm_bf16` and raising `nt_k` to 1024](dead_ends/decode_kernels_and_lmhead.md#80-fusing-silumul-and-sigmoidmul-into-perm_k-scattered-rht_pre_gemm_bf16-and-raising-nt_k-to-1024) | `decode_kernels_and_lmhead` |
| 81 | [GDP scan look-ahead double buffering, and multi-threaded or pinned weight upload, on RTX 3090](dead_ends/decode_kernels_and_lmhead.md#81-gdp-scan-look-ahead-double-buffering-and-multi-threaded-or-pinned-weight-upload-on-rtx-3090) | `decode_kernels_and_lmhead` |
| 82 | [Fusing the 1024-point RHT prologue into the NemoChonk wide residual step](dead_ends/decode_kernels_and_lmhead.md#82-fusing-the-1024-point-rht-prologue-into-the-nemochonk-wide-residual-step) | `decode_kernels_and_lmhead` |
| 83 | [Fusing RoPE and KV store into the QKV GEMVs, and the final RMSNorm into `lm_head`, on Apple M5](dead_ends/decode_kernels_and_lmhead.md#83-fusing-rope-and-kv-store-into-the-qkv-gemvs-and-the-final-rmsnorm-into-lm_head-on-apple-m5) | `decode_kernels_and_lmhead` |
| 84 | [Four ways to speed up the packed prefill kernels on Apple M5](dead_ends/decode_kernels_and_lmhead.md#84-four-ways-to-speed-up-the-packed-prefill-kernels-on-apple-m5) | `decode_kernels_and_lmhead` |
| 85 | [Four ways to run a 16-token batch of Muse Glimmer on Apple M5](dead_ends/decode_kernels_and_lmhead.md#85-four-ways-to-run-a-16-token-batch-of-muse-glimmer-on-apple-m5) | `decode_kernels_and_lmhead` |
| 86 | [Converting a trained model to another execution format, and the fixed `TREE16` draft tree](dead_ends/decode_kernels_and_lmhead.md#86-converting-a-trained-model-to-another-execution-format-and-the-fixed-tree16-draft-tree) | `decode_kernels_and_lmhead` |
| 87 | [Cheaper decoding in the 16-token weight product on Apple M5](dead_ends/decode_kernels_and_lmhead.md#87-cheaper-decoding-in-the-16-token-weight-product-on-apple-m5) | `decode_kernels_and_lmhead` |
| 88 | [Decoding packed K4V2 rows inside the attention kernel on Apple M5](dead_ends/decode_kernels_and_lmhead.md#88-decoding-packed-k4v2-rows-inside-the-attention-kernel-on-apple-m5) | `decode_kernels_and_lmhead` |
| 89 | [K4V2 keys and values within the Metal parity limits](dead_ends/kv_and_transforms.md#89-k4v2-keys-and-values-within-the-metal-parity-limits) | `kv_and_transforms` |
| 90 | [One attention block of 128 query rows for every head size](dead_ends/decode_kernels_and_lmhead.md#90-one-attention-block-of-128-query-rows-for-every-head-size) | `decode_kernels_and_lmhead` |
| 91 | [Atomic FP32 additions for the parts of a split product](dead_ends/decode_kernels_and_lmhead.md#91-atomic-fp32-additions-for-the-parts-of-a-split-product) | `decode_kernels_and_lmhead` |
| 92 | [A kernel of our own in place of the cuBLAS int8 product for prompts](dead_ends/decode_kernels_and_lmhead.md#92-a-kernel-of-our-own-in-place-of-the-cublas-int8-product-for-prompts) | `decode_kernels_and_lmhead` |
| 93 | [More bits outside the experts of Qwen4-35B-A3B at 2-bit experts](dead_ends/rate_allocation_and_dense.md#93-more-bits-outside-the-experts-of-qwen4-35b-a3b-at-2-bit-experts) | `rate_allocation_and_dense` |

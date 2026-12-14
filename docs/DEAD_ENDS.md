# Verified Dead-Ends and Obstructions

This log records every candidate mechanism tested during the development of the OPQuant framework that failed theoretically or empirically on RTX 3090 benchmarks, together with the exact mathematical cause.

## 1. Nonlinear Radial Companding in Dimension $m \ge 2$
* **Idea:** Apply a monotone radial warp $\phi(x) = \frac{g(\|x\|)}{\|x\|} x$ before $E_8 / q E_8$ Voronoi quantization to absorb $\chi_8$ block-norm dynamic range at fixed radix $q$.
* **Measured result:** Hits a numerical Euler-Lagrange floor of $1.823\times$ (`+2.61 dB`) above Shannon's bound on $\mathcal{N}(0, I_8)$, trailing fixed-$\Delta$ Rank-WF $E_8$ (`+1.60` to `+1.72 dB`) and $\Lambda_{16}$ (`+1.33` to `+1.57 dB`).
* **Exact cause (proved in `OPQ/LatticePacking.lean`, `conformal_radial_companding_obstruction`):** In $m \ge 2$, the inverse Jacobian $D\phi^{-1}$ has radial singular value $\sigma_r = 1/g'(r)$ (multiplicity $1$) and tangential singular value $\sigma_t = r/g(r)$ (multiplicity $m - 1$). By weighted spectral AM-GM, cell-averaged distortion strictly exceeds $|\det D\phi|^{-2/m}$ whenever $\sigma_r \neq \sigma_t$; any bounded map bends downward ($g'(r) \ll g(r)/r$) and squashes Voronoi cells into radial pancakes.

## 2. Single-Stage RHT on 1-Sparse Outlier Layers
* **Idea:** Use 1-stage $H \Sigma_1$ instead of 2-stage $H \Sigma_2 H \Sigma_1$ before Rank-WF $E_8$ on models with single-channel Key spikes (`Qwen3-4B` Layer 0).
* **Measured result:** Layer 0 Key NMSE degrades $8.0\times$ (`0.01195` vs. `0.00149` under 2-stage RHT).
* **Exact cause (proved in `OPQ/ConformalSymmetry.lean`, `two_stage_rht_spike_fourth_moment`):** Under 1-stage RHT, a 1-sparse unit spike maps to deterministic flat block norms $\|y_B^{(1)}\|_2^2 = m / D$ (variance $0$), violating the $\chi_m$ order-statistic distribution expected by Rank-WF and overloading the smallest radix bin. A second stage restores Haar-like fourth-moment block variance to within $1 + 2/D$.

## 3. Static Metric-Whitened Fixed-Radix $E_8$ Keys (`metric-transform-coding`)
* **Idea:** Fit per-head static whitening $A = V^\top L^\top$ on $(\Sigma_K, M_Q)$ and allocate static offline $E_8$ radices across descending 8D eigen-blocks (`benchmarks/bench_metric_transform_kv.py`).
* **Measured result (`metric_transform_kv_3090.json`, 4 exact sinks):** Despite `+6.0` to `+7.2 dB` Gaussian high-rate headroom (`kv_headroom_oos_*_3090.json`), end-to-end 8K WikiText KL worsened sharply on both models:
  * `Qwen3-4B` (`3.56b`): `0.04840` ($\alpha=0$) / `0.02465` ($\alpha=0.8$) vs. `0.01466` baseline.
  * `Llama-3.1-8B` (`3.61b`): `0.02759` ($\alpha=0$) / `0.01264` ($\alpha=0.8$) vs. `0.00952` baseline.
* **Exact causes:** (a) Normalizing each token by Mahalanobis energy $\sqrt{\mathrm{mean}(y_i^2 / \lambda_i)}$ blows up when out-of-sample spikes hit tiny trailing $\lambda_i$ assigned `q = 1`; (b) contiguous 8D eigen-blocks are anisotropic ($\lambda_0 \gg \lambda_7$), violating $\mathcal{K}_{\text{iso}} = 1$ inside $E_8$; (c) static offline radices clip heavy-hitter tokens; and (d) unweighted $M_Q = \frac{1}{T}\sum q_t q_t^\top$ mismatches the true second-order softmax KL metric $M_{\text{attn}} = \sum_t (1 - \|p_t\|_2^2) q_t q_t^\top$.

## 4. Static 2-Band KLT (`64 + 64`) with Separate Per-Band Scales
* **Idea:** Fix all four defects above by partitioning centered Keys into two orthogonal KLT bands (`64 + 64`), applying intra-band 2-stage RHT, independent per-band RMS normalization, and per-band Rank-WF $E_8$ (`band_isotropic_factorization` + `intra_band_orthogonal_metric_invariance`).
* **Measured result (`Qwen3-4B`, `3.54b`, 0 exact sinks):** `WT8K KL = 0.01997` (vs. `0.01802` full-head baseline), `GSM4K KL = 0.01471` (vs. `0.01328`), despite $\mathcal{K}_{\text{between}} = 1.82\times$.
* **Exact cause:** Paying a second FP16 scale (`+0.125` bpe) costs $4^{0.125} = 1.189\times$ distortion, halving blocks per band ($16 \to 8$) increases combinatorial Rank-WF overhead, and static band budgets still cannot adapt when mixture/heavy-hitter tokens shift energy into band 1.

## 5. Schur-Horn Block-8 KLT + Rank-WF $E_8$ + $s_{\text{ip}}$ on Unbiased Inner-Product Search
* **Idea:** Apply strictly orthogonal block-8-isotropized KLT $(I_{192} \otimes H_8^{(2)}) U^\top$ on `OpenAI3-1536` ($\mathcal{K}(\Sigma) = 2.99\times$, $+4.76$ dB) with per-vector Rank-WF $E_8$ and $s_{\text{ip}}$ to capture spectral decay with zero extra scale bits.
* **Measured result (`OpenAI3-1536`, 100K train / 1K query):** `D_prod = 4.407e-5` (`2.71b`, `bias = -1.96e-3`) and `1.291e-5` (`3.78b`, `bias = -7.26e-4`), roughly `3x` worse distortion and `100x` worse high-IP bias than full-space rotation.
* **Exact cause:** `s_ip` unbiasedness requires Householder rotational symmetry (`householder_reflection_unbiased_ip`). In a fixed KLT basis, residual error $e_\perp$ concentrates in the same principal subspace as queries, breaking isotropic error cancellation.

## 6. Un-Regularized Per-Head Single-Pass Fisher Allocation (`2 * L * H_kv`)
* **Idea:** Refine macro-scale Fisher bit allocation from $2L$ layer-tensors to $2 L H_{\text{kv}}$ per-head tensors.
* **Measured result (`Llama-3.1-8B`, 8K WikiText-103):** `KL = 0.09019` (`3.125b`) and `0.04803` (`3.625b`), far worse than layer-level Fisher (`0.02421` and `0.01254`) and uniform layers (`0.03559` and `0.01533`).
* **Exact cause:** Single-pass gradient estimates on 256 tokens exhibit high per-head variance (`2.22x` K / `3.14x` V AM/GM dispersion), causing discrete radix snapping to starve critical heads.

## 7. Box-Bounded Uniform Rank-WF TCQ and High-Rate ($R \ge 4$) Scalar-Level TCQ
* **Idea:** Combine uniform-step algebraic cosets `[-2K*Delta, +2K*Delta]` per coordinate with 8D block-norm Rank-WF in TCQ, or push scalar-level non-uniform TCQ to $R = 4$.
* **Measured result ($\mathcal{N}(0, I_{128})$, `S = 64`):** Uniform-step Rank-WF TCQ stalls at `+2.68 dB` (`~3b`) and `+3.34` to `+4.48 dB` (`~4b`); scalar-level LBG-TCQ beats $E_8$'s `+1.38 dB` limit at `R = 1` (`+0.39 dB`), `R = 2` (`+0.89 dB`), and `R = 3` (`+1.27 dB`), then crosses over to `+1.97 dB` at `R = 4`.
* **Exact cause:** Independent per-coordinate box limits form a hypercube $[-A, A]^8$ rather than a Voronoi ball (losing $63.0\times$ volume in 8D), while scalar-level TCQ's shaping gap converges to 1D Panter-Dite (`+2.81 dB`) as $R \to \infty$, making **Conformal TCQ** optimal for low-to-mid rates ($R \in \{1, 2, 3\}$) and **Conformal Nested-Lattice Rank-WF ($\Lambda_{16}$ / $E_8$)** optimal for mid-to-high rates ($R \ge 3$).

## 8. KLT Dimension Rotation for Block-Scalar Quantizers
* **Idea:** Replace FWHT by per-(layer,head) KLT eigenbasis rotation estimated from calibration KV, harvesting the eigenvalue AM/GM gain (measured 2.14x K-post, 3.13x K-pre) under block-32 q4_0 / V2 scalar coding.
* **Measured result (Qwen3-4B dump, split-half held-out tokens):** KLT is *worse* than FWHT at matched rate: MSE ratios KLT/FWHT = 1.24x (K-post block32) to 2.3x (K-post block128-scale), 1.49x--3.4x (K-pre), 1.75x (V2). FWHT beats identity by 1.57--2.16x.
* **Exact cause:** Transform-coding gain AM/GM(eigenvalues) is realizable only with per-coordinate variable rates. Block-uniform scalar coding cannot express it: KLT concentrates energy into leading coordinates, exploding the block scale and crushing trailing coordinates. FWHT equalizes (measured diag AM/GM 1.01), which is the matched partner of uniform-rate coding. For rotation-invariant vector quantizers the transform defect is identically 1 (`pareto_wall_orthogonal_invariant`), so KLT has no regime left in the deployed stack. Kept only as the diagonalisation reference in `gain_factorization` / `scalar_allocation_attains_diagGM`.

## 9. Exact Top-$k$ Indexer Preservation by Per-Row Q8 at Scale
* **Idea:** Preserve the exact sparse-attention block selection at 1M tokens using per-row Q8 pooled indexer keys (132 B/block), invoking `idx_q8_preserves_ranking` (margin $>2\varepsilon$).
* **Measured/derived result:** Boundary gap decays as $1/\sqrt{\ln M}$ (order statistics, $E[\mathrm{gap}]\approx\sigma/(M\varphi(z_p))$). At $N=1$M the required $\varepsilon/\sigma=0.000307$ falls short of typical Q8 error by 26x (proved bound: 1142x); crossover only at $M^*\approx543$ blocks where selection is vacuous. Expected crossings ~13 of 512 blocks, all near-ties within ~0.008$\sigma$.
* **Exact cause:** The margin hypothesis of `idx_q8_preserves_ranking` is false in the sparse regime at every large $N$; there is no cliff and no recovery at larger $N$. Selection quality is unaffected to second order (near-tie swaps), but exactness would need shortlist-plus-rescore with resident exact keys. Deterministic core formalized in `OPQ/MarginLaw.lean`; law + protocol in `docs/results-marginlaw.md`.

## 10. Token-Haar on Values
* **Idea:** Apply token-axis Haar block allocation to V (as for K) at block 4/16.
* **Measured result (Qwen3 dump):** Direct V2+Haar4 gain under FWHT = 1.001x (continuous-model upper bound with reallocation 1.115x, not realizable in fixed 2-bit V2). K-post by contrast: 2.53x pooled MSE at block 4 conditional on FWHT (0.67 bits/elem), interaction factor $I=0.72$ vs identity domain.
* **Exact cause:** Adjacent-token correlation is a K-side phenomenon (post-RoPE cosine median 0.83 vs V 0.43; V lag-1 pooled gain 1.16 at block 4). Haar on V buys ~0.08 bits/elem at best on one tensor only. K-only block-4 is the qualified go; V stays independent-token. See `docs/results-tokenhaar-sim.md`.

## 11. Unshrunk Fisher Allocation ($p=1$) on Noisy Single-Pass $\hat\gamma$
* **Idea:** Apply the noiseless theorem-optimal exponent $p=1$ to single-pass Fisher sensitivity estimates (1,025 validation tokens).
* **Measured result (track 3 regeneration, both models):** $p=1$ degrades every Fisher point vs $p=0.5$ on both WT8K and GSM4K KL (12/12 comparisons, up to +0.0145 KL), beyond the ±0.004 run-noise floor measured on uniform entries.
* **Exact cause:** $\hat\gamma$ log-noise makes full-strength offsets chase estimation error. The deterministic worst-case bound is linear in $p$ (`shrinkage_regret_bound`: bang-bang), so interior shrinkage justification is distributional: finite-support sign-noise analysis (`OPQ/Shrinkage.lean`) gives convex expected ratio with Wiener surrogate minimizer $p^*=\sigma^2/(\sigma^2+\tau^2)$, $\tau^2=\varepsilon^2(1-1/L)$. Empirically $p^*=0.5$ at current estimator variance. `$p$` is now an explicit required parameter. Split-half/Wiener derivation from measured probe variance is done (`docs/results-pstar.md`): sampling-only $p^*$ is 0.49 (Qwen3) / 0.95 (Llama), but direct KL validation retains scalar $p=0.5$ — Fisher-proxy bias dominates sampling noise for Llama.

## 12. Searched Trellis Transversals (Random Permutation / Bitshift / Alternative Taps / Time-Varying Parity)
* **Idea:** The master theorem holds for any regular trellis, so search parity/next-state tables (all 192 valid LFSR tap pairs at ν=4, 120 random-permutation trellises, bitshift trellises, parity variants, sampled ν=5..10 pairs, time-varying per-step parity masks) for a better packing constant at identical cardinality/rate; also test an exact Lagrangian encoder replacing radius+overflow-shrink.
* **Measured result (D=128, paired vs deployed Ungerboeck):** bitshift trellises +0.67 dB, best random permutation +0.07 dB, median valid LFSR +0.18 dB at ν=4; time-varying parity all +0.07..+0.35 dB; Lagrangian encoder ±0.006 dB. At deployed ν=4/6, searched taps gain ≤0.011 dB (not adopted). At ν=8, searched taps (161,26) beat Ungerboeck ν=8 taps by 0.031–0.046 dB at every rate R=1..5 (adopted for the synthetic track only). Best-found packing keeps decaying ν=8→10 (fresh 0.2347→0.2109 dB vs deployed ν=6 0.2835), diminishing.
* **Exact cause:** The feedback-LFSR structure is load-bearing (state mixing determines packing), but tap choice within the family is second-order at ν=4/6 where channel-coding polynomials already sit in the top cluster; at ν=8 those polynomials are packing-poor, hence the searched-tap gain. The earlier ν≥6 "saturation" reading was a baseline-tap artifact. Deployment beyond ν=6 is blocked by the S≤64 Triton kernel (fallback encoder 118× slower at ν=8, 387× at ν=10, warm-measured). Full record: `docs/results-trellis-search.md` (stages 1–6).

## 13. Iterative WAVA Tail-Biting Encoder (Approximate Closed-Loop Search)
* **Idea:** Avoid the exact cyclic DP (loop over all $s_0$) by wrap-around Viterbi: doubled sequence or iterative initial-state passes, pinned $s_0=s_D=0$ fallback on misses.
* **Measured result (ν=6, paired):** iterative-init WAVA hit rates 0.72 (2 passes) / 0.84 (3 passes) at D=128/R3, but net gap is *worse than base* with pinned fallback (+0.331 vs +0.284 dB at R3) and WAVA-3+exact-on-miss hybrid captures only ~1/3 of exact TB gain (0.2513 vs exact 0.1862 dB). Doubled-sequence WAVA-2 hit rate only 0.27.
* **Exact cause:** WAVA hit paths are closed but suboptimal among closed paths, and pinned-fallback misses carry both boundary constraints; the exact cyclic optimum requires minimising over all initial states. The tail-biting *codebook* itself is a large win (exact encoder: −0.10…−0.17 dB, `docs/results-tailbiting.md`; formalized in `OPQ/TailBiting.lean`) — only the approximate encoder is a dead end. Kernel work must implement exact $s_0$-loop DP, not WAVA.

## 14. Two-Tier Sparse-to-Sphere on Mid/Deep KV Caches and Dense Embeddings
* **Idea:** Split each vector online into top-$k$ active coordinates (encoded on a $k$-sphere) and remaining $D-k$ bulk coordinates (encoded on a $(D-k)$-sphere) with exact combinatorial support-mask bits $H_2(k/D)$ and reverse water-filling across the two spheres.
* **Measured result (Qwen3-4B KV caches $D=128$ and OpenAI3-1536 $D=256$, $R \in \{2.0, 3.0\}$, $\nu=6$):** Beats dense STCQuant only on outlier-heavy L0 Keys (`2.02x` at $R=2$, `2.07x` at $R=3$) and L0 Values (`1.15x–1.20x`), while degrading mid/deep layers (`L12` Values `0.89x`, `L35` Keys `0.92x`, `L35` Values `0.85x`) and `OpenAI3-1536` (`0.78x–0.79x`).
* **Exact cause:** Exact two-tier dominance requires $\mathcal{G}_{\text{flow}}(\rho, \eta) \cdot 4^{-H_2(\rho)} > 1$. Dense embeddings and mid/deep KV heads are too close to isotropic for energy compaction to pay back the support-mask entropy tax $4^{H_2(\rho)}$. By contrast, the exact same mechanism yields `1.43x–8.88x` (unstructured) and `1.36x–5.15x` (structured `1:16`/`2:32`) on post-SiLU MLP activations.

## 15. Cholesky-Schur Block Water-Filling in LDLQ (`WF-LDLQ-STC`) at Finite Calibration $T$
* **Idea:** Exploit STCQuant's continuous-rate support to allocate reverse-water-filling rates $R_b = R + \frac{1}{2}\log_2(\sigma_b^2 / \mathrm{GM}(\sigma^2))$ across the $n/128$ Cholesky blocks of $H_{\text{rot}} = Q^\top H_{\text{cal}} Q$ in LDLQ weight quantization.
* **Measured result (Qwen3-4B `gate_proj`, $R=2.0$ b/w, full-rank $T_{\text{cal}}=4096 > n=2560$, disjoint held-out $T_{\text{test}}=2048$ WikiText-103):** Appears `4.9x–10.0x` better in-sample on $H_{\text{cal}}$ (`0.00237` vs `0.01646` on L0), but degrades out-of-sample on every layer (`0.02331` vs `0.01646`, `0.71x–0.94x` vs uniform `LDLQ + STCQuant`).
* **Exact cause:** Finite-sample covariance estimation noise (Marchenko-Pastur shrinkage) artificially suppresses trailing Cholesky Schur complements in $H_{\text{cal}}$; starving trailing blocks to `~1.0` bit overfits the empirical null space and explodes when unseen test tokens project onto those directions. Uniform-rate `Q_butterfly + LDLQ + STCQuant` is minimax-robust out-of-sample.

## 16. Diagonal-Only Input Energy-Flow Scaling (`Diag + STCQuant`) on MLP Weights
* **Idea:** Scale columns of $W$ by $d_j = \sqrt{H_{jj}}$ (AWQ/SmoothQuant style, absorbed offline into RMSNorm with zero runtime overhead) before block-128 STCQuant.
* **Measured result (Qwen3-4B `gate_proj`, $R=2.0$ b/w):** `0.86x–1.14x` vs plain STCQuant across L0, L12, L24, L35.
* **Exact cause:** $\mathrm{AM}/\mathrm{GM}(\mathrm{diag}(H))$ is only `1.28x–3.35x`, whereas full-matrix $\mathrm{AM}/\mathrm{GM}(\lambda_H)$ is `1,756x–3,349x`. Input activation energy flow is subspace-correlated (off-diagonal), not axis-aligned; capturing it requires full Cholesky/LDLQ error feedback.

## 17. Gate-Only Pre-Multiply Sparse Skip (`|SiLU(W_gate x)|` Before `up_proj`)
* **Idea:** Threshold on `|SiLU(W_gate x)|` alone across all 36 layers of `Qwen3-4B-Instruct-2507` to skip reading both `up_proj` rows and `down_proj` columns simultaneously (saving 50% of all linear weight traffic).
* **Measured result (Qwen3-4B, held-out WikiText-103 and GSM8K, 2048 tokens):** `50%` gate-only skip yields `WT KL = 0.25262` (`10.43` PPL, `79.14%` Top-1) and `GSM KL = 0.19329`; `65%` skip yields `WT KL = 0.69303` (`15.19` PPL, `67.02%` Top-1) — `15x–19x` worse KL than post-multiply `down_proj`-only skip (`0.01301` at `50%`, `0.04421` at `65%`).
* **Exact cause:** Unlike `ReLU`, `SiLU` has a smooth non-zero negative lobe and `up_proj` carries high dynamic range, so moderate `|SiLU(gate_j)|` multiplied by large `|up_j|` carries substantial output energy. Sparse HBM skipping belongs strictly after `SiLU(gate) * up` on `down_proj` only.
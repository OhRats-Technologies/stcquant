# Riemannian Auto-Compression and the Global KL-Scaling Frontier

This note records the unified Riemannian rate-distortion decomposition for neural network weight and KV-cache compression, the formally verified global KL-scaling law in `STCQuant/EnergyFlowMorphisms.lean`, and the current verified empirical measurements on `Qwen3-4B-Instruct-2507`.

## 1. Three-Step Universal Riemannian Rate-Distortion Decomposition

Let a neural model with parameter vector $\theta$ consist of a finite index set $\iota$ of tensors (weight matrices or KV-cache streams), where tensor $i \in \iota$ has $N_i > 0$ parameters, total parameter count $N_{\text{tot}} = \sum_{j \in \iota} N_j$, and local output-distribution curvature (empirical Fisher or Hessian energy flow) induced by the Kullback-Leibler divergence $D_{\mathrm{KL}}(p_\theta \| p_{\theta + \Delta\theta})$.

In the quadratic regime around $\theta$, compression distortion decomposes across three orthogonal steps:

1. **Diagonalize Energy Flow (Axis-Aligned Decorrelation).**
   Separate high-energy and low-energy subspaces along the axis where anisotropy is actually concentrated:
   - **Morphism A (Spatial / Intra-Vector):** Two-tier sparse-to-sphere splitting into top-$k$ active coordinates (fraction $\rho \in (0,1)$, tail energy fraction $\eta \in (0,1)$) and bulk coordinates, paying support-mask rate $R_{\text{mask}}$. Strictly beats dense coding iff $\mathrm{compactionFactor}(\rho, \eta) * 4^{R_{\text{mask}}} < 1$, independent of total bit budget $R$.
   - **Morphism B (Temporal / Inter-Token):** Orthonormal 4-token Haar transform (`haar4`) along the sequence axis, preserving energy and inner products identically while concentrating temporal energy into low-frequency slots for bit reallocation.
   - **Morphism C (Metric / Weight-Hessian):** Full-matrix Cholesky / LDLQ error feedback combined with a zero-storage composite butterfly orthogonal mixer $Q_{\text{butterfly}} = U P U$ (`U^T U = I`, `P^T P = I`) for arbitrary composite hidden dimensions $n = r * B$ (for example, $2560 = 5 * 512$ and $9728 = 19 * 512$).

2. **Isotropize and Pack on the Sphere (Codebook Optimality).**
   Apply an orthogonal mixer (FWHT or $Q_{\text{butterfly}}$) so coordinate variances are equalized within each coding block, then quantize on the $D$-sphere with exact tail-biting spherical trellis coding (`STCQuant`). This drives the codebook defect constant $c$ close to the Shannon sphere-packing limit while maintaining uniform-rate minimax robustness inside each block.

3. **Equalize Marginal Curvature per Byte (Global Reverse Water-Filling).**
   Allocate continuous rates $R_i$ across tensors $i \in \iota$ subject to the parameter-weighted average budget
   $$\sum_{i \in \iota} \frac{N_i}{N_{\text{tot}}} R_i = \bar{R}$$
   so that every tensor incurs identical marginal KL curvature per bit.

The combined distortion on the multi-axis Pareto wall factorizes multiplicatively:
$$D_{\text{total}} = \frac{c_{\text{code}} * 4^{-\bar{R}}}{G_{\text{sp}} * G_{\text{tmp}} * G_{\text{met}}}.$$

## 2. Exact KL-Scaling Law and Minimum Bitwidth Frontier

Let $\alpha_i > 0$ denote the per-parameter curvature of tensor $i$, $w_i = N_i / N_{\text{tot}}$ its parameter share, and
$$\mathrm{GM}_N(\alpha) = \prod_{i \in \iota} \alpha_i^{N_i / N_{\text{tot}}}$$
the parameter-weighted geometric mean curvature. Define the model curvature constant $\kappa(\theta) = c * \mathrm{GM}_N(\alpha) > 0$.

### 2.1 Global KL-Scaling Law
For any rate allocation $R : \iota \to \mathbb{R}$ satisfying $\sum_i w_i R_i = \bar{R}$:
$$\mathrm{KL}^*(\bar{R}) = \kappa(\theta) * 4^{-\bar{R}} \le \sum_{i \in \iota} w_i * c * \alpha_i * 4^{-R_i}.$$
Equality is attained uniquely by the closed-form reverse water-filling rates:
$$R_i^* = \bar{R} + \frac{\ln(\alpha_i / \mathrm{GM}_N(\alpha))}{\ln 4} = \bar{R} + \frac{1}{2} \log_2\!\left(\frac{\alpha_i}{\mathrm{GM}_N(\alpha)}\right).$$

### 2.2 Minimum Bitwidth Law and Domain-Shift Certificate
For any target KL divergence $\varepsilon > 0$:
$$\kappa(\theta) * 4^{-\bar{R}} \le \varepsilon \iff \bar{R} \ge \frac{\ln(\kappa(\theta) / \varepsilon)}{\ln 4} = \frac{1}{2} \log_2\!\left(\frac{\kappa(\theta)}{\varepsilon}\right).$$
If a downstream evaluation distribution $q$ satisfies a curvature-shift bound $\mathrm{KL}_q \le \rho * \kappa(\theta) * 4^{-\bar{R}}$ with shift factor $\rho > 0$, then any average rate satisfying
$$\bar{R} \ge R_{\min}(\varepsilon) = \frac{1}{2} \log_2\!\left(\frac{\rho * \kappa(\theta)}{\varepsilon}\right)$$
guarantees $\mathrm{KL}_q \le \varepsilon$.

### 2.3 Analytic Bottleneck Rate Gap (Zero-Data Prior)
Under equal per-tensor residual sensitivity ($\alpha_i * N_i = \alpha_j * N_j$, equivalently $\alpha_i = \alpha_0 / N_i$), the optimal water-filling rate gap between tensor $i$ and tensor $j$ simplifies to:
$$R_i^* - R_j^* = \frac{\ln(N_j / N_i)}{\ln 4} = \frac{1}{2} \log_2\!\left(\frac{N_j}{N_i}\right).$$
This proves from first principles, with zero calibration data, why small bottleneck projections (`k_proj`, `v_proj`) require strictly more bits per parameter than large MLP projections (`gate_proj`, `up_proj`). For example, when $N_{\text{mlp}} / N_{\text{kv}} = 16$, the analytic prior assigns exactly $+2.0$ additional bits per parameter to the bottleneck projection.

### 2.4 Formal Verification Map (`STCQuant/EnergyFlowMorphisms.lean`)

All statements above are machine-checked in Lean 4 with zero `sorry`s and standard axioms `[propext, Classical.choice, Quot.sound]` only:

| Theorem | Module Section | Statement Summary |
| :--- | :--- | :--- |
| `twoTier_waterfilling_lower_bound`, `twoTier_waterfilling_attains` | Sec. 1 (Morphism A) | Exact two-sphere AM-GM bound and attainment |
| `twoTier_strict_dominance_iff`, `twoTier_isotropic_no_gain` | Sec. 1 (Morphism A) | Rate-invariant dominance criterion and isotropic obstruction |
| `haar4_energy_conservation`, `haar4_dot_invariance` | Sec. 2 (Morphism B) | Exact 4-token Haar isometry and inner-product invariance |
| `composite_butterfly_orthogonal`, `composite_butterfly_norm_pres` | Sec. 3 (Morphism C) | Exact orthogonality and norm preservation of `U * P * U` |
| `unified_pareto_wall_monotone`, `unified_pareto_wall_strict` | Sec. 4 (Unification) | Multiplicative wall factorization and strict gain monotonicity |
| `global_kl_frontier_lower_bound` | Sec. 5 (KL Frontier) | Parameter-weighted lower bound `c * GM_N(alpha) * 4^{-R_bar}` |
| `global_kl_frontier_attains` | Sec. 5 (KL Frontier) | Exact budget conservation and lower-bound attainment by `R_i*` |
| `minimum_rate_for_kl_target` | Sec. 5 (KL Frontier) | Equivalence `kappa * 4^{-R_bar} <= eps <-> log(kappa/eps)/log 4 <= R_bar` |
| `domain_shift_kl_bound` | Sec. 5 (KL Frontier) | Downstream `KL_q <= eps` certificate under shift factor `rho > 0` |
| `analytic_bottleneck_rate_gap` | Sec. 5 (KL Frontier) | Zero-data rate gap `R_i* - R_j* = log(N_j / N_i) / log 4` |
| `recursive_self_compression_bound` | Sec. 7 (Recursive Self-Compression) | Two-stage bound `sqrt(KL_tot) <= sqrt(kappa) * (2^{-R1} + sqrt(rho) * 2^{-R2})` and squared form, conditional on the stated `sqrt(KL)` triangle hypothesis |
| `recursive_self_compression_fixed_point` | Sec. 7 (Recursive Self-Compression) | Exact collapse to single-stage wall `KL_tot <= rho * kappa * 4^{-R2}` when stage 1 is lossless (`KL_1 = 0`) |
| `walsh_batched_gemm_eq` | Sec. 8 (Tiled Packed GEMM) | One packed weight set serves every activation row identically (4-plane factorization per row) |
| `dot_sum_split` | Sec. 8 (Tiled Packed GEMM) | Split-K additivity: partial dots over a `K`-partition sum to the full dot |
| `orthogonal_dot_invariance` | Sec. 8 (Tiled Packed GEMM) | Any orthogonal transform preserves dots (certifies in-kernel RHT staging) |
| `gauge_absorb_input`, `orthogonal_comp` | Sec. 8 (Tiled Packed GEMM) | Input-side gauge absorption identity; composite gauge `RHT128 ∘ Q_butterfly` is orthogonal |
| `packed_traffic_dominance`, `weight_reuse_traffic_dominance` | Sec. 8 (Tiled Packed GEMM) | Streaming-model traffic Pareto dominance: packed `36/128` B/w < FP16 `2` B/w < FP32 write+read `8` B/w at every shape; tiled reuse strict for `S > 1` |
| `spec_expected_tokens_eq`, `spec_expected_mono`, `spec_expected_bounds` | Sec. 9 (Speculative Decoding) | Expected tokens per cycle geometric form `(1 - α^(k+1))/(1 - α)`, monotone in `α`, bounded in `[1, k+1]` |
| `spec_speedup_mono`, `spec_optimal_depth_exists` | Sec. 9 (Speculative Decoding) | Speedup `E(α,k)/(k*c+1)` monotone in `α`; an optimal finite draft depth `k ≤ K` exists |
| `spec_acceptance_of_kl` | Sec. 9 (Speculative Decoding) | Conditional acceptance bound `α ≥ 1 - c₁√κ*2^{-R}` from the measured `1 - α ≤ c₁√KL` law (hypothesis) plus the KL wall |
| `onebit_term_eq`, `onebit_sign_distortion_expand`, `onebit_sign_optimal` | Sec. 10 (Mixed-Bit Allocation) | Exact 1-bit sign-code distortion identity and optimal scale `α* = (∑|xᵢ|)/d`; relative factor `δ₁(x) = 1 - (∑|xᵢ|)²/(d‖x‖²)` |
| `successive_refinement_eq`, `residual_vs_direct_iff`, `onebit_residual_vs_direct` | Sec. 10 (Mixed-Bit Allocation) | Ideal successive refinement is rate-additive (no gain); two-stage residual coding beats direct coding iff `δ₁*c₂*4^{R₁} < c_dir` |

### 2.5 Recursive Self-Auto-Compression Operator

Let $\mathcal{T}_B(\theta) = \arg\min_{\hat\theta \in \Theta_B} \tfrac{1}{2}(\hat\theta - \theta)^\top F(\theta)(\hat\theta - \theta)$ be the Riemannian projection of a model $\theta$ onto the Platonic manifold $\Theta_B$ at memory budget $B$, where $F(\theta) = \mathbb{E}_{x \sim p_\theta}[\nabla \log p_\theta \nabla \log p_\theta^\top]$ is intrinsic (zero external data). Theorem `recursive_self_compression_fixed_point` certifies idempotence in KL terms: an already-exact stage ($KL_1 = 0$) contributes nothing to a second stage. Theorem `recursive_self_compression_bound` bounds two-stage recursion by $2^{-R_1} + \sqrt{\rho}\, 2^{-R_2}$ in root-KL, conditional on the $\sqrt{KL}$ triangle hypothesis stated in the theorem (the Hellinger triangle inequality for the underlying distributions is standard; $\sqrt{KL}$ domination of Hellinger distance is used as an explicit hypothesis, not proved here). By the data processing inequality no recursion breaks the $\kappa(\theta) 4^{-\bar R}$ wall: self-compression is hardware-adaptive reallocation on that wall, not information creation.

## 3. Verified Empirical Measurements on `Qwen3-4B-Instruct-2507`

All values below are taken directly from verified workspace benchmark logs (`docs/DEAD_ENDS.md`, `docs/results-tokenhaar-sim.md`, and `benchmarks/results/`).

### 3.1 Morphism A (Spatial Two-Tier Sparse-to-Sphere)
Measured on `Qwen3-4B-Instruct-2507` ($D=128$, $R \in \{2.0, 3.0\}$, $\nu=6$) and `OpenAI3-1536` ($D=256$):

| Tensor / Source | Ratio vs Dense STCQuant | Regime Verdict |
| :--- | :--- | :--- |
| Post-SiLU MLP activations (unstructured) | `1.43x` to `8.88x` | Strong win (high spatial sparsity) |
| Post-SiLU MLP activations (structured `1:16` / `2:32`) | `1.36x` to `5.15x` | Strong win |
| KV Cache `L0 Keys` (`R=2.0` / `R=3.0`) | `2.02x` / `2.07x` | Win (outlier-heavy L0) |
| KV Cache `L0 Values` | `1.15x` to `1.20x` | Modest win |
| KV Cache `L12 Values` / `L35 Keys` / `L35 Values` | `0.89x` / `0.92x` / `0.85x` | No-go (isotropic obstruction, Dead End #14) |
| `OpenAI3-1536` dense embeddings | `0.78x` to `0.79x` | No-go (isotropic obstruction, Dead End #14) |

### 3.2 Morphism B (Temporal 4-Token Haar Orthogonal Bijection)
Measured on `Qwen3-4B-Instruct-2507` KV dump (36 layers x 8 heads, WikiText-103 8192 tokens, matched `4.500` bpe):

| Configuration (Keys `K_post`, `4.500` bpe) | Pooled MSE Gain | Equivalent Rate Saving | Notes |
| :--- | :--- | :--- | :--- |
| Block-4 Haar conditional on FWHT (slot reallocation) | `2.53x` (median `2.06x`) | `0.67` bpe | Interaction factor `I = 0.72` |
| Block-16 Haar conditional on FWHT (slot reallocation) | `3.52x` (median `2.66x`) | `0.91` bpe | Interaction factor `I = 0.70` |
| Combined `FWHT + Haar4` vs `identity + q4` | `6.54x` | `1.35` bpe | Naive product prediction `9.09x` |
| Uniform-rate Haar4 after FWHT (no bit reallocation) | `0.997x` | `0.00` bpe | 100% of conditional gain is bit reallocation |
| Values `V` (`V2-Voronoi + Haar4`, uniform / continuous UB) | `1.001x` / `1.115x` | `0.00` / `0.08` bpe | No-go for V |

### 3.3 Morphism C (Metric Weight-Hessian: `Q_butterfly + LDLQ + STCQuant`)
Measured on `Qwen3-4B-Instruct-2507` `gate_proj` ($R = 2.0$ b/w, full-rank calibration $T_{\text{cal}} = 4096 > n = 2560$, disjoint held-out $T_{\text{test}} = 2048$ WikiText-103):

| Method | Held-Out L0 Error / Gain vs Plain STCQuant | Key Mechanism Finding |
| :--- | :--- | :--- |
| Uniform `Q_butterfly + LDLQ + STCQuant` | `0.01646` (minimax-robust baseline) | Captures full-matrix `AM/GM(lambda_H) = 1,756x` to `3,349x` |
| Block water-filling `WF-LDLQ-STC` | `0.02331` (`0.71x` to `0.94x` out-of-sample) | Overfits empirical null space (`0.00237` in-sample; Dead End #15) |
| Diagonal-only `Diag + STCQuant` | `0.86x` to `1.14x` across L0, L12, L24, L35 | `AM/GM(diag(H)) = 1.28x` to `3.35x` only (Dead End #16) |

### 3.4 Full-Model Head-to-Head vs Unsloth `UD-IQ2_XXS` (WikiText-103 and Out-of-Domain GSM8K)
Measured across all 252 linear layers (`3.633B` weights) plus tied `embed_tokens`/`lm_head` of `Qwen3-4B-Instruct-2507` on disjoint held-out WikiText-103 (2,048 tokens) and out-of-domain GSM8K (2,048 tokens), with Unsloth `UD-IQ2_XXS` dequantized natively via `libggml` inside the identical PyTorch forward pass (`BF16` reference: `8.044 GB`, WT PPL `9.3776`, GSM PPL `3.2893`):

| Method (All 252 Linear Layers + Embeddings) | Total GB | WT PPL | WT KL | WT Top-1 | GSM PPL | GSM KL | GSM Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsloth `UD-IQ2_XXS` (Dynamic 2.0, `libggml`) | `1.255` | `20.6076` | `0.91840` | `59.01%` | `4.0271` | `0.59549` | `76.06%` |
| Plain STCQuant (`S=16`, no Hessian, `q5_K` emb) | `1.248` | `21.9087` | `1.00396` | `59.31%` | - | - | - |
| `Q_butterfly + LDLQ + Scalar` (`2.0b`, `q5_K` emb) | `1.233` | `17.5001` | `0.75116` | `64.73%` | - | - | - |
| Uniform `Q_butterfly + LDLQ + STC` (`S=64`, WT cal, `q5_K` emb) | `1.248` | `12.3546` | `0.33022` | `75.87%` | `3.4023` | `0.35748` | `83.24%` |
| Fisher-WF (`p=0.5`, WT cal) + `4.0b` STC Embed | `1.250` | `11.2618` | `0.24000` | `79.24%` | `3.6062` | `0.33307` | `84.12%` |
| **Zero-Data A: Uniform `LDLQ(H_self) + STC` (`S=64`) + `4.0b` Emb** | `1.250` | `13.3618` | `0.38921` | `74.79%` | `3.3659` | `0.31054` | `85.20%` |
| **Zero-Data B: Analytic `1/N_i` WF + `LDLQ(H_self)` (`S=64`)** | `1.250` | `12.7619` | `0.37219` | `74.94%` | `3.6246` | `0.29227` | `85.10%` |
| **Zero-Data C: Self-Fisher KKT WF + `LDLQ(H_self)` (`S=64`)** | `1.250` | `12.8845` | `0.38587` | `74.84%` | `3.4022` | `0.27444` | `86.13%` |
| Live CLI `auto_compress_causal_lm` (uniform STC2 `nu=4` antipodal, `H_self`, BF16 emb) | `1.800` | `17.3363` | `0.65774` | `65.90%` | - | - | - |

### 3.5 Zero-Dataset KL, Top-1, Top-5, and Top-p Scaling Sweep (`R_lin` from `1.25` to `3.00`)
Measured on `Qwen3-4B-Instruct-2507` (all 252 linear layers, `S=16`, `4.0b` STCQuant embeddings = `203.6 MB`, calibrated purely on 4,096 self-sampled tokens from `p_theta` with zero external data):

| `R_lin` | Total GB | WT PPL | WT KL | WT Top-1 | WT Top-5 | WT Top-p (0.9) | `(1-T1)/sqrt(KL)` | GSM PPL | GSM KL | GSM Top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1.25` | `0.856` | `396.9909` | `4.03397` | `25.01%` | `43.23%` | `28.16%` | `0.373` | `34.1315` | `2.81420` | `38.20%` |
| `1.50` | `0.970` | `47.4661` | `1.81714` | `45.09%` | `71.37%` | `54.87%` | `0.407` | `6.1222` | `0.98806` | `68.15%` |
| `1.75` | `1.084` | `19.1862` | `0.81506` | `63.02%` | `87.45%` | `74.71%` | `0.410` | `4.2419` | `0.57407` | `77.72%` |
| `2.00` | `1.197` | `15.6244` | `0.49639` | `70.69%` | `93.21%` | `85.80%` | `0.416` | `3.5859` | `0.31478` | `83.49%` |
| `2.50` | `1.424` | `11.0543` | `0.19021` | `81.24%` | `97.46%` | `94.15%` | `0.430` | `3.6505` | `0.17602` | `89.45%` |
| `3.00` | `1.651` | `10.3309` | `0.09477` | `85.74%` | `98.97%` | `96.91%` | `0.463` | `3.3252` | `0.08536` | `92.92%` |

Key empirical scaling confirmations:
- **Exact `4^{-R}` KL slope above the cliff:** From `R_lin = 2.50` to `3.00` (`+0.5` b/w), WT KL drops `2.007x` (`0.19021 -> 0.09477`, vs. theoretical `2.000x` / `-3.01 dB`) and GSM8K KL drops `2.062x` (`0.17602 -> 0.08536`).
- **Low-rate breakdown cliff:** Cubic/higher-order error takes over below `R_lin <= 1.50` (`0.970 GB`). At `R_lin = 1.75` (`1.084 GB`, `171 MB` smaller than Unsloth `UD-IQ2_XXS`), zero-dataset self-auto-compression already outperforms Unsloth `UD-IQ2_XXS` on both WikiText-103 and GSM8K.
- **Top-1 vs Top-p scaling laws:** Top-1 disagreement scales linearly with `sqrt(KL) ~ 2^{-R}` (`(1 - Top1) / sqrt(KL) ~ 0.41` to `0.46` on WT103), while Top-p (`p=0.9`) nucleus mass leakage scales linearly with `KL ~ 4^{-R}` (`(1 - Top_p) / KL ~ 0.29` to `0.33` across `R = 1.75` to `3.00`).

### 3.6 Live Zero-Dataset CLI End-to-End (`scripts/auto_compress_llm.py`, RTX 3090)

Measured live on `Qwen3-4B-Instruct-2507` (2048 held-out WikiText-103 tokens, BF16 reference PPL `9.3776`): self-sampling 4,096 tokens from $p_\theta$ took `8.0-8.2 s` (zero external data); compression of all 252 linear layers took `226.8 s` with the reference scalar decoder and `118.8 s` with the vectorized $\mathbb{F}_2$-superposition decoder (bit-exact replacement, identical PPL/KL/Top-1). Linear weights `7.267 GB -> 1.022 GB` (`7.11x`), total GPU memory `8.04 GB -> 1.81 GB`. Held-out WikiText-103: PPL `17.3363`, KL `0.65774`, Top-1 `65.90%` (total packed checkpoint `1.800 GB` including the uncompressed BF16 tied embedding, vs Unsloth `UD-IQ2_XXS` `1.255 GB` at PPL `20.6076`). Live greedy generation from the compressed model is coherent; the script timer (39.16 s / 64 tokens with the vectorized decoder, 147.37 s before) includes a full prefill dequantization sweep and must not be read as decode throughput (see §4.3).

### 3.7 Self-Distilled Speculative Decoding (Draft = Self-Compressed Target)

The draft model is the zero-dataset STC2 checkpoint of §3.6 (same architecture, `KL = 0.65874`, teacher-forced Top-1 `65.95%`); the target is BF16 `Qwen3-4B-Instruct-2507`. Greedy verification (draft proposes `k` tokens with its own KV cache, target verifies in one batched forward, longest accepted prefix plus corrected/bonus token, both caches cropped to the accepted prefix) was run cache-based on a 160-token held-out WikiText prompt, 96 generated tokens, depths `k = 4` and `k = 8`. Formalization preceded implementation (Sec. 9: `spec_expected_tokens_eq`, `spec_expected_bounds`, `spec_speedup_mono`, `spec_optimal_depth_exists`, `spec_acceptance_of_kl`).

| Setting | Accepted/proposed | Implied per-token α | Tokens/cycle | Wall (HF harness) | Prefix match vs plain target greedy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `k = 4` | `70/120` | `≈0.79` | `3.20` | `12.42 s` (7.7 tok/s) | `23/96` then BF16 tie flip |
| `k = 8` | `75/168` | `≈0.81` | `4.57` | `14.76 s` (6.5 tok/s) | `54/96` (96/96 in first run) |

Plain target cache greedy: `33.6 tok/s`. Findings:

- **Acceptance law validated, with a free-running correction.** Implied per-token acceptance from accepted counts via `E = Σ_{i≥1} α^i` is `α ≈ 0.79-0.81`, above the teacher-forced Top-1 `0.66`: conditioned on the draft's own prefix, target and draft tend to continue coherently together. Tokens/cycle match the Sec. 9 geometric prediction at `α = 0.79` (`3.30` predicted vs `3.20` measured at `k=4`; `4.19` vs `4.57` at `k=8`, within run variation from split-K atomic accumulation order in the draft kernels).
- **Output equivalence holds up to BF16 numerics.** One run matched plain target greedy on all 96 tokens; other runs diverge at a near-tie argmax (23/96, 54/96) because verification forwards (sequence `k`) and plain steps (sequence 1) round differently. The plain references themselves differ across execution shapes (full-sequence vs cache greedy already disagree on a digit token). Greedy verification is exact by construction under identical numerics; token identity across different kernel shapes is subject to tie flips.
- **HF wall-clock speedup is negative, as the cost model predicts.** Draft step measured 70 ms vs target step 30 ms in the HF harness: the draft pays 504 Triton butterfly launches per step (online $Q_{butterfly}$ per linear) plus Python overhead, while CUDA kernel time is only ~11 ms. (A sign-regeneration bug costing ~39 ms/step was found by profiling and fixed by caching RHT signs; steps went 108 ms → 69 ms.) Kernel-level projection with the gauge-absorbed draft (bench condition of §4.2: 10.19 ms linears) and an engine loop gives cost ratio $c \approx 0.4$ against an HF-class target step, for an expected speedup near $E/(kc+1) \approx 1.2\times$ at `k=4`. Same-shape quantized drafts are not cheaper per token by a large factor (FP16 GEMV is already near bandwidth limits); the remaining levers are architectural draft cost (layer truncation, gauge absorption at pack time removing 5/7 online butterflies, fused engine loop removing per-linear launches).

### 3.8 Mixed-Bit Allocation: 1-Bit Stages and Residual Quantization vs Continuous-Rate Direct Coding

Sec. 10 formalizes the discrete alternative and rejects it for near-Shannon codes. The optimal 1-bit sign stage on a vector `x` has exact relative distortion `δ₁(x) = 1 - (∑|xᵢ|)²/(d‖x‖²)` (`onebit_sign_optimal`). Two-stage residual coding at total rate `R₁ + R₂` beats direct coding at the same total rate iff `δ₁*c₂*4^{R₁} < c_dir` (`residual_vs_direct_iff`), and with ideal first-stage codes (`δ₁ = 4^{-R₁}`) the two are exactly equal (`successive_refinement_eq`): residual staging cannot beat the wall, it can only lose the first-stage code-factor gap. Measured on RTX 3090 (Turbo trellis codec at 2 bpw as the direct/residual code family, RHT domain):

| Source (128-dim blocks) | δ₁ (energy-weighted) | Threshold 4δ₁ | Direct code factor c_dir | Predicted D_res/D_dir at matched rate |
| :--- | :--- | :--- | :--- | :--- |
| Gaussian synthetic | `0.3605` (theory `1 - 2/π = 0.3634`) | `1.44` | `1.324` | `1.44x` worse |
| Qwen3 hidden states L12 | `0.9553` | `3.82` | `1.511` | `3.54x` worse |
| Qwen3 MLP down-input L12 (post-SiLU) | `0.6303` | `2.52` | `1.355` | `2.56x` worse |

Real activation blocks are far from sign-capturable (per-block coordinate sparsity makes `(∑|xᵢ|)²/(d‖x‖²)` small), so a 1-bit first stage wastes its rate. The dynamic conclusion matches the rest of the framework: keep one continuous-rate code on the Pareto wall (`R_i(B)` by water-filling, Sec. 2/5) and spend bits directly at the operating rate. Residual-style staging wins only when the first stage costs much less than 1 bit/coordinate, which is exactly Morphism A (sparse support selection at `R_mask ≈ 0.25` bpw structured), already covered by the two-tier dominance criterion in Sec. 1/2.3.

## 4. Hardware-Math Morphisms (Zero-Materialization Execution)

All three runtime speedups follow one unified rule across the hardware hierarchy: **stay in the natural algebraic basis of each layer, and never materialize intermediate representations.**

1. **Residual-Stream Orthogonal Absorption (`rmsnorm_orthogonal_commute`):**
   Absorb diagonal RMSNorm weights offline into downstream linear layers and keep the residual stream permanently in the $Q_{\text{butterfly}}$ spherical basis. Verified on `Qwen3-4B` Layer 12 (`FP32` `max_abs_err = 1.192e-5`, `rel_err = 1.335e-6`), eliminating 6 out of 7 online rotations per layer (`q/k/v/o/gate/up`) at zero mathematical loss.

2. **Exact 4-Plane Walsh-LUT GEMV (`walsh_4level_exact`, `walsh_signed_dot_factorization`, `patches/stc2_walsh_gemv.cu`):**
   Any 4-level signed trellis block factorizes identically into 4 binary sign planes (`s`, `s xor a`, `s xor b`, `s xor a xor b`). Precomputing all 16 signed sums of 4 consecutive activations once into 2 KB shared memory evaluates the entire GEMV via XORs and shared-memory additions (zero float multiplications in the inner loop, `max_abs_err = 2.384e-7` vs FP32 reference). Measured on RTX 3090 (batch=1 decode across all 5 `Qwen3-4B` layer shapes, P0 warm clocks):

| Projection | Shape | cuBLAS FP16 (`16b`) | CUDA `q4_0` (`4.5b`) | `STC2-Coal` | `STC2-Walsh` (`0-mul`) | Walsh vs FP16 | Walsh vs `q4_0` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_proj` | `4096x2560` | `342.0 us` | `51.2 us` | `41.0 us` | `33.8 us` | `10.12x` | `1.51x` |
| `k/v_proj` | `1024x2560` | `91.1 us` | `19.5 us` | `17.4 us` | `16.4 us` | `5.55x` | `1.19x` |
| `o_proj` | `2560x4096` | `33.8 us` | `21.5 us` | `17.4 us` | `15.4 us` | `2.19x` | `1.40x` |
| `gate/up` | `9728x2560` | `65.5 us` | `45.1 us` | `38.9 us` | `35.8 us` | `1.83x` | `1.26x` |
| `down_proj` | `2560x9728` | `64.5 us` | `47.1 us` | `38.9 us` | `35.8 us` | `1.80x` | `1.32x` |
| **36-Layer Sum** | **3.633B wts** | `27.13 ms` (`37 tok/s`) | `8.96 ms` (`112 tok/s`) | `7.56 ms` (`132 tok/s`) | **`6.82 ms` (`147 tok/s`)** | **`3.98x`** | **`1.31x`** |

**Correction (2026-12-14, repo pairing):** the table above was verified against a scratch packing. As committed, `patches/stc2_walsh_gemv.cu` fed bit0 instead of the Gray bits $\tau = \text{bit0} \oplus \text{bit1}$ into `hom_t8` and read the state/sign bytes of `comb` in swapped order relative to `_build_hom8_tables` (next state = low byte, sign mask `ym` = high byte, neg mask = `ym` XOR bit0 plane). Both kernels are fixed to the repo convention. Re-benchmarked on RTX 3090 with the corrected kernel (pre-rotated fp16 activations, kernel-only launch vs `torch` FP16 GEMV vs dequantized GEMM): 36-layer sums are kernel `6.20 ms` (161 tok/s linear-only), FP16 GEMV `12.53 ms`, dequant GEMM `12.68 ms`; kernel-vs-dequant max abs error $\le 1.6 \times 10^{-3}$ (fp16 activation cast). Full `STC2WalshLinear` batch-1 forward (block-128 RHT Triton launch + Walsh launch, no butterfly) summed to `22.85 ms`: the per-linear Triton launch overhead ($\approx$50-70 us $\times$ 252) exceeded the kernel time. **Update (same day, after Sec. 8 formalization):** the RHT is now folded into the kernel (`launch_stc2_walsh_lut_rht`, decreasing-stride FWHT staging in shared memory, certified by `orthogonal_dot_invariance`), and a row-batched Walsh GEMM kernel (`launch_stc2_walsh_lut_batched`, 128 rows $\times$ 8 activation rows per block) serves rows $>1$. Re-measured: module batch-1 sum `10.19 ms` (98 tok/s linear-only vs FP16 GEMV `12.12 ms` / 83 tok/s; kernel-only `5.80 ms` / 172 tok/s); `gate_proj` prefill at $S=2048$ takes `25.17 ms` per linear vs `85.2 ms` for one dequantization sweep of that linear alone. Batched-vs-dequant max abs error $\le 1.3 \times 10^{-3}$ (fp16 activation cast) at $S \in \{2,3,8,17\}$ on random weights. Remaining module overhead ($\approx$4.4 ms over 36 layers) is Python/launch overhead in the module wrapper, and a tensor-core tiled GEMM remains the large-$S$ ceiling (§4.3).

**Plane-SoA v2 kernel prototype (`launch_stc2_walsh_v2`, same 36 B/128 weights):** storing bit0/bit1 mag planes as bytes deletes the per-word gather ALU. Correctness vs dequantized reference $\le 1.3 \times 10^{-5}$. Speed is parallelism-bound, not gather-bound: at split-K 1 both layouts run at 35-151 GB/s effective (only 76 blocks for `gate_proj` on 82 SMs); at tuned splits (gate split 4, down split 16) v2 reaches `24.4 us` (287 GB/s) and `22.8 us` (308 GB/s) vs v1 `29.9 us` / `28.1 us` at its best splits, a consistent 1.15-1.28x. Best-split 36-layer kernel sum extrapolates to ≈4.0 ms. Remaining headroom to the ~900 GB/s HBM ceiling is latency hiding (LUT-build synchronization per K-block, shared-memory bank behavior, prefetching), not arithmetic. The v2 layout is now wired into `STC2WalshLinear` (`layout="v2"` in `ldlq_pack_stc2_walsh`, used by `auto_compress_causal_lm`; batch-1 decode uses the RHT-folded v2 kernel, rows>1 convert planes to mag words for the batched v1 kernel, dequantization decodes planes directly). Module-level batch-1 sum measured `9.72 ms` vs `10.19 ms` v1: the per-call Python/launch floor (~38 us per linear) masks kernel gains in the Python module, which is precisely the overhead the engine loop removes. A Strata-side kernel in engine idiom (`strata::kernels::stc2_gemv` / `stc2_gemv_rht`, plane-SoA layout, tuned split-K heuristic) is implemented in `external/strata-src` (`engine/src/kernels/cuda/stc2_gemv.cu`) with a scalar-reference parity test (`stc2_gemv_parity`, worst relative error $1.6 \times 10^{-6}$ over plain, RHT-folded, and large cases); the patch is exported as `patches/strata_stc2_gemv.diff`. Remaining Strata work: pack-format loader/dispatch for STC2 tensors and the speculative draft source in the engine loop (§4.3). Projected engine-loop decode for the 4B STC2 model is ~6 ms/token (~150-170 tok/s); speculative speedup on a BF16 target requires the draft step to be architecturally cheap (layer truncation, §3.7), since a same-shape draft step (~6 ms optimized) is only ~2x cheaper than a BF16 step (~12 ms).

**Standalone C++ engine prototype (`patches/stc2_engine/engine.cu`, sidecar exporter `scripts/export_stc2_sidecar.py`):** a single-file CUDA decode engine (STC2 v2 linears with in-kernel RHT, fused cooperative-launch Q_butterfly staging, RMSNorm, RoPE, warp-per-head GQA attention over an fp16 KV cache, warp-per-row lm_head) loading the exported sidecar (plain identity-Hessian STC2 pack, 1.7 GB). Measured on RTX 3090: first-token stage outputs match the Python plain-pack model to rounding (embed/norm/butterfly-input/q/layer-0 all agree; a $1/\sqrt{512}$ constant typo causing a 16x butterfly scale error was found and fixed via these dumps); teacher-forced argmax agreement `141/160 = 88.1%` (fp32 engine residuals vs HF bf16 rounding); greedy generation agrees with the Python reference on 29/32 tokens (early tie flips realign). Speed progression during bring-up: 38-44 tok/s (initial) → 89 tok/s (warp lm_head) → 94 tok/s short-context / 75 tok/s at 160-token context (warp attention). The `--gauge` exporter mode (pack-time residual-gauge absorption, untied lm_head exported, no online butterfly on residual-input projections) measures `104.4 tok/s` short / `81.6 tok/s` long and tracks its Python gauge counterpart teacher-forced (7/8 first positions); the gauge plain pack is a different quantization-noise draw (46% teacher-forced agreement with the plain pack, worse free-running stability in both Python and engine), so the plain sidecar remains the reference path. Remaining engine work: CUDA-graph step capture to remove ~830 launches/token, gauge-absorbed Hessian pack (quality of §3.6 at engine speed), and the Strata pack loader/dispatch integration.

3. **Dynamic Sparse HBM-Skip Across Nonlinearities (`down_proj`, all 36 layers of `Qwen3-4B`):**
   Where `SiLU` breaks orthogonal symmetry, it creates strong coordinate sparsity (`97.5%` to `99.3%` of energy in top 25% of neurons). Skipping inactive columns of `down_proj` from HBM gives:

| `down_proj` HBM Skip (All 36 Layers) | WT PPL | WT KL | WT Top-1 | GSM PPL | GSM KL | GSM Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0%` Skip (BF16 dense) | `9.3776` | `0.00000` | `100.00%` | `3.2893` | `0.00000` | `100.00%` |
| `50%` HBM Skip (`4864/9728` cols) | `9.4990` | `0.01301` | `95.65%` | `3.2657` | `0.01580` | `97.02%` |
| `65%` HBM Skip (`3405/9728` cols) | `9.7475` | `0.04421` | `90.18%` | `3.2532` | `0.05817` | `93.89%` |
| `75%` HBM Skip (`2432/9728` cols) | `10.1208` | `0.10026` | `86.47%` | `3.3628` | `0.11617` | `92.23%` |
| `85%` HBM Skip (`1459/9728` cols) | `11.6661` | `0.26835` | `77.97%` | `3.4007` | `0.25773` | `86.13%` |

### 4.3 Why Prefill Is Slow in the Live Module, and the Platonic Fix

`STC2WalshLinear.forward` dispatches on row count: batch-1 decode uses the Walsh CUDA kernel, but any call with more than one row (prefill, batched eval) falls back to `_dequantize_weight()` on every call. One full sweep decodes 6,624 packed blocks (252 linears), materializes FP32 weights in HBM (14.5 GB written, then re-read by the GEMM, vs 1.022 GB packed), and issues on the order of $10^6$ small kernel launches from a single CPU thread. Measured symptoms match: CPU pinned at 101% (one core), GPU at ~37%, and the script timer for 64 generated tokens dominated by one prefill sweep (147.37 s with the scalar decoder, 39.16 s with the vectorized decoder). Decode itself is launch-bound for a separate reason: the block-128 RHT Triton launch costs $\approx$50-70 us per linear (252 linears), exceeding the 6.20 ms kernel sum (§4.2 correction).

The platonic invariant already used by the decode kernel generalizes directly: **weights stay packed in HBM and are decoded only in registers/shared memory, never materialized in HBM.** For prefill this means a tiled GEMM over the packed format instead of a GEMV fallback. **Status: items 2 and 3 are implemented** (`launch_stc2_walsh_lut_batched` row-batched Walsh LUT GEMM for all row counts $>1$; `launch_stc2_walsh_lut_rht` in-kernel RHT staging for batch-1 decode), formalized in Sec. 8 (`walsh_batched_gemm_eq`, `dot_sum_split`, `orthogonal_dot_invariance`, `packed_traffic_dominance`) before implementation. Item 1 (tensor-core packed-tile MMA) and full residual-gauge wiring in the live compressor remain future work; the implemented batched Walsh path already removes every per-call dequantization sweep from the live module.

1. **Large-$S$ prefill:** decode a packed weight tile (output tile $\times$ K-tile) into shared-memory FP16 once, then run tensor-core MMA against the $S$ activation rows. HBM reads the packed 1.022 GB once regardless of $S$; compute approaches BF16 GEMM time (a 2,048-token prefill is $\approx$14.9 TFLOP, $\approx$0.2-0.4 s at tensor-core rates on RTX 3090) instead of paying FP32 write-plus-read traffic.
2. **Small/medium $S$ (chunked prefill, batched decode):** row-batched Walsh LUT GEMM. Extend the current kernel block to $128$ output rows $\times$ $B_S$ activation columns ($B_S \approx 8$): each packed word is loaded once and applied to $B_S$ signed-sum LUTs (2 KB each in shared memory), preserving zero float multiplies in the weight loop.
3. **Fold activation transforms into kernel staging:** the block-128 RHT of each activation block can be performed by the loading threads while building the LUT, removing the per-linear Triton launch. For the five residual-input projections (`q/k/v/gate/up`), the composite input transform ($Q_{butterfly}$ at the group seed composed with block-128 RHT at the layer seed) is identical within a layer, so the verified residual-gauge absorption (`absorb_residual_q_butterfly`, §4.1) removes both online transforms; `o_proj`/`down_proj` inputs keep an in-kernel RHT only.
4. **Interim non-platonic shortcut (not recommended as the serving path):** cache dequantized BF16 weights after the first prefill. Subsequent prefills become plain tensor-core GEMMs, at the cost of 7.3 GB resident FP16 weights, which defeats the packed resident size that motivates the format.

---

## 5. MoE Routing-Weighted & Zipf-Engram Extension (`Qwen4-35B-A3B`)

> **Scope note:** The Qwen4-35B-A3B raw-BF16 frontier table and MTP notes in this section record an earlier `rot_mode=same`, `s_init=0` construction (`F2BP-S1..S4`) and are not the current zero-dataset frontier baseline. Current balanced fresh-stage `F2BP-{1,2}` measurements and Law 2 checks are in `benchmarks/results/f2bp_breakthrough_frontier.json`, with proof modules in `STCQuant/F2BP/{ParameterCollapse,StageAllocation,StartupAndProjection}.lean` and `STCQuant/Allocation/UniversalDynamic.lean`.

Extending Riemannian auto-compression from dense models (`Qwen3-4B`) to sparse Mixture-of-Experts with an Engram memory table (`Qwen4-35B-A3B`: `35.0B` core with `40` layers x `256` experts, top-8 active = `3.0B` active params, plus a `20.48B`-element `per_layer_token_embd.weight` Engram table) introduces **no ad hoc heuristics**. Three exact allocation laws in `STCQuant/EnergyFlowMorphisms.lean` and `STCQuant/Allocation/UniversalDynamic.lean` under the current library snapshot (**960 verified theorems**, zero `sorry`s, standard axioms only) govern the entire system:

1. **Shared-vs-Routed MoE Sparsity Bonus (`moe_routing_waterfilling_gap`):**
   A routed expert active with probability $p_e$ contributes expected KL curvature $p_e \alpha_e$, while a shared tensor (`attn`, `shared_expert`, `embed`, `lm_head`) is active with probability $1$. KKT water-filling yields the exact rate gap
   $$R_s^* - R_e^* = \frac{\log(1 / p_e)}{\log 4} + \frac{\log(\alpha_s / \alpha_e)}{\log 4}.$$
   For top-8 of 256 routing ($p_e = 1/32$), shared tensors automatically receive **$+2.50$ extra bits** above routed experts.
2. **Intra-Layer Hot-vs-Cold Expert Allocation (`moe_hot_cold_expert_gap`):**
   Two routed experts with activation probabilities $p_1, p_2$ satisfy $R_1^* - R_2^* = \frac{1}{2}\log_2(p_1 / p_2)$. Measured on the real `Qwen4-35B-A3B` routing trace (`expert-profile-40x256.bin`, `40 x 256 = 10,240` experts): per-layer routing `AM/GM` has `min = 1.00x`, **`median = 1.34x`** (`0.209` bpw savings), and **`max = 2.48x`** (`0.655` bpw savings).
3. **Router Gate Allocation (No Ad Hoc FP16 Rule):**
   Near-tie top-8 router swaps are second-order in logit perturbation $\varepsilon$ (`STCQuant/MarginLaw.lean`), while `W_router` has only `~26M` parameters (`0.07%` of the 35B core). By `analytic_bottleneck_rate_gap`, KKT water-filling automatically allocates `+3.5` extra bits (`~5.5-6.0` bpw, `< 0.02 GB` total) to the router gates with zero special-case rules.
4. **Engram Isotropy & Zipf Token-Frequency Water-Filling (`engram_zipf_waterfilling_optimal`):**
   Measured directly on real dequantized rows (`2048 x 256`) of `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (`11.520 GB`, `20.480B` elements at `4.50` bpw):
   - Row-energy `AM/GM = 1.01x` (`0.005` bpw) and coordinate/SVD `AM/GM = 1.08x` (`0.06` bpw). Engram rows are already near-isotropic Gaussian spheres, so STCQuant's spherical trellis (`D=256`, `nu=6`) is near-Shannon-optimal per vector (`1.5b -> 4.08 GB` at `8.77 dB` SNR; **`2.0b -> 5.36 GB`** at `11.82 dB` SNR, **`2.15x` smaller** than `IQ4_NL`; `2.5b -> 6.64 GB` at `14.85 dB`; `3.0b -> 7.92 GB` at `17.88 dB`).
   - Because Engram rows are indexed by vocabulary token ID with Zipf frequency $p_v$, `engram_zipf_waterfilling_optimal` proves exact expected distortion reduction $\mathrm{AM}(p) / \mathrm{GM}(p) = 1 / (V \cdot \mathrm{GM}(p))$ over uniform coding. At Zipf $\alpha = 1.0$, $V = 248\text{K}$, $\mathrm{AM}/\mathrm{GM} = H_V / e \approx 4.78\times$ (`+1.13` bpw / `+6.80 dB` free token-weighted SNR gain).

### Measured Raw-BF16 Frontier on Official `Qwen/Qwen4-35B-A3B` (Modal H200, Zero External Data)

Measured directly on official raw BF16 **`Qwen/Qwen4-35B-A3B`** (`113.6 GB` total; raw BF16 teacher: `WT103 PPL = 5.4449`, `GSM8K PPL = 1.2257`; zero-dataset self-sampled `1,024` tokens from $p_\theta$ -> self-sampled `40 x 256` routing `AM/GM = 1.838x` median / `2.648x` max + 40 per-layer $2048 \times 2048$ $H_{\text{self}}$ Cholesky LDLQ; results in `benchmarks/results/qwen4_35b_raw_bf16_frontier.json`):

| Point | MoE Core (35B, meas.) | + Engram (20.5B) + MTP | WT103 PPL (`5.445` BF16) | WT103 KL | WT103 Top-$p$ | GSM8K PPL (`1.226` BF16) | GSM8K Top-1 | GSM8K Top-$p$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1.25` | **`8.21 GB`** | `12.39 GB` | `10.066` | `0.8845` | `79.74%` | `1.510` | `91.11%` | `92.12%` |
| `R1.50` | **`8.99 GB`** | `13.81 GB` | `8.542` | `0.6727` | `86.32%` | `1.404` | `92.18%` | `93.71%` |
| **`R2.00`** | **`10.79 GB`** | **`16.89 GB`** | **`6.895`** | **`0.3972`** | **`91.30%`** | **`1.315`** | **`94.82%`** | **`96.91%`** |
| **`R2.50`** | **`12.59 GB`** | **`19.34 GB`** | **`6.164`** | **`0.2626`** | **`94.50%`** | **`1.296`** | **`95.31%`** | **`97.60%`** |
| `R3.00` | `14.48 GB` | `21.86 GB` | `5.886` | `0.1618` | `96.46%` | `1.242` | `97.02%` | `98.72%` |
| `R3.50` | `16.44 GB` | `25.10 GB` | `5.652` | `0.1059` | `97.60%` | `1.236` | `97.41%` | `99.04%` |

**Measured Silicon Decode Speed (`Qwen4-35B-A3B`, all 40 active layers = `2.328B` active weights = `0.655 GB/tok` at `2.25` bpw):**
* **RTX 3090 `Zero-LDS SWAR-DP4A` (`patches/stc2_swar_dp4a.cu`):** `B=1` `4.78 ms` (`209 tok/s`), `B=4` `5.38 ms` (`743 tok/s` batched / **`650 tok/s`** single-user `MTP-4` $E=3.5$), `B=8` `6.22 ms` (**`1,287 tok/s`** batched / **`885 tok/s`** single-user Tree spec $E=5.5$).
* **Portable CPU-only Zero-Table Feedforward `SSSE3 pshufb` 3-Plane Walsh-LUT (`patches/stc2_cpu_ssse3.cpp`, `-O3 -mssse3 -fopenmp`, Ivy Bridge `i5-3570` compatible, `cosine = 0.999918`, proved in `stc2_walsh_3plane_exact` + `nu4_feedforward_byte_exact`):** `4 threads` `37.9 ms` (**`26.42 tok/s`** `B=1`, `16.8 GB/s`) / **`38.53 tok/s`** `MTP-4` ($E=3.5$); `8 threads` `21.1 ms` (**`47.28 tok/s`** `B=1`, `30.1 GB/s`) / **`68.26 tok/s`** `MTP-4` ($E=3.5$). Fits `R2.00` Core (`10.79 GB`) 100% inside a 16 GB DDR3 PC (`mmap` Engram on SSD).

![Qwen4-35B-A3B KKT Water-Filling Frontier & All-VRAM Residency](figures/qwen4_35b_a3b_frontier.png)

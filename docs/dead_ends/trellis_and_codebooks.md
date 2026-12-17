# Dead Ends: Trellis Encoders, Codebooks, and Bit-Plane Representations

Negative results on trellis variants, WAVA search, GGUF/EXL3 parity, rANS, bit-plane SiLU, sequency water-filling, and additive magnitude tables.

Back to [master index](../DEAD_ENDS.md).

---

## 12. Searched Trellis Transversals (Random Permutation / Bitshift / Alternative Taps / Time-Varying Parity)
* **Idea:** The master theorem holds for any regular trellis, so search parity/next-state tables (all 192 valid LFSR tap pairs at ν=4, 120 random-permutation trellises, bitshift trellises, parity variants, sampled ν=5..10 pairs, time-varying per-step parity masks) for a better packing constant at identical cardinality/rate; also test an exact Lagrangian encoder replacing radius+overflow-shrink.
* **Measured result (D=128, paired vs deployed Ungerboeck):** bitshift trellises +0.67 dB, best random permutation +0.07 dB, median valid LFSR +0.18 dB at ν=4; time-varying parity all +0.07..+0.35 dB; Lagrangian encoder ±0.006 dB. At deployed ν=4/6, searched taps gain ≤0.011 dB (not adopted). At ν=8, searched taps (161,26) beat Ungerboeck ν=8 taps by 0.031–0.046 dB at every rate R=1..5 (adopted for the synthetic track only). Best-found packing keeps decaying ν=8→10 (fresh 0.2347→0.2109 dB vs deployed ν=6 0.2835), diminishing.
* **Exact cause:** The feedback-LFSR structure is load-bearing (state mixing determines packing), but tap choice within the family is second-order at ν=4/6 where channel-coding polynomials already sit in the top cluster; at ν=8 those polynomials are packing-poor, hence the searched-tap gain. The earlier ν≥6 "saturation" reading was a baseline-tap artifact. Deployment beyond ν=6 is blocked by the S≤64 Triton kernel (fallback encoder 118× slower at ν=8, 387× at ν=10, warm-measured). Full record: `docs/results-trellis-search.md` (stages 1–6).

## 13. Iterative WAVA Tail-Biting Encoder (Approximate Closed-Loop Search)
* **Idea:** Avoid the exact cyclic DP (loop over all $s_0$) by wrap-around Viterbi: doubled sequence or iterative initial-state passes, pinned $s_0=s_D=0$ fallback on misses.
* **Measured result (ν=6, paired):** iterative-init WAVA hit rates 0.72 (2 passes) / 0.84 (3 passes) at D=128/R3, but net gap is *worse than base* with pinned fallback (+0.331 vs +0.284 dB at R3) and WAVA-3+exact-on-miss hybrid captures only ~1/3 of exact TB gain (0.2513 vs exact 0.1862 dB). Doubled-sequence WAVA-2 hit rate only 0.27.
* **Exact cause:** WAVA hit paths are closed but suboptimal among closed paths, and pinned-fallback misses carry both boundary constraints; the exact cyclic optimum requires minimising over all initial states. The tail-biting *codebook* itself is a large win (exact encoder: −0.10…−0.17 dB, `docs/results-tailbiting.md`; formalized in `OPQ/TailBiting.lean`): only the approximate encoder is a dead end. Kernel work must implement exact $s_0$-loop DP, not WAVA.

## 15. Cholesky-Schur Block Water-Filling in LDLQ (`WF-LDLQ-STC`) at Finite Calibration $T$
* **Idea:** Exploit STCQuant's continuous-rate support to allocate reverse-water-filling rates $R_b = R + \frac{1}{2}\log_2(\sigma_b^2 / \mathrm{GM}(\sigma^2))$ across the $n/128$ Cholesky blocks of $H_{\text{rot}} = Q^\top H_{\text{cal}} Q$ in LDLQ weight quantization.
* **Measured result (Qwen3-4B `gate_proj`, $R=2.0$ b/w, full-rank $T_{\text{cal}}=4096 > n=2560$, disjoint held-out $T_{\text{test}}=2048$ WikiText-103):** Appears `4.9x–10.0x` better in-sample on $H_{\text{cal}}$ (`0.00237` vs `0.01646` on L0), but degrades out-of-sample on every layer (`0.02331` vs `0.01646`, `0.71x–0.94x` vs uniform `LDLQ + STCQuant`).
* **Exact cause:** Finite-sample covariance estimation noise (Marchenko-Pastur shrinkage) artificially suppresses trailing Cholesky Schur complements in $H_{\text{cal}}$; starving trailing blocks to `~1.0` bit overfits the empirical null space and explodes when unseen test tokens project onto those directions. Uniform-rate `Q_butterfly + LDLQ + STCQuant` is minimax-robust out-of-sample.

## 16. Diagonal-Only Input Energy-Flow Scaling (`Diag + STCQuant`) on MLP Weights
* **Idea:** Scale columns of $W$ by $d_j = \sqrt{H_{jj}}$ (AWQ/SmoothQuant style, absorbed offline into RMSNorm with zero runtime overhead) before block-128 STCQuant.
* **Measured result (Qwen3-4B `gate_proj`, $R=2.0$ b/w):** `0.86x–1.14x` vs plain STCQuant across L0, L12, L24, L35.
* **Exact cause:** $\mathrm{AM}/\mathrm{GM}(\mathrm{diag}(H))$ is only `1.28x–3.35x`, whereas full-matrix $\mathrm{AM}/\mathrm{GM}(\lambda_H)$ is `1,756x–3,349x`. Input activation energy flow is subspace-correlated (off-diagonal), not axis-aligned; capturing it requires full Cholesky/LDLQ error feedback.

## 18. Norm-only correction of the pure STC2 GGUF
* **Setup:** Qwen3-4B-Instruct-2507, llama.cpp CUDA, first 16 chunks of the concatenated WikiText-103 raw test split, context and batch 512. Hold the trellis path and polarity fixed and replace the MSE scale with the FP16-rounded norm ratio for every 128-weight block.
* **Result:** Perplexity was `79.52` with MSE scales and `84.21` with norm scales, versus `12.75` for pure Q4_0 and `12.07` for F16. The slice does not establish a significant difference between the scale policies. Neither closes the quality gap. These are uncalibrated packs, not the Hessian-feedback experiments.

## 19. Direct block LDLQ without the tensor-wide mixer in GGUF
* **Setup:** Same slice and context as #18. The type-144 exporter uses the fixed CPU-seeded block rotation, 4,096 self-sampled calibration tokens and 252 LDLQ-packed projections. The GGUF path omits the full-width butterfly used in the PyTorch experiment. The plain pack uses the C encoder, while the calibrated pack uses the Triton encoder. This comparison does not isolate curvature alone.
* **Result:** With a Q4_0 tied embedding the plain and calibrated packs scored `45.86` and `73.16` PPL. With an STC2 embedding they scored `79.52` and `129.04`. On the first three chunks alone, calibrated Q4_0-embedding PPL was `45.81` at physical batch 512 versus `45.59` at physical batch 1. The quality regression appears on both paths.

## 20. Discarding the projection residual after every optimizer step
* **Setup:** `benchmarks/bench_trellis_mlp.py`, `benchmarks/results/trellis_mlp_3090.json`. Bias-free 1024-128-256 GELU next-byte MLP, four bytes of context, WikiText-103 raw split prefixes, 400 steps of 512 examples, three paired seeds. Choose learning rates separately by validation loss on a fourth seed. Both projected variants retain AdamW moments and compare the incumbent and proposed path in Adam's diagonal metric. The optional FP16 residual moves the next projection target.
* **Result:** Direct projection reached `3.529` test bits/byte at the highest tested rate, versus `3.159` with feedback, `3.192` for AdamW compressed once, and `3.029` for dense AdamW. During the last 100 steps, the proposal replaced the incumbent in `1.67%` of blocks without feedback versus `12.4%` with feedback at their respective selected rates. The local projection bound does not guarantee improvement in the actual training objective.
* **Cost:** Feedback reduced persistent model plus optimizer storage from `1920` to `1644` KiB versus AdamW but increased peak allocated training memory from `13.38` to `13.73` MiB. Forward and backward still materialize dense weights. Mean synchronized training time was `0.642` versus `0.175` seconds on RTX 3090, excluding warmup, data loading and evaluation.

## 21. Recalibrating the pruning rule does not make every smaller successor better
* **Question:** Does refreshing a model's own estimate of hidden-unit importance outperform retaining the first ranking? For activation `h_j`, outgoing column `W[:,j]` and current predictive probabilities `p`, the diagonal gate Fisher is the mean of `h_j^2 Var_{y~p}(W[y,j])` over unlabelled contexts. Each successor keeps the highest scores, repacks the output matrix, resets optimizer state and resumes supervised training. Only the ranking is self-calibrated.
* **Protocol:** `benchmarks/bench_recursive_calibration.py`, `benchmarks/results/recursive_calibration_3090.json`. Ten paired seeds on WikiText-103, a common 400-step warm start, then widths `512 -> 384 -> 256 -> 128`. The refreshed arm used 5,632 calibration contexts and 128 batches of 512 training examples per round. A frozen-ranking control spent saved matrix work on additional training. A second control kept width 512. Each used 153,360,531,456 post-warm-start matrix multiply-accumulates. This budget excludes nonmatrix work; synchronized times include ranking, repacking and training.
* **Result:** Mean test bits per byte went `3.041 -> 2.973 -> 2.958 -> 3.039`. The last round raised loss despite further memory savings. Refreshing cost a median `203 ms` across the three rounds versus `205 ms` for frozen ranking with reinvestment and `104 ms` for fixed width. Final loss was lower than frozen with reinvestment in 7/10 pairs, with mean difference `-0.0165` and unadjusted paired Student 95% interval `[-0.0340, +0.0010]` over seeds on a single test slice. Fixed width finished at `2.964`. The smaller model's packed weights occupied one quarter of the original bytes, but measured batch latency did not decline proportionately. The width schedule itself imposed these storage savings.

## 22. Zero radial gap tolerance does not certify the final alignment
* **Scope:** `SphericalTrellisQuantizer._encode_ball_with_sign_certified`, not the fixed-width STC2 training codec. The shell theorem assumes an exact nearest path at one radius and certifies a dot product. The encoder can return a feasible incumbent following bracket collapse or iteration exhaustion and compares candidates by squared alignment.
* **Small exhaustive check:** On CPU with `torch.manual_seed(42); y = torch.randn(256, 8)`, `nu=4`, `K_max=4`, `tol_delta=gap_tol=0`, enumerate all 227 magnitude tuples in `{0,1,2}^8` with triangular energy at most four using `trellis_reconstruct_from_magnitudes`. Compare both polarities. The radial routine missed the maximum absolute dot product in 108 queries and the maximum squared alignment `(y @ u)^2 / (u @ u)` in 36, with absolute comparison slack `1e-5`. These counts do not estimate the rate at deployed dimensions.
* **Witness:** For zero-based row 60, the returned vector `(0.5,-0.5,-0.5,-0.5,-0.5,0.5,-1.5,-0.5)` gives absolute dot `3.82333`. The feasible vector `(-0.5,-0.5,0.5,0.5,0.5,-0.5,2.5,1.5)` gives `7.35785`. A smaller numerical tolerance alone is not a proof of optimality.

## 23. STC codebooks against the EXL3 (QTIP) trellis at matched total bits
* **Setup:** `benchmarks/bench_codebook_vs_exl3.py`, exllamav3 v1.7.4 (`813d9d3`), RTX 3090. 4096 x 256 i.i.d. N(0,1), best of 57 global gains for each codec.
* **Measured result:** EXL3 MSE 0.0688 (3INST), 0.0685 (mcg) and 0.0683 (mul1) at 2.0 bpw; 0.0345 at 2.5 bpw (mul1). EXL3 stores one 16-bit word per 16 weights per bit and no per-block scale, so K is the total rate. STC2 nu=4 at 2.25 bpw total: MSE 0.0827. That is 0.8 dB worse than EXL3 at 0.25 bpw fewer bits.
* **The favorable STC number is shape-only:** `bench_canonical_sstcq.py` reports D=64, S=16 MSE 0.0654 at "R=2", but it normalizes each vector to unit RMS and gives the decoder the exact norm. A 16-bit norm adds 0.25 bpw, and EXL3 at 2.25 bpw is about 0.0683 x 4^-0.25 = 0.048. Even a 4-bit norm (0.0625 bpw) leaves EXL3 ahead (0.063 vs 0.065 plus norm error).
* **Exact cause:** QTIP's computed-codebook trellis has no per-block side information and a 0.39 dB gap at 2 bpw. Every deployed STC layout spends 0.06 to 0.25 bpw on block norms, which costs more than its shape-codebook advantage.
* **Consequence:** Do not port an STC weight codebook into exllamav3 to replace EXL3. Any gain inside exllamav3 has to come from parts the codebook comparison does not cover: allocation, basis and incoherence, calibration objective, or KV.

## 28. More rANS streams as the fix for packed-GEMV speed

Assumption: the fused rANS packed GEMV (`stcquant/packed_gemv.py`, exact by
`PackedExecution.packed_gemv`) is slow because 65,536 serial 256-symbol streams cannot fill
the GPU, so splitting blocks into more streams would reach bandwidth. Measured on the RTX 3090
at rate 2.50: 4096x4096 (65,536 streams) runs at 50 GB/s of packed bytes; 16384x7168
(458,752 streams) runs at 37 GB/s. Seven times the streams gave no speedup, so parallelism
is not the limit. The cost is per symbol: one table load, a byte load, a renormalization
branch and the trellis update for each weight. A coalesced SoA layout reached 65 GB/s
(0.46x the BF16 GEMV). Integer throughput, not stream count, bounds entropy-coded execution.

## 29. Feedforward nu=4 trellis (CPU kernel code) as a free replacement for the STC2 feedback code

Assumption: the zero-table feedforward code (`reg = (s << 1) | tau`, `y = parity(reg & 0x13)`)
encodes real weights as well as the deployed feedback code. Measured (exact Viterbi, 32-point
scale grid, 196,608 RHT-rotated blocks of BF16 Qwen4 experts, layers 10 and 30, gate_up and
down; `benchmarks/results/trellis_variants_qwen4.json`): energy-weighted NMSE 0.0786 for
feedback + tuned levels, 0.0867 feedback + uniform {1,3,5,7}, 0.0989 feedforward + tuned,
0.1077 feedforward + uniform. Per-block paired log-ratio vs deployed: +0.096, +0.229, +0.312
(stderr below 0.0002). All four groups agree within 0.3%. Not needed anyway: the deployed
code has a feedforward controller form (`STCQuant/ControllerForm.lean`, `ff_eq_fb`), so
table-free, chain-free sign decode is a bijective relabelling of stored bits at zero distortion.

## 30. SiLU inside the bit-plane domain as a low-degree AND-expansion

Assumption: SiLU on int8 bit planes is close to ReLU, which is an exact degree-2
AND-expansion (14 terms), so a few plane ANDs would apply the nonlinearity without leaving
the bit-plane domain. Exact identity: `STCQuant/PlaneMoment.lean` (`anf_exact`,
`mob_unique`, `mob_pow_card`). Measured on 60,000 blocks of real Qwen4 expert gate values
(`benchmarks/results/mobius_silu_qwen4.json`): 95.9% of gates have |g| < 2, so SiLU acts in
its smooth region and ReLU is 58% off. Truncating the exact Möbius coefficients is poor
(75% error at degree 2, 11% at degree 4); least squares refits do better (2.8% at degree 2
with 37 terms, 0.031% at degree 4 with 163 terms), against 0.97% for the int8 quantization
the pipeline already applies. Accuracy needs about 163 plane products whose real
coefficients depend on each block's scale, and the product with `up` multiplies the plane
count again. Computing SiLU in fp32 inside the fused quantizer is far cheaper.

## 36. Free channel permutation plus sequency-ordered Walsh water-filling for Qwen4 weights

Assumption: a free permutation of the 128 input channels, followed by a sequency-ordered
Hadamard and per-sequency Gaussian water-filling, concentrates Qwen4 weight-row energy
enough to beat the deployed whitened 128-block STC2 code at equal bytes. Exact theory
(`STCQuant/Sequency.lean`): an orthogonal transform preserves squared error, the
water-filling gain over the white code is `AM/GM`, which is `10 log10(AM/GM)` dB or
`0.5 log2(AM/GM)` bits/weight, and one transmitted scale per block leaves only the
RMS-normalized profile, whose arithmetic mean is exactly one. Sequency ordering is a row
relabeling and does not change AM/GM. Measured with `benchmarks/bench_sequency.py` on the
packed checkpoint (`benchmarks/results/sequency_qwen4.json`), dense tensors exact BF16 and
routed experts decoded from the 2.19-bit STC2 codes with the deployed CUDA RHT signs,
select/eval split and 200-sample row bootstrap. The routed experts, which dominate the
STC2-packed bytes, are flat: identity 0.00032 bits/weight (0.0019 dB) weighted over the
sampled experts, best free global permutation 0.00036 bits/weight (0.0022 dB), and all
identity, random, greedy PC and variance variants between 0.00014 and 0.00083
bits/weight. The three sampled layers and both projections agree; the weighted
permutation margin over identity is 0.00004 bits/weight. The only gains are on dense BF16
tensors that the STC2 code does not pack: the 0.5M-weight router gates reach +0.24 bits/weight
with one global permutation and +0.39 bits/weight with a per-block permutation, and
lm_head reaches +0.087 bits/weight globally. The per-block variant needs a stored
128-element permutation per block, about 89 bytes against 35 bytes of payload, so it is
not free at equal bytes. Weighted over the measured sample, the free global gain is 0.0132
bits/weight (0.080 dB), almost all of it from lm_head; over the routed experts it is
0.00036 bits/weight (0.0022 dB). The experts hold 33.0B of the checkpoint's 36.3B weights
(90.9%), so even applying the sampled dense average (0.0408 bits/weight) to all remaining
weights gives about 0.004 bits/weight model-wide, under the 0.1 bits/weight and 0.3 dB stop
thresholds. A rank-one ramp control gives +1.188 bits/weight and iid Gaussian
gives +0.0004 bits/weight, so the estimator detects concentration. The deployed RHT
already whitens the within-block profile of the weights that matter. Do not pursue a
global channel permutation for the packed experts; the router-gate and lm_head gains are
dense-only and do not transfer to the experts.

## 38. Additive four-level STC2 magnitude tables for five-plane bit-plane GEMV

Assumption: constraining the four STC2 magnitude levels to the additive form c0 + c1 a + c2 b
(zero cross coefficient c3 = L00 - L10 - L01 + L11 = 0, proved in
`STCQuant/AdditiveLevels.lean`) costs little distortion and lets the routed expert bit-plane
kernel drop from seven weight planes to five (about 29 percent fewer binary MMAs). Measured
on 98,304 rotated blocks (12.58M weights) from Qwen4 layers 10 and 30, experts 0 and 37
(`benchmarks/bench_additive_levels.py`, `benchmarks/results/additive_levels_qwen4.json`):
scalar Lloyd NMSE on unit-RMS blocks is 0.03397 unconstrained and 0.03622 additive (+6.6
percent). With the deployed STCQuantTurboCodec re-encoding and antipodal choice, the deployed
float table gives NMSE 0.082837; the best additive table found by a codec-level search, LUT
{0, 49, 78, 127} scaled to maximum 1.7784, gives 0.086293 (+4.17 percent relative, paired
log ratio +0.03955 +/- 0.00019). The uniform additive table {15, 51, 87, 123} gives 0.089458
(+7.99 percent). The plane identity is exact, but the five-plane kernel with LUT
{1, 49, 79, 127} (`patches/stc2_bitplane_additive.cu`,
`benchmarks/bench_bitplane_additive.py`, `benchmarks/results/additive_kernel_qwen4.json`)
matches the integer oracle to 8.6e-8 relative and runs 6.876 vs 6.784 us on gate_up (8 experts,
1024 x 2048) and 3.446 vs 3.865 us on down (2048 x 512), implying 0.413 vs 0.426 ms/token
over 40 layers, a small gain of 0.013 ms/token. Because L00 = 0 removes another plane and the
sum term, the four-plane LUT {0, 49, 78, 127} runs 6.185 and 3.317 us, 0.380 ms/token, a small
gain of 0.046 ms/token. The expert GEMV is bandwidth bound (about 650 GB/s on 275 MB/token),
so removing 29 to 43 percent of MMAs yields at most 11 percent kernel time and under 0.05 ms
per token, while NMSE worsens 4.2 percent. Do not replace the deployed seven-plane table with
an additive table for speed.

## 53. Cross-expert gauge-aligned centroid / SVD quotient coding on Qwen4 and DeepSeek-V4.1

Assumption: after aligning routed SwiGLU experts under the exact neuron-permutation and
up/down-scaling gauge group `Perm J x (R^*)^J`, experts in the same layer share a common
centroid or low-rank subspace (`gamma = sum ||W_e - W_bar||^2 / sum ||W_e||^2 << 1`),
lowering the per-expert rate floor by `log4(1/gamma)` bpw.

Proved (`STCQuant/ExpertGaugeQuotient.lean`, verified in `./scripts/verify_lean.sh`, 785
theorems): `swiglu_gauge_invariance`, `centroid_residual_pythagoras`,
`residual_energy_strict_drop`, `quotient_rate_reduction`, and `shared_centroid_factorization`.

Measured directly on decoded rotated-domain routed experts (exact Frobenius/inner-product
invariance under orthogonal RHT-128, Hungarian `linear_sum_assignment` over 512 neurons):

| Layer (E sampled) | Random-Orthogonal Floor `(E-1)/E` | Raw Centroid `gamma` | SVD Top-1/4/8 `gamma` (Random Floor) | Gate Perm-Aligned `gamma` (`dR`) | Up Perm+Sign `gamma` (`dR`) |
|---|---:|---:|---|---:|---:|
| Qwen4 L10 (`E=64`) | `0.98438` | `0.98365` | `0.9830 / 0.9329 / 0.8673` (`0.9844 / 0.9375 / 0.8750`) | `0.97480` (`0.0184 bpw`) | `0.97613` (`0.0174 bpw`) |
| Qwen4 L25 (`E=64`) | `0.98438` | `0.98315` | `0.9792 / 0.9261 / 0.8586` (`0.9844 / 0.9375 / 0.8750`) | `0.97539` (`0.0180 bpw`) | `0.97758` (`0.0164 bpw`) |
| DSV41 L10 (`E=32`) | `0.96875` | `0.96859` | `0.9668 / 0.8682 / 0.7377` (`0.9688 / 0.8750 / 0.7500`) | `0.96408` (`0.0264 bpw`) | `0.96404` (`0.0264 bpw`) |

Cause: both Qwen4 and DeepSeek-V4.1 include always-on shared experts that already absorb the
layer-wide common component during training, leaving routed experts mutually orthogonal up to
random-matrix finite-sample fluctuations (`< 0.01 bpw` true shared energy).

Disposition: do not build a cross-expert centroid or SVD delta codec for Qwen4 or DeepSeek-V4.1.
Sub-2-bit compression must come from better uniform codebooks (`STC1` / `STC1.5`) and
per-expert routing-frequency allocation (`AM/GM = 2.94`).

## 54. Bare fixed-rate $D_4$ and $E_8$ spherical-shell lattice quantization at $R \le 2.5$ bpw

Assumption: replacing 1D/2D trellis quantization with bare fixed-rate higher-dimensional
coset lattices ($D_4$ Hurwitz quaternions, $E_8$ integral octonions) truncated to modular
theta-series shells ($\Theta_{D_4}$, $\Theta_{E_8} = E_4$) closes the gap to Shannon's
$2^{-2R}$ floor without an entropy coder or trellis.

Proved (`STCQuant/LatticePacking.lean`, `finite_dim_shannon_strict_gap` and
`lattice_packing_tower_bounds`):
- At every finite dimension $D > 0$, the Zador-Gersho shaping factor satisfies $S(D) > 1$,
  so no finite-dimensional lattice attains $4^{-R}$.
- Even at high rate, fixed-width $E_8$ has asymptotic floor $C_8 < 1.376$ (`+1.38 dB`),
  already worse than our 16-state 128D trellises (`STC1`: `+0.59 dB`, `STC1.5`: `+1.04 dB`,
  `STC2`: `+1.22 dB`).

Measured on `2,048` unit-RMS block-128 Gaussian vectors (exact RHT-128 distribution):
- `D_4` fixed shells: `+2.37 dB` (`1.25 bpw`, 25/32 pts), `+3.03 dB` (`1.50 bpw`, 49/64 pts),
  `+3.89 dB` (`2.00 bpw`, 169/256 pts).
- `E_8` fixed shells: `+1.58 dB` (`1.00 bpw`, 241/256 pts), `+2.88 dB` (`1.50 bpw`, 2401/4096 pts),
  `+2.67 dB` (`2.00 bpw`, 56881/65536 pts).
- Entropy-coded `D_4` matches theory (`+1.14 dB` at `1.51 bpw`, `+1.13 dB` at `1.93 bpw`),
  confirming the `+1.5 to +3.0 dB` fixed-rate loss comes from non-power-of-2 theta-series
  shell sizes and radial tail overload.

Disposition: rejected as a standalone fixed-rate codebook. Keep 128D controller-form
trellises (`STC1`, `STC1.5`, `STC2`) for within-matrix coding; any $D_4$/$E_8$ use would
only help as an inner coset partition inside a trellis (at most `0.3 to 0.6 dB` ceiling)
at the cost of breaking 3-plane `mma.b1` bit-plane algebra.

## 55. Per-survivor reduced-state Viterbi (RSSE) as the cheap offline encoder for long-window F2BP
* **Idea:** Run exact compare-select Viterbi on the newest `k` window bits of an `F2BP(R=2, L=24, P=6)` code and let each of the `2^k` survivors carry its own older bits (reduced-state sequence estimation, per-survivor processing). This replaces the beam's global top-`M` select with `2^R` compares per state. `k = L - R` is exact Viterbi.
* **Protocol:** `benchmarks/bench_f2bp_search.py`, `benchmarks/results/f2bp_search_gauss.json`. i.i.d. N(0,1), 64 rows x 1024, one mask seed, newest bits on the top two planes, 1 to 4 older taps per plane, 5 least-squares level refits for each search. Gaps are against `D(2) = 1/16`. Exact Viterbi matched a beam wider than the state space on 8 rows (path costs equal).
* **Result (gap in dB at matched transitions per weight):** 64: beam `M=16` +1.557, exact `L=6` +1.627, RSSE `k=4` +2.209. 256: beam +1.228, exact `L=8` +1.361, RSSE +1.667. 1024: beam +1.070, exact `L=10` +1.195, RSSE +1.321. 4096: beam +1.000, exact `L=12` +1.084, RSSE +1.152. Beam `M=8` (32 transitions) gives +1.834. Wall time was the same within 10% for all three at each budget (numpy, CPU).
* **Exact cause:** Bucketing survivors by their newest bits forces diversity in the bits the future reads least. The long tail, which carries the code's memory, is then decided by one survivor per bucket. The global beam keeps the best paths wherever their recent bits fall. The best measured search in this setup is the plain beam on the long window, which beats exact short-window Viterbi at every matched budget by 0.07 to 0.13 dB.
* **Scope:** Random sparse masks, not searched or Ungerboeck codes; Gaussian source only. This code reaches +1.00 dB at `M=1024`, not the +0.54 dB reported for `F2BP` in an earlier session, whose script and JSON are not in the repository.

## 56. Old-tap fine-plane masks to tighten FutureBound
* **Idea:** Restrict taps of planes that take no new bit to positions `[lo, L)` so more plane-depth pairs are fixed and the admissible future bound is tighter.
* **Protocol:** `benchmarks/bench_f2bp_vs_stc2.py --old-taps`, `benchmarks/results/f2bp_vs_stc2_structured.json` key `old_taps`. `F2BP(R=2, L=24, P=6)`, shaped levels, 64 rows x 1024 Gaussian sample; report NMSE and gap in dB against `D(2) = 1/16`.
* **Result:** `lo = 2, 12, 18` gives `14, 28, 38` fixed plane-depth pairs but bound-ranked NMSE worsens: `M=32` is `0.0815, 0.0855, 0.0900` and `M=256` is `0.0740, 0.0783, 0.0826`; plain beam `M=256` is `0.0798, 0.0978, 0.1251`.
* **Exact cause:** Fine planes that read only old bits force the beam to commit bits whose fine-level effect appears 6 or more steps later. The level-set limit is mask-invariant because a full-rank map gives uniform symbols, so the loss is search loss. Bound tightness is the wrong objective for masks.
* **Scope:** Fixed shaped levels, one Gaussian draw, random sparse masks; not a full rank or mask search.

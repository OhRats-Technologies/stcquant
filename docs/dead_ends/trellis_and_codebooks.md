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

Proved (`STCQuant/ExpertGaugeQuotient.lean`, verified in `./scripts/verify_lean.sh`, 931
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

## 57. Direct multi-bit uncoded-coset (R=3,4) and sign-antipodal F2BP codecs over minimal-stage F2BP-{1,2}
* **Idea:** Replace multi-stage residual `F2BP-{1,2}` (2-stage `[2,1]` at `R=3`, `[2,2]` at `R=4`) with a single-stage `R=3` or `R=4` `F2BP` code using 1 coded bit plus `R-1` uncoded coset bits, or a 1-bit sign-antipodal code (`u in {-1, +1}` with `m_0 = 0x7F`), to get lower NMSE or fewer `mma.b1` planes at the same bit rate.
* **Proved (`STCQuant/F2BP/StartupAndProjection.lean`, `minimal_stage_code_factor_optimal`):** Adding uncoded bits without expanding the trellis state space preserves the coarse coset structure, so the rate-distortion code factor `c = D / 4^{-R}` grows faster than the multiplicative product of minimal stages (`c_1 = 1.1586`, `c_2 = 1.2471`).
* **Measured (`stcquant/f2bp_codec.py`, i.i.d. N(0,1), `D_c = 512`):**
  - `R = 3`: direct 1-coded + 2-uncoded `F2BP-3` gives `NMSE = 0.0323` (`+3.15 dB` vs `D(3)`), whereas 2-stage balanced fresh `F2BP-[2,1]` with `2x2` Gram LS gives `NMSE = 0.0226` (`+1.60 dB`, `-1.55 dB` better).
  - `R = 4`: direct 1-coded + 3-uncoded `F2BP-4` gives `NMSE = 0.0149` (`+5.81 dB` vs `D(4)`), whereas 2-stage balanced fresh `F2BP-[2,2]` with `2x2` Gram LS gives `NMSE = 0.00612` (`+1.94 dB`, `-3.87 dB` better).
  - `R = 1` sign-antipodal (`-1/+1` with uncoded sign bit): `NMSE = 0.3634` (`+1.62 dB`, Lloyd-Max 1-bit limit), whereas 6-plane `nu=6` `F2BP-1` (masks `[85, 97, 110, 71, 36, 56]`, `s_init = 1`) reaches `NMSE = 0.2896` (`+0.64 dB`, `-0.98 dB` better).
* **Disposition:** Rejected. Compose every integer rate `R >= 1` from only two primitives (`F2BP-2` and `F2BP-1`) via `floor(R/2)` stages of `F2BP-2` plus `R mod 2` stage of `F2BP-1`, using fresh per-stage RHT, balanced `s_init`, alternating row signs, and joint `S x S` Gram LS FP16 scales.

## 59. High-rate promotion, spherical trellis R6/R7, and p_self routing allocation above 38 GB on Qwen4-35B-A3B
* **Idea:** Close the high-rate `93.0% to 93.3%` Top-1 plateau above `38 GB` by testing single-stage spherical trellis codes (near-ideal code factor), targeted dense/Engram/routed/depth promotion, and p_self-derived per-expert rate allocation.
* **Protocol:** `benchmarks/run_qwen4_highrate_promotion.py`, `benchmarks/run_qwen4_routed_promotion.py`, `benchmarks/run_qwen4_r8_engram_promotion.py`, `benchmarks/run_qwen4_depth_promotion.py`, `benchmarks/run_qwen4_spherical_eval.py`, and `benchmarks/run_qwen4_pself_eval.py`; raw JSON files `benchmarks/results/qwen4_*_promotion.json`, `qwen4_spherical_eval_R6.json`, `qwen4_spherical_eval_R7.json`, and `qwen4_pself_eval*.json`. WikiText-103 evaluation (4,094 tokens); Unsloth reference is size-interpolated from its 11-set suite.
* **Measured:**
  - Prior frontier baselines: `F2BP-Law2-G6D6E4` `39.00 GB`, KLD `0.03461`, Top-1 `91.99%`; `F2BP-Law2-G6D6E5` `41.88 GB`, KLD `0.03223`, Top-1 `93.01%`; `F2BP-Dyn-G6D6E5-BF16T` `43.76 GB`, KLD `0.02932`, Top-1 `93.33%`.
  - Spherical trellis: `Spherical-FullBF16-R6` `45.99 GB`, KLD `0.02602`, Top-1 `93.40%`; `Spherical-FullBF16-R7` `52.58 GB`, KLD `0.02549`, Top-1 `93.82%`. Unsloth interpolated at `52.58 GB` is KLD `0.02444`, Top-1 `94.56%`. Spherical R6/R7 NMSE falls 4x while KLD changes only `0.0005`, so average weight NMSE is not the bottleneck.
  - Targeted promotion: `Promo-Law2-G6D6E8` `49.88 GB`, KLD `0.03165`, Top-1 `93.01%`; `Promo-FullBF16-G6D6E8` `51.76 GB`, KLD `0.02744`, Top-1 `93.33%`; `Promo-FullBF16-G7D7E6` `50.41 GB`, KLD `0.02494`, Top-1 `93.65%`; `Promo-FullBF16-G8D8E8` `59.88 GB`, KLD `0.02141`, Top-1 `94.16%` versus Unsloth interpolated at `59.88 GB` KLD `0.01892`, Top-1 `95.26%`.
  - Depth-band promotion: early 5 BF16 layers `56.77 GB`, KLD `0.02624`, Top-1 `93.40%`; early 10 BF16 layers `61.78 GB`, KLD `0.02452`, Top-1 `93.67%`, both worse per byte than uniform routed R8.
  - p_self routing: uncompressed BF16 logit sampling correlates with WikiText routing (`mean r = 0.768`, log `r = 0.901`); matched R6-budget allocation gives `Pself-Ref-FullBF16-GmixR6` `46.32 GB`, KLD `0.02540`, Top-1 `93.21%`. Low-rate F2BP checkpoint rollout p_self correlation is near zero (`mean r = 0.0073`).
* **Exact cause:** Discrete router amplification, not scalar codec NMSE, sets the high-rate floor. Diagnostic on the same harness: exact BF16 gives `KLD = 0`; Engram-only spherical R6/R7/R8/R10 give `KLD = 0.02231, 0.02249, 0.02107, 0.02208` while Engram NMSE falls from `2.5e-4` to `6.6e-7`; router top-8 set differences versus BF16 average `28.9%, 29.0%, 28.9%` for R6/R7/R8 with `~6%` already at layer 1; and changing one Engram weight by one BF16 ULP at token 0 gives `KLD = 0.00998` and Top-1 `97.24%`. Dense/Engram/depth promotions have poor marginal KLD per GB because any lossy perturbation reaches the same routing-divergence floor. The hybrid lossless-prefix result in `qwen4_hybrid_highrate.json` avoids the floor by keeping early layers exact.
* **Disposition:** Rejected as a lossy high-rate fix above `45 GB` (where the `0.022` Engram routing-divergence floor dominates) and for low-rate F2BP rollout `p_self` (`r = 0.0073`). In the routed-dominated regime (`13.9 to 41.1 GB`), uncompressed BF16 `p_self` (`r = 0.768`) paired with `F2BP-{1,2}` cuts KLD by up to `48.3%` and strictly beats matched Unsloth `UD-Q4_K_XL` and `UD-Q5_K_XL` (`benchmarks/results/qwen4_breakthrough_matched_2046.json`).

## 60. Expert-selective lossless allocation instead of an exact prefix above 38 GB on Qwen4-35B-A3B
* **Idea:** Allocate exact BF16 storage to the most-used experts across all layers instead of to an exact prefix of routed layers, since routing usage is skewed (`top 30%` experts cover `91.6%` of token assignments on WikiText and `p_self`/WT rankings correlate).
* **Protocol:** Diagnostic runs with exact Engram and exact top-N experts per layer (`Top20`, `Top30`, `Top40` by `p_self`, `p_self` mass, or oracle WT counts), remaining experts spherical R6; compare against exact prefix layers at matched size. `benchmarks/run_qwen4_hybrid_highrate.py` records the exact-prefix alternative.
* **Measured:** At matched `62.3 GB` text size, exact prefix `K=12` all-R6 gives KLD `0.01532`, Top-1 `94.700%`; `Top30-pSelf` gives KLD `0.02348`, Top-1 `93.356%`; `Top30-WT` oracle gives KLD `0.02304`, Top-1 `93.747%`. Even `Top40-pSelf` at `64.1 GB` only reaches KLD `0.02191`, Top-1 `94.064%`.
* **Exact cause:** Early sequence tokens routed to a rare quantized expert seed the same routing-divergence floor; average token coverage is not the right objective. Keeping every token exact in early layers removes all seeds in those layers.
* **Disposition:** Rejected. Use a contiguous exact prefix (plus lossless Engram/dense trunk) rather than expert-selective exactness for high-rate quality.

## 61. Intermediate hybrid lossless-prefix schedules at 55 to 61.4 GB on Qwen4-35B-A3B
* **Idea:** Apply the high-rate lossless-Engram plus exact-routed-prefix hybrid at intermediate sizes by trading late-layer R6/R5 rate for longer prefixes, targeting `32 to 60 GB`.
* **Protocol:** Exact BF16 Engram, dense/embedding trunk, and first K routed layers charged at measured static arithmetic entropy (`10.4678/10.5106/10.53` bits/weight); tail layers spherical R4/R5/R6. Raw table in `benchmarks/results/qwen4_hybrid_intermediate_sweep.json`; codec roundtrip in `benchmarks/results/qwen4_lossless_bf16_codec.json`.
* **Measured:** At `60.51 GB`, `Hybrid-K12-R6` gives KLD `0.01532`, Top-1 `94.700%` versus Unsloth interpolated `0.01845`, `95.32%`; `Hybrid-K16-R6` at `62.28 GB` gives `0.01258`, `95.383%` versus `0.01712`, `95.49%`. Lower-size schedules lose both or Top-1: `K14-allR5` `58.78 GB` KLD `0.02044`, Top-1 `94.358%` versus `0.01975`, `95.15%`; `K19-6R5-15R4` `59.98 GB` KLD `0.02238`, Top-1 `94.064%` versus `0.01884`, `95.27%`; `K20-R4` `60.02 GB` KLD `0.02578`, Top-1 `93.747%`.
* **Exact cause:** Lossless Engram plus lossless dense/embed costs `30.54 GB`; below about `62 GB` the remaining routed budget forces tail error large enough to lose more Top-1 than extending the exact prefix recovers. The hybrid only beats Unsloth on both metrics at the `61 to 62 GB` frontier (`K18` mixed R6/R5 schedules).
* **Disposition:** Rejected for uniform spherical tails at `55 to 61.4 GB`. Replaced by short exact-prefix (`K = 4`) + `p_self` `F2BP-{1,2}` tail (`Hybrid-Q6-K4-PselfR4.5`, `51.37 GB`, matched KLD `0.02635`, Top-1 `93.45%`), which strictly beats matched Unsloth `UD-Q6_K_XL` (`52.21 GB`, `0.03202 / 91.89%`).

## 62. Mid-size sub-lossless Engram rows, seed selection, and depth-graded tail rates on Qwen4-35B-A3B
* **Idea:** Recover middle-size Top-1 by combining exact frequent Engram rows with quantized rare rows, selecting a better Engram rotation seed, or grading tail rate toward early post-prefix layers at matched bytes.
* **Protocol:** Isolated Engram and hybrid runs on the cached WikiText-103 `4,094`-token harness; raw values in `benchmarks/results/qwen4_mid_negative_diagnostics.json`.
* **Measured:** Keeping top `10/20/50%` WikiText Engram rows exact and quantizing the rest at R6 gives `KLD = 0.02484 / 0.02287 / 0.02292` and Top-1 `93.23 / 93.82 / 93.36%`, versus all-R6 `0.02231 / 93.67%`; six R6 rotation seeds span KLD `0.02128 to 0.02419` and Top-1 `93.04 to 93.92%`. Depth-graded R7/R5 tails at `60.51 GB` (`K12`) give `KLD = 0.01632`, Top-1 `94.773%`, versus uniform R6 `0.01532 / 94.700%`, and at `62.28 GB` (`K16`) give `0.01234 / 95.213%` versus `0.01258 / 95.383%`.
* **Exact cause:** The routing instability is all-or-nothing: quantizing a subset of rows still seeds the divergence, and seed/gradient changes trade a small KLD gain for no useful Top-1 gain. Exact BF16 Engram plus lossless dense/embed consumes `30.54 GB`, leaving insufficient routed bytes below about `61 to 62 GB` for a dual-metric win.
* **Disposition:** Rejected for the `32 to 61 GB` range. The all-size objective remains blocked on a lower-cost way to preserve Engram-induced routing decisions or a corrected local evaluation protocol.

## 63. Router-metric eigenbasis split quantization of Engram rows on Qwen4-35B-A3B
* **Idea:** The layer-1 router weight projected through each Engram value-projection head gives an anisotropic sensitivity matrix (`AM/GM ≈ 2.6`; top-64 eigenvectors carry `89%` of energy). Allocate higher rate to the top-sensitivity 64 coordinates and lower rate to the bottom 64 at matched total bytes.
* **Protocol:** Isolated Engram active-row quantization and cached WikiText-103 `4,094`-token evaluation; raw values in `benchmarks/results/qwen4_mid_negative_diagnostics.json`.
* **Measured:** Uniform spherical rope R6 (`784` bits/row including one scale) gives KLD `0.022309`, Top-1 `93.674%`, NMSE `2.504e-4`. Matched-bit D64 uniform gives KLD `0.022893`, Top-1 `93.527%`, NMSE `2.824e-4`. Router-metric top/bottom split at `7/4.75` bpw gives KLD `0.023358`, Top-1 `93.698%`, NMSE `7.206e-4`; reverse split gives `0.022981`, `93.723%`, NMSE `6.950e-4`.
* **Exact cause:** Splitting a 128-dimensional row into two D64 spherical codes adds scale/shape overhead and worsens code factor enough to outweigh the `AM/GM 2.6` metric shaping, and the routing floor is insensitive to the resulting NMSE direction.
* **Disposition:** Rejected as a mid-size Top-1 fix. The `32 to 61 GB` range remains blocked on the exact-Engram size floor plus routing-divergence sensitivity.

## 64. Shorter-context evaluation as a fix for the local BF16 routing-divergence floor on Qwen4-35B-A3B
* **Idea:** If 2,048-token context amplifies early perturbations through the recurrent causal path, evaluate on matched shorter prefixes (64, 128, 256, 512 tokens) where the reference logits are still exact causal prefixes of the cached BF16 chunks.
* **Protocol:** Isolated Engram spherical R6/R8 against cached BF16 prefixes; `benchmarks/results/qwen4_short_context_engram_diag.json`.
* **Measured:** Engram R6 gives KLD `0.02774 / 0.02535 / 0.02339 / 0.02183` and Top-1 `92.86 / 93.31 / 94.31 / 94.33%` at context `64 / 128 / 256 / 512`; Engram R8 gives KLD `0.04331 / 0.03365 / 0.02676 / 0.02415` and Top-1 `91.27 / 93.31 / 94.90 / 94.62%`. Exact BF16 gives zero at every length.
* **Exact cause:** Routing divergence occurs inside each token's 40-layer MoE path, not primarily through long-context accumulation. Shorter context changes the stochastic error realization but does not remove the floor; R8 is not consistently better than R6.
* **Disposition:** Shorter-context protocol rejected as a substitute. Resolved by building the exact matched 2,046-token `llama-perplexity --kl-divergence` protocol (`benchmarks/make_llama_ref_logits.py`, `benchmarks/run_unsloth_gguf_matched.py`).

## 65. Oversized exact prefix (`K >= 10..12`) starving the lossy tail at the 51 to 52 GB Q6 tier
* **Idea:** Maximize the number of lossless BF16 prefix layers (`K = 10` or `K = 12`) under the `52.21 GB` `UD-Q6_K_XL` budget while letting the remaining `40 - K` routed layers absorb the rate reduction (`R_mean = 3.5` or `3.0`).
* **Proved (`STCQuant/Allocation/ParetoSolver.lean`, `hybrid_tail_rate_strictly_decreasing` and `hybrid_beats_lossy_iff`):** Whenever `R_exact > R_bar`, each additional exact layer strictly reduces `R_tail(K) = (L * R_bar - K * R_exact) / (L - K)`. An exact prefix beats a shorter prefix only if its butterfly-floor drop strictly exceeds the tail-starvation distortion cost.
* **Measured (`benchmarks/results/qwen4_breakthrough_matched_2046.json`, exact matched 2,046-token protocol):**
  - `K = 12`, `R_mean = 3.0` (`51.82 GB`): matched KLD `0.03796`, Top-1 `92.13%` (worse KLD than `UD-Q6_K_XL` `0.03202`).
  - `K = 10`, `R_mean = 3.5` (`51.81 GB`): matched KLD `0.02786`, Top-1 `92.03%`.
  - `K = 6`, `R_mean = 4.2` (`51.48 GB`): matched KLD `0.02688`, Top-1 `92.57%`.
  - `K = 4`, `R_mean = 4.5` (`51.37 GB`): matched KLD `0.02635`, Top-1 `93.45%`.
* **Disposition:** Rejected `K >= 10` at the 51 to 52 GB tier. Use `STCQuant/Allocation/ParetoSolver.lean` to pick the short prefix (`K = 4..6`) that keeps the `p_self` tail above `R_mean >= 4.2`.

## 69. Sweep-picked soft-boundary routing scale `rb_0.03` as an optimum and as a Top-1 lever on Solver-34G
* **Idea:** Rao-Blackwellized soft-boundary routing (blend experts `k` and `k+1` with weight `q = Phi(M / (sqrt(2) sigma))`, `sigma = c * std_e(g)` per token) with `c = 0.03` is the best scale and raises Top-1 agreement on the 34.40 GB Solver-34G checkpoint.
* **Measured (paired per-token readout of the same layer-39 states, `benchmarks/analyze_rb_paired.py`, `benchmarks/results/qwen4_solver34g_rb_paired.json`; matched 2,046 tokens, 64-token block bootstrap, 95% CI):**
  - KL vs hard top-8: `c = 0.03` gives `-0.00414` `[-0.00671, -0.00178]` (real, about `-12%`); `c = 0.05` gives `-0.00249` `[-0.00580, +0.00162]`; `c = 0.08` gives `-0.00278` `[-0.00562, +0.00059]`.
  - Top-1 vs hard top-8: `c = 0.03` gives `+0.50 pp` `[-0.55, +1.51]` (62 tokens gained, 50 lost); not significant.
  - Between scales: `0.03` vs `0.05` is indistinguishable on KL and Top-1; `0.03` vs `0.08` is indistinguishable on KL and `+0.96 pp` `[+0.25, +1.66]` on Top-1.
  - Readout numerics alone move Top-1: the CPU FP32 readout gives `94.04%` for `rb_0.03` where the GPU BF16 readout logged `94.18%` (3 tokens). Matched PPL rises from `8.554` to `8.588`.
* **Exact cause:** The posterior `q` is Bayes-optimal only when `sigma` equals the true margin-noise scale. The squared-error risk is `E[q*(1-q*)] + E[(q_sigma - q*)^2]`, so a one-parameter sweep has an interior minimum at the calibrated scale; non-monotonicity is predicted, not anomalous. With `sigma = c * std_e(g)`, router-input error `dx`, `||dx|| = eps * ||x||`, and router rows that look isotropic along `x` and `dx` (hypothesis, unverified), the margin noise std is `sqrt(2) * eps * std_e(g)`, so the calibrated `c` equals the relative router-input error `eps_L`. That error grows with depth, so a single `c` is a compromise across layers and the KL bowl is flat between `0.03` and `0.08`.
* **Disposition:** Keep soft-boundary routing as a measured KL lever (`-12%`, zero bytes, `1x` compute). Do not hardcode `RB_SIGMA = 0.03` or claim a Top-1 gain. Replace `c` with a per-layer `eps_L` (measured from paired BF16 and quantized router inputs, or predicted from codec distortion), and run every rb tier with its hard-routing baseline in the same pass, saving per-token arrays for paired intervals.

## 70. Linear error-energy recursion (`rho = 1`, isotropic transfer) as the online noise scale for calibrated routing
* **Idea:** Estimate the router-input relative error online as `eps^2 = V / ||x||^2` with `V <- V + U` (`STCQuant/F2BP/RoutingCalibration.lean`, `accumulated_error_closed_form` with unit gains), `U` from per-expert codec distortion and the blend residual `q (1 - q) ||dy||^2`.
* **Measured (`benchmarks/run_qwen4_calibrated_routing.py`, `benchmarks/results/qwen4_calibrated_routing_34g.json` diag, Solver-34G):** at L2 the PLE term is exact when self-simulated (true `1.260e-2`, predicted `1.245e-2`), but `V` is `0.64x` the true residual error energy and predicted router `eps^2` is `5e-4` against true `3.9e-3`; by L20 to L40 the gap is `25x` to `90x` with per-token log-correlation `0.21`. End to end it gives `-0.00240` KL vs hard routing, CI `[-0.00509, +0.00046]`.
* **Exact cause:** Two modelling hypotheses fail. Unit gain drops the Jacobian propagation of upstream error through attention, GatedDeltaNet and experts. Isotropic transfer ignores the per-stream RMS normalization of the hyper-connection mixer, where low-norm streams dominate the relative error of the router input.
* **Disposition:** Replaced by the shadow self-simulation (`cal_shadow`): one extra forward of the quantized model with a fresh draw of the codec noise law gives `eps^2` within `1%` to `10%` of the truth at every layer (per-token log-correlation `0.74` to `0.96`) with no data and no constant.
* **Protocol note:** Exact BF16 forwards that differ only in numerics disagree at the routing-flip floor: H200 vs 3090 stored references KL `0.02424` (Top-1 `93.35%`), 3090 reference vs the in-run layer-streamed BF16 path `0.02390` (`92.91%`), H200 reference vs in-run `0.02308` (`92.96%`). The gap is not a missing kernel; any change of reduction order crosses router margins. Routing comparisons are therefore scored against the in-run BF16 path with identical kernels (`benchmarks/analyze_calibrated_vs_inrun_bf16.py`), and cloud runs must regenerate their reference in the same environment.

## 71. Two or three fixed table passes for empirical-table ECTCQ, and hand-paired (delta, lam) rate tables
* **Idea:** `_run_ectcq_emp_gpu` with `n_em = 2..3` encode/re-estimate passes and the hand-written `_GAUSS_LOW_RATE_TABLE` (rate to `(delta, lam)`) give the code's operating curve.
* **Measured (N(0,1), 65,536 x 256 samples, `delta = 0.83`, `lam = 0.9`):** per-element Lagrangian `D + lam R` is `1.163` after 2 passes, `1.006` after 4, `0.9727` after 16, `0.9698` after 64 and `0.96978` at the stopping rule (287 passes). At `R = 2` and `R = 6` the rule stops after 13 and 16 passes. A golden-section search on `log delta` alone found local minima (step `0.83` at `lam = 0.91`, then `0.108` at `lam = 0.55`, `+0.62 dB`); a log-delta scan before refinement gives a monotone step and `+0.33` to `+0.38 dB` from Shannon at `R = 0.5` to `1.1`.
* **Exact cause:** The table update is a coordinate step on the Lagrangian; at low rate the zero-symbol mass moves slowly, so a fixed small pass count stops far from the fixed point, and `J(delta)` at fixed `lam` is not unimodal.
* **Measured on real experts (32 gate_up matrices of layer 10, shared slope):** the Lagrangian after 8 passes is within `0.012%` (unit slope `0.3`, `1.16 bpw`), `0.0003%` (`0.0297`, `2.84 bpw`) and `0.0004%` (`1.2e-4`, `6.81 bpw`) of the value at the stopping rule, at `1/25` to `1/30` of the time; after 2 passes the gap at `1.2 bpw` is `0.4%`. Real RHT-rotated weights converge much faster than the i.i.d. Gaussian case above.
* **Disposition:** Passes now run while `D + lam * bits` decreases (`n_em` is only a compute cap, reported with results). The step for a slope comes from `benchmarks/results/ectcq_slope_calibration.json` (`scripts/pack/calibrate_ectcq_slope.py`, scan then refine). The legacy table remains only for the rate-targeted `encode_reconstruct_platonic`.

## 75. Per-weight IMUL-hash bitshift trellis and 6-plane GF(2) FP16-reconstructed bit-plane trellis on RTX 3090

Assumption: (a) a register-only `IMUL`-hash Triangular-Gaussian bitshift trellis (`decode_tri_half2`),
(b) a 6-plane GF(2) bit-plane trellis (`water/kv/bitplane.py`) reconstructed into FP16 MMA fragments,
or (c) sign-factored 4D `LDS.64` Trellis-LUT (`4` dedicated sign bits + `4D` magnitude LUT)
simultaneously minimizes MSE and saturates RTX 3090 HBM2e (`sm_86`) at `B = 16`.

Measured on RTX 3090 (`sm_86`) across all 26.51B linear weights of `Muse-Glimmer-1.5-30B`:
- `IMUL`-hash Triangular-Gaussian (`2.0 bpw`, `6.63 GB`, 2 `m_tiles`/warp + `cp.async` + FP16 MMA):
  `17.01 ms` (`B = 8`), `21.40 ms` (`B = 16`, `310 GB/s`) due to half-rate INT32 `IMUL` throughput.
- 6-plane GF(2) bit-plane trellis (`2.0 bpw`, `6.63 GB`, SWAR plane gen + FP16 MMA):
  `32.49 ms` (`B = 8`) / `34.15 ms` (`B = 16`) via 5x `HADD2`, and `56.44 ms` / `54.61 ms` via 64-entry LUT.
- Sign-factored 4D `LDS.64` Trellis-LUT (`2.0 bpw`, `2 KB` SMEM): `17.25 ms` (`B = 8`) / `20.02 ms` (`B = 16`),
  only `0.53 ms` faster than 2D Bitshift-Trellis LUT (`20.55 ms` at `B = 16`), while spending `1.0 bpw` on
  explicit signs degrades $\mathcal{N}(0, 1)$ MSE (`0.09142` vs `0.08551` at `2.0 bpw`, `0.04601` vs `0.04394` at `2.5 bpw`).

Disposition: rejected in favor of a single unified **2D Bitshift-Trellis LUT** (`s_cb[256]` `1 KB` at `2.0 bpw`,
`s_cb[1024]` `4 KB` at `2.5` and `3.0 bpw`: `0.08551 / 0.04394 / 0.02424` $\mathcal{N}(0,1)$ MSE,
`19.94 to 23.15 ms` full 30B linear pass on RTX 3090, `~2.5 ms` for the 5-layer DFlash-2 drafter).

### 77. Two-stage residual 2.0+2.0 bpw Trellis2D vs single-stage byte-aligned 4.0 bpw (`S=4, Br=256`)

**Hypothesis:** Reusing the existing `2.0 bpw` (`1 KB` SMEM) 2D trellis codebook in two residual stages would provide a cheap `4.0 bpw` tier without a larger shared-memory LUT.

**Result:** On $\mathcal{N}(0, 1)$, 2-stage residual `2.0 + 2.0` scored MSE `0.00844` (`+3.34 dB` above Shannon, `2x` LDS lookups per half2), whereas single-stage byte-aligned `4.0 bpw` (`S = 4, Br = 256`, `4 KB` `s_cb[1024]`) scored MSE `0.00760` (`+2.89 dB`, `1.52x` better than scalar uniform `4.0 bpw`) and runs at `700 GB/s` (`0.190 ms` on `39936 x 6656` fused `Gate + Up`) with zero cross-word bit-unpacking.

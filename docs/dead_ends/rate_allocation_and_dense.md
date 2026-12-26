# Dead Ends: Rate Allocation Surrogates and Dense Weight Codes

Negative results on forward/Kronecker/Schur allocation proxies and uniform sub-8-bit codes for Qwen4 dense and hyper-connection weights.

Back to [master index](../DEAD_ENDS.md).

---

## 24. Scalar Lipschitz gains as forward-only allocation weights
* **Setup:** `benchmarks/bench_forward_gains.py`, Qwen4-35B-A3B heretic, 16 x 512 tokens, float32 layers, finite-difference gain `|f(h+e)-f(h)|/|e|` over 4 random directions.
* **Measured result:** Per-layer gains rise 1.5x to 2.5x when `|e|/|h|` drops from 1e-2 to 1e-3 in every layer. The suffix product at layer 30 is 11.9 at 1e-2 and 726 at 1e-3, against a backprop sensitivity ratio of 4.2 (layer 30 over 39). Ranks agree over layers 30 to 39 (Spearman 1.0), but both series are monotone in depth. On the digits toy (`bench_toy_allocation.py`) the per-layer suffix-norm weights stall at KL 4e-3 at R = 2 and 3; the exact forward Gram `J^T J` reaches 7e-5.
* **Exact cause:** The layers are not Lipschitz at small scale (plausibly the gate `sqrt(|gate|)` and top-k routing; not isolated). A worst-case scalar gain also discards direction: `readout_le_forward` bounds the readout by the per-direction Gram, not by a scalar.
* **Consequence:** `rollout_bound` and `forward_waterfill` stay valid but are not allocation weights. Forward-only allocation must keep the Jacobian geometry (`J^T J`), not one number per layer.

## 25. The Kronecker proxy `tr(G dW S dW^T)` as the error after water-filling
* **Setup:** `bench_toy_allocation.py`, 64-128-128-128-10 MLP on digits, two-sided water-filling in the eigenbases of `G` and `S`.
* **Measured result:** The realized proxy gain matches the prediction to within 25%, but the measured margin error stops near 4e-3 for R >= 2. At R = 3 the proxy gives 1.4e-5 against 5.2e-3 measured (360x). A per-sample first-order margin change matches the measurement (log correlation 0.994), so the floor is not the ReLU.
* **Exact cause (corrected by #26):** `kronecker_all_pairs` shows the proxy sums all sample pairings, but the floor is mostly a generalization gap: on calibration samples the exact error at R = 3 is 1.3e-5, on test samples 5.5e-3 (410x; 14x at R = 1, 26x at R = 2). Weights fitted on 400 samples drive error out of calibration-visible directions only.
* **Consequence:** The floor is set by how well the allocation weights estimate test-time sensitivity, not by the Kronecker factorization alone.

## 26. Exact sample-space (Schur Gram) allocation weights
* **Setup:** `benchmarks/bench_toy_schur_gram.py`, same digits MLP, 400 calibration samples. Weights are the eigenvalues of `F = M^T M` (computed through the N x N Schur Gram, `weight_operator_det_eq_schur`), with a ridge `rho * mean eigenvalue` on the complement swept over 1e-8 to 1.
* **Measured result:** Best ridge (chosen on test, favorable) is 13x, 18x and 3x worse than the Kronecker baseline in test margin MSE at R = 1, 2, 3. At R = 2, rho = 1e-8: calibration error 1.8e-6, test 7.1e-2. With 200 calibration samples test error doubles; the Kronecker baseline is unchanged. Rank-k Kronecker sums (k = 1, 2, 4) match the baseline within noise.
* **Exact cause:** `exact_zero_of_orthogonal`: rank F = N, so the exact operator is free on every direction the calibration set does not span. Water-filling memorizes that span. The Kronecker factors average over all pairings and generalize better.
* **Consequence:** More exact calibration weights are worse. The open problem is estimation: weights that predict test-time sensitivity from finite samples (shrinkage, `shrinkage_regret_bound`, or held-out selection).
* **Follow-up (zero-rate set; oracle retracted):** Calibration weights zero 42 to 55 percent of coefficients, and those carry about 2.4e-3 of test-weighted energy at both R = 2 and 3, against 8e-6 to 6e-5 on active coefficients; `zero_rate_floor` states this cost is independent of R. Weights computed on the test samples reach 3.9e-5 on those same samples, but that is in-sample, like the calibration error of 1.3e-5 on calibration samples, so it is not evidence of a recoverable gap. Split-sample upper estimates for the zero decision (max of two calibration halves, mean plus half-difference) change test error by under 10 percent. Multiplying the weights by coefficient variance fixes R = 1 (test 6.2e-3 against 4.3e-2) but not the floor. Sample scaling (Kronecker weights times variance, test exact error, R = 2 / R = 3): N = 50: 4.9 / 2.5; 100: 7.8e-2 / 6.9e-2; 200: 5.1e-2 / 3.8e-2; 400: 4.1e-3 / 3.7e-3; 1300 (calibration plus training samples): 2.2e-4 / 3.3e-5. Training samples alone: N = 400 gives 5.2e-2, N = 900 gives 2.2e-3 / 2.0e-3, so single draws at N = 400 vary by more than 10x. The floor is sample starvation, not a structural limit: it falls far faster than 1/N once N is several times the layer width (64 to 128). Qwen4 calibration used 8192 tokens for width 2048, the same ratio as the toy at N of about 500.

## 27. Per-column rate allocation on top of uniform-rate LDLQ
* **Setup:** `LDLQCeiling.lean` proves `det(L D L^T) = prod D` and that uniform-rate LDLQ exceeds pivot water-filling by exactly `AM(D)/GM(D)` of the pivots in the coding basis. Measured on the 128k-token FineWeb covariances of `bench_calibration_scaling.py` (MoE block input `S` and margin-gradient `G`, Qwen4 heretic layers 30 and 39), after a random-sign Hadamard rotation.
* **Measured result:** Pivot AM/GM is 0.04 dB (S, layer 30), 0.06 dB (S, layer 39), 0.04 dB (G, layer 30) and 0.17 dB (G, layer 39), unchanged between ridge 1e-6 and 1e-3. Eigenvalue AM/GM, the gain of feedback or transform coding over plain uniform coding, is 2.1, 3.7, 1.3 and 3.3 dB.
* **Exact cause:** Feedback reaches `det^(1/n)` in any basis, and the Hadamard rotation makes the pivots nearly equal, so uniform rate is already within 0.2 dB of the per-column optimum.
* **Consequence:** Within-tensor rate allocation adds at most 0.04 to 0.17 dB over LDLQ with the right metric on each side. The remaining prize is using the output metric at all (1.3 to 3.3 dB if the quantizer is input-only; YAQA's two-sided LDLQ covers it) and allocation across tensors and experts. Caveat: block-level `S` over all tokens, not each expert's routed inputs; `G` is the top-1 margin gradient, not the KL Fisher.

## 31. Uniform-rate STC2 (2.25 bits) for the Qwen4 dense linears

Assumption: the dense decode linears (lm_head, attention and linear-attention projections,
shared expert; 1.92 G weights, 64% of decode weight bytes) tolerate the same STC2 code as the
routed experts. Measured with the checkpoint's own encoder (`encode_rotated`, antipodal, RHT
128) and exact decode, fake-quantized against bf16 dense weights, other parts unchanged
(`benchmarks/results/dense_stc2_oracle_qwen4_{all,lmhead,nolmhead}.json`, 271 teacher-forced
tokens): all dense KL 0.380, top-1 79.3%, NLL +0.231 nats; lm_head only KL 0.129, top-1
85.2%; all except lm_head KL 0.282, top-1 79.7%. Greedy answers degenerate into repetition.
Per-row int8 on the same layers gives KL 0.0175. The rotated-domain NMSE is the same 0.083
for every kind of layer, so the sensitivity of the layer, not the code's distortion, decides.
A uniform 2.25-bit dense code is ruled out; any byte cut here needs a higher or allocated rate.

## 35. Uniform int4 for the dense decode weights

Assumption: per-128 symmetric int4 with an fp16 scale (4.125 bits) halves the 1.92 GB of
dense int8 bytes at a quality close to int8. Measured against the same bf16 reference as
dense int8 (KL 0.0176, top-1 0.934, NLL +0.005; 271 teacher-forced tokens):
plain int4 on all dense linears KL 0.145, top-1 0.863, NLL +0.149; after the RHT-128
rotation KL 0.089, top-1 0.889, NLL +0.031. Split (rotated): lm_head alone KL 0.023,
NLL +0.008 (near int8); everything except lm_head KL 0.063, NLL +0.020. Uniform int4 on
the projections fails; only lm_head is near the int8 level
(`benchmarks/results/dense_int4*_oracle_qwen4*.json`).

Refinement with better quantizers (same-run 271-token oracle, `benchmarks/bench_int4clip_oracle.py`,
`benchmarks/results/int4clip_qwen4.json`): calibration-refined clipping reduces the best
all-dense rotated int4 KL from 0.089 to 0.054 (top-1 0.911, NLL +0.031, 4.125 bits/weight)
but not to the 1.5x dense-int8 gate (0.026). Asymmetric zero points lower offline weight
NMSE but their calibration output NMSE stays above the clipped-rotated variant, so they were
not oracle-tested. The lowest-KL mixed allocation (int4 lm_head, int8 elsewhere) has KL 0.035,
NLL -0.003 and 1.674 GB, saving 0.247 GB (0.29 ms at 859 GB/s), and still fails KL; a four-kind
mixed allocation saves 0.810 GB (0.94 ms) but has KL 0.047. No positive-gain allocation passes
all three gates; uniform int4 remains closed.

Re-gated against the corrected (layer-0 fixed) model, 2026-12-16
(`benchmarks/bench_dense_gptq_oracle.py`, `benchmarks/results/dense_gptq_oracle_qwen4.json`).
The test covers the attention, linear-attention and shared-expert linears (1.41 G
weights, lm_head excluded) on 782 held-out tokens, with the int8 yardstick in the same run:

| code | bits/weight | KL | KL SE | top-1 |
|---|---:|---:|---:|---:|
| int8 per row | 8 | 0.020 | 0.004 | 95.3% |
| int4 rotated, RTN | 4.125 | 0.097 | 0.020 | 88.5% |
| GPTQ int4, no rotation | 4.125 | 0.077 | 0.015 | 89.3% |
| GPTQ int4, rotated | 4.125 | 0.050 | 0.010 | 92.3% |

GPTQ used 8,192 WikiText train tokens. Hessian error feedback halves the rotated-int4
KL but stays at 2.5 times int8, above the 1.5x gate. Data-free RHT plus STC2 at 2.25
bits (`dense_stc2_oracle_qwen4_nolmhead.json`) gives KL 0.28. Uniform 4-bit dense
remains closed. The remaining byte lever is a per-matrix mix of GPTQ-rotated int4 and int8.

## 37. Per-block Hadamard seed selection for uniform dense int4

Assumption: best-of-S sign seeds per 128-block lowers rotated int4 weight NMSE enough to
change the dense oracle verdict. Proved (`STCQuant/SeedSelection.lean`): absmax int4 error
at most s/2 inside the clip range, block MSE at most A^2/196, any orthonormal rotation peak
at least the RMS, and exact rate 4 + 16/128 + log2(S)/128 (4.1875 at S=256, 4.21875 at
S=4096). Measured (`benchmarks/bench_seedsel_offline.py`,
`benchmarks/results/seedsel_qwen4.json`) over all 311 dense linears and 14,981,120 blocks:
energy-weighted NMSE drops from 0.01373 at S=1 to 0.00891 at S=16 and 0.00726 at S=256
(47.1 percent relative reduction), beating matched-bit per-64 fp16 scale (0.01157 at 4.25
bits) and 5-bit on the worst 6.25 percent blocks (0.01152 at the same 4.1875 bits). The
same-run 271-token oracle (`benchmarks/bench_seedsel_oracle.py`) improves all-dense KL from
0.0892 to 0.0597 and top-1 from 0.889 to 0.911, but NLL worsens from +0.031 to +0.055 and
KL remains above the 1.5x dense-int8 gate 0.0264 (dense int8 KL 0.0176, NLL +0.0046).
Without lm_head, KL is 0.0476 and NLL +0.0311, also failing. Seed selection at S=256 costs
1.0037 GB (67/16 bits per weight), only 0.0150 GB more than plain rotated int4 and 0.9175
GB less than dense int8 (1.07 ms/token at 859 GB/s, large gain class), but no
seed-selected configuration passes. Uniform dense int4 cannot be rescued by per-block seed
selection; any remaining angle is a stronger objective or nonuniform allocation.

## 39. Uniform per-row symmetric 5-bit and 6-bit for the dense decode weights

Assumption: the dense decode linears (lm_head, attention and linear-attention projections,
shared expert; 1.9176 G weights) tolerate per-row symmetric 6-bit levels [-31, 31] or 5-bit
[-15, 15] with an fp32 absmax scale, as a byte reduction over dense int8. Measured with the
same-run bf16 reference, 271 teacher-forced tokens and four greedy prompts
(`benchmarks/bench_Scout_int_oracle.py`, `benchmarks/results/dense_Scout_int_oracle_qwen4.json`):
per-row int6 KL 0.0482, top-1 0.923, NLL +0.044; per-row int5 KL 0.1182, top-1 0.875,
NLL +0.057, against dense int8 KL 0.0176, top-1 0.934, NLL +0.005 and the 1.5x gate 0.0264.
The loss is granularity, not scale overhead: all entries are inside the clip, but the row
step is 4x (int6) or 8x (int5) larger than int8. Per-row scalar code at 5 or 6 bits is ruled
out. Rotating each 128-weight group and storing a per-128 fp16 scale changes the outcome for
6-bit (`bench_Scout_int6r_oracle.py`: KL 0.0193, top-1 0.952, NLL +0.010 at 6.125 bits per
weight, inside the gate); that path is oracle-gated and needs an RHT int6 GEMV kernel.

## 45. Uniform rotated int4 (RHT-128, RTN) on hyper-connection weights (`WD`, `WU`)

Assumption: the 162 hyper-connection down/up projection matrices (`input_mix_weight_down`
and `input_mix_weight_up`, 340M weights, 345 MB in int8) only compute bounded sigmoid
stream-mixing gates and therefore tolerate per-128 RHT-128 symmetric int4 (4.125 bpw,
saving 165 MB/token). Measured against the corrected layer-0 bf16 reference on 271
teacher-forced tokens (`benchmarks/bench_dense_int8_oracle.py`,
`benchmarks/results/dense_int4r_oracle_qwen4_hyper_layer0fix.json`): KL 0.0345 (p99 0.409),
top-1 agreement 93.73%, NLL 0.9687 vs reference 0.9500 (+0.0187). Against the corrected
dense int8 baseline (`dense_int8_oracle_qwen4_g0_layer0fix.json`: KL 0.0087, top-1 97.05%,
1.5x gate = 0.0131), hyper RHT-int4 reaches 3.95x the int8 KL floor and fails the gate.
Uniform RTN int4 on hyper-connections is closed.

## 48. Calibrated 5.125-bit `GPTQ+RHT int5` and 3-level `mixalloc_4_6_8` on Qwen4 dense projections (vs data-free `int6rot_rtn` and `int8`)

Assumption: calibrated 5.125-bit `GPTQ+RHT int5` or a calibrated 3-level `4/6/8`
allocation at matched 5.125-bit average crosses the 1.5x dense-int8 KL gate on Qwen4 dense
projections and justifies a packed int5 or mixed GEMM kernel.

Measured (`benchmarks/bench_dense_int5_gptq_oracle.py`,
`benchmarks/results/dense_int5_gptq_oracle_qwen4.json`; 310 dense decode projections,
1.409 G weights, post layer-0 fix; calibrated on 8,192 WikiText-103 train tokens;
evaluated on 271-token out-of-domain `HELDOUT` + 511-token WikiText-103 test = 782
combined tokens):

| code | bits/weight | bytes vs int8 | HELDOUT KL (ratio) | Combined KL (ratio) | Top-1 | dNLL |
|---|---:|---:|---:|---:|---:|---:|
| `int8` (data-free) | 8.008 | 1.000 | 0.00881 (1.00x) | 0.01995 (1.00x) | 95.27% | +0.0079 |
| `int6rot_rtn` (data-free) | 6.125 | 0.765 | 0.00835 (0.95x) | 0.02333 (1.17x) | 95.01% | -0.0141 (PASS) |
| `gptq5rot` (calibrated) | 5.125 | 0.640 | 0.01007 (1.14x) | 0.02536 (1.27x) | 95.27% | +0.0058 (PASS) |
| `int5rot_rtn` (data-free) | 5.125 | 0.640 | 0.01634 (1.85x) | 0.04129 (2.07x) | 92.71% | +0.0051 (FAIL) |
| `mixalloc_4_6_8` (calibrated) | 5.125 | 0.640 | 0.02787 (3.16x) | 0.07010 (3.51x) | 88.49% | +0.0161 (FAIL) |

Cause: under domain shift, calibration Hessian misspecification multiplies distortion by
`AM(w/w_hat) / GM(w/w_hat)` (`STCQuant/WeightMisspecification.lean`;
`benchmarks/results/calibration_scaling_qwen4_heretic.json`, layer 30, 8,192 tokens:
`am_gm_w_over_what = 2.047`). Data-free `int6rot_rtn` already beats calibrated `gptq5rot`
on both out-of-domain and combined KL, while the 176 MB/cycle gap between 6.125 and
5.125 bpw saves at most ~0.03 ms/tok under `--mtp` (before 5-bit unpacking overhead).

Disposition: dropped calibrated dense int5 and 3-level `mixalloc`. Keep `int8` dense
weights for `--mtp` speed; if sub-8-bit dense weights are revisited later, use data-free
`int6rot_rtn` (4+2 bit split).


## 50. DeepSeek-V4.1 `stc-1.0` (0.8 bpe Gibbs-rANS routed experts, 2.5 bpe dense) as the fast full-expert tier

Assumption: `dsv41_local/stc-1.0` (85.16 GB, routed experts 78.35 GB vs 152.35 GB for `stc2-2.19`)
keeps usable quality, so its smaller routed table removes the SATA-SSD expert misses that bound
`stc2-2.19` decode on one RTX 3090 + 62 GiB RAM.

Measured (RTX 3090, teacher-forced logits on the three fixed texts of
`scripts/dsv41_phase_eval.py`, 491 tokens; `scripts/dsv41_stc1_quality.py` driving the unchanged
`scripts/run_dsv41_8gb_local.py --tier stc-1.0 --vram-gb 24 --no-vision`;
`benchmarks/results/dsv41_stc1_quality.json`):

| text | NLL `stc-1.0` | NLL `stc2-2.19` (BF16 dense ref) | KL(ref \|\| stc-1.0) | top-1 agreement |
|---|---:|---:|---:|---:|
| prose (124 tok) | 5.634 | 2.057 | 3.99 | 22.6% |
| code (198 tok) | 2.772 | 0.408 | 2.35 | 47.5% |
| math (169 tok) | 3.078 | 0.766 | 2.30 | 41.4% |

Greedy decode of the runner's default prompt: degenerate text, 0.33 tok/s (3.0 s/token, dense
trunk rANS-decoded per forward), peak VRAM 22.15 GB.

Decode correctness (`scripts/dsv41_stc1_decode_check.py`,
`benchmarks/results/dsv41_stc1_decode_check.json`): `stc-1.0` dense matrices decode to NMSE 0.0334
(cosine 0.983) against the exact `stc2-2.19` FP8 weights at layers 5 and 30, so the runner's codec
parameters match the packer (`scripts/hf_job_dsv41_pack_rans.py`, dense 2.50 bpe, routed 0.80 bpe,
256-block RHT seed 42). Routed experts decode to NMSE 0.419 (cosine 0.766) against the STC2 decode
of the same matrix, consistent with the manifest's sampled NMSE 0.361 against the originals.

Cause: 0.8 bpe (1.125 packed bpw) leaves routed-expert distortion near NMSE 0.36, too large for this
model; the 2.5 bpe dense trunk adds a further 3.3% NMSE on every attention and shared-expert
matrix. The quality loss is intrinsic to the stored codes, not a runner bug.

Disposition: `stc-1.0` fails the Phase 4 quality gate. Full-quality DeepSeek-V4.1 stays
`stc2-2.19`, whose decode on this host is bounded by expert bytes read from the SATA SSD.

## 51. Static resident-set expert pruning and cold-tail skipping on DeepSeek-V4.1 `stc2-2.19`

Assumption: restricting routing to the top `N_res <= 5,800` VRAM+RAM-resident experts (or
skipping NVMe-miss slots with or without weight renormalization) eliminates NVMe stalls on a
24 GB VRAM + 62 GiB RAM host while preserving held-out quality.

Measured (`benchmarks/bench_dsv41_zero_nvme_oracle.py`, `benchmarks/results/dsv41_zero_nvme_oracle.json`,
`/models/dsv41_local/stc2-2.19`, native BF16-TC FP8 dense + full FP32-logit BF16 head, 711
disjoint calibration tokens saved in `benchmarks/results/dsv41_routing_freq.npz`, evaluated on
491 held-out `QUALITY_TEXTS` tokens against exact full-384 reference NLL `0.92617`):

| Budget `N_res` (`stored GB`) | Cal Mass | Policy | Held-Out KL | Top-1 | NLL |
|---|---:|---|---:|---:|---:|
| `5,800` (`54.8 GB`, VRAM+RAM) | 94.5% | `cold_skip_raw` | 0.45420 | 80.94% | 1.3182 |
| `5,800` (`54.8 GB`, VRAM+RAM) | 94.5% | `cold_skip_renorm` | 0.34335 | 81.76% | 1.1907 |
| `5,800` (`54.8 GB`, VRAM+RAM) | 94.5% | `restrict_top6` | 0.29102 | 84.22% | 1.1396 |
| `4,500` (`42.5 GB`) | 90.0% | `restrict_top6` | 0.43887 | 79.71% | 1.3007 |
| `3,000` (`28.4 GB`) | 81.1% | `restrict_top6` | 0.66850 | 74.59% | 1.5236 |
| `1,225` (`11.6 GB`, VRAM-only) | 59.5% | `restrict_top6` | 1.45006 | 64.34% | 2.2839 |

Cause: DeepSeek-V4.1 routing has a broad tail (`calib_summary.json`: 8,209 experts for 90%
mass across 65,536 tokens), and finite-sample calibration overfits the resident set (94.5%
calibration mass drops to 75.6% held-out mass at `N_res = 5,800`). Even the best policy
(`restrict_top6` at `N_res = 5,800`) yields `KL = 0.291` and `84.2%` top-1 agreement.

Disposition: rejected as a standalone serving path. Keep all 384 experts/layer accessible.

## 52. Per-block norm-based variable-rate allocation and shared rotation on RHT-128 STC2 weights

Assumption: sharing the `128 x 128` rotation matrix across blocks and assigning fewer bits to
low-energy blocks and more bits to high-energy blocks (paying 1-bit/block rate metadata `h = 1/128`)
reduces model size without increasing distortion.

Proved (`STCQuant/VariableRateObstruction.lean`, verified in `./scripts/verify_lean.sh`, 931
theorems):
- `shared_rotation_savings`: sharing an `R`-byte rotation saves `(M - 1) * R` bytes; in STCQuant
  production checkpoints, 2-round `RHT-128` is seeded (`R = 0`), saving `0` bytes.
- `variable_rate_metadata_lower_bound` and `variable_rate_impossible_of_am_le`: any variable-rate
  allocation with metadata `h` has distortion at least `4^h * GM(w) / AM(w)` times uniform coding
  at the same total byte budget.
- `two_rate_exact_ratio` and `two_rate_beats_uniform_iff`: a two-rate `{R_1, R_1 + 1}` split
  placing energy fraction `q` in high-rate fraction `p` beats uniform rate `R_1 + p + h` iff
  `q > (4/3) * (1 - 4^(-(p + h)))`.

Measured on 24 Qwen4 routed-expert `stc2_scale` tensors (`~/models/Qwen4-35B-A3B-STCQuant/stc2-2.19`,
`75,497,472` blocks = `9.66 B` weights): `AM(sigma^2) / GM(sigma^2) = 1.02523` (max continuous
gain `0.01798 bpw`, or `0.01016 bpw` after 1-bit/block flag). Discrete two-rate `{1, 2}` split
is strictly worse than uniform at every split fraction (`+3.47%` to `+13.68%` higher MSE).

Disposition: do not allocate variable rates across 128-weight RHT blocks inside a matrix. Any
variable-rate gain must operate across an axis with large `AM/GM` spread (such as routed experts
weighted by routing frequency, where `AM/GM = 2.94` and `h ~ 0`) or improve the uniform codebook.

## 58. Weight-only MoE routing proxies (`p_iso`, router/expert weight norms) for intra-layer expert rate allocation
* **Idea:** Estimate per-expert activation frequency `p(L, e)` inside each MoE layer with zero tokens by running Monte Carlo isotropic Gaussian probes `x ~ N(0, I_d)` through the router `W_gate` (`p_iso`), or by ranking experts by `||W_gate[e]||_2`, `dot(W_gate[e], mean(W_gate))`, top-1 SVD of `W_gate`, or expert Frobenius norms `||W_gu[e]||_F`, `||W_dn[e]||_F`.
* **Proved (`STCQuant/WeightMisspecification.lean`, `STCQuant/F2BP/StageAllocation.lean`, `uniform_stage_allocation_optimal`):** Without activations, an orthogonal change of input coordinates preserves all weight norms and router geometry while permuting which experts activate on real data; misspecified allocation pays `AM(p / p_hat) / GM(p / p_hat) >= 1`.
* **Measured (`benchmarks/run_qwen4_ablation_batched.py` (retired; `git show e60f773:benchmarks/run_qwen4_ablation_batched.py`), `benchmarks/results/qwen4_piso_routing_audit.json`, `benchmarks/results/qwen4_piso_vs_wt_routing.npz`, all 40 layers of stock `Qwen4-35B-A3B` vs real WikiText-103 top-8 routing counts across 4,096 tokens = 32,768 hits/layer):**
  - `p_iso` vs real WT routing: mean Pearson `r = -0.1025` (min `-0.2170`, max `+0.0059`, negative on 39/40 layers).
  - Weight-only proxies (10 sampled layers): `||W_gate[e]||_2` `r = -0.104`, `dot(W_gate[e], mean)` `r = -0.089`, top-1 SVD `r = -0.089`, `||W_gu||_F^2` `r = -0.055`, `||W_dn||_F^2` `r = -0.072`.
  - Continuous water-filling MSE ratio vs uniform (`1.000x`): `p_iso^0.25` gives `1.063x` (`-0.26 dB`), `p_iso^0.5` gives `1.196x` (`-0.78 dB`), `p_iso^1.0` gives `2.274x` (`-3.57 dB`).
* **Disposition:** Rejected. Keep intra-layer routed expert rates uniform in zero-token mode; capture zero-dataset cross-component gains via `STCQuant/Allocation/UniversalDynamic.lean` (Energy-Per-Parameter KKT law + Law 2 upstream-vs-terminal asymmetry). Any intra-layer MoE routing gain (`AM/GM = 3.23` on Qwen4, `+0.85 bpw` ceiling) must come from real or self-generated model activations.

## 66. Weight-space low-rank factorization (`W = U V`) on Qwen4 dense and hyper-connection weights
* **Proved (`STCQuant/F2BP/BilinearBitplaneAttention.lean`, `low_rank_storage_obstruction`):** Factoring an `M x N` weight matrix into `(M x r) (r x N)` strictly reduces stored bytes and HBM traffic iff `r < M * N / (M + N)`.
* **Measured on Layer 10 (GDN) and Layer 11 (Attention) of `/models/Qwen4-35B-A3B-F2BP`:** 99%-energy rank exceeds or hugs break-even across every dense projection (`in_proj_qkv` `r99/be = 1.17`, `in_proj_z` `1.32`, `out_proj` `1.36`, `q_proj` `1.16`, `o_proj` `1.31`, `shared_expert` `1.17-1.18`, `hyper_connection WD/WU` `0.87-0.98` with flat cross-stream energy `[0.33, 0.25, 0.22, 0.21]`).
* **Disposition:** Rejected. Weight-space SVD does not reduce HBM traffic at 99% energy on Qwen4.

## 72. Second-order Fisher sensitivities (isotropic noise probes) as allocation weights for top-k MoE
* **Idea:** For a unit c, `E[KL] = (p_c / 2) tr(F_cc)` under i.i.d. weight noise of variance `p_c` (`unit_probe_measures_trace`, `STCQuant/F2BP/LagrangianWall.lean`), so a noise probe measures one Fisher-trace weight per unit for the one-multiplier Lagrangian.
* **Measured (`benchmarks/probe_qwen4_fisher_sensitivity.py`, 4,096 model-sampled tokens, KL to the in-run BF16 path; `benchmarks/results/qwen4_fisher_sensitivity.json` free routing, `..._frozen.json` expert top-k frozen to the BF16 selection):**
  - Quadrupling the probe variance (`eps = 4^-5 -> 4^-4`) multiplies KL by `1.08` to `1.41` with free routing (second order predicts `4`); only `lm_head` (no routing downstream) gives `3.44`.
  - Near-zero control (`eps = 1e-9`, a 1-ulp BF16 change in under 1% of weights): free-routing KL is `0.036` at layer 0 (`embed 0.037`, `trunk.0 0.036`, `routed.0 0.036`, `engram 0.033`), `0.018` at layer 10, `0.006` at layer 20, `0.0003` at layer 39. Probe noise at `eps = 4^-5` adds only `0.002` to `0.012` on top.
  - Freezing expert routing removes about `95%` of the early-layer KL (`trunk.0 0.0475 -> 0.0023`). A BF16 forward floor of `0.0010` (layer 0) to `0.0002` (layer 39) remains; after subtracting it the variance ratio is `3.6` to `3.8` (`engram 2.6`). Freezing the attention indexer selection changes nothing.
* **Exact cause:** Top-k routing is discontinuous in the router input. In exact arithmetic the flip loss is first order in the error magnitude (a cone, not a quadratic form); in the BF16 forward any upstream change re-draws activation rounding and flips routes at a floor independent of the perturbation size. The Fisher metric (Chentsov's unique invariant metric on a smooth family) describes only the frozen-routing part.
* **Disposition:** Do not use free-routing probe values as sensitivities. Frozen-routing, floor-subtracted probes measure the smooth part; the route-flip term needs its own model (first order in router-input error, accumulated across layers, as in calibrated routing #69 and #70) before the one-multiplier wall is run. Any wall KL below about `0.036` against the in-run BF16 path is inside this floor.
* **Follow-up (route-flip model, `benchmarks/measure_qwen4_route_flip_model.py`, `benchmarks/results/qwen4_route_flip_model.{npz,json}`):**
  - BF16 router logits tie often: the gap between the weakest selected and best unselected expert is exactly `0` for `26%` to `39%` of tokens per layer and its median is `0.031` (one BF16 step). Recomputing top-k instead of reusing the reference's selection breaks ties differently and alone costs KL `0.02`.
  - With routing frozen to the reference's own selection, the rounding floor is `0.00098`. Margin-error variance is linear in injected weight-noise variance for trunk probes (ratio `3.8` to `4.2` for `4x`), weaker for routed, Engram and embedding probes (`1.5` to `3`).
  - Forced swaps with downstream routing frozen cost less than this floor at `1/16` of tokens: a per-swap cost is not measurable this way, and `4x` the swaps gives `1.15x` to `2.2x` the KL.
  - Free-routing excess over the zero-noise floor grows first order in the noise std, the predicted cone: `4x` variance gives `1.72` (`trunk.0`), `1.99` (`routed.20`), `2.19` (`trunk.30`).
  - A layer-resolved cone fit `sum_L a_L (sqrt(s0_L + q_cL) - sqrt(s0_L))`, `a_L >= 0`, gives in-sample R^2 `0.81` and misses held-out `4x` checks by up to `2x` (`trunk.0`: `0.015` measured, `0.030` predicted).
  - The free-routing floor varies `2.5%` (median) between probe seeds, about `0.001` to `0.002` at layer 0. Excesses of early units (`embed 0.002`, `routed.0 0.0025`, `engram 0.0045`) are within one to two floor spreads at 4,096 tokens and one draw.
  - At the 20.59 GB plan from frozen sensitivities, the measured base KL is `0.063` against a floor of `0.036`.
* **Open:** a separable per-unit loss `w_u D_u + b_u sqrt(D_u)` keeps the one-multiplier rule exact (`lagrangian_choice_optimal` needs only a separable cost), and the cross-unit sqrt coupling is handled by tangent steps (`sqrt_le_tangent`, `tangent_step_descends`). It needs `b_u` measured above the floor spread: replicated draws or more tokens.

## 74. Scalar uniform quantization after K-FAC, two-sided RHT, and Fisher allocation on Muse-Glimmer-1.5-30B

Assumption: keeping Water's full frontend (two-sided K-FAC Cauchy-Schwarz preconditioning,
two-sided permuted RHT whitening, and greedy-optimal Fisher bit allocation over `{2, 3, 4}` bits)
with a 1D symmetric mid-rise scalar uniform grid (`LOP3 + HSUB2` + `cp.async` + FP16 `mma.sync`)
preserves Water-level KL while running at the RTX 3090 HBM ceiling (`10.6 to 18.6 ms/pass`).

Measured on the exact matched `2x2048` (`2,046`-token) WikiText-2 test split for `Muse-Glimmer-1.5-30B`:
- `8.717 GB` text (`2.500 bpw`, `55.4% / 39.3% / 5.3%` at `2/3/4b`): Mean KL = `0.39279`, Top-1 = `73.36%`
  vs Water ECTCQ `water-12g` (`8.721 GB`): Mean KL = `0.10084`, Top-1 = `86.85%` (`3.90x` worse KL).
- `10.509 GB` text (`3.014 bpw`, `23.7% / 51.1% / 25.2%` at `2/3/4b`): Mean KL = `0.16006`, Top-1 = `83.63%`
  vs Water ECTCQ `water-14g` (`10.510 GB`): Mean KL = `0.05093`, Top-1 = `92.03%` (`3.14x` worse KL)
  and GGUF `UD-IQ2_XXS` (`10.741 GB`): Mean KL = `0.08516`, Top-1 = `89.10%`.
- `12.289 GB` text (`3.526 bpw`, `6.4% / 34.7% / 58.9%` at `2/3/4b`): Mean KL = `0.07754`, Top-1 = `89.15%`
  vs Water ECTCQ `water-16g` (`12.288 GB`): Mean KL = `0.02386`, Top-1 = `93.45%` (`3.25x` worse KL).

Cause: 1D scalar uniform quantization forfeits both high-dimensional shaping gain (`+0.255 bpw`) and
granular gain (`~0.15 to 0.25 bpw`), giving `~2x` to `2.5x` higher Gaussian MSE per layer that
compounds across 52 layers (`~0.9 to 1.0 bpw` penalty at every tier).

Disposition: rejected as a codec for the 30B target model. Use a fixed-rate vector/trellis LUT
(`2D Bitshift-Trellis LUT`) that retains shaping and granular gain without rANS.

## 93. More bits outside the experts of Qwen4-35B-A3B at 2-bit experts

Idea: at `m2.0d4.0` every token reads the matrices outside the experts, so raising them from 4 to 6 or 8 bits
should pay more than its size.

Measured (2,046 WikiText-2 tokens): KL 0.333 at 10.17 GB with 4 bits, 0.324 at 10.66 GB with 6, 0.316 at 11.14 GB
with 8. In the original with only some weights replaced, 2-bit experts alone give 0.317 and everything else at
4 bits 0.060. Each quarter of the layers gives 0.083 to 0.127, so no range of layers is to blame.

The runtime is not to blame either: the same pack gives 0.333 on Water and 0.334 in transformers. The original in
FP32 against itself in BF16 gives 0.025 (LFM3: 0.0004), which bounds what a BF16 runtime can reach here.

Data: `benchmarks/results/qwen4_35b_a3b_loss_by_part.json`.

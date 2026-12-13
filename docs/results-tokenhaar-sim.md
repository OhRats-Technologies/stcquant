# Token-Haar x FWHT separability simulation (Qwen3-4B KV dump)

Question: does the token-axis Haar gain (OPQ/TokenWavelet.lean,
`token_wavelet_gain_factorization`) multiply with the dimension-axis
FWHT + q4_0 patch gain, or do the axes interact?

## Verdict (up front)

- **Strict multiplicativity fails for real quantizers.** The discrete
  matched-rate interaction factor
  `I = gain_Haar|FWHT / gain_Haar|identity` is **0.72 (block 4)** and
  **0.70 (block 16)** pooled over all layers (bootstrap 95% CI
  [0.67, 0.77] and [0.62, 0.78]; median per (layer,head) series 0.84
  and 0.81; 81% of series have I < 1 for block 4). Per layer group
  (6 groups of 6 layers) pooled I for block-4 discrete ranges
  0.57-0.81. The naive product overestimates the combined gain by
  a factor 1/0.72 = 1.39x in MSE (0.24 bits/elem).
- **The axes are sub-multiplicative but not redundant.** Conditional
  on FWHT (the strata configuration), token Haar with slot bit
  reallocation still gives a large gain at matched 4.500 bpe:
  block 4: **2.53x pooled MSE reduction** (median per series 2.06x),
  equivalent to **0.67 bits/elem** rate saving; block 16: 3.52x
  pooled (median 2.66x), 0.91 bits/elem. Combined FWHT+Haar4 vs
  identity+q4 baseline: 6.54x MSE (1.35 bits/elem saved), versus the
  naive product prediction 2.58 x 3.52 = 9.09x.
- Mechanism: the **spectrum factor separates exactly** (Haar slot
  energies are invariant under the per-vector FWHT; self-test rel.
  err 3e-8), but the **quantizer shape factor overlaps**. Median
  per-slot quantizer constants c_s (D_s = c_s e_s 4^-4, block 4):
  identity domain [3.59, 2.87, 2.74, 2.71] (detail slots are
  quantizer-friendlier: persistent outlier channels cancel in
  details), FWHT domain [1.75, 1.84, 1.84, 1.84] (flat, and about
  half the identity level). FWHT already captures the shape benefit
  that Haar provides in the identity domain, so after FWHT the Haar
  gain is the pure spectrum (bit-reallocation) gain, with no extra
  shape gain. A single-c continuous model gives interaction 1.00
  (median per series 0.999) by construction and must not be used as
  evidence for separability.
- Uniform-rate Haar (no bit reallocation) after FWHT gains
  **nothing** (0.997x block 4, 0.990x block 16): 100% of the
  conditional gain is slot bit reallocation.
- **V: no-go.** Direct V2-Voronoi + Haar4 uniform gain under FWHT is
  1.001x. The continuous-model upper bound with reallocation is
  1.115x (0.08 bits/elem on V elements only) and is not realizable
  in the fixed 2-bit V2 format.
- **Kernel recommendation: qualified GO for a K-only, block-4
  prototype; NO-GO for block 16 flat and for V.** See
  "Implementation implications" below. The gain depends on new
  3-bit and 6-bit block formats that do not exist in strata today;
  format-restricted mixes using only existing-style extreme
  allocations failed in a sensitivity check (`[8,4,2,2]` bits:
  0.74x, worse than uniform).

## Method

Script: `benchmarks/sim_tokenhaar.py` (CPU numpy; torch only loads
the .pt dump). Dump: `/tmp/opencode/kv_dump_qwen3.pt`, keys `K_post`
and `V`, each [36, 8, 8192, 128] float16 (Qwen3-4B, WikiText 8192;
post-RoPE coordinates, head_dim 128, so FWHT-128 here; Qwen4/256
untested).

Subsample (documented): all 36 layers x 8 heads; token windows
[0,2048) and [4096,6144) per series (4096 tokens). Within each
window, tokens in even 16-blocks are **calibration** (slot energies,
quantizer constants, bit allocations), tokens in odd 16-blocks are
**evaluation**; every variant is scored on the identical evaluation
tokens (2048 tokens/series, 75.5M evaluated coefficients per variant
overall). Quantizer-internal scales (q4_0 block scale, V2 vector
RMS) are computed from the block/vector being quantized, as in the
real formats. Bootstrap CIs resample (layer,head) series within
each group (2000 replicates, seed 20261212). Deterministic
quantizers; the only randomness is the bootstrap.

Factorial variants, per series:

| Variant | Dim transform | Token transform | Quantizer | Label |
|---|---|---|---|---|
| `k_id_nohaar_u` | identity | none | q4_0 block32 | direct |
| `k_fw_nohaar_u` | FWHT | none | q4_0 block32 | direct, strata K baseline (a) |
| `k_{id,fw}_haar{4,16}_u` | id / FWHT | Haar | q4_0, uniform 4b | direct |
| `k_{id,fw}_haar{4,16}_d` | id / FWHT | Haar | generalized q_b_0, per-slot integer bits, mean payload 4.0 | direct |
| `k_{id,fw}_haar{4,16}_cont1c` | id / FWHT | Haar | continuous water-filling, single c from no-Haar baseline | **model** |
| `k_{id,fw}_haar{4,16}_contpc` | id / FWHT | Haar | continuous water-filling, per-slot c_s from calibration uniform run | **model** |
| `v_{id,fw}_nohaar_v2` | id / FWHT | none | strata V2-Voronoi | direct |
| `v_{id,fw}_haar4_v2u` | id / FWHT | Haar4 | V2 per slot vector, uniform | direct |
| `v_{id,fw}_haar4_cont{1c,pc}` | id / FWHT | Haar4 | continuous, bbar=2 | **model** |

Quantizer definitions:

- q4_0 (direct, strata rule from `patches/strata_opquant.diff`):
  per 32-element block, signed scale = (element of largest |x|)/(-8),
  stored fp16; code = clamp(trunc(x/scale + 8.5), 0, 15); levels
  -8..7 times scale. Packed rate 4.0 + 16/32 = **4.500 bpe** for
  every K variant (discrete variants keep one fp16 scale per 32
  elements, so overhead is unchanged; per-(layer,head) allocation
  header excluded, <0.001 bpe).
- Discrete reallocation (direct): the same signed-scale rule
  generalized to b bits, b in 2..8. Bits per slot type from
  calibration slot energies by water-filling
  `b = 4 + 0.5 log2(e_s/geomean(e))`, integer-rounded with the sum
  fixed exactly at 4.0 bits/coefficient. Median allocation block 4:
  [6,4,3,3]; block 16: [7,5,4,4,4,4,4,4,3,3,3,4,4,4,4,4].
  **These q3/q6 formats do not exist in strata**; this variant
  measures the gain if they were built.
- Continuous model (model-based, labelled): distortion
  `D = mean_s c_s e_s 4^{-b_s}` with budget-exact clipped
  water-filling bits (bounds [0.5, 8]), e_s measured on eval tokens,
  c_s on calibration tokens. `cont1c` uses one c per dim condition
  from the no-Haar baseline; `contpc` uses per-slot c_s. Only the
  4^{-b} bit-depth scaling is extrapolated; at b=4 it is exact by
  construction on calibration tokens.
- V2-Voronoi (direct, exact strata semantics): per-vector RMS,
  tau = 0.98159882*rms, codebook {-10,-3,+3,+10}*d,
  d = 0.15104176*rms stored fp16. Packed 2.0 + 16/128 + pad =
  **2.125 bpe**.
- Variant (c) of the task (Haar + identity, isolate interaction)
  is `k_id_haar*_u` / `k_id_haar*_d` above, compared against
  `k_id_nohaar_u`.

Self-test (`--self-test`, PASS): FWHT self-inverse err 1.9e-6,
Haar Parseval rel. err < 1e-6, slot-energy FWHT invariance rel.
err 3.3e-8 (block 4), allocation sums exact.

Rate saving reported as `(1/2) log2(gain)` bits/elem at equal MSE
(payload bits; packed delta identical since scale overhead is
unchanged in all K variants).

## Results: K_post

Pooled (energy-weighted over series) gains vs the same-condition
no-Haar baseline, overall:

| Method (block) | Gain identity | Gain FWHT | Saving FWHT (b/el) |
|---|---|---|---|
| FWHT alone (vs identity) | 2.581x (0.684 b/el) | - | - |
| Haar uniform q4 (4) | 1.102x | 0.997x | -0.002 |
| Haar uniform q4 (16) | 1.183x | 0.990x | -0.007 |
| Haar discrete realloc (4) | 3.520x | 2.533x | +0.670 |
| Haar discrete realloc (16) | 5.024x | 3.521x | +0.908 |
| Haar contpc model (4) | 3.686x | 2.939x | +0.778 |
| Haar contpc model (16) | 5.564x | 4.115x | +1.020 |
| Haar cont1c model (4) | 3.460x | 3.232x | +0.846 |

Interaction factors I = gain|FWHT / gain|identity (discrete,
direct; pooled / median-per-series / bootstrap 95% CI):

| Group | B4 pooled | B4 median | B4 CI | B16 pooled | B16 median | B16 CI |
|---|---|---|---|---|---|---|
| G0 L0-5 | 0.808 | 0.765 | [0.692, 0.916] | 0.881 | 0.619 | [0.671, 1.057] |
| G1 L6-11 | 0.565 | 0.639 | [0.534, 0.602] | 0.452 | 0.510 | [0.420, 0.492] |
| G2 L12-17 | 0.643 | 0.781 | [0.589, 0.716] | 0.599 | 0.763 | [0.537, 0.681] |
| G3 L18-23 | 0.792 | 0.875 | [0.730, 0.870] | 0.783 | 0.894 | [0.707, 0.874] |
| G4 L24-29 | 0.775 | 0.889 | [0.716, 0.845] | 0.777 | 0.897 | [0.708, 0.854] |
| G5 L30-35 | 0.712 | 0.907 | [0.667, 0.779] | 0.675 | 0.898 | [0.615, 0.764] |
| ALL | 0.720 | 0.840 | [0.670, 0.770] | 0.701 | 0.807 | [0.618, 0.784] |

FWHT-alone pooled gain by group: G0 2.509, G1 3.657, G2 2.588,
G3 2.020, G4 1.939, G5 2.610 (overall 2.581; median per series
1.941). Conditional FWHT discrete Haar4 gain by group (pooled):
G0 3.004, G1 2.583, G2 2.082, G3 2.240, G4 2.018, G5 2.188.
Block 16 conditional: G0 4.987, G1 3.352, G2 2.593, G3 2.810,
G4 2.496, G5 2.739. Block 16 adds only 1.39x over block 4
conditional on FWHT (0.24 bits/elem pooled).

Uniform interaction (shape only): pooled 0.905 (B4) / 0.837 (B16),
but median per series 1.014 / 1.036: the pooled shape interaction
is driven by high-energy early-layer series. The discrete
interaction is below 1 by both measures in every group G1-G5.

Spectrum (calibration, this sample): median K_within_pooled
block 4 = 2.343 (G0/G1 medians 3.61/3.41, G2-G5 about 2.1-2.3);
block 16 = 3.047. Median block-4 slot energy fractions:
[0.833, 0.076, 0.045, 0.045]. The continuous model with per-slot
c (contpc) tracks the direct discrete gains within about 15%
(FWHT block 4: model 2.94x vs direct 2.53x; identity: 3.69x vs
3.52x), so the discrete deficit is mostly bit-depth-scaling
deviation in the FWHT domain, not allocation error. Allocations
were fit on interleaved calibration blocks; a prefix-only online
allocation (real deployment) will do somewhat worse, especially
in G0 where sink tokens dominate energies.

Format sensitivity (ad-hoc direct check, 7 layers x 8 heads,
window [0,2048), FWHT domain, fixed allocations, not in the main
JSON): uniform [4,4,4,4] 0.983x; [6,4,3,3] 2.982x; [5,5,3,3]
2.154x; [8,4,2,2] 0.736x; [8,4,4,0] and [6,6,4,0] 0.144x.
Within the ggml signed-scale family, extreme allocations and
dropped slots are catastrophic (low-bit signed-scale range is
one-sided); intermediate 3-bit and 6-bit widths are essential.
A symmetric mid-rise low-bit format was not tested.

## Results: V

Pooled overall: FWHT alone (V2) 1.260x (0.167 b/el). Haar4 direct
V2 uniform: identity 0.998x, FWHT 1.001x (interaction 1.003,
CI [0.995, 1.012]). Continuous model at bbar=2: cont1c identity
1.159x / FWHT 1.116x; contpc identity 1.223x / FWHT 1.115x
(interaction pooled 0.912, median per series 0.977). Median
K_within block 4 = 1.148; median slot energy fractions
[0.495, 0.206, 0.149, 0.148], so the continuous bits spread is
only about [2.3, 1.9, 1.9, 1.8]: sub-bit reallocation that the
fixed 2-bit V2 format cannot represent. Even the model upper
bound saves only 0.08 bits per V element (0.04 bits per KV
element averaged over K+V). V Haar is not worth pursuing.

## Implementation implications for strata KV layout

1. **Slot-major storage.** The storage row changes from
   (token, head) to (4-token group, slot, head). Page/group
   alignment: group index = position // 4 must not straddle a
   page; any page size that is a multiple of 4 works. Block 4
   nests inside any indexer block of size >= 4 that is a multiple
   of 4, so top-k block selection can select/reject whole Haar
   groups with no partial-group reads. Block 16 nests only if the
   indexer block is a multiple of 16, and its flat form needs a
   16-token staging lag (below): not recommended.
2. **Append-path lag (largest kernel risk).** Prefill batch
   kernels see all tokens and can compute Haar4 in registers.
   The decode step kernel appends one token at a time; a flat
   block-4 Haar slot set is final only every 4th token. Options:
   (a) stage up to 3 tokens in an FP16 ring and read recent tokens
   through an FP16 bypass in attention (hybrid read path in the
   fused kernel); (b) delay KV commit by 3 tokens (changes
   semantics for the most recent tokens, which matter most);
   (c) recursive dyadic Haar tree (Lean: O(log N) access) removes
   the lag but each new token updates O(log N) node vectors and
   would need in-place updates in the pool. Option (a) is the
   practical route; its cost is a second read path for a 3-token
   tail, negligible bandwidth but real kernel complexity.
3. **New packed formats required.** Median allocation [6,4,3,3]
   needs q6_0 (26 B per 32-block: fp16 scale + 24 B codes) and
   q3_0 (14 B per 32-block) alongside q4_0 (18 B); per slot vector
   at D=128: [104, 72, 56, 56] B per 4-token group = 72 B/token,
   matching today's 72 B/token/head at D=128. 3/6-bit codes are
   not nibble-aligned: unpack needs bit extraction across bytes
   and breaks the current warp-per-block32 nibble path. Existing
   extreme mixes ([8,4,2,2], dropped slots) fail badly in the
   signed-scale family (above), so there is no shortcut with
   today's formats. Entropy coding could realize the fractional
   continuous rates but conflicts with strata's zero-LUT,
   O(1) random-access design and adds serial decode dependency.
4. **Decode reconstruction cost.** Dense attention scoring reads
   the same total bytes at matched rate. Extra compute: inverse
   Haar per token before the K dot product (equivalently, four
   slot dot products weighted by the Haar inverse coefficients),
   about 4 adds/dimension/token on top of today's rotated-domain
   scoring (which needs no per-token inverse FWHT for K). For
   sparse top-k decode, selecting one token pulls its whole
   4-group (288 B per head at D=128 vs 72 B today) unless the
   indexer selects at >=4-token block granularity, in which case
   neighbours are normally read anyway. Measure this in the
   prototype; do not assume it away.
5. **Allocation state.** Bits per (layer, head) from running
   slot-energy estimates (4 x 3-bit header per series, negligible
   rate). Sink tokens skew early estimates (G0 heterogeneity in
   the interaction table); use a skip/EMA estimator. Prefix-only
   allocation quality is untested here (calibration used
   interleaved blocks from the same windows).
6. **Scope limits.** Gains are MSE ratios on one dump/sequence
   (WikiText 8192, post-RoPE, D=128). Haar mixes post-RoPE phases
   of adjacent tokens; detail-slot quantization error is
   antisymmetric across neighbours, so attention-logit error may
   not track tensor MSE. End-to-end task validation (RULER /
   LongBench at matched bpe) is required before any production
   claim. D=256 (Qwen4) FWHT-256 interaction is untested.

## Go / no-go

- **K, Haar block 4 + FWHT-128 + slot reallocation: qualified GO**
  for a prototype (prefill path first, staged decode second),
  conditional on building q3_0/q6_0 block formats. Expected, if
  MSE gains transfer: 2.53x pooled K MSE reduction at matched
  4.500 bpe, i.e. K at 3.83 effective bpe, combined KV average
  from 3.3125 to about 2.98 bpe at equal MSE. Do not quote the
  naive multiplicative prediction (9.09x combined, 0.72
  interaction) in the paper; quote conditional-on-FWHT gains.
  Gate the investment on an end-to-end task test, not MSE alone.
- **K, Haar block 16: NO-GO** as a flat layout (15-token staging
  lag, 16 slot types, only +0.24 bits/elem over block 4
  conditional on FWHT).
- **V, Haar block 4: NO-GO** (direct gain 1.001x; model upper
  bound 0.08 bits/elem on V, unrealizable in fixed V2).

## Reproducibility

```bash
/usr/bin/python3 benchmarks/sim_tokenhaar.py --self-test
/usr/bin/python3 benchmarks/sim_tokenhaar.py \
  --dump /tmp/opencode/kv_dump_qwen3.pt \
  -o benchmarks/results/sim_tokenhaar_qwen3.json
```

Full run: 288 (layer,head) series, windows [0,2048) + [4096,6144),
about 80 s wall on this host. Raw per-series SSEs, calibration
slot energies/bits/constants, per-group pooled gains,
interactions and bootstrap CIs are in
`benchmarks/results/sim_tokenhaar_qwen3.json`.

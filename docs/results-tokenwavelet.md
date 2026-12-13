# Token-axis Haar (wavelet) predictive gain: formalization, access model, verdict

Scope: theory and measurement tooling only. No model was run and no GPU was used
(main-session GPU work is queued elsewhere; this worktree was not to touch it).
All numbers below labelled "synthetic" come from the numpy AR(1) self-test in
`benchmarks/measure_token_spectrum.py`, not from any LLM KV cache.

Deliverables in this worktree:

- `OPQ/TokenWavelet.lean` (new; `import OPQ.TokenWavelet` added to `OPQ.lean`) —
  17 theorems, zero `sorry`, standard axioms only (details in §4).
- `benchmarks/measure_token_spectrum.py` (new) — spectrum measurement script,
  tested only on synthetic data.
- This file.

Basis: the worktree snapshot's `OPQ/MetricTransformCoding.lean`
(`band_isotropic_factorization`, `allocation_lower_bound`) and
`OPQ/SpectralWaterFilling.lean` (`spectral_amgm_isotropy`).
`OPQ/BandSSTCQ.lean` does not exist in this snapshot and is not used.

## 1. Derivation

### 1.1 Pair Haar transform and exact energy preservation

Tokens `t = 0..N-1` are grouped into pairs `(x_{2i}, x_{2i+1})`. Per dimension
coordinate `j`, the orthonormal 2-point Haar butterfly is

```
coarse c_ij = (x_{2i,j} + x_{2i+1,j}) / sqrt(2)
detail d_ij = (x_{2i,j} - x_{2i+1,j}) / sqrt(2)
```

Inverting: `x_{2i,j} = (c_ij + d_ij)/sqrt(2)`, `x_{2i+1,j} = (c_ij - d_ij)/sqrt(2)`.
Energy is preserved exactly per coordinate and hence summed over the head dimension
(Parseval): `C_i + D_i = ||x_{2i}||^2 + ||x_{2i+1}||^2`, where

```
C_i = sum_j c_ij^2,   D_i = sum_j d_ij^2          (pair spectrum)
mu_i = (C_i + D_i)/2 = mean token energy of pair i   (by Parseval)
G_i  = sqrt(C_i D_i)
```

Lean: `haar_pair_energy`, `haar_reconstruct_even`, `haar_reconstruct_odd`,
`haar_pair_energy_vec`, `haar_pair_reconstruction_vec`.

### 1.2 Three allocations at equal total rate

Work in the house high-rate model: a coefficient of energy `lam` at rate `b`
contributes distortion `lam * 4^{-b}`. Let `P` be the number of token pairs
(`2P` coefficients in total at fixed layer/head), `R` the average rate per
coefficient, and

```
mu_all  = mean_i mu_i
G_band  = (prod_i mu_i)^{1/P}        (between-pair geometric mean)
G_all   = (prod_i G_i)^{1/P}         (global geometric mean of all 2P Haar coefficients)
K_between = mu_all / G_band >= 1     (pair-mean energy heterogeneity)
K_within  = prod_i (mu_i / G_i)^{1/P} = G_band / G_all >= 1   (Haar coarse/detail AM/GM)
```

| Allocation | Rates | Distortion | Status |
|---|---|---|---|
| Flat independent-token | `b = R` for every coefficient | `D_flat = (2P) mu_all 4^{-R}` | baseline (assumes token-axis spectrum flat) |
| Band-uniform Haar | `R_i = R + (1/2) log2(mu_i / G_band)` per pair | `D_band = (2P) G_band 4^{-R}` | `token_wavelet_band_factorization` |
| Slot-wise Haar | `r_{i,C} = R + (1/2) log2(C_i / G_all)`, `r_{i,D} = R + (1/2) log2(D_i / G_all)` | `D_slot = (2P) G_all 4^{-R}` | `haar_slot_allocation_attains` |

Exact ratios at equal total rate (`token_wavelet_gain_factorization`):

```
D_flat / D_band = K_between
D_band / D_slot = K_within
D_flat / D_slot = K_between * K_within = mu_all / G_all
```

The third line is precisely `band_isotropic_factorization` instantiated with
bands = token pairs and `m = 2` Haar slots (`lam i 0 = C_i`, `lam i 1 = D_i`, so
`mu_b = (C_i + D_i)/2`, `G_b = sqrt(C_i D_i)`). The purely token-axis predictive
gain — the part that exists even when every pair has the same mean energy — is
`K_within`: it is `1` iff `C_i = D_i` for all pairs, and grows with the
coarse/detail energy disparity.

### 1.3 Stationary closed form

If every pair has the same spectrum `C = s(1+rho)`, `D = s(1-rho)` — the spectrum
of a stationary pair with token energy `s` and adjacent-token correlation `rho`,
whose covariance `[[s, rho s], [rho s, s]]` is diagonalized by the Haar butterfly
with eigenvalues `s(1+rho)`, `s(1-rho)` — then `K_between = 1` and
(`stationary_pair_gain`):

```
K_within = D_flat / D_slot = 1 / sqrt(1 - rho^2) = (C + D) / (2 sqrt(C D))
D / C = (1 - rho) / (1 + rho)
rate saving at equal distortion = (1/2) log2(K_within) bits/coefficient
```

| rho | K_within | saving (bits/coeff) | D/C |
|---|---|---|---|
| 0.0 | 1.000 | 0.000 | 1.000 |
| 0.3 | 1.048 | 0.034 | 0.538 |
| 0.5 | 1.155 | 0.104 | 0.333 |
| 0.7 | 1.400 | 0.243 | 0.176 |
| 0.8 | 1.667 | 0.369 | 0.111 |
| 0.9 | 2.294 | 0.599 | 0.053 |
| 0.95 | 3.203 | 0.840 | 0.026 |
| 0.99 | 7.089 | 1.413 | 0.005 |

Thresholds: `K_within >= 1.5` requires `rho >= 0.745`; `K_within >= 2` requires
`rho >= 0.866`. At `rho = 0` there is no gain at all — the entire effect is
adjacent-token correlation in the stored coordinates.

## 2. Access model (exact statement)

Two storage schemes for one layer/head, `d_head` scalars per token vector:

- **Flat block-Haar, block size `K`**: a token is a combination of all `K`
  coefficient vectors of its block, so random access reads `K` vectors
  (`K * d_head` scalars).
- **Recursive pairwise tree, depth `d`** (`N = 2^d` tokens globally, or a chunked
  tree over blocks of `2^d` tokens): `pathValue_eq_sum` proves by induction on `d`
  that one token (per coordinate) equals

  ```
  x_t = c_root / (sqrt 2)^d + sum_{k<d} sgn_k * det_k / (sqrt 2)^(d-k)
  ```

  i.e. exactly `d + 1` node contributions: the root vector plus one signed detail
  vector per level on the root-to-leaf path. Applied coordinatewise over
  `d_head`, random access reads `d + 1` node vectors
  (`recursive_access_node_count`, `recursive_access_log2`:
  `d + 1 = log2 N + 1`). Depth 1 is the pair butterfly
  (`haar_pair_path_reconstruction`). Counts: block 2 → 2 vs 2 (equal);
  block 4 → 3 vs 4; block 8 → 4 vs 8; block 16 → 5 vs 16; block 32 → 6 vs 32;
  global `N = 2^20` tree → 21 vs `2^20` flat (`recursive_access_le_block`;
  strict `<` for `d >= 2`: `recursive_access_lt_block`).

Costs that the path-sum identity does not by itself settle (prose derivation,
not Lean):

- **Batched attention scoring can be decoupled from materialization.** Scores
  `q . x_t` are path sums of `q . (node vectors)`. Precomputing `q . node` for
  all tree nodes costs `O(N d_head)` — the same order as direct scoring — after
  which each token's score is an `O(log K)` scalar combination. Likewise the
  Value output `sum_t alpha_t v_t` is computable by the adjoint Haar transform
  of the scalar weights `alpha` (`O(N log K)` scalars) contracted against node
  vectors (`O(N d_head)`). If instead an implementation materializes every
  decoded token, scoring costs `O(N log K * d_head)`: a `log K` compute
  multiplier for zero bandwidth saving (the transform preserves coefficient
  count). A tree-aware kernel is therefore mandatory to benefit.
- **Updates/evolution**: changing one token changes the `O(log K)` ancestor node
  coefficients on its path (same count as access). In a streaming cache, a
  chunked tree's coefficients are final only after the block fills: causal
  delay = block size tokens (1 for pairs, `K` for block-`K` trees; the whole
  sequence for a global tree). Evicting/replacing a single token without
  recomputing its ancestors corrupts its pair/block partners.
- **Error correlation**: by Parseval the total MSE is the sum of coefficient
  MSEs, but a root-coefficient error is shared by the whole block and a level-`k`
  detail error by a half-block. Errors are therefore correlated across tokens in
  a way independent-token quantization errors are not; the effect on softmax
  attention/KL at equal MSE is outside the proved MSE model.
- **Node-vector scales**: coefficient-vector count is unchanged by an orthonormal
  transform, so per-vector scale metadata is unchanged if scales are grouped as
  before. Slot/pair rate schedules should be fixed per layer/head from
  calibration; per-pair adaptive rates would add metadata that must be counted
  in packed bpe (repo rule: always report actual packed bits/element).

## 3. Measurement script

`benchmarks/measure_token_spectrum.py` (numpy; torch only for `.pt` inputs):

```
python3 benchmarks/measure_token_spectrum.py dump.npy [--head-dim 128] [-o out.json]
python3 benchmarks/measure_token_spectrum.py keys.pt --value-input values.pt -o out.json
python3 benchmarks/measure_token_spectrum.py --synthetic-test
```

Input shapes: `[L,H,T,D]` (4D), `[L,T,D]` (3D; `--head-dim` splits `D` into
heads), or `[T,D]`. `.npy` (memory-mapped), `.npz`, `.pt/.pth` (dict/list
payloads searched for the key/value tensor). Per layer/head it reports:
per-token norm spectrum (percentiles + CV); adjacent-token cosine and
per-coordinate lag-1 correlation statistics; Haar slot-energy spectra and
`detail/coarse` ratio at block 2; and at block sizes 2/4/8/16 the pooled
stationary `K_within`, the exact geometric `K_between`/`K_within`/`K_total`,
Parseval relative error, and implied rate savings `(1/2) log2 K` bits/coefficient.
Zero-energy blocks/slots are excluded from geometric means with counts reported.

Synthetic test results (seed 0, `T=16384`, `D=32`, AR(1) tokens; ran and passed):

- Haar matrices orthonormal to `< 5e-16` for `k = 2,4,8,16`; Parseval rel. err
  `~2e-16`.
- `rho = 0.8`: measured block-2 `K_within = 1.668` (theory `1/sqrt(1-rho^2) = 1.667`);
  detail/coarse `0.1108` (theory `0.1111`); block-4 pooled `K = 2.003`
  (theory `~2.0`); lag-1 coordinate correlation `0.800`.
- `rho = 0.0`: block-2 `K_within = 1.000004` (theory `1`).
- CLI on a synthetic `[2,4096,256]` `.npy` with `--head-dim 128`, `rho = 0.6`:
  median block-2 `K_within_pooled = 1.250` (theory `1.250`), block-16 median
  `1.352`; `.npz` path also verified.

No real KV dump was measured (out of scope for this task; GPU/model runs are
queued in the main session).

## 4. Theorems proved

Namespace `OPQ.TokenWavelet`, file `OPQ/TokenWavelet.lean`:

| Theorem | Content |
|---|---|
| `haar_pair_energy` | Scalar Parseval: `c^2 + d^2 = a^2 + b^2` |
| `haar_reconstruct_even`, `haar_reconstruct_odd` | Exact pair inversion |
| `haar_pair_energy_vec` | Parseval summed over head dims (`mu_i` = pair mean token energy) |
| `haar_pair_reconstruction_vec` | Vector exact inversion |
| `pathValue_eq_sum` | Depth-`d` tree reconstruction = sum of `d+1` signed/scaled node terms (induction on `d`) |
| `haar_pair_path_reconstruction` | Depth-1 path = pair butterfly inverse |
| `recursive_access_node_count` | Access count = `card(range d) + 1` |
| `recursive_access_log2` | Access count = `log2(2^d) + 1` |
| `recursive_access_le_block` | `d + 1 <= 2^d` |
| `recursive_access_lt_block` | `d + 1 < 2^d` for `d >= 2` |
| `slot_geometric_eq_globalGeo` | Slot geometric mean over `Fin P x Bool` = `G_all` |
| `token_wavelet_band_factorization` | `mu_all/G_all = K_between * K_within`, both `>= 1`, band rates conserve budget, distortion `(P*2) G_band 4^{-R}`, band-uniform optimality — by instantiating `band_isotropic_factorization` at `m = 2` |
| `haar_slot_allocation_attains` | Slot-wise Haar rates attain `(2P) G_all 4^{-R}`, optimal over all slot allocations (via `allocation_lower_bound`) |
| `kWithin_eq_bandGeo_div_globalGeo` | `K_within = G_band / G_all` |
| `token_wavelet_gain_factorization` | `D_flat/D_band = K_between`, `D_band/D_slot = K_within`, `D_flat/D_slot = K_between * K_within` |
| `stationary_pair_gain` | `C = s(1+rho), D = s(1-rho)` ⇒ `K_between = 1`, `G_all = s sqrt(1-rho^2)`, `K_within = 1/sqrt(1-rho^2)`, `D/C = (1-rho)/(1+rho)` |

Verification performed: compiled from the worktree sources against the shared
cached Mathlib oleans (this worktree has no `.lake`; the main session should
re-run `./scripts/verify_lean.sh` in its full lake environment). Result:
`OPQ/TokenWavelet.lean` and the updated `OPQ.lean` root elaborate with zero
errors; no `sorry` string in the file; `#print axioms` for all 17 theorems
reports only `[propext, Classical.choice, Quot.sound]` (one
`recursive_access_le_block` reports the subset `[propext]`).

## 5. Verdict

**Dead-end as a default mechanism; a conditional niche only if measurement
clears a high bar. Not a breakthrough on current evidence.**

The gain is a theorem, but it is exactly the adjacent-token correlation in the
stored coordinates, and nothing else. It pays off only if that correlation is
large (`rho >= 0.75` for a `1.5x` distortion factor, `>= 0.29` bits/coefficient;
`rho >= 0.87` for `2x`, i.e. `0.5` bits/coefficient). Three structural risks attack precisely that premise:

1. **Keys are stored post-RoPE.** Per-coordinate adjacent-token correlation is
   modulated by position-dependent rotations (fast-rotating RoPE dimensions
   decorrelate between neighboring positions), which can destroy the spectrum
   the gain needs. Storing pre-RoPE Keys instead restores the spectrum but
   breaks tree-domain scoring: each token needs its own rotation after
   reconstruction, forcing decode-then-rotate per score and giving up the
   `O(N d_head + N log K)` scoring path. Which effect wins is an empirical
   question that must be measured in both spaces; it cannot be settled here.
2. **Values have no RoPE**, so the spectrum question is purely empirical
   (adjacent-token Value correlation is content-dependent), but Value errors
   enter the attention output linearly, so the MSE model is most faithful for
   Values — if anywhere, this is where a niche would be.
3. **Nonstationarity is the norm, not the exception.** Attention sinks and
   outlier tokens violate the equal-variance pair assumption behind the Haar
   diagonalization. The general `C_i, D_i` factorization still holds
   spectrum-wise, and `K_between` prices pair-mean heterogeneity, but Haar
   mixing smears a sink token's error into its pair partner. Any real system
   would need sink/first tokens exempted from pairing (not formalized here).

Against a gain that is `<= 1.16x` (`<= 0.11` bits/coefficient) at `rho <= 0.5`,
the costs are concrete: causal block delay, `O(log K)` ancestor updates,
correlated block-wide errors, a mandatory tree-aware attention kernel to avoid
an `O(log K)` decode multiplier, and calibration of slot schedules. The honest
go/no-go test is cheap and is exactly what the script does: dump Keys (pre- and
post-RoPE) and Values for one model/sequence, and require median
`K_within >= ~1.5` at block 4–16 across most layers/heads (not just the mean,
which sinks/outliers can inflate) before investing in kernel work.

## 6. Remaining assumptions

1. High-rate per-coefficient distortion `lam * 4^{-b}` with independent
   coefficient quantization errors (the `MetricTransformCoding` model). At
   `b = 2` this is an approximation, not a hardware-exact error model.
2. `C_i, D_i > 0` for every pair (Lean spectral theorems). Zero-energy
   tokens/dimensions are excluded; the script reports and excludes them from
   geometric means.
3. The spectrum `{C_i, D_i}` is known/fixed when allocating rates. In practice
   it must be estimated from calibration data and can drift; empirical
   realized energies on one sequence are used as if they were variances.
4. Stationarity (identical `C, D` per pair, equal token variances) is assumed
   only for the `1/sqrt(1-rho^2)` closed form. The general factorization needs
   no stationarity, but its `K_within` still prices only the measured
   coarse/detail disparity, not cross-coefficient correlations a real
   quantizer would see.
5. Distortion is MSE in stored coordinates. Attention/KL and downstream-task
   effects of Haar-correlated errors are not modelled or proved.
6. `sqrt(2)` normalization is exact over `R`; floating-point butterfly error is
   not modelled.
7. Rate accounting excludes scale/rate-schedule metadata. Any implementation
   must fold per-vector scales and any per-pair/per-slot schedule storage into
   packed bpe before claiming savings.
8. Causal availability: block/tree coefficients are assumed computable once
   their token block exists; generation-time delay and eviction semantics are
   deployment constraints, stated in §2, not theorems.

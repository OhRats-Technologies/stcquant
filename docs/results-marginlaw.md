# Margin scaling law for Q8 indexer top-512 selection at 1M tokens

Scope. This note answers one question: does per-row Q8 quantization of the QSA
indexer pooled keys preserve the selected top-512 block set at N = 1,048,576
tokens, in the sense of the proved margin condition (boundary gap > 2*eps)?
Two parts are kept strictly separate:

- **Proved (deterministic, unconditional):** `OPQ/MarginLaw.lean` shows that
  *if* the exact boundary gap exceeds twice a uniform per-block perturbation
  bound, *then* the perturbed top-k set equals the exact top-k set (Finset
  equality). This includes the Q8 corollary built on
  `OPQ.SpectralWaterFilling.idx_q8_score_error_bound`.
- **Model-dependent (this note's derivation):** the expected size of the
  boundary gap as N grows, under an explicit iid Gaussian score assumption,
  and the typical/worst-case size of the Q8 perturbation under an isotropic
  Gaussian coordinate model. Numbers come from `benchmarks/margin_law.py`
  (numpy only, CPU, fixed seeds; rerun to reproduce).

## Geometry

Block = 4 tokens, pooled key dim D = 128, H = 4 indexer query heads, budget
2048 cells = 512 blocks per query, 10 QSA layers. At context length N there
are M = N/4 blocks per layer (M = 262,144 at N = 1,048,576). Selection is
blockwise, so the operative gap is the block-level gap between the 512th and
513th largest block scores. (Cell-level conversion is given in the derivation.)

## Assumption (explicit, and where it can break)

Fix one query (layer, decode position). Block scores S_1, ..., S_M are assumed
iid with a continuous density f and variance sigma^2.

Justification: given the query q fixed, S_i = sum_h relu(<q_h, y_i>) is a
function of the pooled key y_i alone, so iid blocks give iid scores. Each
pre-ReLU logit <q_h, y_i> is a sum of D = 128 terms, so a CLT makes it
approximately Gaussian; S is then a sum of 4 ReLU(Gaussian) terms, with (unit
coordinate variances sigma_q = sigma_y = 1, tau^2 = Var(<q_h,y>) = D):

    E[S] = H*tau/sqrt(2*pi) = 18.06,   sigma_S^2 = H*tau^2*(1/2 - 1/(2*pi)),  sigma_S = 13.21.

Flags (each can move the density at the boundary, hence the gap, by O(1)
factors or more; none is expected to rescue a 26x to 1142x shortfall):

1. S itself is a sum of ReLUs (support >= 0, skewed), not Gaussian. Only its
   density near the selection quantile enters the gap formula, and the script
   validates the Gaussian-density formula against the true sum-of-ReLU score
   distribution (empirical/analytic = 0.92 to 1.18 over M = 2K/32K/128K).
2. Real pooled keys are correlated across blocks (same document, repeated
   templates, position structure), so the effective independent count
   M_eff < M. Smaller M_eff enlarges the spacing by roughly M/M_eff but also
   concentrates scores (near-duplicates give near-zero gaps inside clusters).
3. Outlier/massive-activation dimensions break isotropy: ||y||_inf grows
   relative to RMS y, which inflates the Q8 scale s and hence eps.
4. Aggregation over the 4 heads is taken as sum of ReLU, matching the proved
   `idxBlockScore`. A max-over-heads rule changes sigma and f by O(1) factors.
5. The certificate must hold for every query and layer simultaneously (10
   layers x every decode step). Per-query failure probabilities below are
   already essentially 1; a union bound only worsens this.

## Derivation

Let p = 512/M be the selected upper fraction and t_p the (1-p) quantile of f.
Standard order-statistic spacing (local density approximation):

    E[gap_M] ~= 1 / (M * f(t_p)).

Under the Gaussian approximation f(t_p) = phi(z_p)/sigma with
z_p = Phi^{-1}(1-p):

    E[gap_M] ~= sigma / (M * phi(z_p)).

Since M * phi(z_p) = 512 * phi(z_p)/p and phi(z_p)/p is the Gaussian Mills
hazard (increasing in z_p, asymptotic to z_p), the gap is *strictly decreasing
in M but only logarithmically*:

    E[gap_M] ~ sigma / (512 * z_p),   z_p ~ sqrt(2 ln(M/512))  as M -> infinity.

So from 8K to 1M tokens (M x 128) the expected boundary gap shrinks only by a
factor 2.50 (0.001537 sigma -> 0.000615 sigma). There is no cliff at 1M; the
margin condition is already failing at 8K, and larger N makes it slowly worse.

Cells: the token-level budget 2048/N gives the same p and z_p; if token scores
had the same sigma, the cell spacing would be gap_block/4 (at 1M:
0.000154 sigma_cell). Operative selection is blockwise, so the block gap
governs. The factor 4 must not be smuggled into sigma: block scores are sums
over 4 pooled tokens and 4 heads, already reflected in sigma_S above.

Spacing fluctuations: normalized spacings near a fixed quantile are
approximately Exponential with mean E[gap_M], so (treating eps as fixed)

    P(gap > 2*eps) ~= exp(-2*eps / E[gap_M]).

## Q8 perturbation size

Proved worst case (`idx_q8_score_error_bound`, per row scale s = ||y||_inf/127):

    eps_wc = (s/2) * sum_{h,d} |q_hd| = (||y||_inf / 254) * ||q||_1.

Isotropic ratio (script MC, D = 128, H = 4, unit variances):
E||y||_inf = 2.827 sigma_y, and

    eps_wc / sigma_S = (2.827 * 512 * sqrt(2/pi)) / (254 * 13.21) ~= 0.35.

Typical case: per-coordinate rounding error is ~U(-s/2, s/2); propagating the
*actual* rounding through the exact sum-of-ReLU score (script MC, 40k trials)
gives eps_typ RMS / sigma_S = 0.00807 (p99 = 0.0234). The maximum over M blocks
adds a factor ~sqrt(2 ln M) = 5.00 at M = 262,144, i.e. eps_max,typ/sigma ~ 0.040
for a uniform-over-blocks bound at typical error levels. For reference, exact
preservation at 1M would require eps/sigma < gap/(2 sigma) = 0.000307, i.e.
roughly 6 extra bits per coordinate (~14-bit indexer) at typical error scaling
eps ~ 2^-b, or ~10 extra bits (~18-bit) against the proved bound.

## Numeric table (benchmarks/margin_law.py output, verbatim rows)

| N tokens | M blocks | p=512/M | z_p | phi(z_p) | gap/sigma | req eps/sigma=gap/2sigma | gap/(2 eps_typ) | E[swaps]~eps_typ/gap | P(gap>2eps_typ)~exp(-2eps_typ/gap) |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | 2048 | 0.250000 | 0.674 | 0.317777 | 0.001537 | 0.000768 | 0.0952 | 5.25 | 2.733e-05 |
| 32768 | 8192 | 0.062500 | 1.534 | 0.122984 | 0.000993 | 0.000496 | 0.0615 | 8.13 | 8.624e-08 |
| 131072 | 32768 | 0.015625 | 2.154 | 0.039222 | 0.000778 | 0.000389 | 0.0482 | 10.38 | 9.735e-10 |
| 262144 | 65536 | 0.007812 | 2.418 | 0.021467 | 0.000711 | 0.000355 | 0.0440 | 11.36 | 1.366e-10 |
| 1048576 | 262144 | 0.001953 | 2.886 | 0.006205 | 0.000615 | 0.000307 | 0.0381 | 13.13 | 3.930e-12 |

Constants from the same run: eps_typ RMS/sigma_S = 0.00807, eps_typ
p99/sigma_S = 0.02340, eps_wc (proved bound, mean row)/sigma_S = 0.35112
(p99.9 = 0.55213). At 1M the required eps/sigma = 0.000307 falls short of
typical RMS eps by 26.3x, of uniform-over-blocks typical eps (~0.040) by
~130x, and of the proved worst-case bound by 1142x.

Crossover (solving E[gap] = 2*eps): margin holds on average only at
M* = 543 blocks (N* = 2,171 tokens, budget fraction 512/M* = 0.943) for
RMS-typical eps; M* = 521 blocks at p99 eps; M* = 512.4 blocks against the
proved bound. In words: the margin condition becomes satisfiable only when the
budget selects almost everything, i.e. when there is essentially no selection.

MC validation of the gap formula on true sum-of-ReLU scores:
M = 2048: empirical/analytic = 1.179; M = 32768: 1.165; M = 131072: 0.917.

## Interpretation: swaps are near-ties

Failure of the exact-set certificate does not mean Q8 selection is inaccurate.
The expected number of blocks crossing the boundary is
~eps_typ/E[gap] ~= 13 blocks at 1M (11 at 256K, 5 at 8K), out of 512 selected.
Every swapped block lies within ~eps_typ ~ 0.008 sigma of the threshold, i.e.
its exact score differs from the block it replaces by at most about 1% of a
score standard deviation. The attention-logit error per swapped block is
therefore second-order small, even though the *set* differs. Exact set equality
is simply the wrong requirement at this scale: the boundary is a dense
continuum of near-ties, and any sub-percent score noise reshuffles it.

## Verdict

- **Exact top-512 preservation by pure per-row Q8: dead end at 1M.** The margin
  hypothesis of the proved theorem fails by 26x (typical RMS error), ~130x
  (uniform over blocks), and 1142x (proved worst-case bound). This is not a 1M
  cliff: the gap decays only like 1/sqrt(ln M), so the condition already fails
  at 8K by 10x/460x and there is no larger N at which it recovers. The proved
  deterministic theorem stays true as a conditional; its hypothesis is what
  fails. Q8 surviving "at 1M" as an exact-selection certificate: no.
- **Q8 as a selection filter: fine, with near-tie swaps.** If exactness is
  required, the fix is architectural, not more margin: take a Q8 shortlist of
  512 + Delta blocks and rescore exactly. Under the model, a block ranked
  r deep inside the exact top-512 sits ~r*gap above the threshold, so
  Delta = 128 (score headroom ~128*gap ~ 10x eps_rms at 1M) already makes a
  true top-512 block falling outside the shortlist a ~10-sigma_rms event;
  Delta = 256 is conservative. Caveat: exact rescoring needs exact (or much
  higher precision) pooled keys resident at decode time, which the 132 B/block
  storage budget does not provide; recomputing pooled rows from the quantized
  KV cache substitutes a different error. So the honest options are
  (a) accept near-tie swaps and measure end-task impact, or
  (b) spend storage on a shortlist-rescore path. Raising indexer precision
  enough for the pure margin route (~14-18 bit) is not viable.

## Measurement that would settle it

Run a real 256K-token Qwen4-35B-A3B decode in the Strata runtime with exact
indexer scores computed alongside Q8 scores, and log per (QSA layer, decode
step): (1) the exact boundary gap S_(512) - S_(513) and the across-block
sigma_S and density at the boundary (compare against the table row for
M = 65,536: gap/sigma ~= 0.000711 predicted); (2) the per-block Q8 perturbation
|delta_i| for blocks ranked 384 to 768, and the realized ratio
gap / (2*max|delta_i|) over boundary blocks; (3) the swap count between the
Q8 top-512 and exact top-512 sets, plus the total softmax mass on swapped
blocks. Decision rule: if the empirical gap/(2 eps) distribution sits at the
predicted ~0.04 (typical) the model is confirmed and the verdict stands; if
real score structure (clustering, sinks, separated needle blocks) produces
gaps orders of magnitude larger at the boundary, the margin route reopens.
The mass-on-swapped-blocks statistic, not the swap count, is the quantity that
decides whether near-tie acceptance (option a) is safe end-to-end.

## Proved part (OPQ/MarginLaw.lean)

- `initialSegment`, `perturbedTopk` and membership/cardinality lemmas.
- `topk_set_preserved_of_margin`: for Antitone exact scores s on Fin M,
  perturbations |t i - s i| <= eps, boundary margin s_{k-1} - s_k > 2*eps
  (0-indexed), and any sorting permutation tau of t, the perturbed top-k set
  equals `initialSegment` (set equality), by contradiction from the pairwise
  crossing inequalities.
- `topk512_set_preserved`: specialization to k = 512 (gap between 512th and
  513th exact scores, 1-indexed).
- `q8_topk512_preserved`: the same conclusion with t = Q8 indexer scores,
  eps = (s/2) * sum_h sum_d |q h d| from `idx_q8_score_error_bound`, under a
  uniform per-row scale s (e.g. s = max_i ||y i||_inf / 127).

Verification (in this worktree): `lake build OPQ` passes (MarginLaw wired into
OPQ.lean), zero `sorry` in OPQ/MarginLaw.lean, and `#print axioms` on all
three theorems reports exactly [propext, Classical.choice, Quot.sound].

Reproduce numbers: `/usr/bin/python3 benchmarks/margin_law.py` (CPU, numpy).

# Discrete Rate Allocation: Greedy vs Dynamic Programming

## Verdict

**DP is unnecessary for the separable geometric allocation OPQuant uses.**
Greedy marginal-gain allocation is *exactly* optimal there (proved in Lean), so DP
would be pure overhead: O(M·N²) time vs O(N log M) for greedy with a heap
(N = total quanta B/h, M = modes). This greedy-exactness theorem is a useful
*simplification* (replace any DP with a heap), not a breakthrough: the exchange
argument is the classical marginal-equalization principle for separable convex
resource allocation, here formalized for the geometric case. DP is only needed
when couplings break the hypotheses (Section 4), and there tree/outer-loop DP
variants are the fallback.

## 1. Model and main result

Modes i = 1..M, γ_i > 0, quantum factor ρ = 4^(−h) ∈ (0,1) (rate quantum h bits),
integer quantum counts k_i ≥ 0, budget Σk_i ≤ N, separable distortion

    D(k) = Σ_i γ_i ρ^{k_i}        (i.e. γ_i 4^{−h·k_i} in rate units).

Marginal gain of mode i's next quantum is γ_iρ^{k_i}(1−ρ); its last quantum is worth
γ_iρ^{k_i−1}(1−ρ). Call k **marginal-equalized** if every next level γ_iρ^{k_i} is at
most every last level γ_jρ^{k_j−1} (k_j > 0).

Lean theorems (`OPQ/DPAlloc.lean`, namespace `OPQ.DPAlloc`):

- `swap_one_quantum_strictly_reduces` — exchange lemma: if one next level strictly
  exceeds another mode's last level, moving one quantum strictly reduces D and
  preserves Σk. So no non-equalized full-budget allocation is optimal.
- `equalized_is_optimal` — price-band argument: pick λ between max next level and
  min last level (λ = the argmax next level); per coordinate,
  γ_iρ^{l_i} ≥ γ_iρ^{k_i} + (1−ρ)λ(k_i − l_i) (geometric telescoping,
  `geom_gain_le`/`geom_gain_ge`); summing gives D(l) ≥ D(k) + (1−ρ)λ(Σk − Σl) ≥ D(k).
- `greedySeq_marginalEqualized` — every greedy prefix is marginal-equalized
  (induction on awards; argmax choice dominates new last levels, inherited
  equalization plus geometric decay handles the awarded mode's new next level).
- `greedy_is_optimal`, `discrete_optimum_characterization` — greedy (award each
  quantum to the largest next gain) attains the exact discrete optimum; conversely
  every feasible optimum is marginal-equalized (`optimal_is_marginal_equalized`).
  At full budget: optimal ⟺ marginal-equalized, and greedy produces one.
- `greedy_regret_le_four_pow`, `greedy_regret_vs_continuous_optimum` — regret bound
  vs continuous allocations (Section 3).
- `quantum_pair_snapping_factor` — pair-snapping factor identity (Section 3).

The exact DP recurrence (for reference; not needed above):
F_0(0)=0, F_m(s) = min_{t≤s} [F_{m−1}(s−t) + γ_mρ^t], answer min_{s≤N} F_M(s);
naive cost O(M·N²), O(N) rolling space. Greedy with a binary heap: O(N log M).

## 2. Brute-force verification (`benchmarks/dp_alloc.py`, CPU/stdlib only)

- 300 random instances (M ≤ 12, N ≤ 40, γ log-uniform in [10⁻²,10³],
  ρ ∈ {4⁻¹, 4⁻¹ᐟ², 4⁻¹ᐟ⁴, 4⁻¹ᐟ⁸, 0.9, 0.6}): **greedy = DP optimum on every
  instance** (max relative error 3.0e−16). No counterexample.
- DP = brute-force enumeration on 40 small instances.
- Hypothesis stress tests (expected failures, confirming the hypotheses matter):
  - separable but non-convex tables d₁=(10,9,0), d₂=(10,5,5), N=2: greedy D=14,
    optimum D=10 (increasing returns in mode 1 break marginal equalization).
  - coupled synergy D = 100·4^(−k₁) + 4^(−k₂) − 25·[k₁≥1 ∧ k₂≥1], N=2:
    separable-greedy D=7.25, joint optimum D=0.25.

## 3. Regret vs continuous water-filling: correcting the cosh bound

The continuous optimum (KKT theorem in `SpectralWaterFilling.lean`) has active modes
at a common level μ. Snapping a *two-mode pair* by rate error η multiplies distortion
by (4^η + 4^(−η))/2 = cosh(η·ln4). Nearest-grid snapping of a two-mode continuous
optimum has |η| ≤ h/2, giving **cosh(h·ln2) = (2^h + 2^(−h))/2**
(`quantum_pair_snapping_factor`; the upstream `cosh_perturbation_and_snapping_law`
part 3 is the same identity). The oft-guessed cosh(h·ln2/2) would require η = h/4
and is wrong already for M=2, h=1: γ=(1,1), B=1 gives ratio 5/4 = cosh(ln2) = 1.25
> cosh(ln2/2) ≈ 1.0607. Empirically (2000 random M=2 instances) the ratio never
exceeds cosh(h·ln2) (worst ratio/bound = 0.99996).

However, **cosh(h·ln2) is not a universal multi-mode bound.** Counterexample:
M=3, γ=(1,1,1), h=1, B=2. Continuous: b_i=2/3, D=3·4^(−2/3)=1.190551.
Discrete optimum (1,1,0): D=1.5. **Ratio = 1.259921 > 1.25 = cosh(ln2).**

Correct general envelope (balanced rounding): round the continuous optimum to the
grid by flooring and awarding the Σ fractional parts spare quanta to the largest
fractional parts. Active modes share μ; write α for the largest floored fractional
part (quanta units). Quantized errors t_i = k_i − x_i lie in [−α, 1−α] with Σt_i = 0,
and φ(t)=ρ^t is convex, so the secant bound averaged at mean zero gives
D_grid/D_cont ≤ F(α) := (1−α)ρ^(−α) + αρ^(1−α) = (1−(1−ρ)α)·ρ^(−α).
Maximizing over α∈[0,1] (log-derivative zero at 1−(1−ρ)α = (1−ρ)/L, L = h·ln4):

    R*(h) = ((1−ρ)/L) · exp(L/(1−ρ) − 1),   ρ = 4^(−h).

Values: h=1: R*=1.263741 (cosh=1.25); h=0.5: 1.061476 (cosh 1.060660);
h=0.25: 1.015102 (cosh 1.015052). R* and cosh(h·ln2) agree to second order
(1 + (h·ln2)²/2 + O(h³)); R* is the sharp equal-marginal bound, attained as
M→∞ with a fraction φ≈0.61 (h=1) of modes ceiled (verified numerically:
equal-γ sweep reaches 1.263736). Monte Carlo corroboration: 3000 random instances
(M≤8), zero violations of R*(h), worst ratio/R* = 0.9992.

Status: R*(h) is derived here and numerically corroborated, but **not**
Lean-formalized (balanced rounding over sorted fractional parts was out of scope).
The Lean-proved unconditional bound is the elementary floor bound **4^h**:
D_discrete ≤ 4^h · D_continuous for any continuous allocation in budget
(`greedy_regret_le_four_pow`, specialized to the KKT optimum in
`greedy_regret_vs_continuous_optimum`), since flooring loses <1 quantum per mode.
4^h is loose for small h but unconditional and fully checked; R* is the sharp form.

## 4. When is full DP needed? Couplings that break separability

The exchange proof uses exactly three hypotheses:
(H1) additive separability D = Σ d_i(k_i) with mode-independent γ_i;
(H2) diminishing returns within each mode (geometric ρ^{k_i}: marginal gains
decrease and depend only on own k_i);
(H3) a single linear budget Σk_i ≤ N.
Each coupling below breaks (H1) and/or (H2), and the swap inequality is then
uncontrolled — a quantum moved j→i changes other modes' terms.

- **Quantized-score indexer (support depends on quantized scores).** The kept set
  and effective γ_i depend on the indexer rate b_idx through quantized scores, so
  d_i = d_i(k_i; b_idx, scores(b_idx)). Fixing the indexer allocation restores
  separability: exact method = outer enumeration over indexer grid values × inner
  greedy, cost (#grid)·O(N log M). If indexer rates are per-block and the objective
  is additive over blocks, enumerate each block's joint (indexer, payload) options
  and knapsack across blocks (DP O(blocks·N²·options)); greedy across blocks is
  *not* guaranteed for non-convex block frontiers.
- **Token-tree parent/child rates.** Child distortion scales with the parent's
  residual: d_leaf(k_leaf, k_parent). Objective is additive over subtrees given
  ancestor rates, so **tree DP is exact**: DP_u(r, s) = min subtree distortion with
  parent rate r and s quanta in u's subtree, children merged by knapsack convolution.
  Cost O(|T|·N²·R), R = #parent-rate values (≤N). Greedy fails in general because a
  parent quantum's gain is shared across descendants (complementarity, not a
  single-mode marginal).
- **Non-convex per-mode tables** (codebook thresholds, saturation): separable but
  (H2) fails; Section 2 gives a greedy failure. DP O(M·N²) is exact.
- **Multiple simultaneous budgets** (memory + latency): multidimensional knapsack;
  pseudo-polynomial DP over the budget vector; no greedy guarantee.

In all coupled cases the pattern is the same: DP over the coupling state
(indexer rate, tree ancestors, block options), greedy only inside a separable
conditioned subproblem.

## 5. Deliverables & status

- `OPQ/DPAlloc.lean` — new, imported by `OPQ.lean`. Theorems:
  `swap_one_quantum_strictly_reduces`, `equalized_is_optimal`,
  `optimal_is_marginal_equalized`, `greedySeq_marginalEqualized`,
  `greedy_is_optimal`, `discrete_optimum_characterization`,
  `greedy_regret_le_four_pow`, `greedy_regret_vs_continuous_optimum`,
  `quantum_pair_snapping_factor` (plus helpers `sum_update_real`,
  `sum_update_nat`, `geom_gain_le/ge`). Verified by `./scripts/verify_lean.sh`:
  full build passes, zero `sorry`, all theorems depend only on
  [propext, Classical.choice, Quot.sound].
- `benchmarks/dp_alloc.py` — greedy vs DP vs brute force (all separable instances
  agree), non-convex and coupled counterexamples, continuous-regret searches
  (M=2 cosh bound tight; M=3 counterexample; R*(h) envelope corroborated).
- Not formalized here: the sharp R*(h) envelope and the M=2 cosh regret bound as
  allocation theorems (derivations in Section 3; Lean proves the 4^h floor bound
  and the pair-factor identity). Tree-DP/indexer coupling analysis is prose only.

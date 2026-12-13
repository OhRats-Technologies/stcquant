# RESULTS — Pareto unification (`OPQ/ParetoUnify.lean`, worktree draft)

**Status: COMPLETE DRAFT, NOT COMPILED.** Every proof below is written out
in full in `OPQ/ParetoUnify.lean` (no `sorry` in the file, grep-checked),
but the file was never elaborated in this worktree: the fresh worktree had
no Mathlib olean cache, two `lake build` attempts were killed (SIGTERM,
main session) while still rebuilding dependencies, and compilation was then
stopped on instruction. `lake exe cache get` did succeed (3842 cached files
decompressed) after the kills, but no build of `ParetoUnify` followed.
Treat every theorem as an unverified draft until the main session builds it
in the main tree. Plausible first-error candidates (unelaborated spots,
not known errors): `paretoWall_tendsto` (simpa congruence with
`joint_pareto_wall_tendsto`); `conformalOptValue_eq`,
`paretoWall_le_conformalOptValue`, and the `hscale` step in
`conformal_defect_factorization` (exact-match after `unfold`, incl. the
`let sStar` in `optimal_scale_rational`); the `by positivity` denominator
step in `conformalOptValue_pos`; the `show`-defeq steps in
`paretoDistortion_between/_mono_theta/_continuousAt_theta`;
`paretoParamSpace_connected` (`ext` + `simp [paretoParamSpace, and_assoc]`);
image-membership `exact`s in `pareto_complexity_range` / `pareto_rate_range`;
the `intermediate_value_Icc` application form. No compile error was
observed, because elaboration of this file was never reached.

## 1. Theorems in `OPQ/ParetoUnify.lean`

Definitions: `paretoWall R mu`, `conformalJoint`, `optScale`,
`conformalOptValue`, `paretoParamSpace`, `paretoWaterRate`, `paretoRate`,
`paretoDistortion`, `paretoComplexity`, `paretoObjective`.

Wall form:
- `paretoWall_mu_zero`: `W(R,0) = 4^{-R}`.
- `paretoWall_pos` (`mu≥0`, `4^{-R}≤1`): `0 < W(R,mu)`.
- `paretoWall_ge_shannon`: `4^{-R} ≤ W(R,mu)`.
- `paretoWall_tendsto`: `W(R,mu) → 1/(4^R−1)` as `mu→∞` (re-export of
  `joint_pareto_wall_tendsto`).

Abstract defect telescope (new):
- `eq_one_and_eq_one_of_mul_eq_one`: `a,b≥1`, `ab=1` ⇒ `a=b=1`.
- `defect_factorization_two`: `0<W≤A≤C` ⇒ `C = W·(A/W)·(C/A)`, factors `≥1`,
  `C=W` iff both factors `1`.
- `defect_factorization_three`: chain version with three factors.

Conformal instantiation:
- `cosSqAlign_nonneg_of`, `conformalOptValue_eq` (`J*(mu) = (1−α)(1+mu)/(1+mu·α)`),
  `conformalOptValue_pos`.
- `paretoWall_le_conformalOptValue`, `conformalOptValue_le_conformalJoint`
  (both conjuncts of `joint_pareto_wall`, repackaged).
- `conformalOptValue_eq_paretoWall_iff` (new equality criterion):
  `J*(mu) = W(R,mu)` iff `α = 1 − 4^{-R}` (Shannon-tight), via numerator
  difference `(1+mu)^2·(1−α−4^{-R})`.
- `conformal_defect_factorization` (new package):
  `J_mu(s) = W·f_rate·f_scale`, `f_rate = J*/W ≥ 1`, `f_scale = J_mu(s)/J* ≥ 1`,
  and `J_mu(s)=W` iff tight ∧ `s = s*(mu)`.

Three-mode instantiation:
- `three_mode_defect_factorization` (new last conjuncts):
  `meanAll = geoFine·(geoMid/geoFine)(geoCoarse/geoMid)(meanAll/geoCoarse)`,
  each `≥1` (from `geoFine_le_geoMid`, `geoMid_le_geoCoarse`,
  `geoCoarse_le_meanAll`); all factors `1` iff spectrum constant
  (squeeze + `geoFine_eq_meanAll_iff`).

Metric / shrinkage defects (assembly):
- `metric_gain_defects`: flat/optimum ratio `= K(Σ)·K(M)`
  (`gain_factorization`), each `≥1` (`isotropy_factor_ge_one`), ratio `1`
  iff both `1`.
- `shrinkage_factor_ge_one`: `(1−p)K(γ)+pK(1/ρ) ≥ 1` for `p∈[0,1]`
  (`spectral_amgm_isotropy`). Inequality-side only; `shrinkage_regret_bound`
  itself is not reproved.

Connected parameter space + objective map (new statements):
- `paretoParamSpace` `= (0,∞)_θ × [0,∞)_μ × [0,1]_t × (0,∞)_b`;
  `paretoParamSpace_connected`.
- Faces: `paretoDistortion_face_zero` (`t=0` flat), `..._face_one` (`t=1` band);
  `paretoDistortion_between`, `paretoDistortion_mono_theta`,
  `paretoDistortion_continuousAt_theta` (from `band_surface_*`).
- `paretoDistortion_attains_between`: IVT attainment along `θ`
  (`intermediate_value_Icc` — new application, no analogue in synced modules).
- `paretoWaterRate_attains`; `pareto_complexity_range`:
  image `= Icc C0 C1` (`mixed_attains_complexity` + convexity);
  `pareto_rate_range`: image `= Ioi (49/16)` (`packedKVBpe_surjectiveOn` +
  `packedKVBpe_lower_bound`; endpoint only a limit).
- `shannon_wall_infimum`: `4^{-R}·S(D) > 4^{-R}` all finite `D>0`
  (`finite_dim_shannon_strict_gap`), `→ 4^{-R}` as real `D→∞`
  (`zador_shaping_continuous_law`).
- `pareto_unified`: headline conjunction of the connectedness/range/
  attainment/face statements — explicitly assembly, no new analytic content.

## 2. Complete proofs vs incomplete

- Complete drafts (proof term/script written, zero `sorry`): all of the
  above. None is compiler-verified (see Status). In particular there are
  no partial/`sorry` placeholders to fill; if the main-tree build fails it
  will be local tactic/defeq mismatches at the spots listed in Status, not
  missing proof ideas — every step was derived from a named synced lemma.
- Deliberately not proved (stated in file header): no packing factor
  `pack(ν)` / rate law in state count (only the 4-point
  `lattice_packing_tower_bounds` and the bijection
  `sstcq_triangular_energy_bijection` exist in the library); shaping wall
  `4^{-R}S(D)` is an infimum at finite `D`; tightness `α=1−4^{-R}` is a
  hypothesis, its realisation by a code is not proved; no comparison
  between normalised conformal wall and unnormalised band distortion;
  `μ` does not enter band/mixed distortion (no `μ ↔ (θ,t,b)` coupling
  beyond the `R` slot of `W`).

## 3. Comparison with main-session results landed meanwhile

Checked by grep: neither `pareto_wall_orthogonal_invariant` nor
`scalar_allocation_attains_diagGM` is present in this worktree's
`OPQ/MetricTransformCoding.lean` (sync predates them), so comparison is by
the main session's description (gauge invariance of the wall; scalar
Hadamard defect factorisation). Main session should dedupe on copy-over:

- **`pareto_wall_orthogonal_invariant` vs my wall section.** Overlap is at
  the object level only: both concern `W(R,mu)`. Mine proves positivity,
  `W ≥ 4^{-R}`, `W(R,0)=4^{-R}`, and the `mu→∞` limit — no orthogonal/gauge
  invariance, and no `cosSqAlign` invariance. Theirs (by description)
  proves gauge invariance, which mine does not touch. Possible duplication
  to reconcile: if their theorem fixes a wall definition/name in
  `MetricTransformCoding`, my `paretoWall` may duplicate that definition;
  keep one name. My `conformalOptValue_eq_paretoWall_iff` (tightness iff)
  does not overlap invariance.
- **`scalar_allocation_attains_diagGM` vs my defect sections.** This is the
  real overlap risk. By description it is a scalar Hadamard defect
  factorisation in `MetricTransformCoding`; my `metric_gain_defects`
  (ratio `= K(Σ)K(M)`, each `≥1`, equality iff both `1`) is assembled from
  the already-synced `gain_factorization` + `isotropy_factor_ge_one` and
  may be subsumed by / duplicative of the new scalar theorem — recommend
  main session check whether `metric_gain_defects` adds anything beyond it
  and drop it if not. `three_mode_defect_factorization` is in the
  `BandSSTCQ` normalisation (three-mode geometric-mean chain, synced
  before), distinct from a scalar-allocation statement unless the latter
  already covers the two-mode band case; keep only if not subsumed.
  `defect_factorization_two/three` are abstract algebra and will not
  duplicate either theorem, but may become unnecessary if the main-tree
  versions already package equality cases — they are the interface my
  conformal/three-mode equality cases are proved through.

## 4. Genuinely new (not in synced modules, not overlapping the above by description)

`paretoParamSpace_connected`; exact projection ranges
(`pareto_complexity_range`, `pareto_rate_range`); IVT attainment along `θ`
(`paretoDistortion_attains_between`); wall-tightness iff
(`conformalOptValue_eq_paretoWall_iff`) and its conjunction in
`conformal_defect_factorization`; three-mode all-defects-`1` iff constant
(`three_mode_defect_factorization`, last conjuncts); abstract telescopes
(`defect_factorization_two/three`); wall endpoint packaging
(`paretoWall_mu_zero/_pos/_ge_shannon`); `shrinkage_factor_ge_one`;
`shannon_wall_infimum` packaging; headline `pareto_unified` (assembly).

## 5. Verdict

Bookkeeping with small genuine additions. The factorisation is telescoping
along pre-existing chains; the parameter space is a product and the
objective map coordinatewise, so connectedness reduces to the synced
continuity/surjectivity lemmas restated as ranges. New content is the
equality-case algebra (wall tightness, all-defects-one squeeze), the IVT
attainment along `θ`, and the exact-range statements for the single space.
No new distortion inequality and no cross-axis coupling is proved.
`metric_gain_defects` is the piece most likely to be redundant against
`scalar_allocation_attains_diagGM`; `paretoWall` naming may need reconciling
with `pareto_wall_orthogonal_invariant`. All of it is unverified until the
main-tree build.

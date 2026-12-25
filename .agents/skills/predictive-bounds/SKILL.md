---
name: predictive-bounds
description: Derive or review Water predictive sufficiency, rate-distortion, online memory, stability and model-quality claims. Use before proposing an optimizer or experiment based on a new bound.
---

# Predictive bounds

1. Define the source, allowed probes or continuations, side information, time
   horizon and loss. Is the guarantee in expectation or uniform? Are rates
   mutual information, fixed bits, or actual bytes? State what the decoder knows.
2. Use the smallest applicable theorem; `lean/Water/README.md` maps the modules.
   Before proposing new rate heuristics, reuse `lean/Water/Allocation/Lagrangian.lean`
   (one-multiplier optimality, Fisher probes, probit route flips, MM descent),
   `lean/Water/Allocation/EnergyDensity.lean` (energy-per-parameter KKT laws,
   upstream-versus-terminal amplification, selector margin, operator-norm logit
   certificate) and `lean/Water/Codec/` for codec rates, operating points and shaping.
   Predictive-state, attention-memory and update theorems of the earlier project
   are at tag `stcquant-archive` (`STCQuant/PredictiveState.lean` and others).
3. For a proposed merge, try to separate two histories by one common future.
   A response gap above twice the tolerance rules out that merge. Failure of
   contraction alone proves no memory lower bound. To prove sufficiency, give
   an invariant cover, an explicit update or an error recurrence and its budget.
4. Distinguish the local quadratic proxy from a certified logit amplitude.
   Preserve the direction of each inequality when optimizing bounds. Show the
   optimizer is feasible after rate floors, scales, metadata and any discrete
   constraints before claiming attainment. Avoid assuming independent errors.
5. For Lean, reuse `lean/Water.lean` imports only through specific dependencies,
   avoiding import cycles. Keep one explicit namespace per module and declare
   audited results at column zero with `theorem`. Inspect audit failures and
   fix their cause. Run the repository verification protocol. Write a small
   worked example, equality case or obstruction in the relevant theory note.

End with the smallest remaining unverified hypothesis. Do not convert a
conditional model law into a universal Shannon limit or an empirical speedup.

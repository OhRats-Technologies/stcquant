---
name: predictive-bounds
description: Derive or review STCQuant predictive sufficiency, rate-distortion, online memory, stability and model-quality claims. Use before proposing an optimizer or experiment based on a new bound.
---

# Predictive bounds

1. Define the source, allowed probes or continuations, side information, time
   horizon and loss. Is the guarantee in expectation or uniform? Are rates
   mutual information, fixed bits, or actual bytes? State what the decoder knows.
2. Use the smallest applicable theorem. Search `STCQuant/PredictiveState.lean`
   for finite laws and randomized channels, `AttentionMemory.lean` for static
   covers and distinguishable futures, and `PredictiveUpdate.lean` for repeated
   updates. An arbitrary cover need not admit an update. Cells can overlap.
   Before proposing new rate heuristics, reuse `STCQuant/Allocation/UniversalDynamic.lean`
   for the Energy-Per-Parameter KKT laws, upstream-versus-terminal amplification,
   discrete selector margin and operator-norm logit certificate, and reuse
   `STCQuant/F2BP/{ParameterCollapse,StageAllocation,StartupAndProjection}.lean`
   for codec rates, residual stage allocation, balanced starts and projection.
3. For a proposed merge, try to separate two histories by one common future.
   A response gap above twice the tolerance rules out that merge. Failure of
   contraction alone proves no memory lower bound. To prove sufficiency, give
   an invariant cover, an explicit update or an error recurrence and its budget.
4. Distinguish the local quadratic proxy from a certified logit amplitude.
   Preserve the direction of each inequality when optimizing bounds. Show the
   optimizer is feasible after rate floors, scales, metadata and any discrete
   constraints before claiming attainment. Avoid assuming independent errors.
5. For Lean, reuse `STCQuant.lean` imports only through specific dependencies,
   avoiding import cycles. Keep one explicit namespace per module and declare
   audited results at column zero with `theorem`. Inspect audit failures and
   fix their cause. Run the repository verification protocol. Write a small
   worked example, equality case or obstruction in the relevant theory note.

End with the smallest remaining unverified hypothesis. Do not convert a
conditional model law into a universal Shannon limit or an empirical speedup.

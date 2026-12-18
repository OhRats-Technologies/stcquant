# STCQuant Lean 4 Proof Library Layout

## Structure and Granularity Policy

- **Hierarchical domain folders for new and refactored modules**, while keeping historical flat modules (`STCQuant/*.lean`) at their committed paths so existing references in `docs/`, `benchmarks/`, and `benchmarks/results/*.json` remain intact.
- **Cohesive topic modules (roughly 150 to 500 lines, 5 to 25 related definitions/theorems per file), not one theorem per file.** In Lean 4 + Mathlib, each file pays import elaboration overhead; grouping tightly coupled definitions, helper lemmas, and main theorems into one namespace per mathematical theme minimizes build latency and keeps proof reuse straightforward.
- **Descriptive mathematical filenames** (e.g., `StartupAndProjection.lean`, `UniversalDynamic.lean`), avoiding vague labels like `Breakthrough`.
- **Verification:** `./scripts/verify_lean.sh` builds `STCQuant`, scans recursively for zero `sorry`s, and audits axioms across every `theorem` in `STCQuant/**/*.lean` (standard axioms `[propext, Classical.choice, Quot.sound]` only).

## Domain Map

### 1. `STCQuant/F2BP/` (GF(2) Bit-Plane Codec Theory)
- `STCQuant/F2BP/ParameterCollapse.lean`: rate arithmetic, minimal uncoded state/window attainment, closed-form zero-carry chunk Pareto optimum, residual stage minimum.
- `STCQuant/F2BP/StageAllocation.lean`: non-geometric residual chains, additive `log_4 c_k` stage rate penalty, fresh per-stage orthogonal rotation exactness, discrete Lagrangian / marginal-equalized stage allocation.
- `STCQuant/F2BP/StartupAndProjection.lean`: zero-carry `t = 0` one-sided DC-bias obstruction, balanced-start fix, coherent rank-1 spectral spike and alternating-row-sign cancellation, joint Gram least-squares projection, alternating stage refinement, and minimal-stage `F2BP-{1,2}` composition dominance.
- `STCQuant/F2BP/BilinearBitplaneAttention.lean`: low-rank storage obstruction, exact `B`-bit odd-integer bipolar expansion, `XOR+POPC` dot-product identity, bilinear `GF(2)`-to-`mma.b1` attention homomorphism, and certified direct/renormalized softmax tail pruning bounds.
- `STCQuant/F2BP/SubBitRateDistortion.lean`: strict convexity gap of `{0,1}` pruning vs. Shannon `4^(-R)`, MMSE backward test-channel variance shrinkage, variance-inflation MSE penalty, zero-byte router masking mass preservation, discontinuous top-`k` routing-floor obstruction, and exact-prefix horizon shrinkage, Rao-Blackwellized soft-boundary routing dominance (`rao_blackwell_routing_strict_dominance`), and chaotic-branch Jensen mixture KL reduction (`chaotic_mixture_kl_le_avg`).
- `STCQuant/F2BP/RoutingCalibration.lean`: calibrated soft-boundary routing. Bayes floor decomposition and unique optimality of the posterior (`calibrated_posterior_unique_minimizer`), scale identifiability (`strictMono_scale_injective`), impossibility of one global scale across boundaries with different noise (`no_global_scale_attains_bayes_floor`) and optimality of a layer-indexed scale (`layerwise_scale_attains_bayes_floor`), blend residual energy `q (1 - q) ||dy||^2` (`soft_blend_residual_second_moment`), additive uncorrelated error energy, and the depth recursion `V (L+1) = rho V L + U L` with closed form and monotonicity (`accumulated_error_closed_form`, `accumulated_error_monotone`).
- `STCQuant/F2BP/IdealCodecCeiling.lean`: the simulated Gaussian backward test channel used by the ideal-codec ceiling. Exact MSE `D ||x||^2` (`test_channel_mse`), shrunk energy `(1 - D) ||x||^2` (`test_channel_energy`), MMSE orthogonality (`test_channel_orthogonal`), monotonicity of `4^(-R)` (`ideal_rate_monotone`), and a distortion ratio `4^Delta` as an effective-rate loss of `Delta` bits (`distortion_gap_in_bits`).
- Legacy root F2BP modules: `ANFBitplaneTrellis.lean`, `LinearBitplaneCode.lean`, `F2BPPareto.lean`, `AutonomousBudget.lean`, `OfflineQuotientMorphism.lean`, `JointEfficiencyBreakthrough.lean`, `UncodedChunkBreakthrough.lean`, `ChunkParallelBreakthrough.lean`, `ZeroCarryResidualF2BP.lean`.

### 2. `STCQuant/Allocation/` (Model-Agnostic Rate Allocation & Sensitivity)
- `STCQuant/Allocation/SealedBitplaneKV.lean`: sealed-block BMS orthogonal decomposition and closed-form attention identities, LUT-wall vs lookup-free bit-plane roofline (`lut_decoder_flat_below_wall`, `bitplane_beats_lut_below_threshold`), `2x to 8x` online Viterbi separation vs `CPTC L=10`, and heterogeneous cross-layer K/V water-filling.
- `STCQuant/Allocation/ParetoSolver.lean`: closed-form `p_self` routing KKT solver (`pself_routed_kkt_optimal`, `pself_strictly_beats_uniform_when_skewed`), exact-prefix hybrid tail-starvation law (`hybrid_tail_rate_strictly_decreasing`, `hybrid_beats_lossy_iff`), and codebook shaping separation (`codebook_shaping_strict_dominance`, `codebook_shaping_rate_savings`).
- `STCQuant/Allocation/QuantQualityPrediction.lean`: exact Gram-Hessian output energy predictor, anisotropic Frobenius obstruction, sign-twirl off-diagonal cancellation, and Hoeffding logit-energy KL certificate.
- `STCQuant/Allocation/UniversalDynamic.lean`: Energy-Per-Parameter KKT law (strict dominance over uniform allocation; corollaries for dense vs top-`k`-of-`E` MoE, SwiGLU `down_proj` vs `gate_up_proj`, and sparse lookup tables vs multi-layer banks), discontinuous top-`k` selector margin and upstream-vs-terminal depth asymmetry, input-free operator-norm logit KL certificate, and isotropic RMSNorm-weighted allocation.
- Legacy root allocation modules: `WaterFill.lean`, `SpectralWaterFilling.lean`, `KroneckerWaterFilling.lean`, `ForwardAllocation.lean`, `WeightMisspecification.lean`, `Shrinkage.lean`, `DPAlloc.lean`, `MixAlloc.lean`, `RateSchedule.lean`, `VariableRateObstruction.lean`, `DecisionSubspace.lean`, `DecisionMargin.lean`, `MarginLaw.lean`, `EnergyFlowMorphisms.lean`, `DenseGate.lean`, `LDLQCeiling.lean`.

### 3. Spherical & Lattice Trellis Codes (Root)
- `ConformalSymmetry.lean`, `LatticePacking.lean`, `TailBiting.lean`, `MetricTransformCoding.lean`, `BandSSTCQ.lean`, `VoronoiCellVQ.lean`, `ParetoUnify.lean`, `UnifiedExact.lean`, `FastMorphisms.lean`, `FiberQuotient.lean`, `ExpertGaugeQuotient.lean`, `BlockSeparable.lean`, `Int4Clip.lean`, `SeedSelection.lean`, `Sequency.lean`, `FP8ExactEmbed.lean`, `STC1Bitplane.lean`.

### 4. Predictive Information, Attention Memory & Autoregressive Bounds (Root)
- `PredictiveState.lean`, `AttentionMemory.lean`, `PredictiveUpdate.lean`, `PredictiveExecution.lean`, `AutoregressiveBound.lean`, `TokenWavelet.lean`.

### 5. Bit-Plane Execution, Kernel Morphisms & Speculative Verification (Root)
- `PackedExecution.lean`, `ParallelRollout.lean`, `WalshLUT.lean`, `BitplaneDot.lean`, `SignedDigitDot.lean`, `AdditiveLevels.lean`, `LevelChange.lean`, `ControllerForm.lean`, `PlaneMoment.lean`, `JointMoment.lean`, `DecodeFusion.lean`, `Fuse2NormGemv.lean`, `Fuse2Combine.lean`, `Fuse2Rotary.lean`, `MTPSpec.lean`, `DraftPolicy.lean`, `ScoutLevers.lean`, `TensorVerify.lean`, `ParetoWall.lean`, `DSparkBlockVerify.lean`.

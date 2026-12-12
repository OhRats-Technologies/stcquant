# OPQuant Research Plan & Status

Canonical architecture: **Spherically-Shaped Conformal TCQ (`SS-TCQ`)** paired with zero-storage Conformal Symmetry transforms (`CO(D)`) and continuous-rate reverse water-filling.

## Completed Milestones

* [x] **62 Machine-Checked Lean 4 Theorems:** Zero `sorry`s, standard axioms only across `OPQ/ConformalSymmetry.lean`, `OPQ/LatticePacking.lean`, `OPQ/SpectralWaterFilling.lean`, and `OPQ/MetricTransformCoding.lean` (including `sstcq_coord_bijection`, `sstcq_triangular_energy_bijection`, `conformal_test_channel_manifold`, `finite_rate_unbiased_shannon_bound`, and `exact_all_rate_reverse_waterfilling`).
* [x] **Unified `opq` Python & Triton Implementation:** `opq/core.py` and `opq/sstcq.py` with fused `uint32`-backpointer Triton Viterbi kernels (`S = 16, 64`), saddle-point + FFT ball cardinality, `EnumerativeBallCodec`, and `fast_radius=True` mode.
* [x] **From-Scratch RTX 3090 Canonical Benchmarks:** Tracks 1, 2, and 3 completed and saved to `benchmarks/results/canonical_sstcq_3090.json`, with verified competitor baselines in `benchmarks/results/competitor_baselines_3090.json`.
* [x] **Paper & Documentation:** `paper/main.tex` and `paper/main.pdf` updated around `SS-TCQ` with canonical figures in `paper/figures/` and dead-end analysis in `docs/DEAD_ENDS.md`.
* [x] **Branch Consolidation:** All changes committed on `main`; obsolete branches (`metric-transform-coding`, `paper-reframe`) removed.

## Active / Next Evaluation

* [ ] **Track 4 (`1,048,576`-Token Scale & Retrieval Benchmark):** Measure `SS-TCQ` memory footprint, quantization latency, and long-context needle/cosine retrieval accuracy across `1,048,576` tokens (`N = 1,048,576`) on the RTX 3090.

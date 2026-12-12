# OPQuant (SS-TCQ) Experiment & Verification Log

Chronological record of verified Lean 4 proofs, Python/Triton unit tests, and from-scratch RTX 3090 (24 GB) benchmarks for the canonical Spherically-Shaped Conformal TCQ (`SS-TCQ`) architecture.

| Date / Stage | Artifact / Suite | Verified Outcome |
| :--- | :--- | :--- |
| Lean 4 Build | `./scripts/verify_lean.sh` | Built all 4 modules (`ConformalSymmetry`, `LatticePacking`, `SpectralWaterFilling`, `MetricTransformCoding`); **62 theorems**, **0 `sorry`s**, standard axioms only (`[propext, Classical.choice, Quot.sound]`). |
| Library & Triton | `scripts/test_sstcq.py` | Verified exact ball cardinality vs. integer DP (`err = 0.00e+00`), bit-exact Triton vs. PyTorch Viterbi (`S = 16, 64`), exact `Phi_T` bijection, `EnumerativeBallCodec` (`0.000` bits overhead), conformal ray scaling, and `fast_radius=True`. |
| Track 1 (Synthetic) | `benchmarks/bench_canonical_sstcq.py` | Measured `SS-TCQ` gap above Shannon bound `4^(-R)` across `D in {64, 128, 256, 1536}` and `S in {16, 64, 256}`: `+0.208 dB` (`1.049x`) at `D=128, R=5b` and `+0.284 dB` (`1.068x`) at `D=1536, R=4b`; single-pass `S=64` Triton Viterbi at `4.26 ms` (`15.39 M vecs/s`) for `65536 x 128`. |
| Track 2 (`OpenAI3-1536`) | `benchmarks/bench_canonical_sstcq.py` | 10-seed Haar-1536 and 3-seed zero-matrix `H_3 x H_512` (`100K` train / `1K` query): `SS-TCQ-64 + s_ip` reaches `D_prod = 2.697e-6` (`97.66%` R@1, `100%` R@10) at `4.0000b`, beating Extended RaBitQ (`2.78x`) and Rank-WF E8 (`1.36x`). |
| Track 3 (Dense LLMs) | `benchmarks/bench_canonical_sstcq.py` | Paired 0-exact-sink `Qwen3-4B` and `Llama-3.1-8B` on 8K WikiText-103 and 4K GSM8K: `SS-TCQ-16` and `SS-TCQ-64` cut next-token KL `1.35x` to `1.91x` below Rank-WF E8 at matched or lower bpe. |

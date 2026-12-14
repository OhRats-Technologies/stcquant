# Philosophy of Universal Conformal Energy-Flow Compression

This document states the first-principles design laws behind `STCQuant` and Riemannian Auto-Compression. Nothing in this framework is specific to Mixture-of-Experts models, transformers, or any single hardware generation. It is a general theory for compressing and executing any high-dimensional vector or tensor system endowed with a quadratic distortion metric: dense neural weights, sparse MoE experts, n-gram memory tables, attention KV caches, retrieval embeddings, vision/world-model latents, and scientific arrays.

---

## 1. The Core Thesis: Compression Is Geometry Plus Algebra, Not Heuristics

Most practical quantizers treat compression as a pile of disconnected engineering heuristics: hand-tuned outlier thresholds, per-model calibration recipes, lookup tables, mixed bit-widths chosen by trial and error, and ad-hoc dequantization kernels. That approach fails for a structural reason: every unmodeled degree of freedom leaks rate-distortion efficiency across a different axis.

Our thesis is the opposite:

> **Every bit budget defines a single Riemannian energy-minimization problem. When you align the coordinate basis, the distortion metric, the spherical codebook geometry, and the hardware register algebra into exact morphisms of one another, compression stops fighting execution speed and starts accelerating it.**

---

## 2. The Four Universal Laws

### Law 1: Remove Coordinate Structure Before Quantizing (Basis Incoherence)
Raw coordinates in neural networks and real-world data are anisotropic and heavy-tailed. Applying a zero-storage, $O(D \log D)$ randomized Hadamard transform (`FWHT`) saturates the unitary incoherence lower bound $\max_{i,j} |H_{ij}| = 1/\sqrt{D}$ with zero matrix storage. Under this orthogonal change of basis, every block becomes nearly isotropic and Gaussian, and inner products, Euclidean norms, and quadratic forms are preserved identically.

### Law 2: Put Bits Strictly Where Energy Lives (Riemannian Water-Filling)
Uniform bit allocation across heterogeneous components is provably suboptimal. Whenever components $u$ carry different curvature, sensitivity, or activation frequency $\gamma_u$ (measured from the model's own distribution $p_\theta$ via self-sampled Riemannian Hessians $H_{\text{self}}$, or from routing/access frequencies), the KKT-optimal rate allocation is universal reverse water-filling:

$$R_u^* = \max\!\left(0,\; \bar{R} + \frac{1}{2}\log_2 \frac{\gamma_u}{\mathrm{GM}(\gamma)}\right)$$

This single equation unifies:
- **Dense vs. sparse weights:** On an $k$-of-$E$ MoE, always-active dense weights fire $E/k$ times more often than routed experts, yielding an exact $+\frac{1}{2}\log_2(E/k)$ bit-width gap (`+2.50 bpw` for `8/256`, `+3.00 bpw` for `6/384`).
- **Hot vs. cold experts and n-gram tables:** Skewed routing and Zipf memory tables earn an exact $\mathrm{AM}(p)/\mathrm{GM}(p)$ distortion reduction.
- **KV cache asymmetry and eviction:** Keys vs. Values follow $b_K^* - b_V^* = \frac{1}{2}\log_2 \gamma(N)$, and zero-energy support ($R_u^* = 0$) is sparse eviction.
- **Zero-dataset calibration:** A generative model already encodes its own data manifold in $p_\theta$. Self-sampling from $p_\theta$ eliminates external calibration datasets and distribution shift.

### Law 3: Shape the Codebook to the Sphere (Closed-Loop Algebraic Lattices)
Scalar quantization wastes bits in the corners of a hypercube ($1.53$ dB space-filling loss plus $2.81$ dB shaping loss asymptotically). Storing a general high-dimensional vector codebook is exponentially impossible.

Closing the loop on a 16-state $F_2$-affine tail-biting trellis (`nu = 4`) via the triangular-energy bijection $\sum_t \mathrm{tri}(m_t) \le K_{\max}$ solves both problems simultaneously:
- Every valid path lies inside a $D$-dimensional Euclidean ball, reaching within **`+0.086 dB`** of the finite-$D$ spherical-cap lower bound.
- Every codeword fits a deterministic fixed byte slot (either fixed-width `2.1875 bpw` or bounded-slot `Gibbs-rANS`), guaranteeing $O(1)$ random access with zero overflow checks.
- Decoupling the single per-vector scale slot $s(\mu)$ moves smoothly at zero extra bits between MSE optimality ($\mu = 0$), norm preservation, and unbiased inner-product estimation ($\mu \to \infty$).

### Law 4: Make the Codebook and the Silicon Isomorphic (Hardware-Math Morphisms)
A mathematically optimal code that requires serial decoding or large shared-memory lookup tables is useless on real silicon. Because the tail-biting trellis is $F_2$-linear, $K$-step rollout obeys an exact linear superposition homomorphism:

$$\mathrm{rollout}(s_0, \tau_{0:7}) = \mathrm{rollout}(s_0, 0) \oplus \mathrm{rollout}(0, \tau_{0:7})$$

This algebraic identity turns decompression into pure register bit-ops:
- **GPU (`SWAR-DP4A`):** 3-plane Walsh bit-slicing (`c_3 = 0` identically for `STC2`) unpacks 4 weights per register instruction with zero shared-memory LUTs, making compressed inference faster than uncompressed FP16.
- **Legacy CPU (`SSSE3 pshufb`):** A 6-instruction zero-table feedforward XOR formula reconstructs `nu = 4` trellis signs bit-for-bit on any x86 CPU from 2010 onward.
- **Zero-materialization attention:** Compressed KV vectors decode directly inside attention registers (`FlashDecode`) without ever writing decompressed tensors back to HBM.

---

## 3. Operational Discipline

1. **No Magic Constants:** Every algorithm parameter must be proved optimal, quantified over by its theorem, fixed by hardware architecture, or exposed as an explicit caller-declared operating point.
2. **Formal Verification Before Claims:** Every structural identity, rate-distortion bound, water-filling gap, and bitwise unpacking kernel is proved in Lean 4 with zero `sorry`s and standard axioms only (`STCQuant/*.lean`).
3. **Record Every Dead End:** Negative results are first-class mathematical knowledge. Ideas that fail analytically or empirically (1-bit discrete residual stages, KLT over FWHT for block-scalar coding, exact Q8 top-$k$ margin preservation at 1M scale, isotropic sparse-to-sphere compaction) are documented permanently in [`DEAD_ENDS.md`](DEAD_ENDS.md) so no one repeats them.
4. **Honest Accounting:** Always report actual packed bits per element (including all scales, headers, and metadata), separate measured silicon numbers from analytical projections, and never claim to beat Shannon's rate-distortion limit.

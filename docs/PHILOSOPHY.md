# Predictive information, quantization and efficient execution

Sections 1 to 4 and the codec notes below describe the earlier project. Paths of the
form `STCQuant/...`, `stcquant/...` and the STC2 and F2BP formats are at git tag
`stcquant-archive`. The current Water theorems are listed in `lean/Water/README.md`.

> **Choose the distortion metric and resource budget. Optimize within a stated feasible set. Then change coordinates to make the same code cheaper to execute.**

An exact change of representation preserves the decoded vector. It does not establish that the encoder found the best vector, that the metric predicts task quality, or that the implementation minimizes latency. These are separate claims with separate tests.

## 1. Information and online memory

### What information must survive?

Fix a prediction task before counting bits. For finite histories $X$ on their positive-probability support and a finite future $Y$, let $S(x)=P(Y=\cdot\mid X=x)$. Count identical laws once. A deterministic code is sufficient exactly when equal codes imply equal laws. This gives two different minima:

- A fixed slot requires $\lceil\log_2|\operatorname{range} S|\rceil$ bits. Label the distinct laws to attain it.
- The smallest mutual information $I(X;Z)$ for zero excess log loss is $H(S)$, not generally $I(X;Y)$. With strictly positive future laws, the expected excess log loss for reporting $q$ is the KL divergence from the true law to $q$. Its vanishing forces recovery of the law on every used code. Reporting $S$ attains the minimum. Divide nats by $\log 2$ for bits. This is not an exact one-shot expected code length.

For example, suppose four equally likely histories predict a binary future with success probabilities $1/4,1/4,1/4,3/4$. A fixed slot needs one bit. The minimum retained information is $H_2(1/4)$ bits, while the mutual information with the realized future is only $H_2(3/8)-H_2(1/4)$ bits.

**Lossy coding.** For any finite reproduction alphabet and loss $\ell(S,z)$, replace a randomized encoder $K(z\mid x)$ by its conditional average given $S$. This preserves the joint law of $(S,Z)$, hence expected distortion. Convexity of $t\log t$ implies that information cannot increase. Conversely an encoder of $S$ lifts to $X$ with both quantities unchanged. Thus the feasible rate-distortion regions coincide at every distortion. This includes expected KL to a fixed menu of positive candidate laws. The reduction need not hold for a loss that also scores discarded history details.

For any $\beta\ge0$ and $C>0$ bounding $\max_z\sum_s p(s)\exp(-\beta\ell(s,z))$, every feasible information budget satisfies $R\ge-\log C-\beta D$ in nats. The tangent inequality for $t\log t$ applied at $P(z)\exp(-\beta\ell(s,z))/C$ yields this converse. It is a lower bound, not necessarily an attainable rate.

**Online computation.** Two histories with the same next prediction can diverge after the same input. For instance, two states both output zero but on input `a` only one transitions to a state outputting one. An update using the current prediction alone cannot distinguish them. For a deterministic update and readout, identify histories only when their readouts agree after every finite input continuation, including the empty one. Appending an input preserves this equivalence. For $M$ distinct such profiles, a $b$-bit online state exists exactly when $M\le 2^b$. A bounded pool of KV slots alone gives no equivalence to dense attention. The theorem counts mutable state, excluding transition-table storage and evaluation time.

Lean reference: `STCQuant/PredictiveState.lean`, especially `future_log_loss_iff`, `predictive_rate_distortion`, `tilted_converse` and `online_bits_iff`.

### How much history can a query distinguish?

Fix a finite nonempty history family and an arbitrary set of probes. Write $F_x(q)$ for a scalar attention response; a probe may include the output coordinate. Measure worst-case discrepancy by $\sup_q |F_x(q)-F_y(q)|$. Let $N_\epsilon$ be the least number of closed radius-$\epsilon$ balls covering the responses, allowing arbitrary response functions as centers. Let $P_\delta$ be the largest set of histories pairwise separated by **strictly more** than $\delta$ on at least one probe per pair. For deterministic fixed-width summaries,

$$P_{2\epsilon}\le N_\epsilon\le P_\epsilon,\qquad
b_{\min}=\lceil\log_2 N_\epsilon\rceil.$$

A collision implies discrepancy at most $2\epsilon$ by the triangle inequality. Conversely, if every pair in a proposed cell satisfies this bound, the intervals of acceptable answers intersect at each probe: return the largest answer in the cell minus $\epsilon$. A largest separated set gives the upper bound because any uncovered history could be added to it. This measures stored history bits, not the cost of computing a label or implementing its decoder. Requiring centers to be actual KV caches can raise the minimum.

**Query-side upper bound.** Assume scalar values in $[0,1]$. Suppose each query can be mapped to one of $J$ fixed probes so that, for every history, the range of the logit differences between query and probe is at most $\delta$. Common logit shifts cancel. If $a,b$ are their responses, expansion of the softmax sums gives $a(1-b)\le e^\delta b(1-a)$ and the reverse inequality with $a,b$ exchanged. Hence $|a-b|\le (e^{\delta/2}-1)/(e^{\delta/2}+1)$. Store the nearest of $L$ equal-bin midpoints for each probe. This costs at most $\lceil\log_2(L^J)\rceil$ bits and adds at most $1/(2L)$ error. The bound is length-independent only if the required probe count and precision are.

**An exact threshold.** For $n$ fixed keys, binary values $x_j$ and logits $\beta$ at the requested address $i$ and zero elsewhere ($\beta\ge0$),

$$F_x(i)=\frac{\sum_j x_j+(e^\beta-1)x_i}{n+e^\beta-1},
\qquad \gamma=\frac{e^\beta-1}{n+e^\beta-1}.$$

Order two different strings by their number of ones. Some address has a one in the heavier string and a zero in the other, so the responses differ by at least $\gamma$. If $2\epsilon<\gamma$, exactly $n$ bits are necessary and sufficient. If $2\epsilon\ge\gamma$, storing just the count takes at most $\lceil\log_2(n+1)\rceil$ bits: replace the addressed bit by $1/2$. Rounding this answer to $L$ bins gives error at most $\gamma/2+1/(2L)$. For example, $n=1024$, $\beta=\log(1025)$ gives $\gamma=1/2$: below error $1/4$ all 1024 bits are required, while at $1/4$ eleven bits suffice. This is a constructed family with an addressable score matrix, not a lower bound for every transformer.

**Static versus streaming.** Uniform attention on binary values returns their mean. A static $L$-bin summary has error at most $1/(2L)$. But consider prefixes of $a$ and $b\ge c^2a$ zeros, followed by the same $ca$ ones. Their means differ by at least $(c-1)/(c+1)$. For any $\epsilon<1/2$ choose an integer $c$ making this gap exceed $2\epsilon$. Infinitely many geometrically spaced prefix lengths must then occupy different states. This rules out deterministic fixed-bit updates on unbounded streams with no external clock under an all-input, all-length guarantee. It does not rule out a finite horizon, an external counter, probabilistic error guarantees, or an operator whose target differs from dense attention.

Lean reference: `STCQuant/AttentionMemory.lean`, in particular `minimum_bits_iff`, `packing_sandwich`, `query_net_upper`, `addressed_bits_iff`, `addressed_count_cover`, and `no_fixed_online_mean`.

---

### When can the summary update itself?

`tracks_iff_stable_cover` in [PredictiveUpdate.lean](../STCQuant/PredictiveUpdate.lean) gives a necessary and sufficient condition for deterministic finite-state tracking under uniform scalar error $\epsilon$. Assign each label $z$ a cell $C_z$ of possible true states. Cells can overlap. They must cover the initial states (here every state), have readout diameter at most $2\epsilon$ on every probe, and satisfy

$$T_a(C_z)\subseteq C_{u(z,a)}\quad\text{for each allowed input }a.$$

Necessity: collect the true states reachable with each label. Sufficiency: initialize with any covering label, follow $u$, and answer each probe by its cell supremum minus $\epsilon$. No error accumulates outside the cell. Conversely, a set of histories pairwise separated by more than $2\epsilon$ after some common continuation per pair needs distinct labels. `address_update_lower` gives an example: one coordinate of an $n$-bit vector is visible now, but the next input can expose any coordinate. Below error $1/2$, one bit answers the current probe while the machine needs at least $n$ bits.

**Repeated error.** If an update has gain $g_t\ge0$ and the decoded representative incurs fresh error at most $\eta_t$, `rollout_bound` folds $E_{t+1}=g_t E_t+\eta_t$. Expanding gives

$$E_T=E_0\prod_{j<T}g_j+\sum_{i<T}\eta_i\prod_{i<j<T}g_j.$$

For a radius-$\eta$ net and a readout with Lipschitz constant $L$, `net_tracks` guarantees error at most $LE$ forever if $\eta\le E$ and $gE+\eta\le E$. This sufficient inequality is not an impossibility test.

**Tight example.** For integer $k\ge2$, $x\in[0,1]$ and digit $a\in\{0,\ldots,k-1\}$, update $x'=(x+a)/k$. With $M$ labels the minimax error is exactly $1/(2M)$ for every horizon including initialization. Cell $i$ is $[i/M,(i+1)/M]$; return its midpoint and update $i'=\lfloor(i+Ma)/k\rfloor$. The image fits inside cell $i'$ by integer division. Conversely the $M+1$ points $j/M$ force a collision. At $k=2,M=256$, a shift and a high-bit insertion retain error at most $1/512$ indefinitely. `radix_minimax` proves this for all positive $M$. It does not assume a transformer implements a radix update.

## 2. Quantization

### Two rate laws with different optimizers

For a fixed input and positive reference softmax probabilities, a logit perturbation $\Delta$ satisfying $|\Delta_j-c|\le E$ for a common shift $c$ implies $\mathrm{KL}(p\|\hat p)\le E^2/2$ (`shifted_logit_kl`). If propagation gives a valid envelope $E(r)=\sum_i w_i a_i 2^{-r_i}$ with $a_i,w_i>0$, $\sum_i w_i=1$, define $G=\prod_i a_i^{w_i}$. Under a real, unconstrained weighted rate budget $\sum_i w_i r_i=R$, `optimal_logit_envelope` gives

$$r_i^*=R+\log_2(a_i/G),\qquad \min_r E(r)^2/2=G^2 4^{-R}/2.$$

Proof shortcut: substitute half-rates into the existing weighted AM-GM theorem. The result minimizes an **upper certificate**, not a lower bound on model KL. If the envelope holds and the solution is feasible, $R\ge\log_2(G/\sqrt{2\epsilon})$ suffices for this certificate. The unverified step for deployed models is obtaining valid gains and local error bounds for every admitted input and actual packed format. Teacher-forced inputs and free-running sequences are different contracts.

### Change of basis
A single normalized signed Hadamard matrix saturates the incoherence bound $\max_{i,j}|H_{ij}|=1/\sqrt D$. A product of two such matrices remains orthogonal but need not saturate it. Orthogonality preserves Euclidean norms and inner products. A general quadratic metric must transform with the basis, $G' = QGQ^\top$. Rotation preserves covariance eigenvalues; it cannot guarantee isotropy or Gaussianity.

### Squared-error allocation
For positive weights $w_u$ summing to one and positive sensitivities $\gamma_u$, minimize $\sum_u w_u\gamma_u 4^{-R_u}$ at $\sum_u w_uR_u=\bar R$. Strict convexity gives a unique continuous optimum:

$$R_u^* = \mathrm{clip}\left(\tfrac12\log_2(\gamma_u/\mu),R_{\min},R_{\max}\right).$$

Solve for the common water level $\mu$ after imposing bounds. The weighted geometric-mean formula applies only when all rates are interior. This is a surrogate for output KL under a local metric and an assumed rate law. A fixed-rate STC2 pack cannot implement arbitrary continuous rates.

This single equation unifies:
- **Routing and KV:** Two interior components have rate gap $\tfrac12\log_2(\gamma_i/\gamma_j)$. The routing-only gap $\tfrac12\log_2(E/k)$ assumes uniform routing and equal conditional sensitivities. At zero rate a component may still have nonzero energy.
- **Self-calibration:** Sampling from the model removes the need for an external calibration corpus. Transfer to another distribution remains an empirical question.

Water's allocation, codec, routing and KV theorems are in `lean/Water/Allocation/`, `lean/Water/Codec/`, `lean/Water/Routing/` and `lean/Water/KV/` (120 verified theorems). The archived library at tag `stcquant-archive` holds the F2BP stage, startup and projection results. For F2BP, fresh per-stage rotations, balanced starts and joint Gram projection replace the superseded same-RHT, `s_init = 0` stage baseline; treat older `F2BP-S1..S4` notes as historical.

### Trellis shape and scale
The spherical code uses a triangular-energy constraint. Fixed-width Turbo STC2 instead selects four nonuniform magnitudes per coordinate with trellis-constrained signs. The spherical shell certificate does not transfer to this code. A pinned Viterbi pass minimizes additive error for a fixed scale and boundary state. Warmup, boundary selection and alternating scale refinement are not a global nearest-codeword certificate.

For a fixed nonzero code $c$, the real scale $\langle y,c\rangle/\|c\|^2$ minimizes squared error. Norm preservation and inner-product calibration are different objectives. FP16 storage introduces rounding.

#### Eliminate search knobs before choosing a tradeoff

For the triangular-energy ball, a fixed rank budget $B$ admits exactly those complete balls whose cardinality is at most $2^B$. The signed scale is accounted for separately. The exact search keeps the largest signed dot product for each start state, current state, polarity and accumulated energy $k$. Two paths reaching that same tuple admit identical continuations, so the lower score cannot win. Enforce closure first. Then compare each shell's best dot $p_k$ directly for the dot objective, or compare $4p_k^2/(D+8k)$ for the MSE-optimal shape. The two rankings can differ.

Write $\alpha$ for squared cosine. After optimizing the real scale, the joint MSE and squared relative self-inner-product cost is $J_\mu(\alpha)=(1-\alpha)(1+\mu)/(1+\mu\alpha)$. For any finite $\mu\ge0$,

$$J_\mu(a)-J_\mu(b)=\frac{(b-a)(1+\mu)^2}{(1+\mu a)(1+\mu b)}.$$

Thus every such tradeoff selects the same best shape. `alignment_frontier` reports the strictly improving rank widths and exact alignments from one pass. `quantize_rotated_exact` takes only the shape-bit budget once the trellis is fixed. Neither needs a secant safeguard, a radius grid, an iteration limit or a guessed tradeoff weight. This is an exact CPU reference for the specified ball, not an optimality result for the separate four-level Turbo code or for rounded scales.

For a nonzero target write $t=\langle y,sc\rangle/\|y\|^2$. At positive alignment $a$, NMSE is $1-a+(t-a)^2/a$. An absolute relative self-IP bias cap $b$ restricts $t$ to $[1-b,1+b]$, so choose $t=\max(a,1-b)$. At fixed $t$ the error $1-2t+t^2/a$ decreases with alignment, hence no discarded shape can improve feasibility. At zero alignment only $t=0$ is possible and the zero reconstruction minimizes error. `minimum_shape_bits` returns the first affordable width meeting both error caps, or `None` if none fits. The signed scale slot is additional.

The optional native extension (`python setup.py build_ext --inplace`) streams signed starts through two score planes. To recover a path it repeats the winning interval, carrying each prefix's midpoint state and energy through the second half. The selected midpoint splits the path into two independent fixed-endpoint problems. Releasing the planes before descending and directly filling zero-energy intervals takes $O(S(K+1)+D)$ working words including the path, for $S$ states and energy cap $K$. Scores outside the safe int64 range use the larger arbitrary-precision NumPy reference.

## 3. Efficiency morphisms

An exact morphism changes the evaluation order or representation while preserving a stated result. Prediction plus lossy residual coding is a different operation: it needs a new error budget. Compare them separately.

### Causal cross-layer prediction

At token $t$ let $x_t$ concatenate the preceding layer's decoded, head-normalized keys and values before RoPE. Form $X,Y$ by centering the rows of $x_{<t}$ and the current layer's decoded KV history, respectively. The minimum-norm affine least-squares predictor is

$$p_t=\bar y + (x_t-\bar x)X^\top(XX^\top)^+Y.$$

Use zero for empty history and the decoded mean if the previous layer is unavailable. Encode $H(y_t-p_t)$, then feed the BF16 reconstruction back into the history. The decoder obtains the same prediction from previous reconstructions alone. RoPE follows reconstruction at the requested position. This separates known coordinate transport from learned statistical correspondence.

`stcquant/cross_layer.py` shares each packet between two adjacent heads of one kind at one token. Exact allocation minimizes the packet's transformed squared error with binary16 scales. It does not optimize later predictions, BF16 rounding, attention or perplexity. The stream costs 14 bytes per layer plus a two-byte length and the entire shared-ball packet per head pair, including its own header. The CPU reference regenerates the fit rather than storing coefficients. Cold replay needs decoded layer buffers and a quadratic prefix Gram workspace; serialized bytes are not peak memory.

### Query-sensitive head allocation

The GPU experiment uses a separate two-stage STC2 format. Keep the first $m$ tokens in BF16. Fit the affine map above on these protected pairs only, or use zero prediction for the direct control. For each later token, generate a base code and an optional correction for each of eight keys and eight values. Selection is causal and the decoder needs only the protected pairs, earlier-layer reconstructions and the stored records. Each layer costs $4096m + (T-m)(2+35(16+r))$ bytes at $T$ tokens with $r$ corrections per token. This includes the two-byte mask; the tensor geometry and method are shared model configuration.

For a current query let $b$ and $L$ denote the attention output and log-sum-exp on protected tokens alone. Adding a candidate key and value changes the output to

$$b+\operatorname{sigmoid}(q^\top k/\sqrt D-L)(v-b).$$

This follows by splitting the softmax denominator into the protected sum and one exponential. Score the four joint K/V choices per head by their squared output discrepancy from the uncompressed current pair, summed over that head's queries. A dynamic program across heads minimizes this additive score at exactly $r$ corrections. This optimizes the restricted-context surrogate over the supplied candidates. It neither optimizes the trellis candidates themselves nor sees future queries. Evaluation uses the full causal context. The reconstruction control uses the same candidate format and budget but scores K/V squared error instead.

### Protected-basis rank and fused decode

Let $m$ be the protected prefix length, $Z$ its centered previous-layer feature matrix and $Y$ its centered current-layer targets. For $Z=U\Sigma V^\top$, rank-$r$ regression plus an intercept has fitted-value projector $\mathbf{1}\mathbf{1}^\top/m+U_rU_r^\top$. Its trace is $1+r$. Replacing individual leverages in the leave-one-out squared-error formula by their average gives generalized cross-validation, up to a common factor:

$$r^*=\arg\min_{0\le r\le\min(\operatorname{rank} Z,m-2)}
\frac{\|Y\|_F^2-\sum_{j\le r}\|u_j^\top Y\|_2^2}{(m-1-r)^2}.$$

The excluded interpolating rank has zero residual degrees of freedom. This selects regression rank, not prefix length or a perplexity optimum. The fused implementation keeps the affine weights in the original $m$ anchor coordinates. Rank truncation therefore changes predictions but does not shorten the coefficient field. Each predicted token pays $2m$ bytes for FP16 weights instead of one 35-byte STC2 correction. The first layer uses direct coding. At decode time these weights remove dependencies on the prior layer's historical suffix. Only the new token needs cross-layer prediction.

In `patches/predictive_kv.cu` each warp recovers signs from cyclic delay coordinates, applies the inverse Hadamard, adds the anchor prediction and rotates keys. It accumulates four query outputs with online softmax. The reduction combines split maxima, denominators and weighted sums, without a dense historical K or V tensor. Prefill still uses dense attention on the newly encoded prompt. `benchmarks/bench_predictive_kv.py` measures single-token decode separately from prefill, with held-out scoring outside generation timing.

### Parallel trellis evaluation
Because the tail-biting trellis is $F_2$-linear, $K$-step rollout obeys an exact linear superposition homomorphism:

$$\mathrm{rollout}(s_0, \tau_{0:7}) = \mathrm{rollout}(s_0, 0) \oplus \mathrm{rollout}(0, \tau_{0:7})$$

This removes dependence within each chunk, but the next chunk still needs its starting state. For the deployed feedback taps $(11,7)$, `stc2_delay_bijection` and `stc2_delay_step` give another representation. With unit cyclic delay $D$, store the low magnitude plane $a$ and a binary sequence $u$:

$$b=a\oplus(1+D^3+D^4)u,\qquad \mathrm{neg}=a\oplus(D+D^2+D^3)u.$$

The same polynomial gives a parallel inverse for packing. Write $P=1+D^3+D^4$ over the binary cyclic shift ring with $D^{128}=1$. Frobenius gives $P^{32}=1+D^{96}+D^{128}=D^{96}$, so

$$u=D^{32}\prod_{j=0}^{4}\left(1+D^{3\cdot 2^j}+D^{4\cdot 2^j}\right)(a\oplus b).$$

This is five parallel shift-XOR rounds and a word rotation. `stc2_delay_inverse` proves the inverse identity. This converts an already selected code, not the Viterbi search itself.

Each word needs only four bits from its cyclic predecessor. A closed 128-vector takes 32 payload bytes plus a signed FP16 scale in the delay prototype (34 bytes, 2.125 bpw). This meets the counting bound for a fixed-length representation of all $4^{128}$ magnitude strings with a separate 16-bit scale field. It is not a distortion or throughput bound. The existing explicit-state format uses 35 bytes, or 36 with GGUF alignment (2.25 bpw).

For magnitudes $(0.1767,0.6035,1.0558,1.8525)$, the fourth Walsh coefficient is $0.092475$, not zero. Three planes suffice for evenly spaced levels. The SWAR proof covers integer levels $(12,41,72,127)$ exactly; rescaling them to approximate the floating codebook and quantizing activations are numerical approximations.

For batch-one streaming decode at $T$ tokens/s, the weights alone require $T$ times the bytes read per token in sustained bandwidth. Include active experts, the output head and cache reads when estimating traffic. Prefill, multi-request throughput and accepted speculative tokens have different weight reuse. Measure each separately.

---

## 4. From compression to a discrete optimizer

For fixed hidden activations $X$ and targets $Y$, the squared output error of a down projection is exactly $\|XW-Y\|_F^2/2$. Its curvature per output column is $X^\top X$. This exact quadratic does not extend to jointly changing the nonlinear gate, up and down projections or to the full language-model loss.

For a gradient $g$, positive diagonal curvature $h$ and candidate update $\delta$, completing the square gives

$$2Q(\delta)=\sum_i h_i(\delta_i+g_i/h_i)^2-\sum_i g_i^2/h_i.$$

Thus the local update is a weighted nearest-path problem around $-g/h$. If quantizing the new weights rather than the update, center the search at $w-g/h$. A fixed scale and additive branch costs admit Viterbi search. For exact tail biting, compare all pinned boundaries or certify the winning one. A dense metric generally couples branches, and diagonalizing it can change the feasible codebook.

`update_energy_identity` and `update_descent_certificate` show that a path below the no-update threshold certifies descent **if** the quadratic bounds the actual change from above at that path. `update_path_regret` separates model mismatch from search error: if each of the chosen path and comparator has model error at most $\epsilon$, and the search loses at most $\eta$ against the comparator on the model, actual regret is at most $2\epsilon+\eta$. Neither error is automatically small.

---

## 5. The two boundaries of finite-bit intelligence

Every recent breakthrough in this library came from refusing to guess and asking a single information-theoretic question: *where is the actual bottleneck in bits, geometry, or discontinuities?* When we plot a large sparse model such as Qwen4-35B-A3B across its full budget range from 2 GB to 62 GB, the curve is not a featureless slope. It is bounded by two opposite structural walls, and both walls yield to exact mathematics.

### The lower boundary: sub-1-bit convexity and the backward test channel

Below 1 bit per weight, integer-rate codecs hit an artificial cliff: a tensor or expert is either kept at 1 bit or erased to zero. Erasure traces the linear secant $(1 - R) + R d_1$ between rate 0 and rate 1. Because the Gaussian rate-distortion frontier $4^{-R}$ is strictly convex (`pruning_secant_strictly_worse_than_shannon`), pruning always wastes distortion relative to fractional-rate coding at every $R \in (0, 1)$.

Rate-$1/m$ `GF(2)`-linear bit-plane trellises (`F2BP-1/2`, `F2BP-1/4`, `F2BP-1/8`) close that gap without introducing lookup tables or datasets. One payload bit drives $m$ rotated coordinates through a shift register whose outputs remain linear functionals of binary planes. The subtle mathematical lever is the **Shannon backward test channel**: under MMSE orthogonality $\langle \hat X, X - \hat X \rangle = 0$, the optimal reconstruction energy is strictly shrunk to $\|\hat X\|^2 = (1 - D)\|X\|^2$ (`backward_test_channel_variance_exact`). Scaling the trellis alphabet by $\sigma_{\text{tc}} = \sqrt{1 - 4^{-1/m}}$ aligns Viterbi branch selection with the true backward channel; conversely, post-hoc variance inflation back to unit norm strictly worsens relative MSE from $D$ to $2(1 - \sqrt{1 - D})$ (`variance_inflation_strictly_increases_mse`). Where extreme budgets still require zeroing cold experts, masking their logits before top-$k$ softmax preserves unit probability mass at zero byte cost (`router_masking_preserves_mass`).

### The upper boundary: the discontinuous routing horizon and the lossless entropy wall

At high bit rates (34 GB to 57 GB on Qwen4-35B-A3B), continuous quantization noise drops by orders of magnitude, yet KL divergence and top-1 agreement flatten around an apparent ceiling (`KL ~ 0.021 to 0.023 nats`, `Top-1 ~ 93.5% to 94.0%`). Even a $10^{-5}$ perturbation on Layer 1 reproduces that exact floor.

The obstruction is not missing code precision; it is a **discontinuity**. In a deep sparse MoE, every layer evaluates a piecewise-constant top-$k$ router. Once an early perturbation crosses a thin margin between the $k$-th and $(k+1)$-th expert logit, the hidden state jumps by $O(\|E_i(x) - E_j(x)\|) = O(1)$, independent of how many bits were spent on continuous accuracy (`discontinuous_routing_floor_obstruction`). Downstream layers amplify those discrete flips until roughly 29% of token-layer routing choices diverge from BF16.

Information theory immediately predicts both the barrier and the exit:
- Stock BF16 weights carry empirical symbol entropy $H_{16} \approx 10.5$ bits per weight. Until the byte budget can pay that lossless toll for Layer 1's Engram table and an exact prefix of early layers, extra bits spend themselves shrinking smooth noise underneath a fixed discrete floor.
- Once the budget crosses the lossless entropy threshold, sealing the first $K$ layers bit-for-bit eliminates early routing flips and strictly shortens the remaining chaotic horizon from $L$ to $L - K$ layers (`exact_prefix_strictly_reduces_horizon`), breaking straight through the floor (`KL = 0.0138` at 62 GB where uniform 8-bit GGUF remains trapped at `0.0261`).
- Alternatively, attacking the discontinuity operator directly bypasses the lossless entropy toll without extra weight bytes: single-pass **Rao-Blackwellized soft-boundary routing** replaces the hard top-$k$ step with the Bayes posterior $q(M) = \Phi(M / (\sqrt{2}\sigma_g))$ across the $(k, k+1)$ boundary, strictly cutting jump variance (`rao_blackwell_routing_strict_dominance`), while averaging $M$ chaotic routing branches collapses KLD by the strictly nonnegative Jensen log-(AM/GM) gap (`chaotic_mixture_kl_le_avg`).

### Unifying storage and execution through algebraic morphisms

The same discipline governs execution speed. Quantizing weights or KV states into `GF(2)`-linear bit-planes is not merely a storage format; it is an algebraic homomorphism into hardware `mma.b1` XOR+POPC contractions (`bitplane_bilinear_mmab1_homomorphism`). Because the bilinear inner product of a $B_q$-plane bipolar query with an $S$-stage, $P$-plane bit-plane key factors identically into shift-weighted `popc(u xor v)`, attention scoring avoids table lookups entirely and exposes exact softmax weights before value reconstruction, where dropping tail mass $\delta$ is certified to perturb the output by at most $\delta V_{\max}$ direct or $2\delta V_{\max}$ renormalized (`softmax_tail_pruning_direct_bound`, `softmax_tail_pruning_renorm_bound`).

Taken together, these results form one coherent view of neural compression and inference:
1. **Measure the true information barrier first.** Distinguish smooth rate-distortion limits ($4^{-R}$), discrete routing discontinuities, and exact symbol entropy ($H_{16}$).
2. **Prove what is impossible before searching for what is optimal.** Every dead end narrows the geometry until the surviving structure is forced.
3. **Choose representations where compression and compute are the same algebra.** When a single `GF(2)` bit-plane representation simultaneously approaches the rate-distortion frontier, scales across fractional and multi-stage rates without datasets, and maps directly onto binary tensor-core instructions, efficiency stops being a compromise with accuracy and becomes a consequence of understanding the structure.

See the [research handoff](README.md) for current measurements and the [working agreement](../AGENTS.md) for verification rules.

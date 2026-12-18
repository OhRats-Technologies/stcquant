"""Closed-form Pareto configuration solver implementing STCQuant/Allocation/ParetoSolver.lean.

Given a target text-weight byte budget `target_gb` and self-bootstrapped routing counts
`p_self` (shape (L, E)), deterministically returns the Pareto-optimal configuration:
  - Floor-saturated component skipping (`floor_saturated_never_lagrangian_optimal`):
    Layer-1 Engram uses F2BP-{1,2} at R <= 3 below the exact-prefix switch, skips
    floor-saturated intermediate lossy rates (R=4,5,6), and jumps directly to lossless
    arithmetic-coded BF16 (10.469 bpw) once total budget allows an exact prefix without
    starving the routed tail.
  - Early trunk promotion: promotes dense + embeddings to lossless arithmetic-coded BF16
    (3.78 GB) once budget >= 30.0 GB.
  - Uncapped `p_self` water-filling (`pself_routed_kkt_optimal`, `box_cap_strictly_suboptimal`):
    allocates routed experts across R in {1..8} (no premature R=6 cap) using Lagrangian
    supporting-line search over exact measured F2BP-{1,2} NMSE and byte costs.
"""
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

from stcquant.f2bp_codec import allocate_lagrangian, f2bp_tensor_bytes

# Verified lossless arithmetic-coded BF16 byte sizes (0 mismatches across 37.77B weights)
EXACT_ENGRAM_BYTES = 26_800_982_925
EXACT_DENSE_EMBED_BYTES = 3_777_664_133
EXACT_ROUTED_PER_LAYER_BYTES = 1_057_124_473
OTHER_UNQUANT_BYTES = 58_649_112

# Measured F2BP-{1,2} balanced fresh + joint Gram LS NMSE on routed geometry (512..2048)
NMSE_F2BP_1TO8: Dict[int, float] = {
    1: 0.2967,
    2: 0.0780,
    3: 0.0231,
    4: 0.00608,
    5: 0.00180,
    6: 0.000474,
    7: 0.000140,
    8: 0.000037,
}


@dataclass
class ParetoPlan:
    name: str
    target_gb: float
    predicted_gb: float
    engram_rate: int          # 1, 2, 3, or 16 (exact lossless BF16)
    trunk_profile: str        # 'prot_int6_emb8' or 'bf16_exact_pack'
    exact_prefix_k: int       # number of exact BF16 early routed layers (0..L)
    routed_plan: np.ndarray   # (L, E) int32 in {1..8, 16}


def solve_pareto_plan(
    target_gb: float,
    p_self: np.ndarray,
    alpha_exp: float = 0.5,
    engram_numel: int = 20_480_458_752,
    engram_rows: int = 160_003_584,
    candidate_rates: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    name: str = "",
) -> ParetoPlan:
    """Derive the exact Pareto-optimal quantization plan for `target_gb`."""
    L, E = p_self.shape
    target_bytes = target_gb * 1e9
    bytes_per_exp = {
        R: f2bp_tensor_bytes(1024 * 2048, 1024, R) + f2bp_tensor_bytes(2048 * 512, 2048, R)
        for R in candidate_rates
    }

    # Regime switch (hybrid_beats_lossy_iff + floor_saturated_never_lagrangian_optimal):
    # Exact Engram + exact trunk = 30.58 GB; need >= ~48 GB to afford K>=2 exact layers
    # while keeping tail mean rate >= 4.2 bpw (avoiding tail starvation).
    if target_gb >= 48.0:
        engram_rate = 16
        engram_b = EXACT_ENGRAM_BYTES
        trunk_profile = "bf16_exact_pack"
        trunk_b = EXACT_DENSE_EMBED_BYTES
        # Pick largest exact prefix K leaving tail mean rate >= 4.45 bpw
        min_tail_b_per_layer = E * (0.55 * bytes_per_exp[4] + 0.45 * bytes_per_exp[5])
        avail = target_bytes - engram_b - trunk_b - OTHER_UNQUANT_BYTES
        best_k = 0
        for K in range(1, L):
            rem = avail - K * EXACT_ROUTED_PER_LAYER_BYTES
            if rem >= (L - K) * min_tail_b_per_layer:
                best_k = K
        exact_prefix_k = best_k
        tail_budget = max(0.0, avail - exact_prefix_k * EXACT_ROUTED_PER_LAYER_BYTES)
    else:
        exact_prefix_k = 0
        # Floor-saturated Engram skipping: only R in {1, 2, 3}; never R=4,5,6.
        if target_gb < 16.0:
            engram_rate = 1
            trunk_profile = "prot_int6_emb8"
            trunk_b = 2_890_000_000
        elif target_gb < 28.0:
            engram_rate = 2
            trunk_profile = "prot_int6_emb8"
            trunk_b = 2_890_000_000
        else:
            engram_rate = 3
            trunk_profile = "bf16_exact_pack"
            trunk_b = EXACT_DENSE_EMBED_BYTES
        engram_b = f2bp_tensor_bytes(engram_numel, engram_rows, engram_rate)
        tail_budget = max(0.0, target_bytes - engram_b - trunk_b - OTHER_UNQUANT_BYTES)

    plan = np.full((L, E), 16, dtype=np.int32)
    if exact_prefix_k < L:
        options = []
        for l_idx in range(exact_prefix_k, L):
            for e_idx in range(E):
                gamma = float(p_self[l_idx, e_idx]) ** alpha_exp
                options.append([(gamma * NMSE_F2BP_1TO8[R], float(bytes_per_exp[R])) for R in candidate_rates])
        chosen, actual_tail_b, _ = allocate_lagrangian(options, tail_budget)
        idx = 0
        for l_idx in range(exact_prefix_k, L):
            for e_idx in range(E):
                plan[l_idx, e_idx] = candidate_rates[chosen[idx]]
                idx += 1
    else:
        actual_tail_b = 0.0

    pred_b = (
        engram_b
        + trunk_b
        + OTHER_UNQUANT_BYTES
        + exact_prefix_k * EXACT_ROUTED_PER_LAYER_BYTES
        + actual_tail_b
    )
    return ParetoPlan(
        name=name or f"F2BP-{round(pred_b / 1e9)}G",
        target_gb=target_gb,
        predicted_gb=pred_b / 1e9,
        engram_rate=engram_rate,
        trunk_profile=trunk_profile,
        exact_prefix_k=exact_prefix_k,
        routed_plan=plan,
    )

"""Exact byte-level Trellis2D accounting and Everett Lagrangian rate allocator.

Every formula mirrors `water/trellis2d.py`, `scripts/pack_trellis2d.py`, and our
Lean 4 proofs (`Water/Allocation/Lagrangian.lean`, `Water/Allocation/EnergyDensity.lean`,
`Water/Codec/OperatingPoints.lean`) without loading tensor weights or importing PyTorch.

Tensor roles (architecture-agnostic, derived purely from safetensors headers):
- `embedding`: lookup tables (`embed_tokens`, `ple_embedding`, `ngram_embedding`, `wte`, `wpe`).
  Cannot be quantized with `Trellis2DLinear`; kept verbatim BF16 (sparse PLE/Engram tables
  stream from CPU RAM rather than occupying GPU VRAM).
- `vision`: multimodal encoder/projector (`vision_tower`, `vision_adapter`, `vision_projection`,
  `visual.`, `multi_modal_projector`). Kept verbatim; loaded on-demand for media inputs.
- `router`: discrete top-k MoE router gates (`mlp.gate.weight`, `router.weight`).
  By `selector_topk_margin_no_flip` / `selector_flip_jump_error`, kept verbatim BF16.
- `moe_3d`: 3D routed expert weights `(E, N, K)` (`N % 32 == 0`, `K % 128 == 0`).
  Packed with `pack_moe_trellis2d` (3.0 bpw fused kernel).
- `dense_linear`: 2D linear projections `(N, K)` (`min(N, K) >= 128`).
  Optimized per fusion-group via Everett's single-multiplier Lagrangian (`lagrangian_choice_optimal`)
  over `{2.0, 2.5, 3.0, 3.5, 4.0}` bpw using `EnergyDensity.lean` structural weights `E_g / N_g`.
- `norm_other`: 1D norms, biases, and small tensors; verbatim passthrough.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from water.codegen import CODEC_SPECS, PACKABLE_DENSE_RATES, PACKABLE_MOE_RATES

RATE_U32_PER_LANE: Dict[float, int] = {
    r: spec.bits_per_pair for r, spec in CODEC_SPECS.items() if spec.codec != "bf16_passthrough"
}

RATE_MSE: Dict[float, float] = {
    r: spec.mse for r, spec in CODEC_SPECS.items()
}

SUPPORTED_DENSE_RATES: Tuple[float, ...] = PACKABLE_DENSE_RATES
SUPPORTED_MOE_RATES: Tuple[float, ...] = PACKABLE_MOE_RATES

_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_GIB = float(1024 ** 3)
_HEADER_CACHE: Dict[str, Tuple[float, List[Tuple[str, Tuple[int, ...], str]]]] = {}

_EMBED_RE = re.compile(r"(embed_tokens|ple_embedding|ngram_embedding|word_embeddings|\.wte\.|\.wpe\.)", re.I)
_CPU_TABLE_RE = re.compile(r"(ple_embedding|ngram_embedding|engram)", re.I)
_VISION_RE = re.compile(r"(vision_tower|vision_adapter|vision_projection|multi_modal_projector|visual\.)", re.I)
_ROUTER_RE = re.compile(r"(\.mlp\.gate\.weight$|\.block_sparse_moe\.gate\.weight$|\.router\.weight$)", re.I)


def exact_2d_tensor_bytes(
    n_rows: int,
    k_cols: int,
    rate: float,
    has_col_scale: bool = False,
) -> int:
    """Exact payload bytes emitted by pack_tensor_trellis2d for shape (N, K)."""
    if rate == 16.0:
        return 2 * n_rows * k_cols
    if rate not in RATE_U32_PER_LANE:
        raise ValueError(f"Unsupported Trellis2D dense rate {rate}; expected one of {SUPPORTED_DENSE_RATES}")
    u32_per_lane = RATE_U32_PER_LANE[rate]
    n_m32 = (n_rows + 31) // 32
    k_128 = (k_cols + 127) // 128
    w_bytes = 256 * n_m32 * k_128 * u32_per_lane
    row_eff_bytes = 4 * n_rows
    col_scale_bytes = (2 * k_cols) if has_col_scale else 0
    return w_bytes + row_eff_bytes + col_scale_bytes + 36


def exact_moe_3d_tensor_bytes(e: int, n_rows: int, k_cols: int, rate: float = 3.0) -> int:
    """Exact payload bytes emitted by synthesized/fused MoE kernel for shape (E, N, K)."""
    if rate not in CODEC_SPECS or CODEC_SPECS[rate].codec == "bf16_passthrough":
        raise ValueError(f"Unsupported MoE rate {rate}; expected one of {ALL_MOE_RATES}")
    if n_rows % 32 != 0 or k_cols % 128 != 0:
        raise ValueError(f"MoE shape {(e, n_rows, k_cols)} must satisfy N%32==0 and K%128==0")
    b_word = CODEC_SPECS[rate].bits_per_pair
    b_k = min(k_cols & -k_cols, 4096)
    w_bytes = 256 * b_word * e * (n_rows // 32) * (k_cols // 128)
    row_inv_bytes = 4 * e * n_rows
    sign_bytes = 8 * b_k
    return w_bytes + row_inv_bytes + sign_bytes + 48


def _read_safetensors_header(path: str) -> Dict[str, dict]:
    with open(path, "rb") as f:
        len_raw = f.read(8)
        if len(len_raw) != 8:
            return {}
        header_len = struct.unpack("<Q", len_raw)[0]
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            return {}
        hdr = json.loads(f.read(header_len).decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__" and isinstance(v, dict)}


def scan_model_tensor_specs(model_dir: str) -> List[Tuple[str, Tuple[int, ...], str]]:
    """Read (tensor_name, shape, dtype) from all safetensors files in model_dir (mtime-cached)."""
    if not model_dir or not os.path.isdir(model_dir):
        return []
    try:
        dir_mtime = os.stat(model_dir).st_mtime
    except OSError:
        return []
    cached = _HEADER_CACHE.get(model_dir)
    if cached and cached[0] == dir_mtime:
        return cached[1]

    files = sorted(
        os.path.join(model_dir, name)
        for name in os.listdir(model_dir)
        if name.endswith(".safetensors")
    )
    specs: List[Tuple[str, Tuple[int, ...], str]] = []
    for path in files:
        try:
            hdr = _read_safetensors_header(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        for name, meta in hdr.items():
            shape = tuple(int(d) for d in meta.get("shape", ()))
            dtype = str(meta.get("dtype", "BF16"))
            specs.append((name, shape, dtype))
    _HEADER_CACHE[model_dir] = (dir_mtime, specs)
    return specs


def classify_tensor_role(
    name: str,
    shape: Tuple[int, ...],
    min_dim: int = 128,
    allow_moe: bool = True,
) -> str:
    """Classify a safetensors entry into its exact architectural role."""
    if _VISION_RE.search(name):
        return "vision"
    if _EMBED_RE.search(name):
        return "cpu_table" if _CPU_TABLE_RE.search(name) else "embedding"
    if len(shape) == 3 and allow_moe and "experts" in name and (shape[1] % 32 == 0) and (shape[2] % 128 == 0):
        return "moe_3d"
    if len(shape) == 2 and name.endswith(".weight"):
        if _ROUTER_RE.search(name) and shape[0] <= 512:
            return "router"
        if min(shape[0], shape[1]) >= min_dim:
            return "dense_linear"
    return "norm_other"


def _fusion_group_key(name: str) -> str:
    """Group sibling projections that share an input activation for vertical CUDA fusion."""
    for suf in (
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.gate_proj.weight",
    ):
        if name.endswith(suf):
            return name[: -len(suf)] + ".self_attn.__qkvg__"
    for suf in (".mlp.gate_proj.weight", ".mlp.up_proj.weight"):
        if name.endswith(suf):
            return name[: -len(suf)] + ".mlp.__gu__"
    return name


def read_moe_config(model_dir: str) -> Tuple[int, int]:
    """Read (num_experts, num_experts_per_tok) from config.json (0, 0 if dense or missing)."""
    cfg_path = os.path.join(model_dir, "config.json") if model_dir else ""
    if not cfg_path or not os.path.isfile(cfg_path):
        return 0, 0
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return 0, 0
    sub = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    e_exp = int(
        sub.get("num_experts")
        or sub.get("n_routed_experts")
        or sub.get("num_routed_experts")
        or sub.get("num_local_experts")
        or sub.get("n_experts")
        or sub.get("moe_num_experts")
        or cfg.get("num_experts")
        or 0
    )
    k_act = int(
        sub.get("num_experts_per_tok")
        or sub.get("num_experts_per_token")
        or sub.get("num_selected_experts")
        or sub.get("router_topk")
        or sub.get("top_k")
        or cfg.get("num_experts_per_tok")
        or 0
    )
    return e_exp, k_act


def kkt_moe_dense_rate_gap(num_experts: int, num_experts_per_tok: int) -> float:
    """Exact KKT gap from Water/Allocation/EnergyDensity.lean (moe_dense_rate_gap):
    r*_dense - r*_moe = 0.5 * log2(E_exp / k_act) at equal active block energy and code factor.
    """
    if num_experts <= 0 or num_experts_per_tok <= 0 or num_experts <= num_experts_per_tok:
        return 0.0
    return 0.5 * math.log2(float(num_experts) / float(num_experts_per_tok))


def recommend_trellis_rates(num_experts: int, num_experts_per_tok: int) -> Tuple[float, float, float]:
    """Return (recommended_dense_rate, recommended_moe_rate, kkt_gap_bpw) projected onto supported rates."""
    moe_rate = SUPPORTED_MOE_RATES[0]
    gap = kkt_moe_dense_rate_gap(num_experts, num_experts_per_tok)
    target_dense = moe_rate + gap
    dense_rate = min(SUPPORTED_DENSE_RATES, key=lambda r: (abs(r - target_dense), -r))
    return dense_rate, moe_rate, round(gap, 4)


def is_speculative_drafter(model_dir: str, specs: Optional[List[Tuple[str, Tuple[int, ...], str]]] = None) -> bool:
    """Detect any speculative drafter (DFlash-2, EAGLE, Medusa, MTP) structurally from config.json + headers."""
    cfg_path = os.path.join(model_dir, "config.json") if model_dir else ""
    if cfg_path and os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except (OSError, ValueError, json.JSONDecodeError):
            cfg = {}
        if any(
            k in cfg
            for k in (
                "dflash_config",
                "target_layer_ids",
                "draft_vocab_size",
                "eagle_config",
                "medusa_num_heads",
                "num_nextn_predict_layers",
            )
        ):
            return True
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        if any(k in tc for k in ("dflash_config", "target_layer_ids", "draft_vocab_size", "eagle_config")):
            return True
        mt = str(cfg.get("model_type", tc.get("model_type", ""))).lower()
        archs = " ".join(str(a) for a in (cfg.get("architectures") or [])).lower()
        hay = f"{mt} {archs}"
        if any(tok in hay for tok in ("dflash", "draft", "eagle", "medusa")):
            return True

    if specs is None and model_dir:
        specs = scan_model_tensor_specs(model_dir)
    if specs:
        names = [s[0].lower() for s in specs]
        has_embed = any("embed_tokens" in n or ".wte." in n or "word_embeddings" in n for n in names)
        has_lm_head = any("lm_head" in n for n in names)
        has_draft_proj = any(
            k in n for n in names for k in ("dflash", "medusa_head", "target_proj", "hidden_norm", "enorm", "hnorm", ".fc.weight")
        )
        if has_draft_proj and (not has_embed or not has_lm_head):
            return True
    return False


def solve_water_allocation(
    model_dir: str,
    target_gib: Optional[float] = None,
    dense_rate_override: Optional[float] = None,
    moe_rate: Optional[float] = None,
    min_dim: int = 128,
    has_col_scale: bool = False,
    sensitivities: Optional[Dict[str, float]] = None,
    fuse_groups: bool = True,
) -> Dict[str, object]:
    """Solve Everett's one-multiplier Lagrangian allocation jointly over Dense & 3D MoE operating points.

    Implements `Water/Allocation/Lagrangian.lean` (`lagrangian_choice_optimal` +
    `lagrangian_rate_antitone`) with `Water/Allocation/EnergyDensity.lean` zero-dataset
    structural energy density (`E_g = 1` per architectural sub-block -> `alpha_g = c(r) / N_g`,
    automatically recovering `moe_dense_rate_gap = 0.5 * log2(E_exp / k_act)` and
    `swiglu_down_vs_gateup_rate_gap = +0.5 bpw`) or measured Fisher sensitivities when provided.

    When `moe_rate` is None (default in continuous `target_gib` mode), 3D MoE tensors join the
    same single-multiplier `mu` optimization over `SUPPORTED_MOE_RATES` (`2.0..4.0` bpw).
    When `moe_rate` is explicitly set (e.g. uniform pack), MoE tensors are pinned to that rate.
    """
    specs = scan_model_tensor_specs(model_dir)
    if not specs:
        return {"available": False, "reason": "No readable safetensors headers found"}

    dense_tensors: List[Tuple[str, int, int, int]] = []  # (name, N, K, numel)
    moe_tensors: List[Tuple[str, int, int, int, int]] = []  # (name, E, N, K, numel)
    embed_bytes = 0
    embed_params = 0
    cpu_table_bytes = 0
    vision_bytes = 0
    router_bytes = 0
    router_params = 0
    norm_bytes = 0
    norm_params = 0
    source_bytes = 0
    n_pass = 0

    for name, shape, dtype in specs:
        numel = math.prod(shape) if shape else 1
        dt_b = _DTYPE_BYTES.get(dtype, 2)
        src_b = numel * dt_b
        source_bytes += src_b

        role = classify_tensor_role(name, shape, min_dim=min_dim, allow_moe=True)
        if role == "moe_3d":
            moe_tensors.append((name, shape[0], shape[1], shape[2], numel))
        elif role == "dense_linear":
            dense_tensors.append((name, shape[0], shape[1], numel))
        elif role == "embedding":
            embed_bytes += src_b
            embed_params += numel
            n_pass += 1
        elif role == "cpu_table":
            cpu_table_bytes += src_b
            n_pass += 1
        elif role == "vision":
            vision_bytes += src_b
            n_pass += 1
        elif role == "router":
            router_bytes += src_b
            router_params += numel
            n_pass += 1
        else:
            norm_bytes += src_b
            norm_params += numel
            n_pass += 1

    # Active GPU fixed bytes (non-quantized): embeddings + routers + norms
    # Disk fixed bytes additionally include on-demand vision weights and CPU-streamed PLE tables
    fixed_nonquant_gpu = embed_bytes + router_bytes + norm_bytes
    fixed_nonquant_disk = fixed_nonquant_gpu + vision_bytes + cpu_table_bytes

    # Group dense tensors into atomic fusion units so vertical CUDA fusion is never broken
    groups_map: Dict[str, List[Tuple[str, int, int, int]]] = defaultdict(list)
    for item in dense_tensors:
        gk = _fusion_group_key(item[0]) if fuse_groups else item[0]
        groups_map[gk].append(item)

    # Build unified Everett optimization units: (kind, key, items, numel, energy, rates, b_by_r)
    # kind in {"dense", "moe"}
    sens = sensitivities or {}
    units: List[Tuple[str, str, object, int, float, Tuple[float, ...], Dict[float, int]]] = []
    min_opt_bytes = 0
    max_opt_bytes = 0
    total_dense_params = 0
    total_moe_params = 0

    for gk, items in groups_map.items():
        g_numel = sum(x[3] for x in items)
        total_dense_params += g_numel
        if sens:
            g_energy = sum(max(1e-12, float(sens.get(x[0], 1.0))) * x[3] for x in items)
        else:
            g_energy = 1.0
        b_by_r = {
            r: sum(exact_2d_tensor_bytes(x[1], x[2], r, has_col_scale=has_col_scale) for x in items)
            for r in SUPPORTED_DENSE_RATES
        }
        min_opt_bytes += b_by_r[SUPPORTED_DENSE_RATES[0]]
        max_opt_bytes += b_by_r[SUPPORTED_DENSE_RATES[-1]]
        units.append(("dense", gk, items, g_numel, g_energy, SUPPORTED_DENSE_RATES, b_by_r))

    pinned_moe_rate = (
        min(SUPPORTED_MOE_RATES, key=lambda r: abs(r - float(moe_rate)))
        if moe_rate is not None
        else None
    )
    for name, e_dim, n_rows, k_cols, numel in moe_tensors:
        total_moe_params += numel
        g_energy = max(1e-12, float(sens.get(name, 1.0))) * numel if sens else 1.0
        m_rates = (pinned_moe_rate,) if pinned_moe_rate is not None else SUPPORTED_MOE_RATES
        b_by_r = {r: exact_moe_3d_tensor_bytes(e_dim, n_rows, k_cols, rate=r) for r in m_rates}
        min_opt_bytes += b_by_r[m_rates[0]]
        max_opt_bytes += b_by_r[m_rates[-1]]
        units.append(("moe", name, (name, e_dim, n_rows, k_cols, numel), numel, g_energy, m_rates, b_by_r))

    min_gpu_bytes = fixed_nonquant_gpu + min_opt_bytes
    max_gpu_bytes = fixed_nonquant_gpu + max_opt_bytes
    min_disk_bytes = fixed_nonquant_disk + min_opt_bytes
    max_disk_bytes = fixed_nonquant_disk + max_opt_bytes

    # Choose operating point per unit
    chosen_unit_rate: Dict[str, float] = {}
    if dense_rate_override is not None:
        r_fixed = min(SUPPORTED_DENSE_RATES, key=lambda r: abs(r - float(dense_rate_override)))
        r_moe_fixed = pinned_moe_rate if pinned_moe_rate is not None else min(SUPPORTED_MOE_RATES, key=lambda r: abs(r - 3.0))
        for kind, key, _items, _gn, _ge, _rs, _br in units:
            chosen_unit_rate[key] = r_fixed if kind == "dense" else r_moe_fixed
    else:
        if target_gib is None:
            # Default balanced point: 3.0 bpw MoE + ~3.5-4.0 bpw dense (~45% of full range)
            target_opt_bytes = int(min_opt_bytes + 0.45 * (max_opt_bytes - min_opt_bytes))
        else:
            target_gpu_bytes = int(round(float(target_gib) * _GIB))
            target_opt_bytes = max(min_opt_bytes, min(max_opt_bytes, target_gpu_bytes - fixed_nonquant_gpu))

        if target_opt_bytes <= min_opt_bytes:
            for _kind, key, _items, _gn, _ge, rs, _br in units:
                chosen_unit_rate[key] = rs[0]
        elif target_opt_bytes >= max_opt_bytes:
            for _kind, key, _items, _gn, _ge, rs, _br in units:
                chosen_unit_rate[key] = rs[-1]
        else:
            # Joint bisection on log(mu) across Dense + MoE (Water/Allocation/Lagrangian.lean)
            def _eval_mu(mu: float) -> Tuple[int, Dict[str, float]]:
                tot_b = 0
                picks: Dict[str, float] = {}
                for _kind, key, _items, _gn, g_energy, rs, b_by_r in units:
                    best_r = rs[0]
                    best_obj = g_energy * RATE_MSE[best_r] + mu * b_by_r[best_r]
                    for r in rs[1:]:
                        obj = g_energy * RATE_MSE[r] + mu * b_by_r[r]
                        if obj < best_obj:
                            best_obj = obj
                            best_r = r
                    picks[key] = best_r
                    tot_b += b_by_r[best_r]
                return tot_b, picks

            lo = 1e-18
            hi = 1e-18
            while _eval_mu(hi)[0] > target_opt_bytes and hi < 1e6:
                hi *= 10.0
            while _eval_mu(lo)[0] < target_opt_bytes and lo > 1e-30:
                lo *= 0.1

            best_picks: Dict[str, float] = {}
            best_b = min_opt_bytes
            log_lo = math.log(lo)
            log_hi = math.log(hi)
            for _ in range(56):
                mid = math.exp(0.5 * (log_lo + log_hi))
                b_mid, picks_mid = _eval_mu(mid)
                if b_mid <= target_opt_bytes:
                    best_b = b_mid
                    best_picks = picks_mid
                    log_hi = math.log(mid)
                else:
                    log_lo = math.log(mid)

            if not best_picks:
                best_b, best_picks = _eval_mu(math.exp(log_hi))

            # Greedy marginal fill for any residual bytes on the discrete convex hull boundary
            cur_b = best_b
            chosen_unit_rate = dict(best_picks)
            upgrades: List[Tuple[float, str, float, float, int]] = []
            for _kind, key, _items, _gn, g_energy, rs, b_by_r in units:
                r_cur = chosen_unit_rate[key]
                idx = rs.index(r_cur)
                if idx + 1 < len(rs):
                    r_nxt = rs[idx + 1]
                    db = b_by_r[r_nxt] - b_by_r[r_cur]
                    dd = g_energy * (RATE_MSE[r_cur] - RATE_MSE[r_nxt])
                    if db > 0:
                        upgrades.append((dd / db, key, r_cur, r_nxt, db))
            upgrades.sort(key=lambda x: -x[0])
            for _slope, key, r_cur, r_nxt, db in upgrades:
                if cur_b + db <= target_opt_bytes and chosen_unit_rate[key] == r_cur:
                    chosen_unit_rate[key] = r_nxt
                    cur_b += db

    # Assemble per-tensor maps, histograms, exact bytes
    rate_map: Dict[str, float] = {}
    moe_rate_map: Dict[str, float] = {}
    rate_counts: Dict[float, int] = {r: 0 for r in SUPPORTED_DENSE_RATES}
    rate_bytes: Dict[float, int] = {r: 0 for r in SUPPORTED_DENSE_RATES}
    rate_params: Dict[float, int] = {r: 0 for r in SUPPORTED_DENSE_RATES}
    moe_rate_counts: Dict[float, int] = {r: 0 for r in SUPPORTED_MOE_RATES}
    moe_rate_bytes: Dict[float, int] = {r: 0 for r in SUPPORTED_MOE_RATES}
    moe_rate_params: Dict[float, int] = {r: 0 for r in SUPPORTED_MOE_RATES}
    dense_bytes = 0
    moe_bytes = 0
    total_dist = 0.0

    for kind, key, items, g_numel, g_energy, _rs, b_by_r in units:
        r = chosen_unit_rate[key]
        total_dist += g_energy * RATE_MSE[r]
        if kind == "dense":
            dense_bytes += b_by_r[r]
            rate_bytes[r] += b_by_r[r]
            rate_params[r] += g_numel
            for name, _nr, _kc, _nu in items:  # type: ignore[union-attr]
                rate_map[name] = r
                rate_counts[r] += 1
        else:
            moe_bytes += b_by_r[r]
            moe_rate_bytes[r] += b_by_r[r]
            moe_rate_params[r] += g_numel
            moe_rate_map[key] = r
            moe_rate_counts[r] += 1

    avg_dense_bpw = (
        sum(r * rate_params[r] for r in SUPPORTED_DENSE_RATES) / total_dense_params
        if total_dense_params > 0
        else 0.0
    )
    avg_moe_bpw = (
        sum(r * moe_rate_params[r] for r in SUPPORTED_MOE_RATES) / total_moe_params
        if total_moe_params > 0
        else 0.0
    )
    total_quant_params = total_dense_params + total_moe_params
    avg_quant_bpw = (
        (
            sum(r * rate_params[r] for r in SUPPORTED_DENSE_RATES)
            + sum(r * moe_rate_params[r] for r in SUPPORTED_MOE_RATES)
        )
        / total_quant_params
        if total_quant_params > 0
        else 0.0
    )

    # Exact Rate-Distortion & Everett Heterogeneous Gain laws (OperatingPoints.lean & EnergyDensity.lean)
    total_energy = sum(u[4] for u in units)
    weighted_mse = (total_dist / total_energy) if total_energy > 0.0 else 0.0
    weight_snr_db = (-10.0 * math.log10(weighted_mse)) if weighted_mse > 1e-12 else 60.0

    # Shannon gap measured strictly across quantized (<16.0b) units so BF16 passthrough doesn't distort 4^(-R)
    q_dist = 0.0
    q_energy = 0.0
    q_rate_num = 0.0
    q_params = 0
    for _kind, key, _items, g_numel, g_energy, _rs, _br in units:
        r = chosen_unit_rate[key]
        if r < 16.0:
            q_dist += g_energy * RATE_MSE[r]
            q_energy += g_energy
            q_rate_num += r * g_numel
            q_params += g_numel
    if q_energy > 0.0 and q_params > 0:
        q_mse = q_dist / q_energy
        q_avg_r = q_rate_num / q_params
        shannon_floor = 4.0 ** (-q_avg_r)
        shannon_gap_db = (
            max(0.0, 10.0 * math.log10(q_mse / shannon_floor))
            if (q_mse > 1e-12 and shannon_floor > 1e-12)
            else 0.0
        )
    else:
        shannon_gap_db = 0.0

    # Compare against uniform rate allocation at the exact same avg_quant_bpw (heterogeneous_strictly_beats_uniform)
    def _interp_mse(r_val: float) -> float:
        rs_all = SUPPORTED_DENSE_RATES
        if r_val <= rs_all[0]:
            return RATE_MSE[rs_all[0]]
        if r_val >= rs_all[-1]:
            return RATE_MSE[rs_all[-1]]
        for r0, r1 in zip(rs_all, rs_all[1:]):
            if r0 <= r_val <= r1:
                t = (r_val - r0) / max(1e-9, r1 - r0)
                m0, m1 = RATE_MSE[r0], RATE_MSE[r1]
                if m0 > 0 and m1 > 0:
                    return math.exp((1.0 - t) * math.log(m0) + t * math.log(m1))
                return (1.0 - t) * m0 + t * m1
        return RATE_MSE[rs_all[0]]

    uniform_mse = _interp_mse(avg_quant_bpw)
    uniform_snr_db = (-10.0 * math.log10(uniform_mse)) if uniform_mse > 1e-12 else 60.0
    uniform_mse_gain_pct = (
        max(0.0, (1.0 - weighted_mse / uniform_mse) * 100.0)
        if (uniform_mse > 1e-12 and weighted_mse >= 0.0)
        else 0.0
    )
    e_exp_cfg, k_act_cfg = read_moe_config(model_dir)
    kkt_moe_gap_bpw = kkt_moe_dense_rate_gap(e_exp_cfg, k_act_cfg)
    kl_pred = (0.5 * total_dist) if sens else None

    gpu_weights_bytes = fixed_nonquant_gpu + dense_bytes + moe_bytes
    disk_total_bytes = fixed_nonquant_disk + dense_bytes + moe_bytes
    other_gpu_bytes = router_bytes + norm_bytes
    gpu_total_params = total_dense_params + total_moe_params + embed_params + router_params + norm_params
    eff_gpu_bpw = (gpu_weights_bytes * 8.0 / gpu_total_params) if gpu_total_params > 0 else avg_quant_bpw
    min_eff_bpw = (min_gpu_bytes * 8.0 / gpu_total_params) if gpu_total_params > 0 else 0.0
    max_eff_bpw = (max_gpu_bytes * 8.0 / gpu_total_params) if gpu_total_params > 0 else 0.0

    return {
        "available": True,
        "is_drafter": is_speculative_drafter(model_dir, specs),
        "rate_map": rate_map,
        "moe_rate_map": moe_rate_map,
        "rate_counts": {f"{r:.1f}": rate_counts[r] for r in SUPPORTED_DENSE_RATES},
        "rate_gib": {f"{r:.1f}": round(rate_bytes[r] / _GIB, 4) for r in SUPPORTED_DENSE_RATES},
        "moe_rate_counts": {f"{r:.1f}": moe_rate_counts[r] for r in SUPPORTED_MOE_RATES},
        "moe_rate_gib": {f"{r:.1f}": round(moe_rate_bytes[r] / _GIB, 4) for r in SUPPORTED_MOE_RATES},
        "avg_dense_bpw": round(avg_dense_bpw, 3),
        "avg_moe_bpw": round(avg_moe_bpw, 3),
        "avg_quant_bpw": round(avg_quant_bpw, 3),
        "avg_bpw": round(eff_gpu_bpw, 3),
        "min_avg_bpw": round(min_eff_bpw, 3),
        "max_avg_bpw": round(max_eff_bpw, 3),
        "weighted_mse": round(weighted_mse, 6),
        "weight_snr_db": round(weight_snr_db, 2),
        "uniform_snr_db": round(uniform_snr_db, 2),
        "shannon_gap_db": round(shannon_gap_db, 2),
        "uniform_mse_gain_pct": round(uniform_mse_gain_pct, 1),
        "kkt_moe_gap_bpw": round(kkt_moe_gap_bpw, 2),
        "fisher_calibrated": bool(sens),
        "kl_pred": round(kl_pred, 5) if kl_pred is not None else None,
        "dense_bytes": dense_bytes,
        "moe_bytes": moe_bytes,
        "embed_bytes": embed_bytes,
        "cpu_table_bytes": cpu_table_bytes,
        "vision_bytes": vision_bytes,
        "router_bytes": router_bytes,
        "norm_bytes": norm_bytes,
        "other_gpu_bytes": other_gpu_bytes,
        "passthrough_bytes": embed_bytes + cpu_table_bytes + vision_bytes + router_bytes + norm_bytes,
        "gpu_weights_bytes": gpu_weights_bytes,
        "total_bytes": disk_total_bytes,
        "source_bytes": source_bytes,
        "gpu_weights_gib": round(gpu_weights_bytes / _GIB, 4),
        "total_gib": round(disk_total_bytes / _GIB, 4),
        "dense_gib": round(dense_bytes / _GIB, 4),
        "moe_gib": round(moe_bytes / _GIB, 4),
        "embed_gib": round(embed_bytes / _GIB, 4),
        "other_gpu_gib": round(other_gpu_bytes / _GIB, 4),
        "cpu_table_gib": round(cpu_table_bytes / _GIB, 4),
        "vision_gib": round(vision_bytes / _GIB, 4),
        "passthrough_gib": round((embed_bytes + cpu_table_bytes + vision_bytes + router_bytes + norm_bytes) / _GIB, 4),
        "source_gib": round(source_bytes / _GIB, 4),
        "min_gpu_gib": round(min_gpu_bytes / _GIB, 4),
        "max_gpu_gib": round(max_gpu_bytes / _GIB, 4),
        "min_disk_gib": round(min_disk_bytes / _GIB, 4),
        "max_disk_gib": round(max_disk_bytes / _GIB, 4),
        "dense_params": total_dense_params,
        "moe_params": total_moe_params,
        "gpu_total_params": gpu_total_params,
        "n_dense": len(dense_tensors),
        "n_moe": len(moe_tensors),
        "n_passthrough": n_pass,
        "supported_dense_rates": list(SUPPORTED_DENSE_RATES),
        "supported_moe_rates": list(SUPPORTED_MOE_RATES),
    }


def exact_model_pack_bytes(
    model_dir: str,
    dense_rate: float,
    moe_rate: float | None = 3.0,
    min_dim: int = 128,
    has_col_scale: bool = False,
) -> Dict[str, object]:
    """Compute exact Trellis2D packed payload bytes at a fixed uniform dense_rate."""
    return solve_water_allocation(
        model_dir,
        target_gib=None,
        dense_rate_override=dense_rate,
        moe_rate=moe_rate,
        min_dim=min_dim,
        has_col_scale=has_col_scale,
    )

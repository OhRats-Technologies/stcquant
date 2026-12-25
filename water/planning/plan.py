"""One-multiplier allocation planner (`lean/Water/Allocation/Lagrangian.lean`).

Each unit u (a tensor, one expert's tensor, or the Engram table) has a measured
per-weight sensitivity w_u (`benchmarks/qwen4_fisher_probe.py`) and
three kinds of operating points: zero (prune), lossless (measured rate of its class)
and lossy global-step ECTCQ. For a multiplier mu every unit takes the point that
minimizes w_u * squared_error + mu * bits (`lagrangian_choice_optimal`); total bits
fall as mu grows (`lagrangian_rate_antitone`), so bisection on log mu meets a byte
budget.

When a `ProbitFlipModel` is supplied, `solve_probit_mm` runs Majorize-Minimize
tangent steps (`probit_mm_step_descends`) on the coupled smooth + Probit-Margin
route-flip objective:
  L(D) = sum_u w_u D_u + alpha * sum_L w_routed_L * mean_t Phi(-m_L(t) / sqrt(S_L(D)))
where S_L(D) = s0_L + sum_c G_{c,L} D_c.
"""
from dataclasses import dataclass
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import ndtr

from water.codecs.ectcq import ectcq_predict_rd

CHOICES = ("zero", "lossless", "lossy")


@dataclass
class Units:
    names: np.ndarray        # (U,)
    kinds: np.ndarray        # (U,) "trunk.L", "head", "head_dense", "expert.L.e", "engram"
    numel: np.ndarray        # (U,) weights
    mean_sq: np.ndarray      # (U,) mean squared weight
    quantiles: np.ndarray    # (U, Q) normalized row-energy quantiles
    w: np.ndarray            # (U,) per-weight sensitivity
    lossless_bpw: np.ndarray  # (U,) measured lossless rate of the unit's class


@dataclass
class ProbitFlipModel:
    classes: List[str]          # (C,)
    G_cls: np.ndarray           # (C, L) margin^2 Jacobian per unit squared weight error
    margin32: np.ndarray        # (L, T) FP32 router margins
    s0: np.ndarray              # (L,) BF16 floor margin^2
    p_floor: np.ndarray         # (L,) mean flip prob at s0
    rt_w_clean: np.ndarray      # (L,) floor-subtracted routed Fisher KL per layer
    alpha: float                # single universal flip-to-KL constant
    unit_cls: np.ndarray        # (U,) index into classes, or -1 if unmapped
    expert_share: np.ndarray    # (U,) within-layer expert sensitivity share (1.0 for non-experts)


def unit_class_name(name: str, kind: str) -> str:
    if kind.startswith("expert."):
        _, L, _ = kind.split(".")
        return f"routed.{L}"
    if kind == "engram":
        return "engram"
    if kind == "head":
        return "embed" if name == "model.embed_tokens.weight" else "lm_head"
    return kind


def subtract_frozen_floor(units: Units, frozen_json: str, control_frozen_json: str) -> Units:
    """Return a copy of `units` with the BF16 zero-noise rounding floor subtracted per class."""
    fr = json.load(open(frozen_json))["units"]
    ctrl = json.load(open(control_frozen_json))["units"]
    scale_cls = {
        c: max(0.0, d["kl"] - ctrl[c]["kl"]) / max(d["kl"], 1e-30)
        for c, d in fr.items()
        if c in ctrl
    }
    w_clean = units.w.copy()
    for i, (n, k) in enumerate(zip(units.names, units.kinds)):
        c = unit_class_name(str(n), str(k))
        if c in scale_cls:
            w_clean[i] *= scale_cls[c]
    return Units(
        names=units.names, kinds=units.kinds, numel=units.numel,
        mean_sq=units.mean_sq, quantiles=units.quantiles,
        w=w_clean, lossless_bpw=units.lossless_bpw,
    )


def _p_flip(S_vec: np.ndarray, margin32: np.ndarray) -> np.ndarray:
    sig = np.sqrt(np.maximum(S_vec, 1e-20))[:, None]
    return ndtr(-margin32 / sig).mean(axis=1)


def _d_p_flip_dS(S_vec: np.ndarray, margin32: np.ndarray) -> np.ndarray:
    S = np.maximum(S_vec, 1e-20)[:, None]
    return (
        margin32
        / (2.0 * math.sqrt(2.0 * math.pi) * S * np.sqrt(S))
        * np.exp(-margin32 * margin32 / (2.0 * S))
    ).mean(axis=1)


def load_probit_flip_model(
    units_raw: Units,
    frozen_json: str,
    control_frozen_json: str,
    free_json: str,
    control_free_jsons: List[str],
    route_flip_npz: str,
) -> ProbitFlipModel:
    """Build the 1-parameter Probit-Margin flip model from saved probe artifacts."""
    fr = json.load(open(frozen_json))
    ctrl_fr = json.load(open(control_frozen_json))
    free = json.load(open(free_json))
    cfs = [json.load(open(p)) for p in control_free_jsons]
    fm = np.load(route_flip_npz)

    classes = [str(c) for c in fm["classes"]]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    margin32 = fm["margin32"].astype(np.float64)
    s0 = fm["dm2_floor"].astype(np.float64)
    p_floor = _p_flip(s0, margin32)
    n_layers = margin32.shape[0]

    rt_w_clean = np.array(
        [max(0.0, fr["units"][f"routed.{L}"]["kl"] - ctrl_fr["units"][f"routed.{L}"]["kl"])
         for L in range(n_layers)],
        dtype=np.float64,
    )
    dp_probe = np.array([_p_flip(fm["dm2_probe"][i], margin32) - p_floor for i in range(len(classes))])
    excess = np.array([
        free["units"][c]["kl"] - float(np.mean([cf["units"][c]["kl"] for cf in cfs]))
        for c in classes
    ])
    fr_kl_clean = np.array([
        max(0.0, fr["units"][c]["kl"] - ctrl_fr["units"][c]["kl"])
        for c in classes
    ])
    pred_raw = dp_probe @ rt_w_clean
    y = excess - fr_kl_clean
    alpha = float((pred_raw @ y) / max(float(pred_raw @ pred_raw), 1e-30))

    G_cls = np.maximum(fm["G"].astype(np.float64), 0.0)
    if "engram" in cls_to_idx:
        eng_idx = cls_to_idx["engram"]
        eng_full_e = fr["units"]["engram"]["numel"] * fr["units"]["engram"]["mean_sq"]
        # Convert G["engram"] from active-row injected energy to full-table error energy
        # using the exact probe eps recorded in `inj` vs `fr["units"]["engram"]`.
        # In benchmarks/qwen4_route_flip.py, eps = inj["trunk.0"] / (numel_t0 * mean_sq_t0).
        t0_idx = cls_to_idx["trunk.0"]
        eps_fm = float(fm["inj"][t0_idx]) / (fr["units"]["trunk.0"]["numel"] * fr["units"]["trunk.0"]["mean_sq"])
        eng_active_frac = float(fm["inj"][eng_idx]) / (eps_fm * eng_full_e)
        G_cls[eng_idx] *= eng_active_frac

    unit_cls = np.full(len(units_raw.names), -1, dtype=np.int32)
    for i, (n, k) in enumerate(zip(units_raw.names, units_raw.kinds)):
        c = unit_class_name(str(n), str(k))
        if c in cls_to_idx:
            unit_cls[i] = cls_to_idx[c]

    expert_share = np.ones(len(units_raw.names), dtype=np.float64)
    for L in range(n_layers):
        mL = np.array([str(k).startswith(f"expert.{L}.") for k in units_raw.kinds])
        w_mean = float(units_raw.w[mL].mean()) if mL.any() else 0.0
        if w_mean > 0.0:
            expert_share[mL] = units_raw.w[mL] / w_mean

    return ProbitFlipModel(
        classes=classes, G_cls=G_cls, margin32=margin32, s0=s0, p_floor=p_floor,
        rt_w_clean=rt_w_clean, alpha=alpha, unit_cls=unit_cls, expert_share=expert_share,
    )


def probit_loss(model: ProbitFlipModel, units: Units, err_u: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    """Return `(total_loss, smooth_loss, flip_loss, S_L)` for unit squared errors `err_u`."""
    D_c = np.zeros(len(model.classes), dtype=np.float64)
    valid = model.unit_cls >= 0
    np.add.at(D_c, model.unit_cls[valid], model.expert_share[valid] * err_u[valid])
    S_L = model.s0 + D_c @ model.G_cls
    smooth = float((units.w * err_u).sum())
    flip = model.alpha * float((model.rt_w_clean * (_p_flip(S_L, model.margin32) - model.p_floor)).sum())
    return smooth + flip, smooth, flip, S_L


def probit_effective_weights(model: ProbitFlipModel, units: Units, err_u: np.ndarray) -> np.ndarray:
    """Exact Fréchet derivative w_eff(D) of `probit_loss` (`probit_mm_step_descends`)."""
    D_c = np.zeros(len(model.classes), dtype=np.float64)
    valid = model.unit_cls >= 0
    np.add.at(D_c, model.unit_cls[valid], model.expert_share[valid] * err_u[valid])
    S_L = model.s0 + D_c @ model.G_cls
    layer_slope = model.alpha * model.rt_w_clean * _d_p_flip_dS(S_L, model.margin32)
    w_flip_cls = model.G_cls @ layer_slope
    w_eff = units.w.copy()
    w_eff[valid] += model.expert_share[valid] * w_flip_cls[model.unit_cls[valid]]
    return w_eff


def evaluate(units: Units, mu: float) -> Dict[str, np.ndarray]:
    """Per-unit Lagrangian choice at multiplier `mu`, with predicted bits and error.

    Uses the zero-shrinkage distortion barrier `rho / (1 - rho)` (Water.Codec.DebiasedFisher)
    and solves the exact monotone fixed point `lam_mmse / (1 - rho(lam_mmse))^2 = lam_deb`,
    returning `w_eff = w / (1 - rho)^2`.
    """
    energy = units.numel * units.mean_sq
    v = np.maximum(units.quantiles, 1e-30)
    v_mean = v.mean(axis=1)
    with np.errstate(divide="ignore"):
        lam_u = np.where(units.w > 0, mu / (units.w * units.mean_sq), np.inf)

    finite = np.isfinite(lam_u) & (lam_u > 0)
    lam_mmse = np.where(finite, lam_u, np.inf)
    if np.any(finite):
        ld = lam_u[finite]
        vf = v[finite]
        vm = v_mean[finite]
        hi = np.log(ld)
        lo = hi - 12.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            lm = np.exp(mid)
            _, nmse_q = ectcq_predict_rd(lm[:, None] / vf)
            rho_f = np.clip((vf * nmse_q).mean(axis=1) / vm, 0.0, 1.0 - 1e-9)
            f_val = lm / ((1.0 - rho_f) ** 2)
            too_high = f_val > ld
            hi = np.where(too_high, mid, hi)
            lo = np.where(too_high, lo, mid)
        lam_mmse[finite] = np.exp(0.5 * (lo + hi))
    R_q, nmse_q = ectcq_predict_rd(lam_mmse[:, None] / v)
    R_q = np.where(np.isfinite(lam_mmse)[:, None], R_q, 0.0)
    nmse_q = np.where(np.isfinite(lam_mmse)[:, None], nmse_q, 1.0)
    rho = np.clip((v * nmse_q).mean(axis=1) / v_mean, 0.0, 1.0 - 1e-9)
    lossy_bits = R_q.mean(axis=1) * units.numel
    lossy_err = energy * (rho / (1.0 - rho))
    w_eff = units.w / ((1.0 - rho) ** 2)

    bits = np.stack([np.zeros_like(energy), units.lossless_bpw * units.numel, lossy_bits], axis=1)
    err = np.stack([energy, np.zeros_like(energy), lossy_err], axis=1)
    J = units.w[:, None] * err + mu * bits
    idx = J.argmin(axis=1)
    r = np.arange(len(idx))
    return {
        "choice": idx,
        "bits": bits[r, idx],
        "err": err[r, idx],
        "weighted_err": (units.w * err[r, idx]),
        "w_eff": w_eff,
    }


def solve(units: Units, budget_bytes: float, fixed_bytes: float, iters: int) -> Dict:
    """Bisect log mu so that predicted coded bytes + `fixed_bytes` meet `budget_bytes`.

    `iters` is the bisection depth (resolution of mu), a numerical choice of the caller."""
    target_bits = 8.0 * (budget_bytes - fixed_bytes)
    if target_bits <= 0:
        raise ValueError("budget below fixed bytes")
    all_lossless = float((units.lossless_bpw * units.numel).sum())
    if target_bits >= all_lossless:
        res = evaluate(units, 0.0)
        res["choice"][:] = 1
        res["bits"] = units.lossless_bpw * units.numel
        res["err"] = np.zeros_like(res["bits"])
        res["weighted_err"] = np.zeros_like(res["bits"])
        return {"mu": 0.0, "pred_bytes": fixed_bytes + all_lossless / 8.0, **res, "saturated": True}
    pos = units.w > 0
    x0 = float(np.log(np.median(units.w[pos] * units.mean_sq[pos])))
    bits = lambda x: evaluate(units, float(np.exp(x)))["bits"].sum()
    step, lo, hi = 1.0, x0, x0
    while bits(hi) > target_bits:
        hi += step; step *= 2.0
    step = 1.0
    while bits(lo) <= target_bits:
        lo -= step; step *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if evaluate(units, np.exp(mid))["bits"].sum() > target_bits:
            lo = mid
        else:
            hi = mid
    mu = float(np.exp(hi))
    res = evaluate(units, mu)
    return {"mu": mu, "pred_bytes": fixed_bytes + res["bits"].sum() / 8.0, **res, "saturated": False}


def solve_probit_mm(
    units_clean: Units,
    budget_bytes: float,
    fixed_bytes: float,
    iters: int,
    model: ProbitFlipModel,
    mm_iters: int,
) -> Dict:
    """Majorize-Minimize tangent solver for the coupled Probit-Margin objective.

    Starts from the smooth floor-subtracted Fisher solution, then runs `mm_iters`
    tangent linearization steps (`probit_mm_step_descends`). Returns the converged
    plan augmented with `w_eff`, `probit_loss`, `smooth_loss`, and `flip_loss`.
    """
    plan = solve(units_clean, budget_bytes, fixed_bytes, iters)
    w_eff = units_clean.w.copy()
    for _ in range(mm_iters):
        w_eff = probit_effective_weights(model, units_clean, plan["err"])
        u_eff = Units(
            names=units_clean.names, kinds=units_clean.kinds, numel=units_clean.numel,
            mean_sq=units_clean.mean_sq, quantiles=units_clean.quantiles,
            w=w_eff, lossless_bpw=units_clean.lossless_bpw,
        )
        plan = solve(u_eff, budget_bytes, fixed_bytes, iters)
    tot, sm, fl, _ = probit_loss(model, units_clean, plan["err"])
    plan["w_eff"] = w_eff
    plan["probit_loss"] = tot
    plan["smooth_loss"] = sm
    plan["flip_loss"] = fl
    return plan

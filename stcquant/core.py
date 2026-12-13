"""Compatibility re-export of `opq.conformal`."""
from .conformal import (
    apply_inverse_transform,
    apply_scale_invariant,
    apply_transform,
    center_keys_prefix,
    estimate_gamma_two_probe,
    fwht_power_of_two,
    make_rht_signs,
    solve_waterfilling_rates,
)

__all__ = [
    "apply_inverse_transform",
    "apply_scale_invariant",
    "apply_transform",
    "center_keys_prefix",
    "estimate_gamma_two_probe",
    "fwht_power_of_two",
    "make_rht_signs",
    "solve_waterfilling_rates",
]

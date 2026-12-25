"""The logit tolerance of the Metal decoder, shared by the parity benchmark and by fusion at load.

Both limits were fixed before the first end-to-end run: the mean KL must stay under 1% of the ~0.1 nat that
quantization itself costs the 4.0b pack, so runtime error cannot affect quality results.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import numpy as np

PARITY_KL = 1e-3
PARITY_REL_L2 = 2e-2


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z -= z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def compare_logits(pairs: Iterable[Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Any]:
    """Error of (reference, measured) logit rows. Relative L2 ignores the constant that softmax removes."""
    kl, rel, top1 = [], [], []
    for ref, got in pairs:
        p, q = log_softmax(ref), log_softmax(got)
        kl.append(float((np.exp(p) * (p - q)).sum()))
        c, d = ref.astype(np.float64), got.astype(np.float64)
        c, d = c - c.mean(), d - d.mean()
        rel.append(float(np.linalg.norm(d - c) / np.linalg.norm(c)))
        top1.append(int(got.argmax()) == int(ref.argmax()))
    ok = float(np.mean(kl)) <= PARITY_KL and float(np.mean(rel)) <= PARITY_REL_L2
    return {"tokens": len(kl), "mean_kl_nats": float(np.mean(kl)), "max_kl_nats": float(np.max(kl)),
            "mean_rel_l2": float(np.mean(rel)), "top1_agreement": float(np.mean(top1)),
            "tolerance_mean_kl_nats": PARITY_KL, "tolerance_mean_rel_l2": PARITY_REL_L2, "pass": ok}

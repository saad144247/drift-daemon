from __future__ import annotations

import numpy as np


def compute_psi(
    current_probs: np.ndarray,
    baseline_probs: np.ndarray,
    epsilon: float = 1.0e-6,
) -> float:
    """
    Compute Population Stability Index (PSI) between current and baseline distributions.

    PSI = sum((P_current - P_baseline) * ln(P_current / P_baseline))
    """
    p = np.asarray(current_probs, dtype=np.float64)
    q = np.asarray(baseline_probs, dtype=np.float64)

    if p.ndim != 1 or q.ndim != 1 or p.shape != q.shape or p.size == 0:
        raise ValueError("current_probs and baseline_probs must be non-empty 1D arrays of equal shape")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if np.any(np.isnan(p)) or np.any(np.isnan(q)):
        raise ValueError("current_probs and baseline_probs must not contain NaN values")

    p_adj = np.maximum(np.clip(p, 0.0, None), epsilon)
    q_adj = np.maximum(np.clip(q, 0.0, None), epsilon)

    p_norm = p_adj / float(np.sum(p_adj))
    q_norm = q_adj / float(np.sum(q_adj))

    psi_terms = (p_norm - q_norm) * np.log(p_norm / q_norm)
    psi_value = float(np.sum(psi_terms))
    return max(0.0, psi_value)
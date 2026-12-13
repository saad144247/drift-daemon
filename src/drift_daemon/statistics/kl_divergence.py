from __future__ import annotations

import numpy as np
from scipy.special import rel_entr


def compute_kl_divergence(
    current_probs: np.ndarray,
    baseline_probs: np.ndarray,
    epsilon: float = 1.0e-6,
) -> float:
    """
    Compute Kullback-Leibler divergence D_KL(P_current || P_baseline) in nats.

    Uses epsilon smoothing and probability re-normalization so zero-probability
    bins in either empirical or baseline histograms never cause division by zero
    or infinite divergence.
    """
    p = np.asarray(current_probs, dtype=np.float64)
    q = np.asarray(baseline_probs, dtype=np.float64)

    if p.ndim != 1 or q.ndim != 1 or p.shape != q.shape or p.size == 0:
        raise ValueError("current_probs and baseline_probs must be non-empty 1D arrays of equal shape")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if np.any(np.isnan(p)) or np.any(np.isnan(q)):
        raise ValueError("current_probs and baseline_probs must not contain NaN values")

    p_smoothed = np.clip(p, 0.0, None) + epsilon
    q_smoothed = np.clip(q, 0.0, None) + epsilon

    p_norm = p_smoothed / float(np.sum(p_smoothed))
    q_norm = q_smoothed / float(np.sum(q_smoothed))

    divergence_terms = rel_entr(p_norm, q_norm)
    kl_value = float(np.sum(divergence_terms))
    return max(0.0, kl_value)
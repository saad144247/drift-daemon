from __future__ import annotations

import numpy as np
from scipy.stats import entropy as scipy_entropy


def compute_shannon_entropy(
    probs: np.ndarray,
    epsilon: float = 1.0e-6,
) -> float:
    """
    Compute Shannon entropy H(X) = -sum(p_i * ln(p_i)) in nats.
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("probs must be a non-empty 1D array")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    if np.any(np.isnan(arr)):
        raise ValueError("probs must not contain NaN values")

    smoothed = np.clip(arr, 0.0, None) + epsilon
    normalized = smoothed / float(np.sum(smoothed))
    h_val = float(scipy_entropy(normalized, base=np.e))
    return max(0.0, h_val)


def compute_entropy_shift(
    current_probs: np.ndarray,
    baseline_probs: np.ndarray,
    epsilon: float = 1.0e-6,
) -> float:
    """
    Compute absolute Shannon entropy shift |H(P_current) - H(P_baseline)| in nats.
    """
    h_current = compute_shannon_entropy(current_probs, epsilon=epsilon)
    h_baseline = compute_shannon_entropy(baseline_probs, epsilon=epsilon)
    return abs(h_current - h_baseline)
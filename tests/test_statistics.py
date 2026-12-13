from __future__ import annotations

import numpy as np
import pytest

from drift_daemon.statistics.kl_divergence import compute_kl_divergence
from drift_daemon.statistics.psi import compute_psi
from drift_daemon.statistics.shannon_entropy import (
    compute_entropy_shift,
    compute_shannon_entropy,
)


def test_identical_distributions_have_near_zero_divergence_and_psi() -> None:
    probs = np.array([0.2, 0.3, 0.25, 0.15, 0.1], dtype=np.float64)
    kl = compute_kl_divergence(probs, probs, epsilon=1e-6)
    psi = compute_psi(probs, probs, epsilon=1e-6)
    shift = compute_entropy_shift(probs, probs, epsilon=1e-6)

    assert kl == pytest.approx(0.0, abs=1e-4)
    assert psi == pytest.approx(0.0, abs=1e-4)
    assert shift == pytest.approx(0.0, abs=1e-4)


def test_shifted_distribution_increases_kl_psi_and_entropy_shift() -> None:
    baseline = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float64)
    uniform_current = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    kl = compute_kl_divergence(uniform_current, baseline, epsilon=1e-6)
    psi = compute_psi(uniform_current, baseline, epsilon=1e-6)
    h_base = compute_shannon_entropy(baseline, epsilon=1e-6)
    h_curr = compute_shannon_entropy(uniform_current, epsilon=1e-6)
    shift = compute_entropy_shift(uniform_current, baseline, epsilon=1e-6)

    assert kl > 0.15
    assert psi > 0.20
    assert h_curr > h_base
    assert shift == pytest.approx(abs(h_curr - h_base), rel=1e-6)


def test_zero_bins_do_not_produce_nan_or_inf() -> None:
    baseline = np.array([0.8, 0.2, 0.0, 0.0], dtype=np.float64)
    current = np.array([0.0, 0.0, 0.7, 0.3], dtype=np.float64)

    kl = compute_kl_divergence(current, baseline, epsilon=1e-6)
    psi = compute_psi(current, baseline, epsilon=1e-6)
    shift = compute_entropy_shift(current, baseline, epsilon=1e-6)

    assert np.isfinite(kl)
    assert np.isfinite(psi)
    assert np.isfinite(shift)
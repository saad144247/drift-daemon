from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List

import numpy as np

from drift_daemon.config import FeatureBaselineConfig, WindowConfig


@dataclass
class FeatureWindowState:
    feature_name: str
    window_size: int
    bins: np.ndarray
    baseline_probs: np.ndarray
    samples: Deque[float] = field(default_factory=deque)
    total_seen: int = 0

    def __post_init__(self) -> None:
        self.samples = deque(self.samples, maxlen=self.window_size)

    def add_sample(self, value: float) -> None:
        self.samples.append(float(value))
        self.total_seen += 1

    def count(self) -> int:
        return len(self.samples)

    def current_distribution(self, epsilon: float = 1.0e-6) -> np.ndarray:
        if not self.samples:
            uniform = np.full(
                shape=self.baseline_probs.shape,
                fill_value=1.0 / float(self.baseline_probs.size),
                dtype=np.float64,
            )
            return uniform

        arr = np.asarray(self.samples, dtype=np.float64)
        finite_arr = arr[np.isfinite(arr)]
        if finite_arr.size == 0:
            return np.full(
                shape=self.baseline_probs.shape,
                fill_value=1.0 / float(self.baseline_probs.size),
                dtype=np.float64,
            )

        counts, _ = np.histogram(finite_arr, bins=self.bins)
        counts_float = counts.astype(np.float64)
        total = float(np.sum(counts_float))
        if total <= 0.0:
            probs = np.full(
                shape=self.baseline_probs.shape,
                fill_value=1.0 / float(self.baseline_probs.size),
                dtype=np.float64,
            )
        else:
            probs = counts_float / total

        smoothed = np.clip(probs, 0.0, None) + epsilon
        return smoothed / float(np.sum(smoothed))


class SlidingWindowTracker:
    """Thread/async-safe sliding-window distribution tracker for numeric model features."""

    def __init__(
        self,
        window_config: WindowConfig,
        baselines: Dict[str, FeatureBaselineConfig],
    ) -> None:
        self._config = window_config
        self._lock = asyncio.Lock()
        self._windows: Dict[str, FeatureWindowState] = {}

        for feature_name, baseline_cfg in baselines.items():
            bins_arr = np.asarray(baseline_cfg.bins, dtype=np.float64)
            probs_arr = baseline_cfg.normalized_probabilities()
            self._windows[feature_name] = FeatureWindowState(
                feature_name=feature_name,
                window_size=window_config.window_size,
                bins=bins_arr,
                baseline_probs=probs_arr,
            )

    def _ensure_feature_window(self, feature_name: str, sample_value: float) -> FeatureWindowState:
        existing = self._windows.get(feature_name)
        if existing is not None:
            return existing

        num_bins = self._config.num_bins
        center = float(sample_value) if np.isfinite(sample_value) else 0.0
        spread = max(abs(center) * 0.5, 1.0)
        bins = np.linspace(center - spread, center + spread, num_bins + 1, dtype=np.float64)
        uniform_probs = np.full(num_bins, 1.0 / float(num_bins), dtype=np.float64)

        created = FeatureWindowState(
            feature_name=feature_name,
            window_size=self._config.window_size,
            bins=bins,
            baseline_probs=uniform_probs,
        )
        self._windows[feature_name] = created
        return created

    async def ingest(self, features: Dict[str, float]) -> Dict[str, int]:
        async with self._lock:
            counts: Dict[str, int] = {}
            for name, val in features.items():
                window = self._ensure_feature_window(name, val)
                window.add_sample(val)
                counts[name] = window.count()
            return counts

    async def snapshot_distributions(
        self,
    ) -> Dict[str, tuple[int, np.ndarray, np.ndarray]]:
        async with self._lock:
            snap: Dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
            for name, win in self._windows.items():
                curr_probs = win.current_distribution(epsilon=self._config.epsilon)
                snap[name] = (win.count(), curr_probs.copy(), win.baseline_probs.copy())
            return snap

    async def reset(self) -> None:
        async with self._lock:
            for win in self._windows.values():
                win.samples.clear()
                win.total_seen = 0

    @property
    def min_samples(self) -> int:
        return self._config.min_samples

    @property
    def evaluation_interval_samples(self) -> int:
        return self._config.evaluation_interval_samples

    @property
    def epsilon(self) -> float:
        return self._config.epsilon

    @property
    def tracked_features(self) -> List[str]:
        return list(self._windows.keys())
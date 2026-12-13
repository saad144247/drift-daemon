from __future__ import annotations

import pytest

from drift_daemon.config import FeatureBaselineConfig, WindowConfig
from drift_daemon.window.sliding_window import SlidingWindowTracker


@pytest.mark.asyncio
async def test_sliding_window_enforces_max_size_and_computes_distribution() -> None:
    cfg = WindowConfig(window_size=10, min_samples=5, evaluation_interval_samples=2, num_bins=4)
    baselines = {
        "age": FeatureBaselineConfig(
            bins=[0.0, 25.0, 50.0, 75.0, 100.0],
            probabilities=[0.25, 0.25, 0.25, 0.25],
        )
    }
    tracker = SlidingWindowTracker(window_config=cfg, baselines=baselines)

    for i in range(15):
        await tracker.ingest({"age": 10.0 if i < 7 else 85.0})

    snap = await tracker.snapshot_distributions()
    count, curr_probs, base_probs = snap["age"]

    assert count == 10
    assert base_probs.shape == (4,)
    assert curr_probs[-1] > curr_probs[0]
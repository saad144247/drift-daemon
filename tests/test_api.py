from __future__ import annotations

from fastapi.testclient import TestClient

from drift_daemon.api import create_app
from drift_daemon.config import (
    CircuitBreakerConfig,
    DriftDaemonConfig,
    FeatureBaselineConfig,
    ServiceConfig,
    ThresholdConfig,
    WindowConfig,
)


def _build_test_config() -> DriftDaemonConfig:
    return DriftDaemonConfig(
        service=ServiceConfig(
            primary_model_endpoint="http://primary:8000/predict",
            fallback_model_endpoint="http://fallback:8001/predict",
        ),
        window=WindowConfig(
            window_size=20,
            min_samples=5,
            evaluation_interval_samples=5,
            num_bins=4,
            epsilon=1e-6,
        ),
        thresholds=ThresholdConfig(
            kl_divergence_warning=0.05,
            kl_divergence_critical=0.10,
            psi_warning=0.05,
            psi_critical=0.10,
            entropy_shift_warning=0.05,
            entropy_shift_critical=0.15,
            drifted_features_to_trip=1,
        ),
        circuit_breaker=CircuitBreakerConfig(
            cooldown_seconds=60.0,
            recovery_window_evaluations=2,
            force_fallback=False,
        ),
        baselines={
            "score": FeatureBaselineConfig(
                bins=[0.0, 0.25, 0.5, 0.75, 1.0],
                probabilities=[0.45, 0.45, 0.05, 0.05],
            )
        },
    )


def test_ingest_drift_triggers_fallback_and_exposes_metrics() -> None:
    app = create_app(config=_build_test_config())
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        last_resp = None
        for i in range(10):
            resp = client.post(
                "/ingest",
                json={
                    "request_id": f"req-{i}",
                    "features": {"score": 0.92},
                },
            )
            assert resp.status_code == 202
            last_resp = resp.json()

        assert last_resp is not None
        assert last_resp["evaluated"] is True
        assert last_resp["routing"]["use_fallback"] is True
        assert last_resp["routing"]["target_endpoint"] == "http://fallback:8001/predict"

        status_resp = client.get("/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["fallback_active"] is True
        assert status_json["total_alerts"] >= 1

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "drift_daemon_feature_psi" in metrics_resp.text
        assert "drift_daemon_fallback_routing_active 1.0" in metrics_resp.text
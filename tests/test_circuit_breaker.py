from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from drift_daemon.config import CircuitBreakerConfig, ServiceConfig
from drift_daemon.models import CircuitState
from drift_daemon.routing.circuit_breaker import FallbackCircuitBreaker


@pytest.mark.asyncio
async def test_circuit_breaker_trips_and_recovers_after_cooldown() -> None:
    cb_cfg = CircuitBreakerConfig(
        cooldown_seconds=10.0,
        recovery_window_evaluations=2,
        force_fallback=False,
    )
    svc_cfg = ServiceConfig(
        primary_model_endpoint="http://primary:8000/predict",
        fallback_model_endpoint="http://fallback:8001/predict",
    )
    cb = FallbackCircuitBreaker(cb_config=cb_cfg, service_config=svc_cfg)

    t0 = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    initial_decision = await cb.route_request("r-1", now=t0)
    assert initial_decision.use_fallback is False
    assert initial_decision.circuit_state == CircuitState.CLOSED

    await cb.record_drift_evaluation(drift_detected=True, reason="PSI exceeded", now=t0)
    tripped_decision = await cb.route_request("r-2", now=t0 + timedelta(seconds=2))
    assert tripped_decision.use_fallback is True
    assert tripped_decision.target_endpoint == "http://fallback:8001/predict"
    assert tripped_decision.circuit_state == CircuitState.OPEN

    after_cooldown = t0 + timedelta(seconds=11)
    half_open_decision = await cb.route_request("r-3", now=after_cooldown)
    assert half_open_decision.use_fallback is True
    assert half_open_decision.circuit_state == CircuitState.HALF_OPEN

    await cb.record_drift_evaluation(drift_detected=False, reason="clean 1", now=after_cooldown)
    await cb.record_drift_evaluation(drift_detected=False, reason="clean 2", now=after_cooldown)

    recovered_decision = await cb.route_request("r-4", now=after_cooldown)
    assert recovered_decision.use_fallback is False
    assert recovered_decision.circuit_state == CircuitState.CLOSED
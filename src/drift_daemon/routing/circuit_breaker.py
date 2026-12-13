from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from drift_daemon.config import CircuitBreakerConfig, ServiceConfig
from drift_daemon.models import CircuitState, RoutingDecision


class FallbackCircuitBreaker:
    """
    Automated circuit breaker controlling fallback routing to a conservative baseline model.

    States:
      - CLOSED: Healthy stream; traffic routes to primary model.
      - OPEN: Drift threshold exceeded; traffic routes to fallback model during cooldown.
      - HALF_OPEN: Cooldown elapsed; evaluating recovery across consecutive clean evaluations.
    """

    def __init__(
        self,
        cb_config: CircuitBreakerConfig,
        service_config: ServiceConfig,
    ) -> None:
        self._cb_config = cb_config
        self._service_config = service_config
        self._lock = asyncio.Lock()
        self._state: CircuitState = (
            CircuitState.OPEN if cb_config.force_fallback else CircuitState.CLOSED
        )
        self._force_fallback: bool = cb_config.force_fallback
        self._opened_at: datetime | None = (
            datetime.now(timezone.utc) if cb_config.force_fallback else None
        )
        self._clean_evaluations_in_half_open: int = 0
        self._last_trip_reason: str = (
            "Forced fallback enabled by configuration"
            if cb_config.force_fallback
            else "Initial healthy state"
        )

    async def _refresh_state_unlocked(self, now: datetime) -> None:
        if self._force_fallback:
            self._state = CircuitState.OPEN
            if self._opened_at is None:
                self._opened_at = now
            return

        if self._state == CircuitState.OPEN and self._opened_at is not None:
            elapsed = now - self._opened_at
            if elapsed >= timedelta(seconds=self._cb_config.cooldown_seconds):
                self._state = CircuitState.HALF_OPEN
                self._clean_evaluations_in_half_open = 0

    async def record_drift_evaluation(
        self,
        drift_detected: bool,
        reason: str,
        now: datetime | None = None,
    ) -> CircuitState:
        current_time = now or datetime.now(timezone.utc)
        async with self._lock:
            await self._refresh_state_unlocked(current_time)

            if self._force_fallback:
                self._state = CircuitState.OPEN
                self._last_trip_reason = f"Forced fallback active ({reason})"
                return self._state

            if drift_detected:
                self._state = CircuitState.OPEN
                self._opened_at = current_time
                self._clean_evaluations_in_half_open = 0
                self._last_trip_reason = reason
            else:
                if self._state == CircuitState.HALF_OPEN:
                    self._clean_evaluations_in_half_open += 1
                    if self._clean_evaluations_in_half_open >= self._cb_config.recovery_window_evaluations:
                        self._state = CircuitState.CLOSED
                        self._opened_at = None
                        self._clean_evaluations_in_half_open = 0
                        self._last_trip_reason = "Recovered after clean evaluation window"
                elif self._state == CircuitState.CLOSED:
                    self._last_trip_reason = "Stream within statistical thresholds"

            return self._state

    async def route_request(
        self,
        request_id: str,
        now: datetime | None = None,
    ) -> RoutingDecision:
        current_time = now or datetime.now(timezone.utc)
        async with self._lock:
            await self._refresh_state_unlocked(current_time)

            if self._force_fallback:
                return RoutingDecision(
                    request_id=request_id,
                    use_fallback=True,
                    target_endpoint=self._service_config.fallback_model_endpoint,
                    circuit_state=self._state,
                    reason="Forced fallback override is active",
                    timestamp=current_time,
                )

            if self._state == CircuitState.OPEN:
                return RoutingDecision(
                    request_id=request_id,
                    use_fallback=True,
                    target_endpoint=self._service_config.fallback_model_endpoint,
                    circuit_state=self._state,
                    reason=f"Circuit OPEN: {self._last_trip_reason}",
                    timestamp=current_time,
                )

            if self._state == CircuitState.HALF_OPEN:
                return RoutingDecision(
                    request_id=request_id,
                    use_fallback=True,
                    target_endpoint=self._service_config.fallback_model_endpoint,
                    circuit_state=self._state,
                    reason=(
                        f"Circuit HALF_OPEN ({self._clean_evaluations_in_half_open}/"
                        f"{self._cb_config.recovery_window_evaluations} clean evaluations)"
                    ),
                    timestamp=current_time,
                )

            return RoutingDecision(
                request_id=request_id,
                use_fallback=False,
                target_endpoint=self._service_config.primary_model_endpoint,
                circuit_state=self._state,
                reason="Circuit CLOSED: routing to primary model",
                timestamp=current_time,
            )

    async def set_force_fallback(self, enabled: bool) -> CircuitState:
        now = datetime.now(timezone.utc)
        async with self._lock:
            self._force_fallback = enabled
            if enabled:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._clean_evaluations_in_half_open = 0
                self._last_trip_reason = "Manual force-fallback enabled"
            else:
                self._state = CircuitState.CLOSED
                self._opened_at = None
                self._clean_evaluations_in_half_open = 0
                self._last_trip_reason = "Manual force-fallback cleared"
            return self._state

    async def get_state(self) -> tuple[CircuitState, bool, bool]:
        now = datetime.now(timezone.utc)
        async with self._lock:
            await self._refresh_state_unlocked(now)
            use_fallback = self._force_fallback or self._state in {
                CircuitState.OPEN,
                CircuitState.HALF_OPEN,
            }
            return self._state, use_fallback, self._force_fallback
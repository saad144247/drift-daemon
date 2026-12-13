from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from drift_daemon.config import DriftDaemonConfig
from drift_daemon.metrics.prometheus_exporter import PrometheusMetricsExporter
from drift_daemon.models import (
    AlertSeverity,
    DaemonStatusResponse,
    DriftAlert,
    FeatureDriftReport,
    InferencePayload,
    IngestResponse,
    RoutingDecision,
)
from drift_daemon.routing.circuit_breaker import FallbackCircuitBreaker
from drift_daemon.statistics.kl_divergence import compute_kl_divergence
from drift_daemon.statistics.psi import compute_psi
from drift_daemon.statistics.shannon_entropy import (
    compute_entropy_shift,
    compute_shannon_entropy,
)
from drift_daemon.window.sliding_window import SlidingWindowTracker

logger = logging.getLogger("drift_daemon.engine")


class DriftDaemonEngine:
    """Coordinates async windowing, statistical drift calculation, alerting, and fallback routing."""

    def __init__(
        self,
        config: DriftDaemonConfig,
        metrics: Optional[PrometheusMetricsExporter] = None,
    ) -> None:
        self.config = config
        self.metrics = metrics or PrometheusMetricsExporter()
        self.window_tracker = SlidingWindowTracker(
            window_config=config.window,
            baselines=config.baselines,
        )
        self.circuit_breaker = FallbackCircuitBreaker(
            cb_config=config.circuit_breaker,
            service_config=config.service,
        )
        self._state_lock = asyncio.Lock()
        self._total_ingested: int = 0
        self._samples_since_eval: int = 0
        self._total_evaluations: int = 0
        self._total_alerts: int = 0
        self._feature_reports: Dict[str, FeatureDriftReport] = {}
        self._latest_alert: Optional[DriftAlert] = None

    def _classify_feature(
        self,
        feature_name: str,
        sample_count: int,
        kl_val: float,
        psi_val: float,
        current_entropy: float,
        baseline_entropy: float,
        entropy_shift: float,
    ) -> FeatureDriftReport:
        th = self.config.thresholds
        reasons: List[str] = []
        severity = AlertSeverity.NORMAL

        def _bump_severity(target: AlertSeverity) -> None:
            nonlocal severity
            if target == AlertSeverity.CRITICAL:
                severity = AlertSeverity.CRITICAL
            elif target == AlertSeverity.WARNING and severity == AlertSeverity.NORMAL:
                severity = AlertSeverity.WARNING

        if kl_val >= th.kl_divergence_critical:
            _bump_severity(AlertSeverity.CRITICAL)
            reasons.append(f"KL={kl_val:.4f} >= critical({th.kl_divergence_critical})")
        elif kl_val >= th.kl_divergence_warning:
            _bump_severity(AlertSeverity.WARNING)
            reasons.append(f"KL={kl_val:.4f} >= warning({th.kl_divergence_warning})")

        if psi_val >= th.psi_critical:
            _bump_severity(AlertSeverity.CRITICAL)
            reasons.append(f"PSI={psi_val:.4f} >= critical({th.psi_critical})")
        elif psi_val >= th.psi_warning:
            _bump_severity(AlertSeverity.WARNING)
            reasons.append(f"PSI={psi_val:.4f} >= warning({th.psi_warning})")

        if entropy_shift >= th.entropy_shift_critical:
            _bump_severity(AlertSeverity.CRITICAL)
            reasons.append(
                f"EntropyShift={entropy_shift:.4f} >= critical({th.entropy_shift_critical})"
            )
        elif entropy_shift >= th.entropy_shift_warning:
            _bump_severity(AlertSeverity.WARNING)
            reasons.append(
                f"EntropyShift={entropy_shift:.4f} >= warning({th.entropy_shift_warning})"
            )

        is_drifted = severity != AlertSeverity.NORMAL
        return FeatureDriftReport(
            feature_name=feature_name,
            sample_count=sample_count,
            kl_divergence=round(kl_val, 6),
            psi=round(psi_val, 6),
            baseline_entropy_nats=round(baseline_entropy, 6),
            current_entropy_nats=round(current_entropy, 6),
            entropy_shift_nats=round(entropy_shift, 6),
            severity=severity,
            is_drifted=is_drifted,
            reasons=reasons,
        )

    async def evaluate_now(self) -> Optional[DriftAlert]:
        """Run drift detection across all active sliding windows."""
        snapshots = await self.window_tracker.snapshot_distributions()
        epsilon = self.window_tracker.epsilon
        min_samples = self.window_tracker.min_samples

        reports: Dict[str, FeatureDriftReport] = {}
        drifted_features: List[str] = []
        highest_severity = AlertSeverity.NORMAL

        for feature_name, (count, curr_probs, base_probs) in snapshots.items():
            if count < min_samples:
                continue

            kl_val = compute_kl_divergence(curr_probs, base_probs, epsilon=epsilon)
            psi_val = compute_psi(curr_probs, base_probs, epsilon=epsilon)
            curr_entropy = compute_shannon_entropy(curr_probs, epsilon=epsilon)
            base_entropy = compute_shannon_entropy(base_probs, epsilon=epsilon)
            ent_shift = compute_entropy_shift(curr_probs, base_probs, epsilon=epsilon)

            report = self._classify_feature(
                feature_name=feature_name,
                sample_count=count,
                kl_val=kl_val,
                psi_val=psi_val,
                current_entropy=curr_entropy,
                baseline_entropy=base_entropy,
                entropy_shift=ent_shift,
            )
            reports[feature_name] = report
            self.metrics.update_feature_metrics(report)

            if report.is_drifted:
                drifted_features.append(feature_name)
                if report.severity == AlertSeverity.CRITICAL:
                    highest_severity = AlertSeverity.CRITICAL
                elif (
                    report.severity == AlertSeverity.WARNING
                    and highest_severity == AlertSeverity.NORMAL
                ):
                    highest_severity = AlertSeverity.WARNING

        if not reports:
            return None

        trip_count = self.config.thresholds.drifted_features_to_trip
        drift_tripped = len(drifted_features) >= trip_count
        reason_summary = (
            f"{len(drifted_features)} drifted feature(s) [{', '.join(drifted_features)}] "
            f"(trip threshold={trip_count})"
            if drift_tripped
            else f"{len(drifted_features)} drifted feature(s) below trip threshold ({trip_count})"
        )

        circuit_state = await self.circuit_breaker.record_drift_evaluation(
            drift_detected=drift_tripped,
            reason=reason_summary,
        )
        _, fallback_active, _ = await self.circuit_breaker.get_state()
        self.metrics.update_circuit_state(circuit_state, fallback_active)
        self.metrics.record_evaluation_run()

        emitted_alert: Optional[DriftAlert] = None
        if drifted_features:
            alert_severity = (
                AlertSeverity.CRITICAL
                if (drift_tripped or highest_severity == AlertSeverity.CRITICAL)
                else AlertSeverity.WARNING
            )
            emitted_alert = DriftAlert(
                alert_id=f"alert-{uuid.uuid4().hex[:12]}",
                timestamp=datetime.now(timezone.utc),
                severity=alert_severity,
                drifted_features=drifted_features,
                circuit_state=circuit_state,
                fallback_active=fallback_active,
                message=reason_summary,
                feature_reports=reports,
            )
            self.metrics.record_alert(alert_severity.value)
            logger.warning(
                "DRIFT ALERT [%s] id=%s circuit=%s fallback=%s msg=%s",
                emitted_alert.severity.value.upper(),
                emitted_alert.alert_id,
                emitted_alert.circuit_state.value,
                emitted_alert.fallback_active,
                emitted_alert.message,
            )

        async with self._state_lock:
            self._total_evaluations += 1
            self._feature_reports = reports
            if emitted_alert is not None:
                self._latest_alert = emitted_alert
                self._total_alerts += 1

        return emitted_alert

    async def ingest_payload(self, payload: InferencePayload) -> IngestResponse:
        """Asynchronously ingest a live payload, evaluate drift on schedule, and return routing."""
        counts = await self.window_tracker.ingest(payload.features)
        self.metrics.record_ingested_request()

        should_evaluate = False
        async with self._state_lock:
            self._total_ingested += 1
            self._samples_since_eval += 1
            if self._samples_since_eval >= self.window_tracker.evaluation_interval_samples:
                self._samples_since_eval = 0
                should_evaluate = True

        evaluated = False
        alert: Optional[DriftAlert] = None
        if should_evaluate:
            alert = await self.evaluate_now()
            evaluated = True

        routing: RoutingDecision = await self.circuit_breaker.route_request(
            request_id=payload.request_id,
            now=payload.timestamp,
        )
        self.metrics.record_routing_decision(
            use_fallback=routing.use_fallback,
            circuit_state=routing.circuit_state,
        )

        max_window_count = max(counts.values()) if counts else 0
        async with self._state_lock:
            latest = self._latest_alert

        return IngestResponse(
            request_id=payload.request_id,
            accepted=True,
            window_samples=max_window_count,
            evaluated=evaluated,
            routing=routing,
            latest_alert=alert or latest,
        )

    async def get_routing_decision(self, request_id: str = "probe") -> RoutingDecision:
        decision = await self.circuit_breaker.route_request(request_id=request_id)
        self.metrics.record_routing_decision(
            use_fallback=decision.use_fallback,
            circuit_state=decision.circuit_state,
        )
        return decision

    async def set_force_fallback(self, enabled: bool) -> RoutingDecision:
        state = await self.circuit_breaker.set_force_fallback(enabled)
        _, fallback_active, _ = await self.circuit_breaker.get_state()
        self.metrics.update_circuit_state(state, fallback_active)
        return await self.circuit_breaker.route_request(request_id="admin-override")

    async def get_status(self) -> DaemonStatusResponse:
        state, fallback_active, force_fallback = await self.circuit_breaker.get_state()
        self.metrics.update_circuit_state(state, fallback_active)
        async with self._state_lock:
            return DaemonStatusResponse(
                status="running",
                circuit_state=state,
                fallback_active=fallback_active,
                force_fallback=force_fallback,
                total_ingested=self._total_ingested,
                total_evaluations=self._total_evaluations,
                total_alerts=self._total_alerts,
                feature_reports=dict(self._feature_reports),
                latest_alert=self._latest_alert,
            )
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from drift_daemon.models import CircuitState, FeatureDriftReport


class PrometheusMetricsExporter:
    """Prometheus exporter for feature drift metrics, alerts, and circuit-breaker state."""

    def __init__(self, namespace: str = "drift_daemon") -> None:
        self.ingested_requests_total = Counter(
            "ingested_requests_total",
            "Total live inference payloads ingested by the drift daemon",
            namespace=namespace,
        )
        self.drift_evaluations_total = Counter(
            "drift_evaluations_total",
            "Total sliding-window drift evaluation runs executed",
            namespace=namespace,
        )
        self.drift_alerts_total = Counter(
            "drift_alerts_total",
            "Total drift alerts emitted grouped by severity",
            labelnames=["severity"],
            namespace=namespace,
        )
        self.routing_decisions_total = Counter(
            "routing_decisions_total",
            "Total routing decisions grouped by target model and circuit state",
            labelnames=["target", "circuit_state"],
            namespace=namespace,
        )

        self.kl_divergence_gauge = Gauge(
            "feature_kl_divergence",
            "Current KL-divergence (nats) between window and training baseline per feature",
            labelnames=["feature"],
            namespace=namespace,
        )
        self.psi_gauge = Gauge(
            "feature_psi",
            "Current Population Stability Index (PSI) per feature",
            labelnames=["feature"],
            namespace=namespace,
        )
        self.entropy_shift_gauge = Gauge(
            "feature_entropy_shift_nats",
            "Absolute Shannon entropy shift (nats) per feature relative to baseline",
            labelnames=["feature"],
            namespace=namespace,
        )
        self.current_entropy_gauge = Gauge(
            "feature_current_entropy_nats",
            "Current sliding-window Shannon entropy (nats) per feature",
            labelnames=["feature"],
            namespace=namespace,
        )
        self.feature_drifted_gauge = Gauge(
            "feature_drifted_flag",
            "Binary flag (1 if feature is currently flagged as drifted, else 0)",
            labelnames=["feature"],
            namespace=namespace,
        )
        self.fallback_active_gauge = Gauge(
            "fallback_routing_active",
            "Binary flag (1 when routing traffic to fallback model, else 0)",
            namespace=namespace,
        )
        self.circuit_state_gauge = Gauge(
            "circuit_breaker_state",
            "Circuit breaker state code (0=closed, 1=open, 2=half_open)",
            namespace=namespace,
        )

    def record_ingested_request(self) -> None:
        self.ingested_requests_total.inc()

    def record_evaluation_run(self) -> None:
        self.drift_evaluations_total.inc()

    def record_routing_decision(self, use_fallback: bool, circuit_state: CircuitState) -> None:
        target = "fallback" if use_fallback else "primary"
        self.routing_decisions_total.labels(
            target=target,
            circuit_state=circuit_state.value,
        ).inc()

    def update_feature_metrics(self, report: FeatureDriftReport) -> None:
        labels = {"feature": report.feature_name}
        self.kl_divergence_gauge.labels(**labels).set(report.kl_divergence)
        self.psi_gauge.labels(**labels).set(report.psi)
        self.entropy_shift_gauge.labels(**labels).set(report.entropy_shift_nats)
        self.current_entropy_gauge.labels(**labels).set(report.current_entropy_nats)
        self.feature_drifted_gauge.labels(**labels).set(1.0 if report.is_drifted else 0.0)

    def record_alert(self, severity: str) -> None:
        self.drift_alerts_total.labels(severity=severity).inc()

    def update_circuit_state(self, state: CircuitState, fallback_active: bool) -> None:
        state_map = {
            CircuitState.CLOSED: 0.0,
            CircuitState.OPEN: 1.0,
            CircuitState.HALF_OPEN: 2.0,
        }
        self.circuit_state_gauge.set(state_map[state])
        self.fallback_active_gauge.set(1.0 if fallback_active else 0.0)

    def render_latest(self) -> tuple[bytes, str]:
        return generate_latest(), CONTENT_TYPE_LATEST
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class AlertSeverity(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class InferencePayload(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=128)
    features: Dict[str, float] = Field(..., min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("features")
    @classmethod
    def validate_feature_values(cls, v: Dict[str, float]) -> Dict[str, float]:
        cleaned: Dict[str, float] = {}
        for key, val in v.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Feature '{key}' must be a numeric value")
            cleaned[key] = float(val)
        return cleaned


class FeatureDriftReport(BaseModel):
    feature_name: str
    sample_count: int
    kl_divergence: float
    psi: float
    baseline_entropy_nats: float
    current_entropy_nats: float
    entropy_shift_nats: float
    severity: AlertSeverity
    is_drifted: bool
    reasons: List[str] = Field(default_factory=list)


class DriftAlert(BaseModel):
    alert_id: str
    timestamp: datetime
    severity: AlertSeverity
    drifted_features: List[str]
    circuit_state: CircuitState
    fallback_active: bool
    message: str
    feature_reports: Dict[str, FeatureDriftReport]


class RoutingDecision(BaseModel):
    request_id: str
    use_fallback: bool
    target_endpoint: str
    circuit_state: CircuitState
    reason: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class IngestResponse(BaseModel):
    request_id: str
    accepted: bool
    window_samples: int
    evaluated: bool
    routing: RoutingDecision
    latest_alert: Optional[DriftAlert] = None


class DaemonStatusResponse(BaseModel):
    status: str
    circuit_state: CircuitState
    fallback_active: bool
    force_fallback: bool
    total_ingested: int
    total_evaluations: int
    total_alerts: int
    feature_reports: Dict[str, FeatureDriftReport]
    latest_alert: Optional[DriftAlert] = None
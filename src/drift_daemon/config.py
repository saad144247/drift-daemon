from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ServiceConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = "INFO"
    primary_model_endpoint: str = "http://primary-model:8000/predict"
    fallback_model_endpoint: str = "http://fallback-model:8001/predict"
    request_timeout_seconds: float = Field(default=2.0, gt=0.05, le=60.0)


class WindowConfig(BaseModel):
    window_size: int = Field(default=500, ge=10, le=1_000_000)
    min_samples: int = Field(default=50, ge=5, le=100_000)
    evaluation_interval_samples: int = Field(default=25, ge=1, le=50_000)
    num_bins: int = Field(default=10, ge=2, le=500)
    epsilon: float = Field(default=1.0e-6, gt=0.0, lt=1.0e-1)

    @model_validator(mode="after")
    def validate_window_bounds(self) -> "WindowConfig":
        if self.min_samples > self.window_size:
            raise ValueError("min_samples cannot exceed window_size")
        return self


class ThresholdConfig(BaseModel):
    kl_divergence_warning: float = Field(default=0.15, ge=0.0)
    kl_divergence_critical: float = Field(default=0.35, ge=0.0)
    psi_warning: float = Field(default=0.10, ge=0.0)
    psi_critical: float = Field(default=0.25, ge=0.0)
    entropy_shift_warning: float = Field(default=0.35, ge=0.0)
    entropy_shift_critical: float = Field(default=0.75, ge=0.0)
    drifted_features_to_trip: int = Field(default=2, ge=1, le=10_000)

    @model_validator(mode="after")
    def validate_warning_vs_critical(self) -> "ThresholdConfig":
        if self.kl_divergence_critical < self.kl_divergence_warning:
            raise ValueError("kl_divergence_critical must be >= kl_divergence_warning")
        if self.psi_critical < self.psi_warning:
            raise ValueError("psi_critical must be >= psi_warning")
        if self.entropy_shift_critical < self.entropy_shift_warning:
            raise ValueError("entropy_shift_critical must be >= entropy_shift_warning")
        return self


class CircuitBreakerConfig(BaseModel):
    cooldown_seconds: float = Field(default=30.0, ge=1.0, le=86400.0)
    recovery_window_evaluations: int = Field(default=3, ge=1, le=100)
    force_fallback: bool = False


class FeatureBaselineConfig(BaseModel):
    bins: List[float]
    probabilities: List[float]

    @field_validator("bins")
    @classmethod
    def validate_bins(cls, v: List[float]) -> List[float]:
        if len(v) < 2:
            raise ValueError("bins must contain at least 2 edges")
        arr = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("bins must contain finite numeric values")
        if not np.all(np.diff(arr) > 0):
            raise ValueError("bins must be strictly increasing")
        return v

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, v: List[float]) -> List[float]:
        if len(v) < 1:
            raise ValueError("probabilities cannot be empty")
        arr = np.asarray(v, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("probabilities must be finite non-negative numbers")
        if float(np.sum(arr)) <= 0.0:
            raise ValueError("sum of baseline probabilities must be positive")
        return v

    @model_validator(mode="after")
    def validate_bin_probability_alignment(self) -> "FeatureBaselineConfig":
        expected_probs = len(self.bins) - 1
        if len(self.probabilities) != expected_probs:
            raise ValueError(
                f"Expected {expected_probs} probabilities for {len(self.bins)} bin edges, "
                f"got {len(self.probabilities)}"
            )
        return self

    def normalized_probabilities(self) -> np.ndarray:
        probs = np.asarray(self.probabilities, dtype=np.float64)
        return probs / float(np.sum(probs))


class DriftDaemonConfig(BaseModel):
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    window: WindowConfig = Field(default_factory=WindowConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    baselines: Dict[str, FeatureBaselineConfig] = Field(default_factory=dict)


def load_config(config_path: str | Path | None = None) -> DriftDaemonConfig:
    resolved_path = Path(
        config_path
        or os.getenv("DRIFT_CONFIG_PATH")
        or Path(__file__).resolve().parents[2] / "config" / "drift_config.yaml"
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Drift configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh) or {}

    return DriftDaemonConfig.model_validate(raw_data)
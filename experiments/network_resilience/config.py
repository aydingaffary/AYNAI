"""Configuration for network resilience experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass


def _validate_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


@dataclass(frozen=True)
class NetworkResilienceConfig:
    """Runtime configuration for network measurement and recovery."""

    probe_timeout_seconds: float = 5.0
    max_retries: int = 2
    latency_threshold_ms: float = 500.0
    packet_loss_threshold_pct: float = 10.0
    minimum_confidence: float = 0.8
    automatic_recovery: bool = False

    def __post_init__(self) -> None:
        _validate_number(
            "probe_timeout_seconds", self.probe_timeout_seconds
        )
        if self.probe_timeout_seconds <= 0:
            raise ValueError("probe_timeout_seconds must be positive.")

        if isinstance(self.max_retries, bool) or not isinstance(
            self.max_retries, int
        ):
            raise TypeError("max_retries must be an integer.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")

        _validate_number(
            "latency_threshold_ms", self.latency_threshold_ms
        )
        if self.latency_threshold_ms <= 0:
            raise ValueError("latency_threshold_ms must be positive.")

        _validate_number(
            "packet_loss_threshold_pct",
            self.packet_loss_threshold_pct,
        )
        if not 0 <= self.packet_loss_threshold_pct <= 100:
            raise ValueError(
                "packet_loss_threshold_pct must be between 0 and 100."
            )

        _validate_number(
            "minimum_confidence", self.minimum_confidence
        )
        if not 0 <= self.minimum_confidence <= 1:
            raise ValueError(
                "minimum_confidence must be between 0 and 1."
            )

        if not isinstance(self.automatic_recovery, bool):
            raise TypeError("automatic_recovery must be a boolean.")

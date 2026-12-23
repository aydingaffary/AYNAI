"""Immutable data models for network resilience experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class RestrictionType(str, Enum):
    DNS_INTERFERENCE = "DNS_INTERFERENCE"
    IP_BLOCKING = "IP_BLOCKING"
    TLS_INTERFERENCE = "TLS_INTERFERENCE"
    HTTP_BLOCKING = "HTTP_BLOCKING"
    THROTTLING = "THROTTLING"
    OUTAGE = "OUTAGE"
    UNKNOWN = "UNKNOWN"


class ConnectivityStatus(str, Enum):
    ONLINE = "ONLINE"
    DEGRADED = "DEGRADED"
    OFFLINE = "OFFLINE"
    UNKNOWN = "UNKNOWN"


class DetectionStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    SUSPECTED = "SUSPECTED"
    INCONCLUSIVE = "INCONCLUSIVE"


def _validate_non_empty_string(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")


def _validate_boolean(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean.")


def _validate_non_negative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def _validate_finite_non_negative_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative.")


@dataclass(frozen=True)
class ProbeResult:
    probe_type: str
    target: str
    success: bool
    latency_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string("probe_type", self.probe_type)
        _validate_non_empty_string("target", self.target)
        _validate_boolean("success", self.success)

        if self.latency_ms is not None:
            _validate_finite_non_negative_number(
                "latency_ms", self.latency_ms
            )

        if self.error is not None:
            _validate_non_empty_string("error", self.error)

        if self.success and self.error is not None:
            raise ValueError("A successful probe must not contain an error.")


@dataclass(frozen=True)
class DetectionResult:
    restriction_type: RestrictionType
    status: DetectionStatus
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.restriction_type, RestrictionType):
            raise TypeError("restriction_type must be a RestrictionType.")

        if not isinstance(self.status, DetectionStatus):
            raise TypeError("status must be a DetectionStatus.")

        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
        ):
            raise TypeError("confidence must be a number.")

        if (
            not math.isfinite(self.confidence)
            or not 0.0 <= self.confidence <= 1.0
        ):
            raise ValueError("confidence must be between 0.0 and 1.0.")

        if not isinstance(self.evidence, tuple):
            raise TypeError("evidence must be a tuple.")

        for item in self.evidence:
            _validate_non_empty_string("evidence item", item)

        if (
            self.status == DetectionStatus.CONFIRMED
            and self.restriction_type == RestrictionType.UNKNOWN
        ):
            raise ValueError("An unknown restriction cannot be confirmed.")

    @property
    def is_confirmed(self) -> bool:
        return self.status == DetectionStatus.CONFIRMED


@dataclass(frozen=True)
class NetworkPath:
    path_id: str
    transport: str
    available: bool
    latency_ms: float | None = None
    packet_loss_pct: float | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string("path_id", self.path_id)
        _validate_non_empty_string("transport", self.transport)
        _validate_boolean("available", self.available)

        if self.latency_ms is not None:
            _validate_finite_non_negative_number(
                "latency_ms", self.latency_ms
            )

        if self.packet_loss_pct is not None:
            _validate_finite_non_negative_number(
                "packet_loss_pct", self.packet_loss_pct
            )
            if self.packet_loss_pct > 100:
                raise ValueError("packet_loss_pct must not exceed 100.")


@dataclass(frozen=True)
class RecoveryResult:
    success: bool
    attempts: int
    duration_seconds: float
    message: str
    selected_path_id: str | None = None

    def __post_init__(self) -> None:
        _validate_boolean("success", self.success)
        _validate_non_negative_integer("attempts", self.attempts)
        _validate_finite_non_negative_number(
            "duration_seconds", self.duration_seconds
        )
        _validate_non_empty_string("message", self.message)

        if self.selected_path_id is not None:
            _validate_non_empty_string(
                "selected_path_id", self.selected_path_id
            )

        if self.success and self.selected_path_id is None:
            raise ValueError(
                "A successful recovery must identify the selected path."
            )

        if self.success and self.attempts == 0:
            raise ValueError(
                "A successful recovery must have at least one attempt."
            )

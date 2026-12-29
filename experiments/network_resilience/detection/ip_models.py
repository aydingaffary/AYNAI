"""Immutable data models for IP connectivity measurements."""

from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass
from enum import Enum


class IPProbeStatus(str, Enum):
    """Observed status of an IP connectivity probe."""

    SUCCESS = "success"
    TIMEOUT = "timeout"
    REFUSED = "refused"
    UNREACHABLE = "unreachable"
    ERROR = "error"


@dataclass(frozen=True)
class IPProbeResult:
    """Result of a connectivity probe from one vantage point."""

    target_ip: str
    port: int
    vantage_point: str
    status: IPProbeStatus
    is_control: bool = False
    latency_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_ip, str):
            raise TypeError("target_ip must be a string.")

        ipaddress.ip_address(self.target_ip)

        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise TypeError("port must be an integer.")

        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535.")

        if not isinstance(self.vantage_point, str):
            raise TypeError("vantage_point must be a string.")

        if not self.vantage_point.strip():
            raise ValueError("vantage_point must not be empty.")

        if not isinstance(self.status, IPProbeStatus):
            raise TypeError("status must be an IPProbeStatus.")

        if not isinstance(self.is_control, bool):
            raise TypeError("is_control must be a boolean.")

        if self.latency_ms is not None:
            if (
                isinstance(self.latency_ms, bool)
                or not isinstance(self.latency_ms, (int, float))
            ):
                raise TypeError("latency_ms must be a number.")

            if (
                not math.isfinite(self.latency_ms)
                or self.latency_ms < 0
            ):
                raise ValueError(
                    "latency_ms must be finite and non-negative."
                )

        if self.error is not None:
            if not isinstance(self.error, str):
                raise TypeError("error must be a string.")

            if not self.error.strip():
                raise ValueError("error must not be empty.")

        if self.status == IPProbeStatus.SUCCESS and self.error is not None:
            raise ValueError(
                "A successful probe must not contain an error."
            )
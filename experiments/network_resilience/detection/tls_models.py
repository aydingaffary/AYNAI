"""Data models for TLS connectivity measurements."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite


class TLSProbeStatus(str, Enum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    TCP_FAILURE = "tcp_failure"
    HANDSHAKE_FAILURE = "handshake_failure"
    CERTIFICATE_ERROR = "certificate_error"
    ERROR = "error"


@dataclass(frozen=True)
class TLSProbeResult:
    domain: str
    port: int
    vantage_point: str
    status: TLSProbeStatus
    is_control: bool = False
    certificate_fingerprint: str | None = None
    latency_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("domain must be a non-empty string")

        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise ValueError("port must be between 1 and 65535")

        if (
            not isinstance(self.vantage_point, str)
            or not self.vantage_point.strip()
        ):
            raise ValueError("vantage_point must be a non-empty string")

        if not isinstance(self.status, TLSProbeStatus):
            raise TypeError("status must be a TLSProbeStatus")

        if not isinstance(self.is_control, bool):
            raise TypeError("is_control must be a boolean")

        if self.certificate_fingerprint is not None:
            fingerprint = self.certificate_fingerprint
            if (
                not isinstance(fingerprint, str)
                or len(fingerprint) != 64
                or any(
                    char not in "0123456789abcdef"
                    for char in fingerprint
                )
            ):
                raise ValueError(
                    "certificate_fingerprint must be a lowercase "
                    "SHA-256 hexadecimal digest"
                )

        if self.latency_ms is not None:
            latency = self.latency_ms
            if (
                isinstance(latency, bool)
                or not isinstance(latency, (int, float))
                or not isfinite(latency)
                or latency < 0
            ):
                raise ValueError(
                    "latency_ms must be a finite non-negative number"
                )

        if self.error is not None and (
            not isinstance(self.error, str) or not self.error.strip()
        ):
            raise ValueError("error must be a non-empty string")

        if self.status is TLSProbeStatus.SUCCESS:
            if self.error is not None:
                raise ValueError(
                    "successful TLS probe cannot contain an error"
                )
        elif self.certificate_fingerprint is not None:
            raise ValueError(
                "failed TLS probe cannot contain a certificate fingerprint"
            )
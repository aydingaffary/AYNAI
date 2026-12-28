"""Immutable data models for DNS measurement and anomaly detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class DNSRecordType(str, Enum):
    A = "A"
    AAAA = "AAAA"
    CNAME = "CNAME"
    MX = "MX"
    NS = "NS"
    TXT = "TXT"
    SOA = "SOA"


class DNSQueryStatus(str, Enum):
    SUCCESS = "SUCCESS"
    TIMEOUT = "TIMEOUT"
    NXDOMAIN = "NXDOMAIN"
    SERVFAIL = "SERVFAIL"
    REFUSED = "REFUSED"
    ERROR = "ERROR"


class DNSAnomalyType(str, Enum):
    RESOLUTION_FAILURE = "resolution_failure"
    RESPONSE_INCONSISTENCY = "response_inconsistency"
    POSSIBLE_SPOOFING = "possible_spoofing"
    RESPONSE_MANIPULATION = "response_manipulation"
    TIMEOUT = "timeout"
    INCONCLUSIVE = "inconclusive"
    NONE = "none"


class DNSComparisonStatus(str, Enum):
    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"
    INCONCLUSIVE = "INCONCLUSIVE"


def _validate_non_empty_string(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")


def _validate_number(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")


@dataclass(frozen=True)
class DNSRecord:
    """A normalized DNS resource record."""

    name: str
    record_type: DNSRecordType
    value: str
    ttl: int | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string("name", self.name)
        _validate_non_empty_string("value", self.value)

        if not isinstance(self.record_type, DNSRecordType):
            raise TypeError("record_type must be a DNSRecordType.")

        if self.ttl is not None:
            if isinstance(self.ttl, bool) or not isinstance(self.ttl, int):
                raise TypeError("ttl must be an integer.")
            if self.ttl < 0:
                raise ValueError("ttl must be non-negative.")


@dataclass(frozen=True)
class DNSQueryResult:
    """Result of querying one DNS resolver."""

    domain: str
    resolver: str
    record_type: DNSRecordType
    status: DNSQueryStatus
    records: tuple[DNSRecord, ...] = ()
    latency_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_string("domain", self.domain)
        _validate_non_empty_string("resolver", self.resolver)

        if not isinstance(self.record_type, DNSRecordType):
            raise TypeError("record_type must be a DNSRecordType.")

        if not isinstance(self.status, DNSQueryStatus):
            raise TypeError("status must be a DNSQueryStatus.")

        if not isinstance(self.records, tuple):
            raise TypeError("records must be a tuple.")

        for record in self.records:
            if not isinstance(record, DNSRecord):
                raise TypeError("records must contain DNSRecord instances.")

        if self.latency_ms is not None:
            _validate_number("latency_ms", self.latency_ms)
            if self.latency_ms < 0:
                raise ValueError("latency_ms must be non-negative.")

        if self.error is not None:
            _validate_non_empty_string("error", self.error)

        if self.status != DNSQueryStatus.SUCCESS and self.records:
            raise ValueError("Failed DNS queries must not contain records.")


@dataclass(frozen=True)
class DNSComparison:
    """Comparison of DNS responses from independent resolvers."""

    domain: str
    record_type: DNSRecordType
    status: DNSComparisonStatus
    resolver_count: int
    matching_resolver_count: int
    confidence: float

    def __post_init__(self) -> None:
        _validate_non_empty_string("domain", self.domain)

        if not isinstance(self.record_type, DNSRecordType):
            raise TypeError("record_type must be a DNSRecordType.")

        if not isinstance(self.status, DNSComparisonStatus):
            raise TypeError("status must be a DNSComparisonStatus.")

        for name, value in (
            ("resolver_count", self.resolver_count),
            ("matching_resolver_count", self.matching_resolver_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")

        if self.matching_resolver_count > self.resolver_count:
            raise ValueError(
                "matching_resolver_count cannot exceed resolver_count."
            )

        _validate_number("confidence", self.confidence)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0.")

        if (
            self.status != DNSComparisonStatus.INCONCLUSIVE
            and self.resolver_count < 2
        ):
            raise ValueError(
                "At least two resolvers are required for a comparison."
            )


@dataclass(frozen=True)
class DNSAnomaly:
    """A possible DNS anomaly supported by collected evidence."""

    domain: str
    anomaly_type: DNSAnomalyType
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_non_empty_string("domain", self.domain)

        if not isinstance(self.anomaly_type, DNSAnomalyType):
            raise TypeError("anomaly_type must be a DNSAnomalyType.")

        _validate_number("confidence", self.confidence)
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0.")

        if not isinstance(self.evidence, tuple):
            raise TypeError("evidence must be a tuple.")

        for item in self.evidence:
            _validate_non_empty_string("evidence item", item)

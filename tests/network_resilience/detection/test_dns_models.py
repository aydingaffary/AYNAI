"""Tests for DNS measurement data models."""

from dataclasses import FrozenInstanceError

import pytest

from experiments.network_resilience.detection.dns_models import (
    DNSAnomaly,
    DNSAnomalyType,
    DNSComparison,
    DNSComparisonStatus,
    DNSQueryResult,
    DNSQueryStatus,
    DNSRecord,
    DNSRecordType,
)


def make_record() -> DNSRecord:
    return DNSRecord(
        name="example.com",
        record_type=DNSRecordType.A,
        value="192.0.2.1",
        ttl=300,
    )


def test_dns_record_creation() -> None:
    record = make_record()

    assert record.name == "example.com"
    assert record.record_type == DNSRecordType.A
    assert record.value == "192.0.2.1"
    assert record.ttl == 300


def test_dns_record_is_immutable() -> None:
    record = make_record()

    with pytest.raises(FrozenInstanceError):
        record.ttl = 600  # type: ignore[misc]


@pytest.mark.parametrize("value", ["", " ", None, 123])
def test_dns_record_rejects_invalid_name(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSRecord(
            name=value,  # type: ignore[arg-type]
            record_type=DNSRecordType.A,
            value="192.0.2.1",
        )


@pytest.mark.parametrize("value", [-1, True, 1.5, "300"])
def test_dns_record_rejects_invalid_ttl(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSRecord(
            name="example.com",
            record_type=DNSRecordType.A,
            value="192.0.2.1",
            ttl=value,  # type: ignore[arg-type]
        )


def test_dns_record_rejects_invalid_record_type() -> None:
    with pytest.raises(TypeError):
        DNSRecord(
            name="example.com",
            record_type="A",  # type: ignore[arg-type]
            value="192.0.2.1",
        )


def test_successful_dns_query() -> None:
    result = DNSQueryResult(
        domain="example.com",
        resolver="192.0.2.53",
        record_type=DNSRecordType.A,
        status=DNSQueryStatus.SUCCESS,
        records=(make_record(),),
        latency_ms=25.5,
    )

    assert result.status == DNSQueryStatus.SUCCESS
    assert len(result.records) == 1
    assert result.latency_ms == 25.5


def test_failed_dns_query_without_records() -> None:
    result = DNSQueryResult(
        domain="example.com",
        resolver="192.0.2.53",
        record_type=DNSRecordType.A,
        status=DNSQueryStatus.TIMEOUT,
        error="Query timed out.",
    )

    assert result.status == DNSQueryStatus.TIMEOUT
    assert result.records == ()


def test_failed_dns_query_rejects_records() -> None:
    with pytest.raises(ValueError):
        DNSQueryResult(
            domain="example.com",
            resolver="192.0.2.53",
            record_type=DNSRecordType.A,
            status=DNSQueryStatus.TIMEOUT,
            records=(make_record(),),
        )


def test_dns_query_rejects_invalid_record_items() -> None:
    with pytest.raises(TypeError):
        DNSQueryResult(
            domain="example.com",
            resolver="192.0.2.53",
            record_type=DNSRecordType.A,
            status=DNSQueryStatus.SUCCESS,
            records=("192.0.2.1",),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "value",
    [-1, float("inf"), float("nan"), True, "10"],
)
def test_dns_query_rejects_invalid_latency(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSQueryResult(
            domain="example.com",
            resolver="192.0.2.53",
            record_type=DNSRecordType.A,
            status=DNSQueryStatus.SUCCESS,
            latency_ms=value,  # type: ignore[arg-type]
        )


def test_dns_comparison_creation() -> None:
    comparison = DNSComparison(
        domain="example.com",
        record_type=DNSRecordType.A,
        status=DNSComparisonStatus.CONSISTENT,
        resolver_count=3,
        matching_resolver_count=3,
        confidence=1.0,
    )

    assert comparison.resolver_count == 3
    assert comparison.matching_resolver_count == 3
    assert comparison.confidence == 1.0


def test_dns_comparison_allows_inconclusive_single_resolver() -> None:
    comparison = DNSComparison(
        domain="example.com",
        record_type=DNSRecordType.A,
        status=DNSComparisonStatus.INCONCLUSIVE,
        resolver_count=1,
        matching_resolver_count=1,
        confidence=0.0,
    )

    assert comparison.status == DNSComparisonStatus.INCONCLUSIVE


def test_dns_comparison_rejects_single_resolver_comparison() -> None:
    with pytest.raises(ValueError):
        DNSComparison(
            domain="example.com",
            record_type=DNSRecordType.A,
            status=DNSComparisonStatus.CONSISTENT,
            resolver_count=1,
            matching_resolver_count=1,
            confidence=1.0,
        )


def test_dns_comparison_rejects_excess_matching_resolvers() -> None:
    with pytest.raises(ValueError):
        DNSComparison(
            domain="example.com",
            record_type=DNSRecordType.A,
            status=DNSComparisonStatus.CONSISTENT,
            resolver_count=2,
            matching_resolver_count=3,
            confidence=1.0,
        )


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_dns_comparison_rejects_invalid_resolver_count(
    value: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSComparison(
            domain="example.com",
            record_type=DNSRecordType.A,
            status=DNSComparisonStatus.INCONCLUSIVE,
            resolver_count=value,  # type: ignore[arg-type]
            matching_resolver_count=0,
            confidence=0.0,
        )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("inf"), float("nan"), True],
)
def test_dns_comparison_rejects_invalid_confidence(
    value: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSComparison(
            domain="example.com",
            record_type=DNSRecordType.A,
            status=DNSComparisonStatus.INCONCLUSIVE,
            resolver_count=1,
            matching_resolver_count=0,
            confidence=value,  # type: ignore[arg-type]
        )


def test_dns_anomaly_creation() -> None:
    anomaly = DNSAnomaly(
        domain="example.com",
        anomaly_type=DNSAnomalyType.POSSIBLE_SPOOFING,
        confidence=0.85,
        evidence=("Resolver response differs from control.",),
    )

    assert anomaly.anomaly_type == DNSAnomalyType.POSSIBLE_SPOOFING
    assert anomaly.confidence == 0.85
    assert len(anomaly.evidence) == 1


def test_dns_anomaly_without_evidence() -> None:
    anomaly = DNSAnomaly(
        domain="example.com",
        anomaly_type=DNSAnomalyType.NONE,
        confidence=0.0,
    )

    assert anomaly.evidence == ()


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("inf"), float("nan"), True],
)
def test_dns_anomaly_rejects_invalid_confidence(
    value: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        DNSAnomaly(
            domain="example.com",
            anomaly_type=DNSAnomalyType.TIMEOUT,
            confidence=value,  # type: ignore[arg-type]
        )


def test_dns_anomaly_rejects_invalid_evidence() -> None:
    with pytest.raises(TypeError):
        DNSAnomaly(
            domain="example.com",
            anomaly_type=DNSAnomalyType.TIMEOUT,
            confidence=0.5,
            evidence=["Timeout detected."],  # type: ignore[arg-type]
        )

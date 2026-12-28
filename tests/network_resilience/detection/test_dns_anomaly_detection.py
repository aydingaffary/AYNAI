"""Tests for DNS anomaly detection."""

import pytest

from experiments.network_resilience.detection.dns_anomaly_detection import (
    DNSAnomalyDetectionEngine,
)
from experiments.network_resilience.detection.dns_comparison import (
    DNSComparisonEngine,
)
from experiments.network_resilience.detection.dns_models import (
    DNSAnomalyType,
    DNSQueryResult,
    DNSQueryStatus,
    DNSRecord,
    DNSRecordType,
)


def make_result(
    resolver: str,
    status: DNSQueryStatus,
    values: tuple[str, ...] = (),
) -> DNSQueryResult:
    return DNSQueryResult(
        domain="example.com",
        resolver=resolver,
        record_type=DNSRecordType.A,
        status=status,
        records=tuple(
            DNSRecord("example.com", DNSRecordType.A, value)
            for value in values
        ),
    )


def detect(
    results: tuple[DNSQueryResult, ...],
):
    comparison = DNSComparisonEngine().compare(results)
    return DNSAnomalyDetectionEngine().detect(results, comparison)


def test_different_successful_responses_detect_inconsistency():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.SUCCESS, ("1.1.1.1",)),
        make_result("1.1.1.1", DNSQueryStatus.SUCCESS, ("2.2.2.2",)),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.RESPONSE_INCONSISTENCY
    assert anomaly.confidence == 0.5


def test_identical_successful_responses_have_no_anomaly():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.SUCCESS, ("1.1.1.1",)),
        make_result("1.1.1.1", DNSQueryStatus.SUCCESS, ("1.1.1.1",)),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.NONE


def test_all_timeouts_detect_timeout():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.TIMEOUT),
        make_result("1.1.1.1", DNSQueryStatus.TIMEOUT),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.TIMEOUT
    assert anomaly.confidence == 1.0


def test_all_servfail_detect_resolution_failure():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.SERVFAIL),
        make_result("1.1.1.1", DNSQueryStatus.SERVFAIL),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.RESOLUTION_FAILURE


def test_all_nxdomain_is_inconclusive():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.NXDOMAIN),
        make_result("1.1.1.1", DNSQueryStatus.NXDOMAIN),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.INCONCLUSIVE
    assert anomaly.confidence == 0.0
    assert any("NXDOMAIN" in item for item in anomaly.evidence)


    assert "domain existence was not independently verified" in anomaly.evidence[-1]


def test_mixed_failures_detect_resolution_failure():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.TIMEOUT),
        make_result("1.1.1.1", DNSQueryStatus.REFUSED),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.RESOLUTION_FAILURE


def test_success_and_timeout_are_inconclusive():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.SUCCESS, ("1.1.1.1",)),
        make_result("1.1.1.1", DNSQueryStatus.TIMEOUT),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.INCONCLUSIVE
    assert anomaly.confidence == 0.0
    assert "TIMEOUT: 1/2" in anomaly.evidence


def test_single_success_is_inconclusive():
    anomaly = detect((
        make_result("8.8.8.8", DNSQueryStatus.SUCCESS, ("1.1.1.1",)),
    ))

    assert anomaly.anomaly_type == DNSAnomalyType.INCONCLUSIVE
    assert anomaly.confidence == 0.0


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        DNSAnomalyDetectionEngine().detect((), None)


def test_invalid_comparison_is_rejected():
    results = (
        make_result("8.8.8.8", DNSQueryStatus.TIMEOUT),
    )

    with pytest.raises(TypeError):
        DNSAnomalyDetectionEngine().detect(results, None)

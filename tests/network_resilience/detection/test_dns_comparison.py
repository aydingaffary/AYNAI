"""Tests for DNS response comparison."""

import pytest

from experiments.network_resilience.detection.dns_comparison import (
    DNSComparisonEngine,
)
from experiments.network_resilience.detection.dns_models import (
    DNSComparisonStatus,
    DNSQueryResult,
    DNSQueryStatus,
    DNSRecord,
    DNSRecordType,
)


def make_result(
    resolver: str,
    values: tuple[str, ...] = (),
    status: DNSQueryStatus = DNSQueryStatus.SUCCESS,
    domain: str = "example.com",
    record_type: DNSRecordType = DNSRecordType.A,
    ttl: int = 300,
) -> DNSQueryResult:
    records = tuple(
        DNSRecord(
            name=domain,
            record_type=record_type,
            value=value,
            ttl=ttl,
        )
        for value in values
    )

    return DNSQueryResult(
        domain=domain,
        resolver=resolver,
        record_type=record_type,
        status=status,
        records=records,
    )


def test_identical_responses_are_consistent() -> None:
    engine = DNSComparisonEngine()

    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", ("1.1.1.1",)),
    )

    comparison = engine.compare(results)

    assert comparison.status == DNSComparisonStatus.CONSISTENT
    assert comparison.resolver_count == 2
    assert comparison.matching_resolver_count == 2
    assert comparison.confidence == 1.0


def test_different_responses_are_inconsistent() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", ("2.2.2.2",)),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONSISTENT
    assert comparison.matching_resolver_count == 1
    assert comparison.confidence == 0.5


def test_record_order_and_ttl_are_ignored() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1", "2.2.2.2"), ttl=60),
        make_result("1.1.1.1", ("2.2.2.2", "1.1.1.1"), ttl=300),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.CONSISTENT
    assert comparison.confidence == 1.0


def test_duplicate_records_are_ignored() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1", "1.1.1.1")),
        make_result("1.1.1.1", ("1.1.1.1",)),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.CONSISTENT


def test_empty_successful_responses_are_consistent() -> None:
    results = (
        make_result("8.8.8.8"),
        make_result("1.1.1.1"),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.CONSISTENT
    assert comparison.matching_resolver_count == 2


def test_failures_are_excluded_from_comparison() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", ("1.1.1.1",)),
        make_result("9.9.9.9", status=DNSQueryStatus.TIMEOUT),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.CONSISTENT
    assert comparison.resolver_count == 3
    assert comparison.matching_resolver_count == 2
    assert comparison.confidence == 1.0


def test_one_success_is_inconclusive() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", status=DNSQueryStatus.NXDOMAIN),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONCLUSIVE
    assert comparison.matching_resolver_count == 0
    assert comparison.confidence == 0.0


def test_majority_matching_group() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", ("1.1.1.1",)),
        make_result("9.9.9.9", ("2.2.2.2",)),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONSISTENT
    assert comparison.matching_resolver_count == 2
    assert comparison.confidence == pytest.approx(2 / 3)


def test_empty_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        DNSComparisonEngine().compare(())


def test_duplicate_resolvers_are_rejected() -> None:
    results = (
        make_result("8.8.8.8"),
        make_result("8.8.8.8"),
    )

    with pytest.raises(ValueError):
        DNSComparisonEngine().compare(results)


def test_different_domains_are_rejected() -> None:
    results = (
        make_result("8.8.8.8", domain="example.com"),
        make_result("1.1.1.1", domain="other.com"),
    )

    with pytest.raises(ValueError):
        DNSComparisonEngine().compare(results)


def test_different_record_types_are_rejected() -> None:
    results = (
        make_result("8.8.8.8"),
        make_result("1.1.1.1", record_type=DNSRecordType.AAAA),
    )

    with pytest.raises(ValueError):
        DNSComparisonEngine().compare(results)


def test_non_tuple_input_is_rejected() -> None:
    with pytest.raises(TypeError):
        DNSComparisonEngine().compare([])


def test_invalid_result_is_rejected() -> None:
    with pytest.raises(TypeError):
        DNSComparisonEngine().compare(("invalid",))


def test_all_failures_are_inconclusive() -> None:
    results = (
        make_result("8.8.8.8", status=DNSQueryStatus.TIMEOUT),
        make_result("1.1.1.1", status=DNSQueryStatus.SERVFAIL),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONCLUSIVE
    assert comparison.resolver_count == 2
    assert comparison.matching_resolver_count == 0
    assert comparison.confidence == 0.0


def test_single_success_is_inconclusive() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONCLUSIVE
    assert comparison.resolver_count == 1
    assert comparison.matching_resolver_count == 0
    assert comparison.confidence == 0.0


def test_three_distinct_responses_have_one_matching_resolver() -> None:
    results = (
        make_result("8.8.8.8", ("1.1.1.1",)),
        make_result("1.1.1.1", ("2.2.2.2",)),
        make_result("9.9.9.9", ("3.3.3.3",)),
    )

    comparison = DNSComparisonEngine().compare(results)

    assert comparison.status == DNSComparisonStatus.INCONSISTENT
    assert comparison.matching_resolver_count == 1
    assert comparison.confidence == pytest.approx(1 / 3)

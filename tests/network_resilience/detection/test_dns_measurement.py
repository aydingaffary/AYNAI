"""Unit tests for DNS measurement engine."""

from unittest.mock import MagicMock, patch

import dns.exception
import dns.resolver
import pytest

from experiments.network_resilience.detection.dns_measurement import (
    DNSMeasurementEngine,
)
from experiments.network_resilience.detection.dns_models import (
    DNSQueryStatus,
    DNSRecordType,
)


def make_answer(address: str | None = "192.0.2.1") -> MagicMock:
    """Create a mocked DNS answer without network access."""
    answer = MagicMock()

    if address is None:
        answer.response.answer = []
        return answer

    record = MagicMock()
    record.to_text.return_value = address

    rrset = MagicMock()
    rrset.name = "example.com."
    rrset.rdtype.name = "A"
    rrset.ttl = 300
    rrset.__iter__.return_value = iter([record])

    answer.response.answer = [rrset]
    return answer


def test_default_configuration() -> None:
    engine = DNSMeasurementEngine()

    assert engine.timeout_seconds == 2.0
    assert engine.lifetime_seconds == 5.0


def test_custom_configuration() -> None:
    engine = DNSMeasurementEngine(
        timeout_seconds=1.5,
        lifetime_seconds=4.0,
    )

    assert engine.timeout_seconds == 1.5
    assert engine.lifetime_seconds == 4.0


@pytest.mark.parametrize(
    ("timeout", "lifetime", "exception"),
    [
        (True, 5.0, TypeError),
        ("2", 5.0, TypeError),
        (0, 5.0, ValueError),
        (-1, 5.0, ValueError),
        (float("nan"), 5.0, ValueError),
        (float("inf"), 5.0, ValueError),
        (2.0, False, TypeError),
        (2.0, 0, ValueError),
        (2.0, -1, ValueError),
        (2.0, float("nan"), ValueError),
        (2.0, float("inf"), ValueError),
        (5.0, 2.0, ValueError),
    ],
)
def test_invalid_configuration(
    timeout: object,
    lifetime: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        DNSMeasurementEngine(timeout, lifetime)


@patch("dns.resolver.Resolver")
def test_successful_query(mock_resolver_class: MagicMock) -> None:
    resolver = mock_resolver_class.return_value
    resolver.resolve.return_value = make_answer()

    engine = DNSMeasurementEngine()
    results = engine.query(
        domain="example.com",
        record_type=DNSRecordType.A,
        nameservers=("8.8.8.8",),
    )

    assert len(results) == 1

    result = results[0]

    assert result.domain == "example.com"
    assert result.resolver == "8.8.8.8"
    assert result.record_type == DNSRecordType.A
    assert result.status == DNSQueryStatus.SUCCESS
    assert result.error is None
    assert result.latency_ms is not None
    assert result.latency_ms >= 0

    assert len(result.records) == 1
    assert result.records[0].name == "example.com."
    assert result.records[0].record_type == DNSRecordType.A
    assert result.records[0].value == "192.0.2.1"
    assert result.records[0].ttl == 300


@patch("dns.resolver.Resolver")
def test_resolver_configuration(mock_resolver_class: MagicMock) -> None:
    resolver = mock_resolver_class.return_value
    resolver.resolve.return_value = make_answer()

    engine = DNSMeasurementEngine(
        timeout_seconds=1.0,
        lifetime_seconds=3.0,
    )

    engine.query(
        "example.com",
        DNSRecordType.A,
        ("1.1.1.1",),
    )

    mock_resolver_class.assert_called_once_with(configure=False)

    assert resolver.nameservers == ["1.1.1.1"]
    assert resolver.timeout == 1.0
    assert resolver.lifetime == 3.0

    resolver.resolve.assert_called_once_with(
        "example.com",
        "A",
        raise_on_no_answer=False,
        lifetime=3.0,
        search=False,
    )


@patch("dns.resolver.Resolver")
def test_successful_query_without_records(
    mock_resolver_class: MagicMock,
) -> None:
    resolver = mock_resolver_class.return_value
    resolver.resolve.return_value = make_answer(None)

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.AAAA,
        ("8.8.8.8",),
    )

    assert results[0].status == DNSQueryStatus.SUCCESS
    assert results[0].records == ()


@patch("dns.resolver.Resolver")
def test_multiple_independent_resolvers(
    mock_resolver_class: MagicMock,
) -> None:
    first_resolver = MagicMock()
    second_resolver = MagicMock()

    first_resolver.resolve.return_value = make_answer("192.0.2.1")
    second_resolver.resolve.return_value = make_answer("192.0.2.2")

    mock_resolver_class.side_effect = [
        first_resolver,
        second_resolver,
    ]

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8", "1.1.1.1"),
    )

    assert isinstance(results, tuple)
    assert len(results) == 2
    assert mock_resolver_class.call_count == 2

    assert results[0].resolver == "8.8.8.8"
    assert results[1].resolver == "1.1.1.1"

    assert results[0].records[0].value == "192.0.2.1"
    assert results[1].records[0].value == "192.0.2.2"


@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        (
            dns.resolver.NXDOMAIN(),
            DNSQueryStatus.NXDOMAIN,
        ),
        (
            dns.exception.Timeout(),
            DNSQueryStatus.TIMEOUT,
        ),
        (
            dns.resolver.NoNameservers(),
            DNSQueryStatus.ERROR,
        ),
        (
            dns.exception.DNSException(),
            DNSQueryStatus.ERROR,
        ),
        (
            OSError("Network unavailable"),
            DNSQueryStatus.ERROR,
        ),
    ],
)
@patch("dns.resolver.Resolver")
def test_query_failure(
    mock_resolver_class: MagicMock,
    failure: Exception,
    expected_status: DNSQueryStatus,
) -> None:
    resolver = mock_resolver_class.return_value
    resolver.resolve.side_effect = failure

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8",),
    )

    result = results[0]

    assert result.status == expected_status
    assert result.records == ()
    assert result.error is not None
    assert result.latency_ms is not None
    assert result.latency_ms >= 0


@patch("dns.resolver.Resolver")
def test_one_resolver_failure_does_not_stop_others(
    mock_resolver_class: MagicMock,
) -> None:
    failed_resolver = MagicMock()
    successful_resolver = MagicMock()

    failed_resolver.resolve.side_effect = dns.exception.Timeout()
    successful_resolver.resolve.return_value = make_answer()

    mock_resolver_class.side_effect = [
        failed_resolver,
        successful_resolver,
    ]

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8", "1.1.1.1"),
    )

    assert results[0].status == DNSQueryStatus.TIMEOUT
    assert results[1].status == DNSQueryStatus.SUCCESS


@pytest.mark.parametrize(
    ("domain", "record_type", "nameservers", "exception"),
    [
        (None, DNSRecordType.A, ("8.8.8.8",), TypeError),
        (123, DNSRecordType.A, ("8.8.8.8",), TypeError),
        ("", DNSRecordType.A, ("8.8.8.8",), ValueError),
        ("   ", DNSRecordType.A, ("8.8.8.8",), ValueError),
        ("example.com", "A", ("8.8.8.8",), TypeError),
        ("example.com", DNSRecordType.A, ["8.8.8.8"], TypeError),
        ("example.com", DNSRecordType.A, (), ValueError),
        ("example.com", DNSRecordType.A, (123,), TypeError),
        ("example.com", DNSRecordType.A, ("",), ValueError),
        ("example.com", DNSRecordType.A, ("   ",), ValueError),
        (
            "example.com",
            DNSRecordType.A,
            ("8.8.8.8", "8.8.8.8"),
            ValueError,
        ),
    ],
)
@patch("dns.resolver.Resolver")
def test_invalid_query_inputs(
    mock_resolver_class: MagicMock,
    domain: object,
    record_type: object,
    nameservers: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        DNSMeasurementEngine().query(
            domain,
            record_type,
            nameservers,
        )

    mock_resolver_class.assert_not_called()


def test_extract_records_skips_unsupported_record_types() -> None:
    answer = make_answer()

    unsupported = MagicMock()
    unsupported.rdtype.name = "UNSUPPORTED"

    answer.response.answer.append(unsupported)

    records = DNSMeasurementEngine._extract_records(answer)

    assert len(records) == 1
    assert records[0].record_type == DNSRecordType.A


@pytest.mark.parametrize(
    ("response_code", "expected_status"),
    [
        ("SERVFAIL", DNSQueryStatus.SERVFAIL),
        ("REFUSED", DNSQueryStatus.REFUSED),
    ],
)
@patch("dns.resolver.Resolver")
def test_no_nameservers_classifies_response_code(
    mock_resolver_class: MagicMock,
    response_code: str,
    expected_status: DNSQueryStatus,
) -> None:
    import dns.message

    resolver = mock_resolver_class.return_value
    request = dns.message.make_query("example.com", "A")

    resolver.resolve.side_effect = dns.resolver.NoNameservers(
        request=request,
        errors=[
            ("8.8.8.8", False, 53, response_code, None),
        ],
    )

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8",),
    )

    assert results[0].status == expected_status
    assert results[0].records == ()
    assert results[0].error is not None


@patch("dns.resolver.Resolver")
def test_no_nameservers_mixed_response_codes_remain_error(
    mock_resolver_class: MagicMock,
) -> None:
    import dns.message

    resolver = mock_resolver_class.return_value
    request = dns.message.make_query("example.com", "A")

    resolver.resolve.side_effect = dns.resolver.NoNameservers(
        request=request,
        errors=[
            ("8.8.8.8", False, 53, "SERVFAIL", None),
            ("1.1.1.1", False, 53, "REFUSED", None),
        ],
    )

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8",),
    )

    assert results[0].status == DNSQueryStatus.ERROR


@patch("dns.resolver.Resolver")
def test_no_nameservers_unknown_response_code_remains_error(
    mock_resolver_class: MagicMock,
) -> None:
    import dns.message

    resolver = mock_resolver_class.return_value
    request = dns.message.make_query("example.com", "A")

    resolver.resolve.side_effect = dns.resolver.NoNameservers(
        request=request,
        errors=[
            ("8.8.8.8", False, 53, "FORMERR", None),
        ],
    )

    results = DNSMeasurementEngine().query(
        "example.com",
        DNSRecordType.A,
        ("8.8.8.8",),
    )

    assert results[0].status == DNSQueryStatus.ERROR

"""Tests for TLS measurement data models."""

from dataclasses import FrozenInstanceError

import pytest

from experiments.network_resilience.detection.tls_models import (
    TLSProbeResult,
    TLSProbeStatus,
)

FINGERPRINT = "a" * 64


def make_result(**overrides):
    values = {
        "domain": "example.com",
        "port": 443,
        "vantage_point": "network-a",
        "status": TLSProbeStatus.SUCCESS,
    }
    values.update(overrides)
    return TLSProbeResult(**values)


def test_valid_tls_probe():
    result = make_result(
        certificate_fingerprint=FINGERPRINT,
        latency_ms=25.5,
    )

    assert result.status is TLSProbeStatus.SUCCESS
    assert result.certificate_fingerprint == FINGERPRINT


def test_valid_control_probe():
    result = make_result(is_control=True)

    assert result.is_control is True


def test_result_is_immutable():
    result = make_result()

    with pytest.raises(FrozenInstanceError):
        result.port = 80


@pytest.mark.parametrize(
    "status",
    list(TLSProbeStatus)[1:],
)
def test_failure_statuses(status):
    result = make_result(status=status, error="connection failed")

    assert result.status is status


@pytest.mark.parametrize(
    "domain",
    ["", "   ", None, 123],
)
def test_invalid_domain(domain):
    with pytest.raises(ValueError):
        make_result(domain=domain)


@pytest.mark.parametrize(
    "port",
    [0, 65536, True, 443.5, None],
)
def test_invalid_port(port):
    with pytest.raises(ValueError):
        make_result(port=port)


@pytest.mark.parametrize(
    "vantage_point",
    ["", " ", None],
)
def test_invalid_vantage_point(vantage_point):
    with pytest.raises(ValueError):
        make_result(vantage_point=vantage_point)


def test_invalid_status():
    with pytest.raises(TypeError):
        make_result(status="success")


def test_invalid_control_flag():
    with pytest.raises(TypeError):
        make_result(is_control=1)

@pytest.mark.parametrize(
    "fingerprint",
    ["a" * 63, "g" * 64, "A" * 64, "", None],
)
def test_fingerprint_validation(fingerprint):
    if fingerprint is None:
        assert make_result().certificate_fingerprint is None
    else:
        with pytest.raises(ValueError):
            make_result(certificate_fingerprint=fingerprint)


@pytest.mark.parametrize(
    "latency",
    [-1, float("inf"), float("nan"), True, "10"],
)
def test_invalid_latency(latency):
    with pytest.raises(ValueError):
        make_result(latency_ms=latency)


@pytest.mark.parametrize("latency", [0, 1, 25.5])
def test_valid_latency(latency):
    assert make_result(latency_ms=latency).latency_ms == latency


@pytest.mark.parametrize("error", ["", " ", 123])
def test_invalid_error(error):
    with pytest.raises(ValueError):
        make_result(error=error)


def test_success_cannot_contain_error():
    with pytest.raises(ValueError):
        make_result(error="unexpected error")


def test_failure_cannot_contain_fingerprint():
    with pytest.raises(ValueError):
        make_result(
            status=TLSProbeStatus.CERTIFICATE_ERROR,
            certificate_fingerprint=FINGERPRINT,
        )
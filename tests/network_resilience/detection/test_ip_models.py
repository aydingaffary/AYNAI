"""Tests for IP connectivity measurement models."""

from dataclasses import FrozenInstanceError

import pytest

from experiments.network_resilience.detection.ip_models import (
    IPProbeResult,
    IPProbeStatus,
)


def test_create_successful_probe() -> None:
    result = IPProbeResult(
        target_ip="8.8.8.8",
        port=443,
        vantage_point="local",
        status=IPProbeStatus.SUCCESS,
        latency_ms=25.5,
    )

    assert result.target_ip == "8.8.8.8"
    assert result.port == 443
    assert result.vantage_point == "local"
    assert result.status == IPProbeStatus.SUCCESS
    assert result.is_control is False
    assert result.latency_ms == 25.5
    assert result.error is None


def test_create_failed_probe() -> None:
    result = IPProbeResult(
        target_ip="1.1.1.1",
        port=443,
        vantage_point="local",
        status=IPProbeStatus.TIMEOUT,
        error="Connection timed out",
    )

    assert result.status == IPProbeStatus.TIMEOUT
    assert result.error == "Connection timed out"


def test_create_ipv6_control_probe() -> None:
    result = IPProbeResult(
        target_ip="2001:4860:4860::8888",
        port=53,
        vantage_point="reference",
        status=IPProbeStatus.SUCCESS,
        is_control=True,
    )

    assert result.is_control is True


def test_probe_result_is_immutable() -> None:
    result = IPProbeResult(
        target_ip="8.8.8.8",
        port=443,
        vantage_point="local",
        status=IPProbeStatus.SUCCESS,
    )

    with pytest.raises(FrozenInstanceError):
        result.port = 80


@pytest.mark.parametrize(
    "target_ip",
    ["", "invalid", "999.1.1.1", "example.com"],
)
def test_reject_invalid_ip(target_ip: str) -> None:
    with pytest.raises(ValueError):
        IPProbeResult(
            target_ip=target_ip,
            port=443,
            vantage_point="local",
            status=IPProbeStatus.SUCCESS,
        )


@pytest.mark.parametrize("port", [0, -1, 65536, True, 443.5])
def test_reject_invalid_port(port: int) -> None:
    with pytest.raises((TypeError, ValueError)):
        IPProbeResult(
            target_ip="8.8.8.8",
            port=port,
            vantage_point="local",
            status=IPProbeStatus.SUCCESS,
        )


@pytest.mark.parametrize("vantage_point", ["", "   "])
def test_reject_empty_vantage_point(vantage_point: str) -> None:
    with pytest.raises(ValueError):
        IPProbeResult(
            target_ip="8.8.8.8",
            port=443,
            vantage_point=vantage_point,
            status=IPProbeStatus.SUCCESS,
        )


@pytest.mark.parametrize("latency_ms", [-1, float("inf"), float("nan")])
def test_reject_invalid_latency(latency_ms: float) -> None:
    with pytest.raises(ValueError):
        IPProbeResult(
            target_ip="8.8.8.8",
            port=443,
            vantage_point="local",
            status=IPProbeStatus.SUCCESS,
            latency_ms=latency_ms,
        )


def test_reject_successful_probe_with_error() -> None:
    with pytest.raises(ValueError):
        IPProbeResult(
            target_ip="8.8.8.8",
            port=443,
            vantage_point="local",
            status=IPProbeStatus.SUCCESS,
            error="Unexpected error",
        )


def test_reject_empty_error() -> None:
    with pytest.raises(ValueError):
        IPProbeResult(
            target_ip="8.8.8.8",
            port=443,
            vantage_point="local",
            status=IPProbeStatus.ERROR,
            error="",
        )
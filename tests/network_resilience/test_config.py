"""Tests for network resilience configuration."""

from dataclasses import FrozenInstanceError

import pytest

from experiments.network_resilience.config import NetworkResilienceConfig


def test_default_configuration() -> None:
    config = NetworkResilienceConfig()

    assert config.probe_timeout_seconds == 5.0
    assert config.max_retries == 2
    assert config.latency_threshold_ms == 500.0
    assert config.packet_loss_threshold_pct == 10.0
    assert config.minimum_confidence == 0.8
    assert config.automatic_recovery is False


def test_custom_configuration() -> None:
    config = NetworkResilienceConfig(
        probe_timeout_seconds=10.0,
        max_retries=5,
        latency_threshold_ms=750.0,
        packet_loss_threshold_pct=20.0,
        minimum_confidence=0.9,
        automatic_recovery=True,
    )

    assert config.probe_timeout_seconds == 10.0
    assert config.max_retries == 5
    assert config.latency_threshold_ms == 750.0
    assert config.packet_loss_threshold_pct == 20.0
    assert config.minimum_confidence == 0.9
    assert config.automatic_recovery is True


def test_configuration_is_immutable() -> None:
    config = NetworkResilienceConfig()

    with pytest.raises(FrozenInstanceError):
        config.max_retries = 3  # type: ignore[misc]


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_probe_timeout(value: float) -> None:
    with pytest.raises(ValueError):
        NetworkResilienceConfig(probe_timeout_seconds=value)


@pytest.mark.parametrize("value", [-1, 1.5, True, "2"])
def test_invalid_max_retries(value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        NetworkResilienceConfig(max_retries=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_latency_threshold(value: float) -> None:
    with pytest.raises(ValueError):
        NetworkResilienceConfig(latency_threshold_ms=value)


@pytest.mark.parametrize("value", [-0.1, 100.1, float("inf"), float("nan")])
def test_invalid_packet_loss_threshold(value: float) -> None:
    with pytest.raises(ValueError):
        NetworkResilienceConfig(packet_loss_threshold_pct=value)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("inf"), float("nan")])
def test_invalid_minimum_confidence(value: float) -> None:
    with pytest.raises(ValueError):
        NetworkResilienceConfig(minimum_confidence=value)


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_invalid_automatic_recovery(value: object) -> None:
    with pytest.raises(TypeError):
        NetworkResilienceConfig(automatic_recovery=value)  # type: ignore[arg-type]


def test_boundary_values_are_accepted() -> None:
    config = NetworkResilienceConfig(
        max_retries=0,
        packet_loss_threshold_pct=0.0,
        minimum_confidence=1.0,
    )

    assert config.max_retries == 0
    assert config.packet_loss_threshold_pct == 0.0
    assert config.minimum_confidence == 1.0

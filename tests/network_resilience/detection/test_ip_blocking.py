"""Tests for the IP blocking detection engine."""

import pytest

from experiments.network_resilience.detection.ip_blocking import (
    IPBlockingDetectionEngine,
)
from experiments.network_resilience.detection.ip_models import (
    IPProbeResult,
    IPProbeStatus,
)
from experiments.network_resilience.models import (
    DetectionStatus,
    RestrictionType,
)


def probe(
    vantage: str,
    status: IPProbeStatus,
    control: bool = False,
) -> IPProbeResult:
    return IPProbeResult(
        target_ip="1.1.1.1" if control else "8.8.8.8",
        port=443,
        vantage_point=vantage,
        status=status,
        is_control=control,
    )


def test_all_targets_fail_with_successful_controls() -> None:
    engine = IPBlockingDetectionEngine()

    result = engine.detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.SUCCESS, True),
            probe("network_b", IPProbeStatus.TIMEOUT),
            probe("network_b", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.restriction_type == RestrictionType.IP_BLOCKING
    assert result.status == DetectionStatus.SUSPECTED
    assert result.confidence == 1.0


def test_all_targets_succeed() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.SUCCESS),
            probe("network_a", IPProbeStatus.SUCCESS, True),
            probe("network_b", IPProbeStatus.SUCCESS),
            probe("network_b", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.restriction_type == RestrictionType.UNKNOWN
    assert result.status == DetectionStatus.INCONCLUSIVE


def test_mixed_target_results() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.SUCCESS, True),
            probe("network_b", IPProbeStatus.SUCCESS),
            probe("network_b", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.restriction_type == RestrictionType.IP_BLOCKING
    assert result.status == DetectionStatus.SUSPECTED
    assert result.confidence == 0.5


def test_general_connectivity_failure_is_inconclusive() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.TIMEOUT, True),
            probe("network_b", IPProbeStatus.TIMEOUT),
            probe("network_b", IPProbeStatus.TIMEOUT, True),
        )
    )

    assert result.restriction_type == RestrictionType.UNKNOWN
    assert result.status == DetectionStatus.INCONCLUSIVE
    assert "Excluded vantage points: 2" in result.evidence


def test_single_valid_vantage_is_inconclusive() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.status == DetectionStatus.INCONCLUSIVE
    assert result.confidence == 0.0


def test_failed_controls_are_excluded() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.SUCCESS, True),
            probe("network_b", IPProbeStatus.TIMEOUT),
            probe("network_b", IPProbeStatus.SUCCESS, True),
            probe("network_c", IPProbeStatus.TIMEOUT),
            probe("network_c", IPProbeStatus.TIMEOUT, True),
        )
    )

    assert result.status == DetectionStatus.SUSPECTED
    assert result.confidence == 1.0
    assert "Excluded vantage points: 1" in result.evidence


def test_multiple_controls_allow_valid_vantage() -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", IPProbeStatus.TIMEOUT),
            probe("network_a", IPProbeStatus.TIMEOUT, True),
            IPProbeResult(
                target_ip="9.9.9.9",
                port=443,
                vantage_point="network_a",
                status=IPProbeStatus.SUCCESS,
                is_control=True,
            ),
            probe("network_b", IPProbeStatus.TIMEOUT),
            probe("network_b", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.status == DetectionStatus.SUSPECTED
    assert result.confidence == 1.0


def test_empty_results_are_rejected() -> None:
    with pytest.raises(ValueError):
        IPBlockingDetectionEngine().detect(())


def test_invalid_results_are_rejected() -> None:
    with pytest.raises(TypeError):
        IPBlockingDetectionEngine().detect("invalid")


def test_missing_control_is_rejected() -> None:
    with pytest.raises(ValueError):
        IPBlockingDetectionEngine().detect(
            (probe("network_a", IPProbeStatus.TIMEOUT),)
        )


def test_duplicate_target_probes_are_rejected() -> None:
    with pytest.raises(ValueError):
        IPBlockingDetectionEngine().detect(
            (
                probe("network_a", IPProbeStatus.TIMEOUT),
                probe("network_a", IPProbeStatus.TIMEOUT),
                probe("network_a", IPProbeStatus.SUCCESS, True),
            )
        )


def test_different_targets_are_rejected() -> None:
    with pytest.raises(ValueError):
        IPBlockingDetectionEngine().detect(
            (
                probe("network_a", IPProbeStatus.TIMEOUT),
                probe("network_a", IPProbeStatus.SUCCESS, True),
                IPProbeResult(
                    target_ip="4.4.4.4",
                    port=443,
                    vantage_point="network_b",
                    status=IPProbeStatus.TIMEOUT,
                ),
                probe("network_b", IPProbeStatus.SUCCESS, True),
            )
        )
@pytest.mark.parametrize(
    "failure_status",
    [
        IPProbeStatus.REFUSED,
        IPProbeStatus.UNREACHABLE,
        IPProbeStatus.ERROR,
    ],
)
def test_non_timeout_failures_are_inconclusive(
    failure_status: IPProbeStatus,
) -> None:
    result = IPBlockingDetectionEngine().detect(
        (
            probe("network_a", failure_status),
            probe("network_a", IPProbeStatus.SUCCESS, True),
            probe("network_b", failure_status),
            probe("network_b", IPProbeStatus.SUCCESS, True),
        )
    )

    assert result.restriction_type == RestrictionType.UNKNOWN
    assert result.status == DetectionStatus.INCONCLUSIVE
    assert result.confidence == 0.0
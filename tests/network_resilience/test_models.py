"""Tests for network resilience data models."""

from dataclasses import FrozenInstanceError

import pytest

from experiments.network_resilience.models import (
    ConnectivityStatus,
    DetectionResult,
    DetectionStatus,
    NetworkPath,
    ProbeResult,
    RecoveryResult,
    RestrictionType,
)


class TestEnums:
    def test_restriction_types(self):
        assert RestrictionType.DNS_INTERFERENCE.value == "DNS_INTERFERENCE"
        assert RestrictionType.UNKNOWN.value == "UNKNOWN"

    def test_connectivity_statuses(self):
        assert ConnectivityStatus.ONLINE.value == "ONLINE"
        assert ConnectivityStatus.OFFLINE.value == "OFFLINE"

    def test_detection_statuses(self):
        assert DetectionStatus.CONFIRMED.value == "CONFIRMED"
        assert DetectionStatus.INCONCLUSIVE.value == "INCONCLUSIVE"


class TestProbeResult:
    def test_valid_probe(self):
        result = ProbeResult(
            probe_type="TCP",
            target="example.com:443",
            success=True,
            latency_ms=45.5,
        )

        assert result.success is True
        assert result.latency_ms == 45.5

    def test_failed_probe(self):
        result = ProbeResult(
            probe_type="DNS",
            target="example.com",
            success=False,
            error="Resolution timeout",
        )

        assert result.success is False
        assert result.error == "Resolution timeout"

    @pytest.mark.parametrize("field", ["probe_type", "target"])
    def test_empty_required_string(self, field):
        values = {
            "probe_type": "TCP",
            "target": "example.com",
            "success": True,
        }
        values[field] = " "

        with pytest.raises(ValueError):
            ProbeResult(**values)

    def test_invalid_success_type(self):
        with pytest.raises(TypeError):
            ProbeResult("TCP", "example.com", 1)

    @pytest.mark.parametrize("latency", [-1, float("inf"), float("nan")])
    def test_invalid_latency(self, latency):
        with pytest.raises(ValueError):
            ProbeResult("TCP", "example.com", True, latency_ms=latency)

    def test_successful_probe_cannot_contain_error(self):
        with pytest.raises(ValueError):
            ProbeResult(
                "TCP",
                "example.com",
                True,
                error="Unexpected error",
            )


class TestDetectionResult:
    def test_confirmed_detection(self):
        result = DetectionResult(
            restriction_type=RestrictionType.DNS_INTERFERENCE,
            status=DetectionStatus.CONFIRMED,
            confidence=0.95,
            evidence=("Inconsistent DNS responses",),
        )

        assert result.is_confirmed is True

    def test_suspected_detection(self):
        result = DetectionResult(
            restriction_type=RestrictionType.IP_BLOCKING,
            status=DetectionStatus.SUSPECTED,
            confidence=0.65,
        )

        assert result.is_confirmed is False

    def test_inconclusive_detection(self):
        result = DetectionResult(
            restriction_type=RestrictionType.UNKNOWN,
            status=DetectionStatus.INCONCLUSIVE,
            confidence=0.2,
        )

        assert result.is_confirmed is False

    @pytest.mark.parametrize("confidence", [-0.1, 1.1, float("inf"), float("nan")])
    def test_invalid_confidence(self, confidence):
        with pytest.raises(ValueError):
            DetectionResult(
                RestrictionType.UNKNOWN,
                DetectionStatus.INCONCLUSIVE,
                confidence,
            )

    def test_boolean_confidence_is_invalid(self):
        with pytest.raises(TypeError):
            DetectionResult(
                RestrictionType.UNKNOWN,
                DetectionStatus.INCONCLUSIVE,
                True,
            )

    def test_unknown_restriction_cannot_be_confirmed(self):
        with pytest.raises(ValueError):
            DetectionResult(
                RestrictionType.UNKNOWN,
                DetectionStatus.CONFIRMED,
                0.99,
            )

    def test_evidence_must_be_tuple(self):
        with pytest.raises(TypeError):
            DetectionResult(
                RestrictionType.DNS_INTERFERENCE,
                DetectionStatus.SUSPECTED,
                0.7,
                evidence=["DNS mismatch"],
            )

    def test_evidence_items_must_not_be_empty(self):
        with pytest.raises(ValueError):
            DetectionResult(
                RestrictionType.DNS_INTERFERENCE,
                DetectionStatus.SUSPECTED,
                0.7,
                evidence=("",),
            )


class TestNetworkPath:
    def test_valid_network_path(self):
        path = NetworkPath(
            path_id="direct-1",
            transport="DIRECT",
            available=True,
            latency_ms=35.0,
            packet_loss_pct=0.5,
        )

        assert path.available is True
        assert path.packet_loss_pct == 0.5

    def test_optional_metrics(self):
        path = NetworkPath(
            path_id="proxy-1",
            transport="SOCKS5",
            available=True,
        )

        assert path.latency_ms is None
        assert path.packet_loss_pct is None

    def test_packet_loss_cannot_exceed_100(self):
        with pytest.raises(ValueError):
            NetworkPath(
                "direct-1",
                "DIRECT",
                True,
                packet_loss_pct=100.1,
            )

    def test_negative_latency_is_invalid(self):
        with pytest.raises(ValueError):
            NetworkPath(
                "direct-1",
                "DIRECT",
                True,
                latency_ms=-1,
            )


class TestRecoveryResult:
    def test_successful_recovery(self):
        result = RecoveryResult(
            success=True,
            attempts=2,
            duration_seconds=3.5,
            message="Connectivity restored.",
            selected_path_id="proxy-1",
        )

        assert result.success is True
        assert result.selected_path_id == "proxy-1"

    def test_failed_recovery(self):
        result = RecoveryResult(
            success=False,
            attempts=3,
            duration_seconds=10.0,
            message="No available path.",
        )

        assert result.success is False
        assert result.selected_path_id is None

    def test_success_requires_selected_path(self):
        with pytest.raises(ValueError):
            RecoveryResult(
                success=True,
                attempts=1,
                duration_seconds=1.0,
                message="Restored.",
            )

    def test_success_requires_attempt(self):
        with pytest.raises(ValueError):
            RecoveryResult(
                success=True,
                attempts=0,
                duration_seconds=1.0,
                message="Restored.",
                selected_path_id="direct-1",
            )

    def test_negative_attempts_are_invalid(self):
        with pytest.raises(ValueError):
            RecoveryResult(
                success=False,
                attempts=-1,
                duration_seconds=1.0,
                message="Failed.",
            )


def test_models_are_immutable():
    result = ProbeResult("TCP", "example.com", True)

    with pytest.raises(FrozenInstanceError):
        result.success = False

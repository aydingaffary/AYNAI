"""Evidence-based IP blocking detection engine."""

from __future__ import annotations

from collections import defaultdict

from experiments.network_resilience.detection.ip_models import (
    IPProbeResult,
    IPProbeStatus,
)
from experiments.network_resilience.models import (
    DetectionResult,
    DetectionStatus,
    RestrictionType,
)


class IPBlockingDetectionEngine:
    """Detect possible IP blocking using target and control probes."""

    def detect(
        self,
        results: tuple[IPProbeResult, ...],
    ) -> DetectionResult:
        """Analyze previously collected connectivity measurements."""

        if not isinstance(results, tuple):
            raise TypeError("results must be a tuple.")

        if not results:
            raise ValueError("results must not be empty.")

        if not all(
            isinstance(result, IPProbeResult)
            for result in results
        ):
            raise TypeError("All results must be IPProbeResult.")

        targets = {
            (result.target_ip, result.port)
            for result in results
            if not result.is_control
        }

        if len(targets) != 1:
            raise ValueError(
                "Results must contain exactly one target IP and port."
            )

        probes_by_vantage: dict[str, list[IPProbeResult]] = defaultdict(list)

        for result in results:
            probes_by_vantage[result.vantage_point].append(result)

        target_successes = 0
        target_timeouts = 0
        excluded_vantages = 0
        inconclusive_vantages = 0

        for probes in probes_by_vantage.values():
            target_probes = [
                probe for probe in probes if not probe.is_control
            ]

            control_probes = [
                probe for probe in probes if probe.is_control
            ]

            if len(target_probes) != 1:
                raise ValueError(
                    "Each vantage point must contain one target probe."
                )

            if not control_probes:
                raise ValueError(
                    "Each vantage point must contain a control probe."
                )

            if not any(
                probe.status == IPProbeStatus.SUCCESS
                for probe in control_probes
            ):
                excluded_vantages += 1
                continue

            target_status = target_probes[0].status

            if target_status == IPProbeStatus.SUCCESS:
                target_successes += 1
            elif target_status == IPProbeStatus.TIMEOUT:
                target_timeouts += 1
            else:
                inconclusive_vantages += 1

        valid_vantages = target_successes + target_timeouts

        evidence = (
            f"Valid vantage points: {valid_vantages}",
            f"Target successes: {target_successes}",
            f"Target timeouts: {target_timeouts}",
            f"Inconclusive vantage points: {inconclusive_vantages}",
            f"Excluded vantage points: {excluded_vantages}",
        )

        if inconclusive_vantages > 0 or valid_vantages < 2:
            return DetectionResult(
                restriction_type=RestrictionType.UNKNOWN,
                status=DetectionStatus.INCONCLUSIVE,
                confidence=0.0,
                evidence=evidence,
            )

        if target_timeouts > 0:
            return DetectionResult(
                restriction_type=RestrictionType.IP_BLOCKING,
                status=DetectionStatus.SUSPECTED,
                confidence=target_timeouts / valid_vantages,
                evidence=evidence,
            )

        return DetectionResult(
            restriction_type=RestrictionType.UNKNOWN,
            status=DetectionStatus.INCONCLUSIVE,
            confidence=0.0,
            evidence=evidence,
        )
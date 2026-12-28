
"""Detect DNS anomalies from measurement and comparison results."""

from __future__ import annotations

from collections import Counter

from experiments.network_resilience.detection.dns_models import (
    DNSAnomaly,
    DNSAnomalyType,
    DNSComparison,
    DNSComparisonStatus,
    DNSQueryResult,
    DNSQueryStatus,
)


class DNSAnomalyDetectionEngine:
    """Identify observable DNS anomalies without attributing censorship."""

    def detect(
        self,
        results: tuple[DNSQueryResult, ...],
        comparison: DNSComparison,
    ) -> DNSAnomaly:
        """Analyze DNS query outcomes and their comparison."""
        if not isinstance(results, tuple):
            raise TypeError("results must be a tuple.")

        if not results:
            raise ValueError("results must not be empty.")

        if any(not isinstance(result, DNSQueryResult) for result in results):
            raise TypeError("results must contain DNSQueryResult instances.")

        if not isinstance(comparison, DNSComparison):
            raise TypeError("comparison must be a DNSComparison.")

        domain = results[0].domain
        record_type = results[0].record_type

        if any(result.domain != domain for result in results):
            raise ValueError("All results must have the same domain.")

        if any(result.record_type != record_type for result in results):
            raise ValueError("All results must have the same record type.")

        if comparison.domain != domain:
            raise ValueError("Comparison domain does not match results.")

        if comparison.record_type != record_type:
            raise ValueError("Comparison record type does not match results.")

        if comparison.resolver_count != len(results):
            raise ValueError("Comparison resolver count does not match results.")

        if len({result.resolver for result in results}) != len(results):
            raise ValueError("Resolvers must be unique.")

        counts = Counter(result.status for result in results)
        total = len(results)
        successes = counts[DNSQueryStatus.SUCCESS]

        evidence = tuple(
            f"{status.value}: {counts[status]}/{total}"
            for status in DNSQueryStatus
            if counts[status]
        )

        if comparison.status == DNSComparisonStatus.INCONSISTENT:
            return DNSAnomaly(
                domain=domain,
                anomaly_type=DNSAnomalyType.RESPONSE_INCONSISTENCY,
                confidence=comparison.confidence,
                evidence=evidence,
            )

        if counts[DNSQueryStatus.TIMEOUT] == total:
            return DNSAnomaly(
                domain=domain,
                anomaly_type=DNSAnomalyType.TIMEOUT,
                confidence=1.0,
                evidence=evidence,
            )

        if counts[DNSQueryStatus.NXDOMAIN] == total:
            return DNSAnomaly(
                domain=domain,
                anomaly_type=DNSAnomalyType.INCONCLUSIVE,
                confidence=0.0,
                evidence=evidence + (
    			(
        			"All resolvers returned NXDOMAIN; "
        			"domain existence was not independently verified."
    			),
			),
            )

        if comparison.status == DNSComparisonStatus.CONSISTENT:
            return DNSAnomaly(
                domain=domain,
                anomaly_type=DNSAnomalyType.NONE,
                confidence=0.0,
                evidence=evidence,
            )

        if successes:
            return DNSAnomaly(
                domain=domain,
                anomaly_type=DNSAnomalyType.INCONCLUSIVE,
                confidence=0.0,
                evidence=evidence,
            )

        return DNSAnomaly(
            domain=domain,
            anomaly_type=DNSAnomalyType.RESOLUTION_FAILURE,
            confidence=1.0,
            evidence=evidence,
        )

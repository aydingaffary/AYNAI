"""Compare DNS responses collected from independent resolvers."""

from __future__ import annotations

from collections import Counter

from experiments.network_resilience.detection.dns_models import (
    DNSComparison,
    DNSComparisonStatus,
    DNSQueryResult,
    DNSQueryStatus,
    DNSRecordType,
)


class DNSComparisonEngine:
    """Compare normalized DNS responses without inferring censorship."""

    def compare(
        self,
        results: tuple[DNSQueryResult, ...],
    ) -> DNSComparison:
        """Compare successful responses for one domain and record type."""
        if not isinstance(results, tuple):
            raise TypeError("results must be a tuple.")

        if not results:
            raise ValueError("results must not be empty.")

        if any(not isinstance(result, DNSQueryResult) for result in results):
            raise TypeError("results must contain DNSQueryResult instances.")

        first = results[0]

        if any(result.domain != first.domain for result in results):
            raise ValueError("All results must have the same domain.")

        if any(result.record_type != first.record_type for result in results):
            raise ValueError("All results must have the same record type.")

        resolvers = [result.resolver for result in results]
        if len(set(resolvers)) != len(resolvers):
            raise ValueError("Resolvers must be unique.")

        successful = [
            result
            for result in results
            if result.status == DNSQueryStatus.SUCCESS
        ]

        if len(successful) < 2:
            return DNSComparison(
                domain=first.domain,
                record_type=first.record_type,
                status=DNSComparisonStatus.INCONCLUSIVE,
                resolver_count=len(results),
                matching_resolver_count=0,
                confidence=0.0,
            )

        signatures = Counter(
            self._signature(result)
            for result in successful
        )

        matching_count = max(signatures.values())

        status = (
            DNSComparisonStatus.CONSISTENT
            if len(signatures) == 1
            else DNSComparisonStatus.INCONSISTENT
        )

        return DNSComparison(
            domain=first.domain,
            record_type=first.record_type,
            status=status,
            resolver_count=len(results),
            matching_resolver_count=matching_count,
            confidence=matching_count / len(successful),
        )

    @staticmethod
    def _signature(
        result: DNSQueryResult,
    ) -> frozenset[tuple[str, DNSRecordType, str]]:
        """Build a signature independent of record order and TTL."""
        return frozenset(
            (record.name, record.record_type, record.value)
            for record in result.records
        )

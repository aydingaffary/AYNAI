"""DNS measurement using independent DNS resolvers."""

from __future__ import annotations

import math
import time

import dns.exception
import dns.resolver

from experiments.network_resilience.detection.dns_models import (
    DNSQueryResult,
    DNSQueryStatus,
    DNSRecord,
    DNSRecordType,
)


class DNSMeasurementEngine:
    """Collect DNS responses from independently configured resolvers."""

    def __init__(
        self,
        timeout_seconds: float = 2.0,
        lifetime_seconds: float = 5.0,
    ) -> None:
        self._validate_positive_number(
            "timeout_seconds", timeout_seconds
        )
        self._validate_positive_number(
            "lifetime_seconds", lifetime_seconds
        )

        if lifetime_seconds < timeout_seconds:
            raise ValueError(
                "lifetime_seconds must be greater than or equal "
                "to timeout_seconds."
            )

        self.timeout_seconds = timeout_seconds
        self.lifetime_seconds = lifetime_seconds

    @staticmethod
    def _validate_positive_number(
        name: str,
        value: float,
    ) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")

        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")

    @staticmethod
    def _normalize_record_type(
        record_type: DNSRecordType,
    ) -> str:
        if not isinstance(record_type, DNSRecordType):
            raise TypeError("record_type must be a DNSRecordType.")

        return record_type.value

    @staticmethod
    def _extract_records(
        answer: dns.resolver.Answer,
    ) -> tuple[DNSRecord, ...]:
        """Convert DNS answer sections into immutable DNS records."""

        records: list[DNSRecord] = []

        for rrset in answer.response.answer:
            try:
                record_type = DNSRecordType(rrset.rdtype.name)
            except ValueError:
                continue

            for item in rrset:
                records.append(
                    DNSRecord(
                        name=str(rrset.name),
                        record_type=record_type,
                        value=item.to_text(),
                        ttl=rrset.ttl,
                    )
                )

        return tuple(records)

    def query(
        self,
        domain: str,
        record_type: DNSRecordType,
        nameservers: tuple[str, ...],
    ) -> tuple[DNSQueryResult, ...]:
        """Query a domain against each independently specified resolver."""

        if not isinstance(domain, str):
            raise TypeError("domain must be a string.")

        if not domain.strip():
            raise ValueError("domain must not be empty.")

        query_type = self._normalize_record_type(record_type)

        if not isinstance(nameservers, tuple):
            raise TypeError("nameservers must be a tuple.")

        if not nameservers:
            raise ValueError("At least one DNS resolver is required.")

        for nameserver in nameservers:
            if not isinstance(nameserver, str):
                raise TypeError("Each nameserver must be a string.")
            if not nameserver.strip():
                raise ValueError("Nameserver addresses must not be empty.")

        if len(set(nameservers)) != len(nameservers):
            raise ValueError("Nameservers must be unique.")

        results: list[DNSQueryResult] = []

        for nameserver in nameservers:
            result = self._query_one(
                domain=domain,
                record_type=record_type,
                nameserver=nameserver,
                query_type=query_type,
            )
            results.append(result)

        return tuple(results)

    def _query_one(
        self,
        domain: str,
        record_type: DNSRecordType,
        nameserver: str,
        query_type: str,
    ) -> DNSQueryResult:
        """Execute one DNS query against one resolver."""

        resolver = dns.resolver.Resolver(configure=False)
        resolver.nameservers = [nameserver]
        resolver.timeout = self.timeout_seconds
        resolver.lifetime = self.lifetime_seconds

        started_at = time.perf_counter()

        try:
            answer = resolver.resolve(
                domain,
                query_type,
                raise_on_no_answer=False,
                lifetime=self.lifetime_seconds,
                search=False,
            )

            records = self._extract_records(answer)

            return DNSQueryResult(
                domain=domain,
                resolver=nameserver,
                record_type=record_type,
                status=DNSQueryStatus.SUCCESS,
                records=records,
                latency_ms=(time.perf_counter() - started_at) * 1000,
            )

        except dns.resolver.NXDOMAIN:
            return self._failure_result(
                domain,
                record_type,
                nameserver,
                DNSQueryStatus.NXDOMAIN,
                "Domain does not exist (NXDOMAIN).",
                started_at,
            )

        except dns.exception.Timeout:
            return self._failure_result(
                domain,
                record_type,
                nameserver,
                DNSQueryStatus.TIMEOUT,
                "DNS query timed out.",
                started_at,
            )

        except dns.resolver.NoNameservers as exc:
            errors = exc.kwargs.get("errors", [])
            error_codes = {
                error[3]
                for error in errors
                if len(error) > 3
            }

            status = DNSQueryStatus.ERROR

            if error_codes == {"SERVFAIL"}:
                status = DNSQueryStatus.SERVFAIL
            elif error_codes == {"REFUSED"}:
                status = DNSQueryStatus.REFUSED

            return self._failure_result(
                domain,
                record_type,
                nameserver,
                status,
                f"No usable DNS nameserver response: {exc}",
                started_at,
            )

        except dns.exception.DNSException as exc:
            return self._failure_result(
                domain,
                record_type,
                nameserver,
                DNSQueryStatus.ERROR,
                f"DNS error: {exc}",
                started_at,
            )

        except OSError as exc:
            return self._failure_result(
                domain,
                record_type,
                nameserver,
                DNSQueryStatus.ERROR,
                f"Network error: {exc}",
                started_at,
            )

    @staticmethod
    def _failure_result(
        domain: str,
        record_type: DNSRecordType,
        nameserver: str,
        status: DNSQueryStatus,
        error: str,
        started_at: float,
    ) -> DNSQueryResult:
        """Build a standardized failed query result."""

        return DNSQueryResult(
            domain=domain,
            resolver=nameserver,
            record_type=record_type,
            status=status,
            latency_ms=(time.perf_counter() - started_at) * 1000,
            error=error,
        )

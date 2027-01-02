"""TLS connectivity measurement engine."""

import hashlib
import socket
import ssl
import time

from experiments.network_resilience.detection.tls_models import (
    TLSProbeResult,
    TLSProbeStatus,
)


class TLSMeasurementEngine:
    """Measure TCP and TLS connectivity to remote endpoints."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        verify_certificates: bool = True,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
            or not isinstance(timeout_seconds, float | int)
        ):
            raise ValueError(
                "timeout_seconds must be a positive number"
            )

        if not isinstance(verify_certificates, bool):
            raise TypeError(
                "verify_certificates must be a boolean"
            )

        self.timeout_seconds = float(timeout_seconds)
        self.verify_certificates = verify_certificates

    def measure(
        self,
        domain: str,
        port: int = 443,
        vantage_point: str = "local",
        is_control: bool = False,
    ) -> TLSProbeResult:
        """Perform TCP and TLS connectivity measurements."""

        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a non-empty string")

        if (
            not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise ValueError("port must be between 1 and 65535")

        if (
            not isinstance(vantage_point, str)
            or not vantage_point.strip()
        ):
            raise ValueError(
                "vantage_point must be a non-empty string"
            )

        if not isinstance(is_control, bool):
            raise TypeError("is_control must be a boolean")

        started = time.perf_counter()

        def elapsed_ms() -> float:
            return (time.perf_counter() - started) * 1000

        try:
            raw_socket = socket.create_connection(
                (domain, port),
                timeout=self.timeout_seconds,
            )
        except TimeoutError as exc:
            return TLSProbeResult(
                domain=domain,
                port=port,
                vantage_point=vantage_point,
                status=TLSProbeStatus.TIMEOUT,
                is_control=is_control,
                latency_ms=elapsed_ms(),
                error=str(exc) or "TCP connection timed out",
            )
        except OSError as exc:
            return TLSProbeResult(
                domain=domain,
                port=port,
                vantage_point=vantage_point,
                status=TLSProbeStatus.TCP_FAILURE,
                is_control=is_control,
                latency_ms=elapsed_ms(),
                error=str(exc),
            )

        try:
            context = (
                ssl.create_default_context()
                if self.verify_certificates
                else ssl._create_unverified_context()
            )

            try:
                with context.wrap_socket(
                    raw_socket,
                    server_hostname=domain,
                ) as tls_socket:
                    certificate = tls_socket.getpeercert(
                        binary_form=True
                    )
                    fingerprint = (
                        hashlib.sha256(certificate).hexdigest()
                        if certificate
                        else None
                    )

                    return TLSProbeResult(
                        domain=domain,
                        port=port,
                        vantage_point=vantage_point,
                        status=TLSProbeStatus.SUCCESS,
                        is_control=is_control,
                        certificate_fingerprint=fingerprint,
                        latency_ms=elapsed_ms(),
                    )

            except ssl.SSLCertVerificationError as exc:
                return TLSProbeResult(
                    domain=domain,
                    port=port,
                    vantage_point=vantage_point,
                    status=TLSProbeStatus.CERTIFICATE_ERROR,
                    is_control=is_control,
                    latency_ms=elapsed_ms(),
                    error=str(exc),
                )

            except ssl.SSLError as exc:
                return TLSProbeResult(
                    domain=domain,
                    port=port,
                    vantage_point=vantage_point,
                    status=TLSProbeStatus.HANDSHAKE_FAILURE,
                    is_control=is_control,
                    latency_ms=elapsed_ms(),
                    error=str(exc),
                )

            except (TimeoutError, OSError) as exc:
                return TLSProbeResult(
                    domain=domain,
                    port=port,
                    vantage_point=vantage_point,
                    status=TLSProbeStatus.ERROR,
                    is_control=is_control,
                    latency_ms=elapsed_ms(),
                    error=str(exc),
                )

        finally:
            raw_socket.close()
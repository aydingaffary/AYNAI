"""Deterministic network QoS condition profiles for Edge AI telemetry."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS


@dataclass(frozen=True)
class NetworkProfile:
    """Multiplicative and additive QoS adjustments."""

    latency_multiplier: float = 1.0
    latency_addition_ms: float = 0.0
    jitter_multiplier: float = 1.0
    jitter_addition_ms: float = 0.0
    packet_loss_multiplier: float = 1.0
    packet_loss_addition_pct: float = 0.0
    throughput_multiplier: float = 1.0


NETWORK_PROFILES = {
    "normal": NetworkProfile(),
    "congestion": NetworkProfile(
        latency_multiplier=2.0,
        latency_addition_ms=20.0,
        jitter_multiplier=2.0,
        jitter_addition_ms=5.0,
        packet_loss_multiplier=2.0,
        packet_loss_addition_pct=1.0,
        throughput_multiplier=0.65,
    ),
    "high_latency": NetworkProfile(
        latency_multiplier=1.5,
        latency_addition_ms=100.0,
    ),
    "lossy_link": NetworkProfile(
        packet_loss_multiplier=5.0,
        packet_loss_addition_pct=2.0,
    ),
    "bandwidth_limited": NetworkProfile(
        throughput_multiplier=0.25,
    ),
}


def apply_network_conditions(
    data: pd.DataFrame,
    profile: str,
) -> pd.DataFrame:
    """Apply a network profile without modifying the input DataFrame."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if data.empty:
        raise ValueError("data must not be empty")

    if not isinstance(profile, str) or profile not in NETWORK_PROFILES:
        raise ValueError(
            f"profile must be one of {tuple(NETWORK_PROFILES)}"
        )

    required_columns = {"timestamp", *FEATURE_COLUMNS}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = data.copy(deep=True)
    settings = NETWORK_PROFILES[profile]

    result["latency_ms"] = (
        result["latency_ms"] * settings.latency_multiplier
        + settings.latency_addition_ms
    )

    result["jitter_ms"] = (
        result["jitter_ms"] * settings.jitter_multiplier
        + settings.jitter_addition_ms
    )

    result["packet_loss_pct"] = (
        result["packet_loss_pct"] * settings.packet_loss_multiplier
        + settings.packet_loss_addition_pct
    ).clip(upper=100.0)

    result["throughput_mbps"] = (
        result["throughput_mbps"] * settings.throughput_multiplier
    )

    return result
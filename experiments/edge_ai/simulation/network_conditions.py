"""Deterministic network QoS condition profiles for Edge AI telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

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


def apply_network_schedule(
    data: pd.DataFrame,
    schedule: list[dict],
) -> pd.DataFrame:
    """Apply non-overlapping network profiles to end-exclusive intervals."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if data.empty:
        raise ValueError("data must not be empty")

    if not isinstance(schedule, list) or not schedule:
        raise ValueError("schedule must be a non-empty list")

    required_columns = {"timestamp", *FEATURE_COLUMNS}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    validated = []

    for position, item in enumerate(schedule):
        if not isinstance(item, dict):
            raise TypeError(
                f"Schedule entry {position} must be a dictionary"
            )

        required_keys = {"profile", "start_index", "end_index"}

        if set(item) != required_keys:
            raise ValueError(
                f"Schedule entry {position} must contain exactly "
                f"{sorted(required_keys)}"
            )

        profile = item["profile"]
        start = item["start_index"]
        end = item["end_index"]

        if not isinstance(profile, str) or profile not in NETWORK_PROFILES:
            raise ValueError(
                f"Invalid profile in schedule entry {position}"
            )

        for name, value in (
            ("start_index", start),
            ("end_index", end),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} in schedule entry {position} must be an integer"
                )

        if start < 0 or end <= start or end > len(data):
            raise ValueError(
                f"Invalid interval [{start}, {end}) "
                f"in schedule entry {position}"
            )

        validated.append((start, end, profile))

    validated.sort(key=lambda item: item[0])

    for previous, current in pairwise(validated):
        if current[0] < previous[1]:
            raise ValueError("Network schedule intervals must not overlap")

    result = data.copy(deep=True)

    for start, end, profile in validated:
        segment = apply_network_conditions(
            data.iloc[start:end].copy(deep=True),
            profile,
        )

        for column in FEATURE_COLUMNS:
            result.iloc[
                start:end,
                result.columns.get_loc(column),
            ] = segment[column].to_numpy()

    return result

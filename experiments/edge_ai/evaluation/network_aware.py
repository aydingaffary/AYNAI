
"""Network-aware evaluation utilities for Edge AI experiments."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from experiments.edge_ai.simulation.network_conditions import (
    apply_network_schedule,
)

NETWORK_FEATURES = (
    "latency_ms",
    "jitter_ms",
    "packet_loss_pct",
    "throughput_mbps",
)


@dataclass(frozen=True)
class NetworkAwareResult:
    """Results of applying network conditions to an evaluation dataset."""

    baseline: pd.DataFrame
    network_affected: pd.DataFrame
    qos_summary: pd.DataFrame


class NetworkAwareEvaluator:
    """Evaluate the effect of network QoS conditions on Edge AI telemetry."""

    def evaluate(
        self,
        data: pd.DataFrame,
        schedule: list[dict],
    ) -> NetworkAwareResult:
        """Apply a network schedule and summarize its effect."""

        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        if data.empty:
            raise ValueError("data must not be empty")

        baseline = data.copy(deep=True)

        network_affected = apply_network_schedule(
            baseline,
            schedule,
        )

        summary_rows = []

        for feature in NETWORK_FEATURES:
            baseline_mean = float(baseline[feature].mean())
            affected_mean = float(network_affected[feature].mean())

            absolute_change = affected_mean - baseline_mean

            relative_change = (
                (absolute_change / baseline_mean) * 100
                if baseline_mean != 0
                else None
            )

            summary_rows.append(
                {
                    "feature": feature,
                    "baseline_mean": baseline_mean,
                    "affected_mean": affected_mean,
                    "absolute_change": absolute_change,
                    "relative_change_pct": relative_change,
                }
            )

        qos_summary = pd.DataFrame(summary_rows)

        return NetworkAwareResult(
            baseline=baseline,
            network_affected=network_affected,
            qos_summary=qos_summary,
        )

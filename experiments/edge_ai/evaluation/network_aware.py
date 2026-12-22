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
    """Results of applying network conditions to one evaluation dataset."""

    baseline: pd.DataFrame
    network_affected: pd.DataFrame
    qos_summary: pd.DataFrame
    segment_summary: pd.DataFrame


@dataclass(frozen=True)
class NetworkAwareSeedResult:
    """Network-aware evaluation result for one experiment seed."""

    seed: int
    result: NetworkAwareResult


@dataclass(frozen=True)
class NetworkAwareReport:
    """Aggregated network-aware evaluation across experiment seeds."""

    seed_results: tuple[NetworkAwareSeedResult, ...]

    @property
    def seeds_evaluated(self) -> tuple[int, ...]:
        """Return the seeds with successfully completed evaluations."""

        return tuple(item.seed for item in self.seed_results)

    @property
    def results_by_seed(self) -> dict[int, NetworkAwareResult]:
        """Return individual evaluation results indexed by seed."""

        return {
            item.seed: item.result
            for item in self.seed_results
        }


class NetworkAwareEvaluator:
    """Evaluate the effect of network QoS conditions on Edge AI telemetry."""

    def evaluate(
        self,
        data: pd.DataFrame,
        schedule: list[dict],
    ) -> NetworkAwareResult:
        """Apply a network schedule and summarize its overall and segment effects."""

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

        segment_rows = []

        for segment_id, segment in enumerate(schedule):
            start = segment["start_index"]
            end = segment["end_index"]

            baseline_segment = baseline.iloc[start:end]
            affected_segment = network_affected.iloc[start:end]

            for feature in NETWORK_FEATURES:
                baseline_mean = float(
                    baseline_segment[feature].mean()
                )
                affected_mean = float(
                    affected_segment[feature].mean()
                )

                absolute_change = affected_mean - baseline_mean

                relative_change = (
                    (absolute_change / baseline_mean) * 100
                    if baseline_mean != 0
                    else None
                )

                segment_rows.append(
                    {
                        "segment_id": segment_id,
                        "profile": segment["profile"],
                        "start_index": start,
                        "end_index": end,
                        "start_timestamp": baseline_segment[
                            "timestamp"
                        ].iloc[0],
                        "end_timestamp": baseline_segment[
                            "timestamp"
                        ].iloc[-1],
                        "record_count": len(baseline_segment),
                        "feature": feature,
                        "baseline_mean": baseline_mean,
                        "affected_mean": affected_mean,
                        "absolute_change": absolute_change,
                        "relative_change_pct": relative_change,
                    }
                )

        segment_summary = pd.DataFrame(segment_rows)

        return NetworkAwareResult(
            baseline=baseline,
            network_affected=network_affected,
            qos_summary=qos_summary,
            segment_summary=segment_summary,
        )

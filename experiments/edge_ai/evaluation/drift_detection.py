
"""Window-based distribution drift evaluation for Edge AI telemetry.

Detection uses evaluation_base as the reference distribution.
Ground-truth events are used only for scoring, never for detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS


@dataclass(frozen=True)
class DriftDetectionConfig:
    window_size: int = 60
    step_size: int = 30
    psi_threshold: float = 0.20
    wasserstein_threshold: float = 0.50
    psi_bins: int = 10
    epsilon: float = 1e-8

    def __post_init__(self):
        for name in ("window_size", "step_size", "psi_bins"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        for name in ("psi_threshold", "wasserstein_threshold", "epsilon"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number.")

        if self.psi_bins < 2:
            raise ValueError("psi_bins must be at least 2.")


@dataclass(frozen=True)
class WindowDriftResult:
    start_index: int
    end_index: int
    detected: bool
    drifted_features: tuple[str, ...]
    psi_by_feature: dict[str, float]
    wasserstein_by_feature: dict[str, float]


@dataclass(frozen=True)
class ScenarioDriftResult:
    seed: int
    scenario: str
    sample_count: int
    window_count: int
    detected_window_count: int
    event_count: int
    detected_event_count: int
    detection_rate: float | None
    false_alarm_rate: float | None
    mean_detection_delay_samples: float | None
    windows: tuple[WindowDriftResult, ...]


@dataclass(frozen=True)
class SeedDriftResult:
    seed: int
    scenarios: dict[str, ScenarioDriftResult]


@dataclass(frozen=True)
class DriftDetectionReport:
    config: DriftDetectionConfig
    seeds_evaluated: int
    results: tuple[SeedDriftResult, ...]
    aggregate_metrics: dict[str, dict[str, float | int | None]]


class DriftDetectionEvaluator:
    """Detect feature-distribution shifts using sliding windows."""

    def __init__(self, config: DriftDetectionConfig | None = None):
        self.config = config or DriftDetectionConfig()

    @staticmethod
    def _validated_values(frame: pd.DataFrame, name: str) -> np.ndarray:
        missing = [
            column for column in FEATURE_COLUMNS
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                f"{name} is missing required features: {missing}"
            )

        values = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(
            dtype=np.float64
        )

        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one row.")

        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} contains non-finite feature values."
            )

        return values

    def _psi(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Population Stability Index using reference quantile bins."""

        quantiles = np.linspace(
            0.0, 1.0, self.config.psi_bins + 1
        )

        edges = np.unique(
            np.quantile(reference, quantiles)
        )

        if edges.size < 2:
            return (
                0.0
                if np.allclose(current, reference[0])
                else float("inf")
            )

        edges[0] = -np.inf
        edges[-1] = np.inf

        ref_counts = np.histogram(
            reference, bins=edges
        )[0].astype(np.float64)

        cur_counts = np.histogram(
            current, bins=edges
        )[0].astype(np.float64)

        ref_pct = np.clip(
            ref_counts / reference.size,
            self.config.epsilon,
            None,
        )

        cur_pct = np.clip(
            cur_counts / current.size,
            self.config.epsilon,
            None,
        )

        return float(
            np.sum(
                (cur_pct - ref_pct)
                * np.log(cur_pct / ref_pct)
            )
        )

    @staticmethod
    def _wasserstein_1d(
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """Exact empirical 1-D Wasserstein distance without SciPy."""

        points = np.unique(
            np.concatenate((reference, current))
        )

        if points.size < 2:
            return 0.0

        grid = points[:-1]

        ref_sorted = np.sort(reference)
        cur_sorted = np.sort(current)

        ref_cdf = (
            np.searchsorted(ref_sorted, grid, side="right")
            / ref_sorted.size
        )

        cur_cdf = (
            np.searchsorted(cur_sorted, grid, side="right")
            / cur_sorted.size
        )

        return float(
            np.sum(
                np.abs(ref_cdf - cur_cdf)
                * np.diff(points)
            )
        )

    def _normalized_wasserstein(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        scale = float(np.std(reference))

        distance = self._wasserstein_1d(
            reference, current
        )

        if scale <= self.config.epsilon:
            return (
                0.0
                if distance <= self.config.epsilon
                else float("inf")
            )

        return distance / scale

    def _score_windows(
        self,
        reference: np.ndarray,
        evaluation: np.ndarray,
    ) -> tuple[WindowDriftResult, ...]:

        size = self.config.window_size
        step = self.config.step_size

        if evaluation.shape[0] < size:
            raise ValueError(
                f"Evaluation data has {evaluation.shape[0]} rows; "
                f"window_size={size} requires at least {size}."
            )

        results = []

        for start in range(
            0,
            evaluation.shape[0] - size + 1,
            step,
        ):
            end = start + size
            current = evaluation[start:end]

            psi = {}
            wasserstein = {}
            drifted = []

            for index, feature in enumerate(FEATURE_COLUMNS):
                ref_feature = reference[:, index]
                cur_feature = current[:, index]

                psi_value = self._psi(
                    ref_feature, cur_feature
                )

                wasserstein_value = (
                    self._normalized_wasserstein(
                        ref_feature, cur_feature
                    )
                )

                psi[feature] = psi_value
                wasserstein[feature] = wasserstein_value

                if (
                    psi_value >= self.config.psi_threshold
                    or wasserstein_value
                    >= self.config.wasserstein_threshold
                ):
                    drifted.append(feature)

            results.append(
                WindowDriftResult(
                    start_index=start,
                    end_index=end,
                    detected=bool(drifted),
                    drifted_features=tuple(drifted),
                    psi_by_feature=psi,
                    wasserstein_by_feature=wasserstein,
                )
            )

        return tuple(results)

    @staticmethod
    def _scenario_events(
        events: pd.DataFrame,
        scenario: str,
        sample_count: int,
    ) -> list[tuple[int, int]]:

        required = {
            "scenario",
            "start_index",
            "end_index",
        }

        missing = required.difference(events.columns)

        if missing:
            raise ValueError(
                f"events is missing required columns: "
                f"{sorted(missing)}"
            )

        selected = events.loc[
            events["scenario"].eq(scenario)
        ]

        intervals = []

        for row in selected.itertuples(index=False):
            start = int(row.start_index)
            end = int(row.end_index)

            if (
                start < 0
                or end <= start
                or end > sample_count
            ):
                raise ValueError(
                    f"Invalid event interval for {scenario}: "
                    f"[{start}, {end})."
                )

            intervals.append((start, end))

        return intervals

    def evaluate_scenario(
        self,
        *,
        seed: int,
        scenario: str,
        reference_frame: pd.DataFrame,
        evaluation_frame: pd.DataFrame,
        events: pd.DataFrame,
    ) -> ScenarioDriftResult:

        reference = self._validated_values(
            reference_frame, "reference_frame"
        )

        evaluation = self._validated_values(
            evaluation_frame, "evaluation_frame"
        )

        windows = self._score_windows(
            reference, evaluation
        )

        intervals = self._scenario_events(
            events,
            scenario,
            evaluation.shape[0],
        )

        detected_events = 0
        delays = []
        positive_window_indices = set()

        for event_start, event_end in intervals:

            overlapping = [
                (index, window)
                for index, window in enumerate(windows)
                if (
                    window.start_index < event_end
                    and window.end_index > event_start
                )
            ]

            positive_window_indices.update(
                index for index, _ in overlapping
            )

            detections = [
                window
                for _, window in overlapping
                if window.detected
            ]

            if detections:
                detected_events += 1

                first_detection = min(
                    window.start_index
                    for window in detections
                )

                delays.append(
                    max(0, first_detection - event_start)
                )

        negative_indices = (
            set(range(len(windows)))
            - positive_window_indices
        )

        false_alarms = sum(
            windows[index].detected
            for index in negative_indices
        )

        false_alarm_rate = (
            float(false_alarms / len(negative_indices))
            if negative_indices
            else None
        )

        detection_rate = (
            float(detected_events / len(intervals))
            if intervals
            else None
        )

        mean_delay = (
            float(np.mean(delays))
            if delays
            else None
        )

        return ScenarioDriftResult(
            seed=seed,
            scenario=scenario,
            sample_count=evaluation.shape[0],
            window_count=len(windows),
            detected_window_count=sum(
                window.detected for window in windows
            ),
            event_count=len(intervals),
            detected_event_count=detected_events,
            detection_rate=detection_rate,
            false_alarm_rate=false_alarm_rate,
            mean_detection_delay_samples=mean_delay,
            windows=windows,
        )

    def evaluate_seed(self, dataset: Any) -> SeedDriftResult:

        reference = dataset.evaluation_base

        scenarios = {
            scenario: self.evaluate_scenario(
                seed=int(dataset.seed),
                scenario=scenario,
                reference_frame=reference,
                evaluation_frame=frame,
                events=dataset.events,
            )
            for scenario, frame in dataset.evaluation.items()
        }

        return SeedDriftResult(
            seed=int(dataset.seed),
            scenarios=scenarios,
        )

    def evaluate(
        self,
        seed_datasets: Iterable[Any],
    ) -> DriftDetectionReport:

        datasets = list(seed_datasets)

        seeds = [
            int(dataset.seed)
            for dataset in datasets
        ]

        if len(seeds) != len(set(seeds)):
            raise ValueError(
                "seed_datasets contains duplicate seeds."
            )

        results = tuple(
            self.evaluate_seed(dataset)
            for dataset in datasets
        )

        scenario_names = sorted({
            name
            for result in results
            for name in result.scenarios
        })

        aggregate = {}

        for scenario in scenario_names:

            scenario_results = [
                result.scenarios[scenario]
                for result in results
                if scenario in result.scenarios
            ]

            metrics = {
                "seed_count": len(scenario_results)
            }

            for metric in (
                "detection_rate",
                "false_alarm_rate",
                "mean_detection_delay_samples",
            ):

                values = [
                    getattr(result, metric)
                    for result in scenario_results
                    if getattr(result, metric) is not None
                ]

                metrics[f"{metric}_mean"] = (
                    float(np.mean(values))
                    if values else None
                )

                metrics[f"{metric}_std"] = (
                    float(np.std(values, ddof=0))
                    if values else None
                )

            aggregate[scenario] = metrics

        return DriftDetectionReport(
            config=self.config,
            seeds_evaluated=len(results),
            results=results,
            aggregate_metrics=aggregate,
        )

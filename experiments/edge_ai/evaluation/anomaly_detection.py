
"""Unsupervised anomaly detection evaluation for Edge AI telemetry."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from experiments.edge_ai.config import SCENARIO_NAMES
from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS


@dataclass(frozen=True)
class AnomalyDetectionConfig:
    """Configuration for the Isolation Forest evaluator."""

    target_false_positive_rate: float = 0.05
    n_estimators: int = 200
    max_samples: int | float | str = "auto"
    random_state_offset: int = 0
    n_jobs: int | None = -1

    def validate(self) -> None:
        """Validate model and calibration parameters."""
        if (
            isinstance(self.target_false_positive_rate, bool)
            or not isinstance(self.target_false_positive_rate, (int, float))
            or not math.isfinite(self.target_false_positive_rate)
            or not 0 < self.target_false_positive_rate < 1
        ):
            raise ValueError(
                "target_false_positive_rate must be a finite number in (0, 1)"
            )

        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, int)
            or self.n_estimators <= 0
        ):
            raise ValueError("n_estimators must be a positive integer")

        if self.max_samples != "auto":
            if isinstance(self.max_samples, bool):
                raise ValueError("max_samples must be 'auto', a positive "
                                 "integer, or a float in (0, 1]")

            if isinstance(self.max_samples, int):
                if self.max_samples <= 0:
                    raise ValueError("max_samples must be positive")
            elif isinstance(self.max_samples, float):
                if not math.isfinite(self.max_samples) or not (
                    0 < self.max_samples <= 1
                ):
                    raise ValueError("float max_samples must be in (0, 1]")
            else:
                raise ValueError(
                    "max_samples must be 'auto', a positive integer, "
                    "or a float in (0, 1]"
                )

        if (
            isinstance(self.random_state_offset, bool)
            or not isinstance(self.random_state_offset, int)
            or self.random_state_offset < 0
        ):
            raise ValueError(
                "random_state_offset must be a non-negative integer"
            )

        if self.n_jobs is not None and (
            isinstance(self.n_jobs, bool)
            or not isinstance(self.n_jobs, int)
            or self.n_jobs == 0
        ):
            raise ValueError("n_jobs must be a non-zero integer or None")


@dataclass(frozen=True)
class ScenarioEvaluation:
    """Evaluation metrics for one seed and scenario."""

    seed: int
    scenario: str
    sample_count: int
    anomaly_count: int
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    pr_auc: float | None
    roc_auc: float | None
    inference_time_ms_per_sample: float


@dataclass
class SeedEvaluationResult:
    """Evaluation results for one experiment seed."""

    seed: int
    calibration_threshold: float
    calibration_false_positive_rate: float
    scenarios: dict[str, ScenarioEvaluation] = field(
        default_factory=dict
    )


@dataclass
class AnomalyDetectionReport:
    """Aggregated results across experiment seeds."""

    config: AnomalyDetectionConfig
    seeds_evaluated: int
    results: list[SeedEvaluationResult] = field(default_factory=list)
    aggregate_metrics: dict = field(default_factory=dict)


class AnomalyDetectionEvaluator:
    """Train and evaluate an Isolation Forest anomaly detector."""

    METRIC_NAMES = (
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "pr_auc",
        "roc_auc",
        "inference_time_ms_per_sample",
    )

    def __init__(
        self,
        config: AnomalyDetectionConfig | None = None,
    ) -> None:
        self.config = config or AnomalyDetectionConfig()
        self.config.validate()
        self.feature_columns = FEATURE_COLUMNS
        self.model: IsolationForest | None = None
        self.calibration_threshold: float | None = None
        self.current_seed: int | None = None

    def _extract_features(
        self,
        data: pd.DataFrame,
        description: str,
    ) -> np.ndarray:
        """Extract only the six approved numeric telemetry features."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"{description} must be a pandas DataFrame")

        if data.empty:
            raise ValueError(f"{description} must not be empty")

        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(
                f"{description} is missing features: {sorted(missing)}"
            )

        try:
            features = data.loc[:, list(self.feature_columns)].to_numpy(
                dtype=np.float64
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{description} contains non-numeric features"
            ) from exc

        if not np.isfinite(features).all():
            raise ValueError(
                f"{description} contains missing or non-finite features"
            )

        return features

    def fit(
        self,
        training_data: pd.DataFrame,
        calibration_data: pd.DataFrame,
        seed: int,
    ) -> float:
        """Train on normal training data and calibrate the threshold."""
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise ValueError("seed must be a non-negative integer")

        random_state = seed + self.config.random_state_offset
        if random_state > 2**32 - 1:
            raise ValueError("seed-derived random_state exceeds uint32 range")

        training_features = self._extract_features(
            training_data,
            "Training data",
        )
        calibration_features = self._extract_features(
            calibration_data,
            "Calibration data",
        )

        self.model = IsolationForest(
            n_estimators=self.config.n_estimators,
            max_samples=self.config.max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=self.config.n_jobs,
        )

        self.model.fit(training_features)

        calibration_scores = -self.model.score_samples(
            calibration_features
        )

        # The higher quantile and strict '>' decision ensure that
        # calibration FPR does not exceed the requested empirical target.
        self.calibration_threshold = float(
            np.quantile(
                calibration_scores,
                1.0 - self.config.target_false_positive_rate,
                method="higher",
            )
        )

        self.current_seed = seed
        return self.calibration_threshold

    def _predict_scores(self, features: np.ndarray) -> np.ndarray:
        """Return anomaly scores, where higher values mean more anomalous."""
        if self.model is None:
            raise RuntimeError("The model must be fitted before prediction")

        return -self.model.score_samples(features)

    def evaluate_scenario(
        self,
        evaluation_data: pd.DataFrame,
        ground_truth: pd.DataFrame,
        scenario: str,
    ) -> ScenarioEvaluation:
        """Evaluate the fitted model on one labeled scenario."""
        if self.model is None or self.calibration_threshold is None:
            raise RuntimeError(
                "The model must be fitted and calibrated before evaluation"
            )

        if self.current_seed is None:
            raise RuntimeError("No experiment seed is associated with the model")

        if scenario not in SCENARIO_NAMES:
            raise ValueError(f"Unsupported scenario: {scenario}")

        features = self._extract_features(
            evaluation_data,
            f"Evaluation data for {scenario}",
        )

        if not isinstance(ground_truth, pd.DataFrame):
            raise TypeError("Ground truth must be a pandas DataFrame")

        if "is_anomaly" not in ground_truth.columns:
            raise ValueError("Ground truth is missing is_anomaly")

        if len(ground_truth) != len(features):
            raise ValueError(
                f"Ground truth length mismatch for scenario {scenario}"
            )

        labels = ground_truth["is_anomaly"].to_numpy()

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                f"Ground truth labels must be binary for {scenario}"
            )

        labels = labels.astype(np.int8)

        started_at = time.perf_counter()
        scores = self._predict_scores(features)
        elapsed_seconds = time.perf_counter() - started_at

        predictions = (
            scores > self.calibration_threshold
        ).astype(np.int8)

        tn, fp, fn, tp = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = float(
            precision_score(labels, predictions, zero_division=0)
        )
        recall = float(
            recall_score(labels, predictions, zero_division=0)
        )
        f1 = float(
            f1_score(labels, predictions, zero_division=0)
        )

        negative_count = int(np.sum(labels == 0))
        fpr = (
            float(fp / negative_count)
            if negative_count
            else 0.0
        )

        pr_auc_value = None
        roc_auc_value = None

        # Ranking metrics are undefined when only one class is present.
        if np.unique(labels).size == 2:
            precision_curve, recall_curve, _ = precision_recall_curve(
                labels,
                scores,
            )
            pr_auc_value = float(
                auc(recall_curve, precision_curve)
            )
            roc_auc_value = float(
                roc_auc_score(labels, scores)
            )

        return ScenarioEvaluation(
            seed=self.current_seed,
            scenario=scenario,
            sample_count=len(labels),
            anomaly_count=int(np.sum(labels)),
            true_positive=int(tp),
            false_positive=int(fp),
            true_negative=int(tn),
            false_negative=int(fn),
            precision=precision,
            recall=recall,
            f1_score=f1,
            false_positive_rate=fpr,
            pr_auc=pr_auc_value,
            roc_auc=roc_auc_value,
            inference_time_ms_per_sample=(
                elapsed_seconds * 1000.0 / len(features)
            ),
        )

    def evaluate_seed(self, seed_dataset) -> SeedEvaluationResult:
        """Fit and evaluate all scenarios for one loaded seed."""
        required_attributes = (
            "seed",
            "training",
            "calibration",
            "evaluation",
            "ground_truth",
        )
        if any(
            not hasattr(seed_dataset, attribute)
            for attribute in required_attributes
        ):
            raise TypeError("seed_dataset does not match the SeedDataset interface")

        seed = seed_dataset.seed

        self.fit(
            training_data=seed_dataset.training,
            calibration_data=seed_dataset.calibration,
            seed=seed,
        )

        if self.calibration_threshold is None:
            raise RuntimeError("Calibration did not produce a threshold")

        calibration_features = self._extract_features(
            seed_dataset.calibration,
            "Calibration data",
        )
        calibration_scores = self._predict_scores(calibration_features)

        calibration_fpr = float(
            np.mean(calibration_scores > self.calibration_threshold)
        )

        missing_scenarios = (
            set(SCENARIO_NAMES) - set(seed_dataset.evaluation)
        ) | (
            set(SCENARIO_NAMES) - set(seed_dataset.ground_truth)
        )
        if missing_scenarios:
            raise ValueError(
                f"Seed {seed} is missing scenarios: "
                f"{sorted(missing_scenarios)}"
            )

        result = SeedEvaluationResult(
            seed=seed,
            calibration_threshold=self.calibration_threshold,
            calibration_false_positive_rate=calibration_fpr,
        )

        for scenario in SCENARIO_NAMES:
            result.scenarios[scenario] = self.evaluate_scenario(
                evaluation_data=seed_dataset.evaluation[scenario],
                ground_truth=seed_dataset.ground_truth[scenario],
                scenario=scenario,
            )

        return result

    def evaluate(
        self,
        seed_datasets: Iterable,
    ) -> AnomalyDetectionReport:
        """Evaluate all supplied seeds and aggregate scenario metrics."""
        results = []
        seen_seeds = set()

        for seed_dataset in seed_datasets:
            seed = seed_dataset.seed

            if seed in seen_seeds:
                raise ValueError(f"Duplicate seed: {seed}")

            seen_seeds.add(seed)
            results.append(self.evaluate_seed(seed_dataset))

        if not results:
            raise ValueError("At least one seed dataset is required")

        aggregate_metrics = {}

        for scenario in SCENARIO_NAMES:
            aggregate_metrics[scenario] = {}

            for metric_name in self.METRIC_NAMES:
                values = [
                    getattr(seed_result.scenarios[scenario], metric_name)
                    for seed_result in results
                ]
                valid_values = [
                    value for value in values if value is not None
                ]

                aggregate_metrics[scenario][metric_name] = {
                    "mean": (
                        float(np.mean(valid_values))
                        if valid_values else None
                    ),
                    "std": (
                        float(np.std(valid_values, ddof=1))
                        if len(valid_values) > 1 else (
                            0.0 if valid_values else None
                        )
                    ),
                    "count": len(valid_values),
                }

        return AnomalyDetectionReport(
            config=self.config,
            seeds_evaluated=len(results),
            results=results,
            aggregate_metrics=aggregate_metrics,
        )

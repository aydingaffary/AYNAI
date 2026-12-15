
"""Unsupervised anomaly detection evaluation for Edge AI telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field

from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS


@dataclass(frozen=True)
class AnomalyDetectionConfig:
    """Configuration for the Isolation Forest evaluator."""

    contamination: float = 0.05
    target_false_positive_rate: float = 0.05
    n_estimators: int = 200
    max_samples: int | float | str = "auto"
    random_state_offset: int = 0
    n_jobs: int = -1

    def validate(self) -> None:
        """Validate model and calibration parameters."""
        if not 0 < self.contamination <= 0.5:
            raise ValueError("contamination must be in (0, 0.5]")

        if not 0 < self.target_false_positive_rate < 1:
            raise ValueError(
                "target_false_positive_rate must be in (0, 1)"
            )

        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, int)
            or self.n_estimators <= 0
        ):
            raise ValueError("n_estimators must be a positive integer")

        if (
            isinstance(self.random_state_offset, bool)
            or not isinstance(self.random_state_offset, int)
            or self.random_state_offset < 0
        ):
            raise ValueError(
                "random_state_offset must be a non-negative integer"
            )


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
    inference_time_ms: float


@dataclass
class SeedEvaluationResult:
    """Evaluation results for one experiment seed."""

    seed: int
    calibration_threshold: float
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

    def __init__(
        self,
        config: AnomalyDetectionConfig | None = None,
    ) -> None:
        self.config = config or AnomalyDetectionConfig()
        self.config.validate()
        self.feature_columns = FEATURE_COLUMNS

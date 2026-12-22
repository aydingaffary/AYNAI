"""Orchestration of reproducible Edge AI experiments."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

from experiments.edge_ai.config import (
    DEFAULT_BASELINE,
    DEFAULT_CONFIG,
    ExperimentConfig,
    TelemetryBaseline,
)
from experiments.edge_ai.evaluation.anomaly_detection import (
    AnomalyDetectionEvaluator,
    AnomalyDetectionReport,
)
from experiments.edge_ai.evaluation.drift_detection import (
    DriftDetectionEvaluator,
    DriftDetectionReport,
)
from experiments.edge_ai.evaluation.network_aware import (
    NetworkAwareEvaluator,
    NetworkAwareReport,
    NetworkAwareSeedResult,
)
from experiments.edge_ai.inspection.auditor import GroundTruthAuditor
from experiments.edge_ai.inspection.loader import DatasetLoader
from experiments.edge_ai.inspection.models import (
    GroundTruthAuditReport,
    InspectionStatus,
    ManifestValidationResult,
    SeedDataset,
    StructuralInspectionReport,
)
from experiments.edge_ai.inspection.structural import StructuralInspector
from experiments.edge_ai.pipeline.dataset_builder import (
    DatasetBuildReport,
    build_datasets,
)


@dataclass(frozen=True)
class ExperimentReport:
    """Aggregated result of a complete Edge AI experiment run."""

    status: InspectionStatus
    mode: str
    output_dir: Path
    build_report: DatasetBuildReport | None
    manifest_report: ManifestValidationResult | None
    structural_report: StructuralInspectionReport | None
    audit_report: GroundTruthAuditReport | None
    anomaly_report: AnomalyDetectionReport | None
    drift_report: DriftDetectionReport | None
    network_report: NetworkAwareReport | None
    seeds_loaded: tuple[int, ...]
    loading_errors: tuple[str, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    started_at: str
    duration_seconds: float


class ExperimentOrchestrator:
    """Coordinate dataset preparation, loading, inspection, and evaluation."""

    VALID_MODES = ("existing", "build")

    def __init__(
        self,
        dataset_dir: str | Path,
        config: ExperimentConfig = DEFAULT_CONFIG,
        baseline: TelemetryBaseline = DEFAULT_BASELINE,
    ) -> None:
        if not isinstance(dataset_dir, (str, Path)):
            raise TypeError("dataset_dir must be a string or Path.")

        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig.")

        if not isinstance(baseline, TelemetryBaseline):
            raise TypeError("baseline must be a TelemetryBaseline.")

        config.validate()

        self.dataset_dir = Path(dataset_dir).resolve()
        self.config = config
        self.baseline = baseline

    @staticmethod
    def _aggregate_status(
        statuses: tuple[InspectionStatus, ...],
        *,
        has_errors: bool,
    ) -> InspectionStatus:
        """Aggregate stage results using severity precedence."""

        if has_errors or InspectionStatus.FAIL in statuses:
            return InspectionStatus.FAIL

        if InspectionStatus.WARNING in statuses:
            return InspectionStatus.WARNING

        if InspectionStatus.PASS in statuses:
            return InspectionStatus.PASS

        return InspectionStatus.NOT_APPLICABLE

    @staticmethod
    def _exception_message(stage: str, exc: Exception) -> str:
        return f"{stage} failed: {type(exc).__name__}: {exc}"

    def run(
        self,
        mode: Literal["existing", "build"] = "existing",
        *,
        overwrite: bool = False,
        evaluate_anomalies: bool = False,
        evaluate_drift: bool = False,
        evaluate_network: bool = False,
        network_schedule: list[dict] | None = None,
    ) -> ExperimentReport:
        """Run the experiment and preserve reports from completed stages."""

        if mode not in self.VALID_MODES:
            raise ValueError(
                f"mode must be one of {self.VALID_MODES}; got {mode!r}."
            )

        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean.")

        if not isinstance(evaluate_anomalies, bool):
            raise TypeError("evaluate_anomalies must be a boolean.")

        if not isinstance(evaluate_drift, bool):
            raise TypeError("evaluate_drift must be a boolean.")

        if not isinstance(evaluate_network, bool):
            raise TypeError("evaluate_network must be a boolean.")

        if evaluate_network:
            if not isinstance(network_schedule, list):
                raise TypeError(
                    "network_schedule must be a list when "
                    "evaluate_network is enabled."
                )

            if not network_schedule:
                raise ValueError(
                    "network_schedule must not be empty when "
                    "evaluate_network is enabled."
                )

            if not all(isinstance(segment, dict) for segment in network_schedule):
                raise TypeError(
                    "every network_schedule entry must be a dictionary."
                )

        started_at = datetime.now(UTC).isoformat()
        start_time = perf_counter()

        build_report = None
        manifest_report = None
        structural_report = None
        audit_report = None
        anomaly_report = None
        drift_report = None
        network_report = None

        seeds_loaded: list[int] = []
        loading_errors: list[str] = []
        errors: list[str] = []
        warnings: list[str] = []
        statuses: list[InspectionStatus] = []

        def make_report() -> ExperimentReport:
            duration = perf_counter() - start_time

            status = self._aggregate_status(
                tuple(statuses),
                has_errors=bool(errors or loading_errors),
            )

            return ExperimentReport(
                status=status,
                mode=mode,
                output_dir=self.dataset_dir,
                build_report=build_report,
                manifest_report=manifest_report,
                structural_report=structural_report,
                audit_report=audit_report,
                anomaly_report=anomaly_report,
                drift_report=drift_report,
                network_report=network_report,
                seeds_loaded=tuple(seeds_loaded),
                loading_errors=tuple(loading_errors),
                errors=tuple(errors),
                warnings=tuple(warnings),
                started_at=started_at,
                duration_seconds=duration,
            )

        # Stage 1: Build datasets when explicitly requested.
        if mode == "build":
            try:
                build_report = build_datasets(
                    self.dataset_dir,
                    config=self.config,
                    baseline=self.baseline,
                    overwrite=overwrite,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(self._exception_message("Dataset build", exc))
                statuses.append(InspectionStatus.FAIL)
                return make_report()

        # Stage 2: Create one manifest snapshot.
        try:
            loader = DatasetLoader(
                self.dataset_dir,
                experiment_config=self.config,
                validation_mode="audit",
            )
            snapshot = loader.prepare_manifest(check_files=True)
            manifest_report = snapshot.validation
        except Exception as exc:  # noqa: BLE001
            errors.append(
                self._exception_message("Manifest preparation", exc)
            )
            statuses.append(InspectionStatus.FAIL)
            return make_report()

        statuses.append(manifest_report.status)
        warnings.extend(manifest_report.warnings)
        errors.extend(manifest_report.errors)

        if not snapshot.is_valid:
            return make_report()

        # Stage 3: Load seeds independently, reusing the same snapshot.
        loaded_datasets: list[SeedDataset] = []

        for seed in self.config.seeds:
            try:
                dataset = loader.load_seed_dataset(
                    seed,
                    snapshot=snapshot,
                )
                loaded_datasets.append(dataset)
                seeds_loaded.append(seed)
            except Exception as exc:  # noqa: BLE001
                loading_errors.append(
                    self._exception_message(f"Seed {seed} loading", exc)
                )

        # Stage 4: Structural inspection.
        structural_inspector = StructuralInspector(
            loader,
            experiment_config=self.config,
        )

        try:
            structural_report = structural_inspector.inspect_datasets(
                tuple(loaded_datasets)
            )
            statuses.append(structural_report.status)
            errors.extend(structural_report.errors)
            warnings.extend(structural_report.warnings)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                self._exception_message("Structural inspection", exc)
            )
            statuses.append(InspectionStatus.FAIL)

        # Stage 5: Ground Truth and event metadata audit.
        # Audit is independent of the structural inspection outcome.
        try:
            auditor = GroundTruthAuditor()
            audit_manifest = snapshot.manifest

            audit_report = auditor.audit(
                tuple(loaded_datasets),
                audit_manifest,
            )
            statuses.append(audit_report.status)
        except Exception as exc:  # noqa: BLE001
            errors.append(
                self._exception_message("Ground Truth audit", exc)
            )
            statuses.append(InspectionStatus.FAIL)

        # Stage 6: Optional anomaly detection evaluation.
        # Evaluation requires a successful Ground Truth audit.
        if (
            evaluate_anomalies
            and loaded_datasets
            and audit_report is not None
            and audit_report.status == InspectionStatus.PASS
        ):
            try:
                evaluator = AnomalyDetectionEvaluator()
                anomaly_report = evaluator.evaluate(
                    tuple(loaded_datasets)
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    self._exception_message(
                        "Anomaly detection evaluation",
                        exc,
                    )
                )
                statuses.append(InspectionStatus.FAIL)

        # Stage 7: Optional drift detection evaluation.
        # Drift evaluation is independent of the Ground Truth audit outcome.
        if evaluate_drift and loaded_datasets:
            try:
                evaluator = DriftDetectionEvaluator()
                drift_report = evaluator.evaluate(
                    tuple(loaded_datasets)
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    self._exception_message(
                        "Drift detection evaluation",
                        exc,
                    )
                )
                statuses.append(InspectionStatus.FAIL)

        # Stage 8: Optional network-aware evaluation.
        # Uses each seed's original evaluation baseline.
        # It is independent of the Ground Truth audit outcome.
                # Stage 8: Optional network-aware evaluation.
        # Uses each seed's original evaluation baseline.
        # It is independent of the Ground Truth audit outcome.
                # Stage 8: Optional network-aware evaluation.
        # Uses each seed's original evaluation baseline.
        # It is independent of the Ground Truth audit outcome.
        if evaluate_network and loaded_datasets:
            seed_results: list[NetworkAwareSeedResult] = []

            try:
                evaluator = NetworkAwareEvaluator()
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    self._exception_message(
                        "Network-aware evaluator initialization",
                        exc,
                    )
                )
                statuses.append(InspectionStatus.FAIL)
            else:
                assert network_schedule is not None

                for dataset in loaded_datasets:
                    try:
                        result = evaluator.evaluate(
                            dataset.evaluation_base,
                            network_schedule,
                        )
                        seed_results.append(
                            NetworkAwareSeedResult(
                                seed=dataset.seed,
                                result=result,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001
                        errors.append(
                            self._exception_message(
                                f"Network-aware evaluation for seed {dataset.seed}",
                                exc,
                            )
                        )
                        statuses.append(InspectionStatus.FAIL)

            network_report = NetworkAwareReport(
                seed_results=tuple(seed_results)
            )

        return make_report()
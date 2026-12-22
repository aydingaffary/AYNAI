"""Tests for the Edge AI experiment orchestrator."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from experiments.edge_ai.config import ExperimentConfig
from experiments.edge_ai.inspection.models import (
    AuditCheckResult,
    GroundTruthAuditReport,
    InspectionStatus,
    ManifestValidationResult,
    SeedAuditResult,
    StructuralInspectionReport,
)
from experiments.edge_ai.pipeline.orchestrator import (
    ExperimentOrchestrator,
)


class TestExperimentOrchestrator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name) / "datasets"
        self.config = ExperimentConfig(seed_count=2)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _valid_snapshot(self):
        validation = ManifestValidationResult(
            status=InspectionStatus.PASS,
            expected_seeds=self.config.seeds,
            observed_seeds=self.config.seeds,
            dataset_count=12,
        )

        snapshot = Mock()
        snapshot.is_valid = True
        snapshot.validation = validation
        snapshot.manifest = pd.DataFrame(
            {
                "seed": [1000, 1001],
                "scenario": ["normal", "normal"],
            }
        )
        return snapshot

    def _valid_datasets(self):
        return (
            Mock(seed=1000),
            Mock(seed=1001),
        )

    def _valid_structural_report(self):
        return StructuralInspectionReport(
            status=InspectionStatus.PASS,
            seeds_inspected=2,
            datasets_inspected=12,
            passed_checks=12,
            warning_checks=0,
            failed_checks=0,
            seed_results=(),
        )

    def _valid_audit_report(self):
        return GroundTruthAuditReport(seed_results=())


    def _audit_report_with_status(self, status):
        check = AuditCheckResult(
            check_id="test_check",
            name="Test audit check",
            status=status,
            message="Test audit result",
        )
        seed_result = SeedAuditResult(
            seed=1000,
            checks=(check,),
            dataset_count=6,
        )
        return GroundTruthAuditReport(
            seed_results=(seed_result,),
        )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    @patch("experiments.edge_ai.pipeline.orchestrator.build_datasets")
    
    def test_existing_mode_does_not_build_datasets(
        self,
        build_mock,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="existing")

        build_mock.assert_not_called()
        self.assertEqual(report.mode, "existing")
        self.assertEqual(report.status, InspectionStatus.PASS)

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    @patch("experiments.edge_ai.pipeline.orchestrator.build_datasets")
    def test_build_mode_calls_builder_with_overwrite(
        self,
        build_mock,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="build", overwrite=True)

        build_mock.assert_called_once()
        self.assertEqual(
            build_mock.call_args.kwargs["overwrite"],
            True,
        )
        self.assertEqual(report.mode, "build")
        self.assertIsNotNone(report.build_report)

    def test_invalid_mode_is_rejected(self):
        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        with self.assertRaises(ValueError):
            orchestrator.run(mode="invalid")

    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    @patch("experiments.edge_ai.pipeline.orchestrator.build_datasets")
    def test_build_failure_stops_pipeline(
        self,
        build_mock,
        loader_class,
    ):
        build_mock.side_effect = RuntimeError("build failed")

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="build")

        loader_class.assert_not_called()
        self.assertEqual(report.status, InspectionStatus.FAIL)
        self.assertTrue(report.errors)
        self.assertIsNone(report.manifest_report)

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_manifest_failure_stops_inspection(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        validation = ManifestValidationResult(
            status=InspectionStatus.FAIL,
            expected_seeds=self.config.seeds,
            observed_seeds=(),
            dataset_count=0,
            errors=("invalid manifest",),
        )

        snapshot = Mock()
        snapshot.is_valid = False
        snapshot.validation = validation

        loader_class.return_value.prepare_manifest.return_value = snapshot

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="existing")

        self.assertEqual(report.status, InspectionStatus.FAIL)
        structural_class.assert_not_called()
        auditor_class.assert_not_called()

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_one_seed_load_failure_does_not_stop_other_seeds(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        dataset = Mock(seed=1000)

        def load_seed(seed, snapshot):
            if seed == 1001:
                raise RuntimeError("seed load failed")
            return dataset

        loader.load_seed_dataset.side_effect = load_seed

        structural_class.return_value.inspect_datasets.return_value = (
            StructuralInspectionReport(
                status=InspectionStatus.PASS,
                seeds_inspected=1,
                datasets_inspected=6,
                passed_checks=6,
                warning_checks=0,
                failed_checks=0,
                seed_results=(),
            )
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="existing")

        self.assertEqual(report.seeds_loaded, (1000,))
        self.assertEqual(len(report.loading_errors), 1)
        self.assertEqual(report.status, InspectionStatus.FAIL)

        structural_input = (
            structural_class.return_value.inspect_datasets.call_args.args[0]
        )
        self.assertEqual(len(structural_input), 1)

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_audit_runs_even_when_structural_inspection_fails(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            StructuralInspectionReport(
                status=InspectionStatus.FAIL,
                seeds_inspected=2,
                datasets_inspected=12,
                passed_checks=10,
                warning_checks=0,
                failed_checks=2,
                seed_results=(),
                errors=("structural failure",),
            )
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="existing")

        auditor_class.return_value.audit.assert_called_once()
        self.assertEqual(report.status, InspectionStatus.FAIL)

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_same_loaded_datasets_are_used_by_both_inspectors(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        snapshot = self._valid_snapshot()
        loader.prepare_manifest.return_value = snapshot

        datasets = self._valid_datasets()
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        orchestrator.run(mode="existing")

        structural_input = (
            structural_class.return_value.inspect_datasets.call_args.args[0]
        )
        audit_input = (
            auditor_class.return_value.audit.call_args.args[0]
        )

        self.assertEqual(structural_input, datasets)
        self.assertEqual(audit_input, datasets)

        audit_manifest = (
            auditor_class.return_value.audit.call_args.args[1]
        )
        pd.testing.assert_frame_equal(
            audit_manifest,
            snapshot.manifest,
        )

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_no_loaded_seeds_produces_not_applicable_reports(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = RuntimeError("load failed")

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(mode="existing")

        self.assertEqual(report.seeds_loaded, ())
        self.assertEqual(report.status, InspectionStatus.FAIL)

        structural_class.return_value.inspect_datasets.assert_called_once_with(
            ()
        )
        auditor_class.return_value.audit.assert_called_once()

        audit_call = auditor_class.return_value.audit.call_args
        self.assertEqual(audit_call.args[0], ())
        self.assertIsInstance(audit_call.args[1], pd.DataFrame)

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_loader_uses_audit_validation_mode(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        orchestrator.run(mode="existing")

        self.assertEqual(
            loader_class.call_args.kwargs["validation_mode"],
            "audit",
        )

    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_one_manifest_snapshot_is_reused(
        self,
        loader_class,
        structural_class,
        auditor_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._valid_audit_report()
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        orchestrator.run(mode="existing")

        loader.prepare_manifest.assert_called_once_with(check_files=True)
        self.assertEqual(loader.load_seed_dataset.call_count, 2)

        for call in loader.load_seed_dataset.call_args_list:
            self.assertIn("snapshot", call.kwargs)
            self.assertIs(
                call.kwargs["snapshot"],
                loader.prepare_manifest.return_value,
            )
    @patch(
        "experiments.edge_ai.pipeline.orchestrator.AnomalyDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_anomaly_evaluation_runs_when_enabled_and_audit_passes(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        datasets = self._valid_datasets()
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        anomaly_result = Mock()
        evaluator_class.return_value.evaluate.return_value = anomaly_result

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_anomalies=True)

        evaluator_class.assert_called_once_with()
        evaluator_class.return_value.evaluate.assert_called_once_with(
            datasets
        )
        self.assertIs(report.anomaly_report, anomaly_result)
        self.assertEqual(report.status, InspectionStatus.PASS)

    @patch(
        "experiments.edge_ai.pipeline.orchestrator.AnomalyDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_anomaly_evaluation_is_skipped_when_audit_fails(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.FAIL)
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_anomalies=True)

        evaluator_class.assert_not_called()
        self.assertIsNone(report.anomaly_report)

    @patch(
        "experiments.edge_ai.pipeline.orchestrator.AnomalyDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_anomaly_evaluation_failure_is_recorded(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        evaluator_class.return_value.evaluate.side_effect = RuntimeError(
            "evaluation error"
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_anomalies=True)

        evaluator_class.return_value.evaluate.assert_called_once()
        self.assertIsNone(report.anomaly_report)
        self.assertEqual(report.status, InspectionStatus.FAIL)
        self.assertTrue(
            any(
                "Anomaly detection evaluation" in error
                and "evaluation error" in error
                for error in report.errors
            )
        )



    @patch(
        "experiments.edge_ai.pipeline.orchestrator.DriftDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_drift_evaluation_runs_when_enabled(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        datasets = self._valid_datasets()
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        drift_result = Mock()
        evaluator_class.return_value.evaluate.return_value = drift_result

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_drift=True)

        evaluator_class.assert_called_once_with()
        evaluator_class.return_value.evaluate.assert_called_once_with(
            datasets
        )
        self.assertIs(report.drift_report, drift_result)
        self.assertEqual(report.status, InspectionStatus.PASS)

    @patch(
        "experiments.edge_ai.pipeline.orchestrator.DriftDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_drift_evaluation_runs_when_audit_fails(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.FAIL)
        )

        drift_result = Mock()
        evaluator_class.return_value.evaluate.return_value = drift_result

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_drift=True)

        evaluator_class.assert_called_once_with()
        evaluator_class.return_value.evaluate.assert_called_once()
        self.assertIs(report.drift_report, drift_result)
        self.assertEqual(report.status, InspectionStatus.FAIL)

    @patch(
        "experiments.edge_ai.pipeline.orchestrator.DriftDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_drift_evaluation_failure_is_recorded(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        evaluator_class.return_value.evaluate.side_effect = RuntimeError(
            "drift evaluation error"
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run(evaluate_drift=True)

        evaluator_class.return_value.evaluate.assert_called_once()
        self.assertIsNone(report.drift_report)
        self.assertEqual(report.status, InspectionStatus.FAIL)
        self.assertTrue(
            any(
                "Drift detection evaluation" in error
                and "drift evaluation error" in error
                for error in report.errors
            )
        )

    @patch(
        "experiments.edge_ai.pipeline.orchestrator.DriftDetectionEvaluator"
    )
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_drift_evaluation_is_disabled_by_default(
        self,
        loader_class,
        structural_class,
        auditor_class,
        evaluator_class,
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir,
            config=self.config,
        )

        report = orchestrator.run()

        evaluator_class.assert_not_called()
        self.assertIsNone(report.drift_report)


    @patch("experiments.edge_ai.pipeline.orchestrator.NetworkAwareEvaluator")
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_network_evaluation_is_disabled_by_default(
        self, loader_class, structural_class, auditor_class, evaluator_class
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()
        loader.load_seed_dataset.side_effect = self._valid_datasets()

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir, config=self.config
        )
        report = orchestrator.run()

        evaluator_class.assert_not_called()
        self.assertIsNone(report.network_report)

    @patch("experiments.edge_ai.pipeline.orchestrator.NetworkAwareEvaluator")
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_network_evaluation_uses_evaluation_base_for_each_seed(
        self, loader_class, structural_class, auditor_class, evaluator_class
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        first_dataset = Mock(seed=1000)
        first_dataset.evaluation_base = pd.DataFrame({"value": [1, 2]})
        second_dataset = Mock(seed=1001)
        second_dataset.evaluation_base = pd.DataFrame({"value": [3, 4]})
        datasets = (first_dataset, second_dataset)
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        first_result = Mock(name="first_network_result")
        second_result = Mock(name="second_network_result")
        evaluator = evaluator_class.return_value
        evaluator.evaluate.side_effect = [first_result, second_result]

        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 2}
        ]

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir, config=self.config
        )
        report = orchestrator.run(
            evaluate_network=True,
            network_schedule=schedule,
        )

        evaluator_class.assert_called_once_with()
        self.assertEqual(evaluator.evaluate.call_count, 2)

        first_call, second_call = evaluator.evaluate.call_args_list
        self.assertIs(first_call.args[0], first_dataset.evaluation_base)
        self.assertIs(second_call.args[0], second_dataset.evaluation_base)
        self.assertIs(first_call.args[1], schedule)
        self.assertIs(second_call.args[1], schedule)

        self.assertEqual(report.network_report.seeds_evaluated, (1000, 1001))
        self.assertIs(
            report.network_report.results_by_seed[1000], first_result
        )
        self.assertIs(
            report.network_report.results_by_seed[1001], second_result
        )
        self.assertEqual(report.status, InspectionStatus.PASS)

    @patch("experiments.edge_ai.pipeline.orchestrator.NetworkAwareEvaluator")
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_network_evaluation_runs_when_audit_fails(
        self, loader_class, structural_class, auditor_class, evaluator_class
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        datasets = self._valid_datasets()
        for dataset in datasets:
            dataset.evaluation_base = pd.DataFrame({"value": [1, 2]})
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.FAIL)
        )

        evaluator_class.return_value.evaluate.side_effect = [Mock(), Mock()]
        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 2}
        ]

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir, config=self.config
        )
        report = orchestrator.run(
            evaluate_network=True,
            network_schedule=schedule,
        )

        evaluator_class.assert_called_once_with()
        self.assertEqual(
            evaluator_class.return_value.evaluate.call_count, 2
        )
        self.assertIsNotNone(report.network_report)
        self.assertEqual(report.status, InspectionStatus.FAIL)

    @patch("experiments.edge_ai.pipeline.orchestrator.NetworkAwareEvaluator")
    @patch("experiments.edge_ai.pipeline.orchestrator.GroundTruthAuditor")
    @patch("experiments.edge_ai.pipeline.orchestrator.StructuralInspector")
    @patch("experiments.edge_ai.pipeline.orchestrator.DatasetLoader")
    def test_network_evaluation_records_per_seed_failure_and_continues(
        self, loader_class, structural_class, auditor_class, evaluator_class
    ):
        loader = loader_class.return_value
        loader.prepare_manifest.return_value = self._valid_snapshot()

        datasets = self._valid_datasets()
        for dataset in datasets:
            dataset.evaluation_base = pd.DataFrame({"value": [1, 2]})
        loader.load_seed_dataset.side_effect = datasets

        structural_class.return_value.inspect_datasets.return_value = (
            self._valid_structural_report()
        )
        auditor_class.return_value.audit.return_value = (
            self._audit_report_with_status(InspectionStatus.PASS)
        )

        successful_result = Mock(name="successful_network_result")
        evaluator_class.return_value.evaluate.side_effect = [
            successful_result,
            RuntimeError("network evaluation failed"),
        ]
        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 2}
        ]

        orchestrator = ExperimentOrchestrator(
            self.dataset_dir, config=self.config
        )
        report = orchestrator.run(
            evaluate_network=True,
            network_schedule=schedule,
        )

        self.assertEqual(
            evaluator_class.return_value.evaluate.call_count, 2
        )
        self.assertEqual(report.network_report.seeds_evaluated, (1000,))
        self.assertIs(
            report.network_report.results_by_seed[1000], successful_result
        )
        self.assertEqual(report.status, InspectionStatus.FAIL)
        self.assertTrue(
            any(
                "Network-aware evaluation for seed 1001" in error
                and "network evaluation failed" in error
                for error in report.errors
            )
        )

    def test_network_evaluation_rejects_invalid_schedules(self):
        orchestrator = ExperimentOrchestrator(
            self.dataset_dir, config=self.config
        )

        invalid_cases = (
            (None, TypeError),
            ([], ValueError),
            ([None], TypeError),
        )
        for schedule, expected_exception in invalid_cases:
            with (
                self.subTest(schedule=schedule),
                self.assertRaises(expected_exception),
            ):
                orchestrator.run(
                        evaluate_network=True,
                        network_schedule=schedule,
                    )


if __name__ == "__main__":
    unittest.main()

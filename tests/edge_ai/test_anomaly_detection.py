
"""Tests for unsupervised anomaly detection evaluation."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.edge_ai.config import SCENARIO_NAMES
from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS
from experiments.edge_ai.evaluation.anomaly_detection import (
    AnomalyDetectionConfig,
    AnomalyDetectionEvaluator,
    AnomalyDetectionReport,
    ScenarioEvaluation,
    SeedEvaluationResult,
)


class TestAnomalyDetectionConfig(unittest.TestCase):
    def test_default_configuration_is_valid(self):
        config = AnomalyDetectionConfig()
        config.validate()

    def test_rejects_invalid_target_fpr(self):
        for value in (0, 1, -0.1, 1.1, float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AnomalyDetectionConfig(
                    target_false_positive_rate=value
                ).validate()

    def test_rejects_invalid_estimator_count(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AnomalyDetectionConfig(
                    n_estimators=value
                ).validate()

    def test_rejects_invalid_max_samples(self):
        for value in (0, -1, 1.5, 1.1, True, "invalid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AnomalyDetectionConfig(
                    max_samples=value
                ).validate()

    def test_rejects_invalid_random_state_offset(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AnomalyDetectionConfig(
                    random_state_offset=value
                ).validate()

    def test_rejects_zero_n_jobs(self):
        with self.assertRaises(ValueError):
            AnomalyDetectionConfig(n_jobs=0).validate()


class TestAnomalyDetectionEvaluator(unittest.TestCase):
    def setUp(self):
        self.config = AnomalyDetectionConfig(
            target_false_positive_rate=0.05,
            n_estimators=30,
            max_samples=128,
            n_jobs=1,
        )
        self.evaluator = AnomalyDetectionEvaluator(self.config)
        self.rng = np.random.default_rng(42)

        self.training = self._make_data(160)
        self.calibration = self._make_data(100)

    def _make_data(self, count, anomaly=False):
        values = self.rng.normal(
            loc=0.0,
            scale=1.0,
            size=(count, len(FEATURE_COLUMNS)),
        )

        if anomaly:
            values += 8.0

        data = pd.DataFrame(values, columns=FEATURE_COLUMNS)
        data.insert(
            0,
            "timestamp",
            pd.date_range("2026-01-01", periods=count, freq="s"),
        )
        return data

    def _make_ground_truth(self, labels):
        return pd.DataFrame({"is_anomaly": labels})

    def _fit(self, seed=1000):
        self.evaluator.fit(
            self.training,
            self.calibration,
            seed,
        )

    def test_returns_numeric_calibration_threshold(self):
        threshold = self.evaluator.fit(
            self.training,
            self.calibration,
            1000,
        )

        self.assertIsInstance(threshold, float)
        self.assertTrue(np.isfinite(threshold))
        self.assertEqual(self.evaluator.current_seed, 1000)

    def test_calibration_fpr_does_not_exceed_target(self):
        self._fit()

        features = self.evaluator._extract_features(
            self.calibration,
            "Calibration",
        )
        scores = self.evaluator._predict_scores(features)

        observed_fpr = np.mean(
            scores > self.evaluator.calibration_threshold
        )

        self.assertLessEqual(
            observed_fpr,
            self.config.target_false_positive_rate,
        )

    def test_model_uses_only_approved_features(self):
        training = self.training.copy()
        training["is_anomaly"] = 1
        training["event_id"] = "leakage"
        training["scenario"] = "sudden_spike"

        self.evaluator.fit(
            training,
            self.calibration,
            1000,
        )

        self.assertEqual(
            self.evaluator.feature_columns,
            FEATURE_COLUMNS,
        )

        model = self.evaluator.model
        self.assertIsNotNone(model)

        if model is not None:
            self.assertEqual(
                getattr(model, "n_features_in_"),
                len(FEATURE_COLUMNS),
            )

    def test_rejects_non_dataframe_features(self):
        with self.assertRaises(TypeError):
            self.evaluator._extract_features([], "Training")

    def test_rejects_empty_features(self):
        empty = pd.DataFrame(columns=FEATURE_COLUMNS)

        with self.assertRaises(ValueError):
            self.evaluator._extract_features(empty, "Training")

    def test_rejects_missing_features(self):
        incomplete = self.training.drop(columns=[FEATURE_COLUMNS[0]])

        with self.assertRaises(ValueError):
            self.evaluator._extract_features(incomplete, "Training")

    def test_rejects_non_finite_features(self):
        invalid = self.training.copy()
        invalid.loc[0, FEATURE_COLUMNS[0]] = np.inf

        with self.assertRaises(ValueError):
            self.evaluator._extract_features(invalid, "Training")

    def test_rejects_non_numeric_features(self):
        invalid = self.training.copy()
        invalid[FEATURE_COLUMNS[0]] = "invalid"

        with self.assertRaises(ValueError):
            self.evaluator._extract_features(invalid, "Training")

    def test_rejects_invalid_seed(self):
        for seed in (-1, 1.5, True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.evaluator.fit(
                    self.training,
                    self.calibration,
                    seed,
                )

    def test_rejects_seed_outside_random_state_range(self):
        with self.assertRaises(ValueError):
            self.evaluator.fit(
                self.training,
                self.calibration,
                2**32,
            )

    def test_requires_fit_before_prediction(self):
        with self.assertRaises(RuntimeError):
            self.evaluator._predict_scores(
                np.zeros((2, len(FEATURE_COLUMNS)))
            )

    def test_requires_fit_before_scenario_evaluation(self):
        with self.assertRaises(RuntimeError):
            self.evaluator.evaluate_scenario(
                self.calibration,
                self._make_ground_truth([0] * len(self.calibration)),
                "normal",
            )

    def test_rejects_unsupported_scenario(self):
        self._fit()

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_scenario(
                self.calibration,
                self._make_ground_truth([0] * len(self.calibration)),
                "unsupported",
            )

    def test_rejects_missing_ground_truth_labels(self):
        self._fit()

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_scenario(
                self.calibration,
                pd.DataFrame({"wrong_column": [0] * len(self.calibration)}),
                "normal",
            )

    def test_rejects_ground_truth_length_mismatch(self):
        self._fit()

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_scenario(
                self.calibration,
                self._make_ground_truth([0]),
                "normal",
            )

    def test_rejects_non_binary_ground_truth(self):
        self._fit()

        labels = [0] * (len(self.calibration) - 1) + [2]

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_scenario(
                self.calibration,
                self._make_ground_truth(labels),
                "normal",
            )

    def test_normal_scenario_has_undefined_ranking_metrics(self):
        self._fit()

        result = self.evaluator.evaluate_scenario(
            self.calibration,
            self._make_ground_truth(
                [0] * len(self.calibration)
            ),
            "normal",
        )

        self.assertIsInstance(result, ScenarioEvaluation)
        self.assertEqual(result.anomaly_count, 0)
        self.assertIsNone(result.pr_auc)
        self.assertIsNone(result.roc_auc)
        self.assertEqual(result.recall, 0.0)

    def test_anomalous_scenario_returns_ranking_metrics(self):
        self._fit()

        normal = self._make_data(80)
        anomalous = self._make_data(20, anomaly=True)
        evaluation = pd.concat(
            [normal, anomalous],
            ignore_index=True,
        )
        labels = [0] * 80 + [1] * 20

        result = self.evaluator.evaluate_scenario(
            evaluation,
            self._make_ground_truth(labels),
            "sudden_spike",
        )

        self.assertIsNotNone(result.pr_auc)
        self.assertIsNotNone(result.roc_auc)
        self.assertGreaterEqual(result.pr_auc, 0.0)
        self.assertLessEqual(result.pr_auc, 1.0)
        self.assertGreaterEqual(result.roc_auc, 0.0)
        self.assertLessEqual(result.roc_auc, 1.0)

    def test_inference_time_is_non_negative(self):
        self._fit()

        result = self.evaluator.evaluate_scenario(
            self.calibration,
            self._make_ground_truth(
                [0] * len(self.calibration)
            ),
            "normal",
        )

        self.assertGreaterEqual(
            result.inference_time_ms_per_sample,
            0.0,
        )

    def test_evaluate_seed_returns_all_scenarios(self):
        self._fit()

        evaluation = {
            scenario: self.calibration.copy()
            for scenario in SCENARIO_NAMES
        }
        ground_truth = {
            scenario: self._make_ground_truth(
                [0] * len(self.calibration)
            )
            for scenario in SCENARIO_NAMES
        }

        dataset = SimpleNamespace(
            seed=1000,
            training=self.training,
            calibration=self.calibration,
            evaluation=evaluation,
            ground_truth=ground_truth,
        )

        result = self.evaluator.evaluate_seed(dataset)

        self.assertIsInstance(result, SeedEvaluationResult)
        self.assertEqual(result.seed, 1000)
        self.assertEqual(set(result.scenarios), set(SCENARIO_NAMES))
        self.assertLessEqual(
            result.calibration_false_positive_rate,
            self.config.target_false_positive_rate,
        )

    def test_evaluate_seed_rejects_missing_scenario(self):
        dataset = SimpleNamespace(
            seed=1000,
            training=self.training,
            calibration=self.calibration,
            evaluation={},
            ground_truth={},
        )

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_seed(dataset)

    def test_evaluate_rejects_empty_seed_collection(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate([])

    
    
    def test_evaluate_rejects_duplicate_seeds(self):
        evaluation = {
            scenario: self.calibration.copy()
            for scenario in SCENARIO_NAMES
        }
        ground_truth = {
            scenario: self._make_ground_truth(
                [0] * len(self.calibration)
            )
            for scenario in SCENARIO_NAMES
        }

        dataset = SimpleNamespace(
            seed=1000,
            training=self.training,
            calibration=self.calibration,
            evaluation=evaluation,
            ground_truth=ground_truth,
        )

        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            self.evaluator.evaluate([dataset, dataset])



    def test_evaluate_aggregates_multiple_seeds(self):
        datasets = []

        for seed in (1000, 1001):
            evaluation = {
                scenario: self.calibration.copy()
                for scenario in SCENARIO_NAMES
            }
            ground_truth = {
                scenario: self._make_ground_truth(
                    [0] * len(self.calibration)
                )
                for scenario in SCENARIO_NAMES
            }

            datasets.append(
                SimpleNamespace(
                    seed=seed,
                    training=self.training.copy(),
                    calibration=self.calibration.copy(),
                    evaluation=evaluation,
                    ground_truth=ground_truth,
                )
            )

        report = self.evaluator.evaluate(datasets)

        self.assertIsInstance(report, AnomalyDetectionReport)
        self.assertEqual(report.seeds_evaluated, 2)
        self.assertEqual(len(report.results), 2)

        normal_metrics = report.aggregate_metrics["normal"]

        self.assertEqual(
            normal_metrics["roc_auc"]["count"],
            0,
        )
        self.assertIsNone(normal_metrics["roc_auc"]["mean"])

        self.assertEqual(
            normal_metrics["f1_score"]["count"],
            2,
        )
        self.assertIsNotNone(
            normal_metrics["f1_score"]["mean"]
        )


if __name__ == "__main__":
    unittest.main()

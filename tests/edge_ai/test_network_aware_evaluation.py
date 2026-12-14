
"""Tests for network-aware Edge AI evaluation."""

import unittest

import pandas as pd

from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS
from experiments.edge_ai.evaluation.network_aware import (
    NETWORK_FEATURES,
    NetworkAwareEvaluator,
    NetworkAwareResult,
)


class TestNetworkAwareEvaluator(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    "2026-01-01",
                    periods=6,
                    freq="s",
                ),
                "latency_ms": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
                "jitter_ms": [1.0, 2.0, 1.5, 2.5, 3.0, 2.0],
                "packet_loss_pct": [0.1, 0.2, 0.1, 0.3, 0.2, 0.1],
                "throughput_mbps": [100.0, 90.0, 110.0, 95.0, 105.0, 100.0],
                "cpu_usage_pct": [30.0, 35.0, 40.0, 45.0, 50.0, 55.0],
                "memory_usage_pct": [40.0, 41.0, 42.0, 43.0, 44.0, 45.0],
            }
        )
        self.schedule = [
            {
                "profile": "congestion",
                "start_index": 1,
                "end_index": 4,
            }
        ]
        self.evaluator = NetworkAwareEvaluator()

    def test_returns_expected_result_type(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        self.assertIsInstance(result, NetworkAwareResult)

    def test_preserves_baseline_data(self):
        original = self.data.copy(deep=True)

        result = self.evaluator.evaluate(self.data, self.schedule)

        pd.testing.assert_frame_equal(self.data, original)
        pd.testing.assert_frame_equal(result.baseline, original)

    def test_applies_network_schedule(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        self.assertEqual(
            result.network_affected.loc[1, "latency_ms"],
            44.0,
        )
        self.assertEqual(
            result.network_affected.loc[0, "latency_ms"],
            self.data.loc[0, "latency_ms"],
        )

    def test_preserves_non_network_features(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        for feature in set(FEATURE_COLUMNS) - set(NETWORK_FEATURES):
            pd.testing.assert_series_equal(
                result.baseline[feature],
                result.network_affected[feature],
            )

    def test_summary_contains_expected_columns(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        expected_columns = {
            "feature",
            "baseline_mean",
            "affected_mean",
            "absolute_change",
            "relative_change_pct",
        }

        self.assertEqual(
            set(result.qos_summary.columns),
            expected_columns,
        )
        self.assertEqual(
            set(result.qos_summary["feature"]),
            set(NETWORK_FEATURES),
        )

    def test_summary_calculations_are_correct(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        latency = result.qos_summary.set_index("feature").loc["latency_ms"]

        self.assertAlmostEqual(
            latency["baseline_mean"],
            self.data["latency_ms"].mean(),
        )
        self.assertAlmostEqual(
            latency["affected_mean"],
            result.network_affected["latency_ms"].mean(),
        )
        self.assertAlmostEqual(
            latency["absolute_change"],
            latency["affected_mean"] - latency["baseline_mean"],
        )

    def test_rejects_non_dataframe_input(self):
        with self.assertRaises(TypeError):
            self.evaluator.evaluate([], self.schedule)

    def test_rejects_empty_dataframe(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                pd.DataFrame(columns=self.data.columns),
                self.schedule,
            )

    def test_rejects_invalid_schedule(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate(
                self.data,
                [
                    {
                        "profile": "unknown",
                        "start_index": 0,
                        "end_index": 2,
                    }
                ],
            )

    def test_segment_summary_contains_all_scheduled_features(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        self.assertEqual(len(result.segment_summary), 4)
        self.assertEqual(
            set(result.segment_summary["feature"]),
            set(NETWORK_FEATURES),
        )

    def test_segment_summary_reports_correct_interval(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        summary = result.segment_summary

        self.assertTrue((summary["profile"] == "congestion").all())
        self.assertTrue((summary["start_index"] == 1).all())
        self.assertTrue((summary["end_index"] == 4).all())
        self.assertTrue((summary["record_count"] == 3).all())

    def test_segment_summary_calculates_latency_change(self):
        result = self.evaluator.evaluate(self.data, self.schedule)

        latency = (
            result.segment_summary
            .set_index("feature")
            .loc["latency_ms"]
        )

        self.assertAlmostEqual(latency["baseline_mean"], 14.0)
        self.assertAlmostEqual(latency["affected_mean"], 48.0)
        self.assertAlmostEqual(latency["absolute_change"], 34.0)
        self.assertAlmostEqual(
            latency["relative_change_pct"],
            (34.0 / 14.0) * 100,
        )


if __name__ == "__main__":
    unittest.main()

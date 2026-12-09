"""Tests for deterministic network QoS condition profiles."""

import unittest

import pandas as pd

from experiments.edge_ai.data.telemetry_generator import (
    FEATURE_COLUMNS,
    generate_telemetry,
)
from experiments.edge_ai.simulation.network_conditions import (
    NETWORK_PROFILES,
    apply_network_conditions,
)


class TestNetworkConditions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = generate_telemetry(seed=1000).iloc[960:].reset_index(
            drop=True
        )

    def test_all_profiles_preserve_sample_count_and_timestamps(self):
        for profile in NETWORK_PROFILES:
            with self.subTest(profile=profile):
                result = apply_network_conditions(self.data, profile)

                self.assertEqual(len(result), len(self.data))

                pd.testing.assert_series_equal(
                    result["timestamp"],
                    self.data["timestamp"],
                )

    def test_input_dataframe_is_not_modified(self):
        original = self.data.copy(deep=True)

        for profile in NETWORK_PROFILES:
            apply_network_conditions(self.data, profile)

        pd.testing.assert_frame_equal(self.data, original)

    def test_normal_profile_does_not_change_data(self):
        result = apply_network_conditions(self.data, "normal")

        pd.testing.assert_frame_equal(result, self.data)

    def test_congestion_changes_expected_features(self):
        result = apply_network_conditions(self.data, "congestion")

        self.assertTrue(
            (result["latency_ms"] > self.data["latency_ms"]).all()
        )
        self.assertTrue(
            (result["jitter_ms"] > self.data["jitter_ms"]).all()
        )
        self.assertTrue(
            (result["throughput_mbps"] < self.data["throughput_mbps"]).all()
        )

    def test_bandwidth_limited_reduces_throughput(self):
        result = apply_network_conditions(
            self.data,
            "bandwidth_limited",
        )

        expected = self.data["throughput_mbps"] * 0.25

        pd.testing.assert_series_equal(
            result["throughput_mbps"],
            expected,
            check_names=False,
        )

    def test_profiles_preserve_physical_value_ranges(self):
        for profile in NETWORK_PROFILES:
            with self.subTest(profile=profile):
                result = apply_network_conditions(self.data, profile)

                self.assertTrue((result["latency_ms"] >= 0).all())
                self.assertTrue((result["jitter_ms"] >= 0).all())
                self.assertTrue((result["throughput_mbps"] >= 0).all())
                self.assertTrue(
                    result["packet_loss_pct"].between(0, 100).all()
                )

    def test_invalid_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_network_conditions(self.data, "unknown_profile")

    def test_missing_columns_are_rejected(self):
        incomplete = self.data.drop(columns=[FEATURE_COLUMNS[0]])

        with self.assertRaises(ValueError):
            apply_network_conditions(incomplete, "normal")

    def test_non_dataframe_is_rejected(self):
        with self.assertRaises(TypeError):
            apply_network_conditions([], "normal")


if __name__ == "__main__":
    unittest.main()

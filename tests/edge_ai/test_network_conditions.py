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
    apply_network_schedule,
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



    def test_schedule_applies_profiles_to_correct_intervals(self):
        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 100},
            {"profile": "bandwidth_limited", "start_index": 100, "end_index": 200},
        ]
        result = apply_network_schedule(self.data, schedule)

        for start, end, profile in [
            (0, 100, "congestion"),
            (100, 200, "bandwidth_limited"),
        ]:
            expected = apply_network_conditions(
                self.data.iloc[start:end], profile
            )
            pd.testing.assert_frame_equal(
                result.iloc[start:end][list(FEATURE_COLUMNS)].reset_index(drop=True),
                expected[list(FEATURE_COLUMNS)].reset_index(drop=True),
            )

    def test_schedule_preserves_rows_outside_intervals(self):
        schedule = [
            {"profile": "congestion", "start_index": 100, "end_index": 200}
        ]
        result = apply_network_schedule(self.data, schedule)

        pd.testing.assert_frame_equal(result.iloc[:100], self.data.iloc[:100])
        pd.testing.assert_frame_equal(result.iloc[200:], self.data.iloc[200:])

    def test_schedule_does_not_modify_input(self):
        original = self.data.copy(deep=True)
        apply_network_schedule(
            self.data,
            [{"profile": "congestion", "start_index": 0, "end_index": 100}],
        )
        pd.testing.assert_frame_equal(self.data, original)

    def test_schedule_accepts_adjacent_intervals(self):
        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 100},
            {"profile": "lossy_link", "start_index": 100, "end_index": 200},
        ]
        result = apply_network_schedule(self.data, schedule)
        self.assertEqual(len(result), len(self.data))

    def test_schedule_rejects_overlapping_intervals(self):
        schedule = [
            {"profile": "congestion", "start_index": 0, "end_index": 150},
            {"profile": "lossy_link", "start_index": 100, "end_index": 200},
        ]
        with self.assertRaises(ValueError):
            apply_network_schedule(self.data, schedule)

    def test_schedule_rejects_invalid_intervals(self):
        invalid = [
            [{"profile": "normal", "start_index": -1, "end_index": 10}],
            [{"profile": "normal", "start_index": 10, "end_index": 10}],
            [{"profile": "normal", "start_index": 0, "end_index": len(self.data) + 1}],
            [{"profile": "normal", "start_index": True, "end_index": 10}],
        ]
        for schedule in invalid:
            with (
                self.subTest(schedule=schedule),
                self.assertRaises((ValueError, TypeError)),
            ):
                apply_network_schedule(self.data, schedule)

    def test_schedule_rejects_invalid_profiles_and_structures(self):
        invalid = [
            [{"profile": "unknown", "start_index": 0, "end_index": 10}],
            [{"profile": "normal", "start_index": 0}],
            [{"profile": "normal", "start_index": 0, "end_index": 10, "extra": 1}],
            [],
            "invalid",
            [None],
        ]
        for schedule in invalid:
            with (
                self.subTest(schedule=schedule),
                self.assertRaises((ValueError, TypeError)),
            ):
                apply_network_schedule(self.data, schedule)

if __name__ == "__main__":
    unittest.main()

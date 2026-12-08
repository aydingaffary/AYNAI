"""Tests and fixtures for the Ground Truth auditor."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.edge_ai.config import SCENARIO_NAMES
from experiments.edge_ai.inspection.models import (
    InspectionStatus,
    SeedDataset,
)
from experiments.edge_ai.inspection.auditor import GroundTruthAuditor
from experiments.edge_ai.pipeline.dataset_builder import (
    EVENT_METADATA_COLUMNS,
    GROUND_TRUTH_COLUMNS,
    MANIFEST_COLUMNS,
    _serialize_event_metadata,
)
from experiments.edge_ai.simulation.ground_truth import (
    AnomalyEvent,
    build_ground_truth,
)
from experiments.edge_ai.simulation.anomaly_injector import inject_anomalies
from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS


SEED = 1000
EVALUATION_SAMPLES = 8

EVENT_SPECS = {
    "sudden_spike": (1, 4, "strong", ("latency_ms", "jitter_ms")),
    "gradual_drift": (1, 5, "medium", ("latency_ms", "jitter_ms")),
    "burst_anomalies": (
        1, 3, "weak",
        ("latency_ms", "jitter_ms", "packet_loss_pct"),
    ),
    "variance_shift": (1, 5, "medium", ("latency_ms", "jitter_ms")),
    "multivariate_anomaly": (
        1, 4, "strong",
        (
            "latency_ms",
            "jitter_ms",
            "packet_loss_pct",
            "throughput_mbps",
        ),
    ),
}


def _telemetry(start, count):
    """Build deterministic telemetry with the production feature schema."""
    data = {
        "timestamp": pd.date_range(
            start=start,
            periods=count,
            freq="30s",
        )
    }

    for index, feature in enumerate(FEATURE_COLUMNS):
        data[feature] = [
            float(index + sample + 1)
            for sample in range(count)
        ]

    return pd.DataFrame(data)


def _build_audit_fixture(seed=SEED):
    """Build one valid seed with six scenarios and five anomaly events."""
    training = _telemetry("2025-01-01T00:00:00", 4)
    calibration = _telemetry("2025-01-01T01:00:00", 3)
    evaluation_base = _telemetry(
        "2025-01-01T02:00:00",
        EVALUATION_SAMPLES,
    )

    evaluations = {}
    ground_truth = {}
    event_records = []
    manifest_rows = []

    for scenario in SCENARIO_NAMES:
        events = ()

        if scenario in EVENT_SPECS:
            start, end, severity, affected_features = EVENT_SPECS[
                scenario
            ]

            events = (
                AnomalyEvent(
                    event_id=f"seed-{seed}-{scenario}-01",
                    start_index=start,
                    end_index=end,
                    anomaly_type=scenario,
                    severity=severity,
                    affected_features=affected_features,
                    injection_parameters={"test_fixture": True},
                ),
            )

        labeled_data, metadata = build_ground_truth(
            evaluation_base,
            seed=seed,
            scenario=scenario,
            phase="Evaluation",
            events=events,
        )

        evaluations[scenario] = evaluation_base.copy(deep=True)
        ground_truth[scenario] = labeled_data.loc[
            :, list(GROUND_TRUTH_COLUMNS)
        ].copy()
        event_records.extend(metadata)

        manifest_rows.append(
            {
                "seed": seed,
                "scenario": scenario,
                "training_samples": len(training),
                "calibration_samples": len(calibration),
                "evaluation_samples": EVALUATION_SAMPLES,
                "anomaly_events": len(events),
                "training_file": f"seed_{seed}/training.csv",
                "calibration_file": f"seed_{seed}/calibration.csv",
                "evaluation_base_file": (
                    f"seed_{seed}/evaluation_base.csv"
                ),
                "evaluation_file": (
                    f"seed_{seed}/evaluation/{scenario}.csv"
                ),
                "ground_truth_file": (
                    f"seed_{seed}/ground_truth/{scenario}.csv"
                ),
                "events_file": f"seed_{seed}/metadata/events.csv",
            }
        )

    serialized_events = _serialize_event_metadata(
        event_records,
        seed,
    )

    events_frame = pd.DataFrame(
        serialized_events,
        columns=EVENT_METADATA_COLUMNS,
    )

    dataset = SeedDataset(
        seed=seed,
        training=training,
        calibration=calibration,
        evaluation_base=evaluation_base,
        evaluation=evaluations,
        ground_truth=ground_truth,
        events=events_frame,
    )

    manifest = pd.DataFrame(
        manifest_rows,
        columns=MANIFEST_COLUMNS,
    )

    return dataset, manifest


def _build_real_event_audit_fixture(seed=SEED):
    """Build a complete fixture using the production anomaly injector."""
    sample_count = 1000
    rng = np.random.default_rng(seed)

    evaluation_base = pd.DataFrame({
        "timestamp": pd.date_range(
            start="2025-01-01T02:00:00",
            periods=sample_count,
            freq="30s",
        ),
        "latency_ms": rng.uniform(20.0, 100.0, sample_count),
        "jitter_ms": rng.uniform(1.0, 20.0, sample_count),
        "packet_loss_pct": rng.uniform(0.1, 5.0, sample_count),
        "throughput_mbps": rng.uniform(50.0, 500.0, sample_count),
        "cpu_usage_pct": rng.uniform(10.0, 90.0, sample_count),
        "memory_usage_pct": rng.uniform(10.0, 90.0, sample_count),
    })

    training = _telemetry("2025-01-01T00:00:00", 4)
    calibration = _telemetry("2025-01-01T01:00:00", 3)

    evaluations = {}
    ground_truth = {}
    event_records = []
    manifest_rows = []

    for scenario in SCENARIO_NAMES:
        injected_data, events = inject_anomalies(
            evaluation_base,
            scenario=scenario,
            seed=seed,
        )

        labeled_data, metadata = build_ground_truth(
            evaluation_base,
            seed=seed,
            scenario=scenario,
            phase="Evaluation",
            events=events,
        )

        evaluations[scenario] = injected_data
        ground_truth[scenario] = labeled_data.loc[
            :, list(GROUND_TRUTH_COLUMNS)
        ].copy()
        event_records.extend(metadata)

        manifest_rows.append({
            "seed": seed,
            "scenario": scenario,
            "training_samples": len(training),
            "calibration_samples": len(calibration),
            "evaluation_samples": sample_count,
            "anomaly_events": len(events),
            "training_file": f"seed_{seed}/training.csv",
            "calibration_file": f"seed_{seed}/calibration.csv",
            "evaluation_base_file": (
                f"seed_{seed}/evaluation_base.csv"
            ),
            "evaluation_file": (
                f"seed_{seed}/evaluation/{scenario}.csv"
            ),
            "ground_truth_file": (
                f"seed_{seed}/ground_truth/{scenario}.csv"
            ),
            "events_file": f"seed_{seed}/metadata/events.csv",
        })

    serialized_events = _serialize_event_metadata(
        event_records,
        seed,
    )

    dataset = SeedDataset(
        seed=seed,
        training=training,
        calibration=calibration,
        evaluation_base=evaluation_base,
        evaluation=evaluations,
        ground_truth=ground_truth,
        events=pd.DataFrame(
            serialized_events,
            columns=EVENT_METADATA_COLUMNS,
        ),
    )

    manifest = pd.DataFrame(
        manifest_rows,
        columns=MANIFEST_COLUMNS,
    )

    return dataset, manifest


class TestGroundTruthAuditorFixture(unittest.TestCase):

    def setUp(self):
        self.dataset, self.manifest = _build_audit_fixture()

    def test_fixture_contains_all_scenarios(self):
        self.assertEqual(
            set(self.dataset.evaluation),
            set(SCENARIO_NAMES),
        )
        self.assertEqual(
            set(self.dataset.ground_truth),
            set(SCENARIO_NAMES),
        )
        self.assertEqual(len(self.manifest), len(SCENARIO_NAMES))

    def test_fixture_contains_five_events(self):
        self.assertEqual(len(self.dataset.events), 5)

    def test_normal_scenario_has_no_anomaly_labels(self):
        ground_truth = self.dataset.ground_truth["normal"]

        self.assertTrue(
            (ground_truth["is_anomaly"] == 0).all()
        )
        self.assertTrue(ground_truth["event_id"].isna().all())

    def test_anomalous_scenarios_have_matching_event_metadata(self):
        for scenario in EVENT_SPECS:
            ground_truth = self.dataset.ground_truth[scenario]
            event_rows = self.dataset.events[
                self.dataset.events["scenario"] == scenario
            ]

            self.assertEqual(len(event_rows), 1)
            self.assertEqual(
                int(ground_truth["is_anomaly"].sum()),
                event_rows.iloc[0]["end_index"]
                - event_rows.iloc[0]["start_index"],
            )

    def test_manifest_event_counts_match_fixture(self):
        counts = self.manifest.set_index("scenario")["anomaly_events"]

        self.assertEqual(counts["normal"], 0)

        for scenario in EVENT_SPECS:
            self.assertEqual(counts[scenario], 1)

    def test_fixture_uses_production_event_serialization(self):
        self.assertEqual(
            tuple(self.dataset.events.columns),
            EVENT_METADATA_COLUMNS,
        )

        for value in self.dataset.events["affected_features"]:
            self.assertIsInstance(value, str)

        for value in self.dataset.events["injection_parameters"]:
            self.assertIsInstance(value, str)


class TestEventMetadataAuditor(unittest.TestCase):

    def setUp(self):
        self.dataset, self.manifest = _build_audit_fixture()
        self.auditor = GroundTruthAuditor()

    def _get_evt01(self):
        result = self.auditor.audit_seed(
            self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-01"
        )

    def test_evt01_accepts_unique_non_empty_event_ids(self):
        check = self._get_evt01()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt01_rejects_empty_event_id(self):
        self.dataset.events.loc[0, "event_id"] = " "

        check = self._get_evt01()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt01_rejects_duplicate_event_ids_across_scenarios(self):
        self.dataset.events.loc[1, "event_id"] = (
            self.dataset.events.loc[0, "event_id"]
        )

        check = self._get_evt01()

        self.assertEqual(check.status, InspectionStatus.FAIL)


    def _get_evt02(self):
        result = self.auditor.audit_seed(
            self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-02"
        )

    def test_evt02_accepts_valid_event_domains(self):
        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt02_rejects_seed_mismatch(self):
        self.dataset.events.loc[0, "seed"] = self.dataset.seed + 1

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt02_rejects_non_integer_seed(self):
        self.dataset.events["seed"] = (
            self.dataset.events["seed"].astype(object)
        )
        self.dataset.events.loc[0, "seed"] = (
            float(self.dataset.seed) + 0.5
        )

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt02_rejects_unknown_scenario(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt02_rejects_unknown_severity(self):
        self.dataset.events.loc[0, "severity"] = "critical"

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt02_rejects_missing_required_column(self):
        self.dataset.events.drop(
            columns=["scenario"],
            inplace=True,
        )

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt02_runs_without_event_id_column(self):
        self.dataset.events.drop(
            columns=["event_id"],
            inplace=True,
        )

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt02_accepts_empty_events_with_valid_schema(self):
        self.dataset.events.drop(
            index=self.dataset.events.index,
            inplace=True,
        )

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt02_reports_independent_row_errors(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"
        self.dataset.events.loc[1, "severity"] = "critical"

        check = self._get_evt02()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)


    def _get_evt03(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-03"
        )

    def test_evt03_accepts_valid_events_across_scenarios(self):
        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt03_accepts_start_index_zero(self):
        self.dataset.events.loc[0, "start_index"] = 0

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt03_accepts_end_index_equal_to_evaluation_length(self):
        self.dataset.events.loc[0, "end_index"] = EVALUATION_SAMPLES

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt03_rejects_negative_start_index(self):
        self.dataset.events.loc[0, "start_index"] = -1

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt03_rejects_end_index_equal_to_start_index(self):
        start = self.dataset.events.loc[0, "start_index"]
        self.dataset.events.loc[0, "end_index"] = start

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_end_index_before_start_index(self):
        self.dataset.events.loc[0, "start_index"] = 4
        self.dataset.events.loc[0, "end_index"] = 3

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_end_index_beyond_evaluation_length(self):
        self.dataset.events.loc[0, "end_index"] = (
            EVALUATION_SAMPLES + 1
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_float_start_index(self):
        self.dataset.events["start_index"] = (
            self.dataset.events["start_index"].astype(object)
        )
        self.dataset.events.loc[0, "start_index"] = 1.5

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_float_end_index(self):
        self.dataset.events["end_index"] = (
            self.dataset.events["end_index"].astype(object)
        )
        self.dataset.events.loc[0, "end_index"] = 3.5

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_string_index(self):
        self.dataset.events["start_index"] = (
            self.dataset.events["start_index"].astype(object)
        )
        self.dataset.events.loc[0, "start_index"] = "1"

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_boolean_index(self):
        self.dataset.events["start_index"] = (
            self.dataset.events["start_index"].astype(object)
        )
        self.dataset.events.loc[0, "start_index"] = True

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_missing_required_column(self):
        self.dataset.events.drop(
            columns=["start_index"],
            inplace=True,
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt03_rejects_non_dataframe_events(self):
        invalid_dataset = replace(
            self.dataset,
            events=[],
        )

        check = self._get_evt03(invalid_dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_unknown_scenario(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_missing_scenario_evaluation(self):
        scenario = self.dataset.events.loc[0, "scenario"]
        del self.dataset.evaluation[scenario]

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_rejects_non_dataframe_scenario_evaluation(self):
        scenario = self.dataset.events.loc[0, "scenario"]
        self.dataset.evaluation[scenario] = []

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt03_reports_independent_errors_and_continues(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"
        self.dataset.events.loc[1, "end_index"] = (
            EVALUATION_SAMPLES + 1
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

    def test_evt03_reports_multiple_index_errors_for_one_event(self):
        self.dataset.events.loc[0, "start_index"] = -1
        self.dataset.events.loc[0, "end_index"] = (
            EVALUATION_SAMPLES + 1
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

    def test_evt03_runs_without_event_id_column(self):
        self.dataset.events.drop(
            columns=["event_id"],
            inplace=True,
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt03_accepts_empty_events_with_valid_schema(self):
        self.dataset.events.drop(
            index=self.dataset.events.index,
            inplace=True,
        )

        check = self._get_evt03()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt03_does_not_modify_source_dataframes(self):
        events_before = self.dataset.events.copy(deep=True)
        evaluations_before = {
            scenario: frame.copy(deep=True)
            for scenario, frame in self.dataset.evaluation.items()
        }

        self._get_evt03()

        pd.testing.assert_frame_equal(
            self.dataset.events,
            events_before,
        )

        self.assertEqual(
            set(self.dataset.evaluation),
            set(evaluations_before),
        )

        for scenario, expected in evaluations_before.items():
            pd.testing.assert_frame_equal(
                self.dataset.evaluation[scenario],
                expected,
            )



    def _get_evt04(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-04"
        )

    def _evt04_dataset(self, intervals):
        template = self.dataset.events.iloc[0].copy()
        rows = []

        for position, (scenario, start, end) in enumerate(intervals):
            row = template.copy()
            row["event_id"] = f"evt04-{position}"
            row["scenario"] = scenario
            row["start_index"] = start
            row["end_index"] = end
            rows.append(row)

        events = pd.DataFrame(
            rows,
            columns=self.dataset.events.columns,
        )
        return replace(self.dataset, events=events)

    def test_evt04_accepts_non_overlapping_intervals(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 3),
            ("sudden_spike", 4, 6),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_accepts_adjacent_intervals(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 3),
            ("sudden_spike", 3, 5),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt04_rejects_partial_overlap(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("overlap_pairs=1", check.actual)

    def test_evt04_rejects_nested_intervals(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 7),
            ("sudden_spike", 3, 5),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("overlap_pairs=1", check.actual)

    def test_evt04_rejects_identical_intervals(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 2, 5),
            ("sudden_spike", 2, 5),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("overlap_pairs=1", check.actual)

    def test_evt04_reports_all_overlapping_pairs(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 6),
            ("sudden_spike", 2, 5),
            ("sudden_spike", 4, 7),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("overlap_pairs=3", check.actual)

    def test_evt04_compares_only_events_in_the_same_scenario(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 5),
            ("gradual_drift", 1, 5),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_is_independent_of_dataframe_row_order(self):
        intervals = [
            ("sudden_spike", 1, 6),
            ("sudden_spike", 2, 5),
            ("sudden_spike", 4, 7),
        ]
        dataset = self._evt04_dataset(intervals)
        reordered = replace(
            dataset,
            events=dataset.events.iloc[::-1].copy(),
        )

        first = self._get_evt04(dataset)
        second = self._get_evt04(reordered)

        self.assertEqual(first.status, second.status)
        self.assertEqual(first.actual, second.actual)

        first_details = dict(first.details)
        second_details = dict(second.details)

        self.assertEqual(
            {
                (key, value)
                for key, value in first_details.items()
                if key.startswith("event_")
            },
            {
                (key, value)
                for key, value in second_details.items()
                if key.startswith("event_")
            },
        )

    def test_evt04_skips_non_integral_start_index(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        dataset.events["start_index"] = (
            dataset.events["start_index"].astype(object)
        )
        dataset.events.loc[0, "start_index"] = 1.5

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_skips_non_integral_end_index(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        dataset.events["end_index"] = (
            dataset.events["end_index"].astype(object)
        )
        dataset.events.loc[0, "end_index"] = "4"

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_skips_boolean_indices(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        dataset.events["start_index"] = (
            dataset.events["start_index"].astype(object)
        )
        dataset.events.loc[0, "start_index"] = True

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_skips_unknown_scenario(self):
        dataset = self._evt04_dataset([
            ("unknown_scenario", 1, 4),
            ("sudden_spike", 3, 6),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt04_skips_out_of_bounds_intervals(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, EVALUATION_SAMPLES + 1),
            ("sudden_spike", 3, 6),
        ])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("overlap_pairs=0", check.actual)

    def test_evt04_runs_without_event_id_column(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        dataset.events.drop(columns=["event_id"], inplace=True)

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)
        details = dict(check.details)
        self.assertIn("unavailable", details.values())

    def test_evt04_accepts_empty_events_with_valid_schema(self):
        dataset = replace(
            self.dataset,
            events=self.dataset.events.iloc[0:0].copy(),
        )

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt04_rejects_missing_required_column(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
        ])
        dataset.events.drop(columns=["start_index"], inplace=True)

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt04_rejects_non_dataframe_events(self):
        dataset = replace(self.dataset, events=[])

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.FAIL)

    def test_evt04_skips_missing_scenario_evaluation(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        del dataset.evaluation["sudden_spike"]

        check = self._get_evt04(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt04_does_not_modify_source_dataframes(self):
        dataset = self._evt04_dataset([
            ("sudden_spike", 1, 4),
            ("sudden_spike", 3, 6),
        ])
        events_before = dataset.events.copy(deep=True)
        evaluations_before = {
            scenario: frame.copy(deep=True)
            for scenario, frame in dataset.evaluation.items()
        }

        self._get_evt04(dataset)

        pd.testing.assert_frame_equal(
            dataset.events,
            events_before,
        )
        self.assertEqual(
            set(dataset.evaluation),
            set(evaluations_before),
        )

        for scenario, expected in evaluations_before.items():
            pd.testing.assert_frame_equal(
                dataset.evaluation[scenario],
                expected,
            )


    def _get_evt05(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-05"
        )

    def test_evt05_accepts_valid_event_timestamps(self):
        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("issues=0", check.actual)

    def test_evt05_rejects_mismatched_start_timestamp(self):
        self.dataset.events.loc[0, "start_timestamp"] = (
            "2025-01-01T00:00:00"
        )

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("start_timestamp", dict(check.details).values())

    def test_evt05_rejects_mismatched_end_timestamp(self):
        self.dataset.events.loc[0, "end_timestamp"] = (
            "2025-01-01T00:00:00"
        )

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("end_timestamp", dict(check.details).values())

    def test_evt05_rejects_invalid_timestamp(self):
        self.dataset.events.loc[0, "start_timestamp"] = "not-a-timestamp"

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt05_rejects_missing_event_timestamp_column(self):
        self.dataset.events.drop(
            columns=["start_timestamp"],
            inplace=True,
        )

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("start_timestamp", dict(check.details).values())

    def test_evt05_rejects_missing_evaluation_timestamp_column(self):
        scenario = self.dataset.events.loc[0, "scenario"]
        self.dataset.evaluation[scenario].drop(
            columns=["timestamp"],
            inplace=True,
        )

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt05_skips_unknown_scenario(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("issues=0", check.actual)

    def test_evt05_skips_invalid_indices(self):
        self.dataset.events.loc[0, "start_index"] = -1

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=4", check.actual)

    def test_evt05_skips_out_of_bounds_indices(self):
        scenario = self.dataset.events.loc[0, "scenario"]
        evaluation_length = len(self.dataset.evaluation[scenario])
        self.dataset.events.loc[0, "start_index"] = evaluation_length

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=4", check.actual)
        self.assertIn("issues=0", check.actual)

    def test_evt05_skips_non_integral_indices(self):
        self.dataset.events["start_index"] = (
            self.dataset.events["start_index"].astype(object)
        )
        self.dataset.events.loc[0, "start_index"] = 1.5

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=4", check.actual)
        self.assertIn("issues=0", check.actual)

    def test_evt05_skips_missing_scenario_evaluation(self):
        scenario = self.dataset.events.loc[0, "scenario"]
        del self.dataset.evaluation[scenario]

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=4", check.actual)

    def test_evt05_accepts_empty_events_with_valid_schema(self):
        dataset = replace(
            self.dataset,
            events=self.dataset.events.iloc[0:0].copy(),
        )

        check = self._get_evt05(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=0", check.actual)

    def test_evt05_runs_without_event_id_column(self):
        self.dataset.events.drop(
            columns=["event_id"],
            inplace=True,
        )

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt05_reports_independent_timestamp_errors(self):
        self.dataset.events.loc[0, "start_timestamp"] = "invalid-start"
        self.dataset.events.loc[1, "end_timestamp"] = "invalid-end"

        check = self._get_evt05()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

    def test_evt05_does_not_modify_source_dataframes(self):
        events_before = self.dataset.events.copy(deep=True)
        evaluations_before = {
            scenario: frame.copy(deep=True)
            for scenario, frame in self.dataset.evaluation.items()
        }

        self._get_evt05()

        pd.testing.assert_frame_equal(
            self.dataset.events,
            events_before,
        )
        self.assertEqual(
            set(self.dataset.evaluation),
            set(evaluations_before),
        )

        for scenario, expected in evaluations_before.items():
            pd.testing.assert_frame_equal(
                self.dataset.evaluation[scenario],
                expected,
            )


    def _get_evt06(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-06"
        )


    def _get_evt07(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-07"
        )

    def _get_evt08(self, dataset=None):
        result = self.auditor.audit_seed(
            dataset or self.dataset,
            self.manifest,
        )
        return next(
            check for check in result.checks
            if check.check_id == "EVT-08"
        )

    def test_evt06_accepts_valid_event_json(self):
        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("issues=0", check.actual)

    def test_evt06_rejects_invalid_affected_features_json(self):
        self.dataset.events.loc[0, "affected_features"] = "[invalid"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("affected_features", dict(check.details).values())

    def test_evt06_rejects_invalid_injection_parameters_json(self):
        self.dataset.events.loc[0, "injection_parameters"] = "{invalid"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("injection_parameters", dict(check.details).values())

    def test_evt06_rejects_empty_affected_features(self):
        self.dataset.events.loc[0, "affected_features"] = "[]"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt06_rejects_non_array_affected_features(self):
        self.dataset.events.loc[0, "affected_features"] = (
            '{"latency_ms": true}'
        )

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt06_rejects_unknown_feature_names(self):
        self.dataset.events.loc[0, "affected_features"] = (
            '["latency_ms", "unknown_feature"]'
        )

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt06_rejects_non_object_injection_parameters(self):
        self.dataset.events.loc[0, "injection_parameters"] = "[1, 2, 3]"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=1", check.actual)

    def test_evt06_reports_independent_field_errors(self):
        self.dataset.events.loc[0, "affected_features"] = "invalid"
        self.dataset.events.loc[1, "injection_parameters"] = "invalid"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

        fields = [
            value for key, value in check.details
            if key == "field"
        ]
        self.assertIn("affected_features", fields)
        self.assertIn("injection_parameters", fields)

    def test_evt06_skips_unknown_scenarios(self):
        self.dataset.events.loc[0, "scenario"] = "unknown_scenario"

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=4", check.actual)
        self.assertIn("issues=0", check.actual)

    def test_evt06_rejects_missing_required_columns(self):
        self.dataset.events.drop(
            columns=["affected_features"],
            inplace=True,
        )

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            "affected_features",
            dict(check.details).values(),
        )

    def test_evt06_accepts_empty_events_with_valid_schema(self):
        dataset = replace(
            self.dataset,
            events=self.dataset.events.iloc[0:0].copy(),
        )

        check = self._get_evt06(dataset)

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=0", check.actual)

    def test_evt06_runs_without_event_id_column(self):
        self.dataset.events.drop(
            columns=["event_id"],
            inplace=True,
        )

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt06_handles_non_string_json_values(self):
        self.dataset.events["injection_parameters"] = (
            self.dataset.events["injection_parameters"].astype(object)
        )
        self.dataset.events.loc[0, "affected_features"] = None
        self.dataset.events.loc[1, "injection_parameters"] = 123

        check = self._get_evt06()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

    def test_evt06_does_not_modify_source_events(self):
        events_before = self.dataset.events.copy(deep=True)

        self._get_evt06()

        pd.testing.assert_frame_equal(
            self.dataset.events,
            events_before,
        )


    def test_evt07_accepts_valid_event_features(self):
        check = self._get_evt07()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("5 valid event(s)", check.actual)

    def test_evt07_rejects_duplicate_affected_features(self):
        features = json.loads(
            self.dataset.events.loc[0, "affected_features"]
        )
        features.append(features[0])
        self.dataset.events.loc[0, "affected_features"] = json.dumps(
            features
        )

        check = self._get_evt07()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            ("issue", "Duplicate affected feature"),
            check.details,
        )

    def test_evt07_rejects_feature_missing_from_evaluation(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        feature = json.loads(event["affected_features"])[0]

        self.dataset.evaluation[scenario] = (
            self.dataset.evaluation[scenario].drop(columns=[feature])
        )

        check = self._get_evt07()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("data_source", "evaluation"), check.details)
        self.assertIn(("feature", feature), check.details)

    def test_evt07_does_not_require_features_in_ground_truth(self):
        check = self._get_evt07()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("5 valid event(s)", check.actual)

    def test_evt07_reports_multiple_independent_feature_errors(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        features = json.loads(event["affected_features"])
        first_feature, second_feature = features[:2]

        features.append(first_feature)
        self.dataset.events.loc[0, "affected_features"] = json.dumps(
            features
        )

        self.dataset.evaluation[scenario] = (
            self.dataset.evaluation[scenario].drop(
                columns=[first_feature]
            )
        )
        check = self._get_evt07()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("2 issue(s)", check.actual)
        self.assertIn(
            ("issue", "Duplicate affected feature"),
            check.details,
        )
        self.assertIn(("data_source", "evaluation"), check.details)

    def test_evt07_leaves_invalid_json_to_evt06(self):
        self.dataset.events.loc[0, "affected_features"] = "[invalid"

        result = self.auditor.audit_seed(
            self.dataset,
            self.manifest,
        )
        checks = {
            check.check_id: check
            for check in result.checks
        }

        self.assertEqual(
            checks["EVT-06"].status,
            InspectionStatus.FAIL,
        )
        self.assertEqual(
            checks["EVT-07"].status,
            InspectionStatus.PASS,
        )
        self.assertIn(
            "4 valid event(s)",
            checks["EVT-07"].actual,
        )

    def test_evt08_accepts_valid_event_ground_truth_alignment(self):
        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=5", check.actual)

    def test_evt08_rejects_incorrect_anomaly_label(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        sample_index = int(event["start_index"])
        self.dataset.ground_truth[scenario].iloc[
            sample_index,
            self.dataset.ground_truth[scenario].columns.get_loc("is_anomaly"),
        ] = 0

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "is_anomaly"), check.details)
        self.assertIn(("sample_index", str(sample_index)), check.details)

    def test_evt08_rejects_incorrect_event_id(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        sample_index = int(event["start_index"])
        self.dataset.ground_truth[scenario].iloc[
            sample_index,
            self.dataset.ground_truth[scenario].columns.get_loc("event_id"),
        ] = "wrong-event-id"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "event_id"), check.details)

    def test_evt08_rejects_incorrect_anomaly_type(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        sample_index = int(event["start_index"])
        self.dataset.ground_truth[scenario].iloc[
            sample_index,
            self.dataset.ground_truth[scenario].columns.get_loc("anomaly_type"),
        ] = "wrong-scenario"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "anomaly_type"), check.details)

    def test_evt08_rejects_incorrect_severity(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        sample_index = int(event["start_index"])
        self.dataset.ground_truth[scenario].iloc[
            sample_index,
            self.dataset.ground_truth[scenario].columns.get_loc("severity"),
        ] = "wrong-severity"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "severity"), check.details)

    def test_evt08_reports_multiple_independent_mismatches(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        sample_index = int(event["start_index"])
        ground_truth = self.dataset.ground_truth[scenario]
        ground_truth.iloc[
            sample_index,
            ground_truth.columns.get_loc("event_id"),
        ] = "wrong-event-id"
        ground_truth.iloc[
            sample_index,
            ground_truth.columns.get_loc("severity"),
        ] = "wrong-severity"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn("issues=2", check.actual)

    def test_evt08_uses_half_open_event_intervals(self):
        event = self.dataset.events.iloc[0]
        scenario = event["scenario"]
        end_index = int(event["end_index"])
        ground_truth = self.dataset.ground_truth[scenario]
        ground_truth.iloc[
            end_index,
            ground_truth.columns.get_loc("event_id"),
        ] = "outside-event"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.PASS)

    def test_evt08_skips_invalid_and_duplicate_event_ids(self):
        first_id = self.dataset.events.iloc[0]["event_id"]
        self.dataset.events.iloc[
            1,
            self.dataset.events.columns.get_loc("event_id"),
        ] = first_id

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("skipped_events=2", check.actual)

    def test_evt08_is_independent_of_invalid_event_json(self):
        self.dataset.events.loc[0, "affected_features"] = "[invalid"

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("checked_events=5", check.actual)

    def test_evt08_skips_unhashable_severity_owned_by_evt02(self):
        self.dataset.events.iloc[
            0,
            self.dataset.events.columns.get_loc("severity"),
        ] = ["invalid"]

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.PASS)
        self.assertIn("skipped_events=1", check.actual)

    def test_evt08_is_not_applicable_when_ground_truth_scenario_is_missing(self):
        scenario = self.dataset.events.iloc[0]["scenario"]
        del self.dataset.ground_truth[scenario]

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.NOT_APPLICABLE)
        self.assertIn("Ground Truth", check.message)

    def test_evt08_is_not_applicable_when_required_ground_truth_columns_are_missing(self):
        scenario = self.dataset.events.iloc[0]["scenario"]
        self.dataset.ground_truth[scenario] = (
            self.dataset.ground_truth[scenario].drop(columns=["severity"])
        )

        check = self._get_evt08()

        self.assertEqual(check.status, InspectionStatus.NOT_APPLICABLE)
        self.assertIn("severity", check.actual)

    def test_evt08_does_not_modify_source_dataframes(self):
        events_before = self.dataset.events.copy(deep=True)
        ground_truth_before = {
            scenario: frame.copy(deep=True)
            for scenario, frame in self.dataset.ground_truth.items()
        }

        self._get_evt08()

        pd.testing.assert_frame_equal(self.dataset.events, events_before)
        for scenario, expected in ground_truth_before.items():
            pd.testing.assert_frame_equal(
                self.dataset.ground_truth[scenario],
                expected,
            )


class TestEventParameterSemanticAuditor(unittest.TestCase):

    def setUp(self):
        self.dataset, self.manifest = _build_real_event_audit_fixture()
        self.auditor = GroundTruthAuditor()

    def _get_evt09(self):
        result = self.auditor.audit_seed(
            self.dataset,
            self.manifest,
        )
        return next(
            item for item in result.checks
            if item.check_id == "EVT-09"
        )

    def _scenario_row_index(self, scenario):
        matches = self.dataset.events.index[
            self.dataset.events["scenario"].eq(scenario)
        ]
        self.assertGreater(len(matches), 0)
        return matches[0]

    def _parameters(self, row_index):
        return json.loads(
            self.dataset.events.at[row_index, "injection_parameters"]
        )

    def _store_parameters(self, row_index, parameters):
        self.dataset.events.at[row_index, "injection_parameters"] = json.dumps(
            parameters,
            sort_keys=True,
            separators=(",", ":"),
        )

    def test_evt09_accepts_all_real_generator_events(self):
        check = self._get_evt09()

        self.assertEqual(len(self.dataset.events), 27)
        self.assertEqual(check.status, InspectionStatus.PASS, check.details)

    def test_evt09_rejects_noncanonical_gradual_drift_duration(self):
        row_index = self._scenario_row_index("gradual_drift")

        start = int(self.dataset.events.at[row_index, "start_index"])
        self.dataset.events.at[row_index, "end_index"] = start + 59

        parameters = self._parameters(row_index)
        parameters["duration_samples"] = 59
        self._store_parameters(row_index, parameters)

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            ("field", "duration_samples"),
            check.details,
        )
    def test_evt09_rejects_additional_parameter_keys(self):
        row_index = self._scenario_row_index("sudden_spike")
        parameters = self._parameters(row_index)
        parameters["unexpected_parameter"] = 1
        self._store_parameters(row_index, parameters)

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            ("field", "injection_parameters.keys"),
            check.details,
        )

    def test_evt09_rejects_unsupported_sudden_spike_multiplier(self):
        row_index = self._scenario_row_index("sudden_spike")
        parameters = self._parameters(row_index)
        parameters["multiplier"] = 4.0
        self._store_parameters(row_index, parameters)

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "multiplier"), check.details)

    def test_evt09_rejects_scenario_incompatible_features(self):
        row_index = self._scenario_row_index("sudden_spike")
        self.dataset.events.at[row_index, "affected_features"] = json.dumps(
            ["latency_ms", "jitter_ms"]
        )

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "affected_features"), check.details)

    def test_evt09_rejects_incomplete_scenario_event_count(self):
        row_index = self._scenario_row_index("sudden_spike")
        self.dataset.events.drop(index=row_index, inplace=True)

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "event_count"), check.details)
    def test_evt09_rejects_burst_clusters_out_of_temporal_order(self):
        burst_rows = self.dataset.events.index[
            self.dataset.events["scenario"].eq("burst_anomalies")
        ]

        for row_index in burst_rows:
            parameters = self._parameters(row_index)
            cluster_id = parameters["cluster_id"]

            if cluster_id in (1, 2):
                parameters["cluster_id"] = 3 - cluster_id
                self._store_parameters(row_index, parameters)

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            ("field", "cluster_temporal_order"),
            check.details,
        )

    def test_evt09_rejects_inconsistent_burst_inter_event_gap(self):
        burst_rows = self.dataset.events[
            self.dataset.events["scenario"].eq("burst_anomalies")
        ]

        cluster_events = []

        for row_index, row in burst_rows.iterrows():
            parameters = json.loads(row["injection_parameters"])
            if parameters["cluster_id"] == 1:
                cluster_events.append(
                    {
                        "row_index": row_index,
                        "event_number": parameters["event_in_cluster"],
                        "parameters": parameters,
                        "start": int(row["start_index"]),
                        "end": int(row["end_index"]),
                    }
                )

        cluster_events.sort(key=lambda item: item["event_number"])
        self.assertEqual(len(cluster_events), 5)

        previous_event, current_event = cluster_events[:2]
        actual_gap = current_event["start"] - previous_event["end"]

        self.assertGreaterEqual(actual_gap, 0)
        self.assertIn(actual_gap, (1, 2, 3))

        current_event["parameters"]["gap_before_samples"] = (
            1 if actual_gap != 1 else 2
        )
        self._store_parameters(
            current_event["row_index"],
            current_event["parameters"],
        )

        check = self._get_evt09()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(
            ("field", "gap_before_samples"),
            check.details,
        )


class TestEvaluationInjectionIntegrity(unittest.TestCase):

    def setUp(self):
        self.dataset, self.manifest = _build_real_event_audit_fixture()
        self.auditor = GroundTruthAuditor()

    def _get_evt10(self):
        return self.auditor._check_evaluation_injection_integrity(
            self.dataset
        )

    def _event_row(self, scenario):
        matches = self.dataset.events.index[
            self.dataset.events["scenario"].eq(scenario)
        ]
        self.assertGreater(len(matches), 0)
        return matches[0]

    def test_evt10_accepts_all_real_generator_scenarios(self):
        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.PASS, check.details)
        self.assertIn("checked_scenarios=6", check.actual)

    def test_evt10_rejects_modified_normal_evaluation(self):
        self.dataset.evaluation["normal"].loc[0, "latency_ms"] += 1.0

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("scenario", "normal"), check.details)
        self.assertIn(("field", "latency_ms"), check.details)

    def test_evt10_rejects_modified_injected_feature(self):
        row_index = self._event_row("sudden_spike")
        start = int(self.dataset.events.at[row_index, "start_index"])

        self.dataset.evaluation["sudden_spike"].loc[
            start, "latency_ms"
        ] += 1.0

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("scenario", "sudden_spike"), check.details)
        self.assertIn(("field", "latency_ms"), check.details)

    def test_evt10_rejects_modified_unaffected_feature_inside_event(self):
        row_index = self._event_row("sudden_spike")
        start = int(self.dataset.events.at[row_index, "start_index"])

        self.dataset.evaluation["sudden_spike"].loc[
            start, "cpu_usage_pct"
        ] += 1.0

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "cpu_usage_pct"), check.details)

    def test_evt10_rejects_changes_outside_event_intervals(self):
        row_index = self._event_row("sudden_spike")
        start = int(self.dataset.events.at[row_index, "start_index"])
        outside_index = 0 if start != 0 else len(self.dataset.evaluation_base) - 1

        self.dataset.evaluation["sudden_spike"].loc[
            outside_index, "latency_ms"
        ] += 1.0

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "latency_ms"), check.details)

    def test_evt10_rejects_timestamp_changes(self):
        self.dataset.evaluation["normal"].loc[
            0, "timestamp"
        ] += pd.Timedelta(seconds=30)

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("field", "timestamp"), check.details)

    def test_evt10_rejects_variance_mean_changes(self):
        row_index = self._event_row("variance_shift")
        start = int(self.dataset.events.at[row_index, "start_index"])

        self.dataset.evaluation["variance_shift"].loc[
            start, "latency_ms"
        ] += 1.0

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("scenario", "variance_shift"), check.details)
        self.assertTrue(
            any(
                value == "latency_ms.mean"
                for field, value in check.details
                if field == "field"
            )
        )

    def test_evt10_rejects_multivariate_marginal_changes(self):
        row_index = self._event_row("multivariate_anomaly")
        start = int(self.dataset.events.at[row_index, "start_index"])

        self.dataset.evaluation["multivariate_anomaly"].loc[
            start, "jitter_ms"
        ] += 0.01

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertIn(("scenario", "multivariate_anomaly"), check.details)
        self.assertIn(("field", "jitter_ms.marginal"), check.details)

    def test_evt10_rejects_multivariate_correlation_metadata_mismatch(self):
        row_index = self._event_row("multivariate_anomaly")

        parameters = json.loads(
            self.dataset.events.at[
                row_index, "injection_parameters"
            ]
        )
        parameters["correlation_distance"] += 0.01

        self.dataset.events.at[
            row_index, "injection_parameters"
        ] = json.dumps(parameters)

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertTrue(
            any(
                value == "correlation_distance.metadata"
                for field, value in check.details
                if field == "field"
            ),
            check.details,
        )

    def test_evt10_rejects_insufficient_multivariate_correlation_change(self):
        row_index = self._event_row("multivariate_anomaly")

        event = self.dataset.events.loc[row_index]
        start = int(event["start_index"])
        end = int(event["end_index"])

        parameters = json.loads(event["injection_parameters"])
        permuted_features = parameters["permuted_features"]

        for feature in permuted_features:
            self.dataset.evaluation["multivariate_anomaly"].loc[
                start:end, feature
            ] = self.dataset.evaluation_base.loc[
                start:end, feature
            ].to_numpy()

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.FAIL)
        self.assertTrue(
            any(
                value == "correlation_distance"
                for field, value in check.details
                if field == "field"
            ),
            check.details,
        )


    def test_evt10_skips_scenario_with_malformed_severity(self):
        row_index = self._event_row("sudden_spike")
        self.dataset.events.at[row_index, "severity"] = None

        check = self._get_evt10()

        self.assertEqual(check.status, InspectionStatus.PASS, check.details)
        self.assertIn("skipped_scenarios=1", check.actual)

    def test_evt10_is_not_applicable_when_all_evaluations_are_unverifiable(self):
        for scenario in SCENARIO_NAMES:
            self.dataset.evaluation[scenario] = (
                self.dataset.evaluation[scenario].iloc[:-1].copy()
            )

        check = self._get_evt10()

        self.assertEqual(
            check.status,
            InspectionStatus.NOT_APPLICABLE,
        )

    def test_evt10_does_not_modify_source_dataframes(self):
        base_before = self.dataset.evaluation_base.copy(deep=True)
        events_before = self.dataset.events.copy(deep=True)
        evaluations_before = {
            scenario: frame.copy(deep=True)
            for scenario, frame in self.dataset.evaluation.items()
        }

        self._get_evt10()

        pd.testing.assert_frame_equal(
            self.dataset.evaluation_base,
            base_before,
        )
        pd.testing.assert_frame_equal(
            self.dataset.events,
            events_before,
        )
        for scenario, expected in evaluations_before.items():
            pd.testing.assert_frame_equal(
                self.dataset.evaluation[scenario],
                expected,
            )


class TestGroundTruthAuditorFaultIsolation(unittest.TestCase):

    def setUp(self):
        self.auditor = GroundTruthAuditor()

    def test_audit_preserves_seed_isolation(self):
        first_dataset, first_manifest = _build_audit_fixture(seed=1000)
        second_dataset, second_manifest = _build_audit_fixture(seed=1001)

        manifest = pd.concat(
            [first_manifest, second_manifest],
            ignore_index=True,
        )

        original_audit_seed = self.auditor.audit_seed

        def audit_seed_with_failure(dataset, current_manifest):
            if dataset.seed == 1000:
                raise RuntimeError("simulated seed failure")
            return original_audit_seed(dataset, current_manifest)

        with patch.object(
            self.auditor,
            "audit_seed",
            side_effect=audit_seed_with_failure,
        ):
            report = self.auditor.audit(
                [first_dataset, second_dataset],
                manifest,
            )

        self.assertEqual(
            [result.seed for result in report.seed_results],
            [1000, 1001],
        )
        self.assertEqual(
            report.seed_results[0].status,
            InspectionStatus.FAIL,
        )
        # The synthetic fixture uses test-only injection parameters, so
        # EVT-09 may legitimately fail. The important isolation guarantee
        # is that the first seed's exception does not leak into the second.
        self.assertFalse(
            any(
                "simulated seed failure" in check.message
                for check in report.seed_results[1].checks
            )
        )
        self.assertEqual(
            len(report.seed_results[1].checks),
            52,
        )

    def test_failed_seed_generates_complete_failure_report(self):
        dataset, manifest = _build_audit_fixture(seed=1000)

        with patch.object(
            self.auditor,
            "audit_seed",
            side_effect=RuntimeError("simulated seed failure"),
        ):
            report = self.auditor.audit([dataset], manifest)

        result = report.seed_results[0]

        self.assertEqual(result.seed, 1000)
        self.assertEqual(result.dataset_count, len(SCENARIO_NAMES))
        self.assertEqual(len(result.checks), 52)
        self.assertEqual(result.failed_checks, 52)
        self.assertTrue(
            all(
                check.status == InspectionStatus.FAIL
                for check in result.checks
            )
        )
        self.assertTrue(
            all(
                "simulated seed failure" in check.message
                for check in result.checks
            )
        )

    def test_audit_preserves_seed_order(self):
        first_dataset, first_manifest = _build_audit_fixture(seed=1002)
        second_dataset, second_manifest = _build_audit_fixture(seed=1000)

        manifest = pd.concat(
            [first_manifest, second_manifest],
            ignore_index=True,
        )

        report = self.auditor.audit(
            [first_dataset, second_dataset],
            manifest,
        )

        self.assertEqual(
            [result.seed for result in report.seed_results],
            [1002, 1000],
        )

    def test_audit_rejects_duplicate_seeds(self):
        first_dataset, first_manifest = _build_audit_fixture(seed=1000)
        second_dataset, second_manifest = _build_audit_fixture(seed=1000)

        manifest = pd.concat(
            [first_manifest, second_manifest],
            ignore_index=True,
        )

        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            self.auditor.audit(
                [first_dataset, second_dataset],
                manifest,
            )

    def test_audit_rejects_invalid_dataset_type(self):
        _, manifest = _build_audit_fixture()

        with self.assertRaisesRegex(TypeError, "SeedDataset"):
            self.auditor.audit([object()], manifest)


if __name__ == "__main__":
    unittest.main()

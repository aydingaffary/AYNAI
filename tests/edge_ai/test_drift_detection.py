
import numpy as np
import pandas as pd
import pytest

from experiments.edge_ai.data.telemetry_generator import FEATURE_COLUMNS
from experiments.edge_ai.evaluation.drift_detection import (
    DriftDetectionConfig,
    DriftDetectionEvaluator,
)


def make_frame(rows, seed=7):
    rng = np.random.default_rng(seed)
    values = rng.normal(
        0.0,
        1.0,
        size=(rows, len(FEATURE_COLUMNS)),
    )
    return pd.DataFrame(
        values,
        columns=list(FEATURE_COLUMNS),
    )


def make_events(scenario, intervals):
    return pd.DataFrame(
        [
            {
                "scenario": scenario,
                "start_index": start,
                "end_index": end,
            }
            for start, end in intervals
        ],
        columns=[
            "scenario",
            "start_index",
            "end_index",
        ],
    )


def test_config_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        DriftDetectionConfig(window_size=0)

    with pytest.raises(ValueError):
        DriftDetectionConfig(step_size=-1)

    with pytest.raises(ValueError):
        DriftDetectionConfig(psi_bins=1)


def test_stable_distribution():
    baseline = make_frame(300, seed=10)

    evaluator = DriftDetectionEvaluator(
        DriftDetectionConfig(
            window_size=60,
            step_size=30,
        )
    )

    result = evaluator.evaluate_scenario(
        seed=10,
        scenario="stable",
        reference_frame=baseline,
        evaluation_frame=make_frame(180, seed=11),
        events=make_events("stable", []),
    )

    assert result.window_count == 5
    assert result.event_count == 0
    assert result.detection_rate is None
    assert result.false_alarm_rate is not None


def test_distribution_shift_detection():
    baseline = make_frame(400, seed=20)
    evaluation = make_frame(180, seed=21)

    evaluation.loc[
        60:149,
        list(FEATURE_COLUMNS),
    ] += 4.0

    evaluator = DriftDetectionEvaluator(
        DriftDetectionConfig(
            window_size=30,
            step_size=15,
            psi_threshold=0.20,
            wasserstein_threshold=0.50,
        )
    )

    result = evaluator.evaluate_scenario(
        seed=20,
        scenario="shift",
        reference_frame=baseline,
        evaluation_frame=evaluation,
        events=make_events(
            "shift",
            [(60, 150)],
        ),
    )

    assert result.event_count == 1
    assert result.detected_event_count == 1
    assert result.detection_rate == 1.0
    assert result.mean_detection_delay_samples is not None


def test_invalid_event_interval():
    evaluator = DriftDetectionEvaluator(
        DriftDetectionConfig(window_size=20)
    )

    with pytest.raises(
        ValueError,
        match="Invalid event interval",
    ):
        evaluator.evaluate_scenario(
            seed=1,
            scenario="bad",
            reference_frame=make_frame(100),
            evaluation_frame=make_frame(60),
            events=make_events(
                "bad",
                [(50, 70)],
            ),
        )


def test_non_finite_features_are_rejected():
    baseline = make_frame(100)
    evaluation = make_frame(60)

    evaluation.loc[
        0,
        FEATURE_COLUMNS[0],
    ] = np.nan

    evaluator = DriftDetectionEvaluator(
        DriftDetectionConfig(window_size=20)
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluator.evaluate_scenario(
            seed=1,
            scenario="bad",
            reference_frame=baseline,
            evaluation_frame=evaluation,
            events=make_events("bad", []),
        )

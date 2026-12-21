"""Verify observations describe actual values, including changing selections."""
import numpy as np
import pandas as pd

from app.observations import (
    approach_observation, benchmark_observation, dataset_observation,
    metric_observation, paired_observation, segmentation_observation,
    span_observation, trial_observation,
)


def test_observations_use_displayed_data():
    """Tie dashboard interpretations to the values used in the charts."""
    paired = pd.DataFrame({"Classical Approach": [.2, .5], "Dice": [.8, .7]})
    assert "2 of the 2" in approach_observation(paired)
    assert "35.00%" in approach_observation(paired)
    assert "75.00%" in approach_observation(paired)
    assert "+40.00" in approach_observation(paired)
    trials = pd.DataFrame({"trial": ["A", "B"], "Dice": [.2, .5]})
    assert "B gives" in trial_observation(trials, "trial")
    spans = pd.DataFrame({"span_px": [22, 35], "mean_dice": [.5, .52],
                          "minimum_dice": [.08, 0]})
    assert "22 px" in span_observation(spans, 22)
    assert "35 px" in span_observation(spans, 22)
    metrics = pd.DataFrame({"frame": [201, 211], "Dice": [.4, .9]})
    assert "frame 201" in metric_observation(metrics, "Dice")
    assert "frame 211" in metric_observation(metrics, "Dice")
    methods = pd.DataFrame({"method": ["A", "B"], "mean_dice": [.4, .9],
                            "mean_cldice": [.5, .95]})
    assert "B has the highest Dice" in paired_observation(methods)


def test_runtime_observation_does_not_assume_opencv_wins():
    """Avoid claiming a speedup when the reference is faster."""
    data = pd.DataFrame({"operation": ["A", "B"], "reference_ms": [2., 1.],
                         "opencv_ms": [1., 2.]})
    assert "1 of the 2" in benchmark_observation(data)
    assert "2 ms to 1 ms" in benchmark_observation(data)
    assert "50.0%" in benchmark_observation(data)
    data["opencv_ms"] = [3., 4.]
    assert "any of the 2" in benchmark_observation(data)
    assert "does not reduce" in benchmark_observation(data)


def test_image_observations():
    """Check annotation and prediction descriptions against example inputs."""
    mask = np.ones((10, 10), dtype=np.uint8)
    mask[0, 0] = 0
    assert "1 instrument pixels out of 100 (1.00%" in dataset_observation(mask)
    assert "not included" in segmentation_observation({}, 201, True)
    table = pd.DataFrame({"frame": [231], "new_fp": [20], "new_fn": [30],
                          "baseline_fp": [100], "baseline_fn": [200]})
    assert "incorrectly marks 20 and misses 30" in segmentation_observation({"frame_comparison": table}, 231, False)


def test_runtime_observation_explains_actual_reduction():
    """Check the reported runtime reduction against paired timings."""
    data = pd.DataFrame({"operation": ["Binary dilation"], "reference_ms": [4.36],
                         "opencv_ms": [0.0856]})
    note = benchmark_observation(data)
    assert "4.36 ms to 0.0856 ms" in note
    assert "98.0%" in note
    assert "×" not in note

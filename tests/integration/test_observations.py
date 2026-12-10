"""Verify observations describe actual values, including changing selections."""
import numpy as np
import pandas as pd

from app.observations import (
    approach_observation, benchmark_observation, dataset_observation,
    metric_observation, paired_observation, segmentation_observation,
    span_observation, trial_observation,
)


def test_observations_use_displayed_data():
    paired = pd.DataFrame({"Classical Approach": [.2, .5], "Dice": [.8, .7]})
    assert "2/2" in approach_observation(paired)
    assert "+40.00" in approach_observation(paired)
    trials = pd.DataFrame({"trial": ["A", "B"], "Dice": [.2, .5]})
    assert "B achieves" in trial_observation(trials, "trial")
    spans = pd.DataFrame({"span_px": [22, 35], "mean_dice": [.5, .52],
                          "minimum_dice": [.08, 0]})
    assert "22 px" in span_observation(spans, 22)
    assert "35 px" in span_observation(spans, 22)
    metrics = pd.DataFrame({"frame": [201, 211], "Dice": [.4, .9]})
    assert "frame 201" in metric_observation(metrics, "Dice")
    assert "frame 211" in metric_observation(metrics, "Dice")
    methods = pd.DataFrame({"method": ["A", "B"], "mean_dice": [.4, .9],
                            "mean_cldice": [.5, .95]})
    assert "B has the highest mean Dice" in paired_observation(methods)


def test_runtime_observation_does_not_assume_opencv_wins():
    data = pd.DataFrame({"operation": ["A", "B"], "reference_ms": [2., 1.],
                         "opencv_ms": [1., 2.]})
    assert "1/2" in benchmark_observation(data)
    assert "2.0× for A" in benchmark_observation(data)
    data["opencv_ms"] = [3., 4.]
    assert "0/2" in benchmark_observation(data)
    assert "No measured operator is faster" in benchmark_observation(data)


def test_image_observations():
    mask = np.ones((10, 10), dtype=np.uint8)
    mask[0, 0] = 0
    assert "1 instrument pixels (1.00%" in dataset_observation(mask)
    assert "background reference" in segmentation_observation({}, 201, True) or "reference" in segmentation_observation({}, 201, True)
    table = pd.DataFrame({"frame": [231], "new_fp": [20], "new_fn": [30],
                          "baseline_fp": [100], "baseline_fn": [200]})
    assert "20 false-positive" in segmentation_observation({"frame_comparison": table}, 231, False)

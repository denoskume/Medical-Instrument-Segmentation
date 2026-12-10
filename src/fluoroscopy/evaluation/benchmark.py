"""Operator-level timing and full-pipeline numerical regression.

Need: justify OpenCV integration by evidence instead of library preference.
Approach: run paired operators on identical matrices, warm up, record the
median of repeated timings and compare their outputs exactly. Full-run
comparison also checks probability maps, masks and metric tables.
Workflow: benchmark operations, compare persisted acquisition artifacts,
report every failed control. Timing is host-specific and does not establish
an independent scientific result.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from fluoroscopy.backends import opencv_backend, scipy_backend
from fluoroscopy.config import disk_footprint


def operator_benchmark(repeats=5, *, image=None, mask=None):
    """Measure paired operators using identical inputs and warm-up. Return median milliseconds, speedup and exact numeric equality for each operation. Default random arrays are for software tests only."""
    if repeats < 1:
        raise ValueError("At least one timing repeat is required.")
    if image is None:
        image = np.random.default_rng(626).random((512, 512))
    if mask is None:
        mask = image > 0.65
    operations = {
        "Binary dilation": (scipy_backend.binary_dilation, opencv_backend.binary_dilation, (mask, disk_footprint)),
        "Binary opening": (scipy_backend.binary_opening, opencv_backend.binary_opening, (mask, disk_footprint)),
        "Grayscale dilation": (scipy_backend.grey_dilation, opencv_backend.grey_dilation, (image, disk_footprint)),
        "Local maximum": (scipy_backend.maximum_filter, opencv_backend.maximum_filter, (image, 5)),
        "Fixed threshold (NumPy)": (scipy_backend.threshold, opencv_backend.threshold, (image, 0.1)),
        "Component filtering": (scipy_backend.retain_components, opencv_backend.retain_components, (mask, 22)),
    }
    measurements = []
    for name, (scientific_operator, opencv_operator, inputs) in operations.items():
        expected = scientific_operator(*inputs)
        observed = opencv_operator(*inputs)
        median_times = []
        for operator in (scientific_operator, opencv_operator):
            operator(*inputs)  # Warm up before timing repeated calls.
            samples = []
            for _ in range(repeats):
                start = perf_counter()
                operator(*inputs)
                samples.append((perf_counter() - start) * 1000)
            median_times.append(float(np.median(samples)))
        measurements.append({
            "operation": name,
            "reference_ms": median_times[0],
            "opencv_ms": median_times[1],
            "speedup": median_times[0] / median_times[1],
            "exact_match": bool(np.array_equal(expected, observed)),
            "max_abs_error": float(np.max(np.abs(expected.astype(float) - observed.astype(float)))),
        })
    return pd.DataFrame(measurements)


def compare_runs(reference, candidate):
    """Compare persisted arrays exactly and numeric tables with the stated 1e-12 tolerance. Return one Boolean per validation control; never replace failing values."""
    reference, candidate = Path(reference), Path(candidate)
    array_names = ("numbers", "frames", "manual", "baseline", "predicted")
    with (np.load(reference / "arrays" / "review_arrays.npz", allow_pickle=False) as expected_arrays,
          np.load(candidate / "arrays" / "review_arrays.npz", allow_pickle=False) as observed_arrays):
        matches = {name: bool(np.array_equal(expected_arrays[name], observed_arrays[name]))
                   for name in array_names}
    with (np.load(reference / "arrays" / "prediction_scores.npz", allow_pickle=False) as expected_scores,
          np.load(candidate / "arrays" / "prediction_scores.npz", allow_pickle=False) as observed_scores):
        for name in ("probabilities", "threshold_masks"):
            matches[name] = bool(np.array_equal(expected_scores[name], observed_scores[name]))
    for name in ("frame_metrics", "trial_metrics", "sequence_metrics", "frame_comparison",
                 "trial_frame_metrics", "span_analysis", "structural_metrics", "paired_method_analysis",
                 "validation_folds", "feature_catalog"):
        expected_table = pd.read_csv(reference / "tables" / f"{name}.csv")
        observed_table = pd.read_csv(candidate / "tables" / f"{name}.csv")
        try:
            pd.testing.assert_frame_equal(expected_table, observed_table, check_exact=False,
                                          rtol=1e-12, atol=1e-12)
            matches[name] = True
        except AssertionError:
            matches[name] = False
    return matches


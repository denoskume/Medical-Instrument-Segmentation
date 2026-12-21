"""Check deterministic probability reduction and nonfinite metric semantics."""
import warnings

import numpy as np
import pandas as pd

from fluoroscopy.evaluation.analysis import METRICS, summarize_metrics
from fluoroscopy.backends import use_backend
from fluoroscopy.learning.model import predict_held_out_pairs


def test_full_feature_path_and_backends_are_identical():
    """Check that selecting every channel preserves predictions across execution paths."""
    generator = np.random.default_rng(42)
    features = [generator.normal(size=(16, 16, 44)).astype(np.float32) for _ in range(6)]
    targets = [generator.random((16, 16)) > 0.8 for _ in features]
    ridges = [np.full((16, 16), 3.0) for _ in features]
    numbers = list(range(6))
    with use_backend("reference"):
        expected, expected_folds = predict_held_out_pairs(features, targets, ridges, numbers)
    with use_backend("opencv"):
        actual, actual_folds = predict_held_out_pairs(features, targets, ridges, numbers,
                                                      feature_indices=list(range(44)))
        repeated, _ = predict_held_out_pairs(features, targets, ridges, numbers)
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(actual, repeated)
    assert expected_folds == actual_folds


def test_infinite_metrics_keep_mean_and_undefined_sd():
    """Keep infinite means and avoid invalid arithmetic when computing dispersion."""
    table = pd.DataFrame({metric: [1., 3., 5.] for metric in METRICS})
    table["PSNR (dB)"] = [20., np.inf, 30.]
    table["SNR (dB)"] = [-np.inf, np.inf, 30.]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        summary = summarize_metrics(table).set_index("metric")
    assert np.isposinf(summary.loc["PSNR (dB)", "mean"])
    assert np.isnan(summary.loc["PSNR (dB)", "population_sd"])
    assert summary.loc["PSNR (dB)", "finite_count"] == 2
    assert np.isnan(summary.loc["SNR (dB)", "mean"])
    assert summary.loc["Dice", "mean"] == 3.

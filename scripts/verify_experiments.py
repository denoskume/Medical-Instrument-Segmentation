"""Verify that the complete-feature experiment reproduces the acquisition run."""

import argparse
from fluoroscopy.reporting.console import render_table
import json
from pathlib import Path

import numpy as np
from fluoroscopy.config import TRACING
import pandas as pd


def compare_complete_features(run_directory, experiment_directory):
    """Return per-frame probability, threshold and tracing differences for matching archives."""
    manifest = json.loads((run_directory / 'review/run_manifest.json').read_text(encoding='utf-8'))
    summary = pd.read_csv(experiment_directory / 'feature_summary.csv')
    if not summary['archive_sha256'].eq(manifest['input_sha256']).all():
        raise ValueError('The acquisition and feature experiment use different source archives.')
    with (np.load(run_directory / "arrays" / "prediction_scores.npz", allow_pickle=False) as run,
          np.load(run_directory / "arrays" / "review_arrays.npz", allow_pickle=False) as masks,
          np.load(experiment_directory / 'all_44_predictions.npz', allow_pickle=False) as experiment):
        np.testing.assert_array_equal(run['numbers'], experiment['numbers'])
        np.testing.assert_array_equal(run['numbers'], masks['numbers'])
        records = []
        for number, expected, actual, expected_mask, actual_mask in zip(
            run['numbers'], run['probabilities'], experiment['probabilities'],
            masks['predicted'], experiment['masks'], strict=True,
        ):
            records.append({
                'frame': int(number),
                'probability_differences': int(np.count_nonzero(expected != actual)),
                'max_probability_error': float(np.max(np.abs(expected - actual))),
                'threshold_pixel_differences': int(np.count_nonzero((expected > TRACING["probability_threshold"]) != (actual > TRACING["probability_threshold"]))),
                'traced_pixel_differences': int(np.count_nonzero(expected_mask != actual_mask)),
            })
    return pd.DataFrame(records)


def main():
    """Save per-frame differences and return a nonzero status on mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs'))
    parser.add_argument('--experiment', type=Path, default=Path('outputs/experiments/features'))
    args = parser.parse_args()
    try:
        differences = compare_complete_features(args.run, args.experiment)
    except (OSError, ValueError, AssertionError, KeyError) as error:
        print(f'FAIL: {error}')
        return 1
    destination = args.experiment / 'complete_feature_equivalence.csv'
    differences.to_csv(destination, index=False)
    render_table(differences, "Complete-feature equivalence", precision=10)
    passed = bool((differences.drop(columns='frame') == 0).all().all())
    print('PASS: Complete-feature probabilities and masks match exactly.' if passed else
          'FAIL: Complete-feature experiment differs from the acquisition run.')
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())

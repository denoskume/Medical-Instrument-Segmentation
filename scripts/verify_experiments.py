"""Check that all 44 features reproduce the main segmentation run.

Usage
-----
    python scripts/verify_experiments.py --run outputs --experiment outputs/experiments/features

Inputs
------
Use --run for the acquisition output root and --experiment for a completed
feature study containing all_44_predictions.npz.

Workflow
--------
Check the archive digest and ordered frame IDs before comparing
probabilities, thresholded masks and traced masks pixel by pixel. A matching
mean Dice alone could hide changed pixels.

Outputs
-------
Write complete_feature_equivalence.csv in the experiment directory. Every
difference count and maximum absolute error must be zero.
"""

import argparse
from fluoroscopy.reporting.console import render_table
import json
from pathlib import Path

import numpy as np
from fluoroscopy.config import TRACING
import pandas as pd


def compare_complete_features(run_directory, experiment_directory):
    """Measure prediction drift between the main run and the all_44 study.

    Parameters
    ----------
    run_directory : Path
        Completed run containing the review manifest and saved arrays.
    experiment_directory : Path
        Feature study containing the summary and full prediction archive.

    Returns
    -------
    DataFrame
        One row per frame with probability mismatch counts, maximum absolute error
        and changed pixels before and after tracing.

    Raises
    ------
    ValueError
        The source digests or sequence lengths differ.
    AssertionError
        Frame identifiers differ in value or order.
    """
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
    """Save per-frame differences and report exact agreement.

    Returns
    -------
    int
        Zero only for exact agreement. Invalid or different inputs return one.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None,
        epilog="Example: python scripts/verify_experiments.py --run outputs --experiment outputs/experiments/features",
    )
    parser.add_argument('--run', type=Path, default=Path('outputs'), help="Run directory containing the acquisition arrays.")
    parser.add_argument('--experiment', type=Path, default=Path('outputs/experiments/features'), help="Feature study directory containing all_44_predictions.npz.")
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

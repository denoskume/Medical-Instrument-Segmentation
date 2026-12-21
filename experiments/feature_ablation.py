"""Measure feature-family contributions with fixed temporal folds and model settings.

Problem
-------
Distinguish the effect of feature selection from changes in sampling.

Approach
--------
Train and trace each configured subset on the same acquisition.

Workflow
--------
Extract once, evaluate subsets and compare the full set with the main run.

Usage
-----
    python -m experiments.feature_ablation

Inputs
------
Select the same acquisition ZIP as the main run with --data.

Outputs
-------
The --output directory receives timing and score tables, the run log and
all_44_predictions.npz for comparison with scripts/verify_experiments.py.
"""

import argparse
from fluoroscopy.reporting.console import render_table
from contextlib import redirect_stdout
from fluoroscopy.config import DEFAULT_ARCHIVE, EXPERIMENT_SETTINGS
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from fluoroscopy.backends import use_backend
from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence, validate_acquisition
from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.learning.feature_catalog import FEATURE_GROUPS
from fluoroscopy.learning.features import build_feature_maps
from fluoroscopy.learning.model import predict_held_out_pairs
from fluoroscopy.segmentation.tracing import decode_masks


def run_feature_study(archive_path, output_dir):
    """Evaluate each feature family on the same guarded folds.

    Purpose
    -------
    Estimate how each feature family contributes to overlap.

    Experimental Design
    -------------------
    Reuse the acquisition, guarded folds, sampling seed and tracing settings
    across channel subsets. Measure classification and tracing after shared
    feature extraction. Save the full-feature predictions for exact comparison.

    Parameters
    ----------
    archive_path : pathlib.Path
        Acquisition archive with paired images and manual annotations.
    output_dir : pathlib.Path
        Destination for measurements, timings and full-feature predictions.

    Returns
    -------
    pandas.DataFrame
        Per-family summary for the acquisition. The saved full-feature maps
        allow pixelwise comparison with the main run.
    """
    frame_records, timing_records = [], []
    with use_backend("opencv"):
        frame_numbers = discover_frame_numbers(archive_path)
        frames, annotations = load_fluoroscopy_sequence(archive_path, frame_numbers)
        archive_digest = validate_acquisition(archive_path, frame_numbers, frames)
        feature_maps, ridges = build_feature_maps(frames)
        manual_masks = (~annotations).astype(np.uint8)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Reuse the same image features, sampled pixels and folds for each family.
        for family in EXPERIMENT_SETTINGS["feature_families"]:
            channel_indices = FEATURE_GROUPS[family]
            started = perf_counter()
            probabilities, _ = predict_held_out_pairs(feature_maps, annotations, ridges,
                                                       frame_numbers, feature_indices=channel_indices)
            masks = decode_masks(probabilities, frame_numbers)
            if family == "all_44":
                np.savez_compressed(output_dir / "all_44_predictions.npz", numbers=np.asarray(frame_numbers),
                                    probabilities=np.stack(probabilities), masks=masks)
            timing_records.append({"family": family, "channels": len(channel_indices),
                                   "classification_and_tracing_seconds": perf_counter() - started})
            for number, predicted, target in zip(frame_numbers, masks, manual_masks, strict=True):
                frame_records.append({"family": family, "frame": number,
                                      **measure_mask_errors(predicted, target)})
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(frame_records)
    summary = results.groupby("family", sort=False).agg(
        frames=("frame", "size"), mean_dice=("Dice", "mean"), minimum_dice=("Dice", "min"),
        mean_iou=("IoU", "mean"), mean_sad=("SAD", "mean"),
    ).reset_index().merge(pd.DataFrame(timing_records), on="family", validate="one_to_one")
    # Timing excludes feature extraction: all 44 channels are computed once and reused.
    summary["archive_sha256"] = archive_digest
    results.to_csv(output_dir / "feature_frame_metrics.csv", index=False)
    summary.to_csv(output_dir / "feature_summary.csv", index=False)

    return summary


def main():
    """Run the configured feature study and display its summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data", type=Path, default=DEFAULT_ARCHIVE, help="Paired acquisition ZIP.")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiments/features"), help="Feature study destination.")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing acquisition archive: {args.data}")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Feature-family study — training and tracing five controlled configurations")
    with (args.output / "run_log.txt").open("w", encoding="utf-8") as log, redirect_stdout(log):
        summary = run_feature_study(args.data, args.output)
    render_table(summary.drop(columns="archive_sha256"), "Feature-family ablation")


if __name__ == "__main__":
    main()

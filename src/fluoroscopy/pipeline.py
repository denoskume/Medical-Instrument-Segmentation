"""End-to-end fluoroscopic instrument segmentation.

Problem
-------
Orchestrate a repeatable acquisition study with clear boundaries between data
preparation, algorithms, evaluation and delivery.

Approach
--------
Establish a classical baseline, compute 44 pixel descriptors, train guarded
temporal folds and reconstruct continuous instrument masks.

Workflow
--------
1. Discover, validate and audit the paired acquisition.
2. Evaluate classical processing and component-span alternatives.
3. Extract appearance, position and temporal features.
4. Predict held-out pixels and decode continuous paths.
5. Measure overlap, geometry and continuity on comparable frames.
6. Persist arrays, tables, figures, masks and review provenance.
Optional console reporting and data snapshots do not change calculations.
"""
import pandas as pd
from fluoroscopy.backends import use_backend
from fluoroscopy.evaluation.analysis import dataset_inventory, write_extended_tables
from pathlib import Path
from datetime import datetime, timezone
import json
from fluoroscopy.data.storage import save_prepared_acquisition
from fluoroscopy.reporting.console import RunReporter
import numpy as np
from fluoroscopy.config import TRACING, REVIEW, PIPELINE_SETTINGS

from fluoroscopy.data.audit import inspect_acquisition
from fluoroscopy.evaluation.study import StudyReport
from fluoroscopy.data.loader import discover_frame_numbers, load_fluoroscopy_sequence, validate_acquisition
from fluoroscopy.processing.preprocessing import prepare_review_image
from fluoroscopy.evaluation.metrics import measure_mask_errors, compare_predictions, evaluate_sequence
from fluoroscopy.reporting.visualization import show_preparation, show_trial, show_paired_comparison, show_frame_comparisons, show_temporal_metrics
from fluoroscopy.segmentation.classical import run_classical_experiments
from fluoroscopy.learning.features import build_feature_maps
from fluoroscopy.learning.model import predict_held_out_pairs
from fluoroscopy.segmentation.tracing import decode_masks
from fluoroscopy.reporting.export import export_masks
from fluoroscopy.reporting.review import export_review


def run_pipeline(archive_path: Path, output_dir: Path, show: bool = False,
                 backend_name: str = PIPELINE_SETTINGS["backend"], *, reporter: RunReporter | None = None,
                 data_root: Path | None = None) -> list[dict]:
    """Process one acquisition and write the run status, scores and review artifacts.

    Parameters
    ----------
    archive_path : Path
        ZIP containing images and corresponding manual tracings.
    output_dir : Path
        Run directory for tables and generated artifacts.
    show : bool, optional
        Display figures in addition to saving them when True.
    backend_name : str
        Operator implementation for this run, reference or opencv.
    reporter : RunReporter, optional
        Progress and timing sink independent of numerical outputs.
    data_root : Path, optional
        Set to persist a snapshot of the input and normalized arrays.

    Returns
    -------
    list
        Unrounded traced-mask metrics, one record per frame including the
        reference.
    """
    status_directory = Path(output_dir) / "reports"
    status_directory.mkdir(parents=True, exist_ok=True)
    status_path = status_directory / "run_status.json"
    status = {"state": "running", "backend": backend_name,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    try:
        with use_backend(backend_name):
            results = _run_pipeline(archive_path, output_dir, show, backend_name, reporter, data_root)
    except Exception as error:
        status.update(state="failed", error=str(error))
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise
    status.update(state="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return results


def _run_pipeline(archive_path, output_dir, show, backend_name, reporter, data_root):
    """Execute the scientific stages under an already-selected backend; write each artifact to its assigned directory and return the unrounded frame metrics."""
    archive_path, output_dir = Path(archive_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for category in ("tables", "arrays", "reports", "logs", "masks", "figures"):
        (output_dir / category).mkdir(exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)

    # 01. ACQUISITION AND INTEGRITY
    if reporter:
        reporter.stage("01 / DATA INGESTION & VALIDATION")
    frame_numbers = discover_frame_numbers(archive_path)
    frames, reference_masks = load_fluoroscopy_sequence(archive_path, frame_numbers)
    print(f"Loaded {len(frames)} frames of {frames.shape[1]} × {frames.shape[2]} pixels.")
    print(f"Background reference: {frame_numbers[0]} | Subsequent frames: {len(frames) - 1}")
    # A sequence-wide display window enables visually comparable frames; it is not a training transform.
    display_window = np.percentile(frames, REVIEW["display_percentiles"])
    display_frames = np.stack([prepare_review_image(frame, display_window) for frame in frames])
    archive_digest = validate_acquisition(archive_path, frame_numbers, frames)
    show_preparation(frames, display_frames, frame_numbers, figure_dir, show)

    inspect_acquisition(archive_path, frame_numbers, frames, reference_masks).to_csv(
        output_dir / "tables" / "data_audit.csv", index=False)
    if data_root is not None:
        save_prepared_acquisition(data_root, archive_path, archive_digest, frame_numbers, frames, reference_masks, backend_name)
    if reporter:
        reporter.table(pd.DataFrame({"property": ["Source", "Frames", "Resolution", "Reference frame", "SHA-256"],
            "value": [archive_path.name, str(len(frames)), f"{frames.shape[1]} x {frames.shape[2]}", str(frame_numbers[0]), archive_digest]}), "Acquisition inventory")
        reporter.stage("02 / CLASSICAL SEGMENTATION")
    # 02. CLASSICAL EXPERIMENTS
    # Separate positive Boolean training labels from the black-foreground scoring convention.
    manual_masks = (~reference_masks).astype(np.uint8)
    trial_scores = {}
    study = StudyReport(frame_numbers, manual_masks)

    def report_trial(label, predictions):
        """Score a classical candidate on subsequent frames only and preserve its numerical transcript and error gallery."""
        measurements = [measure_mask_errors(prediction, target)
                        for prediction, target in zip(predictions[1:], manual_masks[1:], strict=True)]
        averages = {key: np.mean([row[key] for row in measurements]) for key in measurements[0]}
        trial_scores[label] = averages
        study.record_trial(label, predictions)
        print(label + (" | nine-frame means" if len(frames) == 10 else f" | {len(frames) - 1}-frame means"))
        print("   ".join(f"{key}: {averages[key]:.3f}" for key in
                         ["SAD", "MSE", "PSNR (dB)", "SNR (dB)", "Dice", "IoU"]))
        show_trial(label, predictions, display_frames, frame_numbers, reference_masks, figure_dir, show)

    classical_masks = run_classical_experiments(frames, manual_masks, report_trial, study.record_span)
    pd.DataFrame([{"trial": name, **values} for name, values in trial_scores.items()]).to_csv(output_dir / "tables" / "trial_metrics.csv", index=False)

    if reporter:
        reporter.table(pd.read_csv(output_dir / "tables" / "trial_metrics.csv")[["trial", "Dice", "IoU", "SAD", "PSNR (dB)"]], "Classical experiments", 3)
        reporter.stage("03 / FEATURE ENGINEERING")
    # 03. FEATURE ENGINEERING
    feature_maps, training_ridges = build_feature_maps(frames)
    if reporter:
        reporter.table(pd.DataFrame({"property": ["Frames", "Channels per pixel", "Feature dtype"],
            "value": [str(len(feature_maps)), str(feature_maps[0].shape[-1]), str(feature_maps[0].dtype)]}), "Feature maps")
        reporter.stage("04 / CLASSIFICATION & CONTINUOUS TRACING")
    # 04. HELD-OUT CLASSIFICATION AND PATH DECODING
    tool_scores, validation_folds = predict_held_out_pairs(feature_maps, reference_masks, training_ridges, frame_numbers)
    output_masks = decode_masks(tool_scores, frame_numbers)
    # Persist held-out scores to distinguish prediction drift from decoder drift.
    np.savez_compressed(output_dir / "arrays" / "prediction_scores.npz", numbers=np.asarray(frame_numbers),
                        probabilities=np.stack(tool_scores), threshold_masks=(np.stack(tool_scores) <= TRACING["probability_threshold"]).astype(np.uint8))

    if reporter:
        reporter.table(pd.DataFrame([{"fold": index + 1, "test frames": ", ".join(map(str, fold["test_frames"])),
            "training frames": ", ".join(map(str, fold["training_frames"]))} for index, fold in enumerate(validation_folds)]), "Guarded temporal folds")
        reporter.stage("05 / EVALUATION & EXPORT")
    # 05. EVALUATION AND DURABLE ARTIFACTS
    compare_predictions(frame_numbers, classical_masks, output_masks, manual_masks, output_dir)
    show_paired_comparison(frame_numbers, classical_masks, output_masks, manual_masks, figure_dir, show)
    for first_index in range(0, len(frames), 2):
        show_frame_comparisons(first_index, min(first_index + 2, len(frames)), display_frames,
                               output_masks, manual_masks, frame_numbers, figure_dir, show)
    frame_results = evaluate_sequence(frame_numbers, output_masks, manual_masks, output_dir)
    show_temporal_metrics(frame_numbers, frame_results, figure_dir, show)
    mask_directory = export_masks(output_dir, frame_numbers, output_masks)
    export_review(output_dir, frame_numbers, frames, display_frames, manual_masks, output_masks, frame_results,
                  mask_directory, validation_folds, display_window, archive_digest)
    dataset_inventory(frame_numbers, frames, reference_masks).to_csv(output_dir / "tables" / "dataset_manifest.csv", index=False)
    write_extended_tables(output_dir, frame_numbers, frames, manual_masks, output_masks, classical_masks, backend_name)
    study.export(output_dir, classical_masks, output_masks, tool_scores, validation_folds)
    if reporter:
        for name, title, columns in (
            ("span_analysis", "Component extent trade-off", ["span_px", "false_positive_pixels", "mean_dice", "minimum_dice"]),
            ("frame_metrics", "Per-frame performance", ["frame", "Dice", "IoU", "SAD", "PSNR (dB)"]),
            ("sequence_metrics", "Sequence statistics", None),
            ("paired_method_analysis", "Common-frame method comparison", ["method", "frames", "mean_dice", "mean_iou", "mean_cldice"])):
            table = pd.read_csv(output_dir / "tables" / f"{name}.csv")
            reporter.table(table if columns is None else table[columns], title)
    return frame_results

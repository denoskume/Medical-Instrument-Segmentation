"""Binary-mask performance evaluation.

Problem
-------
Quantify detection rather than relying on visually appealing overlays.

Approach
--------
Prioritize Dice and IoU because instrument pixels are sparse; retain SAD, MAE,
SSE, MSE and signal-to-error ratios as complementary measures.

Workflow
--------
Compute per-frame errors, compare baseline and learned predictions, then
aggregate the complete evaluated sequence using population statistics. Masks
use 0 for instrument and 1 for background. Empty/empty agreement is 1; perfect
binary masks have infinite PSNR and SNR under the adopted convention.
"""
import pandas as pd
from fluoroscopy.evaluation.analysis import summarize_metrics
import numpy as np


def measure_mask_errors(output_mask: np.ndarray, manual_mask: np.ndarray) -> dict[str, float]:
    """Calculate overlap and pixel-error metrics for a pair of binary masks.

    Parameters
    ----------
    output_mask : ndarray
        Predicted uint8 mask, 0 instrument and 1 background.
    manual_mask : ndarray
        Matching annotation under the same label convention.

    Returns
    -------
    dict
        SAD, MAE, SSE, MSE, PSNR, SNR, Dice and IoU. Dice and IoU describe the
        foreground only; perfect pixel agreement produces infinite PSNR/SNR.
    """
    # Cast before subtracting so negative differences do not wrap in unsigned arithmetic.
    pixel_difference = output_mask.astype(float) - manual_mask.astype(float)
    absolute_error = np.abs(pixel_difference)
    mean_squared_error = np.mean(pixel_difference**2)
    signal_power = np.mean(manual_mask.astype(float)**2)
    # Count instrument agreement, not the abundant background class.
    predicted_tool, annotated_tool = output_mask == 0, manual_mask == 0
    intersection = np.count_nonzero(predicted_tool & annotated_tool)
    union_count = np.count_nonzero(predicted_tool | annotated_tool)
    total_foreground_count = predicted_tool.sum() + annotated_tool.sum()
    # For binary labels, squared error equals absolute error per pixel.
    # The explicit empty-mask branches avoid undefined overlap denominators.
    return {
        "SAD": int(absolute_error.sum()), "MAE": absolute_error.mean(), "SSE": np.sum(pixel_difference**2), "MSE": mean_squared_error,
        "PSNR (dB)": -10 * np.log10(mean_squared_error) if mean_squared_error else np.inf,
        "SNR (dB)": (10 * np.log10(signal_power / mean_squared_error) if signal_power else -np.inf) if mean_squared_error else np.inf,
        "Dice": 2 * intersection / total_foreground_count if total_foreground_count else 1.0,
        "IoU": intersection / union_count if union_count else 1.0,
    }


def compare_predictions(frame_numbers, classical_masks, output_masks, manual_masks, output_dir):
    """Create paired per-frame Dice and error counts using the same manual mask for both predictions; persist the full comparison table.

    Parameters
    ----------
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    classical_masks : ndarray
        Motion-based predictions in scoring format and acquisition order.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    output_dir : Path
        Run directory for tables and generated artifacts.

    Returns
    -------
    list
        Paired Dice scores and false positive and negative pixel counts per
        frame.
    """
    comparison_rows = []
    for number, baseline, prediction, manual in zip(frame_numbers, classical_masks, output_masks, manual_masks):
        baseline_metrics = measure_mask_errors(baseline, manual)
        result = measure_mask_errors(prediction, manual)
        comparison_rows.append({"frame": number, "baseline_dice": baseline_metrics["Dice"], "new_dice": result["Dice"],
                                "baseline_fp": int(np.sum((baseline == 0) & (manual == 1))),
                                "new_fp": int(np.sum((prediction == 0) & (manual == 1))),
                                "baseline_fn": int(np.sum((baseline == 1) & (manual == 0))),
                                "new_fn": int(np.sum((prediction == 1) & (manual == 0)))})
    print("Frame   Baseline Dice   New Dice   False positives   Missed pixels")
    for row in comparison_rows:
        print(f"{row['frame']:5} {row['baseline_dice']:15.3f} {row['new_dice']:10.3f}"
              f"{row['new_fp']:18} {row['new_fn']:15}")
    pd.DataFrame(comparison_rows).to_csv(output_dir / "tables" / "frame_comparison.csv", index=False)
    return comparison_rows


def evaluate_sequence(frame_numbers, output_masks, manual_masks, output_dir):
    """Measure each predicted mask, compute the population summary and export frame and sequence tables. Return the unrounded metric dictionaries.

    Parameters
    ----------
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    output_masks : ndarray
        Predictions in acquisition order, 0 for instrument and 1 for background.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    output_dir : Path
        Run directory for tables and generated artifacts.

    Returns
    -------
    list
        Unrounded mask metrics in input order.
    """
    frame_results = [measure_mask_errors(mask, target)
                     for mask, target in zip(output_masks, manual_masks, strict=True)]
    metric_names = list(frame_results[0])
    print("Frame" + "".join(f"{name:>12}" for name in metric_names))
    for number, result in zip(frame_numbers, frame_results, strict=True):
        print(f"{number:5}" + "".join(f"{result[name]:12.4f}" for name in metric_names))

    table = pd.DataFrame([{"frame": number, **result} for number, result in zip(frame_numbers, frame_results, strict=True)])
    # Aggregate the observed sequence as a population (ddof=0), not independent patients.
    summary = summarize_metrics(table)
    print(f"{'Metric':<12}{'Mean':>14}{'Population SD':>16}")
    for row in summary.itertuples(index=False):
        print(f"{row.metric:<12}{row.mean:14.4f}{row.population_sd:16.4f}")
    table.to_csv(output_dir / "tables" / "frame_metrics.csv", index=False)
    summary[["metric", "mean", "population_sd"]].to_csv(output_dir / "tables" / "sequence_metrics.csv", index=False)
    return frame_results

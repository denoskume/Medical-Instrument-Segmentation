"""Statistical analysis and geometry reporting.

Problem
-------
Make individual image failures and aggregate performance equally visible,
without conflating numerical precision with display rounding.

Approach
--------
Use Pandas for rectangular tables, NumPy for statistics with an explicit
population standard deviation, and OpenCV for projected geometry.

Workflow
--------
Summarize metrics, construct comparison gains, analyze connected components,
and persist the lossless arrays needed for visual inspection.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

METRICS = ["SAD", "MAE", "SSE", "MSE", "PSNR (dB)", "SNR (dB)", "Dice", "IoU"]


def summarize_metrics(table: pd.DataFrame) -> pd.DataFrame:
    """Describe all frames; an infinite value makes the population SD undefined.

    Parameters
    ----------
    table : DataFrame
        Per-frame measurements for the configured metrics.

    Returns
    -------
    DataFrame
        Descriptive statistics including population standard deviation and
        finite counts.
    """
    records = []
    for metric in METRICS:
        values = table[metric].dropna().to_numpy(dtype=float)
        finite = np.isfinite(values)
        positive_infinite = np.isposinf(values).sum()
        negative_infinite = np.isneginf(values).sum()
        if not len(values) or (positive_infinite and negative_infinite):
            mean = np.nan
        elif positive_infinite:
            mean = np.inf
        elif negative_infinite:
            mean = -np.inf
        else:
            mean = np.mean(values)
        # Keep infinite PSNR/SNR visible; do not silently exclude perfect masks.
        # A median halfway between opposite infinities is undefined as well.
        ordered = np.sort(values)
        middle = ordered[(len(ordered) - 1) // 2:len(ordered) // 2 + 1]
        if not len(middle) or (np.isneginf(middle[0]) and np.isposinf(middle[-1])):
            median = np.nan
        else:
            median = np.mean(middle)
        records.append({
            "metric": metric, "mean": mean,
            "population_sd": np.std(values, ddof=0) if len(values) and finite.all() else np.nan,
            "median": median,
            "min": np.min(values) if len(values) else np.nan,
            "max": np.max(values) if len(values) else np.nan,
            "finite_count": int(finite.sum()),
            "positive_infinite_count": int(positive_infinite),
            "negative_infinite_count": int(negative_infinite),
            "missing_count": int(len(table) - len(values)),
        })
    return pd.DataFrame(records)


def dataset_inventory(frame_numbers, frames, instrument_masks):
    """Return a typed frame inventory with dimensions, intensity range and annotation coverage.

    Parameters
    ----------
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.
    instrument_masks : ndarray
        Boolean annotations aligned with the acquired images.

    Returns
    -------
    DataFrame
        Frame dimensions, intensity and instrument coverage by ID.
    """
    records = []
    for number, frame, mask in zip(frame_numbers, frames, instrument_masks, strict=True):
        records.append({
            "frame": number,
            "height": frame.shape[0],
            "width": frame.shape[1],
            "dtype": str(frame.dtype),
            "channels": 1,
            "annotation_pixels": int(mask.sum()),
            "min_intensity": frame.min(),
            "max_intensity": frame.max(),
            "status": "valid",
        })
    return pd.DataFrame(records)


def geometry(mask: np.ndarray) -> dict:
    """Measure connected regions and projected bounding geometry using OpenCV. Perimeter and coordinates are in pixels, not millimeters.

    Parameters
    ----------
    mask : ndarray
        Two-dimensional binary array with 0 for instrument and 1 for background.

    Returns
    -------
    dict
        Geometry of the zero-valued foreground in image coordinates.
    """
    foreground = (mask == 0).astype(np.uint8)
    label_count, _ = cv2.connectedComponents(foreground, connectivity=8)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, width, height = cv2.boundingRect(foreground)
    return {
        "components": label_count - 1,
        "foreground_pixels": int(foreground.sum()),
        "bbox_x": x,
        "bbox_y": y,
        "bbox_width": width,
        "bbox_height": height,
        "external_perimeter_px": sum(cv2.arcLength(contour, True) for contour in contours),
    }


def error_overlay(image: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Create an RGB diagnostic image: green agreement, orange false positives, blue missed foreground. The input image and masks remain unchanged.

    Parameters
    ----------
    image : ndarray
        Two-dimensional input plane in row, column order.
    target : ndarray
        Manual mask encoded with 0 for instrument and 1 for background.
    prediction : ndarray
        Prediction aligned with the target and using the same encoding.

    Returns
    -------
    ndarray
        RGB uint8 image highlighting agreement and segmentation errors.
    """
    intensity = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
    overlay = cv2.cvtColor(intensity, cv2.COLOR_GRAY2RGB)
    annotated_pixels = target == 0
    predicted_pixels = prediction == 0
    overlay[annotated_pixels & predicted_pixels] = (76, 255, 76)
    overlay[~annotated_pixels & predicted_pixels] = (255, 140, 26)
    overlay[annotated_pixels & ~predicted_pixels] = (26, 191, 255)
    return overlay


def write_extended_tables(output_dir, frame_numbers, frames, manual_masks,
                          predicted_masks, baseline_masks, backend_name):
    """Produce descriptive statistics, per-frame gains, projected geometry and lossless review arrays from the completed numerical run.

    Parameters
    ----------
    output_dir : Path
        Run directory for tables and generated artifacts.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.
    manual_masks : ndarray
        Reference masks in scoring format, 0 for instrument and 1 for
        background.
    predicted_masks : ndarray
        Aligned predictions with 0 marking instrument pixels.
    baseline_masks : ndarray
        Classical predictions with 0 marking instrument pixels.
    backend_name : str
        Operator implementation for this run, reference or opencv.
    """
    output_dir = Path(output_dir)
    frame_metrics = pd.read_csv(output_dir / "tables" / "frame_metrics.csv")
    summarize_metrics(frame_metrics).to_csv(output_dir / "tables" / "descriptive_statistics.csv", index=False)

    comparison = pd.read_csv(output_dir / "tables" / "frame_comparison.csv")
    comparison["dice_gain"] = comparison["new_dice"] - comparison["baseline_dice"]
    comparison.to_csv(output_dir / "tables" / "comparative_analysis.csv", index=False)

    geometry_records = [
        {"frame": number, **geometry(mask)}
        for number, mask in zip(frame_numbers, predicted_masks, strict=True)
    ]
    pd.DataFrame(geometry_records).to_csv(output_dir / "tables" / "geometry.csv", index=False)

    metadata = {"backend": backend_name, "feature_count": 44, "mask_foreground": 0}
    (output_dir / "reports" / "backend.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Preserve the numerical arrays for visual review without lossy image conversion.
    np.savez_compressed(
        output_dir / "arrays" / "review_arrays.npz", numbers=np.asarray(frame_numbers),
        frames=frames, manual=manual_masks, predicted=predicted_masks, baseline=baseline_masks,
    )

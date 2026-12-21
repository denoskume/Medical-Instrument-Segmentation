"""Acquisition quality audit.

Problem
-------
Image errors or repeated frames can distort both supervised learning and the
interpretation of segmentation scores.

Approach
--------
Inspect decoded pixel hashes, annotation geometry, intensity quantiles and
foreground coverage. Duplicate flags are evidence to review, not an automatic
deletion rule for temporally correlated frames.

Workflow
--------
Calculate per-frame diagnostics and return one Pandas row per ID.
"""
import hashlib
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fluoroscopy.data.loader import read_grayscale_image


def inspect_acquisition(archive_path, frame_numbers, frames, reference_masks):
    """Return one row per frame with source-tracing statistics, intensity quantiles and duplicate flags. Expanded masks are counted separately from the raw tracings.

    Parameters
    ----------
    archive_path : Path
        ZIP containing images and corresponding manual tracings.
    frame_numbers : sequence
        Acquisition IDs in the same order as the images.
    frames : ndarray
        Normalized grayscale stack (frames, height, width) in time order.
    reference_masks : ndarray
        Manual annotations with True for instrument pixels.

    Returns
    -------
    DataFrame
        Annotation counts, hashes and duplicate flags per frame.
    """
    records = []
    with ZipFile(archive_path) as archive:
        for number, image, target in zip(frame_numbers, frames, reference_masks, strict=True):
            raw_guidewire = read_grayscale_image(archive, f"{number}_GuideWire.tiff") < 128
            raw_catheter = read_grayscale_image(archive, f"{number}_MicroCath.tiff") < 128
            raw_mask = raw_guidewire | raw_catheter
            records.append({
                "frame": number, "height": image.shape[0], "width": image.shape[1],
                "image_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
                "annotation_sha256": hashlib.sha256(np.ascontiguousarray(raw_mask).tobytes()).hexdigest(),
                "guidewire_pixels": int(raw_guidewire.sum()), "microcatheter_pixels": int(raw_catheter.sum()),
                "overlapping_annotation_pixels": int((raw_guidewire & raw_catheter).sum()),
                "raw_instrument_pixels": int(raw_mask.sum()), "tolerant_instrument_pixels": int(target.sum()),
                "foreground_fraction": float(target.mean()), "empty_annotation": not raw_mask.any(),
                "intensity_mean": image.mean(), "intensity_std": image.std(),
                "intensity_p01": np.percentile(image, 1), "intensity_p99": np.percentile(image, 99),
                "saturated_fraction": np.mean((image == 0) | (image == 1)),
            })
    audit = pd.DataFrame(records)
    # Identical images across temporal folds can undermine a held-out evaluation.
    audit["duplicate_image"] = audit.image_sha256.duplicated(keep=False)
    audit["duplicate_annotation"] = audit.annotation_sha256.duplicated(keep=False)
    return audit

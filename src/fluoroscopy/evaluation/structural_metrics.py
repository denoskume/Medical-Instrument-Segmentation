"""Geometry and continuity metrics for narrow instruments.

Problem
-------
A high overlap score can hide a discontinuous or spatially shifted centerline.
Evaluate foreground recall, topology and boundary distances.

Approach
--------
Skeletonize both masks, measure symmetric centerline agreement, compute
nearest-boundary distances and count eight-connected components.

Workflow
--------
Validate encoding, identify foreground and boundaries, derive clDice,
coverage, HD95, ASSD and error counts. Empty-mask distances are undefined and
remain NaN. No physical calibration is assumed.
"""

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize


def measure_structure(prediction: np.ndarray, annotation: np.ndarray) -> dict:
    """Evaluate topology, detection and boundary accuracy of two encoded masks.

    Parameters
    ----------
    prediction, annotation : ndarray
        Matching two-dimensional masks containing only 0 (instrument) and 1.

    Returns
    -------
    dict
        Precision, recall, clDice, centerline coverage, boundary distances in
        pixels, component counts and foreground error counts. When a foreground
        is absent, HD95 and ASSD are undefined rather than zero.

    Raises
    ------
    ValueError
        The masks differ in shape, are not two-dimensional or contain nonbinary
        values.
    """
    if prediction.shape != annotation.shape or prediction.ndim != 2:
        raise ValueError("Masks must have matching two-dimensional shapes.")
    if not np.isin(prediction, [0, 1]).all() or not np.isin(annotation, [0, 1]).all():
        raise ValueError("Masks must contain only 0 and 1.")
    predicted, reference = prediction == 0, annotation == 0
    true_positive = int(np.count_nonzero(predicted & reference))
    predicted_count, reference_count = int(predicted.sum()), int(reference.sum())
    # Skeletonization focuses the topology measure on the instrument trajectory.
    predicted_centerline, reference_centerline = skeletonize(predicted), skeletonize(reference)
    # Empty masks provide no boundary correspondence; retain NaN instead of inventing a distance.
    if predicted_count and reference_count:
        # Erode once to isolate boundary pixels, then measure distances in both directions.
        predicted_boundary = predicted & ~binary_erosion(predicted, border_value=0)
        reference_boundary = reference & ~binary_erosion(reference, border_value=0)
        predicted_to_reference = distance_transform_edt(~reference_boundary)[predicted_boundary]
        reference_to_predicted = distance_transform_edt(~predicted_boundary)[reference_boundary]
        # The 95th percentile reduces the influence of a single boundary outlier.
        # ASSD weights individual boundary pixels in both directions equally.
        hd95 = max(np.percentile(predicted_to_reference, 95), np.percentile(reference_to_predicted, 95))
        assd = (predicted_to_reference.sum() + reference_to_predicted.sum()) / (len(predicted_to_reference) + len(reference_to_predicted))
    else:
        hd95 = assd = np.nan
    # clDice combines predicted-centerline containment and reference-centerline coverage.
    topology_precision = np.count_nonzero(predicted_centerline & reference) / predicted_centerline.sum() if predicted_count else float(not reference_count)
    topology_recall = np.count_nonzero(reference_centerline & predicted) / reference_centerline.sum() if reference_count else float(not predicted_count)
    topology_sum = topology_precision + topology_recall
    return {
        "precision": true_positive / predicted_count if predicted_count else float(not reference_count),
        "recall": true_positive / reference_count if reference_count else float(not predicted_count),
        "clDice": 2 * topology_precision * topology_recall / topology_sum if topology_sum else 0.0,
        "centerline_coverage": topology_recall,
        "HD95_px": hd95, "ASSD_px": assd,
        "predicted_components": cv2.connectedComponents(predicted.astype(np.uint8), connectivity=8)[0] - 1,
        "reference_components": cv2.connectedComponents(reference.astype(np.uint8), connectivity=8)[0] - 1,
        "false_positive_pixels": predicted_count - true_positive,
        "false_negative_pixels": reference_count - true_positive,
        "empty_prediction": not predicted_count, "empty_reference": not reference_count,
    }

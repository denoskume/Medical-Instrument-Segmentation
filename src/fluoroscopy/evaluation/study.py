"""Controlled acquisition experiments and paired evaluation.

Problem
-------
Compare methods on the same images and document every experimental choice with
inspectable per-frame evidence.

Approach
--------
Record classical stages, span candidates, fixed-threshold model predictions
and traced masks using the same annotations. Exclude the reference frame from
comparisons involving motion subtraction.

Workflow
--------
Collect frame observations, aggregate by method/parameter, export validation
roles and feature names. Undefined distances remain missing.
"""

import numpy as np
from fluoroscopy.config import TRACING
import pandas as pd

from fluoroscopy.evaluation.metrics import measure_mask_errors
from fluoroscopy.learning.feature_catalog import FEATURE_NAMES, FEATURE_GROUPS
from fluoroscopy.evaluation.structural_metrics import measure_structure


class StudyReport:
    """Use the same reference masks and frame IDs for every comparison."""

    def __init__(self, frame_numbers, manual_masks):
        """Bind ordered frame IDs to reference masks and start empty trial and span records."""
        self.frame_numbers = tuple(frame_numbers)
        self.manual_masks = manual_masks
        self.trial_records = []
        self.span_records = []

    def record_trial(self, method, predictions):
        """Store a measurement for each supported motion-comparison frame under the given method label.

        Parameters
        ----------
        method : str
            Trial label used to group measurements across frames.
        predictions : sequence
            Trial masks aligned with frame IDs, 0 for instrument.
        """
        # The background image is not a valid motion-detection test frame.
        for number, predicted, target in zip(self.frame_numbers[1:], predictions[1:],
                                             self.manual_masks[1:], strict=True):
            self.trial_records.append({"method": method, "frame": number,
                                       **measure_mask_errors(predicted, target)})

    def record_span(self, span, predictions):
        """Store frame-level overlap and error counts for one component extent; aggregate only after all settings have run.

        Parameters
        ----------
        span : int
            Minimum bounding extent under test in pixels.
        predictions : sequence
            Trial masks aligned with frame IDs, 0 for instrument.
        """
        for number, predicted, target in zip(self.frame_numbers[1:], predictions[1:],
                                             self.manual_masks[1:], strict=True):
            foreground, reference = predicted == 0, target == 0
            self.span_records.append({
                "span_px": span, "frame": number,
                "false_positive_pixels": int((foreground & ~reference).sum()),
                "true_positive_pixels": int((foreground & reference).sum()),
                "false_negative_pixels": int((~foreground & reference).sum()),
                "Dice": measure_mask_errors(predicted, target)["Dice"],
            })

    def export(self, output_dir, classical_masks, traced_masks, probabilities, folds):
        """Write controlled trial, span, topology, paired-method, fold and feature tables. All methods use the same scoring annotations.

        Parameters
        ----------
        output_dir : Path
            Run directory for tables and generated artifacts.
        classical_masks : ndarray
            Motion-based predictions in scoring format and acquisition order.
        traced_masks : ndarray
            Encoded masks reconstructed from held-out probabilities.
        probabilities : sequence
            Per-frame instrument probabilities before tracing.
        folds : list
            Training and test frame IDs for each guarded split.
        """
        (output_dir / "tables").mkdir(parents=True, exist_ok=True)
        trials = pd.DataFrame(self.trial_records)
        trials.to_csv(output_dir / "tables" / "trial_frame_metrics.csv", index=False)
        trial_summary = trials.groupby("method", sort=False).agg(
            frames=("frame", "size"), mean_dice=("Dice", "mean"),
            minimum_dice=("Dice", "min"), mean_iou=("IoU", "mean"),
            mean_sad=("SAD", "mean"),
        ).reset_index()
        trial_summary.to_csv(output_dir / "tables" / "trial_analysis.csv", index=False)

        spans = pd.DataFrame(self.span_records)
        spans.to_csv(output_dir / "tables" / "span_frame_metrics.csv", index=False)
        span_summary = spans.groupby("span_px").agg(
            false_positive_pixels=("false_positive_pixels", "sum"),
            true_positive_pixels=("true_positive_pixels", "sum"),
            false_negative_pixels=("false_negative_pixels", "sum"),
            mean_dice=("Dice", "mean"), minimum_dice=("Dice", "min"),
        ).reset_index()
        span_summary.to_csv(output_dir / "tables" / "span_analysis.csv", index=False)

        # Threshold the very same held-out probabilities to isolate the effect of tracing.
        # A fixed 0.5 comparator is descriptive, not an optimized alternative model.
        threshold_masks = np.stack([(scores <= TRACING["probability_threshold"]).astype(np.uint8) for scores in probabilities])
        methods = {"Classical": classical_masks, f"Extra Trees threshold {TRACING['probability_threshold']:g}": threshold_masks,
                   "Extra Trees + tracing": traced_masks}
        records = []
        for method, predictions in methods.items():
            for number, predicted, target in zip(self.frame_numbers, predictions,
                                                  self.manual_masks, strict=True):
                records.append({"method": method, "frame": number,
                                **measure_mask_errors(predicted, target),
                                **measure_structure(predicted, target)})
        structural = pd.DataFrame(records)
        structural.to_csv(output_dir / "tables" / "structural_metrics.csv", index=False)

        # Restrict the comparison to frames supported by all three methods.
        comparable = structural[structural.frame != self.frame_numbers[0]]
        summary = comparable.groupby("method", sort=False).agg(
            frames=("frame", "size"), mean_dice=("Dice", "mean"),
            minimum_dice=("Dice", "min"), mean_iou=("IoU", "mean"),
            mean_precision=("precision", "mean"), mean_recall=("recall", "mean"),
            mean_cldice=("clDice", "mean"), mean_hd95_px=("HD95_px", "mean"),
            mean_assd_px=("ASSD_px", "mean"), valid_distances=("HD95_px", "count"),
            empty_predictions=("empty_prediction", "sum"),
        ).reset_index()
        summary.to_csv(output_dir / "tables" / "paired_method_analysis.csv", index=False)
        fold_records = []
        for index, fold in enumerate(folds, start=1):
            for number in self.frame_numbers:
                if number in fold["test_frames"]:
                    role = "test"
                elif number in fold["training_frames"]:
                    role = "train"
                else:
                    role = "temporal_guard"
                fold_records.append({"fold": index, "frame": number, "role": role})
        pd.DataFrame(fold_records).to_csv(output_dir / "tables" / "validation_folds.csv", index=False)
        pd.DataFrame([{"channel": index, "feature": name,
                       "uses_temporal_background": index not in FEATURE_GROUPS["appearance_coordinates"]}
                      for index, name in enumerate(FEATURE_NAMES)]).to_csv(
                          output_dir / "tables" / "feature_catalog.csv", index=False)

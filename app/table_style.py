"""Readable table titles and concise notes for the scientific workspace."""

TABLE_TITLES = {
    "dataset_manifest": "Acquisition Inventory",
    "data_audit": "Image and Annotation Quality Audit",
    "processing_trials": "Classical Processing Results",
    "component_span": "Component Span Evaluation",
    "segmentation_comparison": "Frame-by-Frame Method Comparison",
    "segmentation_frame_metrics": "Selected Frame Metrics",
    "frame_metrics": "Frame-Level Segmentation Metrics",
    "sequence_metrics": "Sequence-Level Performance Summary",
    "descriptive_statistics": "Metric Distribution Summary",
    "comparative_analysis": "Frame-by-Frame Method Comparison",
    "trial_metrics": "Classical Processing Results",
    "geometry": "Predicted Mask Geometry",
    "structural_metrics": "Structural and Boundary Metrics",
    "trial_analysis": "Processing Trial Summary",
    "span_analysis": "Component Span Evaluation",
    "paired_method_analysis": "Paired Method Evaluation",
    "validation_folds": "Temporal Validation Folds",
    "feature_catalog": "Pixel-Level Feature Catalog",
    "feature_summary": "Feature Ablation Results",
    "trial_frame_metrics": "Processing Results by Frame",
    "span_frame_metrics": "Component Span Results by Frame",
    "operator_benchmark": "Operator Timing and Numerical Equivalence",
}


def table_title(name):
    return TABLE_TITLES.get(name, name.replace("_", " ").title())


def table_note(table, name):
    """Provide complementary interpretation only where the columns support it."""
    if table.empty:
        return None
    if name == "operator_benchmark" and {"exact_match", "max_abs_error"} <= set(table.columns):
        exact = int(table["exact_match"].eq(True).sum())
        maximum = table["max_abs_error"].max()
        return (f"{exact}/{len(table)} operators produced exactly matching outputs; "
                f"the maximum absolute difference is {maximum:.4g}. "
                "Fixed threshold uses NumPy in both backends.")
    if name == "dataset_manifest" and "status" in table:
        valid = int(table["status"].eq("valid").sum())
        return f"{valid}/{len(table)} acquisition records are marked valid."
    if name == "data_audit" and {"duplicate_image", "empty_annotation"} <= set(table.columns):
        duplicates = int(table["duplicate_image"].eq(True).sum())
        empty = int(table["empty_annotation"].eq(True).sum())
        return f"The audit flags {duplicates} duplicate image records and {empty} empty annotations."
    if name in {"processing_trials", "trial_metrics"} and {"Dice", "IoU"} <= set(table.columns):
        valid = table.dropna(subset=["IoU"])
        if not valid.empty:
            method = "method" if "method" in valid else "trial"
            if method in valid:
                row = valid.loc[valid["IoU"].idxmax()]
                return f"{row[method]} has the highest mean IoU ({row['IoU']:.2%}) among these trials."
    if name in {"component_span", "span_analysis"} and {"span_px", "false_positive_pixels"} <= set(table.columns):
        base = table.loc[table["span_px"] == 0, "false_positive_pixels"]
        chosen = table.loc[table["span_px"] == 22, "false_positive_pixels"]
        if not base.empty and not chosen.empty and base.iloc[0] > 0:
            reduction = 1 - chosen.iloc[0] / base.iloc[0]
            return f"The 22 px setting reduces false-positive pixels by {reduction:.1%} relative to no span filtering."
    if name == "paired_method_analysis":
        return "Boundary distances exclude empty-mask cases; valid-distance counts show the evaluated sample size."
    if name == "validation_folds":
        return "Test frames and their immediate temporal neighbors are excluded from supervised training in each fold."
    if name == "structural_metrics":
        return "HD95 and ASSD are boundary distances in pixels; undefined distances are left missing."
    if name == "feature_catalog":
        return "The temporal-background flag identifies features using the retrospective image-only background."
    if name == "feature_summary" and {"family", "mean_dice"} <= set(table.columns):
        valid = table.dropna(subset=["mean_dice"])
        if not valid.empty:
            row = valid.loc[valid["mean_dice"].idxmax()]
            return f"The {row['family']} configuration has the highest recorded mean Dice ({row['mean_dice']:.2%})."
    if name in {"frame_metrics", "segmentation_frame_metrics", "sequence_metrics"}:
        return "Dice and IoU measure foreground overlap with the dilated reference mask; PSNR is a supplementary pixel-error measure."
    if name == "geometry":
        return "Bounding-box dimensions and perimeter are reported in pixels, not calibrated physical units."
    return None

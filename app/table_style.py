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
    """Resolve an exported table key to a readable dashboard heading.

    Parameters
    ----------
    name : str
        Table identifier used for labels and downloads.

    Returns
    -------
    str
        Readable title for the specified table.
    """
    return TABLE_TITLES.get(name, name.replace("_", " ").title())


def table_note(table, name):
    """Provide complementary interpretation only where the columns support it.

    Parameters
    ----------
    table : DataFrame
        Scientific results to display.
    name : str
        Table identifier used for labels and downloads.

    Returns
    -------
    str or None
        Interpretation when supported by the available columns.
    """
    if table.empty:
        return None
    if name == "operator_benchmark" and {"exact_match", "max_abs_error"} <= set(table.columns):
        exact = int(table["exact_match"].eq(True).sum())
        maximum = table["max_abs_error"].max()
        return (f"{exact} of the {len(table)} tested operations give identical output with both implementations. "
                f"The largest difference between corresponding output values is {maximum:.4g}. "
                "Fixed threshold uses NumPy in both backends.")
    if name == "dataset_manifest" and "status" in table:
        valid = int(table["status"].eq("valid").sum())
        return f"{valid} of the {len(table)} images passed the dataset validity checks."
    if name == "data_audit" and {"duplicate_image", "empty_annotation"} <= set(table.columns):
        duplicates = int(table["duplicate_image"].eq(True).sum())
        empty = int(table["empty_annotation"].eq(True).sum())
        return f"Among the {len(table)} checked images, {duplicates} are flagged as duplicates and {empty} have no annotated instrument pixels."
    if name in {"processing_trials", "trial_metrics"} and {"Dice", "IoU"} <= set(table.columns):
        valid = table.dropna(subset=["IoU"])
        if not valid.empty:
            method = "method" if "method" in valid else "trial"
            if method in valid:
                row = valid.loc[valid["IoU"].idxmax()]
                return f"{row[method]} has the highest mean IoU ({row['IoU']:.2%}). IoU measures the shared area of the detected and reference masks relative to their combined area."
    if name in {"component_span", "span_analysis"} and {"span_px", "false_positive_pixels"} <= set(table.columns):
        base = table.loc[table["span_px"] == 0, "false_positive_pixels"]
        chosen = table.loc[table["span_px"] == 22, "false_positive_pixels"]
        if not base.empty and not chosen.empty and base.iloc[0] > 0:
            reduction = 1 - chosen.iloc[0] / base.iloc[0]
            return (f"With the 22 px setting, the number of background pixels wrongly identified as instrument "
                    f"decreases from {int(base.iloc[0]):,} to {int(chosen.iloc[0]):,}, a reduction of {reduction:.1%}.")
    if name == "paired_method_analysis":
        return "Boundary distances measure how far the detected instrument is from the reference, in pixels. Empty masks are excluded; valid-distance counts indicate how many frames were measured."
    if name == "validation_folds":
        return "For each fold, the test images and their immediate neighbors are not used to train the classifier. This reduces overlap between training and test data."
    if name == "structural_metrics":
        return "HD95 and ASSD measure distances between the detected and reference mask boundaries in pixels. Smaller distances mean closer boundaries; missing values indicate undefined distances."
    if name == "feature_catalog":
        return "The temporal-background flag shows which features use a background estimated from the recorded image sequence, without annotations."
    if name == "feature_summary" and {"family", "mean_dice"} <= set(table.columns):
        valid = table.dropna(subset=["mean_dice"])
        if not valid.empty:
            row = valid.loc[valid["mean_dice"].idxmax()]
            return f"The {row['family']} configuration has the highest recorded mean Dice ({row['mean_dice']:.2%})."
    if name in {"frame_metrics", "segmentation_frame_metrics", "sequence_metrics"}:
        return "Dice and IoU indicate how closely the detected instrument overlaps the expanded reference mask. Higher scores indicate closer agreement."
    if name == "geometry":
        return "The bounding box describes the region enclosing the detected instrument. Dimensions and perimeter are measured in pixels, not millimeters."
    return None

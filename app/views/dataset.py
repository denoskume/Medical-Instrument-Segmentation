"""Dataset: prototype layout backed by the recorded acquisition."""
import numpy as np
import streamlit as st
from app.components import display_table
from app.observations import dataset_observation
from app.ui import cards, facts, frames_grid, frame_selector, panel_title, note, compact_table


def render(arrays, tables):
    """Display the selected acquisition frame, annotation and available audit
    records.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.
    """
    manifest = tables.get("dataset_manifest")
    audit = tables.get("data_audit")
    if arrays is None:
        st.info("Processed acquisition unavailable.")
        if manifest is not None:
            display_table(manifest, "dataset_manifest")
        return
    i, number, numbers = frame_selector(arrays, "mis2_dataset_frame", 201)
    image, target = arrays["frames"][i], arrays["manual"][i]
    height, width = image.shape[:2]
    cards([("Frames", str(len(numbers)), "One acquisition"),
           ("Resolution", f"{width} × {height}", "Pixels per frame"),
           ("Annotated frames", str(len(arrays["manual"])), "Paired reference masks"),
           ("Instruments", "2", "Guidewire & microcatheter")])
    left, right = st.columns([2.1, 1], gap="small")
    with left, st.container(border=True, key="mis2_dataset_images"):
        panel_title("Acquisition and annotation", f"Frame {number}")
        frames_grid([("Original image", image), ("Reference mask", 1 - target)], number)
        note(dataset_observation(target))
        st.caption("Binary reference: two manual tracings combined into one foreground class and dilated by a 2-pixel radius.")
    with right:
        with st.container(border=True, key="mis2_dataset_selected"):
            panel_title("Selected frame")
            row = manifest.loc[manifest["frame"] == number] if manifest is not None else None
            status = str(row.iloc[0]["status"]).capitalize() if row is not None and not row.empty else "Not recorded"
            facts([("Frame", number), ("Dimensions", f"{width} × {height}"), ("Channels", 1 if image.ndim == 2 else image.shape[-1]),
                   ("Annotation pixels", f"{np.count_nonzero(target == 0):,}"), ("Status", status)])
        with st.container(border=True, key="mis2_dataset_quality"):
            panel_title("Dataset quality")
            def count(column):
                """Count true audit flags, preserving the distinction between zero and missing data."""
                return int(audit[column].astype(str).str.lower().eq("true").sum()) if audit is not None and column in audit else "N/A"
            facts([("Duplicate images", count("duplicate_image")), ("Duplicate annotations", count("duplicate_annotation")), ("Empty annotations", count("empty_annotation"))])
            note(f"Recorded audit across {len(numbers)} frames.")
    if manifest is not None:
        with st.container(border=True, key="mis2_dataset_inventory"):
            panel_title("Dataset inventory")
            display_table(manifest, "dataset_manifest", show_title=False)
    if audit is not None:
        with st.expander("Detailed data audit"):
            compact_table(audit, "data_audit", [c for c in audit.columns if not c.endswith("_sha256")])

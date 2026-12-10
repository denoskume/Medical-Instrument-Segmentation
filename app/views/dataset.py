"""Explore acquisition frames and paired annotations."""

import streamlit as st

from app.components import display_table, pick_frame


def render(arrays, tables):
    """Show acquisition inventory and paired annotations; omit image panels when only recorded statistics are available."""
    st.header("Dataset Explorer")
    if arrays is None:
        st.write("One acquisition: frames 201 to 291 at ten-frame index intervals, each 512 × 512 pixels. "
                 "Each frame has paired guidewire and microcatheter TIFF annotations.")
        st.info("The medical images are available only in the permitted local archive. Run `python scripts/run_pipeline.py` to view and audit them.")
        return
    frame_index, frame_number = pick_frame(arrays, "dataset_frame")
    image_column, annotation_column = st.columns(2)
    image_column.image(arrays["frames"][frame_index], caption=f"Frame {frame_number}", clamp=True, width=320)
    annotation_column.image((1 - arrays["manual"][frame_index]).astype(float), caption="Annotation (white foreground)", clamp=True, width=320)
    if "dataset_manifest" in tables:
        display_table(tables["dataset_manifest"], "dataset_manifest")

    if "data_audit" in tables:
        display_table(tables["data_audit"], "data_audit")

"""Explore acquisition frames and paired annotations."""

import streamlit as st

from app.components import display_table, pick_frame
from app.observations import observation, dataset_observation


def render(arrays, tables):
    """Show acquisition inventory and paired annotations; omit image panels when only recorded statistics are available."""
    if arrays is None:
        st.info("Processed acquisition unavailable.")
        return
    with st.container(key="mis_dataset_header", gap="small"):
        frame_index, frame_number = pick_frame(arrays, "dataset_frame", default=201, compact=True)
    image_column, annotation_column = st.columns(2)
    image_column.image(arrays["frames"][frame_index], caption=f"Frame {frame_number}", clamp=True, width=320)
    annotation_column.image((1 - arrays["manual"][frame_index]).astype(float), caption="Annotation (white foreground)", clamp=True, width=320)
    observation(dataset_observation(arrays["manual"][frame_index]))
    if "dataset_manifest" in tables:
        display_table(tables["dataset_manifest"], "dataset_manifest")

    if "data_audit" in tables:
        display_table(tables["data_audit"], "data_audit")

"""Shared controls for inspecting a completed segmentation run."""

from pathlib import Path

import numpy as np
import streamlit as st

from fluoroscopy.reporting.tables import load_tables

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def read_run(path, modified_at):
    """Read lossless arrays and associated tables once per completed run. The file timestamps participate in cache invalidation."""
    # The modification timestamp invalidates the cache after a new local run.
    root = Path(path)
    with np.load(root / "arrays" / "review_arrays.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return arrays, load_tables(root)


def display_table(table, name):
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "Download CSV", table.to_csv(index=False).encode(), f"{name}.csv",
        mime="text/csv", key=f"download_{name}",
    )


def pick_frame(arrays, key):
    frame_numbers = arrays["numbers"].tolist()
    selected_frame = st.selectbox("Frame", frame_numbers, key=key)
    return frame_numbers.index(selected_frame), selected_frame

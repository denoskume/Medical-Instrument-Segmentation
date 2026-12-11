"""Shared controls for inspecting a completed segmentation run."""

from pathlib import Path
from html import escape

import numpy as np
import streamlit as st

from fluoroscopy.reporting.tables import load_tables
from app.table_style import table_title, table_note

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def read_run(path, modified_at):
    """Read lossless arrays and associated tables once per completed run. The file timestamps participate in cache invalidation."""
    # The modification timestamp invalidates the cache after a new local run.
    root = Path(path)
    with np.load(root / "arrays" / "review_arrays.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    return arrays, load_tables(root)


METHOD_LABELS = {
    "Classical": "Classical Approach",
    "Extra Trees + tracing": "ML-based Approach",
    "Extra Trees threshold 0.5": "ML-based Approach (threshold only)",
}


def display_methods(table):
    """Use public method names without modifying persisted results."""
    if "method" not in table.columns:
        return table
    return table.assign(method=table["method"].replace(METHOD_LABELS))


def display_table(table, name, *, show_title=True):
    """A titled table block with an optional, non-redundant interpretation."""
    with st.container(key=f"mis_table_{name}", gap="small"):
        if show_title:
            st.html(f'<h3 class="mis-table-title">{escape(table_title(name))}</h3>')
        st.dataframe(display_methods(table), width="stretch", hide_index=True)
        note = table_note(table, name)
        if note:
            st.html(f'<p class="mis-table-note">{escape(note)}</p>')
        st.download_button(
            "Download CSV", table.to_csv(index=False).encode(), f"{name}.csv",
            mime="text/csv", key=f"download_{name}",
        )


def kpi_value_class(label, value):
    """Use semantic colors only for gains, never for absolute scores."""
    if label.casefold() not in {"improvement", "dice gain"}:
        return ""
    try:
        gain = float(str(value).split()[0])
    except (ValueError, IndexError):
        return ""
    if gain > 0:
        return " mis-gain-positive"
    if gain < 0:
        return " mis-gain-negative"
    return ""

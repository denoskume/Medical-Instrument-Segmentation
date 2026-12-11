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
            prefix = "" if st.session_state.get("mis2_plain_observations", False) else "<strong>Observation:</strong> "
            st.html(f'<p class="mis-table-note">{prefix}{escape(note)}</p>')
        st.download_button(
            "Download CSV", table.to_csv(index=False).encode(), f"{name}.csv",
            mime="text/csv", key=f"download_{name}",
        )


def pick_frame(arrays, key, default=None, compact=False):
    frame_numbers = arrays["numbers"].tolist()
    if key not in st.session_state:
        preferred = st.session_state.get("mis_frame", default)
        st.session_state[key] = preferred if preferred in frame_numbers else frame_numbers[0]
    if st.session_state[key] not in frame_numbers:
        st.session_state[key] = frame_numbers[0]
    selected_frame = st.selectbox("Frame", frame_numbers, key=key,
                                  format_func=lambda n: f"Frame {n}" if compact else str(n),
                                  label_visibility="collapsed" if compact else "visible")
    st.session_state["mis_frame"] = selected_frame
    return frame_numbers.index(selected_frame), selected_frame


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


def kpi_cards(items, columns=4):
    """Render measured values as compact, equally sized cards."""
    cards = []
    for label, value in items:
        cards.append(f'<div class="mis-kpi"><div class="mis-kpi-label">{escape(str(label))}</div>'
                     f'<div class="mis-kpi-value{kpi_value_class(label, value)}">{escape(str(value))}</div></div>')
    st.html(f'<div class="mis-kpi-grid mis-kpi-{columns}" aria-label="Key performance indicators">'
            + "".join(cards) + '</div>')

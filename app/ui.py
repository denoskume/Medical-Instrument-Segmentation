"""Presentation components shared by the six MIS V2 screens."""
from html import escape
import streamlit as st
from app.components import kpi_value_class
from app.frame_tools import image_uri


def cards(items):
    """Display the indicators calculated by the active scientific view.

    Parameters
    ----------
    items : sequence
        Ordered metric labels, values and supporting text.
    """
    html = []
    for label, value, sub in items:
        html.append(
            f'<div class="mis-kpi mis2-rich-kpi"><div class="mis-kpi-label">{escape(label)}</div>'
            f'<div class="mis-kpi-value{kpi_value_class(label, value)}">{escape(str(value))}</div>'
            f'<small>{escape(sub)}</small></div>'
        )
    st.html(f'<div class="mis-kpi-grid mis-kpi-{len(items)} mis2-rich-grid">' + "".join(html) + '</div>')


def panel_title(title, detail=""):
    """Render a section heading and optional supporting text.

    Parameters
    ----------
    title : str
        Heading shown above the content.
    detail : str
        Supporting text displayed beside the heading.
    """
    st.html(f'<div class="mis2-panel-head"><h3>{escape(title)}</h3><small>{escape(str(detail))}</small></div>')


def facts(items):
    """Display label and value pairs in the dashboard facts panel.

    Parameters
    ----------
    items : sequence
        Label and value pairs in display order.
    """
    rows = "".join(f'<tr><th scope="row">{escape(str(label))}</th><td>{escape(str(value))}</td></tr>' for label, value in items)
    st.html('<table class="mis2-study-summary"><tbody>' + rows + '</tbody></table>')


def note(text):
    """Display a short interpretation below the corresponding result.

    Parameters
    ----------
    text : str
        Text displayed below the associated figure or table.
    """
    st.html(f'<p class="mis2-scientific-note">{escape(str(text))}</p>')


def frames_grid(items, number, *, compact=False):
    """Exact arrays rendered without crop or aspect-ratio distortion.

    Parameters
    ----------
    items : sequence
        Caption and grayscale array pairs.
    number : int
        Acquisition ID used in each image description.
    compact : bool
        Use the smaller segmentation layout when True.
    """
    panels = []
    for label, image in items:
        panels.append(f'<figure class="mis2-image-card"><figcaption>{escape(label)}<small>Frame {number}</small></figcaption>'
                      f'<div class="mis2-image-box"><img src="{image_uri(image)}" alt="{escape(label)} — frame {number}"></div></figure>')
    klass = "mis2-image-grid mis2-seg-grid" if compact else "mis2-image-grid"
    st.html(f'<div class="{klass}">' + "".join(panels) + '</div>')


def frame_selector(arrays, key, default):
    """Return the selected array index, acquisition ID and ordered IDs for this
    widget.

    Parameters
    ----------
    arrays : dict
        Review arrays containing the ordered frame numbers.
    key : str
        Unique Streamlit widget identifier.
    default : int
        Preferred acquisition ID when no valid selection exists.

    Returns
    -------
    tuple
        Array offset, acquisition ID and ordered list of available IDs.
    """
    numbers = [int(x) for x in arrays["numbers"]]
    if key not in st.session_state or st.session_state[key] not in numbers:
        st.session_state[key] = default if default in numbers else numbers[0]
    _, right = st.columns([3, 1])
    with right:
        number = st.selectbox("Frame", numbers, key=key, format_func=lambda n: f"Frame {n}", label_visibility="collapsed")
    return numbers.index(number), number, numbers


def learned_structure(tables):
    """Select the traced ML method, never mix methods in per-frame statistics.

    Parameters
    ----------
    tables : dict
        Named result tables for the current acquisition.

    Returns
    -------
    DataFrame or None
        Traced method rows when available.
    """
    structural = tables.get("structural_metrics")
    if structural is None or not {"frame", "method"} <= set(structural.columns):
        return None
    selected = structural.loc[structural["method"] == "Extra Trees + tracing"].copy()
    return selected if not selected.empty else None


def compact_table(table, name, columns):
    """Display selected columns; keep the complete scientific CSV available.

    Parameters
    ----------
    table : DataFrame
        Scientific results to display.
    name : str
        Table identifier used for labels and downloads.
    columns : sequence
        Requested column names in display order.
    """
    from app.components import display_methods
    from app.table_style import table_note
    selected = [c for c in columns if c in table.columns]
    st.dataframe(display_methods(table[selected]), width="stretch", hide_index=True)
    interpretation = table_note(table, name)
    if interpretation:
        note(interpretation)
    st.download_button("Download CSV", table.to_csv(index=False).encode(), f"{name}.csv",
                       mime="text/csv", key=f"download_{name}")

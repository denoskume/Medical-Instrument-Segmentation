"""Presentation components shared by the six MIS V2 screens."""
from html import escape
import streamlit as st
from app.components import kpi_value_class
from app.views.segmentation import image_uri


def cards(items):
    """Prototype KPI cards; all values are supplied by the scientific views."""
    html = []
    for label, value, sub, symbol in items:
        html.append(
            f'<div class="mis-kpi mis2-rich-kpi"><div class="mis-kpi-label">{escape(label)}</div>'
            f'<span class="mis2-kpi-symbol" aria-hidden="true">{escape(symbol)}</span>'
            f'<div class="mis-kpi-value{kpi_value_class(label, value)}">{escape(str(value))}</div>'
            f'<small>{escape(sub)}</small></div>'
        )
    st.html(f'<div class="mis-kpi-grid mis-kpi-{len(items)} mis2-rich-grid">' + "".join(html) + '</div>')


def panel_title(title, detail=""):
    st.html(f'<div class="mis2-panel-head"><h3>{escape(title)}</h3><small>{escape(str(detail))}</small></div>')


def facts(items):
    rows = "".join(f'<tr><th scope="row">{escape(str(label))}</th><td>{escape(str(value))}</td></tr>' for label, value in items)
    st.html('<table class="mis2-study-summary"><tbody>' + rows + '</tbody></table>')


def note(text):
    st.html(f'<p class="mis2-scientific-note">{escape(str(text))}</p>')


def frames_grid(items, number, *, compact=False):
    """Exact arrays rendered without crop or aspect-ratio distortion."""
    panels = []
    for label, image in items:
        panels.append(f'<figure class="mis2-image-card"><figcaption>{escape(label)}<small>Frame {number}</small></figcaption>'
                      f'<div class="mis2-image-box"><img src="{image_uri(image)}" alt="{escape(label)} — frame {number}"></div></figure>')
    klass = "mis2-image-grid mis2-seg-grid" if compact else "mis2-image-grid"
    st.html(f'<div class="{klass}">' + "".join(panels) + '</div>')


def frame_selector(arrays, key, default):
    numbers = [int(x) for x in arrays["numbers"]]
    if key not in st.session_state or st.session_state[key] not in numbers:
        st.session_state[key] = default if default in numbers else numbers[0]
    _, right = st.columns([3, 1])
    with right:
        number = st.selectbox("Frame", numbers, key=key, format_func=lambda n: f"Frame {n}", label_visibility="collapsed")
    return numbers.index(number), number, numbers

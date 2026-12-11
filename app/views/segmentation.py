"""Reference workstation: four aligned image panels and exact frame metrics."""
import base64
from html import escape
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import streamlit as st

from app.components import display_table, kpi_value_class
from app.observations import observation, segmentation_observation
from fluoroscopy.evaluation.analysis import error_overlay, geometry


@st.cache_data(show_spinner=False)
def image_uri(view):
    """Encode the displayed grayscale array without cropping or distortion."""
    output = BytesIO()
    pixels = np.rint(np.clip(view, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def frame_metrics(tables, frame, reference):
    comparison = tables.get("frame_comparison")
    rows = comparison.loc[comparison["frame"] == frame] if comparison is not None else []
    if len(rows) == 0:
        return ("N/A", "N/A", "N/A")
    record = rows.iloc[0]
    baseline, learned = record["baseline_dice"], record["new_dice"]
    return ("N/A" if reference else f"{baseline:.2%}", f"{learned:.2%}",
            "N/A" if reference else f"{100 * (learned - baseline):+.2f} pts")


def render(arrays, tables):
    if arrays is None:
        st.info("Processed acquisition unavailable. Recorded metrics are available below.")
        if "frame_comparison" in tables:
            display_table(tables["frame_comparison"], "segmentation_comparison")
        return None

    frames = [int(n) for n in arrays["numbers"]]
    try:
        requested = int(st.query_params.get("frame", "231"))
    except ValueError:
        requested = 231
    if requested not in frames:
        requested = 231 if 231 in frames else frames[0]

    with st.container(key="mis_frame_header", gap=None):
        number = st.selectbox("Frame", frames, index=frames.index(requested),
                              format_func=lambda n: f"Frame {n}",
                              key="mis_exact_frame", label_visibility="collapsed")
    st.query_params["frame"] = str(number)
    st.session_state["mis_frame"] = number
    i = frames.index(number)
    image = arrays["frames"][i]
    target = arrays["manual"][i]
    baseline = arrays["baseline"][i]
    prediction = arrays["predicted"][i]

    panels = [
        ("Original image", image),
        ("Reference mask", 1 - target),
        ("Classical Approach", 1 - baseline),
        ("ML-based Approach", 1 - prediction),
    ]
    figures = []
    for label, view in panels:
        note = ' title="Background reference; not evaluated"' if label == "Classical Approach" and i == 0 else ""
        figures.append(
            f'<figure class="mis-panel"{note}><figcaption>{escape(label)}</figcaption>'
            f'<div class="mis-viewport"><img src="{image_uri(view)}" alt="{escape(label)} — frame {number}"></div></figure>'
        )
    metrics = []
    for label, value in zip(("Classical Dice", "ML Dice", "Improvement"),
                            frame_metrics(tables, number, i == 0)):
        metrics.append(f'<div class="mis-metric"><div class="mis-metric-label">{label}</div>'
                       f'<div class="mis-metric-value{kpi_value_class(label, value)}">{escape(value)}</div></div>')
    st.html('<div class="mis-metrics" aria-label="Frame performance">' + "".join(metrics) + '</div>')
    if i == 0:
        st.caption(f"KPIs are calculated for the selected frame only (Frame {number}). "
                   "This is the background reference; Classical Dice and Improvement are not applicable.")
    else:
        st.caption(f"KPIs are calculated for the selected frame only (Frame {number}).")
    st.html('<div class="mis-grid">' + "".join(figures) + '</div>')
    observation(segmentation_observation(tables, number, i == 0))
    return image, target, prediction, number


def render_details(details, tables):
    image, target, prediction, number = details
    st.image(error_overlay(image, target, prediction), width=400,
             caption="Green: correct · Orange: false positives · Blue: missed foreground")
    false_positive = np.count_nonzero((prediction == 0) & (target != 0))
    missed = np.count_nonzero((prediction != 0) & (target == 0))
    observation(f"Orange marks {false_positive:,} background pixels incorrectly detected as instrument. "
                f"Blue marks {missed:,} reference instrument pixels missed by the model.")
    if "frame_metrics" in tables:
        rows = tables["frame_metrics"]
        display_table(rows.loc[rows["frame"] == number], "segmentation_frame_metrics")
    with st.container(key="mis_table_selected_geometry", gap="small"):
        st.html('<h3 class="mis-table-title">Selected Mask Geometry</h3>')
        st.json(geometry(prediction))
        st.caption("Geometry is reported in pixels, not physical units.")
    success, encoded = cv2.imencode(".png", prediction)
    if success:
        st.download_button("Download mask (PNG)", encoded.tobytes(), f"mask_{number}.png",
                           "image/png", help="0 = instrument, 1 = background")

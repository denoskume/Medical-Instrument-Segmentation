"""Inspect the actual classical acquisition pipeline and its measured alternatives."""

import numpy as np
import plotly.express as px
import streamlit as st

from app.components import display_table, pick_frame
from fluoroscopy.segmentation.classical import prepare_fluoroscopy_frame, enhance_difference
from fluoroscopy.config import FIXED_THRESHOLD, MINIMUM_SPAN, disk_footprint
from fluoroscopy.backends import use_backend, backend


def render(arrays, tables):
    """Expose measured processing alternatives and recompute only the selected frame using the same classical operators."""
    st.header("Image Processing", anchor=False)
    st.write("Compare the successive processing stages on the nine frames after the background reference. "
             "The fixed parameters are shared with the segmentation pipeline.")
    if "trial_metrics" in tables:
        trials = tables["trial_metrics"].rename(columns={"trial": "method"})
        st.plotly_chart(px.bar(trials, x="method", y="Dice"), width="stretch")
        display_table(trials, "processing_trials")
    if "span_analysis" in tables:
        spans = tables["span_analysis"]
        st.subheader("Component span selection", anchor=False)
        st.plotly_chart(px.line(spans, x="span_px", y=["mean_dice", "minimum_dice"], markers=True),
                        width="stretch")
        display_table(spans, "component_span")
        st.caption("A 22-pixel minimum is retained to balance mean performance and the weakest frame. "
                   "On the recorded acquisition, larger thresholds of 25, 35 and 50 pixels give at least one zero-Dice frame.")
    if arrays is None:
        st.info("Run `python scripts/run_pipeline.py` with the included acquisition archive to inspect image stages locally.")
        return
    frame_index, number = pick_frame(arrays, "processing_frame")
    image = arrays["frames"][frame_index]
    with use_backend("opencv"):
        prepared_reference = prepare_fluoroscopy_frame(arrays["frames"][0])
        prepared_frame = prepare_fluoroscopy_frame(image)
        motion = enhance_difference(prepared_reference, prepared_frame)
        foreground = backend().binary_opening(backend().threshold(motion, FIXED_THRESHOLD), disk_footprint)
        retained = backend().retain_components(foreground, MINIMUM_SPAN)
    panels = [(f"Frame {number}", image), ("Prepared image", prepared_frame),
              ("Motion response", motion), ("Threshold + opening", foreground.astype(float)),
              ("Retained components", retained.astype(float))]
    for column, (label, view) in zip(st.columns(len(panels)), panels):
        column.image(np.clip(view, 0, 1), caption=label, clamp=True, width="stretch")

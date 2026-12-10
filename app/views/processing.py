"""Inspect the actual classical acquisition pipeline and its measured alternatives."""

import numpy as np
import plotly.express as px
import streamlit as st

from app.chart_style import readable_chart

from app.components import display_table, pick_frame
from app.observations import observation, trial_observation, span_observation
from fluoroscopy.segmentation.classical import prepare_fluoroscopy_frame, enhance_difference
from fluoroscopy.config import FIXED_THRESHOLD, MINIMUM_SPAN, disk_footprint
from fluoroscopy.backends import use_backend, backend


def render(arrays, tables):
    """Expose measured processing alternatives and recompute only the selected frame using the same classical operators."""
    if "trial_metrics" in tables:
        trials = tables["trial_metrics"].rename(columns={"trial": "method"})
        st.plotly_chart(readable_chart(px.bar(trials, x="method", y="Dice"),
                                       title="Classical Processing Performance", x_title="Processing Method", y_title="Dice"), width="stretch", theme=None)
        observation(trial_observation(trials, "method"))
        display_table(trials, "processing_trials")
    if "span_analysis" in tables:
        spans = tables["span_analysis"]
        st.plotly_chart(readable_chart(px.line(spans, x="span_px", y=["mean_dice", "minimum_dice"], markers=True),
                                       title="Component span selection", x_title="Minimum Span (px)", y_title="Dice"), width="stretch", theme=None)
        observation(span_observation(spans, MINIMUM_SPAN))
        display_table(spans, "component_span")
    if arrays is None:
        st.info("Run `python scripts/run_pipeline.py` with the included acquisition archive to inspect image stages locally.")
        return
    with st.container(key="mis_processing_selector", gap="small"):
        frame_index, number = pick_frame(arrays, "processing_frame", compact=True)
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
    observation(f"The initial mask contains {np.count_nonzero(foreground):,} candidate instrument pixels. "
                f"After removing small connected regions, {np.count_nonzero(retained):,} pixels remain. "
                "This removes candidate regions that do not meet the minimum size criterion.")

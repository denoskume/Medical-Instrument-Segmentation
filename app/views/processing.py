"""Processing: original Plotly figures, real pipeline stages and tables."""
import numpy as np
import plotly.express as px
import streamlit as st
from app.chart_style import readable_chart
from app.components import display_table
from app.observations import trial_observation, span_observation
from fluoroscopy.segmentation.classical import prepare_fluoroscopy_frame, enhance_difference
from fluoroscopy.config import FIXED_THRESHOLD, MINIMUM_SPAN, GAUSSIAN_SIGMA, RADIUS_PIXELS, PROCESSING, disk_footprint
from fluoroscopy.backends import use_backend, backend
from app.ui import panel_title, note, frame_selector, frames_grid, compact_table
from app.chart_layout import show_paired_chart


def render(arrays, tables):
    """Show intermediate processing stages and the measured effect of filtering
    choices.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.
    """
    trials = tables.get("trial_metrics")
    spans = tables.get("span_analysis")
    with st.container(key="mis2_processing_pair", gap="small"):
        left, right = st.columns([1.35, 1], gap="small")
        if trials is not None:
            trials = trials.rename(columns={"trial": "method"})
            with left, st.container(border=False, key="mis2_processing_trials"):
                chart = readable_chart(px.bar(trials, x="method", y="Dice"),
                                       title="Classical Processing Performance", x_title="Processing Method", y_title="Dice")
                show_paired_chart(chart, label_width=10)
                note(trial_observation(trials, "method"))
        if spans is not None:
            with right, st.container(border=False, key="mis2_processing_span"):
                chart = readable_chart(px.line(spans, x="span_px", y=["mean_dice", "minimum_dice"], markers=True),
                                       title="Component span selection", x_title="Minimum Span (px)", y_title="Dice")
                for trace in chart.data:
                    trace.name = {"mean_dice": "Mean Dice", "minimum_dice": "Minimum Dice"}.get(trace.name, trace.name)
                show_paired_chart(chart)
                note(span_observation(spans, MINIMUM_SPAN))
    with st.expander("Selected processing parameters", expanded=True):
        from pandas import DataFrame
        settings = DataFrame([
            ("Gaussian sigma", f"{GAUSSIAN_SIGMA:g} px", "Reduce local intensity variation"),
            ("Butterworth cutoff", f"{PROCESSING['butterworth_cutoff']:g} cycles/px", "Attenuate high spatial frequencies"),
            ("Fixed threshold", f"{FIXED_THRESHOLD:.2f}", "Selected from recorded thresholding trials"),
            ("Morphology radius", f"{RADIUS_PIXELS:g} px", "Remove isolated responses"),
            ("Minimum component span", f"{MINIMUM_SPAN:g} px", "Balance mean Dice and worst-frame performance"),
        ], columns=["Parameter", "Value", "Purpose"])
        st.dataframe(settings, hide_index=True, width="stretch")
        st.caption("Fixed settings from the recorded acquisition; the trials are cumulative experiments, not a fully controlled factorial ablation.")
    with st.container(border=True, key="mis2_processing_stages"):
        panel_title("Image processing stages")
        if arrays is None:
            st.info("Processed acquisition unavailable.")
        else:
            i, number, _ = frame_selector(arrays, "mis2_processing_frame", 231)
            image = arrays["frames"][i]
            with use_backend("opencv"):
                prepared_reference = prepare_fluoroscopy_frame(arrays["frames"][0])
                prepared_frame = prepare_fluoroscopy_frame(image)
                motion = enhance_difference(prepared_reference, prepared_frame)
                foreground = backend().binary_opening(backend().threshold(motion, FIXED_THRESHOLD), disk_footprint)
                retained = backend().retain_components(foreground, MINIMUM_SPAN)
            st.html('<div class="mis2-process-flow">'
                    '<div><strong>Original image</strong><small>Normalized grayscale</small></div>'
                    '<div><strong>Prepared image</strong><small>Contrast and smoothing</small></div>'
                    '<div><strong>Motion response</strong><small>Background difference</small></div>'
                    '<div><strong>Threshold + opening</strong><small>Candidate pixels</small></div>'
                    f'<div><strong>Retained components</strong><small>Minimum span: {MINIMUM_SPAN} px</small></div></div>')
            frames_grid([("Original image", image), ("Retained components", retained.astype(float))], number)
            with st.expander("Intermediate processing images"):
                for col, (label, view) in zip(st.columns(3), [("Prepared image", prepared_frame), ("Motion response", motion), ("Threshold + opening", foreground.astype(float))]):
                    col.image(np.clip(view, 0, 1), caption=label, clamp=True, width="stretch")
            note(f"The initial mask contains {np.count_nonzero(foreground):,} candidate instrument pixels. After removing small connected regions, {np.count_nonzero(retained):,} pixels remain. This removes candidate regions that do not meet the minimum size criterion.")
    if trials is not None:
        with st.container(border=True, key="mis2_processing_results"):
            panel_title("Processing trial results")
            compact_table(trials, "processing_trials", ["method", "Dice", "IoU", "SAD", "MAE"])
    if spans is not None:
        with st.expander("Component span results"):
            display_table(spans, "component_span", show_title=False)

    for name in ("trial_analysis", "trial_frame_metrics", "span_frame_metrics"):
        if name in tables:
            from app.table_style import table_title
            with st.expander(table_title(name)):
                display_table(tables[name], name, show_title=False)

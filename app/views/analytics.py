"""Interactive performance analysis and tabular downloads."""

import plotly.express as px
import streamlit as st

from app.chart_style import readable_chart

from app.components import display_table, display_methods
from app.table_style import table_title
from app.observations import observation, metric_observation, trial_observation, paired_observation


def render(arrays, tables):
    """Display the persisted scientific evidence and make each table downloadable without changing the metric definitions."""
    if not tables:
        st.warning("No completed run available.")
        return
    if "frame_metrics" in tables:
        metrics = tables["frame_metrics"]
        with st.container(key="mis_analytics_selector", gap="small"):
            selected_metric = st.selectbox("Metric", [name for name in metrics.columns if name != "frame"])
        # Infinite PSNR/SNR is mathematically valid for a perfect mask but cannot
        # be displayed on a finite plotting axis. Keep the values in the table.
        chart_data = metrics.replace([float("inf"), -float("inf")], float("nan"))
        if chart_data[selected_metric].notna().any():
            st.plotly_chart(readable_chart(px.line(chart_data, x="frame", y=selected_metric, markers=True),
                                           title=f"{selected_metric} by Frame", x_title="Frame", y_title=selected_metric), width="stretch", theme=None)
            observation(metric_observation(chart_data, selected_metric))
        else:
            st.info("No finite values for this metric. See the table for exact values.")
    if "trial_metrics" in tables:
        st.plotly_chart(readable_chart(px.bar(tables["trial_metrics"], x="trial" if "trial" in tables["trial_metrics"] else "method", y="Dice",
                              labels={"trial": "Classical method"}),
                                       title="Classical Method Comparison", x_title="Processing Method", y_title="Dice"), width="stretch", theme=None)
        trials = tables["trial_metrics"]
        observation(trial_observation(trials, "trial" if "trial" in trials else "method"))
    if "paired_method_analysis" in tables:
        paired = display_methods(tables["paired_method_analysis"])
        st.plotly_chart(readable_chart(px.bar(paired, x="method", y=["mean_dice", "mean_cldice"], barmode="group"),
                                       title="Dice and clDice by Approach", x_title="Approach", y_title="Score"), width="stretch", theme=None)
        observation(paired_observation(paired))
    for name in ("frame_metrics", "sequence_metrics", "descriptive_statistics", "comparative_analysis", "trial_metrics", "geometry", "structural_metrics", "data_audit", "trial_analysis", "span_analysis", "paired_method_analysis", "validation_folds", "feature_catalog", "feature_summary", "trial_frame_metrics", "span_frame_metrics"):
        if name in tables:
            with st.container(key=f"mis_table_section_{name}", gap="small"):
                with st.expander(table_title(name), expanded=name == "frame_metrics"):
                    display_table(tables[name], name, show_title=False)

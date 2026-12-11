"""Analytics: original charts side by side; recorded evidence and exports below."""
import plotly.express as px
import streamlit as st
from app.chart_style import readable_chart
from app.components import display_table, display_methods
from app.table_style import table_title
from app.observations import metric_observation, trial_observation, paired_observation
from app_v2.ui import panel_title, note


def render(arrays, tables):
    if not tables:
        st.warning("No completed run available.")
        return
    metrics = tables.get("frame_metrics")
    left, right = st.columns(2, gap="medium")
    if metrics is not None:
        with left, st.container(border=True, key="mis2_analytics_temporal"):
            choices = [name for name in metrics.columns if name != "frame"]
            selected_metric = st.selectbox("Metric", choices, index=choices.index("Dice") if "Dice" in choices else 0, key="mis2_analytics_metric")
            chart_data = metrics.replace([float("inf"), -float("inf")], float("nan"))
            if chart_data[selected_metric].notna().any():
                st.plotly_chart(readable_chart(px.line(chart_data, x="frame", y=selected_metric, markers=True),
                                               title=f"{selected_metric} by Frame", x_title="Frame", y_title=selected_metric), width="stretch", theme=None)
                note(metric_observation(chart_data, selected_metric))
            else:
                st.info("No finite values for this metric. See the table for exact values.")
    if "paired_method_analysis" in tables:
        paired = display_methods(tables["paired_method_analysis"])
        with right, st.container(border=True, key="mis2_analytics_paired"):
            st.plotly_chart(readable_chart(px.bar(paired, x="method", y=["mean_dice", "mean_cldice"], barmode="group"),
                                           title="Dice and clDice by Approach", x_title="Approach", y_title="Score"), width="stretch", theme=None)
            note(paired_observation(paired))
    if metrics is not None:
        with st.container(border=True, key="mis2_analytics_frames"):
            panel_title("Frame-level metrics")
            comparison = tables.get("frame_comparison")
            data = metrics
            if comparison is not None:
                data = metrics.merge(comparison[["frame", "new_fp", "new_fn"]], on="frame", how="left", validate="one_to_one").rename(columns={"new_fp": "False positives", "new_fn": "Missed pixels"})
            display_table(data, "frame_metrics", show_title=False)
    with st.container(border=True, key="mis2_analytics_additional"):
        panel_title("Additional analysis")
        for name in ("sequence_metrics", "structural_metrics", "feature_catalog", "validation_folds"):
            if name in tables:
                label, action = st.columns([3, 1])
                label.markdown(f"**{table_title(name)}**")
                action.download_button("Download CSV", tables[name].to_csv(index=False).encode(), f"{name}.csv",
                                       "text/csv", icon=":material/download:", key=f"mis2_analytics_quick_{name}")
        for name in ("sequence_metrics", "descriptive_statistics", "comparative_analysis", "trial_metrics", "geometry", "structural_metrics", "data_audit", "trial_analysis", "span_analysis", "paired_method_analysis", "validation_folds", "feature_catalog", "feature_summary", "trial_frame_metrics", "span_frame_metrics"):
            if name in tables:
                with st.expander(table_title(name)):
                    display_table(tables[name], name, show_title=False)
        if "trial_metrics" in tables:
            trials = tables["trial_metrics"]
            method = "trial" if "trial" in trials else "method"
            with st.expander("Classical Method Comparison"):
                st.plotly_chart(readable_chart(px.bar(trials, x=method, y="Dice", labels={"trial": "Classical method"}),
                                               title="Classical Method Comparison", x_title="Processing Method", y_title="Dice"), width="stretch", theme=None)
                note(trial_observation(trials, method))

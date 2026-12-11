"""Analytics: original charts side by side; recorded evidence and exports below."""
import plotly.express as px
import streamlit as st
from app.chart_style import readable_chart
from app.components import display_table, display_methods
from app.table_style import table_title
from app.observations import metric_observation, trial_observation, paired_observation
from app_v2.ui import panel_title, note
from app_v2.chart_layout import show_paired_chart


def render(arrays, tables):
    if not tables:
        st.warning("No completed run available.")
        return
    metrics = tables.get("frame_metrics")
    if metrics is not None:
        choices = [name for name in metrics.columns if name != "frame"]
        with st.container(key="mis2_analytics_metric_control"):
            selected_metric = st.selectbox("Metric", choices, index=choices.index("Dice") if "Dice" in choices else 0, key="mis2_analytics_metric")
    with st.container(key="mis2_analytics_pair", gap="small"):
        left, right = st.columns(2, gap="small")
        if metrics is not None:
            with left, st.container(border=True, key="mis2_analytics_temporal"):
                chart_data = metrics.replace([float("inf"), -float("inf")], float("nan"))
                if chart_data[selected_metric].notna().any():
                    chart = readable_chart(px.line(chart_data, x="frame", y=selected_metric, markers=True),
                                           title=f"{selected_metric} by Frame", x_title="Frame", y_title=selected_metric)
                    show_paired_chart(chart, frame_ticks=chart_data["frame"].unique())
                    note(metric_observation(chart_data, selected_metric))
                else:
                    st.info("No finite values for this metric. See the table for exact values.")
        if "paired_method_analysis" in tables:
            paired = display_methods(tables["paired_method_analysis"])
            with right, st.container(border=True, key="mis2_analytics_paired"):
                chart = readable_chart(px.bar(paired, x="method", y=["mean_dice", "mean_cldice"], barmode="group"),
                                       title="Dice and clDice by Approach", x_title="Approach", y_title="Score")
                for trace in chart.data:
                    trace.name = {"mean_dice": "Dice", "mean_cldice": "clDice"}.get(trace.name, trace.name)
                show_paired_chart(chart, label_width=12)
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

"""Analytics: key scientific results, with supplementary evidence grouped by purpose."""
import plotly.express as px
import streamlit as st
from app.chart_style import readable_chart
from app.components import display_table, display_methods
from app.table_style import table_title
from app.observations import metric_observation, paired_observation
from app.ui import panel_title, note, compact_table, learned_structure
from app.chart_layout import show_paired_chart


def render(arrays, tables):
    """Display evaluation tables and interpret the selected metrics across frames.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.
    """
    if not tables:
        st.warning("No completed run available.")
        return
    metrics = tables.get("frame_metrics")
    structural = learned_structure(tables)
    comparison = tables.get("frame_comparison")
    data = metrics.copy() if metrics is not None else None
    if data is not None:
        if structural is not None:
            cols = ["frame", "clDice", "precision", "recall", "HD95_px", "ASSD_px"]
            cols = [c for c in cols if c in structural.columns]
            data = data.merge(structural[cols], on="frame", how="left", validate="one_to_one")
        if comparison is not None:
            data = data.merge(comparison[["frame", "new_fp", "new_fn"]], on="frame", how="left", validate="one_to_one")
            data = data.rename(columns={"new_fp": "False positives (ML)", "new_fn": "Missed pixels (ML)"})
        data = data.rename(columns={"precision": "Precision", "recall": "Recall", "HD95_px": "HD95 (px)", "ASSD_px": "ASSD (px)"})
        primary = ["Dice", "IoU", "clDice", "Precision", "Recall", "HD95 (px)", "ASSD (px)", "False positives (ML)", "Missed pixels (ML)"]
        secondary = ["SAD", "MAE", "PSNR (dB)", "SNR (dB)"]
        choices = [c for c in primary + secondary if c in data.columns]
        with st.container(key="mis2_analytics_metric_control"):
            selected_metric = st.selectbox("Metric", choices, index=0, key="mis2_analytics_metric")
    with st.container(key="mis2_analytics_pair", gap="small"):
        left, right = st.columns(2, gap="small")
        if data is not None:
            with left, st.container(border=False, key="mis2_analytics_temporal"):
                chart_data = data.replace([float("inf"), -float("inf")], float("nan"))
                if chart_data[selected_metric].notna().any():
                    chart = readable_chart(px.line(chart_data, x="frame", y=selected_metric, markers=True),
                                           title=f"{selected_metric} by Frame", x_title="Frame", y_title=selected_metric)
                    show_paired_chart(chart, frame_ticks=chart_data["frame"].unique())
                    note(metric_observation(chart_data, selected_metric))
                else:
                    st.info("No finite values for this metric. See the table for exact values.")
        if "paired_method_analysis" in tables:
            paired = display_methods(tables["paired_method_analysis"])
            with right, st.container(border=False, key="mis2_analytics_paired"):
                chart = readable_chart(px.bar(paired, x="method", y=["mean_dice", "mean_cldice"], barmode="group"),
                                       title="Dice and clDice by Approach", x_title="Approach", y_title="Score")
                for trace in chart.data:
                    trace.name = {"mean_dice": "Dice", "mean_cldice": "clDice"}.get(trace.name, trace.name)
                show_paired_chart(chart, label_width=12)
                note(paired_observation(paired))
                st.caption("Nine common frames; threshold-only and traced masks use the same held-out probabilities.")
    if data is not None:
        with st.container(border=True, key="mis2_analytics_frames"):
            panel_title("Frame-level metrics", "ML-based approach")
            compact_table(data, "frame_metrics", ["frame"] + primary)
            st.caption("All ten frames. The complete CSV also includes the original pixel-error and signal-quality measures.")
    if "feature_summary" in tables:
        with st.container(border=True, key="mis2_analytics_ablation"):
            feature = tables["feature_summary"]
            labels = {"intensity": "Intensity (1)", "appearance": "Appearance (23)",
                      "appearance_coordinates": "Appearance + coordinates (25)",
                      "without_coordinates": "Without coordinates (42)", "all_44": "All features (44)"}
            view = feature.assign(Configuration=feature["family"].map(labels).fillna(feature["family"])).sort_values("channels")
            chart = readable_chart(px.bar(view, x="Configuration", y="mean_dice"),
                                   title="Feature Ablation Study", x_title="Feature configuration", y_title="Mean Dice")
            chart.update_yaxes(range=[0, 1], tickformat=".0%")
            chart.update_traces(texttemplate="%{y:.2%}", textposition="outside", cliponaxis=False)
            chart.update_layout(height=460, autosize=True)
            st.plotly_chart(chart, width="stretch", theme=None, config={"responsive": True, "displayModeBar": False})
            valid = feature.dropna(subset=["mean_dice"])
            if not valid.empty:
                best = valid.loc[valid["mean_dice"].idxmax()]
                note(f"The {int(best['channels'])}-channel configuration achieves the highest recorded mean Dice ({best['mean_dice']:.2%}). The study uses {int(best['frames'])} frames from the same acquisition; it is exploratory, not independent validation.")
            with st.expander("Feature ablation results"):
                display_table(feature, "feature_summary", show_title=False)
    with st.container(border=True, key="mis2_analytics_additional"):
        panel_title("Additional analysis")
        for name in ("sequence_metrics", "paired_method_analysis", "structural_metrics", "descriptive_statistics", "geometry", "feature_catalog"):
            if name in tables:
                with st.expander(table_title(name)):
                    display_table(tables[name], name, show_title=False)
        with st.expander("Validation protocol"):
            st.markdown("Five consecutive two-frame test folds hold out the evaluated pair and exclude its immediate neighbours from supervised training. The 80th-percentile temporal background uses the complete image sequence without annotations. Results are retrospective within-acquisition estimates, not independent generalization evidence.")
            if "validation_folds" in tables:
                display_table(tables["validation_folds"], "validation_folds", show_title=False)
            st.caption("Dice and IoU use the combined manual reference dilated by a 2-pixel radius. Boundary distances are measured in pixels.")

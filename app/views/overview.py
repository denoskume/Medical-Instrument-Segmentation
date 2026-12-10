"""Summarize the fluoroscopy study and the selected workspace data."""

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import ROOT


def render(arrays, tables):
    """Separate recorded acquisition results from the selected local run so claims retain their provenance."""
    st.image(str(ROOT / "docs" / "images" / "banner.png"), width="stretch")
    st.title("Medical Instrument Segmentation (MIS)")
    st.caption("Medical image processing · Computer vision · Machine learning")
    st.info("Research demonstrator — not for clinical use.")
    st.subheader("Fluoroscopic acquisition | Reference performance")
    summary = pd.read_csv(ROOT / "reference/recorded_sequence_metrics.csv").set_index("metric")
    columns = st.columns(4)
    columns[0].metric("Mean Dice", f'{summary.loc["Dice", "mean"]:.2%}')
    columns[1].metric("Mean IoU", f'{summary.loc["IoU", "mean"]:.2%}')
    columns[2].metric("Mean PSNR", f'{summary.loc["PSNR (dB)", "mean"]:.2f} dB')
    columns[3].metric("Frames", "10")
    st.caption("Recorded metrics on one fluoroscopic acquisition included in the repository.")
    comparison = pd.read_csv(ROOT / "reference/recorded_comparison.csv")
    comparison = comparison.rename(columns={"baseline_dice": "Classical baseline", "new_dice": "Extra Trees + tracing"})
    chart = px.line(comparison, x="frame", y=["Classical baseline", "Extra Trees + tracing"],
                    markers=True, labels={"value": "Dice", "frame": "Frame", "variable": "Method"})
    chart.update_yaxes(range=[0, 1.05])
    st.plotly_chart(chart, width="stretch")
    frames = pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv")
    paired = comparison.merge(frames[["frame", "Dice"]], on="frame", validate="one_to_one").iloc[1:]
    left, right = st.columns(2)
    left.metric("Classical Dice | common 9 frames", f'{paired["Classical baseline"].mean():.2%}')
    right.metric("Learned Dice | common 9 frames", f'{paired["Dice"].mean():.2%}')
    st.caption("Paired means calculated from the recorded frame-level values; rounding is inherited from the study tables.")
    st.subheader("Methodology")
    st.markdown("**Acquisition → preprocessing → pixel features → Extra Trees → beam search → evaluation**")
    st.write("Held-out temporal pairs and a retrospective image-only background support within-acquisition assessment. "
             "This is not independent patient-level or prospective clinical validation.")
    if arrays is not None:
        st.subheader("Selected run")
        st.write(f'{len(arrays["numbers"])} frames available in the workspace.')
        if "sequence_metrics" in tables:
            run_summary = tables["sequence_metrics"].set_index("metric")
            dice_column, iou_column = st.columns(2)
            dice_column.metric("Selected run Dice", f'{run_summary.loc["Dice", "mean"]:.2%}')
            iou_column.metric("Selected run IoU", f'{run_summary.loc["IoU", "mean"]:.2%}')

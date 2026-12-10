"""Summarize the fluoroscopy study and the selected workspace data."""

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import ROOT, kpi_cards


def render(arrays, tables):
    """Separate recorded acquisition results from the selected local run so claims retain their provenance."""
    summary = pd.read_csv(ROOT / "reference/recorded_sequence_metrics.csv").set_index("metric")
    kpi_cards([
        ("Mean Dice", f'{summary.loc["Dice", "mean"]:.2%}'),
        ("Mean IoU", f'{summary.loc["IoU", "mean"]:.2%}'),
        ("Mean PSNR", f'{summary.loc["PSNR (dB)", "mean"]:.2f} dB'),
        ("Frames", len(pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv"))),
    ])
    comparison = pd.read_csv(ROOT / "reference/recorded_comparison.csv")
    comparison = comparison.rename(columns={"baseline_dice": "Classical baseline", "new_dice": "Extra Trees + tracing"})
    comparison.loc[comparison["frame"] == comparison["frame"].min(), "Classical baseline"] = float("nan")
    chart = px.line(comparison, x="frame", y=["Classical baseline", "Extra Trees + tracing"],
                    markers=True, labels={"value": "Dice", "frame": "Frame", "variable": "Method"},
                    color_discrete_sequence=["#72879E", "#167C80"])
    chart.update_yaxes(range=[0, 1.05])
    chart.update_layout(margin=dict(l=12, r=12, t=16, b=24), height=360)
    st.plotly_chart(chart, width="stretch")
    frames = pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv")
    paired = comparison.merge(frames[["frame", "Dice"]], on="frame", validate="one_to_one").iloc[1:]
    kpi_cards([
        ("Classical Dice · 9 frames", f'{paired["Classical baseline"].mean():.2%}'),
        ("ML Dice · 9 frames", f'{paired["Dice"].mean():.2%}'),
    ], columns=2)
    st.caption("Nine common frames; frame 201 is the classical background reference.")
    with st.expander("Methodology"):
        st.markdown("Acquisition → preprocessing → pixel features → Extra Trees → beam search → evaluation")
        st.caption("Guarded temporal folds · Retrospective image background")
    if arrays is not None:
        # Keep distinct run metrics available without repeating the overview.
        if "sequence_metrics" in tables:
            run_summary = tables["sequence_metrics"].set_index("metric")
            with st.expander("Selected run"):
                kpi_cards([
                    ("Dice", f'{run_summary.loc["Dice", "mean"]:.2%}'),
                    ("IoU", f'{run_summary.loc["IoU", "mean"]:.2%}'),
                ], columns=2)

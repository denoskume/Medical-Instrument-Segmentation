"""Recorded acquisition performance on a common evaluation scope."""

import pandas as pd
import plotly.express as px
import streamlit as st

from app.chart_style import BLUE, ORANGE, readable_chart

from app.components import ROOT, kpi_cards


def render(arrays, tables):
    """Show the recorded study with comparable nine-frame KPIs."""
    comparison = pd.read_csv(ROOT / "reference/recorded_comparison.csv")
    comparison = comparison.rename(columns={"baseline_dice": "Classical baseline", "new_dice": "Extra Trees + tracing"})
    reference = comparison["frame"].min()
    comparison.loc[comparison["frame"] == reference, "Classical baseline"] = float("nan")
    frames = pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv")
    paired = comparison.merge(frames[["frame", "Dice", "IoU"]], on="frame", validate="one_to_one")
    paired = paired.loc[paired["Classical baseline"].notna()]
    classical = paired["Classical baseline"].mean()
    learned = paired["Dice"].mean()
    kpi_cards([
        ("Classical Dice", f"{classical:.2%}"),
        ("ML Dice", f"{learned:.2%}"),
        ("ML IoU", f'{paired["IoU"].mean():.2%}'),
        ("Dice gain", f"{100 * (learned - classical):+.2f} pts"),
    ])
    st.caption(f"Recorded results · {len(paired)} common frames · Frame {reference} excluded from KPIs (background reference).")

    chart = px.line(comparison, x="frame", y=["Classical baseline", "Extra Trees + tracing"],
                    markers=True, labels={"value": "Dice", "frame": "Frame", "variable": "Method"})
    chart.update_yaxes(range=[0, 1.05])
    chart.update_layout(margin=dict(l=12, r=12, t=16, b=24), height=360)
    st.plotly_chart(readable_chart(chart, [ORANGE, BLUE]), width="stretch", theme=None)

    with st.expander("Methodology"):
        st.markdown("Acquisition → preprocessing → pixel features → Extra Trees → beam search → evaluation")
        st.caption("Guarded temporal folds · Retrospective image background")

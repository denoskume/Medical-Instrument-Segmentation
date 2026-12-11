"""V2 layout for the recorded overview; the stable Plotly definition is preserved."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.chart_style import BLUE, ORANGE, readable_chart

from app.components import ROOT, kpi_cards
from app.observations import observation, approach_observation


def render(arrays, tables):
    """Show the recorded study with comparable nine-frame KPIs."""
    comparison = pd.read_csv(ROOT / "reference/recorded_comparison.csv")
    comparison = comparison.rename(columns={"baseline_dice": "Classical Approach", "new_dice": "ML-based Approach"})
    reference = comparison["frame"].min()
    comparison.loc[comparison["frame"] == reference, "Classical Approach"] = float("nan")
    frames = pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv")
    paired = comparison.merge(frames[["frame", "Dice", "IoU"]], on="frame", validate="one_to_one")
    paired = paired.loc[paired["Classical Approach"].notna()]
    classical = paired["Classical Approach"].mean()
    learned = paired["Dice"].mean()
    kpi_cards([
        ("Classical Dice", f"{classical:.2%}"),
        ("ML Dice", f"{learned:.2%}"),
        ("ML IoU", f'{paired["IoU"].mean():.2%}'),
        ("Dice gain", f"{100 * (learned - classical):+.2f} pts"),
    ])
    st.caption(f"Frame {reference} is used as the background reference, and "
               f"KPIs are calculated across the {len(paired)} remaining frames "
               f"({paired['frame'].min()} to {paired['frame'].max()}).")

    # Plot exactly the same nine frames used by the KPIs.
    paired = paired.sort_values("frame")
    tick_frames = paired["frame"].astype(int).tolist()
    chart = go.Figure()
    for name, column in (
        ("Classical Approach", "Classical Approach"),
        ("ML-based Approach", "Dice"),
    ):
        chart.add_trace(go.Scatter(
            x=tick_frames, y=paired[column].tolist(),
            name=name, mode="lines+markers",
            line=dict(shape="linear"),
            hovertemplate="Frame %{x}<br>Dice %{y:.4f}<extra>%{fullData.name}</extra>",
        ))
    chart.update_xaxes(
        title=dict(text="Frame", standoff=15),
        type="linear", tickmode="array", tickvals=tick_frames,
        ticktext=[str(frame) for frame in tick_frames],
        range=[tick_frames[0] - 4, tick_frames[-1] + 4],
        tickangle=0, tickfont=dict(size=11), ticks="outside", ticklen=4,
        showline=True, linecolor="#64748B", linewidth=1,
        showgrid=True, zeroline=False, automargin=True,
    )
    chart.update_yaxes(
        title=dict(text="Dice", standoff=12),
        range=[0, 1.05], tickmode="array",
        tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat=".1f",
        ticks="outside", ticklen=4, showline=True, linecolor="#64748B",
        linewidth=1, showgrid=True, zeroline=False, automargin=True,
    )
    chart.update_layout(
        height=425, margin=dict(l=56, r=20, t=96, b=62),
        legend=dict(title_text="", orientation="h", x=0, xanchor="left",
                    y=1.04, yanchor="bottom"),
        hovermode="x unified",
    )
    readable_chart(chart, [ORANGE, BLUE], title="Segmentation Performance by Frame",
                   x_title="Frame", y_title="Dice")
    left, right = st.columns([2.1, 1], gap="medium")
    with left:
        with st.container(border=True, key="mis2_chart_panel"):
            st.plotly_chart(chart, width="stretch", theme=None,
                            config={"displayModeBar": False, "responsive": True})
            observation(approach_observation(paired))
    with right:
        with st.container(border=True, key="mis2_scope_panel"):
            st.markdown("#### Evaluation scope")
            st.markdown(f"**Background reference:** Frame {reference}")
            st.markdown(f"**Common frames:** {len(paired)}")
            st.markdown(f"**Frame range:** {paired['frame'].min()}–{paired['frame'].max()}")
            st.caption("The reference frame is excluded from paired evaluation.")
        with st.container(border=True, key="mis2_methods_panel"):
            st.markdown("#### Approaches")
            st.markdown("**Classical Approach** · Background subtraction")
            st.markdown("**ML-based Approach** · Extra Trees + tracing")
            with st.expander("Methodology"):
                st.markdown("Acquisition → preprocessing → pixel features → Extra Trees → beam search → evaluation")
                st.caption("Guarded temporal folds · Retrospective image background")

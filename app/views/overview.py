"""V2 layout for the recorded overview; the stable Plotly definition is preserved."""

from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.chart_style import BLUE, ORANGE, readable_chart

from app.components import ROOT
from app.ui import cards
from fluoroscopy.learning.feature_catalog import FEATURE_NAMES


def render(arrays, tables):
    """Show the recorded study with comparable nine-frame KPIs.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.
    """
    comparison = pd.read_csv(ROOT / "reference/recorded_comparison.csv")
    comparison = comparison.rename(columns={"baseline_dice": "Classical Approach", "new_dice": "ML-based Approach"})
    reference = comparison["frame"].min()
    comparison.loc[comparison["frame"] == reference, "Classical Approach"] = float("nan")
    frames = pd.read_csv(ROOT / "reference/recorded_frame_metrics.csv")
    paired = comparison.merge(frames[["frame", "Dice", "IoU"]], on="frame", validate="one_to_one")
    paired = paired.loc[paired["Classical Approach"].notna()]
    classical = paired["Classical Approach"].mean()
    learned = paired["Dice"].mean()
    cards([
        ("Classical Dice", f"{classical:.2%}", "Classical approach"),
        ("ML Dice", f"{learned:.2%}", "ML-based approach"),
        ("ML IoU", f'{paired["IoU"].mean():.2%}', "Mask overlap"),
        ("Dice gain", f"{100 * (learned - classical):+.2f} pts", "ML vs classical"),
    ])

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
    left, right = st.columns([2.1, 1], gap="small")
    with left:
        with st.container(border=True, key="mis2_chart_panel"):
            st.plotly_chart(chart, width="stretch", theme=None,
                            config={"displayModeBar": False, "responsive": True})
            with st.container(key="mis2_chart_note", gap="small"):
                wins = int((paired["Dice"] > paired["Classical Approach"]).sum())
                st.markdown(f"Mean Dice improves by **{100 * (learned - classical):+.2f} percentage points**, with higher scores on {wins}/{len(paired)} common frames.")
                st.caption(f"Frame {reference} is used as the background reference, and "
                           f"KPIs are calculated across the {len(paired)} remaining frames "
                           f"({paired['frame'].min()} to {paired['frame'].max()}).")
                st.caption("Overlap is measured against the combined manual tracings dilated by a 2-pixel radius.")
    with right:
        # Metadata describes the same recorded acquisition as the Plotly chart.
        # Acquisition count, resolution and evaluation mode are documented in README.md.
        summary_rows = [
            ("Acquisition", "1 sequence"),
            ("Frames", str(frames["frame"].nunique())),
            ("Resolution", "512 × 512 px"),
            ("Input features", str(len(FEATURE_NAMES))),
            ("Reference frame", str(int(reference))),
            ("Evaluation", "Offline / retrospective"),
        ]
        rows = "".join(
            f'<tr><th scope="row">{escape(label)}</th><td>{escape(value)}</td></tr>'
            for label, value in summary_rows
        )
        with st.container(border=True, key="mis2_scope_panel"):
            st.html('<h3 class="mis2-overview-panel-title">Study summary</h3>'
                    '<table class="mis2-study-summary" aria-label="Study summary"><tbody>'
                    + rows + '</tbody></table>')
        with st.container(border=True, key="mis2_methods_panel", gap="small"):
            st.html('<h3 class="mis2-overview-panel-title">Segmentation approaches</h3>'
                    '<div class="mis2-method-list">'
                    '<div class="mis2-method"><span class="mis2-method-number">1</span>'
                    '<div><strong>Classical Approach</strong><small>Motion contrast · filtering</small></div></div>'
                    '<div class="mis2-method"><span class="mis2-method-number">2</span>'
                    '<div><strong>ML-based Approach</strong><small>Extra Trees · beam search</small></div></div>'
                    '</div>')

            def compare_frames():
                # Keep any currently selected frame and navigate in the same session.
                """Open the segmentation view while preserving a selected frame in the URL."""
                params = {"view": "segmentation"}
                frame = st.query_params.get("frame", "")
                if frame.isdigit():
                    params["frame"] = frame
                st.query_params.from_dict(params)

            st.button("Compare individual frames →", key="mis2_compare_frames",
                      type="tertiary", on_click=compare_frames)

    with st.expander("Study scope & limitations"):
        st.markdown("**Research and educational use only.** Results describe one acquisition, not independent validation on other patients. The temporal background uses the full image sequence retrospectively, and the tracing method assumes a lower-edge entry. The 2-pixel annotation tolerance is not a calibrated instrument diameter. Clinical and real-time performance have not been established.")
        st.markdown("[Scientific methodology](https://github.com/denoskume/Medical-Instrument-Segmentation/blob/main/docs/methodology.md)")

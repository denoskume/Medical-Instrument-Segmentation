"""Responsive presentation of existing Plotly figures, for the MIS dashboard."""
from textwrap import wrap

import streamlit as st

PAIR_HEIGHT = 460


def paired_chart(fig, *, label_width=13, frame_ticks=None):
    """Match plot heights and plotting margins without modifying trace values.

    Parameters
    ----------
    fig : Figure
        Plotly figure to style or display.
    label_width : int
        Maximum characters per wrapped category line.
    frame_ticks : sequence, optional
        Explicit acquisition IDs to use as axis ticks.

    Returns
    -------
    Figure
        The same figure with aligned axes and margins.
    """
    fig.update_layout(
        autosize=True, width=None, height=PAIR_HEIGHT,
        margin=dict(l=58, r=18, t=85, b=125),
        legend=dict(title_text="", orientation="h", x=0, xanchor="left",
                    y=1.04, yanchor="bottom", font=dict(size=11)),
        title=dict(font=dict(size=15)),
    )
    fig.update_xaxes(tickfont=dict(size=11), tickangle=0,
                     title_standoff=14, automargin=False)
    fig.update_yaxes(tickfont=dict(size=11), title_standoff=12, automargin=False)
    categories = list(dict.fromkeys(
        x for trace in fig.data if trace.type == "bar" and trace.x is not None
        for x in trace.x if isinstance(x, str)
    ))
    if categories:
        labels = ["<br>".join(wrap(x, width=label_width,
                                  break_long_words=False, break_on_hyphens=False))
                  for x in categories]
        fig.update_xaxes(type="category", tickmode="array", tickvals=categories,
                         ticktext=labels, tickangle=0, tickfont=dict(size=10))
    if frame_ticks is not None:
        ticks = [int(x) for x in frame_ticks]
        fig.update_xaxes(type="linear", tickmode="array", tickvals=ticks)
    return fig


def show_paired_chart(fig, **kwargs):
    """Apply the shared comparison layout before displaying the Plotly figure.

    Parameters
    ----------
    fig : Figure
        Plotly figure to style or display.
    **kwargs : dict
        Label width and frame tick options forwarded to paired_chart.
    """
    st.plotly_chart(paired_chart(fig, **kwargs), width="stretch", theme=None,
                    config={"responsive": True, "displayModeBar": False})

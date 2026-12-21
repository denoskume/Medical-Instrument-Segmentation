"""High-contrast, consistent Plotly styling for the MIS workspace."""

from html import escape
from textwrap import wrap

# Blue and burnt orange distinguish the two series even for most users with
# red-green colour-vision deficiency. Line styles also encode the series.
BLUE = "#005FCC"
ORANGE = "#C2410C"
PALETTE = [BLUE, ORANGE, "#007A55", "#7939B4", "#B42368", "#785600"]
DASHES = ["solid", "dash", "dot", "dashdot"]
SYMBOLS = ["circle", "diamond", "square", "triangle-up"]


def readable_chart(fig, colors=None, *, title, x_title, y_title):
    """Apply shared chart typography and trace styles without changing data.

    Parameters
    ----------
    fig : Figure
        Plotly figure to style or display.
    colors : sequence, optional
        Trace colors in display order.
    title : str
        Heading shown above the content.
    x_title : str
        Horizontal axis label including units.
    y_title : str
        Vertical axis label including units.

    Returns
    -------
    Figure
        Styled Plotly figure with unchanged trace values.
    """
    colors = colors or PALETTE
    for i, trace in enumerate(fig.data):
        color = colors[i % len(colors)]
        if trace.type in ("scatter", "scattergl"):
            trace.update(
                line=dict(color=color, width=3, dash=DASHES[i % len(DASHES)]),
                marker=dict(color=color, size=7, symbol=SYMBOLS[i % len(SYMBOLS)]),
            )
        elif trace.type == "bar":
            trace.update(marker=dict(color=color, line=dict(color=color, width=0.5)))
    fig.update_layout(
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(color="#263747", size=13),
        legend=dict(font=dict(color="#263747", size=12, weight=400)),
        title=dict(text=title, x=0.5, xanchor="center", y=0.98, yanchor="top",
                   font=dict(color="#172B40", size=17, weight=700)),
        margin=dict(t=max(fig.layout.margin.t or 0, 76)),
    )
    for update, label in ((fig.update_xaxes, x_title), (fig.update_yaxes, y_title)):
        update(
            title=dict(text=label, font=dict(color="#172B40", size=14, weight=700)),
            tickfont=dict(color="#263747", size=11, weight=400),
            showline=True, linecolor="#64748B", linewidth=1.5,
            gridcolor="#E5E9EF", automargin=True,
        )
    # Keep the plotting area large, particularly when category names are long.
    # Wrap category text instead of rotating it or letting automargin consume
    # most of the plot. The original category values remain in the traces.
    bars = [trace for trace in fig.data if trace.type == "bar"]
    if bars:
        categories = list(dict.fromkeys(
            value for trace in bars if trace.x is not None
            for value in trace.x if isinstance(value, str)
        ))
        fig.update_layout(
            height=max(fig.layout.height or 0, 530),
            margin=dict(l=58, r=18, t=76, b=80),
        )
        if categories:
            chars = 13 if len(categories) >= 7 else 20
            labels = ["<br>".join(escape(line) for line in wrap(
                value, width=chars, break_long_words=False, break_on_hyphens=False
            )) for value in categories]
            max_lines = max(label.count("<br>") + 1 for label in labels)
            fig.update_xaxes(
                type="category", tickmode="array", tickvals=categories,
                ticktext=labels, tickangle=0, title_standoff=18,
            )
            fig.update_layout(margin=dict(b=max(80, 46 + 15 * max_lines)))
    else:
        fig.update_layout(height=max(fig.layout.height or 0, 465))
    return fig

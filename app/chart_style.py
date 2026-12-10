"""High-contrast, consistent Plotly styling for the MIS workspace."""

# Blue and burnt orange distinguish the two series even for most users with
# red-green colour-vision deficiency. Line styles also encode the series.
BLUE = "#005FCC"
ORANGE = "#C2410C"
PALETTE = [BLUE, ORANGE, "#007A55", "#7939B4", "#B42368", "#785600"]
DASHES = ["solid", "dash", "dot", "dashdot"]
SYMBOLS = ["circle", "diamond", "square", "triangle-up"]


def readable_chart(fig, colors=None, *, title, x_title, y_title):
    """Apply shared chart typography and trace styles without changing data."""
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
        legend=dict(font=dict(color="#263747", size=12)),
        title=dict(text=title, x=0.5, xanchor="center", y=0.98, yanchor="top",
                   font=dict(color="#172B40", size=17, weight=700)),
        margin=dict(t=max(fig.layout.margin.t or 0, 76)),
    )
    for update, label in ((fig.update_xaxes, x_title), (fig.update_yaxes, y_title)):
        update(
            title=dict(text=label, font=dict(color="#172B40", size=14, weight=700)),
            tickfont=dict(color="#263747", weight=600),
            showline=True, linecolor="#64748B", linewidth=1.5,
            gridcolor="#E5E9EF", automargin=True,
        )
    return fig

"""High-contrast, consistent Plotly styling for the MIS workspace."""

# Blue and burnt orange distinguish the two series even for most users with
# red-green colour-vision deficiency. Line styles also encode the series.
BLUE = "#005FCC"
ORANGE = "#C2410C"
PALETTE = [BLUE, ORANGE, "#007A55", "#7939B4", "#B42368", "#785600"]
DASHES = ["solid", "dash", "dot", "dashdot"]
SYMBOLS = ["circle", "diamond", "square", "triangle-up"]


def readable_chart(fig, colors=None):
    """Style traces without changing any coordinates, metrics or labels."""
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
    )
    fig.update_xaxes(tickfont=dict(color="#263747"), title_font=dict(color="#263747"),
                     gridcolor="#E5E9EF")
    fig.update_yaxes(tickfont=dict(color="#263747"), title_font=dict(color="#263747"),
                     gridcolor="#E5E9EF")
    return fig

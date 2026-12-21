"""Guard the responsive chart presentation and preserve measured values."""
import plotly.graph_objects as go
from app.chart_layout import paired_chart, PAIR_HEIGHT


def test_paired_charts_equal_height_and_margins():
    """Keep comparison plots aligned even when their labels differ."""
    line = paired_chart(go.Figure(go.Scatter(x=[201, 211], y=[0.1, 0.2])), frame_ticks=[201, 211])
    bars = paired_chart(go.Figure(go.Bar(x=["ML-based Approach (threshold only)", "Classical Approach"], y=[0.8, 0.5])), label_width=12)
    assert line.layout.height == bars.layout.height == PAIR_HEIGHT
    assert line.layout.margin.to_plotly_json() == bars.layout.margin.to_plotly_json()
    assert tuple(line.data[0].y) == (0.1, 0.2)
    assert tuple(bars.data[0].y) == (0.8, 0.5)
    assert tuple(bars.layout.xaxis.tickvals) == tuple(bars.data[0].x)
    assert "<br>" in bars.layout.xaxis.ticktext[0]
    assert bars.layout.legend.orientation == "h"
    assert tuple(line.layout.xaxis.tickvals) == (201, 211)

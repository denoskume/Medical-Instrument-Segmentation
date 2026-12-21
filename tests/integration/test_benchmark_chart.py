"""Presentation checks for the benchmark, independent of host timing."""
import pandas as pd

from app.views.benchmark import benchmark_chart


def test_benchmark_axis_and_names():
    """Check backend labels and the runtime scale."""
    data = pd.DataFrame({
        "operation": ["Binary dilation", "Fixed threshold (NumPy)"],
        "reference_ms": [8.9, 0.0667],
        "opencv_ms": [0.63, 0.0645],
    })
    fig = benchmark_chart(data)
    assert [trace.name for trace in fig.data] == ["SciPy / NumPy", "OpenCV"]
    assert fig.layout.yaxis.type == "linear"
    assert fig.layout.yaxis.dtick == 1
    assert fig.layout.yaxis.range[0] == 0
    assert fig.layout.yaxis.range[1] >= 8.9
    assert list(fig.data[0].y) == data["reference_ms"].tolist()
    assert list(fig.data[1].y) == data["opencv_ms"].tolist()
    assert fig.layout.legend.title.text == ""
    assert fig.layout.title.font.weight == 700
    assert fig.layout.yaxis.tickfont.weight == 400


def test_benchmark_axis_scales_to_larger_runtime():
    """Keep slow operations inside the visible axis range."""
    data = pd.DataFrame({"operation": ["Local maximum"],
                         "reference_ms": [24.5], "opencv_ms": [0.1]})
    fig = benchmark_chart(data)
    assert fig.layout.yaxis.range[1] >= 24.5
    assert fig.layout.yaxis.dtick == 5

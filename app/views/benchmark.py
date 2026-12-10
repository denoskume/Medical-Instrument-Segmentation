"""Compare operator accuracy and runtime on the selected acquisition frame."""

from math import ceil, floor, log10

import plotly.express as px
import streamlit as st

from app.chart_style import readable_chart

from fluoroscopy.evaluation.benchmark import operator_benchmark
from app.components import display_table, pick_frame
from app.observations import observation, benchmark_observation


def benchmark_chart(results):
    """Compare actual milliseconds on a zero-based, readable linear scale."""
    labels = {"reference_ms": "SciPy / NumPy", "opencv_ms": "OpenCV"}
    display = results.rename(columns=labels)
    display["operation"] = display["operation"].replace({"Fixed threshold (NumPy)": "Fixed threshold"})
    chart = px.bar(display, x="operation", y=list(labels.values()),
                   barmode="group", labels={"value": "Time (ms)", "variable": "Backend"})
    readable_chart(chart, title="Operator Execution Time by Backend",
                   x_title="Operator", y_title="Time (ms)")
    # Choose regular 1/2/5/10 steps from the measured runtime, never clip bars.
    peak = float(display[list(labels.values())].max().max())
    target = peak / 10 if peak > 0 else 0.1
    magnitude = 10 ** floor(log10(target))
    step = next(n * magnitude for n in (1, 2, 5, 10)
                if n * magnitude >= target * (1 - 1e-12))
    upper = ceil(peak * 1.12 / step) * step if peak > 0 else step * 10
    chart.update_yaxes(type="linear", range=[0, upper], tickmode="linear",
                       tick0=0, dtick=step, minor=dict(showgrid=False, ticks=""),
                       tickformat="~f", rangemode="tozero")
    chart.update_traces(texttemplate="%{y:.3~g}", textposition="outside",
                        textfont=dict(size=10, color="#263747", weight=400),
                        cliponaxis=False,
                        hovertemplate="%{x}<br>%{y:.4f} ms<extra>%{fullData.name}</extra>")
    chart.update_layout(legend=dict(title_text="", orientation="h",
                                    x=0, xanchor="left", y=1.04, yanchor="bottom"),
                        margin=dict(t=96))
    return chart


def render(arrays, tables):
    """Time compatible operators on a selected acquisition frame; no fixture measurements are presented as medical results."""
    if arrays is None:
        st.info("Processed acquisition unavailable.")
        return
    with st.container(key="mis_benchmark_selector", gap="small"):
        frame_index, _ = pick_frame(arrays, "benchmark_frame", compact=True)
    if st.button("Measure selected frame"):
        results = operator_benchmark(image=arrays["frames"][frame_index],
                                     mask=arrays["manual"][frame_index] == 0)
        st.plotly_chart(benchmark_chart(results), width="stretch", theme=None,
                        config={"displayModeBar": False, "responsive": True})
        observation(benchmark_observation(results))
        display_table(results, "operator_benchmark")
        st.caption("Median of five measurements after warm-up; timings are host-specific. Fixed threshold uses NumPy in both backends.")

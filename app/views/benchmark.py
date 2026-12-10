"""Compare operator accuracy and runtime on the selected acquisition frame."""

import plotly.express as px
import streamlit as st

from app.chart_style import readable_chart

from fluoroscopy.evaluation.benchmark import operator_benchmark
from app.components import display_table, pick_frame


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
        st.plotly_chart(readable_chart(px.bar(results, x="operation", y=["reference_ms", "opencv_ms"],
                              barmode="group", log_y=True, labels={"value": "Time (ms)"}),
                                       title="Operator Execution Time by Backend", x_title="Operator", y_title="Time (ms)"), width="stretch", theme=None)
        display_table(results, "operator_benchmark")
        st.caption("Median of five measurements after warm-up; timings are host-specific.")

"""Compare operator accuracy and runtime on the selected acquisition frame."""

import plotly.express as px
import streamlit as st

from fluoroscopy.evaluation.benchmark import operator_benchmark
from app.components import display_table, pick_frame


def render(arrays, tables):
    """Time compatible operators on a selected acquisition frame; no fixture measurements are presented as medical results."""
    st.header("Technical Benchmark", anchor=False)
    st.write("OpenCV and scientific operators must agree on their numerical outputs before a timing comparison is meaningful.")
    if arrays is None:
        st.info("Run the acquisition locally to benchmark real images and masks. No medical image or runtime claim is fabricated for the public view.")
        return
    frame_index, _ = pick_frame(arrays, "benchmark_frame")
    if st.button("Measure selected frame"):
        results = operator_benchmark(image=arrays["frames"][frame_index],
                                     mask=arrays["manual"][frame_index] == 0)
        st.plotly_chart(px.bar(results, x="operation", y=["reference_ms", "opencv_ms"],
                              barmode="group", log_y=True, labels={"value": "Time (ms)"}),
                        width="stretch")
        display_table(results, "operator_benchmark")
        st.caption("Median of five measurements after warm-up; timings are host-specific.")

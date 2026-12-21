"""Benchmark: recorded evidence plus original interactive operator timing."""
import json
import pandas as pd
import streamlit as st
from app.components import ROOT, display_table
from math import ceil, floor, log10
import plotly.express as px
from app.chart_style import readable_chart
from app.observations import benchmark_observation
from fluoroscopy.evaluation.benchmark import operator_benchmark
from app.ui import cards, facts, panel_title, note, frame_selector


def benchmark_chart(results):
    """Compare actual milliseconds on a zero-based, readable linear scale.

    Parameters
    ----------
    results : DataFrame
        Paired reference and OpenCV timings.

    Returns
    -------
    Figure
        Paired operator times on a common scale in milliseconds.
    """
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
    """Compare backend timings alongside numerical agreement checks.

    Parameters
    ----------
    arrays : dict, optional
        Review arrays indexed in acquisition order, if available.
    tables : dict
        Named result tables for the current acquisition.
    """
    root = ROOT / "outputs" / "benchmarks"
    summary_file, regression_file = root / "operator_summary.csv", root / "full_regression.json"
    recorded = pd.read_csv(summary_file) if summary_file.is_file() else None
    regression = json.loads(regression_file.read_text(encoding="utf-8")) if regression_file.is_file() else {}
    elapsed = regression.get("elapsed_seconds", {})
    matches = regression.get("matches", {})
    regression_score = f"{sum(bool(v) for v in matches.values())}/{len(matches)}" if matches else "N/A"
    fmt = lambda value: f"{value:.2f} s" if value is not None else "N/A"
    exact = int(recorded["exact_matches"].sum()) if recorded is not None else 0
    checks = int(recorded["frames"].sum()) if recorded is not None else 0
    count = int(recorded["frames"].max()) if recorded is not None else 0
    cards([("SciPy / NumPy", fmt(elapsed.get("reference")), "Complete pipeline"),
           ("OpenCV", fmt(elapsed.get("opencv")), "Complete pipeline"),
           ("Operator checks", f"{exact}/{checks}" if checks else "N/A", "Exact recorded matches"),
           ("Full regression checks", regression_score, "Recorded backend equivalence")])
    left, right = st.columns([2.1, 1], gap="small")
    with left, st.container(border=True, key="mis2_benchmark_recorded"):
        if recorded is not None:
            st.plotly_chart(benchmark_chart(recorded), width="stretch", theme=None, config={"displayModeBar": False, "responsive": True})
            note(benchmark_observation(recorded).replace("on the selected frame", "across the recorded acquisition") + " These are recorded median timings across the acquisition.")
        else:
            st.info("Recorded operator timings unavailable.")
    with right:
        with st.container(border=True, key="mis2_benchmark_scope"):
            panel_title("Benchmark scope")
            facts([("Reference backend", "SciPy / NumPy"), ("Optimised backend", "OpenCV"),
                   ("Frames", count if count else "N/A"), ("Repeats", "5 after warm-up"),
                   ("Equivalence", f"{exact}/{checks} exact" if checks else "N/A")])
            note("Recorded Windows run. Live timings use the current execution host and are not directly comparable.")
            if elapsed.get("reference") is not None and elapsed.get("opencv") is not None:
                st.caption("Several individual operations benefit from OpenCV, while total pipeline times are comparable in the recorded run.")
        with st.container(border=True, key="mis2_benchmark_controls"):
            panel_title("Measure selected frame")
            if arrays is None:
                st.info("Processed acquisition unavailable.")
            else:
                numbers = [int(n) for n in arrays["numbers"]]
                number = st.selectbox("Frame", numbers, key="mis2_benchmark_frame", format_func=lambda n: f"Frame {n}")
                i = numbers.index(number)
                if st.button("Measure selected frame", key="mis2_measure_frame", width="stretch"):
                    results = operator_benchmark(image=arrays["frames"][i], mask=arrays["manual"][i] == 0)
                    st.session_state["mis2_live_benchmark"] = (number, results)
                st.caption("Median of five measurements after warm-up.")
    if recorded is not None:
        with st.container(border=True, key="mis2_benchmark_table"):
            panel_title("Recorded operator timings", "Windows run")
            display_table(recorded, "recorded_operator_timings", show_title=False)
    live = st.session_state.get("mis2_live_benchmark")
    if arrays is not None and live is not None and live[0] == number:
        with st.container(border=True, key="mis2_benchmark_live"):
            panel_title("Live operator measurements", f"Frame {number} · current host")
            st.plotly_chart(benchmark_chart(live[1]), width="stretch", theme=None, config={"displayModeBar": False, "responsive": True})
            note(benchmark_observation(live[1]))
            display_table(live[1], "operator_benchmark", show_title=False)

    if matches:
        with st.expander("Full pipeline regression details"):
            st.dataframe(pd.DataFrame([{"Check": name, "Result": "Pass" if passed else "Fail"} for name, passed in matches.items()]), hide_index=True, width="stretch")
            st.caption("Recorded array equality and numerical table equivalence; table tolerance is 1e-12. These checks are not clinical validation.")

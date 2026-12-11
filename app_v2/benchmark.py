"""Benchmark: recorded evidence plus original interactive operator timing."""
import json
import pandas as pd
import streamlit as st
from app.components import ROOT, display_table
from app.views.benchmark import benchmark_chart
from app.observations import benchmark_observation
from fluoroscopy.evaluation.benchmark import operator_benchmark
from app_v2.ui import cards, facts, panel_title, note, frame_selector


def render(arrays, tables):
    root = ROOT / "outputs" / "benchmarks"
    summary_file, regression_file = root / "operator_summary.csv", root / "full_regression.json"
    recorded = pd.read_csv(summary_file) if summary_file.is_file() else None
    regression = json.loads(regression_file.read_text(encoding="utf-8")) if regression_file.is_file() else {}
    elapsed = regression.get("elapsed_seconds", {})
    fmt = lambda value: f"{value:.2f} s" if value is not None else "N/A"
    exact = int(recorded["exact_matches"].sum()) if recorded is not None else 0
    checks = int(recorded["frames"].sum()) if recorded is not None else 0
    count = int(recorded["frames"].max()) if recorded is not None else 0
    cards([("SciPy / NumPy", fmt(elapsed.get("reference")), "Complete pipeline", "◷"),
           ("OpenCV", fmt(elapsed.get("opencv")), "Complete pipeline", "◷"),
           ("Operator checks", f"{exact}/{checks}" if checks else "N/A", "Exact recorded matches", "✓"),
           ("Operators", str(len(recorded)) if recorded is not None else "N/A", f"Compared across {count} frames", "▦")])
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
            note("Timings depend on the execution host.")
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
            panel_title("Recorded operator timings")
            display_table(recorded, "recorded_operator_timings", show_title=False)
    live = st.session_state.get("mis2_live_benchmark")
    if arrays is not None and live is not None and live[0] == number:
        with st.container(border=True, key="mis2_benchmark_live"):
            panel_title("Live operator measurements", f"Frame {number}")
            st.plotly_chart(benchmark_chart(live[1]), width="stretch", theme=None, config={"displayModeBar": False, "responsive": True})
            note(benchmark_observation(live[1]))
            display_table(live[1], "operator_benchmark", show_title=False)

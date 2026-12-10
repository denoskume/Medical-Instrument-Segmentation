"""Review the fluoroscopy study and locally processed acquisition images."""

import json
import pandas as pd
import streamlit as st

from app.components import ROOT, read_run
from app.views import analytics, benchmark, dataset, overview, processing, segmentation

st.set_page_config(page_title="Fluoroscopy Instrument Segmentation", page_icon="🔬", layout="wide")
st.sidebar.title("Fluoroscopy")
st.sidebar.caption("Acquisition analysis workspace")

# Public readers receive the recorded numerical study, not medical image files.
reference_tables = {
    "frame_metrics": "recorded_frame_metrics.csv",
    "sequence_metrics": "recorded_sequence_metrics.csv",
    "frame_comparison": "recorded_comparison.csv",
    "trial_metrics": "recorded_trial_metrics.csv",
    "span_analysis": "recorded_span_analysis.csv",
}
arrays = None
tables = {name: pd.read_csv(ROOT / "reference" / filename)
          for name, filename in reference_tables.items()}
local_results = ROOT / "outputs"
available_runs = ["Recorded acquisition results"]
status_file = local_results / "reports" / "run_status.json"
run_complete = status_file.is_file() and json.loads(status_file.read_text(encoding="utf-8")).get("state") == "complete"
# A failed or interrupted run must not expose a mixture of stale and new tables.
if run_complete and (local_results / "arrays" / "review_arrays.npz").is_file():
    available_runs.append("Local acquisition (private)")
selected_run = st.sidebar.selectbox("Results source", available_runs)
if selected_run == "Local acquisition (private)":
    st.sidebar.warning("Local images and results. Do not publish without permission.")
    array_file = local_results / "arrays" / "review_arrays.npz"
    feature_table = local_results / "experiments/features/feature_summary.csv"
    timestamps = (array_file.stat().st_mtime_ns,
                  feature_table.stat().st_mtime_ns if feature_table.is_file() else 0)
    arrays, tables = read_run(str(local_results), timestamps)
else:
    st.sidebar.info("Ten-frame study. Medical image files are not distributed.")

pages = {
    "Overview": overview, "Dataset Explorer": dataset, "Image Processing": processing,
    "Instrument Segmentation": segmentation, "Performance Analytics": analytics,
    "Technical Benchmark": benchmark,
}
selected_page = st.sidebar.radio("Workspace", list(pages))
pages[selected_page].render(arrays, tables)
st.sidebar.divider()
st.sidebar.caption("Research use only · Denos Kume & Oluwole Shokunbi")

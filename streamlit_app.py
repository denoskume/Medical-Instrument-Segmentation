"""Medical Instrument Segmentation — image analysis workstation."""
import json
import pandas as pd
import streamlit as st

from app.components import ROOT, read_run
from app.views import analytics, benchmark, dataset, overview, processing, segmentation

st.set_page_config(page_title="Medical Instrument Segmentation (MIS)", page_icon="🔬", layout="wide")
st.markdown("<style>" + (ROOT / "app" / "workstation.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)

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
if run_complete and (local_results / "arrays" / "review_arrays.npz").is_file():
    available_runs.insert(0, "Processed acquisition")
# Reset the previous UI source selection so the image-first view starts with actual arrays.
if st.session_state.get("mis_workspace_source") not in available_runs:
    st.session_state["mis_workspace_source"] = available_runs[0]

pages = {
    "Overview": overview, "Dataset": dataset, "Processing": processing,
    "Segmentation": segmentation, "Analytics": analytics, "Benchmark": benchmark,
}
# A new state key deliberately resets sessions using the former radio navigation.
if st.session_state.get("mis_workspace_page") not in pages:
    st.session_state["mis_workspace_page"] = "Segmentation"

def navigate(page):
    st.session_state["mis_workspace_page"] = page

selected_page = st.session_state["mis_workspace_page"]
with st.container(key="mis_shell", gap="small"):
    st.markdown('<div class="mis-topbar">MIS | Medical Instrument Segmentation <span>v1.0.0</span></div>',
                unsafe_allow_html=True)
    with st.container(key="mis_navigation", gap=None):
        for column, page in zip(st.columns([1, 1, 1.15, 1.35, 1, 1.15], gap=None), pages):
            column.button(page, key=f"nav_{page}", type="primary" if page == selected_page else "secondary",
                          width="stretch", on_click=navigate, args=(page,))

if st.session_state["mis_workspace_source"] == "Processed acquisition":
    array_file = local_results / "arrays" / "review_arrays.npz"
    feature_table = local_results / "experiments/features/feature_summary.csv"
    timestamps = (array_file.stat().st_mtime_ns,
                  feature_table.stat().st_mtime_ns if feature_table.is_file() else 0)
    arrays, tables = read_run(str(local_results), timestamps)

with st.container(key="mis_body", gap="small"):
    pages[selected_page].render(arrays, tables)
    with st.expander("Results source"):
        st.selectbox("Results source", available_runs, key="mis_workspace_source", label_visibility="collapsed")
    st.caption("Research use only · Denos Kume & Oluwole Shokunbi")
